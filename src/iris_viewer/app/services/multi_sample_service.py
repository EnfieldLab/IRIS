"""Multi-sample canvas loading, TMA grid alignment, and phenotype overlay service.

- Streams cohort samples asynchronously onto a spatially tiled canvas
- Syncs phenotype overlays, legend rows, centroids, and tissue boundaries
"""
from __future__ import annotations

import json
import math
import re
import threading
import types
import uuid
import weakref
from bisect import bisect_right
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from functools import partial
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Optional, Sequence, Tuple

import dask.array as da
import matplotlib.colors as mcolors
import numpy as np
import pandas as pd
import tifffile
from napari.qt import thread_worker
from napari.utils.colormaps import Colormap
from qtpy.QtWidgets import QMessageBox

import iris_viewer.io.loaders as _iris_loaders
from iris_common.logging import iris_log, log_error, log_warn
from iris_viewer.app.services.annotation_service import AnnotationService
from iris_viewer.app.services.color_service import ColorService
from iris_viewer.app.services.image_service import (
    _show_source_conflict_warning,
    compute_channel_contrast_limits,
)
from iris_viewer.core.layers import (
    bind_napari_layer_property_sync,
    build_phenotype_direct_colormap,
    compute_calibrated_soma_size_px,
    get_layer_base_name,
    get_layer_sample_name,
    get_layer_type,
    get_viewer_layer_index,
    hex_to_rgba_tuple,
    is_consolidated_centroid_layer,
    is_phenotype_labels_layer,
    layer_prop_differs,
    resolve_points_blending,
    update_phenotype_labels_colormap,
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
    is_default_visible_marker,
    is_standardized_image_path,
    load_existing_mask,
    load_multichannel_tiff,
    probe_panel_metadata,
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


def _sanitize_attrs_val(val: Any) -> Any:
    if isinstance(val, np.ndarray):
        return val.tolist()
    if isinstance(val, np.generic):
        return val.item()
    if isinstance(val, dict):
        return {k: _sanitize_attrs_val(v) for k, v in val.items()}
    if isinstance(val, list):
        return [_sanitize_attrs_val(v) for v in val]
    if isinstance(val, tuple):
        return tuple(_sanitize_attrs_val(v) for v in val)
    return val


def _concat_dfs_safe(dfs: Sequence[pd.DataFrame]) -> pd.DataFrame:
    """Concatenate DataFrames without crashing on multi-element ``np.ndarray`` values in ``.attrs``."""
    if not dfs:
        return pd.DataFrame()
    saved_attrs = _sanitize_attrs_val(dict(getattr(dfs[0], "attrs", {}) or {}))
    cleaned: List[pd.DataFrame] = []
    for d in dfs:
        if getattr(d, "attrs", None):
            c = d.copy(deep=False)
            c.attrs = {}
            cleaned.append(c)
        else:
            cleaned.append(d)
    out = pd.concat(cleaned, ignore_index=True)
    if isinstance(saved_attrs, dict) and saved_attrs:
        out.attrs.update(saved_attrs)
    return out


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


_SAMPLE_DF_INDEX_CACHE: Dict[int, Dict[str, Any]] = {}
_SAMPLE_DF_INDEX_LOCK = threading.RLock()

# Overview levels larger than this stay on the lazy tile router instead of RAM.
_MOSAIC_RAM_LEVEL_MAX_PIXELS = 8192 * 8192
_MOSAIC_TILE = 1024


def _initial_channel_visibility(
    markers: List[str],
    persistent_settings: Optional[Dict[str, Any]] = None,
    *,
    is_rgb: bool = False,
) -> List[bool]:
    """Default channel visibility (saved settings win); never opens onto an all-black canvas."""
    settings = persistent_settings or {}
    flags: List[bool] = []
    explicit_off = False
    for m in markers:
        cfg = settings.get(m) or settings.get(m.lower()) or settings.get(m.upper())
        if isinstance(cfg, dict) and "visible" in cfg:
            flags.append(bool(cfg["visible"]))
            explicit_off = explicit_off or not bool(cfg["visible"])
        else:
            flags.append(is_default_visible_marker(m))
    if flags and not any(flags) and not explicit_off:
        n_on = min(3, len(flags)) if (is_rgb and len(flags) == 3) else 1
        for idx in range(n_on):
            flags[idx] = True
    return flags


def _fast_dtype_clims(dtype: Any) -> List[float]:
    """Placeholder contrast limits from dtype bounds (no pixel reads)."""
    dt = np.dtype(dtype)
    if dt.kind in "iu":
        info = np.iinfo(dt)
        return [float(min(0, info.min)), float(info.max)]
    return [0.0, 1.0]


def _downcast_label_mask(arr: Any) -> Any:
    """Return a uint16 copy of an in-memory label mask whose IDs fit in 0..65535."""
    if (
        isinstance(arr, np.ndarray)
        and arr.dtype.kind in "iu"
        and arr.dtype.itemsize > 2
        and arr.size
        and int(arr.min()) >= 0
        and int(arr.max()) <= 65535
    ):
        return arr.astype(np.uint16)
    return arr


def _resolve_gl_safe_image_dtype(dtypes: Sequence[Any]) -> np.dtype:
    """Promote image dtypes to an OpenGL-native scalar texture dtype (uint8, uint16, float32)."""
    if not dtypes:
        return np.dtype(np.uint16)
    has_u16 = False
    has_u8 = False
    for raw_dt in dtypes:
        dt = np.dtype(raw_dt)
        if dt.kind == "f" or (dt.kind in "iu" and (dt.kind == "i" or dt.itemsize > 2)):
            return np.dtype(np.float32)
        if dt == np.uint16:
            has_u16 = True
        elif dt in (np.uint8, np.bool_):
            has_u8 = True
        else:
            return np.dtype(np.float32)
    if has_u16:
        return np.dtype(np.uint16)
    if has_u8:
        return np.dtype(np.uint8)
    return np.dtype(np.uint16)


@contextmanager
def _suspend_canvas_draws(viewer: Any) -> Iterator[None]:
    """Coalesce OpenGL paintGL repaints while clearing and populating multi-slide layers."""
    canvas_native = None
    was_enabled = True
    try:
        qt_viewer = getattr(getattr(viewer, "window", None), "_qt_viewer", None)
        canvas_native = getattr(getattr(qt_viewer, "canvas", None), "native", None)
        if canvas_native is not None and callable(getattr(canvas_native, "updatesEnabled", None)):
            was_enabled = bool(canvas_native.updatesEnabled())
            if was_enabled:
                canvas_native.setUpdatesEnabled(False)
    except Exception:
        canvas_native = None
    try:
        yield
    finally:
        if canvas_native is not None and was_enabled:
            try:
                canvas_native.setUpdatesEnabled(True)
                canvas_native.update()
            except Exception:
                pass


def _centroid_object_ids(df: pd.DataFrame, valid: np.ndarray) -> List[int]:
    """Per-point local ``ObjectNumber`` (row order + 1 fallback) for centroid metadata."""
    fallback = np.arange(1, len(df) + 1, dtype=np.float64)
    if "ObjectNumber" in df.columns:
        oids = pd.to_numeric(df["ObjectNumber"], errors="coerce").to_numpy(dtype=np.float64)
        fallback = np.where(np.isfinite(oids), oids, fallback)
    return [int(v) for v in fallback[valid]]


def _evict_df_index_key(key: int) -> None:
    with _SAMPLE_DF_INDEX_LOCK:
        _SAMPLE_DF_INDEX_CACHE.pop(key, None)


def _get_df_sample_index_entry(df: pd.DataFrame) -> Dict[str, Any]:
    """Return cached groupby exact/clean sample iloc indices for *df*."""
    with _SAMPLE_DF_INDEX_LOCK:
        return _get_df_sample_index_entry_locked(df)


def _get_df_sample_index_entry_locked(df: pd.DataFrame) -> Dict[str, Any]:
    key = id(df)
    img_col = df["Image"]
    col_id = id(getattr(img_col, "array", img_col))
    rev = getattr(df, "_iris_rev", None)
    cached = _SAMPLE_DF_INDEX_CACHE.get(key)
    if (
        cached is not None
        and cached.get("ref")() is df
        and cached.get("len") == len(df)
        and cached.get("col_id") == col_id
        and cached.get("rev") == rev
    ):
        return cached

    raw_groups: Dict[str, List[np.ndarray]] = {}
    clean_groups_list: Dict[str, List[np.ndarray]] = {}
    grp_indices = df.groupby("Image", observed=True, sort=False).indices
    for raw_k, idxs in grp_indices.items():
        if raw_k is None or (isinstance(raw_k, float) and np.isnan(raw_k)):
            continue
        raw_s = str(raw_k).strip()
        if not raw_s or raw_s.lower() in {"nan", "none", "<na>"}:
            continue
        arr_idx = np.asarray(idxs, dtype=np.intp)
        if arr_idx.size == 0:
            continue
        raw_groups.setdefault(raw_s, []).append(arr_idx)
        clean_k = _clean_sample_identifier(raw_s)
        if clean_k:
            clean_groups_list.setdefault(clean_k, []).append(arr_idx)

    exact_groups: Dict[str, np.ndarray] = {}
    for k, parts in raw_groups.items():
        exact_groups[k] = parts[0] if len(parts) == 1 else np.sort(np.concatenate(parts))

    clean_groups: Dict[str, np.ndarray] = {}
    for k, parts in clean_groups_list.items():
        clean_groups[k] = parts[0] if len(parts) == 1 else np.sort(np.concatenate(parts))

    entry = {
        "ref": weakref.ref(df, lambda _ref, k=key: _evict_df_index_key(k)),
        "len": len(df),
        "col_id": col_id,
        "rev": rev,
        "exact_groups": exact_groups,
        "clean_groups": clean_groups,
        "resolved": {},
    }
    _SAMPLE_DF_INDEX_CACHE[key] = entry
    return entry


def get_sample_sub_df(df: pd.DataFrame, sample_name: str) -> pd.DataFrame:
    """Extract rows belonging to *sample_name* in O(1) after first DF index build."""
    if df is None or df.empty:
        return pd.DataFrame()
    res = pd.DataFrame()
    if "Image" not in df.columns:
        res = df.copy()
    else:
        idx_entry = _get_df_sample_index_entry(df)
        s_key = str(sample_name).strip()
        with _SAMPLE_DF_INDEX_LOCK:
            resolved_cache = idx_entry["resolved"]
            matched_iloc = resolved_cache.get(s_key)
        if matched_iloc is None:
            matched_iloc = idx_entry["exact_groups"].get(s_key)
            if matched_iloc is None or matched_iloc.size == 0:
                target_clean = _clean_sample_identifier(s_key)
                if target_clean:
                    matched_iloc = idx_entry["clean_groups"].get(target_clean)
                    if matched_iloc is None or matched_iloc.size == 0:
                        token_parts = [
                            idxs
                            for cand_clean, idxs in idx_entry["clean_groups"].items()
                            if _sample_names_token_match(cand_clean, target_clean)
                        ]
                        if token_parts:
                            matched_iloc = (
                                token_parts[0]
                                if len(token_parts) == 1
                                else np.sort(np.concatenate(token_parts))
                            )
            if matched_iloc is None:
                matched_iloc = np.empty(0, dtype=np.intp)
            with _SAMPLE_DF_INDEX_LOCK:
                resolved_cache[s_key] = matched_iloc
        if matched_iloc.size > 0:
            res = df.iloc[matched_iloc].copy()

    if not res.empty:
        try:
            ensure_spatial_coordinates(res)
        except (ValueError, KeyError):
            pass

    return res


def _is_dask_array(arr: Any) -> bool:
    return arr is not None and hasattr(arr, "compute") and hasattr(arr, "chunks")


def _ensure_dask_2d(arr: Any, chunk_size: int = 1024) -> da.Array:
    if _is_dask_array(arr):
        return arr
    np_arr = np.asarray(arr)
    return da.from_array(np_arr, chunks=(chunk_size, chunk_size), name=False)


def _apply_lut_block(block: np.ndarray, lut: np.ndarray) -> np.ndarray:
    """Vectorized block remap from uint32 global/local cell IDs to uint16 type codes."""
    arr = np.asarray(block)
    out = np.zeros(arr.shape, dtype=np.uint16)
    valid = (arr > 0) & (arr < lut.shape[0])
    if np.any(valid):
        out[valid] = lut[arr[valid]]
    return out


MosaicCell = Tuple[int, int, Any, int]


class _DeferredTileSource:
    """Zero-graph-cost 2D crop + stride view over a 2D or 3D Dask/NumPy array."""

    __slots__ = ("_arr", "_ch", "_y0", "_x0", "_step", "shape")

    def __init__(
        self,
        arr: Any,
        *,
        ch: Optional[int],
        y0: int,
        y1: int,
        x0: int,
        x1: int,
        step: int,
    ) -> None:
        self._arr = arr
        self._ch = ch
        self._y0 = max(0, int(y0))
        self._x0 = max(0, int(x0))
        self._step = max(1, int(step))
        ey1 = min(int(arr.shape[-2]), max(self._y0, int(y1)))
        ex1 = min(int(arr.shape[-1]), max(self._x0, int(x1)))
        self.shape = (
            max(0, (ey1 - self._y0 + self._step - 1) // self._step),
            max(0, (ex1 - self._x0 + self._step - 1) // self._step),
        )

    def clamp_shape(self, max_h: int, max_w: int) -> "_DeferredTileSource":
        h = min(max(0, int(max_h)), self.shape[0])
        w = min(max(0, int(max_w)), self.shape[1])
        if (h, w) == self.shape:
            return self
        clone = _DeferredTileSource.__new__(_DeferredTileSource)
        clone._arr = self._arr
        clone._ch = self._ch
        clone._y0 = self._y0
        clone._x0 = self._x0
        clone._step = self._step
        clone.shape = (h, w)
        return clone

    @property
    def is_dask(self) -> bool:
        return _is_dask_array(self._arr)

    @property
    def plane_partitions(self) -> int:
        if not _is_dask_array(self._arr):
            return 1
        n_parts = int(getattr(self._arr, "npartitions", 1))
        if self._ch is not None and getattr(self._arr, "ndim", 2) >= 3:
            c_blocks = len(self._arr.chunks[0]) if getattr(self._arr, "chunks", None) else 1
            return max(1, n_parts // max(1, c_blocks))
        return n_parts

    def slice_2d(self, sy0: int, sy1: int, sx0: int, sx1: int) -> Any:
        if sy1 <= sy0 or sx1 <= sx0:
            return np.empty((max(0, sy1 - sy0), max(0, sx1 - sx0)), dtype=self._arr.dtype)
        ay0 = self._y0 + sy0 * self._step
        ay1 = self._y0 + (sy1 - 1) * self._step + 1
        ax0 = self._x0 + sx0 * self._step
        ax1 = self._x0 + (sx1 - 1) * self._step + 1
        ys = slice(ay0, ay1, self._step) if self._step > 1 else slice(ay0, ay1)
        xs = slice(ax0, ax1, self._step) if self._step > 1 else slice(ax0, ax1)
        if self._ch is not None:
            return self._arr[self._ch, ys, xs]
        return self._arr[ys, xs]


def _read_patch(src: Any, dtype: Any, offset: int = 0) -> np.ndarray:
    """Materialize a 2D source slice as *dtype*, shifting positive label IDs by *offset*."""
    if isinstance(src, _DeferredTileSource):
        src = src.slice_2d(0, src.shape[0], 0, src.shape[1])
    if _is_dask_array(src):
        src = src.compute(scheduler="synchronous")
    out = np.asarray(src).astype(dtype, copy=bool(offset))
    if offset:
        out[out > 0] += np.asarray(offset, dtype=out.dtype)
    return out


def _read_patch_window(
    src: Any, sy0: int, sy1: int, sx0: int, sx1: int, dtype: Any, offset: int = 0
) -> np.ndarray:
    if isinstance(src, _DeferredTileSource):
        return _read_patch(src.slice_2d(sy0, sy1, sx0, sx1), dtype, offset)
    return _read_patch(src[sy0:sy1, sx0:sx1], dtype, offset)


class _MosaicSliceRouter:
    """O(1)-constructed 2D sliceable router backing ``da.from_array`` ``Blockwise`` graphs."""

    ndim = 2

    def __init__(
        self,
        shape: Tuple[int, int],
        dtype: Any,
        row_tops: List[int],
        col_lefts: List[int],
        cell_map: Dict[Tuple[int, int], MosaicCell],
    ) -> None:
        self.shape = (int(shape[0]), int(shape[1]))
        self.dtype = np.dtype(dtype)
        self._row_tops = list(row_tops)
        self._col_lefts = list(col_lefts)
        self._cell_map = dict(cell_map)

    def _fill_rect(self, by0: int, by1: int, bx0: int, bx1: int) -> np.ndarray:
        out = np.zeros((max(0, by1 - by0), max(0, bx1 - bx0)), dtype=self.dtype)
        if out.size == 0:
            return out
        r_lo = max(0, bisect_right(self._row_tops, by0) - 1)
        c_lo = max(0, bisect_right(self._col_lefts, bx0) - 1)
        for ri in range(r_lo, bisect_right(self._row_tops, by1 - 1)):
            for ci in range(c_lo, bisect_right(self._col_lefts, bx1 - 1)):
                cell = self._cell_map.get((ri, ci))
                if cell is None:
                    continue
                py0, px0, src, offset = cell
                y0, y1 = max(by0, py0), min(by1, py0 + int(src.shape[-2]))
                x0, x1 = max(bx0, px0), min(bx1, px0 + int(src.shape[-1]))
                if y1 > y0 and x1 > x0:
                    out[y0 - by0 : y1 - by0, x0 - bx0 : x1 - bx0] = _read_patch_window(
                        src,
                        y0 - py0,
                        y1 - py0,
                        x0 - px0,
                        x1 - px0,
                        self.dtype,
                        offset,
                    )
        return out

    def __getitem__(self, key: Any) -> Any:
        if not isinstance(key, tuple):
            key = (key, slice(None))
        elif len(key) == 0:
            return self._fill_rect(0, self.shape[0], 0, self.shape[1])
        elif len(key) == 1:
            key = (key[0], slice(None))
        ky, kx = key[0], key[1]
        squeeze_y = isinstance(ky, (int, np.integer))
        squeeze_x = isinstance(kx, (int, np.integer))
        if squeeze_y:
            iy = int(ky) + (self.shape[0] if int(ky) < 0 else 0)
            sy = slice(iy, iy + 1, 1)
        else:
            sy = ky
        if squeeze_x:
            ix = int(kx) + (self.shape[1] if int(kx) < 0 else 0)
            sx = slice(ix, ix + 1, 1)
        else:
            sx = kx
        y_idx = range(*sy.indices(self.shape[0]))
        x_idx = range(*sx.indices(self.shape[1]))
        if not y_idx or not x_idx:
            res = np.zeros((len(y_idx), len(x_idx)), dtype=self.dtype)
        elif sy.step in (None, 1) and sx.step in (None, 1):
            res = self._fill_rect(y_idx[0], y_idx[-1] + 1, x_idx[0], x_idx[-1] + 1)
        else:
            by0, by1 = min(y_idx[0], y_idx[-1]), max(y_idx[0], y_idx[-1]) + 1
            bx0, bx1 = min(x_idx[0], x_idx[-1]), max(x_idx[0], x_idx[-1]) + 1
            rect = self._fill_rect(by0, by1, bx0, bx1)
            res = rect[np.ix_([i - by0 for i in y_idx], [j - bx0 for j in x_idx])]
        if squeeze_y and squeeze_x:
            return res[0, 0]
        if squeeze_y:
            return res[0]
        if squeeze_x:
            return res[:, 0]
        return res


def _build_mosaic_router(
    shape: Tuple[int, int],
    dtype: Any,
    row_tops: List[int],
    col_lefts: List[int],
    cell_map: Dict[Tuple[int, int], MosaicCell],
) -> da.Array:
    """Lazy 2D mosaic level with O(1) Blockwise graph and 1024x1024 tile routing."""
    dt = np.dtype(dtype)
    router = _MosaicSliceRouter(shape, dt, row_tops, col_lefts, cell_map)
    return da.from_array(
        router,
        chunks=(min(_MOSAIC_TILE, max(1, int(shape[0]))), min(_MOSAIC_TILE, max(1, int(shape[1])))),
        asarray=False,
        fancy=False,
        meta=np.empty((0, 0), dtype=dt),
        name=f"iris-mosaic-{uuid.uuid4().hex}",
    )


def _blit_mosaic_level(
    shape: Tuple[int, int], dtype: Any, cells: List[MosaicCell]
) -> np.ndarray:
    """Contiguous in-RAM mosaic level built by blitting each core patch once."""
    canvas = np.zeros(shape, dtype=dtype)
    for py0, px0, src, offset in cells:
        h = min(int(src.shape[-2]), shape[0] - py0)
        w = min(int(src.shape[-1]), shape[1] - px0)
        if h > 0 and w > 0:
            canvas[py0 : py0 + h, px0 : px0 + w] = _read_patch_window(
                src, 0, h, 0, w, dtype, offset
            )
    return canvas


def _compute_fast_mask_max_id(mask_arr: Any, sub_df: Optional[pd.DataFrame] = None) -> int:
    """Compute an upper bound on cell IDs cleanly from sub_df + mask without full unique."""
    max_df = 0
    if sub_df is not None and not sub_df.empty and "ObjectNumber" in sub_df.columns:
        oid_num = pd.to_numeric(sub_df["ObjectNumber"], errors="coerce")
        m_val = oid_num.max()
        if pd.notna(m_val):
            max_df = int(m_val)
    if mask_arr is None or getattr(mask_arr, "size", 0) == 0:
        return max_df
    if max_df > 0:
        # Verify mask doesn't contain IDs beyond sub_df quickly when non-Dask or small
        if not _is_dask_array(mask_arr):
            return max(max_df, int(np.asarray(mask_arr).max()))
        if max(int(mask_arr.shape[-2]), int(mask_arr.shape[-1])) > 8192:
            return max_df
        raw_max = mask_arr.max().compute()
        return max(max_df, int(raw_max))
    raw_max = mask_arr.max()
    if hasattr(raw_max, "compute"):
        raw_max = raw_max.compute()
    return int(raw_max)


def _extract_tma_row_col(sample_name: str) -> Optional[Tuple[int, int]]:
    """Extract ``(row, col)`` integers from a TMA sample identifier via ``_TMA_COORD_RE``."""
    cleaned = _clean_sample_identifier(sample_name)
    m = _TMA_COORD_RE.search(cleaned) or _TMA_COORD_RE.search(str(sample_name))
    if m is None:
        return None
    rc = re.match(r"r(\d+)c(\d+)", m.group(1), re.IGNORECASE)
    if rc is None:
        return None
    return int(rc.group(1)), int(rc.group(2))


def _assign_tma_grid_rows_cols(sample_names: List[str]) -> List[Tuple[int, int]]:
    """Assign unified 2D ``(row, col)`` grid coordinates across TMA and non-TMA cohorts."""
    raw_coords = [_extract_tma_row_col(name) for name in sample_names]
    if any(rc is not None for rc in raw_coords):
        out: List[Tuple[int, int]] = []
        extra_row = 0
        for rc in raw_coords:
            if rc is not None:
                out.append(rc)
            else:
                out.append((999 + extra_row, 0))
                extra_row += 1
        return out
    if len(sample_names) > 4:
        n_cols = max(1, int(math.ceil(math.sqrt(len(sample_names)))))
        return [(idx // n_cols, idx % n_cols) for idx in range(len(sample_names))]
    return [(999 + idx, 0) for idx in range(len(sample_names))]


def _mask_nonzero_bounds_if_positive(
    mask_arr: Any, pad: int = 40
) -> Optional[Tuple[int, int, int, int]]:
    """Return ``(min_y, min_x, max_y, max_x)`` if *mask_arr* has positive labels, else ``None``."""
    arr = mask_arr[0] if isinstance(mask_arr, (list, tuple)) and mask_arr else mask_arr
    while arr is not None and hasattr(arr, "ndim") and arr.ndim > 2:
        arr = arr[0]
    if arr is None or not hasattr(arr, "shape") or len(arr.shape) < 2:
        return None
    h, w = int(arr.shape[-2]), int(arr.shape[-1])
    if h <= 0 or w <= 0:
        return None
    in_ram = isinstance(arr, np.ndarray)
    step = min(4, max(1, max(h, w) // 4096)) if in_ram else max(1, max(h, w) // 1024)

    def _row_col_hits(s: int) -> Tuple[np.ndarray, np.ndarray]:
        sub = np.asarray(arr[::s, ::s])
        pos = sub if sub.dtype.kind in "ub" else sub > 0
        rows = np.flatnonzero(pos.any(axis=1))
        if rows.size == 0:
            return rows, rows
        return rows, np.flatnonzero(pos[rows[0] : rows[-1] + 1].any(axis=0))

    ys, xs = _row_col_hits(step)
    if ys.size == 0 and in_ram and step > 1:
        step = 1
        ys, xs = _row_col_hits(1)
    if ys.size == 0:
        return None
    eff_pad = int(pad) + (step - 1)
    return (
        max(0, int(ys[0]) * step - eff_pad),
        max(0, int(xs[0]) * step - eff_pad),
        min(h, int(ys[-1]) * step + 1 + eff_pad),
        min(w, int(xs[-1]) * step + 1 + eff_pad),
    )


def _fast_mask_nonzero_bounds(mask_arr: Any, pad: int = 40) -> Tuple[int, int, int, int]:
    """Compute bounding box via 1D axis projections (striding large/Dask 2D masks)."""
    arr = mask_arr[0] if isinstance(mask_arr, (list, tuple)) and mask_arr else mask_arr
    while arr is not None and hasattr(arr, "ndim") and arr.ndim > 2:
        arr = arr[0]
    if arr is None or not hasattr(arr, "shape") or len(arr.shape) < 2:
        return 0, 0, 2000, 2000
    h, w = int(arr.shape[-2]), int(arr.shape[-1])
    if h <= 0 or w <= 0:
        return 0, 0, max(1, h), max(1, w)
    mb = _mask_nonzero_bounds_if_positive(arr, pad=pad)
    if mb is not None:
        return mb
    return 0, 0, h, w


def _is_large_lazy_mask(mask_arr: Any, max_eager_dim: int = 8192) -> bool:
    """Return True when *mask_arr* is a lazy Dask array too large for eager UI-thread scans."""
    arr = mask_arr[0] if isinstance(mask_arr, (list, tuple)) and mask_arr else mask_arr
    while arr is not None and hasattr(arr, "ndim") and arr.ndim > 2:
        arr = arr[0]
    if not _is_dask_array(arr) or not hasattr(arr, "shape") or len(arr.shape) < 2:
        return False
    return max(int(arr.shape[-2]), int(arr.shape[-1])) > max_eager_dim


def _has_positive_or_large_lazy_mask(mask_arr: Any) -> bool:
    if mask_arr is None:
        return False
    if _is_large_lazy_mask(mask_arr):
        return True
    return _mask_nonzero_bounds_if_positive(mask_arr, pad=0) is not None


def _compute_sample_content_bounds(
    sub_df: Optional[pd.DataFrame],
    mask_arr: Any,
    *,
    has_raster: bool,
    raster_h: int,
    raster_w: int,
    pad: int = 40,
    cyto_mask_arr: Any = None,
) -> Tuple[float, float, float, float]:
    """Compute ``(min_y, min_x, max_y, max_x)`` outer-edge content bounds in native sample coords."""
    rh = float(max(1, int(raster_h)))
    rw = float(max(1, int(raster_w)))
    f_pad = float(pad)
    mb_parts = [
        b
        for b in (
            (
                _mask_nonzero_bounds_if_positive(mask_arr, pad=pad)
                if mask_arr is not None and not _is_large_lazy_mask(mask_arr)
                else None
            ),
            (
                _mask_nonzero_bounds_if_positive(cyto_mask_arr, pad=pad)
                if (
                    cyto_mask_arr is not None
                    and cyto_mask_arr is not mask_arr
                    and not _is_large_lazy_mask(cyto_mask_arr)
                )
                else None
            ),
        )
        if b is not None
    ]
    mb_union: Optional[Tuple[int, int, int, int]] = (
        (
            min(b[0] for b in mb_parts),
            min(b[1] for b in mb_parts),
            max(b[2] for b in mb_parts),
            max(b[3] for b in mb_parts),
        )
        if mb_parts
        else None
    )
    if (
        sub_df is not None
        and not sub_df.empty
        and {"Pos_X", "Pos_Y"}.issubset(sub_df.columns)
    ):
        ys = pd.to_numeric(sub_df["Pos_Y"], errors="coerce").to_numpy(dtype=np.float64)
        xs = pd.to_numeric(sub_df["Pos_X"], errors="coerce").to_numpy(dtype=np.float64)
        fin = np.isfinite(ys) & np.isfinite(xs)
        if np.any(fin):
            min_y = float(np.min(ys[fin]))
            max_y = float(np.max(ys[fin]))
            min_x = float(np.min(xs[fin]))
            max_x = float(np.max(xs[fin]))
            if not has_raster:
                y0, x0 = min_y - f_pad, min_x - f_pad
                y1, x1 = max_y + f_pad, max_x + f_pad
                if y1 <= y0:
                    y1 = y0 + 1.0
                if x1 <= x0:
                    x1 = x0 + 1.0
                return (y0, x0, y1, x1)
            if max_y >= 0.0 and min_y < rh and max_x >= 0.0 and min_x < rw:
                y0 = max(0.0, min_y - f_pad)
                x0 = max(0.0, min_x - f_pad)
                y1 = min(rh, max_y + f_pad)
                x1 = min(rw, max_x + f_pad)
                if mb_union is not None:
                    y0, x0 = min(y0, float(mb_union[0])), min(x0, float(mb_union[1]))
                    y1, x1 = max(y1, float(mb_union[2])), max(x1, float(mb_union[3]))
                if y1 > y0 and x1 > x0:
                    return (y0, x0, y1, x1)
                return (0.0, 0.0, rh, rw)
    if mb_union is not None:
        y0_m, x0_m, y1_m, x1_m = mb_union
        if y1_m > y0_m and x1_m > x0_m:
            return (float(y0_m), float(x0_m), float(y1_m), float(x1_m))
    return (0.0, 0.0, rh, rw)


def _sync_sample_bbox_vertices(
    bbox_lyr: Any,
    sub_df: Optional[pd.DataFrame],
    mask_arr: Any,
    *,
    has_raster: bool,
    raster_h: int,
    raster_w: int,
) -> bool:
    """Update ``Bounds - {sample}`` polygon vertices when content bounds shift by >1e-4."""
    min_y, min_x, max_y, max_x = _compute_sample_content_bounds(
        sub_df,
        mask_arr,
        has_raster=has_raster,
        raster_h=raster_h,
        raster_w=raster_w,
    )
    new_verts = np.array(
        [[min_y, min_x], [min_y, max_x], [max_y, max_x], [max_y, min_x]],
        dtype=np.float64,
    )
    old_verts = (
        np.asarray(bbox_lyr.data[0], dtype=np.float64)
        if len(bbox_lyr.data) > 0
        else None
    )
    if (
        old_verts is None
        or old_verts.shape != new_verts.shape
        or not np.allclose(old_verts, new_verts, atol=1e-4)
    ):
        bbox_lyr.data = [new_verts]
        return True
    return False


def _build_label_pyramid_levels(mask_arr: Any, num_levels: int = 10) -> List[Any]:
    """Build multiscale label pyramid via loaders helper with clean fallback."""
    if mask_arr is None:
        return []
    if isinstance(mask_arr, (list, tuple)):
        return list(mask_arr)
    h, w = int(mask_arr.shape[-2]), int(mask_arr.shape[-1])
    eff_levels = max(
        int(num_levels),
        (int(math.ceil(math.log2(max(h, w) / 2048.0))) + 1) if max(h, w) > 2048 else 1,
    )
    pyr_fn = getattr(_iris_loaders, "build_multiscale_labels_pyramid", None)
    if callable(pyr_fn):
        try:
            pyr = pyr_fn(mask_arr, max_levels=eff_levels)
            if pyr:
                return list(pyr)
        except Exception:
            pass
    if max(h, w) <= 2048 or eff_levels <= 1:
        return [mask_arr]
    levels: List[Any] = [mask_arr]
    cur = mask_arr
    for _ in range(1, eff_levels):
        if max(int(cur.shape[-2]), int(cur.shape[-1])) <= 2048 or min(int(cur.shape[-2]), int(cur.shape[-1])) < 2:
            break
        cur = cur[::2, ::2]
        levels.append(cur)
    return levels


def _unpack_mask_entry(entry: Any) -> Tuple[Optional[Any], Optional[Any]]:
    """Return ``(nuclear, cytoplasm)`` masks from a pipeline dict or raw mask array."""
    if isinstance(entry, dict):
        return entry.get("nuclear"), entry.get("cytoplasm")
    return entry, None


def _parse_saved_boundary_polygons(
    saved: Dict[str, Any],
) -> Tuple[List[np.ndarray], List[np.ndarray]]:
    """Parse inclusion and interior hole polygons from a ``*_boundary.json`` payload."""
    raw_incl = saved.get("inclusion_polygons")
    incl_polys: List[np.ndarray] = []
    if isinstance(raw_incl, list) and raw_incl:
        incl_polys = [
            np.asarray(p, dtype=float)
            for p in raw_incl
            if p is not None and len(p) >= 3
        ]
    if not incl_polys and "vertices" in saved and saved["vertices"] is not None:
        verts = np.asarray(saved["vertices"], dtype=float)
        if len(verts) >= 3:
            incl_polys = [verts]
    raw_excl = saved.get("exclusion_polygons")
    excl_polys = (
        [
            np.asarray(p, dtype=float)
            for p in raw_excl
            if p is not None and len(p) >= 3
        ]
        if isinstance(raw_excl, list)
        else []
    )
    return incl_polys, excl_polys


def _rebase_maskless_core_df_and_shape(
    sub_df: Optional[pd.DataFrame],
    *,
    has_image: bool,
    has_mask: bool,
    img_h: int = 2000,
    img_w: int = 2000,
    pad: int = 40,
) -> Tuple[Optional[pd.DataFrame], int, int, float, float]:
    """Rebase disjoint slide-global maskless TMA core coordinates proportionally onto the core image."""
    if (
        has_mask
        or sub_df is None
        or sub_df.empty
        or not {"Pos_X", "Pos_Y"}.issubset(sub_df.columns)
    ):
        return sub_df, img_h, img_w, 0.0, 0.0

    ys = pd.to_numeric(sub_df["Pos_Y"], errors="coerce").to_numpy(dtype=np.float64)
    xs = pd.to_numeric(sub_df["Pos_X"], errors="coerce").to_numpy(dtype=np.float64)
    fin_mask = np.isfinite(ys) & np.isfinite(xs)
    if not np.any(fin_mask):
        return sub_df, img_h, img_w, 0.0, 0.0

    min_y = float(np.min(ys[fin_mask]))
    max_y = float(np.max(ys[fin_mask]))
    min_x = float(np.min(xs[fin_mask]))
    max_x = float(np.max(xs[fin_mask]))
    span_y = max_y - min_y
    span_x = max_x - min_x

    if not has_image:
        tile_h = max(64, int(np.ceil(span_y + 2.0 * float(pad))))
        tile_w = max(64, int(np.ceil(span_x + 2.0 * float(pad))))
        return sub_df, tile_h, tile_w, 0.0, 0.0

    is_disjoint = (
        min_x >= float(img_w)
        or min_y >= float(img_h)
        or max_x < 0.0
        or max_y < 0.0
    )
    if not (
        is_disjoint
        and span_x <= float(img_w) * 1.25
        and span_y <= float(img_h) * 1.25
    ):
        return sub_df, img_h, img_w, 0.0, 0.0

    off_y = 0.5 * (min_y + max_y) - 0.5 * float(img_h)
    off_x = 0.5 * (min_x + max_x) - 0.5 * float(img_w)
    rebased = sub_df.copy()
    rebased["Pos_Y"] = ys - off_y
    rebased["Pos_X"] = xs - off_x
    return rebased, img_h, img_w, off_y, off_x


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
        self._mosaic_row_tops: List[float] = []
        self._mosaic_col_lefts: List[float] = []
        self._mosaic_slot_grid: Dict[Tuple[int, int], str] = {}
        self._mosaic_slot_count: int = 0
        self._multi_load_seq: int = 0
        self._annotation_svc = getattr(ctx, "annotation_svc", None) or AnnotationService(ctx)
        self._color_svc = (
            getattr(ctx, "color_svc", None)
            or getattr(ctx, "color_service", None)
            or ColorService(ctx)
        )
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
        for attr in ("color_svc", "color_service"):
            svc = getattr(ctx, attr, None)
            if svc is not None and hasattr(svc, "celltype_colors"):
                svc.celltype_colors[t_clean] = hex_color
                svc.celltype_colors[t_low] = hex_color
        return hex_color

    def _resolve_active_source_df(self) -> Optional[pd.DataFrame]:
        """Return ``master_df`` when loaded, falling back to ``features_df`` when ``master_df is None``."""
        m_df = getattr(self.ctx.state, "master_df", None)
        if m_df is not None:
            return m_df
        return getattr(self.ctx.state, "features_df", None)

    @staticmethod
    def _resolve_effective_phenotype_col(sub_df: pd.DataFrame, preferred_col: str) -> str:
        """Resolve *preferred_col* or fall back to standard phenotype columns present in *sub_df*."""
        pref = str(preferred_col or "").strip()
        if pref and pref in sub_df.columns:
            return pref
        for cand in (
            "cell_type",
            "Verified_CellType",
            "HITL_Ensemble_CellType",
            "HITLEnsemble",
            "Manual_Gate",
            "Cluster",
            "Cellular_Neighborhood",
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

    def _resolve_soma_size_px(
        self,
        scale_val: float,
        *,
        prefer_auto_calibrated: bool = False,
    ) -> float:
        """Resolve continuous float soma diameter (px) respecting explicit user overrides."""
        ctx = self.ctx
        state = getattr(ctx, "state", None)
        is_cal = bool(getattr(state, "scale_calibrated", False))
        if getattr(state, "_centroid_size_user_set", False):
            raw = getattr(state, "centroid_point_size", None)
            if raw is not None:
                try:
                    return float(max(1.5, min(200.0, float(raw))))
                except (TypeError, ValueError):
                    pass
        if prefer_auto_calibrated or is_cal:
            return compute_calibrated_soma_size_px(scale_val, calibrated=is_cal)
        raw = getattr(state, "centroid_point_size", None)
        try:
            if raw is not None and float(raw) > 0:
                return float(raw)
        except (TypeError, ValueError):
            pass
        return compute_calibrated_soma_size_px(scale_val, calibrated=is_cal)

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
        soma_size = self._resolve_soma_size_px(scale_val, prefer_auto_calibrated=True)
        blending_mode = resolve_points_blending()
        legend_map = {
            ct: (type_colors.get(ct) or self._resolve_celltype_hex(ct))
            for ct in dict.fromkeys(ct for ct in cell_types_list if ct)
        }
        vis_map = self._resolve_phenotype_visible_map(legend_map.keys())
        if len(coords) > 0 and isinstance(face_rgba, np.ndarray) and face_rgba.ndim == 2:
            for row_i, ct_i in enumerate(cell_types_list):
                if not vis_map.get(ct_i, True):
                    face_rgba[row_i, 3] = 0.0
            face_arg = face_rgba

        xs = pd.to_numeric(sub_df["Pos_X"], errors="coerce").to_numpy(dtype=np.float64)
        ys = pd.to_numeric(sub_df["Pos_Y"], errors="coerce").to_numpy(dtype=np.float64)
        valid_xy = np.isfinite(xs) & np.isfinite(ys)
        if "ObjectNumber" in sub_df.columns:
            obj_ids = [
                int(v)
                for v in pd.to_numeric(sub_df.loc[valid_xy, "ObjectNumber"], errors="coerce")
                .fillna(0)
                .astype(np.int64)
                .tolist()
            ]
        else:
            obj_ids = list(range(1, len(coords) + 1))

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
                    "object_ids": obj_ids,
                    "phenotype_alpha": 0.5,
                    "_iris_phenotype_legend": legend_map,
                    "phenotype_visible": vis_map,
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
                if hasattr(existing, "current_size"):
                    existing.current_size = soma_size
                if hasattr(existing, "size"):
                    existing.size = soma_size
                if hasattr(existing, "blending"):
                    try:
                        existing.blending = blending_mode
                    except Exception:
                        existing.blending = "translucent"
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
                    existing.border_color = "transparent"
                if hasattr(existing, "border_width"):
                    existing.border_width = 0.05
                if hasattr(existing, "border_width_is_relative"):
                    existing.border_width_is_relative = True
                if hasattr(existing, "refresh"):
                    existing.refresh()
            except Exception:
                pass
            return existing

        pts_meta = {
            "sample_name": sample_name,
            "base_name": "Centroids",
            "layer_type": "centroids",
            "cell_phenotypes": cell_types_list,
            "object_ids": obj_ids,
            "phenotype_alpha": 0.5,
            "_iris_phenotype_legend": legend_map,
            "phenotype_visible": vis_map,
        }
        pts_kwargs = {
            "name": "Centroids",
            "size": soma_size,
            "face_color": face_arg,
            "border_color": "transparent",
            "border_width": 0.05,
            "border_width_is_relative": True,
            "opacity": 1.0,
            "visible": True,
            "scale": (scale_val, scale_val),
            "metadata": pts_meta,
        }
        try:
            pts = ctx.viewer.add_points(coords, blending=blending_mode, **pts_kwargs)
        except Exception:
            pts = ctx.viewer.add_points(coords, blending="translucent", **pts_kwargs)
        if hasattr(pts, "refresh"):
            try:
                pts.refresh()
            except Exception:
                pass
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

        master_df = self._resolve_active_source_df()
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
        *,
        consolidated: Optional[bool] = None,
    ) -> pd.DataFrame:
        """Create GPU-backed Points layers for a maskless sample."""
        ctx = self.ctx
        work_df = self._ensure_sample_object_numbers(sample_name, sub_df)
        if work_df.empty or ref_col not in work_df.columns:
            work_df["Image"] = sample_name
            return work_df

        use_consolidated = (
            bool(consolidated)
            if consolidated is not None
            else bool(getattr(ctx.state, "consolidate_maskless_centroids", False))
        )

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
        blending_mode = resolve_points_blending()

        if use_consolidated:
            pt_size = self._resolve_soma_size_px(scale_val, prefer_auto_calibrated=True)
            type_colors = {
                ct: self._resolve_celltype_hex(ct, fallback_idx=type_to_idx.get(ct, i))
                for i, ct in enumerate(unique_types)
            }
            coords = np.column_stack(
                [
                    pd.to_numeric(valid_df["Pos_Y"], errors="coerce").to_numpy(dtype=np.float64),
                    pd.to_numeric(valid_df["Pos_X"], errors="coerce").to_numpy(dtype=np.float64),
                ]
            )
            obj_ids = [
                int(v)
                for v in pd.to_numeric(valid_df["ObjectNumber"], errors="coerce")
                .fillna(0)
                .astype(np.int64)
                .tolist()
            ]
            phenos_list = valid_labels.tolist()
            vis_map = self._resolve_phenotype_visible_map(unique_types)
            face_rgba = np.array(
                [
                    hex_to_rgba_tuple(
                        type_colors.get(ct, "#CCCCCC"),
                        alpha=0.7 if vis_map.get(ct, True) else 0.0,
                    )
                    for ct in phenos_list
                ],
                dtype=np.float32,
            )
            c_kwargs = {
                "name": "Centroids",
                "size": float(pt_size),
                "face_color": face_rgba if len(coords) > 0 else [0.8, 0.8, 0.8, 0.7],
                "border_width": 0.05,
                "border_width_is_relative": True,
                "border_color": "transparent",
                "opacity": 1.0,
                "visible": True,
                "scale": (scale_val, scale_val),
                "translate": translation,
                "metadata": {
                    "sample_name": sample_name,
                    "base_name": "Centroids",
                    "layer_type": "centroids",
                    "representation": "centroid",
                    "object_ids": obj_ids,
                    "cell_phenotypes": phenos_list,
                    "_iris_phenotype_legend": dict(type_colors),
                    "phenotype_visible": vis_map,
                    "phenotype_alpha": 0.7,
                },
            }
            try:
                pts = ctx.viewer.add_points(coords, blending=blending_mode, **c_kwargs)
            except Exception:
                pts = ctx.viewer.add_points(coords, blending="translucent", **c_kwargs)
            try:
                pts.translate = translation
                if hasattr(pts, "refresh"):
                    pts.refresh()
            except Exception:
                pass
            bind_napari_layer_property_sync(
                pts,
                on_style_changed=getattr(ctx, "on_napari_layer_style_changed", None),
            )
            sample_layers.append(pts)
            self._register_layer(pts, "Centroids")
            lw = getattr(ctx, "legend_widget", None)
            if lw is not None and hasattr(lw, "add_ref_ct_row"):
                for ct_name, hex_c in type_colors.items():
                    if not any(r.name == ct_name for r in getattr(lw, "ref_ct_rows", ())):
                        lw.add_ref_ct_row(pts, ct_name, hex_c, layers=[pts])
                        self._added_master_legends.add(ct_name)
            work_df["Image"] = sample_name
            return work_df

        pt_size = self._resolve_soma_size_px(scale_val, prefer_auto_calibrated=False)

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

            pts_kw = {
                "name": type_name,
                "size": float(pt_size),
                "face_color": face_rgba,
                "border_width": 0.05,
                "border_width_is_relative": True,
                "border_color": "transparent",
                "opacity": 1.0,
                "visible": True,
                "scale": (scale_val, scale_val),
                "translate": translation,
                "metadata": {
                    "sample_name": sample_name,
                    "cell_type": type_name,
                    "base_name": type_name,
                    "layer_type": "phenotype",
                    "representation": "centroid",
                    "legend_color": hex_color,
                    "_iris_phenotype_legend": {type_name: hex_color},
                    "object_ids": obj_ids,
                    "cell_phenotypes": [type_name] * len(coords),
                    "phenotype_alpha": 0.5,
                },
            }
            try:
                pts = ctx.viewer.add_points(coords, blending=blending_mode, **pts_kw)
            except Exception:
                pts = ctx.viewer.add_points(coords, blending="translucent", **pts_kw)
            try:
                pts.current_face_color = rgba_single
                if hasattr(pts, "refresh"):
                    pts.refresh()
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
            (
                (
                    get_layer_type(lyr) == "phenotype"
                    and isinstance(getattr(lyr, "metadata", None), dict)
                    and lyr.metadata.get("representation") == "centroid"
                )
                or is_consolidated_centroid_layer(lyr)
            )
            for layers in getattr(ctx.state, "sample_layers_map", {}).values()
            for lyr in layers
        )
        if not has_centroid and getattr(ctx, "viewer", None) is not None:
            has_centroid = any(
                (
                    get_layer_type(lyr) == "phenotype"
                    and isinstance(getattr(lyr, "metadata", None), dict)
                    and lyr.metadata.get("representation") == "centroid"
                )
                or is_consolidated_centroid_layer(lyr)
                for lyr in getattr(ctx.viewer, "layers", [])
            )
        lw.set_centroid_mode_active(
            has_centroid,
            getattr(ctx.state, "centroid_point_size", 6),
        )

    def reset_mosaic_cache(self, *, cancel_in_flight: bool = False) -> None:
        """Clear cached Virtual Mosaic cores and slot geometry when switching datasets or modes."""
        if cancel_in_flight:
            self._multi_load_seq += 1
        self._mosaic_row_tops.clear()
        self._mosaic_col_lefts.clear()
        self._mosaic_slot_grid.clear()
        self._mosaic_slot_count = 0
        if hasattr(self, "_mosaic_cached_cores"):
            self._mosaic_cached_cores.clear()
        state = getattr(self.ctx, "state", None)
        if state is not None:
            if hasattr(state, "mosaic_core_slots"):
                state.mosaic_core_slots.clear()
            if hasattr(state, "mosaic_id_ranges"):
                state.mosaic_id_ranges.clear()

    def _should_use_virtual_mosaic(
        self,
        total_samples: int,
        n_channels: int = 0,
        total_megapixels: float = 0.0,
    ) -> bool:
        """Return True when TMA cores should be composited as a Virtual Dask Mosaic."""
        state = self.ctx.state
        mode = str(getattr(state, "tma_canvas_mode", "auto") or "auto").strip().lower()
        if mode == "virtual_mosaic":
            return True
        if mode == "per_sample":
            return False
        threshold = int(getattr(state, "virtual_mosaic_threshold", 16) or 16)
        n = int(total_samples)
        return n > threshold or (
            n >= 2 and (n * int(n_channels) > 24 or float(total_megapixels) > 16.0)
        )

    def resolve_mosaic_point(
        self, world_y: float, world_x: float
    ) -> Optional[Tuple[str, float, float]]:
        """Map mosaic world *(y, x)* to *(sample_name, local_y, local_x)* in O(1)/O(log N)."""
        slots = getattr(self.ctx.state, "mosaic_core_slots", None) or {}
        if not slots:
            return None
        scale_val = self._get_effective_scale()
        scale_val = scale_val if scale_val > 0 else 1.0
        py = float(world_y) / scale_val
        px = float(world_x) / scale_val

        if (
            self._mosaic_row_tops
            and self._mosaic_col_lefts
            and self._mosaic_slot_count == len(slots)
        ):
            ri = bisect_right(self._mosaic_row_tops, py) - 1
            ci = bisect_right(self._mosaic_col_lefts, px) - 1
            if ri < 0 or ci < 0:
                return None
            cand_name = self._mosaic_slot_grid.get((ri, ci))
            if cand_name is None:
                return None
            slot = slots.get(cand_name)
            if not isinstance(slot, dict):
                return None
            ty = float(slot.get("ty", 0.0))
            tx = float(slot.get("tx", 0.0))
            orig_y = float(slot.get("origin_y", 0.0))
            orig_x = float(slot.get("origin_x", 0.0))
            h = float(slot.get("h", 0.0))
            w = float(slot.get("w", 0.0))
            if ty <= py < ty + h and tx <= px < tx + w:
                return cand_name, py - ty + orig_y, px - tx + orig_x
            return None

        for s_name, slot in slots.items():
            if not isinstance(slot, dict):
                continue
            ty = float(slot.get("ty", 0.0))
            tx = float(slot.get("tx", 0.0))
            orig_y = float(slot.get("origin_y", 0.0))
            orig_x = float(slot.get("origin_x", 0.0))
            h = float(slot.get("h", 0.0))
            w = float(slot.get("w", 0.0))
            if ty <= py < ty + h and tx <= px < tx + w:
                return str(s_name), py - ty + orig_y, px - tx + orig_x
        return None

    def resolve_mosaic_label_id(
        self, global_id: int
    ) -> Optional[Tuple[str, int]]:
        """Resolve a global shifted mosaic label ID to *(sample_name, local_id)* in O(log N)."""
        ranges = getattr(self.ctx.state, "mosaic_id_ranges", None) or []
        gid = int(global_id)
        if gid <= 0 or not ranges:
            return None
        idx = bisect_right(ranges, (gid, 1 << 62, "")) - 1
        if idx < 0:
            return None
        start_gid, end_gid, sample_name = ranges[idx]
        if int(start_gid) <= gid <= int(end_gid):
            return str(sample_name), gid - (int(start_gid) - 1)
        return None

    @staticmethod
    def _compute_grid_slots_from_dims(
        core_dims: List[Dict[str, Any]],
        *,
        gap: int,
        align_step: int = 1,
        integer_grid: bool = False,
    ) -> Tuple[Dict[str, Dict[str, Any]], List[float], List[float], Dict[Tuple[int, int], str], int, int]:
        """Compute proportional TMA grid layout upfront before layer creation."""
        if not core_dims:
            return {}, [], [], {}, 0, 0
        use_int = bool(integer_grid or align_step > 1)
        names = [str(entry["name"]) for entry in core_dims]
        rc_list = _assign_tma_grid_rows_cols(names)
        parsed: List[Dict[str, Any]] = []
        for entry, (r, c) in zip(core_dims, rc_list):
            s_name = str(entry["name"])
            if use_int:
                h: float = float(max(1, int(round(float(entry["h"])))))
                w: float = float(max(1, int(round(float(entry["w"])))))
            else:
                h = max(1.0, float(entry["h"]))
                w = max(1.0, float(entry["w"]))
            parsed.append({"name": s_name, "r": r, "c": c, "h": h, "w": w})

        unique_rows = sorted({item["r"] for item in parsed})
        unique_cols = sorted({item["c"] for item in parsed})

        def _round_up(val: float, step: int) -> int:
            iv = int(round(val))
            if step <= 1:
                return iv
            return ((iv + step - 1) // step) * step

        if use_int:
            row_heights: Dict[int, float] = {
                r: float(_round_up(max(item["h"] for item in parsed if item["r"] == r), align_step))
                for r in unique_rows
            }
            col_widths: Dict[int, float] = {
                c: float(_round_up(max(item["w"] for item in parsed if item["c"] == c), align_step))
                for c in unique_cols
            }
            gap_aligned: float = float(
                _round_up(max(0, int(gap)), align_step) if align_step > 1 else max(0, int(gap))
            )
        else:
            row_heights = {
                r: float(max(item["h"] for item in parsed if item["r"] == r))
                for r in unique_rows
            }
            col_widths = {
                c: float(max(item["w"] for item in parsed if item["c"] == c))
                for c in unique_cols
            }
            gap_aligned = float(max(0, gap))

        row_tops: List[float] = []
        row_to_idx: Dict[int, int] = {}
        cur_y = 0.0
        for ri, r in enumerate(unique_rows):
            row_to_idx[r] = ri
            row_tops.append(float(cur_y))
            cur_y += row_heights[r] + (gap_aligned if ri < len(unique_rows) - 1 else 0.0)
        total_h = max(1, int(math.ceil(cur_y)))

        col_lefts: List[float] = []
        col_to_idx: Dict[int, int] = {}
        cur_x = 0.0
        for ci, c in enumerate(unique_cols):
            col_to_idx[c] = ci
            col_lefts.append(float(cur_x))
            cur_x += col_widths[c] + (gap_aligned if ci < len(unique_cols) - 1 else 0.0)
        total_w = max(1, int(math.ceil(cur_x)))

        slots: Dict[str, Dict[str, Any]] = {}
        slot_grid: Dict[Tuple[int, int], str] = {}
        for item in parsed:
            ri = row_to_idx[item["r"]]
            ci = col_to_idx[item["c"]]
            if use_int:
                pad_top_i = (int(row_heights[item["r"]]) - int(round(item["h"]))) // 2
                pad_left_i = (int(col_widths[item["c"]]) - int(round(item["w"]))) // 2
                if align_step > 1:
                    pad_top_i = (pad_top_i // align_step) * align_step
                    pad_left_i = (pad_left_i // align_step) * align_step
                pad_top_f = float(max(0, pad_top_i))
                pad_left_f = float(max(0, pad_left_i))
                ty = float(int(row_tops[ri]) + int(pad_top_f))
                tx = float(int(col_lefts[ci]) + int(pad_left_f))
            else:
                pad_top_f = max(0.0, (row_heights[item["r"]] - item["h"]) / 2.0)
                pad_left_f = max(0.0, (col_widths[item["c"]] - item["w"]) / 2.0)
                ty = float(row_tops[ri]) + pad_top_f
                tx = float(col_lefts[ci]) + pad_left_f
            slots[item["name"]] = {
                "ty": float(ty),
                "tx": float(tx),
                "h": float(item["h"]),
                "w": float(item["w"]),
                "row": item["r"],
                "col": item["c"],
                "ri": ri,
                "ci": ci,
                "row_h": row_heights[item["r"]],
                "col_w": col_widths[item["c"]],
                "cell_h": row_heights[item["r"]] + (gap_aligned if ri < len(unique_rows) - 1 else 0.0),
                "cell_w": col_widths[item["c"]] + (gap_aligned if ci < len(unique_cols) - 1 else 0.0),
                "pad_top": int(pad_top_f) if use_int else pad_top_f,
                "pad_left": int(pad_left_f) if use_int else pad_left_f,
            }
            slot_grid[(ri, ci)] = item["name"]

        return slots, row_tops, col_lefts, slot_grid, total_h, total_w

    def _sync_rebased_sample_coords_to_state(
        self,
        sample_name: str,
        *,
        img_h: int,
        img_w: int,
    ) -> None:
        """Sync slide-global rebased coordinates back into master_df and features_df."""
        state = getattr(self.ctx, "state", None)
        if state is None:
            return
        for attr_name, sync_fn_name in (
            ("master_df", "sync_master_anndata"),
            ("features_df", "sync_features_anndata"),
        ):
            target_df = getattr(state, attr_name, None)
            if target_df is None or not isinstance(target_df, pd.DataFrame) or target_df.empty:
                continue
            if not {"Pos_X", "Pos_Y"}.issubset(target_df.columns):
                try:
                    ensure_spatial_coordinates(target_df)
                except (ValueError, KeyError):
                    continue
            if "Image" not in target_df.columns:
                if not _is_single_sample_master_df(target_df):
                    continue
                matched_iloc = np.arange(len(target_df), dtype=np.intp)
            else:
                _ = get_sample_sub_df(target_df, sample_name)
                idx_entry = _get_df_sample_index_entry(target_df)
                matched_iloc = idx_entry["resolved"].get(str(sample_name).strip())
                if matched_iloc is None or matched_iloc.size == 0:
                    continue
            sub_slice = target_df.iloc[matched_iloc]
            rebased_slice, _, _, off_y, off_x = _rebase_maskless_core_df_and_shape(
                sub_slice,
                has_image=True,
                has_mask=False,
                img_h=img_h,
                img_w=img_w,
            )
            if (off_y != 0.0 or off_x != 0.0) and rebased_slice is not None:
                col_y = target_df.columns.get_loc("Pos_Y")
                col_x = target_df.columns.get_loc("Pos_X")
                target_df.iloc[matched_iloc, col_y] = rebased_slice["Pos_Y"].to_numpy(
                    dtype=np.float64
                )
                target_df.iloc[matched_iloc, col_x] = rebased_slice["Pos_X"].to_numpy(
                    dtype=np.float64
                )
                sync_fn = getattr(state, sync_fn_name, None)
                if callable(sync_fn):
                    try:
                        sync_fn()
                    except Exception:
                        pass

    def _resolve_sample_raster_info(
        self,
        sample_name: str,
        sample_layers: List[Any],
        mask: Any = None,
    ) -> Tuple[bool, int, int, bool]:
        """Resolve ``(has_raster, raster_h, raster_w, has_image)`` for *sample_name*."""
        ctx = self.ctx
        ms_imgs = getattr(ctx.state, "multi_sample_images", None) or {}
        raw_cand = ms_imgs.get(sample_name)
        if raw_cand is None and sample_name == getattr(ctx.state, "current_sample_name", None):
            raw_cand = getattr(ctx.state, "raw_image", None)
        ch_lyr = next((l for l in sample_layers if get_layer_type(l) == "channel"), None)
        has_image = raw_cand is not None or ch_lyr is not None
        raster_h, raster_w = 2000, 2000
        if raw_cand is not None and hasattr(raw_cand, "shape") and len(raw_cand.shape) >= 2:
            raster_h, raster_w = int(raw_cand.shape[-2]), int(raw_cand.shape[-1])
        elif ch_lyr is not None and getattr(ch_lyr, "data", None) is not None:
            cd = ch_lyr.data[0] if isinstance(ch_lyr.data, (list, tuple)) else ch_lyr.data
            if hasattr(cd, "shape") and len(cd.shape) >= 2:
                raster_h, raster_w = int(cd.shape[-2]), int(cd.shape[-1])
        elif mask is not None:
            md = mask[0] if isinstance(mask, (list, tuple)) and mask else mask
            if hasattr(md, "shape") and len(md.shape) >= 2:
                raster_h, raster_w = int(md.shape[-2]), int(md.shape[-1])
        has_raster = bool(has_image or mask is not None)
        return has_raster, raster_h, raster_w, has_image

    @staticmethod
    def _compute_mosaic_n_levels_and_step(
        core_list: List[Dict[str, Any]],
    ) -> Tuple[int, int]:
        """Return initial ``(n_levels, align_step)`` before grid layout."""
        avail_pyrs = [len(c["img_pyr"]) for c in core_list if c.get("img_pyr")]
        max_core_dim = max(
            max(int(c.get("full_h", c.get("h", 1))), int(c.get("full_w", c.get("w", 1))))
            for c in core_list
        )
        if avail_pyrs and min(avail_pyrs) > 1 and max_core_dim > 256:
            n_levels = min(12, min(avail_pyrs))
        elif max_core_dim > 2048:
            n_levels = min(12, max(1, int(math.ceil(math.log2(max_core_dim / 2048.0))) + 1))
        else:
            n_levels = 1
        # Whole-grid size also needs enough levels so coarsest overview stays <=2048 px.
        grid_dim = max_core_dim * int(math.ceil(math.sqrt(len(core_list))))
        if grid_dim > 2048:
            n_levels = max(n_levels, min(12, int(math.ceil(math.log2(grid_dim / 2048.0))) + 1))
        # Cap crop alignment step at 64 px so deep pyramids never over-pad small cores.
        align_step = min(64, 1 << max(0, n_levels - 1))
        return n_levels, align_step

    @staticmethod
    def _compute_mosaic_core_crop(
        core: Dict[str, Any],
        align_step: int,
    ) -> Tuple[float, float, int, int, Optional[Tuple[int, int, int, int]]]:
        """Compute ``(origin_y, origin_x, crop_h, crop_w, raster_crop_box)`` for a mosaic core."""
        full_h = int(core.get("full_h", core.get("h", 2000)))
        full_w = int(core.get("full_w", core.get("w", 2000)))
        has_image = bool(core.get("img_pyr"))
        primary_m = (
            core.get("nuc_mask")
            if core.get("nuc_mask") is not None
            else core.get("cyto_mask")
        )
        has_raster = bool(has_image or primary_m is not None)
        y0_f, x0_f, y1_f, x1_f = _compute_sample_content_bounds(
            core.get("sub_df"),
            primary_m,
            has_raster=has_raster,
            raster_h=full_h,
            raster_w=full_w,
            cyto_mask_arr=core.get("cyto_mask"),
        )
        if has_raster:
            step = max(1, int(align_step))
            y0 = max(0, (int(math.floor(y0_f)) // step) * step)
            x0 = max(0, (int(math.floor(x0_f)) // step) * step)
            y1 = min(
                full_h,
                ((max(y0 + 1, int(math.ceil(y1_f))) + step - 1) // step) * step,
            )
            x1 = min(
                full_w,
                ((max(x0 + 1, int(math.ceil(x1_f))) + step - 1) // step) * step,
            )
            if y1 <= y0:
                y0, y1 = 0, max(1, full_h)
            if x1 <= x0:
                x0, x1 = 0, max(1, full_w)
            return float(y0), float(x0), max(1, y1 - y0), max(1, x1 - x0), (y0, x0, y1, x1)
        crop_h = max(64, int(math.ceil(y1_f - y0_f)))
        crop_w = max(64, int(math.ceil(x1_f - x0_f)))
        return float(y0_f), float(x0_f), crop_h, crop_w, None

    def _resolve_phenotype_visible_map(self, types: Any) -> Dict[str, bool]:
        """Resolve per-phenotype visibility preferring live legend rows, then saved state."""
        ctx = self.ctx
        state = getattr(ctx, "state", None)
        saved_pvis = getattr(state, "phenotype_visible", None) or {}
        ps = getattr(state, "persistent_settings", None) or {}
        existing_vis: Dict[str, bool] = {}
        lw = getattr(ctx, "legend_widget", None)
        if lw is not None and hasattr(lw, "ref_ct_rows"):
            for row in lw.ref_ct_rows:
                existing_vis[str(getattr(row, "name", ""))] = bool(
                    row.checkbox.isChecked()
                )
        out: Dict[str, bool] = {}
        for ct in types:
            if ct in existing_vis:
                out[ct] = existing_vis[ct]
            elif ct in saved_pvis:
                out[ct] = bool(saved_pvis[ct])
            else:
                out[ct] = bool(ps.get(ct, {}).get("visible", True))
        return out

    def _add_consolidated_phenotype_layer(
        self,
        *,
        mask_or_pyramid: Any,
        df: pd.DataFrame,
        ref_col: str,
        type_colors: Dict[str, str],
        scale_val: float,
        layer_name: str,
        sample_name: Optional[str] = None,
        translation: Optional[Tuple[float, float]] = None,
        max_id_bound: Optional[int] = None,
        mosaic: bool = False,
        id_already_resolved: bool = False,
    ) -> Tuple[Optional[Any], pd.DataFrame, Dict[str, str]]:
        """Build ONE zero-copy DirectLabelColormap / lazy 1D-LUT Phenotypes Labels layer."""
        ctx = self.ctx
        levels = _build_label_pyramid_levels(mask_or_pyramid)
        if not levels:
            return None, df.copy(), {}
        mask_0 = levels[0]

        if id_already_resolved:
            resolved_df = df.copy()
        else:
            mapper = IrisPhenotypeMapper(
                mask_0,
                df,
                target_col=ref_col,
                max_id_bound=max_id_bound,
            )
            resolved_df = mapper.resolve_ids()
            if max_id_bound is None:
                max_id_bound = mapper._get_max_id_bound()

        if ref_col not in resolved_df.columns or "ObjectNumber" not in resolved_df.columns:
            return None, resolved_df, {}

        oids = pd.to_numeric(resolved_df["ObjectNumber"], errors="coerce").fillna(0).to_numpy(dtype=np.int64)
        cts_raw = resolved_df[ref_col]
        cts_arr = cts_raw.astype(object).where(cts_raw.notna(), "").astype(str).str.strip().to_numpy()

        cell_to_type: Dict[int, str] = {}
        type_hex_map: Dict[str, str] = {}
        for cid_raw, ct_val in zip(oids, cts_arr):
            cid = int(cid_raw)
            if cid <= 0 or not ct_val or ct_val.lower() in _NULL_STRINGS:
                continue
            cell_to_type[cid] = ct_val
            if ct_val not in type_hex_map:
                type_hex_map[ct_val] = (
                    type_colors.get(ct_val)
                    or self._resolve_celltype_hex(ct_val, fallback_idx=len(type_hex_map))
                )

        if not cell_to_type:
            return None, resolved_df, {}

        eff_max_id = max(int(max_id_bound or 0), max(cell_to_type.keys(), default=0))
        type_to_rgba: Dict[str, Tuple[float, float, float, float]] = {
            ct: hex_to_rgba_tuple(hx) for ct, hx in type_hex_map.items()
        }
        phenotype_visible = self._resolve_phenotype_visible_map(type_hex_map.keys())

        meta: Dict[str, Any] = {
            "layer_kind": "phenotype_labels",
            "layer_type": "phenotype",
            "base_name": "Phenotypes",
            "sample_name": sample_name,
            "mosaic": bool(mosaic),
            "cell_to_type": cell_to_type,
            "type_to_rgba": type_to_rgba,
            "phenotype_visible": phenotype_visible,
        }

        if eff_max_id < 65535:
            meta["id_mode"] = "direct"
            data_levels = levels
            data_dtype = getattr(mask_0, "dtype", None)
        else:
            meta["id_mode"] = "lut"
            sorted_types = sorted(type_hex_map.keys())
            type_to_code = {ct: idx for idx, ct in enumerate(sorted_types, start=1)}
            lut_arr = np.zeros(eff_max_id + 1, dtype=np.uint16)
            cid_arr = np.fromiter(cell_to_type.keys(), dtype=np.intp, count=len(cell_to_type))
            code_arr = np.fromiter(
                (type_to_code[ct] for ct in cell_to_type.values()),
                dtype=np.uint16,
                count=len(cell_to_type),
            )
            in_lut = (cid_arr > 0) & (cid_arr <= eff_max_id)
            if np.any(in_lut):
                lut_arr[cid_arr[in_lut]] = code_arr[in_lut]
            meta["type_to_code"] = type_to_code
            meta["lut_arr"] = lut_arr
            data_levels = [
                da.map_blocks(
                    _apply_lut_block,
                    _ensure_dask_2d(lvl),
                    lut=lut_arr,
                    dtype=np.uint16,
                    meta=np.empty((0, 0), dtype=np.uint16),
                )
                for lvl in levels
            ]
            data_dtype = np.uint16

        cmap = build_phenotype_direct_colormap(meta, data_dtype=data_dtype)
        is_ms = len(data_levels) > 1
        data_arg = data_levels if is_ms else data_levels[0]
        layer_visible = any(phenotype_visible.values())
        add_kwargs: Dict[str, Any] = {
            "name": layer_name,
            "opacity": 0.8,
            "visible": layer_visible,
            "blending": "translucent",
            "scale": (scale_val, scale_val),
            "metadata": meta,
        }
        if is_ms:
            add_kwargs["multiscale"] = True
        if translation is not None:
            add_kwargs["translate"] = translation
        if DirectLabelColormap is not None:
            add_kwargs["colormap"] = cmap
        else:
            add_kwargs["color"] = cmap

        lyr = ctx.viewer.add_labels(data_arg, **add_kwargs)
        try:
            lyr.contour = 0
        except Exception:
            pass
        update_phenotype_labels_colormap(lyr, sync_visibility=True)
        return lyr, resolved_df, type_hex_map

    def _register_phenotype_legend_rows(
        self,
        pheno_layers: List[Any],
        type_hex_map: Dict[str, str],
    ) -> None:
        """Create or update shared Legend phenotype rows referencing consolidated Labels layers."""
        ctx = self.ctx
        lw = getattr(ctx, "legend_widget", None)
        if lw is None or not type_hex_map or not pheno_layers:
            return
        rep_lyr = pheno_layers[0]
        existing_rows = {
            getattr(r, "name", ""): r
            for r in getattr(lw, "ref_ct_rows", ())
        }
        viewer_layers = set(getattr(ctx.viewer, "layers", ()))
        for ct_name in sorted(type_hex_map.keys()):
            hex_c = type_hex_map[ct_name]
            if ct_name not in existing_rows:
                if hasattr(lw, "add_ref_ct_row"):
                    lw.add_ref_ct_row(rep_lyr, ct_name, hex_c, layers=pheno_layers)
                self._added_master_legends.add(ct_name)
            else:
                row = existing_rows[ct_name]
                bound = [
                    l
                    for l in (getattr(row, "_bound_layers", ()) or ())
                    if l in viewer_layers
                ]
                seen = {id(l) for l in bound}
                for p_lyr in pheno_layers:
                    if id(p_lyr) not in seen:
                        bound.append(p_lyr)
                        seen.add(id(p_lyr))
                row._bound_layers = bound
                row._explicit_layers = True

    def _update_mosaic_phenotypes_on_canvas(self) -> None:
        """Refresh global Virtual Mosaic Phenotypes/Centroids layer from active table."""
        ctx = self.ctx
        source_df = self._resolve_active_source_df()
        if source_df is None or source_df.empty:
            return
        slots = getattr(ctx.state, "mosaic_core_slots", None) or {}
        if not slots:
            return

        ref_col = (
            self._get_combo_ref_text("").strip()
            or getattr(ctx.state, "selected_phenotype_col", "cell_type")
            or "cell_type"
        )
        scale_val = self._get_effective_scale()

        # Remove old phenotype and mosaic centroid layers in viewer
        old_phenos: List[Any] = []
        old_names: set[str] = set()
        for lyr in list(getattr(ctx.viewer, "layers", [])):
            meta = getattr(lyr, "metadata", None) or {}
            is_mosaic_centroids = (
                get_layer_type(lyr) == "centroids" and bool(meta.get("mosaic"))
            )
            if (
                is_phenotype_labels_layer(lyr)
                or get_layer_type(lyr) == "phenotype"
                or is_mosaic_centroids
            ):
                old_phenos.append(lyr)
                if is_phenotype_labels_layer(lyr):
                    old_names.update((meta.get("type_to_rgba") or {}).keys())
                elif is_mosaic_centroids:
                    old_names.update((meta.get("_iris_phenotype_legend") or {}).keys())
                else:
                    old_names.add(get_layer_base_name(lyr))
        for lyr in old_phenos:
            if lyr in ctx.viewer.layers:
                ctx.viewer.layers.remove(lyr)

        # Find global Nuclear Mask layer data
        nuc_lyr = next(
            (
                lyr
                for lyr in getattr(ctx.viewer, "layers", [])
                if (getattr(lyr, "metadata", None) or {}).get("mosaic")
                and get_layer_type(lyr) == "segmentation"
                and "nuclear" in str(getattr(lyr, "name", "")).lower()
            ),
            None,
        )
        global_dfs: List[pd.DataFrame] = []
        centroid_pts_list: List[np.ndarray] = []
        centroid_rgba_list: List[np.ndarray] = []
        centroid_pheno_list: List[str] = []
        centroid_sample_list: List[str] = []
        centroid_oid_list: List[int] = []
        eff_ref_col = ref_col
        all_type_colors: Dict[str, str] = {}
        max_global_id = 0
        cached_cores = getattr(self, "_mosaic_cached_cores", None) or {}
        ms_imgs = getattr(ctx.state, "multi_sample_images", None) or {}

        if cached_cores:
            _n_lvl_chk, align_step_chk = self._compute_mosaic_n_levels_and_step(
                list(cached_cores.values())
            )
            needs_mosaic_rebuild = False
            for s_name, c_entry in cached_cores.items():
                sub_chk = get_sample_sub_df(source_df, s_name)
                full_h_c = int(c_entry.get("full_h", c_entry.get("h", 2000)))
                full_w_c = int(c_entry.get("full_w", c_entry.get("w", 2000)))
                has_img_c = bool(s_name in ms_imgs or c_entry.get("img_pyr"))
                pm_c = (
                    c_entry.get("nuc_mask")
                    if c_entry.get("nuc_mask") is not None
                    else c_entry.get("cyto_mask")
                )
                has_pos_c = _has_positive_or_large_lazy_mask(pm_c)
                if not has_pos_c and not sub_chk.empty:
                    reb_chk, th_c, tw_c, off_yc, off_xc = _rebase_maskless_core_df_and_shape(
                        sub_chk,
                        has_image=has_img_c,
                        has_mask=False,
                        img_h=full_h_c,
                        img_w=full_w_c,
                    )
                    if off_yc != 0.0 or off_xc != 0.0:
                        self._sync_rebased_sample_coords_to_state(
                            s_name, img_h=full_h_c, img_w=full_w_c
                        )
                    sub_chk = (reb_chk if reb_chk is not None else sub_chk).copy()
                    if not has_img_c and pm_c is None:
                        c_entry["full_h"] = th_c
                        c_entry["full_w"] = tw_c
                c_entry["sub_df"] = sub_chk
                c_entry["ref_col_text"] = ref_col
                new_oy, new_ox, new_h, new_w, _ = self._compute_mosaic_core_crop(
                    c_entry, align_step_chk
                )
                cur_slot = slots.get(s_name) or {}
                if (
                    abs(new_oy - float(cur_slot.get("origin_y", 0.0))) > 1e-4
                    or abs(new_ox - float(cur_slot.get("origin_x", 0.0))) > 1e-4
                    or abs(float(new_h) - float(cur_slot.get("h", 0.0))) > 1e-4
                    or abs(float(new_w) - float(cur_slot.get("w", 0.0))) > 1e-4
                ):
                    needs_mosaic_rebuild = True
            if needs_mosaic_rebuild:
                self._on_samples_loaded_virtual_mosaic(
                    [], list(cached_cores.keys()), scale_val
                )
                return

        for s_name, slot in slots.items():
            sub_df = get_sample_sub_df(source_df, s_name)
            if sub_df.empty:
                continue
            eff_ref_col, s_colors = self._resolve_sample_phenotype_palette(sub_df, ref_col)
            all_type_colors.update(s_colors)
            mask = ctx.state.masks_map.get(s_name)
            if mask is None and s_name in cached_cores:
                c_entry = cached_cores[s_name]
                mask = (
                    c_entry.get("nuc_mask")
                    if c_entry.get("nuc_mask") is not None
                    else c_entry.get("cyto_mask")
                )
            id_off = int(slot.get("id_offset", 0))
            max_loc = int(slot.get("max_local_id", 0))
            if mask is not None:
                mapper = IrisPhenotypeMapper(
                    mask, sub_df, target_col=eff_ref_col, max_id_bound=max_loc or None
                )
                res_df = mapper.resolve_ids()
            else:
                has_img = bool(
                    s_name in ms_imgs
                    or (s_name in cached_cores and cached_cores[s_name].get("img_pyr"))
                )
                full_h_s = int(
                    cached_cores[s_name].get("full_h", slot.get("h", 2000))
                    if s_name in cached_cores
                    else slot.get("h", 2000)
                )
                full_w_s = int(
                    cached_cores[s_name].get("full_w", slot.get("w", 2000))
                    if s_name in cached_cores
                    else slot.get("w", 2000)
                )
                rebased_sub, _, _, off_ys, off_xs = _rebase_maskless_core_df_and_shape(
                    sub_df,
                    has_image=has_img,
                    has_mask=False,
                    img_h=full_h_s,
                    img_w=full_w_s,
                )
                if off_ys != 0.0 or off_xs != 0.0:
                    self._sync_rebased_sample_coords_to_state(
                        s_name, img_h=full_h_s, img_w=full_w_s
                    )
                res_df = (rebased_sub if rebased_sub is not None else sub_df).copy()
                if s_name in cached_cores:
                    cached_cores[s_name]["sub_df"] = res_df
            res_df["Image"] = s_name
            ctx.state.resolved_dfs[s_name] = res_df
            if mask is not None and nuc_lyr is not None and "ObjectNumber" in res_df.columns:
                g_df = res_df.copy()
                g_oids = (
                    pd.to_numeric(g_df["ObjectNumber"], errors="coerce")
                    .fillna(0)
                    .astype(np.int64)
                )
                g_df["ObjectNumber"] = np.where(g_oids > 0, g_oids + id_off, 0)
                if g_oids.gt(0).any():
                    max_global_id = max(
                        max_global_id, id_off + max(max_loc, int(g_oids.max()))
                    )
                global_dfs.append(g_df)
            elif (
                mask is None
                and {"Pos_X", "Pos_Y"}.issubset(res_df.columns)
                and eff_ref_col in res_df.columns
            ):
                xs = pd.to_numeric(res_df["Pos_X"], errors="coerce").to_numpy(
                    dtype=np.float64
                )
                ys = pd.to_numeric(res_df["Pos_Y"], errors="coerce").to_numpy(
                    dtype=np.float64
                )
                valid = np.isfinite(xs) & np.isfinite(ys)
                if np.any(valid):
                    off_y_slot = float(slot.get("ty", slot.get("offset_y", 0.0))) - float(
                        slot.get("origin_y", 0.0)
                    )
                    off_x_slot = float(slot.get("tx", slot.get("offset_x", 0.0))) - float(
                        slot.get("origin_x", 0.0)
                    )
                    pts = np.column_stack([ys[valid] + off_y_slot, xs[valid] + off_x_slot])
                    centroid_pts_list.append(pts)
                    cts = (
                        res_df[eff_ref_col]
                        .astype(object)
                        .where(res_df[eff_ref_col].notna(), "Unassigned")
                        .astype(str)
                        .to_numpy()[valid]
                    )
                    rgba_arr = np.array(
                        [
                            hex_to_rgba_tuple(s_colors.get(ct, "#CCCCCC"), 0.7)
                            for ct in cts
                        ],
                        dtype=np.float32,
                    )
                    centroid_rgba_list.append(rgba_arr)
                    centroid_pheno_list.extend(cts.tolist())
                    centroid_sample_list.extend([s_name] * len(cts))
                    centroid_oid_list.extend(_centroid_object_ids(res_df, valid))

        new_names: set[str] = set()
        lw = getattr(ctx, "legend_widget", None)
        if nuc_lyr is not None and global_dfs:
            combined_g_df = _concat_dfs_safe(global_dfs)
            p_lyr, _, hex_map = self._add_consolidated_phenotype_layer(
                mask_or_pyramid=nuc_lyr.data,
                df=combined_g_df,
                ref_col=eff_ref_col,
                type_colors=all_type_colors,
                scale_val=scale_val,
                layer_name="Phenotypes",
                sample_name=None,
                translation=None,
                max_id_bound=max_global_id,
                mosaic=True,
                id_already_resolved=True,
            )
            if p_lyr is not None:
                self._register_layer(p_lyr, "Phenotypes")
                new_names.update(hex_map.keys())
                if lw is not None and hasattr(lw, "suspend_refresh"):
                    with lw.suspend_refresh():
                        if not centroid_pts_list:
                            for obs in sorted(old_names - new_names):
                                lw.remove_row(obs)
                                self._added_master_legends.discard(obs)
                        self._register_phenotype_legend_rows([p_lyr], hex_map)
                else:
                    if lw is not None and not centroid_pts_list:
                        for obs in sorted(old_names - new_names):
                            if hasattr(lw, "remove_row"):
                                lw.remove_row(obs)
                            self._added_master_legends.discard(obs)
                    self._register_phenotype_legend_rows([p_lyr], hex_map)

        if centroid_pts_list:
            c_pts = np.vstack(centroid_pts_list)
            c_rgba = np.vstack(centroid_rgba_list)
            pt_sz = self._resolve_soma_size_px(scale_val, prefer_auto_calibrated=True)
            blending_mode = resolve_points_blending()
            legend_map = {
                ct: str(all_type_colors.get(ct) or self._resolve_celltype_hex(ct))
                for ct in dict.fromkeys(ct for ct in centroid_pheno_list if ct)
            }
            c_vis_map = self._resolve_phenotype_visible_map(legend_map.keys())
            if len(c_rgba) == len(centroid_pheno_list) and any(
                not v for v in c_vis_map.values()
            ):
                for row_i, ct_i in enumerate(centroid_pheno_list):
                    if not c_vis_map.get(ct_i, True):
                        c_rgba[row_i, 3] = 0.0
            c_kw = {
                "name": "Centroids",
                "size": float(pt_sz),
                "face_color": c_rgba,
                "border_width": 0.05,
                "border_width_is_relative": True,
                "border_color": "transparent",
                "visible": any(c_vis_map.values()) if c_vis_map else True,
                "scale": (scale_val, scale_val),
                "metadata": {
                    "base_name": "Centroids",
                    "layer_type": "centroids",
                    "representation": "centroid",
                    "cell_phenotypes": centroid_pheno_list,
                    "_iris_phenotype_legend": legend_map,
                    "phenotype_visible": c_vis_map,
                    "phenotype_alpha": 0.7,
                    "mosaic": True,
                    "consolidated_mosaic_centroids": True,
                    "sample_names": centroid_sample_list,
                    "object_ids": centroid_oid_list,
                    "phenotype_col": eff_ref_col,
                },
            }
            try:
                c_lyr = ctx.viewer.add_points(c_pts, blending=blending_mode, **c_kw)
            except Exception:
                c_lyr = ctx.viewer.add_points(c_pts, blending="translucent", **c_kw)
            if hasattr(c_lyr, "refresh"):
                try:
                    c_lyr.refresh()
                except Exception:
                    pass
            self._register_layer(c_lyr, "Centroids")
            new_names.update(legend_map.keys())
            if lw is not None:
                if hasattr(lw, "suspend_refresh"):
                    with lw.suspend_refresh():
                        for obs in sorted(old_names - new_names):
                            lw.remove_row(obs)
                            self._added_master_legends.discard(obs)
                        if not global_dfs:
                            self._register_phenotype_legend_rows([c_lyr], legend_map)
                else:
                    for obs in sorted(old_names - new_names):
                        if hasattr(lw, "remove_row"):
                            lw.remove_row(obs)
                        self._added_master_legends.discard(obs)
                    if not global_dfs:
                        self._register_phenotype_legend_rows([c_lyr], legend_map)
        elif not global_dfs and old_names and lw is not None and hasattr(lw, "remove_row"):
            for obs in sorted(old_names):
                lw.remove_row(obs)
                self._added_master_legends.discard(obs)

        all_dfs = [ctx.state.resolved_dfs[sn] for sn in slots.keys() if sn in ctx.state.resolved_dfs]
        if all_dfs:
            ctx.state.current_mapped_df = _concat_dfs_safe(all_dfs)
        self._sync_centroid_legend_mode()

    def refresh_canvas_after_coordinate_reconcile(self, *, has_raster: bool) -> None:
        """Refresh canvas overlays and re-layout sample bounds after unit/scale reconciliation."""
        ctx = self.ctx
        source_df = self._resolve_active_source_df()
        if source_df is None or source_df.empty:
            return
        cached_cores = getattr(self, "_mosaic_cached_cores", None)
        if getattr(ctx.state, "mosaic_core_slots", None) and cached_cores:
            for s_name, c_entry in list(cached_cores.items()):
                sub = get_sample_sub_df(source_df, s_name)
                has_img = bool(c_entry.get("img_pyr"))
                pm = (
                    c_entry.get("nuc_mask")
                    if c_entry.get("nuc_mask") is not None
                    else c_entry.get("cyto_mask")
                )
                has_m = _has_positive_or_large_lazy_mask(pm)
                full_h_c = int(c_entry.get("full_h", c_entry.get("h", 2000)))
                full_w_c = int(c_entry.get("full_w", c_entry.get("w", 2000)))
                rebased_sub, th, tw, off_yc, off_xc = _rebase_maskless_core_df_and_shape(
                    sub,
                    has_image=has_img,
                    has_mask=has_m,
                    img_h=full_h_c,
                    img_w=full_w_c,
                )
                if off_yc != 0.0 or off_xc != 0.0:
                    self._sync_rebased_sample_coords_to_state(
                        s_name, img_h=full_h_c, img_w=full_w_c
                    )
                c_entry["sub_df"] = rebased_sub
                if not has_img and pm is None:
                    c_entry["full_h"] = th
                    c_entry["full_w"] = tw
            self._on_samples_loaded_virtual_mosaic(
                [], list(cached_cores.keys()), self._get_effective_scale()
            )
            return

        updated_any_bounds = False
        for sn, s_layers in list(ctx.state.sample_layers_map.items()):
            bbox_lyr = next(
                (l for l in s_layers if getattr(l, "name", "") == f"Bounds - {sn}"),
                None,
            )
            if bbox_lyr is None:
                continue
            mask = ctx.state.masks_map.get(sn)
            if mask is None and sn == getattr(ctx.state, "current_sample_name", None):
                mask = getattr(ctx.state, "current_mask", None)
            has_mask_s = _has_positive_or_large_lazy_mask(mask)
            has_rast_s, rast_h_s, rast_w_s, has_img_s = self._resolve_sample_raster_info(
                sn, s_layers, mask
            )
            sub = get_sample_sub_df(source_df, sn)
            if (
                sub.empty
                and len(ctx.state.sample_layers_map) == 1
                and _is_single_sample_master_df(source_df)
            ):
                sub = source_df.copy()
            if not has_mask_s and not sub.empty:
                rebased_sub, _, _, off_ys, off_xs = _rebase_maskless_core_df_and_shape(
                    sub,
                    has_image=has_img_s,
                    has_mask=False,
                    img_h=rast_h_s,
                    img_w=rast_w_s,
                )
                if off_ys != 0.0 or off_xs != 0.0:
                    self._sync_rebased_sample_coords_to_state(
                        sn, img_h=rast_h_s, img_w=rast_w_s
                    )
                if rebased_sub is not None:
                    sub = rebased_sub
            if _sync_sample_bbox_vertices(
                bbox_lyr,
                sub,
                mask if has_mask_s else None,
                has_raster=has_rast_s,
                raster_h=rast_h_s,
                raster_w=rast_w_s,
            ):
                updated_any_bounds = True
        if updated_any_bounds and (len(ctx.state.sample_layers_map) > 1 or not has_raster):
            self.align_samples_on_canvas(list(ctx.state.sample_layers_map.keys()))

        self.update_phenotypes_on_canvas()

    def update_phenotypes_on_canvas(self) -> None:
        """Refresh phenotype overlay layers across canvas samples from active table."""
        ctx = self.ctx
        source_df = self._resolve_active_source_df()
        if source_df is None or source_df.empty:
            return
        if getattr(ctx.state, "mosaic_core_slots", None):
            self._update_mosaic_phenotypes_on_canvas()
            return
        if (
            not ctx.state.sample_layers_map
            and not getattr(ctx.state, "file_map", None)
            and getattr(ctx.state, "current_sample_name", None)
        ):
            ctx.state.sample_layers_map[str(ctx.state.current_sample_name)] = []

        ref_col = (
            self._get_combo_ref_text("").strip()
            or getattr(ctx.state, "selected_phenotype_col", "cell_type")
            or "cell_type"
        )
        scale_val = self._get_effective_scale()
        removed_pheno_names: set[str] = set()
        removed_any_centroids = False
        updated_any_bounds = False
        any_sample_has_raster = False

        for sample_name, sample_layers in list(ctx.state.sample_layers_map.items()):
            mask = ctx.state.masks_map.get(sample_name)
            if mask is None and sample_name == getattr(ctx.state, "current_sample_name", None):
                mask = getattr(ctx.state, "current_mask", None)
            has_mask = _has_positive_or_large_lazy_mask(mask)
            has_rast_s, img_h_s, img_w_s, has_img_for_sample = self._resolve_sample_raster_info(
                sample_name, sample_layers, mask
            )
            if has_rast_s:
                any_sample_has_raster = True

            sub_df = get_sample_sub_df(source_df, sample_name)
            if (
                sub_df.empty
                and len(ctx.state.sample_layers_map) == 1
                and _is_single_sample_master_df(source_df)
            ):
                sub_df = source_df.copy()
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
                eff_ref_col = self._resolve_effective_phenotype_col(sub_df, ref_col)
                if not {"Pos_X", "Pos_Y"}.issubset(sub_df.columns) or eff_ref_col not in sub_df.columns:
                    continue
                rebased_df, _, _, off_ys, off_xs = _rebase_maskless_core_df_and_shape(
                    sub_df,
                    has_image=has_img_for_sample,
                    has_mask=False,
                    img_h=img_h_s,
                    img_w=img_w_s,
                )
                if off_ys != 0.0 or off_xs != 0.0:
                    self._sync_rebased_sample_coords_to_state(
                        sample_name, img_h=img_h_s, img_w=img_w_s
                    )
                sub_df = rebased_df if rebased_df is not None else sub_df

            if bbox_lyr is not None and _sync_sample_bbox_vertices(
                bbox_lyr,
                sub_df,
                mask if has_mask else None,
                has_raster=has_rast_s,
                raster_h=img_h_s,
                raster_w=img_w_s,
            ):
                updated_any_bounds = True

            if not has_mask:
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
                    eff_ref_col,
                    scale_val,
                    translation,
                )
                ctx.state.resolved_dfs[sample_name] = resolved_df
                continue

            # Masked mode: resolve consistent palette, upsert Centroids + binary phenotype overlays
            eff_ref_col, type_colors = self._resolve_sample_phenotype_palette(
                sub_df, ref_col
            )
            if eff_ref_col not in sub_df.columns:
                continue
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
                l
                for l in list(sample_layers)
                if get_layer_type(l) == "phenotype" or is_phenotype_labels_layer(l)
            ]
            for l in layers_to_remove:
                if is_phenotype_labels_layer(l):
                    p_meta = getattr(l, "metadata", None) or {}
                    removed_pheno_names.update((p_meta.get("type_to_rgba") or {}).keys())
                else:
                    l_base = get_layer_base_name(l)
                    if l_base:
                        removed_pheno_names.add(l_base)
                if l in ctx.viewer.layers:
                    ctx.viewer.layers.remove(l)
                if l in sample_layers:
                    sample_layers.remove(l)

            # Check and add consolidated Phenotypes Labels layer via IrisPhenotypeMapper
            p_lyr, resolved_df, hex_map = self._add_consolidated_phenotype_layer(
                mask_or_pyramid=mask,
                df=sub_df,
                ref_col=eff_ref_col,
                type_colors=type_colors,
                scale_val=scale_val,
                layer_name=f"[{sample_name}] Phenotypes",
                sample_name=sample_name,
                translation=translation,
            )
            if p_lyr is not None:
                sample_layers.append(p_lyr)
                self._register_layer(p_lyr, "Phenotypes")
                all_p_lyrs = [
                    l
                    for s_lyrs in ctx.state.sample_layers_map.values()
                    for l in s_lyrs
                    if is_phenotype_labels_layer(l)
                ]
                if p_lyr not in all_p_lyrs:
                    all_p_lyrs.append(p_lyr)
                self._register_phenotype_legend_rows(all_p_lyrs, hex_map)
                iris_log(
                    "IRIS-Viewer",
                    "TMA",
                    f"Mapped {len(hex_map)} phenotype(s) into consolidated Labels layer for '{sample_name}'.",
                )

            # Update the resolved dataframes cache for analytics/export
            resolved_df["Image"] = sample_name
            ctx.state.resolved_dfs[sample_name] = resolved_df

        if updated_any_bounds and (
            len(ctx.state.sample_layers_map) > 1 or not any_sample_has_raster
        ):
            self.align_samples_on_canvas(list(ctx.state.sample_layers_map.keys()))

        # Remove shared legend rows only if no remaining sample still renders that phenotype
        if removed_pheno_names:
            active_phenotypes: set[str] = set()
            for layers in ctx.state.sample_layers_map.values():
                for l in layers:
                    if is_phenotype_labels_layer(l):
                        active_phenotypes.update(
                            ((getattr(l, "metadata", None) or {}).get("type_to_rgba") or {}).keys()
                        )
                    elif get_layer_type(l) == "phenotype":
                        active_phenotypes.add(get_layer_base_name(l))
            lw = getattr(ctx, "legend_widget", None)
            added = getattr(ctx, "added_legend_entries", None)
            for obs_name in sorted(removed_pheno_names - active_phenotypes):
                if lw is not None and hasattr(lw, "remove_row"):
                    lw.remove_row(obs_name)
                if hasattr(self, "_added_master_legends"):
                    self._added_master_legends.discard(obs_name)
                if added is not None and hasattr(added, "discard"):
                    added.discard(obs_name)

        if removed_any_centroids:
            still_has_centroids = any(
                get_layer_type(l) == "centroids" or getattr(l, "name", "") == "Centroids"
                for layers in ctx.state.sample_layers_map.values()
                for l in layers
            )
            if not still_has_centroids:
                lw = getattr(ctx, "legend_widget", None)
                if lw is not None and hasattr(lw, "remove_row"):
                    lw.remove_row("Centroids")
                self._added_master_legends.discard("Centroids")

        self._sync_centroid_legend_mode()
        if getattr(ctx.state, "outer_contour_enabled", False) and callable(
            getattr(ctx, "refresh_outer_contours", None)
        ):
            ctx.refresh_outer_contours()

        color_svc = (
            getattr(ctx, "color_svc", None)
            or getattr(ctx, "color_service", None)
            or self._color_svc
        )
        if color_svc is not None and hasattr(color_svc, "refresh_phenotype_linked_layers"):
            color_svc.refresh_phenotype_linked_layers()

        if hasattr(ctx.state, "sync_master_anndata") and getattr(
            ctx.state, "master_adata", None
        ) is not None:
            try:
                ctx.state.sync_master_anndata()
            except Exception:
                pass
        if (
            ctx.state.master_df is None
            and hasattr(ctx.state, "sync_features_anndata")
            and getattr(ctx.state, "features_adata", None) is not None
        ):
            try:
                ctx.state.sync_features_anndata()
            except Exception:
                pass

        # Rebuild the unified mapped DataFrame
        all_dfs = [ctx.state.resolved_dfs[sn] for sn in ctx.state.sample_layers_map.keys() if sn in ctx.state.resolved_dfs]
        if all_dfs:
            ctx.state.current_mapped_df = _concat_dfs_safe(all_dfs)

        if getattr(ctx, "expression_widget", None) is not None:
            active_df = (
                source_df
                if (source_df is not None and not source_df.empty)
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
                source_df
                if (source_df is not None and not source_df.empty)
                else ctx.state.current_mapped_df
            )
            if active_df is not None and not active_df.empty:
                ctx.phenotyper_panel.set_data(
                    df=active_df,
                    markers=ctx.state.markers,
                )

    # Add Samples to Canvas

    def add_samples_to_canvas(
        self,
        sample_names: List[str],
        *,
        on_finished: Optional[Callable[[], None]] = None,
    ) -> None:
        """
        Load image + mask + annotations for each sample in the list and
        add them to the napari canvas.  Runs pixel I/O in a thread worker.
        """
        ctx = self.ctx
        if not sample_names:
            self._finish_comparison_loading()
            if callable(on_finished):
                on_finished()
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
                self._finish_comparison_loading()
                if callable(on_finished):
                    on_finished()
                return
            names_to_check = list(ctx.state.sample_layers_map.keys()) + pending_names

        file_map_snap = dict(getattr(ctx.state, "file_map", {}) or {})
        sources_snap = getattr(ctx.state, "sample_sources", None) or {}
        sel_indices_snap = getattr(ctx.state, "selected_channel_indices", None)
        sel_indices_map_snap = dict(
            getattr(ctx.state, "selected_channel_indices_map", None) or {}
        )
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
            conflict = validate_directory_sample_sources(
                sources_to_check, sel_indices_snap
            )
            if conflict is not None:
                self._finish_comparison_loading()
                _show_source_conflict_warning(ctx, conflict)
                return

        # Cancel any in-flight single-sample worker before assembling multi-sample canvas
        img_svc_pre = getattr(ctx, "image_svc", None)
        if img_svc_pre is not None and hasattr(img_svc_pre, "_sample_load_seq"):
            img_svc_pre._sample_load_seq += 1

        # Transition cleanly from Single-Sample browse mode into Multi-Sample TMA mode
        if transitioning_from_single:
            ctx.viewer.layers.clear()
            self._clear_legend_entries()
            if hasattr(ctx.state, "close_open_pyramids"):
                ctx.state.close_open_pyramids()
            ctx.state.sample_layers_map.clear()
            ctx.state.masks_map.clear()
            ctx.state.segmentation_results.clear()
            ctx.state.active_segmentation_method = None
            ctx.state.disagreement_report = None
            ctx.state.disagreement_heatmap = None
            ctx.state.preview_roi_bbox = None
            ctx.state.raw_image = None
            ctx.state.raw_image_pyramid.clear()
            self.reset_mosaic_cache(cancel_in_flight=False)
            ctx.state.current_mask = None
            ctx.state.cytoplasm_mask = None

        sample_names = pending_names

        if (
            not bool(getattr(ctx.state, "scale_calibrated", False))
            or bool(getattr(ctx.state, "scale_placeholder_from_table", False))
        ) and not bool(getattr(ctx.state, "scale_user_overridden", False)):
            img_svc = getattr(ctx, "image_svc", None)
            apply_mpp_fn = getattr(img_svc, "_apply_detected_pixel_size_um", None)
            if callable(apply_mpp_fn):
                for sn_probe in sample_names:
                    probe_src = sources_to_check.get(sn_probe) or file_map_snap.get(
                        sn_probe
                    )
                    if probe_src is None:
                        continue
                    try:
                        p_meta = probe_panel_metadata(
                            probe_src,
                            directory=getattr(ctx.state, "image_dir", None),
                            scan_directory=False,
                        )
                        if p_meta and p_meta.get("pixel_size_um") is not None:
                            apply_mpp_fn(p_meta.get("pixel_size_um"))
                    except Exception:
                        pass
                    break
        reconcile_fn = getattr(ctx, "reconcile_annotation_coordinates", None)
        if (
            callable(reconcile_fn)
            and getattr(ctx.state, "master_df", None) is not None
            and sources_to_check
        ):
            reconcile_fn()

        scale_val = self._get_effective_scale()
        markers_snap   = list(ctx.state.markers)
        use_mosaic = self._should_use_virtual_mosaic(
            len(names_to_check), n_channels=len(markers_snap)
        )
        lazy_inactive = use_mosaic or len(sample_names) > 4
        init_vis_idx = {
            i
            for i, vis in enumerate(
                _initial_channel_visibility(
                    markers_snap, getattr(ctx.state, "persistent_settings", None)
                )
            )
            if vis
        } or {0}

        # Snapshot everything the worker needs to avoid Qt calls in the thread
        # (get_sample_sub_df returns per-sample copies, so the source DF is never copied whole).
        master_df_snap = self._resolve_active_source_df()
        if master_df_snap is not None and "Image" in master_df_snap.columns:
            _get_df_sample_index_entry(master_df_snap)
        ref_col_text = self._get_combo_ref_text()
        saved_mask_index_snap = {
            str(k): dict(v)
            for k, v in (getattr(ctx.state, "saved_mask_index", {}) or {}).items()
            if isinstance(v, dict)
        }
        image_dir_snap = getattr(ctx.state, "image_dir", None)
        saved_masks_dir_snap = getattr(ctx.state, "saved_masks_dir", None)
        active_method_snap = getattr(ctx.state, "active_segmentation_method", None)
        use_custom_loader = load_multichannel_tiff is not _iris_loaders.load_multichannel_tiff
        pyr_loader_fn = (
            None
            if use_custom_loader
            else getattr(_iris_loaders, "load_multichannel_tiff_pyramid", None)
        )

        load_seq = self._multi_load_seq + 1
        self._multi_load_seq = load_seq

        @thread_worker
        def _load_all():
            n_total = len(sample_names)
            if master_df_snap is not None and "Image" in master_df_snap.columns:
                _get_df_sample_index_entry(master_df_snap)
            rep_indices = (
                set(range(n_total))
                if n_total <= 3
                else {0, n_total // 2, n_total - 1}
            )

            def _load_one(idx_and_name):
                idx, sample_name = idx_and_name
                img_path = file_map_snap.get(sample_name)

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

                has_saved_masks = (
                    sample_name in saved_mask_index_snap
                    or (
                        saved_masks_dir_snap is not None
                        and (Path(saved_masks_dir_snap) / sample_name).is_dir()
                    )
                    or (
                        image_dir_snap is not None
                        and (Path(image_dir_snap) / "iris_masks" / sample_name).is_dir()
                    )
                )
                if img_path is None and sub_df.empty and not has_saved_masks:
                    return None

                img_data = []
                raw = None
                pyr = None
                overview_2x: Dict[int, np.ndarray] = {}
                ov_box: Optional[Tuple[int, int, int, int]] = None
                sample_sel = sel_indices_map_snap.get(sample_name)
                if img_path is not None and Path(img_path).exists():
                    img_path = Path(img_path)
                    if callable(pyr_loader_fn):
                        try:
                            try:
                                pyr, _ch_names = pyr_loader_fn(
                                    img_path,
                                    max_virtual_levels=10,
                                    preserve_rgb=False,
                                    compute_contrast=False,
                                    selected_channels=sample_sel,
                                    materialize_overviews=False,
                                    scan_directory=False,
                                )
                            except TypeError:
                                pyr, _ch_names = pyr_loader_fn(
                                    img_path, max_virtual_levels=10
                                )
                                if sample_sel is not None and pyr:
                                    orig_stores = list(
                                        getattr(pyr, "_zarr_stores", ()) or ()
                                    )
                                    pyr = [lvl[sample_sel] for lvl in pyr]
                                    if orig_stores and pyr:
                                        try:
                                            pyr[0]._zarr_stores = orig_stores
                                        except Exception:
                                            pass
                            if pyr:
                                raw = pyr[0]
                        except Exception:
                            pyr = None
                    if raw is None:
                        raw, _n_ch = load_multichannel_tiff(img_path)
                        if sample_sel is not None:
                            raw = raw[sample_sel]
                        pyr = [raw]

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
                    load_inactive_pipelines=not lazy_inactive,
                )

                if raw is not None:
                    h0, w0 = int(raw.shape[-2]), int(raw.shape[-1])
                    use_ms_chan = bool(pyr is not None and len(pyr) > 1 and max(h0, w0) > 2048)
                    is_rep = idx in rep_indices
                    n_img_ch = int(raw.shape[0])
                    nuc_w, cyto_w, _, _ = self._resolve_active_masks_for_item(
                        merged_pipelines, mask_channels, active_method_snap
                    )
                    prim_w = nuc_w if nuc_w is not None else cyto_w
                    by0, bx0, by1, bx1 = _compute_sample_content_bounds(
                        sub_df,
                        prim_w,
                        has_raster=True,
                        raster_h=h0,
                        raster_w=w0,
                        cyto_mask_arr=cyto_w,
                    )
                    oy0 = max(0, (int(math.floor(by0)) // 16) * 16)
                    ox0 = max(0, (int(math.floor(bx0)) // 16) * 16)
                    oy1 = min(h0, ((max(oy0 + 1, int(math.ceil(by1))) + 15) // 16) * 16)
                    ox1 = min(w0, ((max(ox0 + 1, int(math.ceil(bx1))) + 15) // 16) * 16)
                    if oy1 <= oy0:
                        oy0, oy1 = 0, max(1, h0)
                    if ox1 <= ox0:
                        ox0, ox1 = 0, max(1, w0)
                    ov_box = (oy0, ox0, oy1, ox1)
                    crop_area = (oy1 - oy0) * (ox1 - ox0)
                    will_mosaic = use_mosaic or (
                        n_total >= 2
                        and (n_total * n_img_ch > 24 or (crop_area / 1e6) * n_total > 16.0)
                    )
                    pre_read_2x = bool(
                        will_mosaic
                        and (crop_area / 4.0) * n_total <= _MOSAIC_RAM_LEVEL_MAX_PIXELS
                    )

                    aligned_markers = _iris_loaders._align_channel_names(markers_snap, n_img_ch)
                    eff_vis_idx = set(init_vis_idx)
                    if any(i >= len(markers_snap) for i in range(n_img_ch)):
                        eff_vis_idx = {
                            i
                            for i, vis in enumerate(
                                _initial_channel_visibility(
                                    aligned_markers,
                                    getattr(ctx.state, "persistent_settings", None),
                                    is_rgb=bool(getattr(pyr, "is_rgb", False)),
                                )
                            )
                            if vis
                        } or {0}

                    for i, m in enumerate(aligned_markers):
                        chan_data = [lvl[i] for lvl in pyr] if use_ms_chan else raw[i]
                        clims = None
                        if i in eff_vis_idx and pre_read_2x:
                            lvl1 = pyr[1] if pyr is not None and len(pyr) > 1 else None
                            if (
                                lvl1 is not None
                                and abs(int(lvl1.shape[-2]) - h0 / 2.0) <= 1.0
                                and abs(int(lvl1.shape[-1]) - w0 / 2.0) <= 1.0
                            ):
                                src_2x = lvl1[i, oy0 // 2 : -(-oy1 // 2), ox0 // 2 : -(-ox1 // 2)]
                            else:
                                src_2x = raw[i, oy0:oy1:2, ox0:ox1:2]
                            if _is_dask_array(src_2x):
                                src_2x = src_2x.compute(scheduler="synchronous")
                            overview_2x[i] = np.asarray(src_2x)
                        if i in eff_vis_idx and is_rep:
                            if i in overview_2x:
                                clims = compute_channel_contrast_limits(overview_2x[i])
                            else:
                                step_h = max(1, (oy1 - oy0) // 512)
                                step_w = max(1, (ox1 - ox0) // 512)
                                small_chan = raw[i, oy0:oy1:step_h, ox0:ox1:step_w]
                                clims = compute_channel_contrast_limits(small_chan)
                        img_data.append((m, chan_data, clims))

                if isinstance(qc_bundle, dict):
                    if pyr is not None:
                        qc_bundle["image_pyramid"] = pyr
                    if ov_box is not None:
                        qc_bundle["content_crop_box"] = ov_box
                    if img_data and overview_2x:
                        qc_bundle["overview_2x"] = overview_2x
                        if ov_box is not None:
                            qc_bundle["overview_2x_box"] = ov_box

                return (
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

            max_workers = min(8, max(1, len(sample_names)))
            if max_workers <= 1:
                loaded_list = [_load_one((0, sample_names[0]))]
            else:
                with ThreadPoolExecutor(max_workers=max_workers) as pool:
                    loaded_list = list(pool.map(_load_one, enumerate(sample_names)))

            results = [item for item in loaded_list if item is not None]

            # Share representative contrast limits; hidden channels stay None for lazy hydration
            shared_clims: Dict[str, List[float]] = {}
            for item in results:
                for m, _c_data, clims in item[1]:
                    if clims is None or len(clims) < 2:
                        continue
                    lo, hi = float(clims[0]), float(clims[1])
                    if m not in shared_clims:
                        shared_clims[m] = [lo, hi]
                    else:
                        shared_clims[m][0] = min(shared_clims[m][0], lo)
                        shared_clims[m][1] = max(shared_clims[m][1], hi)
            for item in results:
                img_list = item[1]
                for idx_c, (m, c_data, clims) in enumerate(img_list):
                    if clims is None and m in shared_clims:
                        img_list[idx_c] = (m, c_data, list(shared_clims[m]))

            return results

        def _close_result_pyramids(items: Any) -> None:
            for it in items or ():
                if not isinstance(it, (list, tuple)):
                    continue
                cand_list = []
                if len(it) > 5 and it[5] is not None:
                    cand_list.append(it[5])
                if len(it) > 9 and isinstance(it[9], dict) and it[9].get("image_pyramid") is not None:
                    cand_list.append(it[9]["image_pyramid"])
                for cand in cand_list:
                    close_fn = getattr(cand, "close_stores", None)
                    if callable(close_fn):
                        try:
                            close_fn()
                        except Exception:
                            pass
                    for st in getattr(cand, "_zarr_stores", ()) or ():
                        st_close = getattr(st, "close", None)
                        if callable(st_close):
                            try:
                                st_close()
                            except Exception:
                                pass

        def _on_loaded(results, seq: int = load_seq):
            if seq != self._multi_load_seq:
                _close_result_pyramids(results)
                self._finish_comparison_loading()
                return
            self._on_samples_loaded(results, sample_names, scale_val)
            self._finish_comparison_loading()
            if callable(on_finished):
                on_finished()

        def _on_error(exc: Exception, seq: int = load_seq):
            if seq != self._multi_load_seq:
                return
            log_error("IRIS-Viewer", "TMA", f"Failed to load multi-sample canvas: {exc}")
            self._finish_comparison_loading()
            cw = getattr(ctx, "control_widget", None)
            if cw is not None:
                QMessageBox.critical(
                    cw,
                    "Multi-Sample Load Error",
                    f"Failed to load multi-sample canvas:\n{exc}",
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
            active_workers = getattr(ctx, "active_workers", None)
            if active_workers is not None:
                active_workers.append(worker)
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
        img_path: Optional[Path],
        image_dir: Optional[Path],
        saved_masks_dir: Optional[Path],
        saved_mask_index: Dict[str, Dict[str, Path]],
        active_method: Optional[str],
        load_inactive_pipelines: bool = True,
    ) -> tuple[
        list,
        Dict[str, Dict[str, Optional[np.ndarray]]],
        Optional[np.ndarray],
        Optional[np.ndarray],
        Dict[str, Any],
    ]:
        """Load iris_masks pipelines, companion ``_mask.tiff``, and Artifact QC data for *sample_name*."""
        img_parent: Optional[Path] = Path(img_path).parent if img_path is not None else None
        base_dir: Optional[Path] = (
            Path(image_dir)
            if image_dir is not None
            else img_parent
        )
        if base_dir is None and saved_masks_dir is None and not saved_mask_index.get(sample_name):
            return (
                [],
                {},
                None,
                None,
                {"annotated_mask": None, "region_annotations": [], "region_classes": []},
            )

        mask_path: Optional[Path] = None
        if img_parent is not None:
            cand_mp = img_parent / f"{sample_name}_mask.tiff"
            if not cand_mp.exists():
                alt_tif = img_parent / f"{sample_name}_mask.tif"
                if alt_tif.exists():
                    cand_mp = alt_tif
            mask_path = cand_mp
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
                else (get_default_mask_root(base_dir) if base_dir is not None else None)
            )
            sample_entries = dict(saved_mask_index.get(sample_name, {}))
            if not sample_entries and (base_dir is not None or mask_root is not None):
                discovered = discover_saved_masks_in_directory(base_dir, mask_root=mask_root)
                sample_entries = dict(discovered.get(sample_name, {}))
            preferred_pipeline = (
                active_method
                if (active_method and active_method in sample_entries)
                else (
                    FINAL_CURATED_MASK_NAME
                    if FINAL_CURATED_MASK_NAME in sample_entries
                    else None
                )
            )
            pipe_kw: Dict[str, Any] = (
                {"pipeline_names": [preferred_pipeline]}
                if (not load_inactive_pipelines and preferred_pipeline)
                else {}
            )
            loaded_seg = (
                load_saved_sample_masks(
                    base_dir,
                    sample_name,
                    mask_root=mask_root,
                    **pipe_kw,
                )
                if (base_dir is not None or mask_root is not None)
                else {}
            )
            if (
                not loaded_seg
                and saved_masks_dir is None
                and img_parent is not None
                and base_dir != img_parent
            ):
                loaded_seg = load_saved_sample_masks(
                    img_parent,
                    sample_name,
                    mask_root=get_default_mask_root(img_parent),
                    **pipe_kw,
                )

            for p_name, p_path in sample_entries.items():
                if not load_inactive_pipelines and p_name != preferred_pipeline and loaded_seg:
                    continue
                if p_name not in loaded_seg and p_path is not None and Path(p_path).is_file():
                    res = load_saved_pipeline_mask(Path(p_path))
                    if res.get("nuclear") is not None or res.get("cytoplasm") is not None:
                        loaded_seg[p_name] = res

            store_saved_mask = loaded_seg.pop("Saved Mask", None)
            for p_name, p_res in loaded_seg.items():
                nuc_res, cyto_res = _unpack_mask_entry(p_res)
                if nuc_res is not None or cyto_res is not None:
                    named_pipelines[p_name] = (
                        p_res
                        if isinstance(p_res, dict)
                        else {"nuclear": nuc_res, "cytoplasm": cyto_res}
                    )

            if base_dir is not None or mask_root is not None:
                excl_mask, cls_map = load_exclusion_mask_for_sample(
                    base_dir, sample_name, mask_root=mask_root
                )
            if (
                excl_mask is None
                and saved_masks_dir is None
                and img_parent is not None
                and base_dir != img_parent
            ):
                excl_mask, cls_map = load_exclusion_mask_for_sample(
                    img_parent,
                    sample_name,
                    mask_root=get_default_mask_root(img_parent),
                )

            ann_mask_classes: List[Dict[str, Any]] = []
            if base_dir is not None or mask_root is not None:
                ann_mask, ann_mask_classes = load_annotated_regions_mask_for_sample(
                    base_dir, sample_name, mask_root=mask_root
                )
            if (
                ann_mask is None
                and saved_masks_dir is None
                and img_parent is not None
                and base_dir != img_parent
            ):
                ann_mask, ann_mask_classes = load_annotated_regions_mask_for_sample(
                    img_parent,
                    sample_name,
                    mask_root=get_default_mask_root(img_parent),
                )
            if ann_mask_classes:
                loaded_classes.extend(ann_mask_classes)

            ann_file_classes: List[Dict[str, Any]] = []
            if base_dir is not None or mask_root is not None:
                region_anns, ann_file_classes = load_region_annotations_for_sample(
                    base_dir, sample_name, mask_root=mask_root
                )
            if (
                not region_anns
                and not ann_file_classes
                and saved_masks_dir is None
                and img_parent is not None
                and base_dir != img_parent
            ):
                region_anns, ann_file_classes = load_region_annotations_for_sample(
                    img_parent,
                    sample_name,
                    mask_root=get_default_mask_root(img_parent),
                )
            if ann_file_classes:
                loaded_classes.extend(ann_file_classes)

            if not loaded_classes:
                for cand_root in (
                    mask_root,
                    (
                        get_default_mask_root(img_parent)
                        if (saved_masks_dir is None and img_parent is not None)
                        else None
                    ),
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
        if store_saved_mask is not None:
            # The store already decoded <sample>_mask.tiff; never decompress it twice.
            companion_entry = store_saved_mask
        elif mask_path is not None and mask_path.exists():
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
        elif img_path is not None:
            for sfx in ("_segmentation_mask.tiff", "_segmentation_mask.tif"):
                seg_mask_path = Path(img_path).with_name(f"{sample_name}{sfx}")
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
            comp_nuc, comp_cyto = _unpack_mask_entry(companion_entry)
            if comp_nuc is not None or comp_cyto is not None:

                def _same(a: Any, b: Any) -> bool:
                    return b is None or (
                        a is not None and a.shape == b.shape and np.array_equal(a, b)
                    )

                # Duplicate only when BOTH nuclear and cytoplasm planes match.
                is_dup = any(
                    _same(p_nuc, comp_nuc) and _same(p_cyto, comp_cyto)
                    for p_nuc, p_cyto in map(_unpack_mask_entry, merged_pipelines.values())
                )
                if not is_dup:
                    merged_pipelines["Saved Mask"] = (
                        companion_entry
                        if isinstance(companion_entry, dict)
                        else {"nuclear": comp_nuc, "cytoplasm": comp_cyto}
                    )

        for p_key, p_entry in list(merged_pipelines.items()):
            p_nuc, p_cyto = _unpack_mask_entry(p_entry)
            merged_pipelines[p_key] = {
                **(p_entry if isinstance(p_entry, dict) else {}),
                "nuclear": _downcast_label_mask(p_nuc),
                "cytoplasm": _downcast_label_mask(p_cyto),
            }

        mask_channels: list = []
        chosen_name = self._select_active_pipeline_name(merged_pipelines, active_method)
        if chosen_name is not None:
            chosen = merged_pipelines[chosen_name]
            nuc_c, cyto_c = _unpack_mask_entry(chosen)
            has_nuc = _has_positive_or_large_lazy_mask(nuc_c)
            has_cyto = _has_positive_or_large_lazy_mask(cyto_c)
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
        nuc_c, cyto_c = _unpack_mask_entry(chosen)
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

    @staticmethod
    def _unpack_loaded_item(item: Any) -> tuple:
        """Normalize 6-, 7-, 9-, or 10-tuple sample loader payloads."""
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

        if isinstance(img_data, (np.ndarray, da.Array)) or (
            not isinstance(img_data, (list, tuple))
            and hasattr(img_data, "ndim")
            and hasattr(img_data, "shape")
        ):
            raw_arr = img_data
            if int(getattr(raw_arr, "ndim", 0)) == 2:
                raw_arr = raw_arr[None, ...]
            if raw is None:
                raw = raw_arr
            if (
                isinstance(mask_channels, (list, tuple))
                and mask_channels
                and all(isinstance(ch, str) for ch in mask_channels)
            ):
                ch_names = [str(ch) for ch in mask_channels]
                mask_channels = []
            else:
                ch_names = [f"Ch_{idx + 1}" for idx in range(int(raw_arr.shape[0]))]
            converted_img_data = []
            h_img, w_img = int(raw_arr.shape[-2]), int(raw_arr.shape[-1])
            step_h = max(1, h_img // 500)
            step_w = max(1, w_img // 500)
            for ch_idx in range(int(raw_arr.shape[0])):
                ch_name = ch_names[ch_idx] if ch_idx < len(ch_names) else f"Ch_{ch_idx + 1}"
                ch_2d = raw_arr[ch_idx]
                sample_2d = ch_2d[::step_h, ::step_w]
                if hasattr(sample_2d, "compute"):
                    sample_2d = sample_2d.compute()
                converted_img_data.append(
                    (ch_name, ch_2d, compute_channel_contrast_limits(sample_2d))
                )
            img_data = converted_img_data

        return (
            sample_name,
            img_data,
            mask_channels,
            sub_df,
            ref_col_text,
            raw,
            saved_seg_dict or {},
            excl_mask,
            cls_map,
            qc_bundle if isinstance(qc_bundle, dict) else {},
        )

    @staticmethod
    def _resolve_active_masks_for_item(
        saved_seg_dict: Dict[str, Any],
        mask_channels: list,
        active_method: Optional[str],
    ) -> Tuple[Optional[Any], Optional[Any], Optional[str], list]:
        """Resolve active (nuclear, cytoplasm, active_pipeline_name, mask_list)."""
        if saved_seg_dict:
            chosen_name = MultiSampleService._select_active_pipeline_name(
                saved_seg_dict, active_method
            )
            if chosen_name is not None:
                entry = saved_seg_dict[chosen_name]
                raw_nuc, raw_cyto = _unpack_mask_entry(entry)
                has_nuc = _has_positive_or_large_lazy_mask(raw_nuc)
                has_cyto = _has_positive_or_large_lazy_mask(raw_cyto)
                active_nuc = raw_nuc if has_nuc else (raw_cyto if has_cyto else raw_nuc)
                active_cyto = raw_cyto if has_nuc else None
                m_list: list = []
                if active_nuc is not None:
                    m_list.append(active_nuc)
                    if active_cyto is not None:
                        m_list.append(active_cyto)
                return active_nuc, active_cyto, chosen_name, m_list
        if mask_channels:
            active_nuc = mask_channels[0]
            active_cyto = mask_channels[1] if len(mask_channels) > 1 else None
            return active_nuc, active_cyto, None, list(mask_channels)
        return None, None, None, []

    def _sync_qc_bundle_and_state(
        self,
        sample_name: str,
        sub_df: pd.DataFrame,
        raw: Any,
        saved_seg_dict: Dict[str, Any],
        qc_bundle: Dict[str, Any],
        loaded_pipeline_samples: List[str],
    ) -> Tuple[Optional[Any], Optional[Any]]:
        """Persist DF, images, pipeline dict, and QC region annotations into ctx.state."""
        ctx = self.ctx
        ctx.state.resolved_dfs[sample_name] = sub_df
        if raw is not None:
            ctx.state.multi_sample_images[sample_name] = raw
            if hasattr(ctx.state, "register_open_pyramid"):
                ctx.state.register_open_pyramid(raw)
        if isinstance(qc_bundle, dict) and qc_bundle.get("image_pyramid") is not None:
            if hasattr(ctx.state, "register_open_pyramid"):
                ctx.state.register_open_pyramid(qc_bundle["image_pyramid"])
        if saved_seg_dict:
            ctx.state.batch_results[sample_name] = {
                p_name: (
                    p_val
                    if isinstance(p_val, dict)
                    else {"nuclear": p_val, "cytoplasm": None}
                )
                for p_name, p_val in saved_seg_dict.items()
            }
            loaded_pipeline_samples.append(sample_name)

        loaded_qc_classes = qc_bundle.get("region_classes") if qc_bundle else None
        loaded_region_anns = qc_bundle.get("region_annotations") if qc_bundle else None
        loaded_ann_mask = qc_bundle.get("annotated_mask") if qc_bundle else None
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
        return loaded_ann_mask, loaded_region_anns

    def _sync_loaded_pipeline_panels(
        self, loaded_pipeline_samples: List[str]
    ) -> None:
        """Sync active sample segmentation pipelines into Disagreement and Seg panels."""
        ctx = self.ctx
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
                if any(arr is not None for arr in _unpack_mask_entry(r))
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

        seg_panel = getattr(ctx, "segmentation_panel", None)
        if seg_panel is not None and hasattr(seg_panel, "sync_sample_scope"):
            all_s = sorted(
                set(ctx.state.file_map.keys()) | set(ctx.state.sample_layers_map.keys())
            )
            active_s = list(ctx.state.sample_layers_map.keys())
            seg_panel.sync_sample_scope(all_s, active_samples=active_s)

    def _bind_first_visible_hydration(
        self, layer: Any, hydrate_fn: Callable[[Any], None]
    ) -> None:
        """Run *hydrate_fn(layer)* once, the first time *layer* is (or becomes) visible."""

        def _on_visible(_event: Any = None) -> None:
            meta = layer.metadata
            if not layer.visible or meta.get("_iris_hydrated"):
                return
            meta["_iris_hydrated"] = True
            try:
                hydrate_fn(layer)
            except Exception as exc:
                log_warn("IRIS-Viewer", "TMA", f"Lazy hydration failed for {layer.name}: {exc}")

        layer.events.visible.connect(_on_visible)
        _on_visible()

    @staticmethod
    def _hydrate_pending_contrast(layer: Any) -> None:
        """Replace dtype placeholder contrast limits with foreground limits from the coarsest level."""
        placeholder = layer.metadata.pop("_iris_pending_clims", None)
        if placeholder is None or [float(v) for v in layer.contrast_limits] != list(placeholder):
            return
        src = layer.data[-1] if getattr(layer, "multiscale", False) else layer.data
        step = max(1, max(int(src.shape[-2]), int(src.shape[-1])) // 1024)
        small = src[::step, ::step]
        if _is_dask_array(small):
            small = small.compute()
        layer.contrast_limits = compute_channel_contrast_limits(np.asarray(small))

    def _preset_camera_for_extent(self, world_h: float, world_w: float) -> None:
        """Pre-fit unlocked camera zoom/center to *(world_h, world_w)* before adding multiscale layers."""
        viewer = getattr(self.ctx, "viewer", None)
        cam = getattr(viewer, "camera", None)
        if cam is None or not bool(getattr(cam, "mouse_zoom", True)):
            return
        span = max(1.0, float(world_h), float(world_w))
        canvas_px = 1024.0
        try:
            qt_viewer = getattr(getattr(viewer, "window", None), "_qt_viewer", None)
            cnv = getattr(getattr(qt_viewer, "canvas", None), "native", None)
            if cnv is not None:
                cw, ch = int(cnv.width()), int(cnv.height())
                if cw > 32 and ch > 32:
                    canvas_px = float(min(cw, ch))
        except Exception:
            pass
        try:
            cur_center = tuple(getattr(cam, "center", (0.0, 0.0)))
            cy, cx = 0.5 * float(world_h), 0.5 * float(world_w)
            cam.center = (*cur_center[:-2], cy, cx) if len(cur_center) >= 2 else (cy, cx)
            cam.zoom = max(1e-6, 0.9 * canvas_px / span)
        except Exception:
            pass

    def _on_samples_loaded_virtual_mosaic(
        self,
        unpacked_items: List[tuple],
        target_sample_names: List[str],
        scale_val: float,
    ) -> None:
        """Assemble all TMA cores into a <=50-layer Hybrid Virtual Dask Mosaic."""
        ctx = self.ctx
        if not hasattr(self, "_mosaic_cached_cores"):
            self._mosaic_cached_cores: Dict[str, Dict[str, Any]] = {}

        loaded_pipeline_samples: List[str] = []
        active_method = getattr(ctx.state, "active_segmentation_method", None)

        for item in unpacked_items:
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
            ) = item
            loaded_ann_mask, _ = self._sync_qc_bundle_and_state(
                sample_name, sub_df, raw, saved_seg_dict, qc_bundle, loaded_pipeline_samples
            )
            active_nuc, active_cyto, _chosen_name, _mask_list = self._resolve_active_masks_for_item(
                saved_seg_dict, mask_channels, active_method
            )

            img_pyr = qc_bundle.get("image_pyramid") if isinstance(qc_bundle, dict) else None
            if not img_pyr:
                if raw is not None and getattr(raw, "ndim", 0) >= 3:
                    img_pyr = [raw]
                elif img_data:
                    first_c = img_data[0][1]
                    if isinstance(first_c, (list, tuple)):
                        n_l = len(first_c)
                        img_pyr = [
                            da.stack([_ensure_dask_2d(c[l]) for _m, c, _cl in img_data], axis=0)
                            for l in range(n_l)
                        ]
                    else:
                        img_pyr = [
                            da.stack([_ensure_dask_2d(c) for _m, c, _cl in img_data], axis=0)
                        ]

            full_h = full_w = 2000
            if img_pyr:
                full_h, full_w = int(img_pyr[0].shape[-2]), int(img_pyr[0].shape[-1])
            elif active_nuc is not None:
                full_h, full_w = int(active_nuc.shape[-2]), int(active_nuc.shape[-1])
            elif active_cyto is not None:
                full_h, full_w = int(active_cyto.shape[-2]), int(active_cyto.shape[-1])

            primary_m_raw = active_nuc if active_nuc is not None else active_cyto
            has_pos_m = _has_positive_or_large_lazy_mask(primary_m_raw)
            sub_df, tile_h, tile_w, off_y, off_x = _rebase_maskless_core_df_and_shape(
                sub_df,
                has_image=bool(img_pyr),
                has_mask=has_pos_m,
                img_h=full_h,
                img_w=full_w,
            )
            if off_y != 0.0 or off_x != 0.0:
                self._sync_rebased_sample_coords_to_state(
                    sample_name, img_h=full_h, img_w=full_w
                )
            if not img_pyr and primary_m_raw is None:
                full_h, full_w = tile_h, tile_w
            ctx.state.resolved_dfs[sample_name] = sub_df

            if excl_mask is not None:
                if hasattr(ctx.state, "exclusion_masks"):
                    ctx.state.exclusion_masks[sample_name] = excl_mask
                if cls_map is not None and hasattr(ctx.state, "artifact_class_maps"):
                    ctx.state.artifact_class_maps[sample_name] = cls_map

            self._mosaic_cached_cores[sample_name] = {
                "name": sample_name,
                "img_data": img_data,
                "img_pyr": img_pyr,
                "sub_df": sub_df,
                "ref_col_text": ref_col_text,
                "nuc_mask": active_nuc,
                "cyto_mask": active_cyto,
                "ann_mask": loaded_ann_mask,
                "excl_mask": excl_mask,
                "cls_map": cls_map,
                "overview_2x": (
                    qc_bundle.get("overview_2x") if isinstance(qc_bundle, dict) else None
                ),
                "overview_2x_box": (
                    qc_bundle.get("overview_2x_box") if isinstance(qc_bundle, dict) else None
                ),
                "full_h": full_h,
                "full_w": full_w,
                "h": full_h,
                "w": full_w,
            }

        core_list = list(self._mosaic_cached_cores.values())
        if not core_list:
            return

        is_fresh_load = bool(unpacked_items)
        lw = getattr(ctx, "legend_widget", None)
        gap = self._get_comparison_gap()

        # Determine unified multiscale pyramid depth & power-of-2 cell alignment
        n_levels, align_step = self._compute_mosaic_n_levels_and_step(core_list)

        crop_meta_by_name: Dict[str, Tuple[float, float, int, int, Optional[Tuple[int, int, int, int]]]] = {}
        core_dims: List[Dict[str, Any]] = []
        for c in core_list:
            oy, ox, ch_crop, cw_crop, cbox = self._compute_mosaic_core_crop(c, align_step)
            c["h"] = ch_crop
            c["w"] = cw_crop
            crop_meta_by_name[c["name"]] = (oy, ox, ch_crop, cw_crop, cbox)
            core_dims.append({"name": c["name"], "h": ch_crop, "w": cw_crop})

        slots, row_tops, col_lefts, slot_grid, _tot_h, _tot_w = self._compute_grid_slots_from_dims(
            core_dims, gap=gap, align_step=align_step, integer_grid=True
        )
        # Ensure coarsest overview level never exceeds 2048 px (well below GL_MAX_TEXTURE_SIZE).
        max_mosaic_dim = max(1, int(_tot_h), int(_tot_w))
        while n_levels < 12 and (max_mosaic_dim >> (n_levels - 1)) > 2048:
            n_levels += 1

        self._mosaic_row_tops = row_tops
        self._mosaic_col_lefts = col_lefts
        self._mosaic_slot_grid = slot_grid
        self._mosaic_slot_count = len(slots)

        cores_by_name = {c["name"]: c for c in core_list}
        n_rows = len(row_tops)
        n_cols = len(col_lefts)

        # Assign cell ID offsets sequentially across segmented cores
        ctx.state.mosaic_core_slots.clear()
        ctx.state.mosaic_id_ranges.clear()
        running_offset = 0
        any_nuc_mask = False
        any_cyto_mask = False

        for ri in range(n_rows):
            for ci in range(n_cols):
                s_name = slot_grid.get((ri, ci))
                if s_name is None:
                    continue
                core = cores_by_name[s_name]
                slot = slots[s_name]
                nuc_m = core["nuc_mask"]
                cyto_m = core["cyto_mask"]
                max_local = max(
                    _compute_fast_mask_max_id(nuc_m, core["sub_df"])
                    if nuc_m is not None
                    else 0,
                    _compute_fast_mask_max_id(cyto_m, core["sub_df"])
                    if cyto_m is not None
                    else 0,
                )
                if nuc_m is not None:
                    any_nuc_mask = True
                if cyto_m is not None:
                    any_cyto_mask = True
                id_off = running_offset
                if max_local > 0:
                    running_offset += max_local + 1
                    ctx.state.mosaic_id_ranges.append((id_off + 1, id_off + max_local, s_name))
                orig_y, orig_x, _ch_c, _cw_c, _cbox = crop_meta_by_name[s_name]
                ctx.state.mosaic_core_slots[s_name] = {
                    "ty": float(slot["ty"]),
                    "tx": float(slot["tx"]),
                    "origin_y": float(orig_y),
                    "origin_x": float(orig_x),
                    "h": float(slot["h"]),
                    "w": float(slot["w"]),
                    "id_offset": int(id_off),
                    "max_local_id": int(max_local),
                    "row": int(slot["row"]),
                    "col": int(slot["col"]),
                }
                primary_m = nuc_m if nuc_m is not None else cyto_m
                if primary_m is not None:
                    ctx.state.masks_map[s_name] = primary_m
                    if ctx.state.current_mask is None:
                        ctx.state.current_mask = primary_m
                        ctx.state.cytoplasm_mask = cyto_m if cyto_m is not None else primary_m

        # Determine channel metadata and OpenGL-safe dtype across all cores with image data
        rep_core = max(
            (c for c in core_list if c["img_data"]),
            key=lambda c: len(c["img_data"]),
            default=None,
        )
        marker_meta: List[Tuple[str, Any]] = []
        if rep_core is not None:
            marker_meta = [(m, clims) for m, _c_data, clims in rep_core["img_data"]]
            n_ch = len(marker_meta)
            ref_dtype = _resolve_gl_safe_image_dtype(
                [c["img_pyr"][0].dtype for c in core_list if c.get("img_pyr")]
            )
        else:
            n_ch = 0
            ref_dtype = np.dtype(np.uint16)

        # Per-level canvas geometry; row/col tops and pads are align_step multiples.
        level_shapes = [
            (max(1, int(_tot_h) >> lvl), max(1, int(_tot_w) >> lvl)) for lvl in range(n_levels)
        ]

        def _level_cells(
            lvl: int, src_fn: Callable[[Dict[str, Any], int], Any], with_offset: bool
        ) -> Dict[Tuple[int, int], MosaicCell]:
            cells: Dict[Tuple[int, int], MosaicCell] = {}
            shp_h, shp_w = level_shapes[lvl]
            for (ri, ci), s_name in slot_grid.items():
                src = src_fn(cores_by_name[s_name], lvl)
                if src is None:
                    continue
                slot = slots[s_name]
                ty_l = int(slot["ty"]) >> lvl
                tx_l = int(slot["tx"]) >> lvl
                next_y_l = (int(row_tops[ri + 1]) >> lvl) if (ri + 1 < n_rows) else shp_h
                next_x_l = (int(col_lefts[ci + 1]) >> lvl) if (ci + 1 < n_cols) else shp_w
                avail_h = max(0, min(next_y_l - ty_l, (int(slot["cell_h"]) >> lvl) - (int(slot["pad_top"]) >> lvl)))
                avail_w = max(0, min(next_x_l - tx_l, (int(slot["cell_w"]) >> lvl) - (int(slot["pad_left"]) >> lvl)))
                if avail_h <= 0 or avail_w <= 0:
                    continue
                off = (
                    int(ctx.state.mosaic_core_slots[s_name]["id_offset"]) if with_offset else 0
                )
                clamped_src = (
                    src.clamp_shape(avail_h, avail_w)
                    if isinstance(src, _DeferredTileSource)
                    else src[:avail_h, :avail_w]
                )
                cells[(ri, ci)] = (
                    ty_l,
                    tx_l,
                    clamped_src,
                    off,
                )
            return cells

        def _mosaic_level(
            lvl: int,
            src_fn: Callable[[Dict[str, Any], int], Any],
            dtype: Any,
            *,
            ram: bool,
            with_offset: bool = False,
        ) -> Any:
            shp = level_shapes[lvl]
            cells = _level_cells(lvl, src_fn, with_offset)
            if ram and lvl > 0 and shp[0] * shp[1] <= _MOSAIC_RAM_LEVEL_MAX_PIXELS:
                return _blit_mosaic_level(shp, dtype, list(cells.values()))
            return _build_mosaic_router(
                shp,
                dtype,
                [int(t) >> lvl for t in row_tops],
                [int(t) >> lvl for t in col_lefts],
                cells,
            )

        def _chan_src_fn(c_idx: int) -> Callable[[Dict[str, Any], int], Any]:
            def _src(core: Dict[str, Any], lvl: int) -> Any:
                pyr = core["img_pyr"]
                if not pyr or c_idx >= int(pyr[0].shape[0]):
                    return None
                h0_p, w0_p = int(pyr[0].shape[-2]), int(pyr[0].shape[-1])
                cy0, cx0, cy1, cx1 = crop_meta_by_name[core["name"]][4] or (
                    0, 0, h0_p, w0_p
                )
                ov = (core.get("overview_2x") or {}).get(c_idx)
                ov_box = core.get("overview_2x_box") or (0, 0, h0_p, w0_p)
                if (
                    lvl >= 1
                    and ov is not None
                    and cy0 >= ov_box[0]
                    and cx0 >= ov_box[1]
                    and cy1 <= ov_box[2]
                    and cx1 <= ov_box[3]
                ):
                    dy0, dx0 = cy0 - ov_box[0], cx0 - ov_box[1]
                    dy1, dx1 = cy1 - ov_box[0], cx1 - ov_box[1]
                    return _DeferredTileSource(
                        ov,
                        ch=None,
                        y0=dy0 // 2,
                        y1=-(-dy1 // 2),
                        x0=dx0 // 2,
                        x1=-(-dx1 // 2),
                        step=1 << (lvl - 1),
                    )
                target_ds = 1 << lvl
                best_k = 0
                best_s = 1
                for cand_k in range(1, len(pyr)):
                    cand_lvl = pyr[cand_k]
                    if c_idx >= int(cand_lvl.shape[0]):
                        continue
                    ph, pw = int(cand_lvl.shape[-2]), int(cand_lvl.shape[-1])
                    if ph <= 0 or pw <= 0:
                        continue
                    ratio_h = h0_p / float(ph)
                    exp_p = int(round(math.log2(max(1.0, ratio_h))))
                    cand_s = 1 << exp_p
                    if (
                        1 < cand_s <= target_ds
                        and abs(ph - h0_p / float(cand_s)) <= 2.0
                        and abs(pw - w0_p / float(cand_s)) <= 2.0
                        and cand_s > best_s
                    ):
                        best_k = cand_k
                        best_s = cand_s
                return _DeferredTileSource(
                    pyr[best_k],
                    ch=c_idx,
                    y0=cy0 // best_s,
                    y1=-(-cy1 // best_s),
                    x0=cx0 // best_s,
                    x1=-(-cx1 // best_s),
                    step=target_ds // best_s,
                )

            return _src

        def _mask_src_fn(mask_key: str) -> Callable[[Dict[str, Any], int], Any]:
            def _src(core: Dict[str, Any], lvl: int) -> Any:
                m_arr = core[mask_key]
                if m_arr is None:
                    return None
                has_ch_axis = getattr(m_arr, "ndim", 2) > 2
                h_m, w_m = int(m_arr.shape[-2]), int(m_arr.shape[-1])
                cy0, cx0, cy1, cx1 = crop_meta_by_name[core["name"]][4] or (0, 0, h_m, w_m)
                return _DeferredTileSource(
                    m_arr,
                    ch=0 if has_ch_axis else None,
                    y0=cy0,
                    y1=cy1,
                    x0=cx0,
                    x1=cx1,
                    step=1 << lvl,
                )

            return _src

        # Lazy per-channel 2D tile routers (all levels); RAM overviews only once a channel is shown.
        chan_routers: List[List[da.Array]] = [
            [_mosaic_level(lvl, _chan_src_fn(c), ref_dtype, ram=False) for lvl in range(n_levels)]
            for c in range(n_ch)
        ]
        ctx.state.raw_image_pyramid = (
            [da.stack([chan_routers[c][lvl] for c in range(n_ch)]) for lvl in range(n_levels)]
            if n_ch
            else []
        )

        def _can_blit_cells_in_ram(cells: Dict[Tuple[int, int], MosaicCell]) -> bool:
            total_parts = 0
            for _py, _px, src_p, _off in cells.values():
                if isinstance(src_p, _DeferredTileSource):
                    if src_p.is_dask:
                        total_parts += src_p.plane_partitions
                        if total_parts > 512:
                            return False
                elif _is_dask_array(src_p):
                    total_parts += int(getattr(src_p, "npartitions", 1))
                    if total_parts > 512:
                        return False
            return True

        def _build_cascaded_ram_levels(
            lvl0_router: da.Array,
            src_fn: Callable[[Dict[str, Any], int], Any],
            dtype: Any,
            *,
            with_offset: bool = False,
        ) -> List[Any]:
            levels_out: List[Any] = [lvl0_router]
            ram_base_lvl: Optional[int] = None
            ram_patches: Dict[Tuple[int, int], np.ndarray] = {}
            for lvl in range(1, n_levels):
                shp = level_shapes[lvl]
                cells = _level_cells(lvl, src_fn, with_offset)
                if shp[0] * shp[1] <= _MOSAIC_RAM_LEVEL_MAX_PIXELS:
                    if ram_base_lvl is not None:
                        step = 1 << (lvl - ram_base_lvl)
                        cascaded_cells: List[MosaicCell] = []
                        for key, (py0, px0, cur_src, _off) in cells.items():
                            base_p = ram_patches.get(key)
                            if base_p is not None:
                                sub_p = base_p[::step, ::step][: int(cur_src.shape[-2]), : int(cur_src.shape[-1])]
                                cascaded_cells.append((py0, px0, sub_p, 0))
                        levels_out.append(_blit_mosaic_level(shp, dtype, cascaded_cells))
                        continue
                    if _can_blit_cells_in_ram(cells):
                        ram_base_lvl = lvl
                        materialized_cells: List[MosaicCell] = []
                        for key, (py0, px0, cur_src, off) in cells.items():
                            p_arr = _read_patch(cur_src, dtype, off)
                            ram_patches[key] = p_arr
                            materialized_cells.append((py0, px0, p_arr, 0))
                        levels_out.append(_blit_mosaic_level(shp, dtype, materialized_cells))
                        continue
                levels_out.append(
                    _build_mosaic_router(
                        shp,
                        dtype,
                        [int(t) >> lvl for t in row_tops],
                        [int(t) >> lvl for t in col_lefts],
                        cells,
                    )
                )
            return levels_out

        def _chan_levels(c_idx: int, with_ram: bool) -> List[Any]:
            if not with_ram:
                return list(chan_routers[c_idx])
            return _build_cascaded_ram_levels(
                chan_routers[c_idx][0], _chan_src_fn(c_idx), ref_dtype, with_offset=False
            )

        def _hydrate_mosaic_channel(layer: Any, c_idx: int) -> None:
            if n_levels > 1 and not layer.metadata.get("mosaic_ram_overviews"):
                layer.data = _chan_levels(c_idx, True)
                layer.metadata["mosaic_ram_overviews"] = True
            self._hydrate_pending_contrast(layer)

        def _label_mosaic_pyr(mask_key: str) -> List[Any]:
            lvl0_m = _mosaic_level(0, _mask_src_fn(mask_key), np.uint32, ram=False, with_offset=True)
            return _build_cascaded_ram_levels(
                lvl0_m, _mask_src_fn(mask_key), np.uint32, with_offset=True
            )

        global_layers: List[Any] = []
        nuc_mosaic_pyr = _label_mosaic_pyr("nuc_mask") if any_nuc_mask else []
        cyto_mosaic_pyr = _label_mosaic_pyr("cyto_mask") if any_cyto_mask else []

        # Precompute shared contrast limits across marker channels
        shared_clims: Dict[str, List[float]] = {}
        for c_item in core_list:
            for m, _cd, clims in c_item["img_data"]:
                if clims is None or len(clims) < 2:
                    continue
                lo, hi = float(clims[0]), float(clims[1])
                if m not in shared_clims:
                    shared_clims[m] = [lo, hi]
                else:
                    shared_clims[m][0] = min(shared_clims[m][0], lo)
                    shared_clims[m][1] = max(shared_clims[m][1], hi)

        def _add_mosaic_layers_impl() -> None:
            # 1. C global marker channel Image layers (hidden ones stay lazy until first shown)
            chan_vis = _initial_channel_visibility(
                [m for m, _cl in marker_meta[:n_ch]],
                getattr(ctx.state, "persistent_settings", None),
            )
            for ch_idx, (m_name, raw_clims) in enumerate(marker_meta[:n_ch]):
                is_vis = chan_vis[ch_idx]
                chan_pyr = _chan_levels(ch_idx, is_vis)
                is_ms = len(chan_pyr) > 1
                data_arg = chan_pyr if is_ms else chan_pyr[0]
                cname = self.get_marker_color(m_name)
                cmap = self._get_layer_colormap(cname, m_name)
                clims = shared_clims.get(m_name, raw_clims)
                meta_c: Dict[str, Any] = {
                    "marker": m_name,
                    "base_name": m_name,
                    "layer_type": "channel",
                    "mosaic": True,
                    "mosaic_ram_overviews": bool(is_vis and is_ms),
                }
                if clims is None:
                    clims = _fast_dtype_clims(ref_dtype)
                    meta_c["_iris_pending_clims"] = list(clims)
                add_kw: Dict[str, Any] = {
                    "name": m_name,
                    "colormap": cmap,
                    "blending": "additive",
                    "visible": is_vis,
                    "contrast_limits": clims,
                    "scale": (scale_val, scale_val),
                    "metadata": meta_c,
                }
                if is_ms:
                    add_kw["multiscale"] = True
                lyr = ctx.viewer.add_image(data_arg, **add_kw)
                global_layers.append(lyr)
                self._register_layer(lyr, m_name)
                self._bind_first_visible_hydration(
                    lyr, partial(_hydrate_mosaic_channel, c_idx=ch_idx)
                )
                if lw is not None and m_name not in self._added_master_legends:
                    try:
                        if isinstance(cname, str) and (cname.startswith("#") or mcolors.is_color_like(cname)):
                            init_c = mcolors.to_hex(cname)
                        else:
                            mapped = lyr.colormap.map([1.0])[0]
                            init_c = mcolors.to_hex(mapped) if not isinstance(mapped, str) or not mapped.startswith("#") else mapped
                    except Exception:
                        init_c = "#FFFFFF"
                    lw.add_grouped_channel_row(lyr, m_name, init_c, "Channels")
                    self._added_master_legends.add(m_name)

            # 2. Global Nuclear Mask and optional Cyto Mask Labels layers
            ps_mosaic = getattr(ctx.state, "persistent_settings", None) or {}
            if nuc_mosaic_pyr:
                is_ms_n = len(nuc_mosaic_pyr) > 1
                nuc_vis = bool(ps_mosaic.get("Nuclear Mask", {}).get("visible", True))
                nuc_opac = float(ps_mosaic.get("Nuclear Mask", {}).get("opacity", 0.8))
                n_kw: Dict[str, Any] = {
                    "name": "Nuclear Mask",
                    "opacity": nuc_opac,
                    "visible": nuc_vis,
                    "scale": (scale_val, scale_val),
                    "metadata": {
                        "base_name": "Nuclear Mask",
                        "segmentation_name": "Nuclear Mask",
                        "layer_type": "segmentation",
                        "mosaic": True,
                    },
                }
                if is_ms_n:
                    n_kw["multiscale"] = True
                nuc_lyr = ctx.viewer.add_labels(
                    nuc_mosaic_pyr if is_ms_n else nuc_mosaic_pyr[0], **n_kw
                )
                try:
                    nuc_lyr.contour = 0
                except Exception:
                    pass
                global_layers.append(nuc_lyr)
                self._register_layer(nuc_lyr, "Nuclear Mask")
                if lw is not None and "Nuclear Mask" not in self._added_master_legends:
                    lw.add_ref_row(nuc_lyr, "Nuclear Mask", "#888888")
                    self._added_master_legends.add("Nuclear Mask")

            if cyto_mosaic_pyr:
                is_ms_c = len(cyto_mosaic_pyr) > 1
                cyto_vis = bool(ps_mosaic.get("Cyto Mask", {}).get("visible", True))
                cyto_opac = float(ps_mosaic.get("Cyto Mask", {}).get("opacity", 0.5))
                c_kw: Dict[str, Any] = {
                    "name": "Cyto Mask",
                    "opacity": cyto_opac,
                    "visible": cyto_vis,
                    "scale": (scale_val, scale_val),
                    "metadata": {
                        "base_name": "Cyto Mask",
                        "segmentation_name": "Cyto Mask",
                        "layer_type": "segmentation",
                        "mosaic": True,
                    },
                }
                if is_ms_c:
                    c_kw["multiscale"] = True
                cyto_lyr = ctx.viewer.add_labels(
                    cyto_mosaic_pyr if is_ms_c else cyto_mosaic_pyr[0], **c_kw
                )
                try:
                    cyto_lyr.contour = 0
                except Exception:
                    pass
                global_layers.append(cyto_lyr)
                self._register_layer(cyto_lyr, "Cyto Mask")
                if lw is not None and "Cyto Mask" not in self._added_master_legends:
                    lw.add_ref_row(cyto_lyr, "Cyto Mask", "#888888")
                    self._added_master_legends.add("Cyto Mask")

            # 3. Single global Phenotypes Labels layer + optional global maskless Centroids
            all_global_dfs: List[pd.DataFrame] = []
            all_type_colors: Dict[str, str] = {}
            eff_ref_col = "cell_type"
            centroid_pts_list: List[np.ndarray] = []
            centroid_rgba_list: List[np.ndarray] = []
            centroid_pheno_list: List[str] = []
            centroid_sample_list: List[str] = []
            centroid_oid_list: List[int] = []

            for c_item in core_list:
                s_name = c_item["name"]
                sub_df = c_item["sub_df"]
                if sub_df is None or sub_df.empty:
                    continue
                m_slot = ctx.state.mosaic_core_slots[s_name]
                id_off = int(m_slot["id_offset"])
                max_loc = int(m_slot["max_local_id"])
                core_ref_col = (
                    (c_item["ref_col_text"] or "").strip()
                    or getattr(ctx.state, "selected_phenotype_col", "cell_type")
                    or "cell_type"
                )
                eff_ref_col, s_colors = self._resolve_sample_phenotype_palette(sub_df, core_ref_col)
                all_type_colors.update(s_colors)
                core_mask = c_item["nuc_mask"] if c_item["nuc_mask"] is not None else c_item["cyto_mask"]
                if core_mask is not None:
                    mapper = IrisPhenotypeMapper(
                        core_mask,
                        sub_df,
                        target_col=eff_ref_col,
                        max_id_bound=max_loc or None,
                    )
                    res_df = mapper.resolve_ids()
                    ctx.state.resolved_dfs[s_name] = res_df
                    if "ObjectNumber" in res_df.columns:
                        g_df = res_df.copy()
                        g_oids = pd.to_numeric(g_df["ObjectNumber"], errors="coerce").fillna(0).astype(np.int64)
                        g_df["ObjectNumber"] = np.where(g_oids > 0, g_oids + id_off, 0)
                        all_global_dfs.append(g_df)
                elif {"Pos_X", "Pos_Y"}.issubset(sub_df.columns) and eff_ref_col in sub_df.columns:
                    xs = pd.to_numeric(sub_df["Pos_X"], errors="coerce").to_numpy(dtype=np.float64)
                    ys = pd.to_numeric(sub_df["Pos_Y"], errors="coerce").to_numpy(dtype=np.float64)
                    valid = np.isfinite(xs) & np.isfinite(ys)
                    if np.any(valid):
                        orig_y_m = float(m_slot.get("origin_y", 0.0))
                        orig_x_m = float(m_slot.get("origin_x", 0.0))
                        pts = np.column_stack(
                            [
                                ys[valid] - orig_y_m + float(m_slot["ty"]),
                                xs[valid] - orig_x_m + float(m_slot["tx"]),
                            ]
                        )
                        centroid_pts_list.append(pts)
                        cts = sub_df[eff_ref_col].astype(object).where(sub_df[eff_ref_col].notna(), "Unassigned").astype(str).to_numpy()[valid]
                        rgba_arr = np.array([hex_to_rgba_tuple(s_colors.get(ct, "#CCCCCC"), 0.7) for ct in cts], dtype=np.float32)
                        centroid_rgba_list.append(rgba_arr)
                        centroid_pheno_list.extend(cts.tolist())
                        centroid_sample_list.extend([s_name] * len(cts))
                        centroid_oid_list.extend(_centroid_object_ids(sub_df, valid))

            if nuc_mosaic_pyr and all_global_dfs:
                combined_g_df = _concat_dfs_safe(all_global_dfs)
                p_lyr, _res_g_df, hex_map = self._add_consolidated_phenotype_layer(
                    mask_or_pyramid=nuc_mosaic_pyr,
                    df=combined_g_df,
                    ref_col=eff_ref_col,
                    type_colors=all_type_colors,
                    scale_val=scale_val,
                    layer_name="Phenotypes",
                    sample_name=None,
                    translation=None,
                    max_id_bound=running_offset,
                    mosaic=True,
                    id_already_resolved=True,
                )
                if p_lyr is not None:
                    global_layers.append(p_lyr)
                    self._register_layer(p_lyr, "Phenotypes")
                    self._register_phenotype_legend_rows([p_lyr], hex_map)

            if centroid_pts_list:
                c_pts = np.vstack(centroid_pts_list)
                c_rgba = np.vstack(centroid_rgba_list)
                pt_sz = self._resolve_soma_size_px(scale_val, prefer_auto_calibrated=True)
                blending_mode = resolve_points_blending()
                legend_map = {
                    ct: str(all_type_colors.get(ct) or self._resolve_celltype_hex(ct))
                    for ct in dict.fromkeys(ct for ct in centroid_pheno_list if ct)
                }
                c_vis_map = self._resolve_phenotype_visible_map(legend_map.keys())
                if len(c_rgba) == len(centroid_pheno_list) and any(
                    not v for v in c_vis_map.values()
                ):
                    for row_i, ct_i in enumerate(centroid_pheno_list):
                        if not c_vis_map.get(ct_i, True):
                            c_rgba[row_i, 3] = 0.0
                c_kw = {
                    "name": "Centroids",
                    "size": float(pt_sz),
                    "face_color": c_rgba,
                    "border_width": 0.05,
                    "border_width_is_relative": True,
                    "border_color": "transparent",
                    "visible": any(c_vis_map.values()) if c_vis_map else True,
                    "scale": (scale_val, scale_val),
                    "metadata": {
                        "base_name": "Centroids",
                        "layer_type": "centroids",
                        "representation": "centroid",
                        "cell_phenotypes": centroid_pheno_list,
                        "_iris_phenotype_legend": legend_map,
                        "phenotype_visible": c_vis_map,
                        "phenotype_alpha": 0.7,
                        "mosaic": True,
                        "consolidated_mosaic_centroids": True,
                        "sample_names": centroid_sample_list,
                        "object_ids": centroid_oid_list,
                        "phenotype_col": eff_ref_col,
                    },
                }
                try:
                    c_lyr = ctx.viewer.add_points(c_pts, blending=blending_mode, **c_kw)
                except Exception:
                    c_lyr = ctx.viewer.add_points(c_pts, blending="translucent", **c_kw)
                if hasattr(c_lyr, "refresh"):
                    try:
                        c_lyr.refresh()
                    except Exception:
                        pass
                global_layers.append(c_lyr)
                self._register_layer(c_lyr, "Centroids")
                if not all_global_dfs and lw is not None and hasattr(lw, "add_ref_ct_row"):
                    for ct_name, hex_c in legend_map.items():
                        if ct_name not in self._added_master_legends:
                            lw.add_ref_ct_row(c_lyr, ct_name, hex_c, layers=[c_lyr])
                            self._added_master_legends.add(ct_name)

            # 4. Single global Sample Bounds Shapes layer + compact mosaic sample navigator
            bounds_polys: List[np.ndarray] = []
            bounds_names: List[str] = []
            boundary_layers: Dict[str, List[Any]] = {}
            for s_name, m_slot in ctx.state.mosaic_core_slots.items():
                ty, tx = float(m_slot["ty"]), float(m_slot["tx"])
                h, w = float(m_slot["h"]), float(m_slot["w"])
                bounds_polys.append(
                    np.array([[ty, tx], [ty, tx + w], [ty + h, tx + w], [ty + h, tx]], dtype=np.float64)
                )
                bounds_names.append(s_name)
                c_full = cores_by_name.get(s_name, {})
                full_hw = (
                    int(c_full.get("full_h", round(h))),
                    int(c_full.get("full_w", round(w))),
                )
                b_layers: List[Any] = []
                self._try_load_saved_boundary(
                    s_name,
                    None,
                    [],
                    scale_val,
                    b_layers,
                    shape_hw=full_hw,
                    translate=(
                        (ty - float(m_slot.get("origin_y", 0.0))) * scale_val,
                        (tx - float(m_slot.get("origin_x", 0.0))) * scale_val,
                    ),
                )
                if b_layers:
                    boundary_layers[s_name] = b_layers
                    global_layers.extend(b_layers)
            if lw is not None:
                if hasattr(lw, "set_mosaic_samples"):
                    lw.set_mosaic_samples(bounds_names)
                elif hasattr(lw, "register_mosaic_sample"):
                    for s_name in bounds_names:
                        lw.register_mosaic_sample(s_name)

            if bounds_polys:
                bounds_lyr = ctx.viewer.add_shapes(
                    bounds_polys,
                    shape_type="polygon",
                    edge_width=5,
                    edge_color="yellow",
                    face_color="transparent",
                    name="Sample Bounds",
                    features={"name": bounds_names},
                    text={"string": "{name}", "color": "white", "size": 12, "anchor": "upper_left"},
                    scale=(scale_val, scale_val),
                    metadata={
                        "layer_type": "bounds",
                        "base_name": "Sample Bounds",
                        "mosaic": True,
                        "mosaic_core_slots": dict(ctx.state.mosaic_core_slots),
                    },
                )
                global_layers.append(bounds_lyr)
                self._register_layer(bounds_lyr, "Sample Bounds")
                if lw is not None and "Sample Bounds" not in self._added_master_legends:
                    lw.add_ref_row(bounds_lyr, "Sample Bounds", "yellow", layer_type="shapes")
                    self._added_master_legends.add("Sample Bounds")
                for s_name in bounds_names:
                    ctx.state.sample_layers_map[s_name] = [bounds_lyr]
            else:
                for s_name in ctx.state.mosaic_core_slots.keys():
                    ctx.state.sample_layers_map[s_name] = []
            for s_name, b_layers in boundary_layers.items():
                ctx.state.sample_layers_map.setdefault(s_name, []).extend(b_layers)

        with _suspend_canvas_draws(ctx.viewer):
            ctx.viewer.layers.clear()
            self._clear_legend_entries()
            ctx.state.sample_layers_map.clear()
            if is_fresh_load:
                self._preset_camera_for_extent(
                    float(_tot_h) * float(scale_val),
                    float(_tot_w) * float(scale_val),
                )
            if lw is not None and hasattr(lw, "suspend_refresh"):
                with lw.suspend_refresh():
                    _add_mosaic_layers_impl()
            else:
                _add_mosaic_layers_impl()

            if getattr(ctx.state, "channel_groups", None) and lw is not None and hasattr(lw, "set_channel_groups"):
                lw.set_channel_groups(ctx.state.channel_groups, emit=False)

            self._finalize_canvas(target_sample_names, skip_align=True)
            if (
                is_fresh_load
                and hasattr(ctx.viewer, "reset_view")
                and not bool(getattr(ctx.state, "_restoring_session_camera", False))
            ):
                cam = getattr(ctx.viewer, "camera", None)
                if cam is None or bool(getattr(cam, "mouse_zoom", True)):
                    try:
                        ctx.viewer.reset_view()
                    except Exception:
                        pass
            self._sync_centroid_legend_mode()
            self._sync_loaded_pipeline_panels(loaded_pipeline_samples)
        iris_log(
            "IRIS-Viewer",
            "TMA",
            f"Assembled Virtual Dask Mosaic ({len(core_list)} cores, {len(ctx.viewer.layers)} total layers).",
        )

    def _on_samples_loaded(
        self,
        loaded_results: list,
        target_sample_names: List[str],
        scale_val: float,
    ) -> None:
        ctx = self.ctx
        if not loaded_results:
            return

        unpacked_items = [self._unpack_loaded_item(item) for item in loaded_results]
        total_samples = len(ctx.state.sample_layers_map) + len(
            [it for it in unpacked_items if it[0] not in ctx.state.sample_layers_map]
        )
        n_channels = max((len(it[1]) for it in unpacked_items), default=0)
        total_mp = 0.0
        for it in unpacked_items:
            qb = it[9] if len(it) > 9 and isinstance(it[9], dict) else {}
            cbox = qb.get("content_crop_box")
            if isinstance(cbox, (list, tuple)) and len(cbox) == 4:
                total_mp += (
                    max(0, int(cbox[2]) - int(cbox[0]))
                    * max(0, int(cbox[3]) - int(cbox[1]))
                    / 1e6
                )
                continue
            c0 = it[1][0][1] if it[1] else it[5]
            c0 = c0[0] if isinstance(c0, (list, tuple)) and c0 else c0
            if c0 is not None and len(getattr(c0, "shape", ())) >= 2:
                total_mp += int(c0.shape[-2]) * int(c0.shape[-1]) / 1e6
        if self._should_use_virtual_mosaic(
            total_samples, n_channels=n_channels, total_megapixels=total_mp
        ):
            self._on_samples_loaded_virtual_mosaic(
                unpacked_items, target_sample_names, scale_val
            )
            return

        loaded_pipeline_samples: List[str] = []
        lw = getattr(ctx, "legend_widget", None)
        can_prealign = not ctx.state.sample_layers_map
        pre_slots: Dict[str, Dict[str, Any]] = {}
        active_method = getattr(ctx.state, "active_segmentation_method", None)
        max_dim = 0

        prepared_items: List[tuple] = []
        core_dims: List[Dict[str, Any]] = []
        for it in unpacked_items:
            sn, img_d, m_chans, it_df, rc_txt, raw_arr, saved_d, em_arr, cm_arr, qb_dict = it
            sh = sw = 2000
            has_img_it = bool(img_d or raw_arr is not None)
            nuc_a, cyto_a, _, _ = self._resolve_active_masks_for_item(
                saved_d, m_chans, active_method
            )
            primary_m_it = nuc_a if nuc_a is not None else cyto_a
            if img_d:
                c0 = img_d[0][1]
                c0_arr = c0[0] if isinstance(c0, (list, tuple)) else c0
                sh, sw = int(c0_arr.shape[-2]), int(c0_arr.shape[-1])
            elif raw_arr is not None:
                sh, sw = int(raw_arr.shape[-2]), int(raw_arr.shape[-1])
            elif primary_m_it is not None:
                pm0 = (
                    primary_m_it[0]
                    if isinstance(primary_m_it, (list, tuple)) and primary_m_it
                    else primary_m_it
                )
                sh, sw = int(pm0.shape[-2]), int(pm0.shape[-1])
            max_dim = max(max_dim, sh, sw)

            has_pos_m_it = _has_positive_or_large_lazy_mask(primary_m_it)
            eff_df = it_df
            if not has_pos_m_it:
                reb_it, sh, sw, off_yi, off_xi = _rebase_maskless_core_df_and_shape(
                    it_df,
                    has_image=has_img_it,
                    has_mask=False,
                    img_h=sh,
                    img_w=sw,
                )
                if off_yi != 0.0 or off_xi != 0.0:
                    self._sync_rebased_sample_coords_to_state(sn, img_h=sh, img_w=sw)
                if reb_it is not None:
                    eff_df = reb_it
            has_rast_it = bool(has_img_it or primary_m_it is not None)
            c_bounds = _compute_sample_content_bounds(
                eff_df,
                primary_m_it if has_pos_m_it else None,
                has_raster=has_rast_it,
                raster_h=sh,
                raster_w=sw,
                cyto_mask_arr=cyto_a if has_pos_m_it else None,
            )
            prepared_items.append(
                (
                    sn,
                    img_d,
                    m_chans,
                    eff_df,
                    rc_txt,
                    raw_arr,
                    saved_d,
                    em_arr,
                    cm_arr,
                    qb_dict,
                    sh,
                    sw,
                    c_bounds,
                )
            )
            if can_prealign:
                by0, bx0, by1, bx1 = c_bounds
                core_dims.append(
                    {"name": sn, "h": max(1.0, by1 - by0), "w": max(1.0, bx1 - bx0)}
                )

        if can_prealign:
            gap = self._get_comparison_gap()
            pre_slots, _rt_p, _cl_p, _sg_p, pre_tot_h, pre_tot_w = (
                self._compute_grid_slots_from_dims(core_dims, gap=gap, align_step=1)
            )
            if max_dim > 2048:
                self._preset_camera_for_extent(
                    float(pre_tot_h) * float(scale_val),
                    float(pre_tot_w) * float(scale_val),
                )

        lazy_inactive = len(prepared_items) > 4 or max_dim > 2048
        all_created_pheno_layers: List[Any] = []
        merged_pheno_hex_map: Dict[str, str] = {}

        def _render_per_sample_items() -> None:
            for item in prepared_items:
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
                    sample_h,
                    sample_w,
                    content_bounds,
                ) = item

                loaded_ann_mask, _ = self._sync_qc_bundle_and_state(
                    sample_name, sub_df, raw, saved_seg_dict, qc_bundle, loaded_pipeline_samples
                )
                sample_layers: List[Any] = []
                min_y, min_x, max_y, max_x = content_bounds
                pre_slot = pre_slots.get(sample_name)
                pre_tr = (
                    (
                        (float(pre_slot["ty"]) - min_y) * scale_val,
                        (float(pre_slot["tx"]) - min_x) * scale_val,
                    )
                    if pre_slot is not None
                    else None
                )

                # Image channels
                vis_flags = _initial_channel_visibility(
                    [m for m, _cd, _cl in img_data],
                    getattr(ctx.state, "persistent_settings", None),
                )
                for ch_i, (m, chan_data, clims) in enumerate(img_data):
                    is_ms = isinstance(chan_data, (list, tuple))
                    lvl0 = chan_data[0] if is_ms else chan_data
                    sample_h, sample_w = int(lvl0.shape[-2]), int(lvl0.shape[-1])
                    cname = self.get_marker_color(m)
                    cmap = self._get_layer_colormap(cname, m)
                    is_vis = vis_flags[ch_i]
                    ch_meta: Dict[str, Any] = {
                        "sample_name": sample_name,
                        "marker": m,
                        "layer_type": "channel",
                    }
                    if clims is None:
                        clims = _fast_dtype_clims(lvl0.dtype)
                        ch_meta["_iris_pending_clims"] = list(clims)
                    add_kw: Dict[str, Any] = {
                        "name": m,
                        "colormap": cmap,
                        "blending": "additive",
                        "visible": is_vis,
                        "contrast_limits": clims,
                        "scale": (scale_val, scale_val),
                        "metadata": ch_meta,
                    }
                    if is_ms and len(chan_data) > 1:
                        add_kw["multiscale"] = True
                        img_arg = list(chan_data)
                    else:
                        img_arg = lvl0
                    if pre_tr is not None:
                        add_kw["translate"] = pre_tr
                    layer = ctx.viewer.add_image(img_arg, **add_kw)
                    sample_layers.append(layer)
                    self._register_layer(layer, m)
                    if "_iris_pending_clims" in ch_meta:
                        self._bind_first_visible_hydration(layer, self._hydrate_pending_contrast)
                    has_chan_legend = False
                    if lw is not None and hasattr(lw, "channel_rows"):
                        has_chan_legend = any(r.name == m for r in lw.channel_rows)
                    else:
                        has_chan_legend = m in self._added_master_legends

                    if not has_chan_legend and lw is not None:
                        try:
                            if isinstance(cname, str) and (cname.startswith("#") or mcolors.is_color_like(cname)):
                                init_color = mcolors.to_hex(cname)
                            else:
                                mapped = layer.colormap.map([1.0])[0]
                                init_color = mcolors.to_hex(mapped) if not isinstance(mapped, str) or not mapped.startswith("#") else mapped
                        except Exception:
                            init_color = "#FFFFFF"
                        lw.add_grouped_channel_row(layer, m, init_color, "Channels")
                        self._added_master_legends.add(m)
                    elif (
                        lw is not None
                        and isinstance(getattr(lw, "_channel_registry", None), dict)
                        and m in lw._channel_registry
                    ):
                        reg_entry = lw._channel_registry[m]
                        reg_layers = reg_entry.setdefault("layers", [])
                        if all(x is not layer for x in reg_layers):
                            reg_layers.append(layer)
                        if hasattr(lw, "_bind_channel_layer_visibility"):
                            lw._bind_channel_layer_visibility(m, layer)
                        for mirror_row in (
                            getattr(lw, "_channel_row_mirrors", None) or {}
                        ).get(m, ()):
                            mirror_row._bound_layers = list(reg_layers)

                # Segmentation masks
                active_mask_list: list = []
                if saved_seg_dict:
                    active_pipeline = self._select_active_pipeline_name(
                        saved_seg_dict, getattr(ctx.state, "active_segmentation_method", None)
                    )
                    assert active_pipeline is not None
                    active_entry = saved_seg_dict[active_pipeline]
                    raw_nuc, raw_cyto = _unpack_mask_entry(active_entry)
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

                    saved_mask_nuc, saved_mask_cyto = _unpack_mask_entry(
                        saved_seg_dict.get("Saved Mask")
                    )
                    is_legacy_saved_only = (
                        list(saved_seg_dict.keys()) == ["Saved Mask"]
                        and saved_mask_cyto is None
                    )
                    if is_legacy_saved_only:
                        nuc_arr = saved_mask_nuc
                        if nuc_arr is not None:
                            nuc_pyr = _build_label_pyramid_levels(nuc_arr)
                            is_ms_n = len(nuc_pyr) > 1
                            s_kw: Dict[str, Any] = {
                                "name": f"Nuclear Segmentation - {sample_name}",
                                "opacity": 0.8,
                                "visible": True,
                                "scale": (scale_val, scale_val),
                                "metadata": {
                                    "sample_name": sample_name,
                                    "segmentation_name": "Nuclear Segmentation",
                                    "base_name": "Nuclear Segmentation",
                                    "layer_type": "segmentation",
                                    "pipeline_name": "Saved Mask",
                                },
                            }
                            if is_ms_n:
                                s_kw["multiscale"] = True
                            if pre_tr is not None:
                                s_kw["translate"] = pre_tr
                            seg_lyr = ctx.viewer.add_labels(
                                nuc_pyr if is_ms_n else nuc_pyr[0], **s_kw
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
                            if lazy_inactive and not is_active:
                                continue
                            nuc_arr, cyto_arr = _unpack_mask_entry(entry)
                            if nuc_arr is not None:
                                nuc_base = f"{p_name} Nuclear Mask"
                                nuc_pyr = _build_label_pyramid_levels(nuc_arr)
                                is_ms_n = len(nuc_pyr) > 1
                                n_kw: Dict[str, Any] = {
                                    "name": f"{nuc_base} - {sample_name}",
                                    "opacity": 0.8,
                                    "visible": is_active,
                                    "scale": (scale_val, scale_val),
                                    "metadata": {
                                        "sample_name": sample_name,
                                        "base_name": nuc_base,
                                        "layer_type": "segmentation",
                                        "pipeline_name": p_name,
                                    },
                                }
                                if is_ms_n:
                                    n_kw["multiscale"] = True
                                if pre_tr is not None:
                                    n_kw["translate"] = pre_tr
                                nuc_lyr = ctx.viewer.add_labels(
                                    nuc_pyr if is_ms_n else nuc_pyr[0], **n_kw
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
                                cyto_pyr = _build_label_pyramid_levels(cyto_arr)
                                is_ms_c = len(cyto_pyr) > 1
                                c_kw: Dict[str, Any] = {
                                    "name": f"{cyto_base} - {sample_name}",
                                    "opacity": 0.5,
                                    "visible": is_active,
                                    "scale": (scale_val, scale_val),
                                    "metadata": {
                                        "sample_name": sample_name,
                                        "base_name": cyto_base,
                                        "layer_type": "segmentation",
                                        "pipeline_name": p_name,
                                    },
                                }
                                if is_ms_c:
                                    c_kw["multiscale"] = True
                                if pre_tr is not None:
                                    c_kw["translate"] = pre_tr
                                cyto_lyr = ctx.viewer.add_labels(
                                    cyto_pyr if is_ms_c else cyto_pyr[0], **c_kw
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
                        m_pyr = _build_label_pyramid_levels(m_chan)
                        is_ms_m = len(m_pyr) > 1
                        m_vis_default = i in (0, 1)
                        m_vis = bool(
                            ctx.state.persistent_settings.get(lname, {}).get(
                                "visible", m_vis_default
                            )
                        )
                        m_kw: Dict[str, Any] = {
                            "name": lname,
                            "opacity": seg_opacity,
                            "visible": m_vis,
                            "scale": (scale_val, scale_val),
                            "metadata": {
                                "sample_name": sample_name,
                                "segmentation_name": lname,
                                "base_name": lname,
                                "layer_type": "segmentation",
                            },
                        }
                        if is_ms_m:
                            m_kw["multiscale"] = True
                        if pre_tr is not None:
                            m_kw["translate"] = pre_tr
                        seg_lyr = ctx.viewer.add_labels(
                            m_pyr if is_ms_m else m_pyr[0], **m_kw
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
                        if lw is not None and hasattr(lw, "seg_rows"):
                            has_seg_legend = any(r.name == lname for r in lw.seg_rows)
                        else:
                            has_seg_legend = lname in self._added_master_legends

                        if not has_seg_legend and lw is not None:
                            lw.add_ref_row(seg_lyr, lname, "#888888")
                            self._added_master_legends.add(lname)
                        elif lw is not None and hasattr(lw, "register_sample_mask_layer"):
                            lw.register_sample_mask_layer(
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

                # Annotated Regions Mask layer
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
                    if pre_tr is not None:
                        ann_kwargs["translate"] = pre_tr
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

                # Artifact exclusion mask layer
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
                        if pre_tr is not None:
                            excl_kwargs["translate"] = pre_tr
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
                if not has_positive_mask and sub_df is not None:
                    ctx.state.resolved_dfs[sample_name] = sub_df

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
                        translation=pre_tr,
                        register_sample_mask=True,
                    )

                if not sub_df.empty and has_positive_mask:
                    p_lyr, resolved_p_df, s_hex_map = self._add_consolidated_phenotype_layer(
                        mask_or_pyramid=active_mask_list[0],
                        df=sub_df,
                        ref_col=eff_ref_col,
                        type_colors=type_colors,
                        scale_val=scale_val,
                        layer_name=f"[{sample_name}] Phenotypes",
                        sample_name=sample_name,
                        translation=pre_tr,
                    )
                    ctx.state.resolved_dfs[sample_name] = resolved_p_df
                    if p_lyr is not None:
                        sample_layers.append(p_lyr)
                        self._register_layer(p_lyr, "Phenotypes")
                        all_created_pheno_layers.append(p_lyr)
                        merged_pheno_hex_map.update(s_hex_map)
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
                        pre_tr or (0.0, 0.0),
                    )
                    ctx.state.resolved_dfs[sample_name] = resolved_df

                # Bounding box
                bbox_verts = np.array(
                    [
                        [min_y, min_x],
                        [min_y, max_x],
                        [max_y, max_x],
                        [max_y, min_x],
                    ],
                    dtype=np.float64,
                )
                bbox_name = f"Bounds - {sample_name}"
                b_kw: Dict[str, Any] = {
                    "shape_type": "polygon",
                    "edge_width": 5,
                    "edge_color": "yellow",
                    "face_color": "transparent",
                    "name": bbox_name,
                    "features": {"name": [sample_name]},
                    "text": {"string": "{name}", "color": "white", "size": 12, "anchor": "upper_left"},
                    "scale": (scale_val, scale_val),
                    "metadata": {
                        "sample_name": sample_name,
                        "layer_type": "bounds",
                        "base_name": "Sample Bounds",
                    },
                }
                if pre_tr is not None:
                    b_kw["translate"] = pre_tr
                bbox_lyr = ctx.viewer.add_shapes([bbox_verts], **b_kw)
                if lw is not None:
                    lw.add_ref_row(bbox_lyr, bbox_name, "yellow", layer_type="shapes")
                self._register_layer(bbox_lyr, "Sample Bounds")
                sample_layers.append(bbox_lyr)
                ctx.state.sample_layers_map[sample_name] = sample_layers

                @bbox_lyr.events.translate.connect
                def _on_translate(event, bl=bbox_lyr, sl=sample_layers):
                    t = tuple(bl.translate)
                    for lyr in sl:
                        if lyr in ctx.viewer.layers and lyr is not bl:
                            lyr.translate = t

                boundary_path = ctx.state.file_map.get(sample_name)
                if not boundary_path and ctx.state.image_dir:
                    boundary_path = Path(ctx.state.image_dir) / f"{sample_name}_image.tiff"
                if boundary_path:
                    self._try_load_saved_boundary(
                        sample_name, boundary_path, active_mask_list, scale_val, sample_layers
                    )
                    if pre_tr is not None:
                        for b_lyr in sample_layers:
                            if getattr(b_lyr, "name", "").startswith("Boundary -"):
                                b_lyr.translate = pre_tr

            if all_created_pheno_layers and merged_pheno_hex_map:
                existing_all_p = [
                    lyr
                    for lyr in getattr(ctx.viewer, "layers", [])
                    if is_phenotype_labels_layer(lyr)
                ]
                self._register_phenotype_legend_rows(
                    existing_all_p or all_created_pheno_layers,
                    merged_pheno_hex_map,
                )

        with _suspend_canvas_draws(ctx.viewer):
            if lw is not None and hasattr(lw, "suspend_refresh"):
                with lw.suspend_refresh():
                    _render_per_sample_items()
            else:
                _render_per_sample_items()

            if getattr(ctx.state, "channel_groups", None) and lw is not None and hasattr(
                lw, "set_channel_groups"
            ):
                lw.set_channel_groups(ctx.state.channel_groups, emit=False)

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

            # Finalise without triggering redundant post-hoc align redraws when pre-aligned
            self._finalize_canvas(target_sample_names, skip_align=can_prealign)
            self._sync_centroid_legend_mode()
            if getattr(ctx.state, "outer_contour_enabled", False) and callable(
                getattr(ctx, "refresh_outer_contours", None)
            ):
                ctx.refresh_outer_contours()

            self._sync_loaded_pipeline_panels(loaded_pipeline_samples)
        iris_log(
            "IRIS-Viewer",
            "TMA",
            f"Loaded {len(loaded_results)} sample(s) onto canvas.",
        )

    # Canvas Alignment

    def align_samples_on_canvas(
        self, sample_names: Optional[List[str]] = None, gap: Optional[int] = None
    ) -> None:
        """Translate samples onto a proportionally spaced TMA ``_rxcx_`` grid."""
        ctx = self.ctx
        if gap is None:
            gap = self._get_comparison_gap()
        if (
            getattr(ctx.state, "mosaic_core_slots", None)
            and getattr(self, "_mosaic_cached_cores", None)
        ):
            self._on_samples_loaded_virtual_mosaic(
                [], list(self._mosaic_cached_cores.keys()), self._get_effective_scale()
            )
            return
        if sample_names is None:
            sample_names = list(ctx.state.sample_layers_map.keys())

        parsed = []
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

            parsed.append(dict(
                name=s_name, r=0, c=0, h=h, w=w,
                native_cy=native_cy, native_cx=native_cx,
                scale_y=sy, scale_x=sx, bbox_lyr=bbox_lyr,
            ))

        if not parsed:
            return

        for s_item, (r, c) in zip(
            parsed, _assign_tma_grid_rows_cols([str(s["name"]) for s in parsed])
        ):
            s_item["r"] = r
            s_item["c"] = c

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
        self._multi_load_seq += 1
        img_svc = getattr(ctx, "image_svc", None)
        if img_svc is not None and hasattr(img_svc, "_sample_load_seq"):
            img_svc._sample_load_seq += 1
        with _suspend_canvas_draws(ctx.viewer):
            ctx.viewer.layers.clear()
            self._clear_legend_entries()
            self.reset_mosaic_cache(cancel_in_flight=False)
            ctx.state.sample_layers_map.clear()
        if hasattr(ctx.state, "multi_sample_images"):
            ctx.state.multi_sample_images.clear()
        ctx.state.reset_sample_state()
        ctx.state.areas_map.clear()
        ctx.state.current_mapped_df = None
        seg_panel = getattr(ctx, "segmentation_panel", None)
        if seg_panel is not None and hasattr(seg_panel, "sync_sample_scope"):
            all_s = sorted(ctx.state.file_map.keys()) if ctx.state.file_map else []
            seg_panel.sync_sample_scope(all_s, active_samples=[])
        sync_fn = getattr(ctx, "sync_welcome_overlay", None)
        if callable(sync_fn):
            sync_fn()

    # Finalise canvas

    def _finalize_canvas(self, sample_names: List[str], *, skip_align: bool = False) -> None:
        ctx = self.ctx
        all_loaded = list(ctx.state.sample_layers_map.keys())
        if not skip_align and not getattr(ctx.state, "mosaic_core_slots", None):
            self.align_samples_on_canvas(all_loaded)

        source_df = self._resolve_active_source_df()
        all_dfs = []
        for sn in all_loaded:
            if hasattr(ctx.state, "resolved_dfs") and sn in ctx.state.resolved_dfs:
                df = ctx.state.resolved_dfs[sn]
            elif source_df is not None:
                df = get_sample_sub_df(source_df, sn)
            else:
                df = pd.DataFrame()
            if not df.empty:
                df = df.copy()
                df["Image"] = sn
                all_dfs.append(df)

        if all_dfs:
            ctx.state.current_mapped_df = _concat_dfs_safe(all_dfs)

        active_df = (
            source_df
            if (source_df is not None and not source_df.empty)
            else ctx.state.current_mapped_df
        )
        if active_df is not None and not active_df.empty:
            ref_col = self._get_combo_ref_text()
            expr_w = getattr(ctx, "expression_widget", None)
            if expr_w is not None and hasattr(expr_w, "set_data"):
                selected_s = (
                    list(ctx.state.sample_layers_map.keys())
                    or ([ctx.state.current_sample_name] if ctx.state.current_sample_name else [])
                )
                expr_w.set_data(
                    df=active_df,
                    markers=ctx.state.markers,
                    celltype_col=ref_col,
                    selected_samples=selected_s,
                )
            pheno_p = getattr(ctx, "phenotyper_panel", None)
            if pheno_p is not None and hasattr(pheno_p, "set_data"):
                pheno_p.set_data(
                    df=active_df,
                    markers=ctx.state.markers,
                )
            analyzer_p = getattr(ctx, "analyzer_panel", None)
            if analyzer_p is not None and hasattr(analyzer_p, "set_data"):
                analyzer_p.set_data(
                    df=active_df,
                    markers=ctx.state.markers,
                    celltype_col=ref_col,
                    scale_factor=self._get_effective_scale(),
                    ctx=ctx,
                )


    # Saved boundary

    def _resolve_saved_boundary_path(
        self, sample_name: str, img_path: Optional[Path] = None
    ) -> Optional[Path]:
        """Locate ``{sample_name}_boundary.json`` in session bundle, alongside image, or in cache."""
        ctx = self.ctx
        boundary_name = f"{sample_name}_boundary.json"
        bundle_dir = getattr(ctx.state, "session_bundle_dir", None)
        if bundle_dir is not None:
            b_cand = Path(bundle_dir) / "boundaries" / boundary_name
            if b_cand.is_file():
                return b_cand
        eff_img_path = img_path
        if eff_img_path is None:
            eff_img_path = (getattr(ctx.state, "file_map", None) or {}).get(sample_name)
        if eff_img_path is None and getattr(ctx.state, "image_dir", None):
            eff_img_path = Path(ctx.state.image_dir) / f"{sample_name}_image.tiff"
        if eff_img_path is None:
            return None
        boundary_json = None
        try:
            from iris_viewer.io.mask_store import resolve_sidecar_read_path

            boundary_json = resolve_sidecar_read_path(
                Path(eff_img_path).parent, boundary_name
            )
        except ImportError:
            pass
        if boundary_json is None:
            cand = Path(eff_img_path).parent / boundary_name
            boundary_json = cand if cand.exists() else None
        return boundary_json if (boundary_json is not None and boundary_json.exists()) else None

    def _try_load_saved_boundary(
        self,
        sample_name,
        img_path,
        mask_channels,
        scale_val,
        sample_layers,
        *,
        shape_hw: Optional[Tuple[int, int]] = None,
        translate: Optional[Tuple[float, float]] = None,
    ) -> None:
        ctx = self.ctx
        boundary_json = self._resolve_saved_boundary_path(sample_name, img_path)
        if boundary_json is None:
            return
        try:
            from iris_analyzer.density import _infer_polygon_shape_hw
            from iris_viewer.engine.geometry import compute_viable_tissue_area

            with open(boundary_json, "r", encoding="utf-8") as fh:
                saved = json.load(fh)
            incl_polys, excl_polys = _parse_saved_boundary_polygons(saved)
            if not incl_polys:
                return
            lname = f"Boundary - {sample_name}"
            bounds_lyr = next(
                (l for l in ctx.viewer.layers if l.name == f"Bounds - {sample_name}"), None
            )
            t_lyr = ctx.viewer.add_shapes(
                incl_polys,
                shape_type="polygon",
                name=lname,
                edge_width=2,
                edge_color="white",
                face_color="white",
                opacity=0.5,
                visible=False,
                scale=(scale_val, scale_val),
                metadata={
                    "sample_name": sample_name,
                    "layer_type": "tissue_boundary",
                    "base_name": "Tissue Boundaries",
                    "exclusion_polygons": excl_polys,
                },
            )
            if translate is not None:
                t_lyr.translate = translate
            elif bounds_lyr is not None:
                t_lyr.translate = bounds_lyr.translate
            lw = getattr(ctx, "legend_widget", None)
            if lw is not None and hasattr(lw, "add_ref_row"):
                lw.add_ref_row(t_lyr, lname, "#FFFFFF", layer_type="shapes")
            self._register_layer(t_lyr, "Tissue Boundaries")
            self._sync_legend_checkbox("Tissue Boundaries", bool(t_lyr.visible))
            if t_lyr not in sample_layers:
                sample_layers.append(t_lyr)

            ms_img = (getattr(ctx.state, "multi_sample_images", None) or {}).get(sample_name)
            if shape_hw is not None:
                m_shape = (int(shape_hw[0]), int(shape_hw[1]))
            elif mask_channels:
                m_shape = (
                    (int(mask_channels[0].shape[-2]), int(mask_channels[0].shape[-1]))
                    if mask_channels[0].ndim >= 2
                    else mask_channels[0].shape
                )
            elif ms_img is not None and hasattr(ms_img, "shape") and len(ms_img.shape) >= 2:
                m_shape = (int(ms_img.shape[-2]), int(ms_img.shape[-1]))
            else:
                inf_h, inf_w = _infer_polygon_shape_hw(incl_polys, excl_polys)
                m_shape = (inf_h + 16, inf_w + 16)

            def _calc_area(polys_list: List[np.ndarray], s_now: float) -> float:
                cal_now = bool(getattr(ctx.state, "scale_calibrated", False))
                excl_m = (
                    (getattr(ctx.state, "exclusion_masks", None) or {}).get(sample_name)
                    if bool(getattr(ctx.state, "apply_artifact_exclusion", True))
                    else None
                )
                meta_now = getattr(t_lyr, "metadata", None)
                ep_now = (
                    meta_now.get("exclusion_polygons")
                    if isinstance(meta_now, dict)
                    else excl_polys
                )
                verts_arg: Any = polys_list[0] if len(polys_list) == 1 else polys_list
                a_val, _, _ = compute_viable_tissue_area(
                    verts_arg,
                    m_shape,
                    excl_m,
                    s_now,
                    calibrated=cal_now,
                    exclusion_polygons=ep_now or None,
                )
                return float(a_val)

            ctx.state.areas_map[sample_name] = _calc_area(incl_polys, scale_val)

            @t_lyr.events.data.connect
            def _on_polygon_change(event):
                if len(t_lyr.data) > 0:
                    cur_polys = [np.asarray(p, dtype=float) for p in t_lyr.data]
                    ctx.state.areas_map[sample_name] = _calc_area(
                        cur_polys, self._get_effective_scale()
                    )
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

        y_min = x_min = y_max = x_max = None
        mosaic_slots = getattr(ctx.state, "mosaic_core_slots", None) or {}
        if sample_name in mosaic_slots:
            m_slot = mosaic_slots[sample_name]
            sv = scale_val if scale_val > 0 else 1.0
            y_min = float(m_slot.get("ty", 0.0)) * sv
            x_min = float(m_slot.get("tx", 0.0)) * sv
            y_max = (float(m_slot.get("ty", 0.0)) + float(m_slot.get("h", 0.0))) * sv
            x_max = (float(m_slot.get("tx", 0.0)) + float(m_slot.get("w", 0.0))) * sv

        bounds_lyr = None
        if y_min is None:
            layer_idx = get_viewer_layer_index(viewer)
            bounds_candidates = (
                layer_idx.get_by_sample(sample_name)
                if layer_idx is not None
                else list(getattr(viewer, "layers", []))
            )
            for lyr in bounds_candidates:
                if getattr(lyr, "name", "") == f"Bounds - {sample_name}" or (
                    get_layer_type(lyr) == "bounds"
                    and get_layer_sample_name(lyr) == sample_name
                ):
                    bounds_lyr = lyr
                    break

        sample_layers = list(
            getattr(ctx.state, "sample_layers_map", {}).get(sample_name, [])
        )
        if y_min is None and bounds_lyr is None:
            for lyr in sample_layers:
                if getattr(lyr, "name", "") == f"Bounds - {sample_name}" or (
                    get_layer_type(lyr) == "bounds"
                    and get_layer_sample_name(lyr) == sample_name
                ):
                    bounds_lyr = lyr
                    break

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
            cam.zoom = max(1e-5, float(zoom))
        except Exception:
            pass

        if hasattr(ctx.state, "current_sample_name"):
            ctx.state.current_sample_name = sample_name
        lw = getattr(ctx, "legend_widget", None)
        combo_ms = getattr(lw, "combo_mosaic_sample", None) if lw is not None else None
        if combo_ms is not None and hasattr(combo_ms, "findText"):
            idx_ms = combo_ms.findText(sample_name)
            if idx_ms >= 0:
                combo_ms.blockSignals(True)
                combo_ms.setCurrentIndex(idx_ms)
                combo_ms.setEditText(sample_name)
                combo_ms.blockSignals(False)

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

    def _schedule_canvas_legend_refresh(self) -> None:
        """Schedule a coalesced on-canvas legend redraw for high-frequency slider updates."""
        ctx = self.ctx
        lw = getattr(ctx, "legend_widget", None)
        if lw is not None and getattr(lw, "_suspend_refresh_depth", 0) > 0:
            lw._canvas_legend_dirty = True
            return
        cw = getattr(ctx, "control_widget", None)
        if cw is None:
            return
        for attr in ("canvas_legend", "custom_legend", "legend_overlay"):
            cl = getattr(cw, attr, None)
            if cl is None:
                continue
            if hasattr(cl, "_schedule_refresh") and callable(cl._schedule_refresh):
                cl._schedule_refresh()
            elif hasattr(cl, "refresh") and callable(cl.refresh):
                cl.refresh()
            return

    def _clear_legend_entries(self) -> None:
        """Clear legend widget rows and tracked legend entry sets if attached."""
        ctx = self.ctx
        lw = getattr(ctx, "legend_widget", None)
        if lw is not None and hasattr(lw, "clear"):
            lw.clear()
        self._added_master_legends.clear()
        added = getattr(ctx, "added_legend_entries", None)
        if added is not None and hasattr(added, "clear"):
            added.clear()

    def _finish_comparison_loading(self) -> None:
        """Notify comparison widget that canvas loading has finished if attached."""
        comp_w = getattr(self.ctx, "comparison_widget", None)
        if comp_w is not None and hasattr(comp_w, "set_loading_done"):
            comp_w.set_loading_done()

    def _get_comparison_gap(self, default: int = 50) -> int:
        """Return tile gap from comparison widget if attached, else *default*."""
        comp_w = getattr(self.ctx, "comparison_widget", None)
        if comp_w is not None and hasattr(comp_w, "get_gap"):
            return comp_w.get_gap()
        return default

    def _get_combo_ref_text(self, default: str = "cell_type") -> str:
        """Return selected reference column from control_widget.combo_ref if attached."""
        cw = getattr(self.ctx, "control_widget", None)
        combo_ref = getattr(cw, "combo_ref", None) if cw is not None else None
        if combo_ref is not None and hasattr(combo_ref, "currentText"):
            return combo_ref.currentText()
        return default

    def _iter_sibling_layers(self, base_name: str, exclude_layer: Any = None) -> List[Any]:
        """Return viewer layers sharing *base_name* in O(1) via ViewerLayerIndex."""
        viewer = getattr(self.ctx, "viewer", None)
        if viewer is None:
            return []
        layer_idx = get_viewer_layer_index(viewer)
        if layer_idx is not None:
            candidates = layer_idx.get_by_base_name(base_name)
            if not candidates and base_name in ("Sample Bounds", "Tissue Boundaries"):
                candidates = list(getattr(viewer, "layers", []))
        else:
            candidates = list(getattr(viewer, "layers", []))
        return [
            lyr
            for lyr in candidates
            if lyr is not exclude_layer and self._matches_base_name(lyr, base_name)
        ]

    def _sync_sibling_prop(
        self, layer: Any, base_name: str, prop_name: str, val: Any
    ) -> None:
        """Apply *prop_name* = *val* to every indexed sibling layer sharing *base_name*."""
        for lyr in self._iter_sibling_layers(base_name, exclude_layer=layer):
            if not layer_prop_differs(lyr, prop_name, val):
                continue
            prev_sib = getattr(lyr, "_iris_prop_syncing", False)
            lyr._iris_prop_syncing = True
            lyr._iris_ms_syncing = True
            try:
                setattr(lyr, prop_name, val)
            except Exception:
                pass
            finally:
                lyr._iris_ms_syncing = False
                lyr._iris_prop_syncing = prev_sib

    def _register_layer(self, layer, base_name: str) -> None:
        """Attach visibility / colormap / opacity / contrast / contour / blending sync callbacks."""
        if layer is None or getattr(layer, "_iris_ms_registered", False):
            return
        layer._iris_ms_registered = True

        ctx = self.ctx
        layer_idx = get_viewer_layer_index(getattr(ctx, "viewer", None))
        if layer_idx is not None:
            layer_idx.refresh_layer(layer)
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
                if hasattr(layer, "colormap") and not is_phenotype_labels_layer(layer):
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
                self._sync_sibling_prop(layer, base_name, "visible", is_vis)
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
                    if not is_phenotype_labels_layer(layer):
                        self._sync_sibling_prop(layer, base_name, "colormap", cmap)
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
                    self._sync_sibling_prop(layer, base_name, "opacity", op)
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
                    self._sync_sibling_prop(layer, base_name, "contrast_limits", clims)
                    self._schedule_canvas_legend_refresh()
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
                    self._sync_sibling_prop(layer, base_name, "contour", cval)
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
                    self._sync_sibling_prop(layer, base_name, "blending", bval)
                    self._refresh_canvas_legend()
                finally:
                    self._syncing_blending = False

    def _sync_legend_checkbox(self, base_name: str, is_vis: bool) -> None:
        lw = getattr(self.ctx, "legend_widget", None)
        if lw is None:
            return
        chan_reg = getattr(lw, "_channel_registry", None)
        if isinstance(chan_reg, dict) and base_name in chan_reg:
            entry = chan_reg[base_name]
            if isinstance(entry, dict):
                entry["visible"] = bool(is_vis)
            if hasattr(lw, "_refresh_channel_group_headers"):
                lw._refresh_channel_group_headers()

        row_groups = [
            getattr(lw, "seg_rows", []),
            getattr(lw, "ref_ct_rows", []),
            getattr(lw, "cn_rows", []),
            getattr(lw, "spatial_overlay_rows", []),
            getattr(lw, "disagreement_rows", []),
            getattr(lw, "channel_rows", []),
        ]
        mirrors = getattr(lw, "_channel_row_mirrors", None)
        if isinstance(mirrors, dict) and base_name in mirrors:
            row_groups.append(mirrors[base_name])

        seen_rows: set[int] = set()
        for r_list in row_groups:
            for row in r_list or ():
                if id(row) in seen_rows:
                    continue
                seen_rows.add(id(row))
                if getattr(row, "name", "") == base_name:
                    row.checkbox.blockSignals(True)
                    row.checkbox.setChecked(bool(is_vis))
                    row.checkbox.blockSignals(False)

    # Colour loading

    def load_channel_colors(self, filepath: str, show_dialog: bool = True) -> None:
        """Load marker colour mapping from *filepath* and apply to the canvas."""
        self._color_svc.load_channel_colors(filepath, show_dialog=show_dialog)

    def load_celltype_colors(self, filepath: str, show_dialog: bool = True) -> None:
        """Load cell-type colour mapping from *filepath* and apply to the canvas."""
        self._color_svc.load_celltype_colors(filepath, show_dialog=show_dialog)
