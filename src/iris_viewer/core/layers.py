"""Helpers for attaching and querying structured metadata and polymorphic layer types."""
from __future__ import annotations

import inspect
import os
import sys
import weakref
from typing import Any, Callable, Dict, List, Optional, Tuple

import matplotlib.colors as mcolors
import numpy as np


def get_layer_metadata(layer: Any, key: str, default: Any = None) -> Any:
    """Retrieve metadata attribute from a napari layer with fallback."""
    meta = getattr(layer, "metadata", None)
    if isinstance(meta, dict):
        return meta.get(key, default)
    return default


def get_layer_base_name(layer: Any) -> str:
    """Retrieve the base identifier of a layer (channel marker, cell type, or niche).

    Checks layer.metadata first before falling back to string splitting on ' ['.
    """
    meta = getattr(layer, "metadata", None)
    if isinstance(meta, dict):
        for k in ("marker", "cell_type", "niche", "segmentation_name", "base_name"):
            if k in meta and meta[k]:
                return str(meta[k]).strip()

    name = getattr(layer, "name", "")
    if " [" in name:
        return name.split(" [")[0].strip()
    if isinstance(meta, dict) and meta.get("sample_name"):
        sfx = f" - {str(meta['sample_name']).strip()}"
        if sfx != " - " and name.endswith(sfx):
            stripped = name[: -len(sfx)].strip()
            if stripped:
                return stripped
    return name.strip()


def get_layer_sample_name(layer: Any) -> Optional[str]:
    """Retrieve the sample name associated with a layer.

    Checks layer.metadata first before falling back to bracket extraction e.g. '[sample_A]'.
    """
    meta = getattr(layer, "metadata", None)
    if isinstance(meta, dict) and meta.get("sample_name"):
        return str(meta["sample_name"]).strip()

    name = getattr(layer, "name", "")
    if "[" in name and "]" in name:
        return name.split("[")[1].split("]")[0].strip()
    return None


def get_layer_type(layer: Any) -> Optional[str]:
    """Retrieve the semantic role of the layer ('channel', 'phenotype', 'segmentation', 'bounds', 'centroids', etc.)."""
    meta = getattr(layer, "metadata", None)
    if isinstance(meta, dict) and meta.get("layer_type"):
        return str(meta["layer_type"])

    name = getattr(layer, "name", "")
    if name.startswith("Bounds - "):
        return "bounds"
    if name.startswith("Centroids - "):
        return "centroids"
    if name.startswith("Niches - "):
        return "niches"
    if "segmentation" in name.lower() or "mask" in name.lower():
        return "segmentation"
    return None


def _safe_rgba(color_val: Any) -> Optional[Tuple[float, float, float, float]]:
    """Convert a scalar color or RGBA array into a 4-tuple of floats in [0, 1]."""
    if color_val is None:
        return None
    try:
        if isinstance(color_val, np.ndarray):
            arr = color_val
            if arr.size == 0:
                return None
            if arr.ndim >= 2:
                arr = arr[0]
            rgba = mcolors.to_rgba(arr)
        elif isinstance(color_val, (list, tuple)) and color_val and isinstance(
            color_val[0], (list, tuple, np.ndarray)
        ):
            rgba = mcolors.to_rgba(color_val[0])
        else:
            rgba = mcolors.to_rgba(color_val)
        return (float(rgba[0]), float(rgba[1]), float(rgba[2]), float(rgba[3]))
    except (ValueError, TypeError, IndexError):
        return None


def _has_selected_items(layer: Any) -> bool:
    """Return True when the layer currently has selected points or shapes."""
    sel = getattr(layer, "selected_data", None)
    if sel is None:
        return False
    try:
        return len(sel) > 0
    except TypeError:
        return False


def _has_nonempty_data(layer: Any) -> bool:
    """Return True when the layer holds at least one data element."""
    data = getattr(layer, "data", None)
    if data is None:
        return False
    try:
        return len(data) > 0
    except TypeError:
        return False


def layer_prop_differs(layer: Any, prop_name: str, target_val: Any) -> bool:
    """Return True when assigning *target_val* onto ``layer.<prop_name>`` changes it."""
    if not hasattr(layer, prop_name):
        return False
    try:
        cur = getattr(layer, prop_name)
    except Exception:
        return True
    if cur is target_val:
        return False
    try:
        if prop_name == "opacity":
            return abs(float(cur) - float(target_val)) > 1e-6
        if prop_name == "contour":
            return int(cur) != int(target_val)
        if prop_name in ("visible", "blending"):
            return cur != target_val
        if prop_name == "contrast_limits":
            return tuple(float(x) for x in cur) != tuple(float(x) for x in target_val)
        if prop_name == "colormap":
            cur_cd = getattr(cur, "color_dict", None)
            tgt_cd = getattr(target_val, "color_dict", None)
            if isinstance(cur_cd, dict) or isinstance(tgt_cd, dict):
                if not (isinstance(cur_cd, dict) and isinstance(tgt_cd, dict)):
                    return True
                if cur_cd.keys() != tgt_cd.keys():
                    return True
                for k, cv in cur_cd.items():
                    tv = tgt_cd.get(k)
                    if tv is None and cv is None:
                        continue
                    if tv is None or cv is None:
                        return True
                    if not np.allclose(
                        np.asarray(cv, dtype=float),
                        np.asarray(tv, dtype=float),
                        atol=1e-4,
                    ):
                        return True
                return False
            if getattr(cur, "name", None) != getattr(target_val, "name", None):
                return True
            cur_cols = getattr(cur, "colors", None)
            tgt_cols = getattr(target_val, "colors", None)
            if cur_cols is not None and tgt_cols is not None:
                return not np.array_equal(cur_cols, tgt_cols)
            return bool(cur != target_val)
        return bool(cur != target_val)
    except Exception:
        return True


_UNSET = object()


def _callback_arity_info(cb: Callable[..., Any]) -> Tuple[bool, bool]:
    """Return ``(accepts_third_arg, requires_third_arg)`` for *cb*."""
    try:
        sig = inspect.signature(cb)
    except (TypeError, ValueError):
        return False, False
    pos_params: List[inspect.Parameter] = []
    for param in sig.parameters.values():
        if param.kind == inspect.Parameter.VAR_POSITIONAL:
            return True, False
        if param.kind in (
            inspect.Parameter.POSITIONAL_ONLY,
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
        ):
            pos_params.append(param)
    if len(pos_params) >= 3:
        requires_third = pos_params[2].default is inspect.Parameter.empty
        return True, requires_third
    return False, False


def _invoke_style_callback(
    cb: Callable[..., Any],
    layer: Any,
    prop_name: str,
    value: Any = _UNSET,
) -> None:
    """Invoke *cb* with ``(layer, prop_name[, value])`` matching 2-arg and 3-arg callables."""
    accepts_third, requires_third = _callback_arity_info(cb)
    if value is not _UNSET and accepts_third:
        cb(layer, prop_name, value)
    elif value is _UNSET and requires_third:
        cb(layer, prop_name, getattr(layer, prop_name, None))
    else:
        cb(layer, prop_name)


def _notify_style_changed(
    layer: Any,
    prop_name: str,
    value: Any = _UNSET,
) -> None:
    """Invoke all bound style-change callbacks on *layer*."""
    callbacks = getattr(layer, "_iris_prop_sync_callbacks", None)
    if isinstance(callbacks, list) and callbacks:
        for cb in tuple(callbacks):
            if callable(cb):
                _invoke_style_callback(cb, layer, prop_name, value)
        return
    cb = getattr(layer, "_iris_prop_sync_callback", None)
    if callable(cb):
        _invoke_style_callback(cb, layer, prop_name, value)


def _is_multicategory_face_color_layer(layer: Any) -> bool:
    """Return True when per-cell face_color encodes multi-category or scalar values."""
    meta = getattr(layer, "metadata", None)
    if not isinstance(meta, dict):
        return False
    if (
        "cell_cn_ids" in meta
        or bool(meta.get("iris_neighborhood_points"))
        or meta.get("metric") == "nearest_neighbor_distance"
        or meta.get("layer_type") == "centroids"
        or meta.get("scalar_values") is not None
    ):
        return True
    if meta.get("iris_neighborhood_overlay"):
        overlay_mode = str(meta.get("overlay_mode", ""))
        if "Discrete CNs" not in overlay_mode:
            return True
        fc = getattr(layer, "face_color", None)
        if fc is not None:
            try:
                arr = np.asarray(fc, dtype=float)
                if (
                    arr.ndim == 2
                    and arr.shape[0] > 1
                    and not np.allclose(arr, arr[0], atol=1e-4)
                ):
                    return True
            except (TypeError, ValueError):
                pass
    return False


def _is_scalar_zero_transparent_image(layer: Any) -> bool:
    """Return True when Image *layer* uses index 0 as transparent background."""
    meta = getattr(layer, "metadata", None)
    if not isinstance(meta, dict):
        return False
    return meta.get("scalar_mask") is True or bool(
        meta.get("iris_neighborhood_overlay")
    )


def _ensure_transparent_scalar_colormap(layer: Any) -> None:
    """Preserve transparent ``[0, 0, 0, 0]`` background at bin 0 for scalar images."""
    cmap = getattr(layer, "colormap", None)
    colors = getattr(cmap, "colors", None)
    if cmap is None or colors is None:
        return
    try:
        arr = np.asarray(colors, dtype=np.float32)
    except (TypeError, ValueError):
        return
    if arr.ndim != 2 or arr.shape[0] < 2 or arr.shape[1] != 4:
        return
    if arr.shape[0] >= 64 and arr[0, 3] <= 1e-6:
        return

    n_stops = arr.shape[0]
    if n_stops < 64:
        if n_stops == 2 and np.allclose(arr[0, :3], 0.0, atol=1e-6):
            rgb = arr[1, :3].astype(np.float32)
            expanded = np.zeros((256, 4), dtype=np.float32)
            ramps = np.linspace(0.15, 1.0, 255, dtype=np.float32)[:, None]
            expanded[1:, :3] = np.clip(ramps * rgb[None, :], 0.0, 1.0)
            expanded[1:, 3] = 1.0
        elif hasattr(cmap, "map"):
            t = np.linspace(0.0, 1.0, 256)
            expanded = np.asarray(cmap.map(t), dtype=np.float32)
        else:
            idx = np.linspace(0, n_stops - 1, 256)
            lo = np.floor(idx).astype(int)
            hi = np.clip(lo + 1, 0, n_stops - 1)
            frac = (idx - lo)[:, None]
            expanded = ((1.0 - frac) * arr[lo] + frac * arr[hi]).astype(np.float32)
    else:
        expanded = arr.copy()

    if expanded.shape[0] >= 2:
        expanded[0] = np.array([0.0, 0.0, 0.0, 0.0], dtype=np.float32)
        expanded[1:, 3] = np.where(expanded[1:, 3] <= 0.0, 1.0, expanded[1:, 3])

    interp = "zero" if getattr(getattr(layer, "metadata", None) or {}, "get", lambda *_: None)("scalar_mask") else getattr(cmap, "interpolation", "linear")
    cmap_cls = type(cmap)
    try:
        layer.colormap = cmap_cls(
            expanded,
            name=str(getattr(cmap, "name", "iris_scalar")),
            interpolation=interp,
        )
    except Exception:
        try:
            from napari.utils.colormaps import Colormap

            layer.colormap = Colormap(
                expanded,
                name=str(getattr(cmap, "name", "iris_scalar")),
                interpolation=interp,
            )
        except Exception:
            pass


def _bind_points_property_sync(layer: Any, events: Any) -> None:
    """Connect native Napari Points current_* controls to all points when unselected."""

    def _on_current_size(_event: Any = None) -> None:
        if getattr(layer, "_iris_prop_syncing", False):
            return
        if _has_selected_items(layer) or not _has_nonempty_data(layer):
            return
        cur_sz = getattr(layer, "current_size", None)
        if cur_sz is None:
            return
        layer._iris_prop_syncing = True
        try:
            layer.size = float(np.mean(cur_sz))
            refresh_fn = getattr(layer, "refresh", None)
            if callable(refresh_fn):
                refresh_fn()
            _notify_style_changed(layer, "size")
        finally:
            layer._iris_prop_syncing = False

    def _on_current_face_color(_event: Any = None) -> None:
        if getattr(layer, "_iris_prop_syncing", False):
            return
        if (
            _has_selected_items(layer)
            or not _has_nonempty_data(layer)
            or _is_multicategory_face_color_layer(layer)
        ):
            return
        cur_fc = getattr(layer, "current_face_color", None)
        if cur_fc is None:
            return
        layer._iris_prop_syncing = True
        try:
            layer.face_color = cur_fc
            rgba = _safe_rgba(cur_fc)
            meta = getattr(layer, "metadata", None)
            if isinstance(meta, dict) and rgba is not None and rgba[3] > 0.0:
                meta["legend_color"] = mcolors.to_hex(rgba, keep_alpha=False)
            _notify_style_changed(layer, "face_color")
        finally:
            layer._iris_prop_syncing = False

    def _on_current_border_color(_event: Any = None) -> None:
        if getattr(layer, "_iris_prop_syncing", False):
            return
        if _has_selected_items(layer) or not _has_nonempty_data(layer):
            return
        cur_bc = getattr(layer, "current_border_color", None)
        if cur_bc is None:
            return
        layer._iris_prop_syncing = True
        try:
            rgba = _safe_rgba(cur_bc)
            if rgba is not None and rgba[3] > 0.0 and hasattr(layer, "border_width"):
                bw_arr = np.asarray(getattr(layer, "border_width", 0.0), dtype=float)
                if bw_arr.size == 0 or np.all(bw_arr <= 1e-6):
                    layer.border_width = (
                        0.08 if getattr(layer, "border_width_is_relative", True) else 1.0
                    )
            layer.border_color = cur_bc
            _notify_style_changed(layer, "border_color")
        finally:
            layer._iris_prop_syncing = False

    def _on_current_symbol(_event: Any = None) -> None:
        if getattr(layer, "_iris_prop_syncing", False):
            return
        if _has_selected_items(layer) or not _has_nonempty_data(layer):
            return
        cur_sym = getattr(layer, "current_symbol", None)
        if cur_sym is None:
            return
        layer._iris_prop_syncing = True
        try:
            layer.symbol = cur_sym
            _notify_style_changed(layer, "symbol")
        finally:
            layer._iris_prop_syncing = False

    def _make_layer_prop_handler(prop_name: str) -> Callable[[Any], None]:
        def _handler(_event: Any = None) -> None:
            if getattr(layer, "_iris_prop_syncing", False):
                return
            layer._iris_prop_syncing = True
            try:
                _notify_style_changed(layer, prop_name)
            finally:
                layer._iris_prop_syncing = False

        return _handler

    for ev_name, handler in (
        ("current_size", _on_current_size),
        ("current_face_color", _on_current_face_color),
        ("current_border_color", _on_current_border_color),
        ("current_symbol", _on_current_symbol),
        ("opacity", _make_layer_prop_handler("opacity")),
        ("blending", _make_layer_prop_handler("blending")),
    ):
        ev = getattr(events, ev_name, None)
        if ev is not None and hasattr(ev, "connect"):
            ev.connect(handler)


def _bind_shapes_property_sync(layer: Any, events: Any) -> None:
    """Connect native Napari Shapes controls to all shapes when unselected."""

    def _on_edge_width(_event: Any = None) -> None:
        if getattr(layer, "_iris_prop_syncing", False):
            return
        if _has_selected_items(layer) or not _has_nonempty_data(layer):
            return
        cur_ew = getattr(layer, "current_edge_width", None)
        if cur_ew is None:
            return
        target_w = float(cur_ew)
        cur_w = getattr(layer, "edge_width", None)
        cur_arr = (
            np.asarray(cur_w, dtype=float) if cur_w is not None else np.array([], dtype=float)
        )
        if cur_arr.size > 0 and np.allclose(cur_arr, target_w, atol=1e-6):
            return
        layer._iris_prop_syncing = True
        try:
            layer.edge_width = target_w
            _notify_style_changed(layer, "edge_width")
        finally:
            layer._iris_prop_syncing = False

    def _on_current_edge_color(_event: Any = None) -> None:
        if getattr(layer, "_iris_prop_syncing", False):
            return
        if _has_selected_items(layer) or not _has_nonempty_data(layer):
            return
        cur_ec = getattr(layer, "current_edge_color", None)
        if cur_ec is None:
            return
        layer._iris_prop_syncing = True
        try:
            layer.edge_color = cur_ec
            meta = getattr(layer, "metadata", None)
            shape_types = {
                str(st).lower() for st in (getattr(layer, "shape_type", None) or [])
            }
            is_line = (
                isinstance(meta, dict) and meta.get("shapes_style") == "line"
            ) or (bool(shape_types) and shape_types <= {"line", "path"})
            if is_line and isinstance(meta, dict):
                rgba = _safe_rgba(cur_ec)
                if rgba is not None:
                    meta["legend_color"] = mcolors.to_hex(rgba, keep_alpha=False)
            _notify_style_changed(layer, "edge_color")
        finally:
            layer._iris_prop_syncing = False

    def _on_current_face_color(_event: Any = None) -> None:
        if getattr(layer, "_iris_prop_syncing", False):
            return
        if (
            _has_selected_items(layer)
            or not _has_nonempty_data(layer)
            or _is_multicategory_face_color_layer(layer)
        ):
            return
        cur_fc = getattr(layer, "current_face_color", None)
        if cur_fc is None:
            return
        layer._iris_prop_syncing = True
        try:
            cur_rgba = _safe_rgba(cur_fc)
            prev_rgba = _safe_rgba(getattr(layer, "face_color", None))
            apply_color: Any = cur_fc
            if (
                cur_rgba is not None
                and prev_rgba is not None
                and prev_rgba[3] >= 0.2
                and abs(cur_rgba[3] - 1.0) <= 1e-4
            ):
                apply_color = [cur_rgba[0], cur_rgba[1], cur_rgba[2], prev_rgba[3]]
            layer.face_color = apply_color
            meta = getattr(layer, "metadata", None)
            final_rgba = _safe_rgba(apply_color)
            if isinstance(meta, dict) and final_rgba is not None:
                meta["legend_color"] = mcolors.to_hex(final_rgba, keep_alpha=False)
            _notify_style_changed(layer, "face_color")
        finally:
            layer._iris_prop_syncing = False

    def _make_layer_prop_handler(prop_name: str) -> Callable[[Any], None]:
        def _handler(_event: Any = None) -> None:
            if getattr(layer, "_iris_prop_syncing", False):
                return
            layer._iris_prop_syncing = True
            try:
                _notify_style_changed(layer, prop_name)
            finally:
                layer._iris_prop_syncing = False

        return _handler

    for ev_name, handler in (
        ("edge_width", _on_edge_width),
        ("current_edge_color", _on_current_edge_color),
        ("current_face_color", _on_current_face_color),
        ("opacity", _make_layer_prop_handler("opacity")),
        ("blending", _make_layer_prop_handler("blending")),
    ):
        ev = getattr(events, ev_name, None)
        if ev is not None and hasattr(ev, "connect"):
            ev.connect(handler)


def _bind_labels_property_sync(layer: Any, events: Any) -> None:
    """Connect native Napari Labels controls to style-change callbacks."""

    def _make_handler(prop_name: str) -> Callable[[Any], None]:
        def _handler(_event: Any = None) -> None:
            if getattr(layer, "_iris_prop_syncing", False):
                return
            layer._iris_prop_syncing = True
            try:
                _notify_style_changed(layer, prop_name)
            finally:
                layer._iris_prop_syncing = False

        return _handler

    for ev_name in ("opacity", "contour", "blending", "colormap", "color"):
        ev = getattr(events, ev_name, None)
        if ev is not None and hasattr(ev, "connect"):
            ev.connect(_make_handler(ev_name))


def _bind_image_property_sync(layer: Any, events: Any) -> None:
    """Connect native Napari Image controls and preserve index-0 transparency."""

    def _on_colormap(_event: Any = None) -> None:
        if getattr(layer, "_iris_prop_syncing", False):
            return
        layer._iris_prop_syncing = True
        try:
            if _is_scalar_zero_transparent_image(layer):
                _ensure_transparent_scalar_colormap(layer)
            _notify_style_changed(layer, "colormap")
        finally:
            layer._iris_prop_syncing = False

    def _make_handler(prop_name: str) -> Callable[[Any], None]:
        def _handler(_event: Any = None) -> None:
            if getattr(layer, "_iris_prop_syncing", False):
                return
            layer._iris_prop_syncing = True
            try:
                _notify_style_changed(layer, prop_name)
            finally:
                layer._iris_prop_syncing = False

        return _handler

    cmap_ev = getattr(events, "colormap", None)
    if cmap_ev is not None and hasattr(cmap_ev, "connect"):
        cmap_ev.connect(_on_colormap)

    for ev_name in ("opacity", "blending", "contrast_limits"):
        ev = getattr(events, ev_name, None)
        if ev is not None and hasattr(ev, "connect"):
            ev.connect(_make_handler(ev_name))


def _sync_layer_name_metadata_and_index(layer: Any) -> None:
    """Update ``layer.metadata`` name keys and re-index attached ``ViewerLayerIndex`` instances."""
    raw_name = str(getattr(layer, "name", "") or "").strip()
    meta = getattr(layer, "metadata", None)
    if isinstance(meta, dict) and raw_name:
        sample_name = str(meta.get("sample_name") or "").strip()
        clean_base = raw_name
        if sample_name:
            dash_sfx = f" - {sample_name}"
            bracket_sfx = f" [{sample_name}]"
            if raw_name.endswith(dash_sfx):
                stripped = raw_name[: -len(dash_sfx)].strip()
                if stripped:
                    clean_base = stripped
            elif raw_name.endswith(bracket_sfx):
                stripped = raw_name[: -len(bracket_sfx)].strip()
                if stripped:
                    clean_base = stripped
        ltype = str(meta.get("layer_type") or "")
        if (
            "marker" in meta
            or ltype == "channel"
            or meta.get("layer_kind") == "channel"
        ):
            meta["marker"] = clean_base
        if "segmentation_name" in meta or ltype == "segmentation":
            meta["segmentation_name"] = clean_base
        meta["base_name"] = clean_base

    idx_refs = getattr(layer, "_iris_layer_indices", None)
    if isinstance(idx_refs, list):
        alive_refs = []
        for ref in list(idx_refs):
            idx_obj = ref() if callable(ref) else None
            if idx_obj is not None:
                alive_refs.append(ref)
                idx_obj.refresh_layer(layer)
        idx_refs[:] = alive_refs


def _bind_name_property_sync(layer: Any, events: Any) -> None:
    """Connect ``layer.events.name`` to metadata update, index refresh, and style callback."""
    name_ev = getattr(events, "name", None)
    if name_ev is None or not hasattr(name_ev, "connect"):
        return

    def _on_name(_event: Any = None) -> None:
        if getattr(layer, "_iris_prop_syncing", False):
            return
        layer._iris_prop_syncing = True
        try:
            _sync_layer_name_metadata_and_index(layer)
            _notify_style_changed(layer, "name", getattr(layer, "name", ""))
        finally:
            layer._iris_prop_syncing = False

    name_ev.connect(_on_name)


def bind_napari_layer_property_sync(
    layer: Any, *, on_style_changed: Optional[Callable[..., Any]] = None
) -> None:
    """Idempotently bind native Napari layer property events for two-way sync.

    - Guards against recursive updates via ``layer._iris_prop_syncing``
    - Skips interactive ``artifact_annotations`` Shapes layers
    - Invokes ``on_style_changed(layer, prop_name[, value])`` after applying global layer updates
    """
    if layer is None:
        return
    if on_style_changed is not None:
        layer._iris_prop_sync_callback = on_style_changed
        callbacks = getattr(layer, "_iris_prop_sync_callbacks", None)
        if not isinstance(callbacks, list):
            callbacks = []
            layer._iris_prop_sync_callbacks = callbacks
        if on_style_changed not in callbacks:
            callbacks.append(on_style_changed)
    if getattr(layer, "_iris_prop_sync_bound", False):
        return
    events = getattr(layer, "events", None)
    if events is None:
        return
    if get_layer_type(layer) == "artifact_annotations":
        return

    bound_any = False
    if hasattr(layer, "current_size") and hasattr(layer, "face_color"):
        _bind_points_property_sync(layer, events)
        bound_any = True
    elif hasattr(layer, "shape_type") and hasattr(layer, "current_edge_width"):
        _bind_shapes_property_sync(layer, events)
        bound_any = True
    elif hasattr(layer, "contour") and (
        hasattr(layer, "selected_label")
        or type(layer).__name__ == "Labels"
        or get_layer_type(layer) == "segmentation"
    ):
        _bind_labels_property_sync(layer, events)
        bound_any = True
    elif hasattr(layer, "contrast_limits") and hasattr(layer, "colormap"):
        _bind_image_property_sync(layer, events)
        bound_any = True

    name_ev = getattr(events, "name", None)
    if name_ev is not None and hasattr(name_ev, "connect"):
        _bind_name_property_sync(layer, events)
        bound_any = True

    if bound_any:
        layer._iris_prop_sync_bound = True


_DIRECT_LABEL_CMAP_CLS: Any = None
_DIRECT_LABEL_CMAP_SEARCHED: bool = False


def get_direct_label_colormap_cls() -> Any:
    """Resolve Napari DirectLabelColormap across supported versions."""
    global _DIRECT_LABEL_CMAP_CLS, _DIRECT_LABEL_CMAP_SEARCHED
    if _DIRECT_LABEL_CMAP_SEARCHED:
        return _DIRECT_LABEL_CMAP_CLS
    _DIRECT_LABEL_CMAP_SEARCHED = True
    for mod_path in (
        "napari.utils.colormaps",
        "napari.utils.colormaps.colormap",
        "napari.utils",
    ):
        try:
            mod = __import__(mod_path, fromlist=["DirectLabelColormap"])
            cls = getattr(mod, "DirectLabelColormap", None)
            if cls is not None:
                _DIRECT_LABEL_CMAP_CLS = cls
                return cls
        except Exception:
            continue
    return None


def is_phenotype_labels_layer(layer: Any) -> bool:
    """Return True when *layer* is a consolidated phenotype Labels overlay."""
    meta = getattr(layer, "metadata", None)
    return isinstance(meta, dict) and meta.get("layer_kind") == "phenotype_labels"


def hex_to_rgba_tuple(
    color_val: Any, alpha: float = 1.0
) -> Tuple[float, float, float, float]:
    """Convert a hex color string or RGBA sequence to a clamped 4-float tuple."""
    if isinstance(color_val, (tuple, list, np.ndarray)) and len(color_val) >= 3:
        arr = [float(x) for x in color_val[:4]]
        if len(arr) == 3:
            arr.append(float(alpha))
        return (arr[0], arr[1], arr[2], arr[3])
    try:
        rgba = mcolors.to_rgba(str(color_val), alpha=float(alpha))
        return (float(rgba[0]), float(rgba[1]), float(rgba[2]), float(rgba[3]))
    except Exception:
        return (0.8, 0.8, 0.8, float(alpha))


def _resolve_layer_data_dtype(layer_data: Any) -> Any:
    """Extract numpy dtype cleanly from single-scale or multiscale layer data."""
    if layer_data is None:
        return None
    if isinstance(layer_data, (list, tuple)) and len(layer_data) > 0:
        layer_data = layer_data[0]
    return getattr(layer_data, "dtype", None)


def _prepopulate_small_label_cache(
    cmap: Any,
    color_dict: Dict[Optional[int], Tuple[float, float, float, float]],
    data_dtype: Any,
) -> None:
    """Pre-fill uint8/uint16 DirectLabelColormap cache in vectorized C instead of ndindex."""
    if cmap is None or data_dtype is None:
        return
    try:
        np_dt = np.dtype(data_dtype)
        if np_dt not in (np.dtype(np.uint8), np.dtype(np.uint16)):
            return
        cache_dict = getattr(cmap, "_cache_mapping", None)
        if not isinstance(cache_dict, dict):
            return
        from napari.utils.colormaps import colormap_utils

        tex_fn = getattr(colormap_utils, "_texture_dtype", None)
        if not callable(tex_fn):
            return
        n_uniq = int(getattr(cmap, "_num_unique_colors", len(color_dict)))
        target_dt = tex_fn(n_uniq, np_dt)
        if target_dt != np_dt:
            return
        n_slots = int(np.iinfo(target_dt).max) + 1
        none_rgba = color_dict.get(None, (0.0, 0.0, 0.0, 0.0))
        lut = np.empty((n_slots, 4), dtype=np.float32)
        lut[:] = np.asarray(none_rgba, dtype=np.float32)
        for k, val in color_dict.items():
            if k is not None and 0 <= int(k) < n_slots:
                lut[int(k)] = np.asarray(val, dtype=np.float32)
        cache_dict[(np_dt, target_dt)] = lut
    except Exception:
        pass


def _sync_numba_env_before_direct_colormap() -> None:
    """Sync Numba thread config with os.environ before DirectLabelColormap uses numba.typed."""
    nb_cfg = sys.modules.get("numba.core.config")
    if nb_cfg is None:
        return
    nb_par = sys.modules.get("numba.np.ufunc.parallel")
    if bool(getattr(nb_par, "_is_initialized", False)):
        raw_threads = getattr(nb_cfg, "NUMBA_NUM_THREADS", 1)
        os.environ["NUMBA_NUM_THREADS"] = str(
            int(1 if raw_threads is None else raw_threads)
        )
        return
    reload_fn = getattr(nb_cfg, "reload_config", None)
    if callable(reload_fn):
        try:
            reload_fn()
        except RuntimeError:
            pass


def build_phenotype_direct_colormap(
    meta: Dict[str, Any], *, data_dtype: Any = None
) -> Any:
    """Build a zero-copy DirectLabelColormap from consolidated phenotype metadata."""
    _sync_numba_env_before_direct_colormap()
    transparent = (0.0, 0.0, 0.0, 0.0)
    color_dict: Dict[Optional[int], Tuple[float, float, float, float]] = {
        0: transparent,
        None: transparent,
    }
    id_mode = str(meta.get("id_mode", "direct"))
    type_to_rgba = meta.get("type_to_rgba") or {}
    vis_map = meta.get("phenotype_visible") or {}

    resolved_type_rgba: Dict[str, Tuple[float, float, float, float]] = {}
    for ct, raw_rgba in type_to_rgba.items():
        if vis_map.get(ct, True):
            resolved_type_rgba[ct] = hex_to_rgba_tuple(raw_rgba)
        else:
            resolved_type_rgba[ct] = transparent

    if id_mode == "lut":
        type_to_code = meta.get("type_to_code") or {}
        for ct, code in type_to_code.items():
            c_int = int(code)
            if c_int > 0:
                color_dict[c_int] = resolved_type_rgba.get(ct, transparent)
    else:
        cell_to_type = meta.get("cell_to_type") or {}
        for cid, ct in cell_to_type.items():
            c_int = int(cid)
            if c_int > 0:
                color_dict[c_int] = resolved_type_rgba.get(ct, transparent)

    # Napari treats {0: transparent, None: transparent} as default and resets to random AUTO
    if len(color_dict) <= 2:
        color_dict[1] = transparent

    cmap_cls = get_direct_label_colormap_cls()
    if cmap_cls is None:
        return color_dict
    cmap = cmap_cls(color_dict=color_dict)
    _prepopulate_small_label_cache(cmap, color_dict, data_dtype)
    return cmap


def update_phenotype_labels_colormap(
    layer: Any, *, sync_visibility: bool = True
) -> None:
    """Rebuild and assign the DirectLabelColormap on a phenotype Labels layer."""
    if not is_phenotype_labels_layer(layer):
        return
    meta = getattr(layer, "metadata", None)
    if not isinstance(meta, dict):
        return
    data_dtype = _resolve_layer_data_dtype(getattr(layer, "data", None))
    cmap = build_phenotype_direct_colormap(meta, data_dtype=data_dtype)
    was_syncing = getattr(layer, "_iris_prop_syncing", False)
    layer._iris_prop_syncing = True
    try:
        if hasattr(layer, "colormap"):
            layer.colormap = cmap
        if sync_visibility and hasattr(layer, "visible"):
            vis_map = meta.get("phenotype_visible") or {}
            if vis_map:
                layer.visible = any(bool(v) for v in vis_map.values())
            else:
                layer.visible = False
        refresh_fn = getattr(layer, "refresh", None)
        if callable(refresh_fn):
            try:
                refresh_fn()
            except Exception:
                pass
    finally:
        layer._iris_prop_syncing = was_syncing


def resolve_points_blending() -> str:
    """Return ``translucent_no_depth`` when supported by Napari, else ``translucent``."""
    try:
        from napari.layers.base._base_constants import Blending

        vals = {getattr(m, "value", str(m)).lower() for m in Blending}
        if "translucent_no_depth" in vals:
            return "translucent_no_depth"
    except Exception:
        pass
    try:
        from napari.layers import Points  # noqa: F401

        return "translucent_no_depth"
    except Exception:
        return "translucent"


def compute_calibrated_soma_size_px(
    mpp: float = 1.0,
    *,
    calibrated: bool = False,
) -> float:
    """Compute continuous calibrated soma diameter in pixels: ``max(1.5, 8.0 / mpp)``."""
    try:
        eff = float(mpp)
    except (TypeError, ValueError):
        eff = 1.0
    if not calibrated or not np.isfinite(eff) or eff <= 0.0:
        eff = 1.0
    return float(max(1.5, 8.0 / eff))


def is_consolidated_centroid_layer(layer: Any) -> bool:
    """Return True when *layer* is a consolidated per-point RGBA Centroids layer."""
    if layer is None:
        return False
    meta = getattr(layer, "metadata", None)
    if not isinstance(meta, dict):
        return False
    if meta.get("layer_type") == "phenotype" and meta.get("representation") == "centroid":
        return False
    return bool(
        isinstance(meta.get("_iris_phenotype_legend"), (dict, list, tuple))
        or (
            (get_layer_type(layer) == "centroids" or meta.get("layer_type") == "centroids")
            and "cell_phenotypes" in meta
        )
    )


def refresh_consolidated_centroid_layer(
    layer: Any,
    *,
    sync_visibility: bool = True,
    size_px: Optional[float] = None,
) -> None:
    """Rebuild per-point RGBA colors, update continuous float size, and trigger VBO refresh."""
    if layer is None:
        return
    meta = getattr(layer, "metadata", None)
    was_sync = getattr(layer, "_iris_prop_syncing", False)
    layer._iris_prop_syncing = True
    try:
        if isinstance(meta, dict) and meta.get("cell_phenotypes") is not None:
            raw_phenos = meta.get("cell_phenotypes")
            n_phenos = len(raw_phenos) if raw_phenos is not None else 0
            vis_map = meta.get("phenotype_visible") or {}
            legend_map = meta.get("_iris_phenotype_legend")
            hex_lookup: Dict[str, str] = {}
            if isinstance(legend_map, dict):
                hex_lookup = {str(k): str(v) for k, v in legend_map.items()}
            elif isinstance(legend_map, (list, tuple)):
                for item in legend_map:
                    if isinstance(item, dict):
                        k = item.get("label") or item.get("name")
                        v = item.get("color") or item.get("hex")
                        if k and v:
                            hex_lookup[str(k)] = str(v)
                    elif isinstance(item, (list, tuple)) and len(item) >= 2:
                        hex_lookup[str(item[0])] = str(item[1])
            try:
                alpha_on = float(meta.get("phenotype_alpha", 0.7))
            except (TypeError, ValueError):
                alpha_on = 0.7

            if n_phenos > 0:
                cached = meta.get("_iris_pheno_lut_cache")
                cached_key = getattr(layer, "_iris_pheno_lut_key", None)
                if (
                    isinstance(cached, tuple)
                    and len(cached) == 2
                    and isinstance(cached_key, tuple)
                    and len(cached_key) == 2
                    and cached_key[0] is raw_phenos
                    and cached_key[1] == n_phenos
                    and len(cached[1]) == n_phenos
                ):
                    unique_cts, inv_codes = cached
                else:
                    if isinstance(raw_phenos, np.ndarray) and raw_phenos.dtype.kind in ("U", "S"):
                        pheno_arr = np.asarray(raw_phenos, dtype=str)
                    elif any(x is None for x in raw_phenos):
                        pheno_arr = np.asarray(
                            ["" if x is None else str(x) for x in raw_phenos],
                            dtype=str,
                        )
                    else:
                        pheno_arr = np.asarray(raw_phenos, dtype=str)
                    unique_cts, inv_codes = np.unique(pheno_arr, return_inverse=True)
                    meta["_iris_pheno_lut_cache"] = (unique_cts, inv_codes)
                    try:
                        layer._iris_pheno_lut_key = (raw_phenos, n_phenos)
                    except Exception:
                        pass

                lut_rgba = np.empty((len(unique_cts), 4), dtype=np.float32)
                for u_idx, ct_val in enumerate(unique_cts):
                    ct_str = str(ct_val)
                    is_on = bool(vis_map.get(ct_str, True)) if ct_str else True
                    lut_rgba[u_idx] = hex_to_rgba_tuple(
                        hex_lookup.get(ct_str, "#CCCCCC"),
                        alpha=alpha_on if is_on else 0.0,
                    )
                rgba_rows = lut_rgba[inv_codes]
                if hasattr(layer, "face_color"):
                    layer.face_color = rgba_rows
            if sync_visibility and hasattr(layer, "visible") and vis_map:
                layer.visible = any(bool(v) for v in vis_map.values())

        if size_px is not None:
            f_sz = float(max(1.0, min(200.0, float(size_px))))
            if hasattr(layer, "current_size"):
                layer.current_size = f_sz
            data = getattr(layer, "data", None)
            if (data is None or len(data) > 0) and hasattr(layer, "size"):
                layer.size = f_sz

        refresh_fn = getattr(layer, "refresh", None)
        if callable(refresh_fn):
            try:
                refresh_fn()
            except Exception:
                pass
    finally:
        layer._iris_prop_syncing = was_sync


class ViewerLayerIndex:
    """Incremental O(1) index of viewer layers keyed by base name and sample name."""

    def __init__(self, viewer: Any) -> None:
        self.viewer = viewer
        self._layers_by_base_name: Dict[str, List[Any]] = {}
        self._layers_by_sample: Dict[str, List[Any]] = {}
        self._layer_keys: Dict[int, Tuple[Any, str, Optional[str]]] = {}
        self._bound_layer_ids: set[int] = set()
        self._has_events: bool = False
        self._connect_viewer_events()
        self.rebuild()

    def _connect_viewer_events(self) -> None:
        layers = getattr(self.viewer, "layers", None)
        events = getattr(layers, "events", None)
        if events is None:
            return
        inserted_ev = getattr(events, "inserted", None)
        removed_ev = getattr(events, "removed", None)
        if inserted_ev is not None and hasattr(inserted_ev, "connect"):
            inserted_ev.connect(self._on_layer_inserted)
            self._has_events = True
        if removed_ev is not None and hasattr(removed_ev, "connect"):
            removed_ev.connect(self._on_layer_removed)

    def _on_layer_inserted(self, event: Any = None) -> None:
        layer = getattr(event, "value", None)
        if layer is not None:
            self.add_layer(layer)

    def _on_layer_removed(self, event: Any = None) -> None:
        layer = getattr(event, "value", None)
        if layer is not None:
            self.remove_layer(layer)

    def _on_layer_renamed(self, event: Any = None) -> None:
        layer = getattr(event, "source", None)
        if layer is not None:
            self.refresh_layer(layer)

    def rebuild(self) -> None:
        """Scan viewer.layers once to populate O(1) lookup buckets."""
        self._layers_by_base_name.clear()
        self._layers_by_sample.clear()
        self._layer_keys.clear()
        for lyr in list(getattr(self.viewer, "layers", []) or []):
            self.add_layer(lyr)

    def add_layer(self, layer: Any) -> None:
        """Index *layer* by its resolved base name and sample name."""
        if layer is None:
            return
        lid = id(layer)
        if lid in self._layer_keys:
            self.refresh_layer(layer)
            return
        bname = get_layer_base_name(layer)
        sname = get_layer_sample_name(layer)
        self._layers_by_base_name.setdefault(bname, []).append(layer)
        if sname:
            self._layers_by_sample.setdefault(sname, []).append(layer)
        self._layer_keys[lid] = (layer, bname, sname)
        try:
            idx_refs = getattr(layer, "_iris_layer_indices", None)
            if not isinstance(idx_refs, list):
                idx_refs = []
                layer._iris_layer_indices = idx_refs
            if all(ref() is not self for ref in idx_refs if callable(ref)):
                idx_refs.append(weakref.ref(self))
        except Exception:
            pass
        if lid not in self._bound_layer_ids:
            events = getattr(layer, "events", None)
            name_ev = getattr(events, "name", None)
            if name_ev is not None and hasattr(name_ev, "connect"):
                try:
                    name_ev.connect(self._on_layer_renamed)
                    self._bound_layer_ids.add(lid)
                except Exception:
                    pass

    def remove_layer(self, layer: Any) -> None:
        """Remove *layer* from all O(1) lookup buckets."""
        if layer is None:
            return
        lid = id(layer)
        if lid in self._bound_layer_ids:
            self._bound_layer_ids.discard(lid)
            events = getattr(layer, "events", None)
            name_ev = getattr(events, "name", None)
            if name_ev is not None and hasattr(name_ev, "disconnect"):
                try:
                    name_ev.disconnect(self._on_layer_renamed)
                except Exception:
                    pass
        idx_refs = getattr(layer, "_iris_layer_indices", None)
        if isinstance(idx_refs, list):
            idx_refs[:] = [
                ref
                for ref in idx_refs
                if callable(ref) and ref() is not None and ref() is not self
            ]
        entry = self._layer_keys.pop(lid, None)
        if entry is None:
            return
        _, bname, sname = entry
        bucket = self._layers_by_base_name.get(bname)
        if bucket is not None:
            try:
                bucket.remove(layer)
            except ValueError:
                pass
            if not bucket:
                self._layers_by_base_name.pop(bname, None)
        if sname:
            sbucket = self._layers_by_sample.get(sname)
            if sbucket is not None:
                try:
                    sbucket.remove(layer)
                except ValueError:
                    pass
                if not sbucket:
                    self._layers_by_sample.pop(sname, None)

    def refresh_layer(self, layer: Any) -> None:
        """Re-index *layer* in O(1) after its name or metadata changed."""
        if layer is None:
            return
        lid = id(layer)
        entry = self._layer_keys.get(lid)
        if entry is None:
            self.add_layer(layer)
            return
        _, old_bname, old_sname = entry
        new_bname = get_layer_base_name(layer)
        new_sname = get_layer_sample_name(layer)
        if old_bname == new_bname and old_sname == new_sname:
            return
        old_bucket = self._layers_by_base_name.get(old_bname)
        if old_bucket is not None:
            try:
                old_bucket.remove(layer)
            except ValueError:
                pass
            if not old_bucket:
                self._layers_by_base_name.pop(old_bname, None)
        if old_sname:
            old_sbucket = self._layers_by_sample.get(old_sname)
            if old_sbucket is not None:
                try:
                    old_sbucket.remove(layer)
                except ValueError:
                    pass
                if not old_sbucket:
                    self._layers_by_sample.pop(old_sname, None)
        self._layers_by_base_name.setdefault(new_bname, []).append(layer)
        if new_sname:
            self._layers_by_sample.setdefault(new_sname, []).append(layer)
        self._layer_keys[lid] = (layer, new_bname, new_sname)

    def get_by_base_name(self, base_name: str) -> List[Any]:
        """Return layers matching *base_name* in O(1)."""
        if not self._has_events:
            self.rebuild()
        return list(self._layers_by_base_name.get(base_name, ()))

    def get_by_sample(self, sample_name: str) -> List[Any]:
        """Return layers belonging to *sample_name* in O(1)."""
        if not self._has_events:
            self.rebuild()
        return list(self._layers_by_sample.get(sample_name, ()))


def get_viewer_layer_index(viewer: Any) -> Optional[ViewerLayerIndex]:
    """Return the cached ViewerLayerIndex attached to *viewer*, creating it lazily."""
    if viewer is None:
        return None
    idx = getattr(viewer, "_iris_layer_index", None)
    if isinstance(idx, ViewerLayerIndex):
        return idx
    idx = ViewerLayerIndex(viewer)
    try:
        viewer._iris_layer_index = idx
    except Exception:
        pass
    return idx


__all__ = [
    "ViewerLayerIndex",
    "bind_napari_layer_property_sync",
    "build_phenotype_direct_colormap",
    "compute_calibrated_soma_size_px",
    "get_direct_label_colormap_cls",
    "get_layer_base_name",
    "get_layer_metadata",
    "get_layer_sample_name",
    "get_layer_type",
    "get_viewer_layer_index",
    "hex_to_rgba_tuple",
    "is_consolidated_centroid_layer",
    "is_phenotype_labels_layer",
    "layer_prop_differs",
    "refresh_consolidated_centroid_layer",
    "resolve_points_blending",
    "update_phenotype_labels_colormap",
]

