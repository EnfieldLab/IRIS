"""Helpers for attaching and querying structured metadata and polymorphic layer types."""
from __future__ import annotations

from typing import Any, Callable, Optional, Tuple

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
    return name.split(" [")[0].strip() if " [" in name else name.strip()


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


def _notify_style_changed(layer: Any, prop_name: str) -> None:
    """Invoke the bound style-change callback if present."""
    cb = getattr(layer, "_iris_prop_sync_callback", None)
    if callable(cb):
        cb(layer, prop_name)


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
            _notify_style_changed(layer, "size")
        finally:
            layer._iris_prop_syncing = False

    def _on_current_face_color(_event: Any = None) -> None:
        if getattr(layer, "_iris_prop_syncing", False):
            return
        if _has_selected_items(layer) or not _has_nonempty_data(layer):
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

    for ev_name, handler in (
        ("current_size", _on_current_size),
        ("current_face_color", _on_current_face_color),
        ("current_border_color", _on_current_border_color),
        ("current_symbol", _on_current_symbol),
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
        if _has_selected_items(layer) or not _has_nonempty_data(layer):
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

    for ev_name, handler in (
        ("edge_width", _on_edge_width),
        ("current_edge_color", _on_current_edge_color),
        ("current_face_color", _on_current_face_color),
    ):
        ev = getattr(events, ev_name, None)
        if ev is not None and hasattr(ev, "connect"):
            ev.connect(handler)


def bind_napari_layer_property_sync(
    layer: Any, *, on_style_changed: Optional[Callable[[Any, str], None]] = None
) -> None:
    """Idempotently bind native Napari Points/Shapes property events to update all items.

    - Guards against recursive updates via ``layer._iris_prop_syncing``
    - Skips interactive ``artifact_annotations`` Shapes layers
    - Invokes ``on_style_changed(layer, prop_name)`` after applying global layer updates
    """
    if layer is None:
        return
    if on_style_changed is not None:
        layer._iris_prop_sync_callback = on_style_changed
    if getattr(layer, "_iris_prop_sync_bound", False):
        return
    events = getattr(layer, "events", None)
    if events is None:
        return

    if hasattr(layer, "current_size") and hasattr(layer, "face_color"):
        _bind_points_property_sync(layer, events)
        layer._iris_prop_sync_bound = True
    elif hasattr(layer, "shape_type") and hasattr(layer, "current_edge_width"):
        if get_layer_type(layer) == "artifact_annotations":
            return
        _bind_shapes_property_sync(layer, events)
        layer._iris_prop_sync_bound = True
