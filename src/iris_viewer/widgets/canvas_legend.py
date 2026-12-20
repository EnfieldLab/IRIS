"""On-canvas floating legend overlay for visible Napari layers."""
from __future__ import annotations

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import napari
import numpy as np
from qtpy.QtCore import QEvent, Qt, QTimer
from qtpy.QtGui import QColor, QLinearGradient, QPainter, QPen
from qtpy.QtWidgets import QHBoxLayout, QLabel, QVBoxLayout, QWidget

from iris_viewer.widgets.styles import COLOR_MUTED


def _resolve_mask_group_info(layer):
    """Extract normalized layer metadata and consolidatable status for Active Legend."""
    import re

    raw_name = str(getattr(layer, "name", "") or "")
    base_name = re.sub(r" \[\d+\]$", "", raw_name)
    meta = getattr(layer, "metadata", None)
    layer_type = meta.get("layer_type") if isinstance(meta, dict) else None
    raw_sample = meta.get("sample_name") if isinstance(meta, dict) else None
    sample_name = str(raw_sample).strip() if raw_sample else None
    meta_base_name = meta.get("base_name") if isinstance(meta, dict) else None

    if meta_base_name:
        effective_base = str(meta_base_name).strip()
    elif sample_name and base_name.endswith(f" - {sample_name}"):
        effective_base = base_name[: -len(f" - {sample_name}")].strip() or base_name
    elif base_name.startswith("Artifact Exclusion Mask - "):
        effective_base = "Artifact Exclusion Mask"
        sample_name = sample_name or base_name[len("Artifact Exclusion Mask - ") :].strip() or None
    elif base_name.startswith("Annotated Regions Mask - "):
        effective_base = "Annotated Regions Mask"
        sample_name = sample_name or base_name[len("Annotated Regions Mask - ") :].strip() or None
    else:
        effective_base = base_name

    is_skipped = (
        "Bounds" in raw_name
        or raw_name.startswith("Boundary -")
        or raw_name.startswith("Patch Grid - ")
        or raw_name.startswith("Cell Outer Contour")
        or layer_type
        in (
            "artifact_annotations",
            "bounds",
            "tissue_boundary",
            "roi_preview",
            "review_bbox",
            "disagreement_isolation",
            "outer_mask_contour",
            "patch_grid_frame",
            "patch_grid_contour",
            "patch_split_channel",
        )
        or base_name
        in (
            "Artifact QC Annotations",
            "Segmentation Preview ROI",
            "Review BBox",
            "Curation Selection ROI",
            "Active Disagreement Isolation",
            "Tissue Boundary",
            "Tissue Boundaries",
            "Cell Outer Contour",
        )
        or effective_base
        in (
            "Artifact QC Annotations",
            "Segmentation Preview ROI",
            "Review BBox",
            "Curation Selection ROI",
            "Active Disagreement Isolation",
            "Tissue Boundary",
            "Tissue Boundaries",
            "Cell Outer Contour",
        )
    )

    is_consolidatable = not is_skipped and (
        layer_type
        in (
            "segmentation",
            "annotated_regions",
            "artifact_exclusion",
            "centroids",
            "spatial_overlay",
        )
        or effective_base in ("Annotated Regions Mask", "Artifact Exclusion Mask")
        or base_name.startswith(("Annotated Regions Mask", "Artifact Exclusion Mask"))
        or (
            isinstance(meta, dict)
            and "sample_name" in meta
            and layer_type not in ("channel", "phenotype", "disagreement_method_overlay")
        )
    )

    return {
        "layer_type": layer_type,
        "base_name": base_name,
        "effective_base": effective_base,
        "sample_name": sample_name,
        "is_skipped": is_skipped,
        "is_consolidatable": is_consolidatable,
    }


def _color_value_to_hex(color_val, *, min_alpha: float = 0.01):
    """Convert an RGBA/color scalar or per-item color array to a hex string."""
    if color_val is None:
        return None
    try:
        if isinstance(color_val, np.ndarray):
            arr = color_val
            if arr.size == 0:
                return None
            if arr.ndim >= 2:
                if arr.shape[1] >= 4:
                    opaque = arr[arr[:, 3] >= min_alpha]
                    sample = opaque[0] if len(opaque) > 0 else arr[0]
                else:
                    sample = arr[0]
            else:
                sample = arr
            rgba = mcolors.to_rgba(sample)
        elif isinstance(color_val, (list, tuple)) and color_val and isinstance(
            color_val[0], (list, tuple, np.ndarray)
        ):
            rgba = mcolors.to_rgba(color_val[0])
        else:
            rgba = mcolors.to_rgba(color_val)
        if rgba[3] < min_alpha:
            return None
        return mcolors.to_hex(rgba, keep_alpha=False)
    except Exception:
        return None


def _color_alpha(color_val) -> float:
    """Return representative alpha channel in [0, 1] for a color value or array."""
    if color_val is None:
        return 0.0
    try:
        if isinstance(color_val, np.ndarray):
            arr = color_val
            if arr.size == 0:
                return 0.0
            if arr.ndim >= 2 and arr.shape[1] >= 4:
                return float(np.max(arr[:, 3]))
            sample = arr[0] if arr.ndim >= 2 else arr
            return float(mcolors.to_rgba(sample)[3])
        if isinstance(color_val, (list, tuple)) and color_val and isinstance(
            color_val[0], (list, tuple, np.ndarray)
        ):
            alphas = [float(mcolors.to_rgba(item)[3]) for item in color_val]
            return max(alphas) if alphas else 0.0
        return float(mcolors.to_rgba(color_val)[3])
    except Exception:
        return 0.0


def _relative_luminance(rgb: tuple[float, float, float]) -> float:
    return 0.2126 * float(rgb[0]) + 0.7152 * float(rgb[1]) + 0.0722 * float(rgb[2])


def _ensure_visible_swatch_hex(color_hex: str) -> str:
    """Enforce a minimum perceptual luminance floor on near-black swatches."""
    try:
        r, g, b = mcolors.to_rgb(color_hex)
    except Exception:
        return "#94A3B8"
    luma = _relative_luminance((r, g, b))
    if luma < 0.05 and max(r, g, b) < 0.25:
        floor = 0.62
        if max(r, g, b) <= 1e-6:
            return mcolors.to_hex((0.62, 0.68, 0.76), keep_alpha=False)
        scale = floor / max(luma, 1e-4)
        lifted = tuple(min(1.0, max(0.35, c * scale)) for c in (r, g, b))
        return mcolors.to_hex(lifted, keep_alpha=False)
    return mcolors.to_hex((r, g, b), keep_alpha=False)


def _ensure_visible_text_hex(color_hex: str, *, min_luma: float = 0.40) -> str:
    """Ensure legend text never renders dark-on-dark over the frosted dark card."""
    try:
        r, g, b = mcolors.to_rgb(color_hex)
    except Exception:
        return "#E6EDF3"
    luma = _relative_luminance((r, g, b))
    if luma >= min_luma:
        return mcolors.to_hex((r, g, b), keep_alpha=False)
    # Blend toward crisp slate-white #E6EDF3 preserving hue without washing saturated blues
    target = (0.902, 0.929, 0.953)
    target_luma = _relative_luminance(target)
    t = min(1.0, max(0.0, (min_luma - luma) / max(1e-4, target_luma - luma)))
    blended = tuple(c + t * (tc - c) for c, tc in zip((r, g, b), target))
    return mcolors.to_hex(blended, keep_alpha=False)


class _ColorbarGradientWidget(QWidget):
    """Lightweight horizontal gradient bar for continuous spatial overlays."""

    def __init__(self, stops: list[str], parent=None) -> None:
        super().__init__(parent)
        self._stops = list(stops) or ["#161b22", "#3b82f6", "#f59e0b"]
        self.setFixedSize(144, 10)

    def paintEvent(self, event) -> None:  # noqa: N802
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing, True)
        grad = QLinearGradient(0.0, 0.0, float(max(1, self.width() - 1)), 0.0)
        n = len(self._stops)
        if n == 1:
            grad.setColorAt(0.0, QColor(self._stops[0]))
            grad.setColorAt(1.0, QColor(self._stops[0]))
        else:
            for idx, col in enumerate(self._stops):
                grad.setColorAt(idx / float(n - 1), QColor(col))
        painter.setBrush(grad)
        painter.setPen(QColor(148, 163, 184, 120))
        painter.drawRoundedRect(self.rect().adjusted(0, 0, -1, -1), 2, 2)


def _resolve_colorbar_stops(spec: dict, layer: object) -> list[str]:
    """Sample crisp gradient stops, preferring live Napari layer colormap over static spec."""
    layer_cmap = getattr(layer, "colormap", None)
    if layer_cmap is not None:
        color_dict = getattr(layer_cmap, "color_dict", None)
        is_direct = (
            type(layer_cmap).__name__ == "DirectLabelColormap"
            or isinstance(color_dict, dict)
        )
        colors = getattr(layer_cmap, "colors", None) if not is_direct else None
        if colors is not None and len(colors) > 0:
            start_idx = 0
            try:
                if (
                    len(colors) > 2
                    and len(colors[0]) >= 4
                    and float(colors[0][3]) <= 1e-6
                    and float(colors[-1][3]) > 0.05
                ):
                    start_idx = 1
            except Exception:
                start_idx = 0
            span = max(1, len(colors) - start_idx)
            indices = np.linspace(
                start_idx, len(colors) - 1, min(9, max(2, span))
            ).astype(int)
            stops = []
            for idx in indices:
                try:
                    stops.append(mcolors.to_hex(colors[idx][:3], keep_alpha=False))
                except Exception:
                    pass
            if len(stops) >= 2:
                return stops

    cmap_name = str(
        spec.get("cmap") or spec.get("colormap") or spec.get("cmap_name") or ""
    ).strip()
    if cmap_name:
        try:
            cmap = plt.colormaps.get_cmap(cmap_name)
            return [
                mcolors.to_hex(cmap(pos), keep_alpha=False)
                for pos in np.linspace(0.0, 1.0, 9)
            ]
        except Exception:
            pass
    return ["#0f172a", "#1d4ed8", "#10b981", "#facc15"]


def _format_cbar_bound(val: object) -> str:
    """Format colorbar vmin/vmax bounds cleanly."""
    try:
        f = float(val)
    except (TypeError, ValueError):
        return str(val)
    if not np.isfinite(f):
        return "0"
    if abs(f) >= 1000 or (0.0 < abs(f) < 0.01):
        return f"{f:.2e}"
    if abs(f - round(f)) < 1e-6:
        return f"{int(round(f))}"
    return f"{f:.2f}".rstrip("0").rstrip(".")


def _resolve_layer_color_hex(layer, effective_base: str, base_name: str, layer_type) -> str:
    """Resolve display swatch hex color for a Napari layer in Active Legend."""
    if (
        layer_type in ("annotated_regions", "artifact_exclusion")
        or effective_base in ("Annotated Regions Mask", "Artifact Exclusion Mask")
        or base_name.startswith(("Annotated Regions Mask", "Artifact Exclusion Mask"))
    ):
        return "#FFFFFF"

    meta = getattr(layer, "metadata", None)
    if isinstance(meta, dict) and meta.get("legend_color"):
        meta_hex = _color_value_to_hex(meta.get("legend_color"), min_alpha=0.051)
        if meta_hex:
            return _ensure_visible_swatch_hex(meta_hex)

    if hasattr(layer, "face_color") and not hasattr(layer, "shape_type"):
        pts_hex = _color_value_to_hex(getattr(layer, "face_color", None), min_alpha=0.051)
        if not pts_hex:
            pts_hex = _color_value_to_hex(getattr(layer, "current_face_color", None), min_alpha=0.051)
        if pts_hex:
            return _ensure_visible_swatch_hex(pts_hex)

    if hasattr(layer, "shape_type"):
        shape_types = {str(st).lower() for st in (getattr(layer, "shape_type", None) or [])}
        shapes_style = meta.get("shapes_style") if isinstance(meta, dict) else None
        is_line = (shapes_style == "line") or (
            bool(shape_types) and shape_types <= {"line", "path"}
        )
        if is_line:
            line_hex = _color_value_to_hex(getattr(layer, "edge_color", None), min_alpha=0.051)
            if not line_hex:
                line_hex = _color_value_to_hex(getattr(layer, "current_edge_color", None), min_alpha=0.051)
            if line_hex:
                return _ensure_visible_swatch_hex(line_hex)
        else:
            face_val = getattr(layer, "face_color", None)
            if _color_alpha(face_val) > 0.05:
                fill_hex = _color_value_to_hex(face_val, min_alpha=0.051)
                if fill_hex:
                    return _ensure_visible_swatch_hex(fill_hex)
            edge_hex = _color_value_to_hex(getattr(layer, "edge_color", None), min_alpha=0.051)
            if not edge_hex:
                edge_hex = _color_value_to_hex(getattr(layer, "current_edge_color", None), min_alpha=0.051)
            if edge_hex:
                return _ensure_visible_swatch_hex(edge_hex)
            cur_face_hex = _color_value_to_hex(getattr(layer, "current_face_color", None), min_alpha=0.051)
            if cur_face_hex:
                return _ensure_visible_swatch_hex(cur_face_hex)

    if hasattr(layer, "colormap"):
        cmap = layer.colormap
        color_dict = getattr(cmap, "color_dict", None)
        is_direct = type(cmap).__name__ == "DirectLabelColormap" or isinstance(color_dict, dict)
        if is_direct and isinstance(color_dict, dict):
            positive_keys = sorted(
                (k for k in color_dict.keys() if k is not None and k != 0),
                key=lambda k: (0, int(k)) if isinstance(k, (int, np.integer)) else (1, str(k)),
            )
            for key in positive_keys:
                key_hex = _color_value_to_hex(color_dict[key])
                if key_hex:
                    return _ensure_visible_swatch_hex(key_hex)
            return "#FFFFFF"
        if not is_direct:
            try:
                colors = cmap.colors
                if colors is not None and len(colors) > 0:
                    cmap_hex = _color_value_to_hex(colors[-1], min_alpha=0.0)
                    if cmap_hex:
                        return _ensure_visible_swatch_hex(cmap_hex)
            except Exception:
                pass

    if hasattr(layer, "color") and isinstance(layer.color, dict):
        if 1 in layer.color:
            c1_hex = _color_value_to_hex(layer.color[1])
            if c1_hex:
                return _ensure_visible_swatch_hex(c1_hex)
        for key in sorted(
            (k for k in layer.color.keys() if k is not None and k != 0),
            key=lambda k: (0, int(k)) if isinstance(k, (int, np.integer)) else (1, str(k)),
        ):
            ck_hex = _color_value_to_hex(layer.color[key])
            if ck_hex:
                return _ensure_visible_swatch_hex(ck_hex)

    return "#FFFFFF"


def _format_sample_qualified_name(effective_base: str, base_name: str, sample_name) -> str:
    """Return full sample-qualified display name for a mask layer."""
    if sample_name:
        suffix = f" - {sample_name}"
        if base_name.endswith(suffix):
            return base_name
        return f"{effective_base}{suffix}"
    return base_name


class CanvasLegendOverlay(QWidget):
    def __init__(self, viewer: napari.Viewer):
        qt_viewer = getattr(viewer.window, "_qt_viewer", None)
        canvas_native = (
            getattr(qt_viewer.canvas, "native", None)
            if qt_viewer and hasattr(qt_viewer, "canvas")
            else None
        )
        super().__init__(canvas_native)

        self.viewer = viewer
        self.setAttribute(Qt.WA_TransparentForMouseEvents)  # Let clicks pass through to canvas
        self.setAttribute(Qt.WA_TranslucentBackground, True)

        # UI Layout
        self.layout = QVBoxLayout()
        self.layout.setContentsMargins(9, 9, 9, 9)
        self.layout.setSpacing(2)
        self.layout.setSizeConstraint(QVBoxLayout.SetFixedSize)
        self.setLayout(self.layout)

        self._opacity = 0.0
        self._font_size = 16
        self._custom_pos: tuple[int, int] | None = None
        self.update_style()

        # We need to position it manually on resize events of the viewer window
        if self.parent():
            self.parent().installEventFilter(self)

        # Connect to viewer events
        self._refresh_timer = QTimer(self)
        self._refresh_timer.setSingleShot(True)
        self._refresh_timer.setInterval(0)
        self._refresh_timer.timeout.connect(self._update_legend)
        self._layer_connections = {}

        self.viewer.layers.events.inserted.connect(self._on_layer_inserted)
        self.viewer.layers.events.removed.connect(self._on_layer_removed)
        self.viewer.layers.events.reordered.connect(self._schedule_refresh)

        for existing_layer in list(self.viewer.layers):
            self._bind_layer_events(existing_layer)

        self.hide() # Hidden by default
        self._update_legend()

    def eventFilter(self, obj, event):
        if obj == self.parent() and event.type() in (QEvent.Resize, QEvent.Move):
            self._reposition()
        return super().eventFilter(obj, event)

    def _reposition(self):
        if not self.parent():
            return
        if self._custom_pos is not None:
            px, py = int(self._custom_pos[0]), int(self._custom_pos[1])
            pw = max(20, int(self.parent().width()) - 20)
            ph = max(20, int(self.parent().height()) - 20)
            self.move(max(0, min(px, pw)), max(0, min(py, ph)))
        else:
            self.move(20, 20)
        self.raise_()

    def export_ui_state(self) -> dict:
        """Return JSON-serializable on-canvas legend state."""
        return {
            "opacity": float(self._opacity),
            "font_size": int(self._font_size),
            "custom_pos": list(self._custom_pos) if self._custom_pos is not None else None,
        }

    def apply_ui_state(self, cfg: dict) -> None:
        """Restore on-canvas legend state from *cfg*."""
        if not isinstance(cfg, dict):
            return
        if "custom_pos" in cfg:
            raw_pos = cfg.get("custom_pos")
            if isinstance(raw_pos, (list, tuple)) and len(raw_pos) >= 2:
                self._custom_pos = (int(round(float(raw_pos[0]))), int(round(float(raw_pos[1]))))
            else:
                self._custom_pos = None
        if "opacity" in cfg and cfg["opacity"] is not None:
            self.set_opacity(float(cfg["opacity"]))
        if "font_size" in cfg and cfg["font_size"] is not None:
            self.set_font_size(int(cfg["font_size"]))
        self._reposition()

    def paintEvent(self, event):  # noqa: N802
        if self._opacity > 0.0:
            alpha = int(round(max(0.0, min(1.0, float(self._opacity))) * 255))
            if alpha > 0:
                painter = QPainter(self)
                painter.setRenderHint(QPainter.Antialiasing, True)
                border_alpha = int(round(alpha * 0.75))
                painter.setBrush(QColor(15, 20, 28, alpha))
                if border_alpha > 0:
                    painter.setPen(QPen(QColor(148, 163, 184, border_alpha), 1.0))
                else:
                    painter.setPen(Qt.NoPen)
                painter.drawRoundedRect(self.rect().adjusted(0, 0, -1, -1), 8, 8)
        super().paintEvent(event)

    def update_style(self):
        self._opacity = max(0.0, min(1.0, float(self._opacity)))
        self.setObjectName("CanvasLegendOverlay")
        self.update()

    def set_font_size(self, size: int):
        self._font_size = size
        if self._refresh_timer.isActive():
            self._refresh_timer.stop()
        self._update_legend()

    def set_opacity(self, opacity: float):
        self._opacity = max(0.0, min(1.0, float(opacity)))
        self.update_style()

    def set_visible(self, visible: bool):
        self.setVisible(visible)
        if visible:
            self.raise_()
            if self._refresh_timer.isActive():
                self._refresh_timer.stop()
            self._update_legend()
        elif self._refresh_timer.isActive():
            self._refresh_timer.stop()

    def _schedule_refresh(self, *args):
        """Schedule a coalesced single-shot redraw on the next Qt event-loop tick."""
        if self.isHidden():
            return
        if not self._refresh_timer.isActive():
            self._refresh_timer.start(0)

    def flush_pending_refresh(self):
        """Execute any queued single-shot legend redraw immediately."""
        if self._refresh_timer.isActive():
            self._refresh_timer.stop()
            self._update_legend()
            if self.layout is not None:
                self.layout.activate()
            self.adjustSize()

    def _bind_layer_events(self, layer):
        """Bind legend update listeners once per layer in O(1)."""
        if layer is None or hasattr(layer, "_legend_bound"):
            return
        events = getattr(layer, "events", None)
        if events is None:
            return
        bound_pairs = []
        for ev_name in (
            "visible",
            "colormap",
            "color",
            "contrast_limits",
            "name",
            "data",
            "face_color",
            "edge_color",
            "current_face_color",
            "current_edge_color",
        ):
            ev = getattr(events, ev_name, None)
            if ev is not None and hasattr(ev, "connect"):
                try:
                    ev.connect(self._schedule_refresh)
                    bound_pairs.append((ev, self._schedule_refresh))
                except Exception:
                    pass
        self._layer_connections[id(layer)] = bound_pairs
        layer._legend_bound = True

    def _unbind_layer_events(self, layer):
        """Disconnect legend listeners when *layer* is removed."""
        if layer is None:
            return
        pairs = self._layer_connections.pop(id(layer), ())
        for ev, cb in pairs:
            try:
                ev.disconnect(cb)
            except Exception:
                pass

    def _on_layer_inserted(self, event=None):
        """Handle Napari layer insertion in O(1) without rescanning existing layers."""
        layer = getattr(event, "value", None)
        if layer is not None:
            self._bind_layer_events(layer)
        self._schedule_refresh()

    def _on_layer_removed(self, event=None):
        """Handle Napari layer removal and schedule a coalesced redraw."""
        layer = getattr(event, "value", None)
        if layer is not None:
            self._unbind_layer_events(layer)
        self._schedule_refresh()

    def _on_layers_changed(self, event=None):
        """Compatibility shim for callers invoking _on_layers_changed directly."""
        layer = getattr(event, "value", None)
        if layer is not None:
            self._bind_layer_events(layer)
        else:
            for lyr in list(self.viewer.layers):
                self._bind_layer_events(lyr)
        self._schedule_refresh()

    def refresh(self):
        """Force immediate redraw of on-canvas legend entries."""
        if self._refresh_timer.isActive():
            self._refresh_timer.stop()
        self._update_legend()

    def _update_legend(self, *args):
        if self.isHidden():
            return

        # Clear layout
        def clear_layout(layout):
            while layout.count():
                child = layout.takeAt(0)
                if child.widget():
                    child.widget().deleteLater()
                elif child.layout():
                    clear_layout(child.layout())
                    child.layout().deleteLater()
        clear_layout(self.layout)

        title = QLabel("Active Legend")
        title.setStyleSheet("color: white; font-weight: bold; font-size: 16px; background: transparent;")
        self.layout.addWidget(title)

        has_items = False

        # Add visible layers
        added_channels = set()

        def _append_legend_row(label_text: str, color_hex: str) -> None:
            nonlocal has_items
            swatch_hex = _ensure_visible_swatch_hex(color_hex)
            text_hex = _ensure_visible_text_hex(swatch_hex)
            if (label_text, swatch_hex) in added_channels:
                return
            added_channels.add((label_text, swatch_hex))

            row = QHBoxLayout()
            row.setContentsMargins(0, 0, 0, 0)
            row.setSpacing(8)

            color_box = QLabel()
            color_box.setFixedSize(12, 12)
            color_box.setStyleSheet(
                f"background-color: {swatch_hex}; border: 1px solid #94A3B8; border-radius: 2px;"
            )

            name_lbl = QLabel(label_text)
            name_lbl.setStyleSheet(
                f"color: {text_hex}; font-size: {self._font_size}px; font-weight: bold; background: transparent;"
            )

            row.addWidget(color_box)
            row.addWidget(name_lbl)
            row.addStretch()

            self.layout.addLayout(row)
            has_items = True

        def _append_colorbar_row(spec: dict, target_layer: object, fallback_name: str) -> None:
            nonlocal has_items
            cbar_title = str(spec.get("title") or fallback_name or "Overlay").strip()
            unit = str(spec.get("unit") or "").strip()
            if unit and f"({unit})" not in cbar_title:
                cbar_title = f"{cbar_title} ({unit})"
            vmin = spec.get("vmin", 0.0)
            vmax = spec.get("vmax", 1.0)
            live_clims = getattr(target_layer, "contrast_limits", None)
            if live_clims is not None:
                try:
                    if len(live_clims) >= 2:
                        lo = float(live_clims[0])
                        hi = float(live_clims[1])
                        if np.isfinite(lo) and np.isfinite(hi):
                            vmin, vmax = lo, hi
                except Exception:
                    pass
            stops = _resolve_colorbar_stops(spec, target_layer)
            key = (
                "__colorbar__",
                cbar_title,
                _format_cbar_bound(vmin),
                _format_cbar_bound(vmax),
                tuple(stops),
            )
            if key in added_channels:
                return
            added_channels.add(key)

            card = QWidget()
            card.setObjectName("CanvasLegendColorbarCard")
            card.setStyleSheet("QWidget#CanvasLegendColorbarCard { background-color: transparent; }")
            vbox = QVBoxLayout(card)
            vbox.setContentsMargins(0, 3, 0, 3)
            vbox.setSpacing(2)

            lbl_title = QLabel(cbar_title)
            lbl_title.setStyleSheet(
                f"color: #E6EDF3; font-size: {max(10, int(self._font_size) - 2)}px; font-weight: bold; background: transparent;"
            )
            vbox.addWidget(lbl_title)

            vbox.addWidget(_ColorbarGradientWidget(stops, parent=card))

            bounds_row = QHBoxLayout()
            bounds_row.setContentsMargins(0, 0, 0, 0)
            bounds_row.setSpacing(4)
            lbl_min = QLabel(_format_cbar_bound(vmin))
            lbl_min.setStyleSheet("color: #CBD5E1; font-size: 10px; background: transparent;")
            lbl_max = QLabel(_format_cbar_bound(vmax))
            lbl_max.setAlignment(Qt.AlignRight)
            lbl_max.setStyleSheet("color: #CBD5E1; font-size: 10px; background: transparent;")
            bounds_row.addWidget(lbl_min)
            bounds_row.addStretch()
            bounds_row.addWidget(lbl_max)
            vbox.addLayout(bounds_row)

            self.layout.addWidget(card)
            has_items = True

        # Pre-group all consolidatable mask layers (visible and hidden) by effective_base
        grouped_masks = {}
        layer_info_cache = {}
        for layer in self.viewer.layers:
            info = _resolve_mask_group_info(layer)
            layer_info_cache[id(layer)] = info
            if info["is_consolidatable"]:
                grouped_masks.setdefault(info["effective_base"], []).append(layer)

        has_visible_phenotypes = any(
            bool(getattr(lyr, "visible", False))
            and (
                (
                    isinstance(getattr(lyr, "metadata", None), dict)
                    and lyr.metadata.get("layer_kind") == "phenotype_labels"
                    and any(
                        bool((lyr.metadata.get("phenotype_visible") or {}).get(ct, True))
                        for ct in (lyr.metadata.get("type_to_rgba") or {})
                    )
                )
                or (layer_info_cache.get(id(lyr), {}).get("layer_type") == "phenotype")
            )
            for lyr in self.viewer.layers
        )
        processed_groups = set()

        for layer in self.viewer.layers:
            if not layer.visible:
                continue

            info = layer_info_cache.get(id(layer)) or _resolve_mask_group_info(layer)
            if info["is_skipped"]:
                continue

            meta = getattr(layer, "metadata", None)
            layer_type = info["layer_type"]
            base_name = info["base_name"]
            effective_base = info["effective_base"]

            if (
                layer_type == "centroids"
                or base_name == "Centroids"
                or effective_base == "Centroids"
            ):
                pheno_legend = meta.get("_iris_phenotype_legend") if isinstance(meta, dict) else None
                if not has_visible_phenotypes and pheno_legend:
                    vis_map = (meta.get("phenotype_visible") or {}) if isinstance(meta, dict) else {}
                    entries = (
                        pheno_legend.items()
                        if isinstance(pheno_legend, dict)
                        else [
                            (
                                item.get("label") or item.get("name"),
                                item.get("color") or item.get("hex"),
                            )
                            if isinstance(item, dict)
                            else tuple(item[:2])
                            for item in pheno_legend
                        ]
                    )
                    for p_name, p_hex in entries:
                        if p_name and vis_map.get(p_name, True):
                            _append_legend_row(str(p_name), str(p_hex or "#FFFFFF"))
                    continue
                if has_visible_phenotypes or (isinstance(meta, dict) and "cell_phenotypes" in meta):
                    continue

            cbar_spec = meta.get("_iris_colorbar_spec") if isinstance(meta, dict) else None
            if (
                not isinstance(cbar_spec, dict)
                and layer_type == "spatial_overlay"
                and isinstance(meta, dict)
                and ("vmin" in meta and "vmax" in meta)
                and (meta.get("cmap") or meta.get("cmap_name") or meta.get("colorbar_label"))
            ):
                cbar_spec = {
                    "title": str(meta.get("colorbar_label") or effective_base or base_name),
                    "vmin": meta.get("vmin"),
                    "vmax": meta.get("vmax"),
                    "cmap": meta.get("cmap") or meta.get("cmap_name"),
                }
            if isinstance(cbar_spec, dict):
                _append_colorbar_row(
                    cbar_spec,
                    layer,
                    effective_base if layer_type == "spatial_overlay" else base_name,
                )
                continue

            if (
                isinstance(meta, dict)
                and meta.get("method_colors")
                and layer_type == "disagreement_method_overlay"
            ):
                for m_name, m_hex in meta["method_colors"].items():
                    _append_legend_row(f"{m_name} (QC)", str(m_hex))
                continue

            niche_colors = meta.get("niche_colors") if isinstance(meta, dict) else None
            is_discrete_cn_overlay = (
                isinstance(meta, dict)
                and bool(meta.get("iris_neighborhood_overlay"))
                and meta.get("overlay_mode") == "Discrete CNs (Moving Window / Leiden)"
            )
            if isinstance(niche_colors, dict) or is_discrete_cn_overlay:
                for cn_name, cn_hex in (niche_colors or {}).items():
                    _append_legend_row(str(cn_name), str(cn_hex))
                continue

            if isinstance(meta, dict) and meta.get("layer_kind") == "phenotype_labels":
                t_rgba = meta.get("type_to_rgba") or {}
                vis_map = meta.get("phenotype_visible") or {}
                for ct_name, raw_rgba in t_rgba.items():
                    if not vis_map.get(ct_name, True):
                        continue
                    if isinstance(raw_rgba, str):
                        ct_hex = (
                            raw_rgba
                            if raw_rgba.startswith("#")
                            else mcolors.to_hex(raw_rgba, keep_alpha=False)
                        )
                    else:
                        try:
                            ct_hex = mcolors.to_hex(
                                tuple(float(v) for v in raw_rgba[:3]), keep_alpha=False
                            )
                        except Exception:
                            ct_hex = "#FFFFFF"
                    _append_legend_row(str(ct_name), ct_hex)
                continue

            if info["is_consolidatable"]:
                if effective_base in processed_groups:
                    continue
                processed_groups.add(effective_base)

                all_group = grouped_masks.get(effective_base, [layer])
                vis_group = [lyr for lyr in all_group if lyr.visible]
                if not vis_group:
                    continue

                any_sample_scoped = any(
                    ((getattr(lyr, "metadata", None) or {}).get("selection_scope") == "sample")
                    for lyr in all_group
                )

                if len(all_group) > 1:
                    if len(vis_group) == len(all_group):
                        rep = vis_group[0]
                        rep_info = layer_info_cache.get(id(rep)) or _resolve_mask_group_info(rep)
                        color_hex = _resolve_layer_color_hex(
                            rep,
                            effective_base,
                            rep_info["base_name"],
                            rep_info["layer_type"],
                        )
                        _append_legend_row(effective_base, color_hex)
                    else:
                        for vis_lyr in vis_group:
                            v_info = (
                                layer_info_cache.get(id(vis_lyr))
                                or _resolve_mask_group_info(vis_lyr)
                            )
                            color_hex = _resolve_layer_color_hex(
                                vis_lyr,
                                effective_base,
                                v_info["base_name"],
                                v_info["layer_type"],
                            )
                            label_text = _format_sample_qualified_name(
                                effective_base,
                                v_info["base_name"],
                                v_info["sample_name"],
                            )
                            _append_legend_row(label_text, color_hex)
                else:
                    only_lyr = vis_group[0]
                    o_info = (
                        layer_info_cache.get(id(only_lyr))
                        or _resolve_mask_group_info(only_lyr)
                    )
                    color_hex = _resolve_layer_color_hex(
                        only_lyr,
                        effective_base,
                        o_info["base_name"],
                        o_info["layer_type"],
                    )
                    if any_sample_scoped and o_info["sample_name"]:
                        label_text = _format_sample_qualified_name(
                            effective_base,
                            o_info["base_name"],
                            o_info["sample_name"],
                        )
                    else:
                        label_text = effective_base
                    _append_legend_row(label_text, color_hex)
                continue

            color_hex = _resolve_layer_color_hex(
                layer, effective_base, base_name, layer_type
            )
            _append_legend_row(base_name, color_hex)

        if not has_items:
            empty = QLabel("No active layers")
            empty.setStyleSheet(
                f"color: {COLOR_MUTED}; font-size: 11px; font-style: italic; background: transparent;"
            )
            self.layout.addWidget(empty)


