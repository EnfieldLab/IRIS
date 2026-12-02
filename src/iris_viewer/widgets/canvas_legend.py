"""On-canvas floating legend overlay for visible Napari layers."""
from __future__ import annotations

import napari
from qtpy.QtCore import QEvent, Qt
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
        or layer_type
        in (
            "artifact_annotations",
            "bounds",
            "tissue_boundary",
            "roi_preview",
            "review_bbox",
            "disagreement_isolation",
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
        )
    )

    is_consolidatable = not is_skipped and (
        layer_type in ("segmentation", "annotated_regions", "artifact_exclusion", "centroids")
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


def _resolve_layer_color_hex(layer, effective_base: str, base_name: str, layer_type) -> str:
    """Resolve display swatch hex color for a Napari layer in Active Legend."""
    if (
        layer_type in ("annotated_regions", "artifact_exclusion")
        or effective_base in ("Annotated Regions Mask", "Artifact Exclusion Mask")
        or base_name.startswith(("Annotated Regions Mask", "Artifact Exclusion Mask"))
    ):
        return "#FFFFFF"

    color_hex = "#FFFFFF"
    if hasattr(layer, "colormap"):
        try:
            colors = layer.colormap.colors
            c = colors[-1]
            r, g, b = int(c[0] * 255), int(c[1] * 255), int(c[2] * 255)
            color_hex = f"#{r:02x}{g:02x}{b:02x}"
        except Exception:
            pass
    elif hasattr(layer, "color"):
        try:
            if isinstance(layer.color, dict) and 1 in layer.color:
                c = layer.color[1]
                r, g, b = int(c[0] * 255), int(c[1] * 255), int(c[2] * 255)
                color_hex = f"#{r:02x}{g:02x}{b:02x}"
        except Exception:
            pass
    return color_hex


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
        self.setAttribute(Qt.WA_StyledBackground, True)

        # UI Layout
        self.layout = QVBoxLayout()
        self.layout.setContentsMargins(5, 5, 5, 5)
        self.layout.setSpacing(2)
        self.layout.setSizeConstraint(QVBoxLayout.SetFixedSize)
        self.setLayout(self.layout)

        self._opacity = 0.0
        self._font_size = 16
        self.update_style()

        # We need to position it manually on resize events of the viewer window
        if self.parent():
            self.parent().installEventFilter(self)

        # Connect to viewer events
        self.viewer.layers.events.inserted.connect(self._on_layers_changed)
        self.viewer.layers.events.removed.connect(self._on_layers_changed)
        self.viewer.layers.events.reordered.connect(self._on_layers_changed)

        self.hide() # Hidden by default
        self._on_layers_changed(None)

    def eventFilter(self, obj, event):
        if obj == self.parent() and event.type() in (QEvent.Resize, QEvent.Move):
            self._reposition()
        return super().eventFilter(obj, event)

    def _reposition(self):
        if not self.parent():
            return
        self.move(20, 20)
        self.raise_()

    def update_style(self):
        # Dynamic style based on opacity
        alpha = int(self._opacity * 255)
        self.setObjectName("CanvasLegendOverlay")
        if alpha == 0:
            self.setStyleSheet("""
                QWidget#CanvasLegendOverlay {
                    background-color: transparent;
                    border: none;
                }
            """)
        else:
            self.setStyleSheet(f"""
                QWidget#CanvasLegendOverlay {{
                    background-color: rgba(30, 30, 40, {alpha});
                    border-radius: 5px;
                    border: 1px solid rgba(100, 100, 100, {alpha});
                }}
            """)

    def set_font_size(self, size: int):
        self._font_size = size
        self._update_legend()

    def set_opacity(self, opacity: float):
        self._opacity = opacity
        self.update_style()

    def set_visible(self, visible: bool):
        self.setVisible(visible)
        if visible:
            self.raise_()
            self._update_legend()

    def _on_layers_changed(self, event):
        # We need to bind to visibility/colormap/data changes for new layers
        for layer in self.viewer.layers:
            if not hasattr(layer, '_legend_bound'):
                layer.events.visible.connect(self._update_legend)
                if hasattr(layer, 'events'):
                    if hasattr(layer.events, 'colormap'):
                        layer.events.colormap.connect(self._update_legend)
                    if hasattr(layer.events, 'color'):
                        layer.events.color.connect(self._update_legend)
                    if hasattr(layer.events, 'name'):
                        layer.events.name.connect(self._update_legend)
                    if hasattr(layer.events, 'data'):
                        layer.events.data.connect(self._update_legend)
                layer._legend_bound = True
        self._update_legend()

    def refresh(self):
        """Force immediate redraw of on-canvas legend entries."""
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
        title.setStyleSheet("color: white; font-weight: bold; font-size: 16px;")
        self.layout.addWidget(title)

        has_items = False

        # Add visible layers
        added_channels = set()

        def _append_legend_row(label_text: str, color_hex: str) -> None:
            nonlocal has_items
            if (label_text, color_hex) in added_channels:
                return
            added_channels.add((label_text, color_hex))

            row = QHBoxLayout()
            row.setContentsMargins(0, 0, 0, 0)
            row.setSpacing(8)

            color_box = QLabel()
            color_box.setFixedSize(12, 12)
            color_box.setStyleSheet(
                f"background-color: {color_hex}; border: 1px solid #AAA; border-radius: 2px;"
            )

            name_lbl = QLabel(label_text)
            name_lbl.setStyleSheet(
                f"color: {color_hex}; font-size: {self._font_size}px; font-weight: bold;"
            )

            row.addWidget(color_box)
            row.addWidget(name_lbl)
            row.addStretch()

            self.layout.addLayout(row)
            has_items = True

        # Pre-group all consolidatable mask layers (visible and hidden) by effective_base
        grouped_masks = {}
        layer_info_cache = {}
        for layer in self.viewer.layers:
            info = _resolve_mask_group_info(layer)
            layer_info_cache[id(layer)] = info
            if info["is_consolidatable"]:
                grouped_masks.setdefault(info["effective_base"], []).append(layer)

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
                isinstance(meta, dict)
                and meta.get("method_colors")
                and layer_type == "disagreement_method_overlay"
            ):
                for m_name, m_hex in meta["method_colors"].items():
                    _append_legend_row(f"{m_name} (QC)", str(m_hex))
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
            empty.setStyleSheet(f"color: {COLOR_MUTED}; font-size: 11px; font-style: italic;")
            self.layout.addWidget(empty)


