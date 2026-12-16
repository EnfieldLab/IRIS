"""Color mapping service for marker channels and cell-type phenotype layers."""
from __future__ import annotations

import types
from pathlib import Path
from typing import Any, Optional

import matplotlib.colors as mcolors
import numpy as np
import pandas as pd
from napari.utils.colormaps import Colormap
from qtpy.QtWidgets import QMessageBox

from iris_common.logging import iris_log, log_warn
from iris_viewer.core.layers import (
    get_layer_base_name,
    get_layer_type,
    get_viewer_layer_index,
    hex_to_rgba_tuple,
    is_phenotype_labels_layer,
    update_phenotype_labels_colormap,
)
from iris_viewer.widgets.styles import DEFAULT_CELLTYPE_PALETTE, DEFAULT_MARKER_COLORS

_NULL_TYPE_STRINGS = {"", "nan", "none", "<na>"}


class ColorService:
    """Centralized CSV/XLSX color resolution for canvas layers and Legend.

    - Loads channel and cell-type color palettes from tables
    - Updates canvas layers, Legend swatches, and persisted state in place
    """

    def __init__(
        self,
        ctx: types.SimpleNamespace,
        default_colors: Optional[dict] = None,
        celltype_colors: Optional[dict] = None,
    ) -> None:
        self.ctx = ctx
        self.default_colors: dict = (
            default_colors if default_colors is not None else dict(DEFAULT_MARKER_COLORS)
        )
        self.celltype_colors: dict = (
            celltype_colors if celltype_colors is not None else {}
        )

    # Colour Resolution & Colormap Helpers

    def get_marker_color(self, marker: str) -> str | Colormap:
        """Resolve hex or named colour for a marker, respecting user overrides."""
        ctx = self.ctx
        # 1. State channel colors
        if hasattr(ctx, "state") and hasattr(ctx.state, "channel_colors"):
            cc = ctx.state.channel_colors
            for k in (marker, marker.lower(), marker.upper()):
                if k in cc:
                    return cc[k]
        # 2. default_colors dict
        for k in (marker, marker.lower(), marker.upper()):
            if k in self.default_colors:
                return self.default_colors[k]
        # 3. Persistent settings
        if hasattr(ctx, "state") and hasattr(ctx.state, "persistent_settings"):
            for k in (marker, marker.lower(), marker.upper()):
                if k in ctx.state.persistent_settings and "colormap" in ctx.state.persistent_settings[k]:
                    cmap = ctx.state.persistent_settings[k]["colormap"]
                    if hasattr(cmap, "colors") and len(cmap.colors) > 0:
                        try:
                            return mcolors.to_hex(cmap.colors[-1][:3])
                        except Exception:
                            pass
                    return cmap
        # 4. Fallback default
        return DEFAULT_MARKER_COLORS.get(marker.upper(), "gray")

    def get_layer_colormap(self, color_val: Any, name: str) -> Any:
        """Convert a hex string or Colormap into a valid napari colormap."""
        if isinstance(color_val, Colormap):
            return color_val
        if isinstance(color_val, str):
            if color_val.startswith("#") or (
                mcolors.is_color_like(color_val)
                and color_val.lower() not in ("gray", "red", "green", "blue", "cyan", "magenta", "yellow")
            ):
                try:
                    rgb = list(mcolors.to_rgb(color_val))
                    colors = np.array([[0, 0, 0, 0], rgb + [1.0]])
                    return Colormap(colors, name=f"custom_{name}")
                except Exception:
                    pass
        return color_val

    @staticmethod
    def _lookup_color_ci(mapping: Any, key: str, key_low: str) -> Optional[str]:
        if not isinstance(mapping, dict) or not mapping:
            return None
        if key in mapping and mapping[key]:
            return str(mapping[key])
        if key_low in mapping and mapping[key_low]:
            return str(mapping[key_low])
        for k, v in mapping.items():
            if v and str(k).strip().lower() == key_low:
                return str(v)
        return None

    def _collect_active_df_celltypes(self) -> list[str]:
        """Collect sorted valid phenotype names from active state DataFrames."""
        state = getattr(self.ctx, "state", None)
        if state is None:
            return []
        active_fn = getattr(state, "get_active_df", None)
        df = active_fn() if callable(active_fn) else None
        if not isinstance(df, pd.DataFrame) or df.empty:
            for attr in ("master_df", "features_df", "current_mapped_df"):
                cand = getattr(state, attr, None)
                if isinstance(cand, pd.DataFrame) and not cand.empty:
                    df = cand
                    break
        if not isinstance(df, pd.DataFrame) or df.empty:
            for rdf in (getattr(state, "resolved_dfs", None) or {}).values():
                if isinstance(rdf, pd.DataFrame) and not rdf.empty:
                    df = rdf
                    break
        if not isinstance(df, pd.DataFrame) or df.empty:
            return []

        pref_col = str(getattr(state, "selected_phenotype_col", "") or "").strip()
        if pref_col == "(No Phenotype Column)":
            pref_col = ""
        target_col = next(
            (
                c
                for c in (
                    pref_col,
                    "cell_type",
                    "Verified_CellType",
                    "CellType",
                    "GROUP",
                    "Phenotype",
                    "Label",
                )
                if c and c in df.columns
            ),
            None,
        )
        if not target_col:
            return []
        return sorted(
            {
                s
                for s in (str(v).strip() for v in df[target_col].dropna().unique())
                if s and s.lower() not in _NULL_TYPE_STRINGS
            }
        )

    def get_celltype_color(self, cell_type: str, fallback: str = "gray") -> str:
        """Resolve hex colour for a cell type, respecting user overrides."""
        ct = str(cell_type or "").strip()
        ct_low = ct.lower()
        if not ct or ct_low in _NULL_TYPE_STRINGS:
            return fallback

        ctx = self.ctx
        state = getattr(ctx, "state", None)
        if state is not None and hasattr(state, "celltype_colors"):
            found = self._lookup_color_ci(state.celltype_colors, ct, ct_low)
            if found:
                return found

        found = self._lookup_color_ci(self.celltype_colors, ct, ct_low)
        if found:
            return found

        msvc = getattr(ctx, "multi_sample_svc", None)
        if msvc is not None and hasattr(msvc, "CELLTYPE_COLORS"):
            found = self._lookup_color_ci(msvc.CELLTYPE_COLORS, ct, ct_low)
            if found:
                return found

        lw = getattr(ctx, "legend_widget", None)
        if lw is not None:
            for row in getattr(lw, "ref_ct_rows", ()) or ():
                r_name = str(getattr(row, "name", "") or "").strip()
                r_hex = getattr(row, "hex_color", None)
                if r_hex and (r_name == ct or r_name.lower() == ct_low):
                    return str(r_hex)

        active_types = self._collect_active_df_celltypes()
        if active_types:
            for idx, valid_ct in enumerate(active_types):
                if valid_ct == ct or valid_ct.lower() == ct_low:
                    return DEFAULT_CELLTYPE_PALETTE[idx % len(DEFAULT_CELLTYPE_PALETTE)]

        return fallback

    def resolve_celltype_palette(
        self,
        cell_types: Any,
        *,
        persist: bool = False,
    ) -> dict[str, str]:
        """Resolve canonical ``{cell_type: hex}`` matching ``IrisPhenotypeMapper`` ordering."""
        unique_valid = sorted(
            {
                s
                for s in (
                    str(ct).strip()
                    for ct in (cell_types or ())
                    if ct is not None and pd.notna(ct)
                )
                if s and s.lower() not in _NULL_TYPE_STRINGS
            }
        )
        resolved: dict[str, str] = {}
        ctx = self.ctx
        state = getattr(ctx, "state", None)
        msvc = getattr(ctx, "multi_sample_svc", None)

        for idx, ct in enumerate(unique_valid):
            cand = self.get_celltype_color(ct, fallback="")
            if not cand:
                cand = DEFAULT_CELLTYPE_PALETTE[idx % len(DEFAULT_CELLTYPE_PALETTE)]
            try:
                hex_c = mcolors.to_hex(cand)
            except Exception:
                hex_c = DEFAULT_CELLTYPE_PALETTE[idx % len(DEFAULT_CELLTYPE_PALETTE)]
            resolved[ct] = hex_c
            if persist:
                ct_low = ct.lower()
                self.celltype_colors[ct] = hex_c
                self.celltype_colors[ct_low] = hex_c
                if state is not None and hasattr(state, "celltype_colors"):
                    state.celltype_colors[ct] = hex_c
                    state.celltype_colors[ct_low] = hex_c
                if msvc is not None and hasattr(msvc, "CELLTYPE_COLORS"):
                    msvc.CELLTYPE_COLORS[ct] = hex_c
                    msvc.CELLTYPE_COLORS[ct_low] = hex_c
        return resolved

    def refresh_phenotype_linked_layers(self) -> int:
        """Sync ``face_color`` on all canvas layers carrying ``metadata['cell_phenotypes']``."""
        viewer = getattr(self.ctx, "viewer", None)
        if viewer is None or not hasattr(viewer, "layers"):
            return 0

        updated_layers = 0
        for layer in list(getattr(viewer, "layers", [])):
            if is_phenotype_labels_layer(layer):
                p_meta = getattr(layer, "metadata", None)
                if isinstance(p_meta, dict):
                    t_rgba = p_meta.setdefault("type_to_rgba", {})
                    for ct_name in list(t_rgba.keys()):
                        hex_c = self.get_celltype_color(str(ct_name), fallback="")
                        if hex_c:
                            t_rgba[ct_name] = hex_to_rgba_tuple(hex_c)
                    update_phenotype_labels_colormap(layer, sync_visibility=True)
                    updated_layers += 1
                continue
            meta = getattr(layer, "metadata", None)
            if not isinstance(meta, dict) or "cell_phenotypes" not in meta:
                continue

            raw_phenos = meta.get("cell_phenotypes")
            if raw_phenos is None:
                continue
            phenotypes_list = list(raw_phenos)

            try:
                alpha = float(meta.get("phenotype_alpha", 0.5))
            except (TypeError, ValueError):
                alpha = 0.5
            if not np.isfinite(alpha):
                alpha = 0.5
            alpha = max(0.0, min(1.0, alpha))

            data = getattr(layer, "data", None)
            if data is not None:
                n_data = len(data)
                if n_data == 0:
                    single_ct = meta.get("cell_type")
                    if single_ct and hasattr(layer, "current_face_color"):
                        hex_c = self.get_celltype_color(str(single_ct), fallback="")
                        if hex_c:
                            try:
                                rgb = mcolors.to_rgb(hex_c)
                                layer.current_face_color = [
                                    float(rgb[0]),
                                    float(rgb[1]),
                                    float(rgb[2]),
                                    alpha,
                                ]
                                meta["legend_color"] = hex_c
                            except Exception:
                                pass
                    continue
                if len(phenotypes_list) != n_data:
                    single_ct = meta.get("cell_type")
                    if single_ct and get_layer_type(layer) == "phenotype":
                        phenotypes_list = [str(single_ct)] * n_data
                        meta["cell_phenotypes"] = phenotypes_list
                    else:
                        continue

            if not phenotypes_list:
                continue

            palette = self.resolve_celltype_palette(phenotypes_list, persist=False)
            rgba = np.empty((len(phenotypes_list), 4), dtype=np.float32)
            rgb_cache: dict[str, tuple[float, float, float]] = {}

            for idx, raw_ct in enumerate(phenotypes_list):
                ct = "" if raw_ct is None else str(raw_ct).strip()
                if not ct or ct.lower() in _NULL_TYPE_STRINGS:
                    rgba[idx] = (0.8, 0.8, 0.8, alpha)
                    continue
                if ct not in rgb_cache:
                    hex_c = palette.get(ct) or self.get_celltype_color(ct, fallback="#CCCCCC")
                    try:
                        r, g, b = mcolors.to_rgb(hex_c)
                    except Exception:
                        r, g, b = (0.8, 0.8, 0.8)
                    rgb_cache[ct] = (float(r), float(g), float(b))
                r, g, b = rgb_cache[ct]
                rgba[idx] = (r, g, b, alpha)

            prev_sync = getattr(layer, "_iris_prop_syncing", False)
            layer._iris_prop_syncing = True
            try:
                if hasattr(layer, "face_color"):
                    layer.face_color = rgba
                if len(rgb_cache) == 1 and get_layer_type(layer) == "phenotype":
                    only_ct = next(iter(rgb_cache))
                    only_hex = palette.get(only_ct) or self.get_celltype_color(only_ct, fallback="")
                    if only_hex:
                        meta["legend_color"] = only_hex
                    if hasattr(layer, "current_face_color") and len(rgba) > 0:
                        layer.current_face_color = [
                            float(rgba[0, 0]),
                            float(rgba[0, 1]),
                            float(rgba[0, 2]),
                            alpha,
                        ]
                updated_layers += 1
            except Exception as exc:
                log_warn(
                    "IRIS-Viewer",
                    "Color",
                    f"Could not refresh phenotype face_color for {getattr(layer, 'name', 'layer')}: {exc}",
                )
            finally:
                layer._iris_prop_syncing = prev_sync

        return updated_layers

    # Channel / Marker colours

    def load_channel_colors(self, filepath: str, show_dialog: bool = True) -> None:
        """Load a marker color map from *filepath* and update layers and Legend."""
        ctx = self.ctx
        try:
            import re
            df = self._read_color_file(filepath)
            if df is None:
                return

            col_norm = {re.sub(r'[^a-z0-9]', '', str(c).lower()): c for c in df.columns}
            m_col = next((col_norm[k] for k in ["markers", "marker", "channel", "channels", "target", "targets", "name"] if k in col_norm), None)
            c_col = next((col_norm[k] for k in ["colors", "color", "colours", "colour", "hex", "code"] if k in col_norm), None)

            if m_col is None or c_col is None:
                if show_dialog:
                    QMessageBox.warning(
                        ctx.control_widget, "Invalid Format",
                        f"File must contain a marker column (e.g. 'markers', 'marker') and a color column (e.g. 'colors', 'color').\nFound columns: {list(df.columns)}",
                    )
                return

            color_map: dict[str, str] = {}
            for _, row in df.iterrows():
                val_m = row[m_col]
                val_c = row[c_col]
                if pd.notna(val_m) and pd.notna(val_c):
                    m = str(val_m).strip()
                    c = str(val_c).strip()
                    if mcolors.is_color_like(c):
                        hex_val = mcolors.to_hex(c)
                        color_map[m.lower()] = hex_val
                        color_map[m] = hex_val
                        color_map[m.upper()] = hex_val

            # 1. Update shared DEFAULT_COLORS dict
            for m_key, hex_c in color_map.items():
                self.default_colors[m_key] = hex_c

            # 2. Update ctx.state.channel_colors and persistent_settings
            if hasattr(ctx, "state"):
                if hasattr(ctx.state, "channel_colors"):
                    ctx.state.channel_colors.update(color_map)
                if hasattr(ctx.state, "markers"):
                    for orig_m in ctx.state.markers:
                        if orig_m.lower() in color_map:
                            self.default_colors[orig_m] = color_map[orig_m.lower()]
                if hasattr(ctx.state, "persistent_settings"):
                    for m_key, hex_c in color_map.items():
                        colors = np.array([[0, 0, 0, 0], list(mcolors.to_rgb(hex_c)) + [1]])
                        cmap = Colormap(colors, name=f"custom_{m_key}")
                        ctx.state.persistent_settings.setdefault(m_key, {})["colormap"] = cmap

            # 3. Update legend rows
            updated = 0
            lw = getattr(ctx, "legend_widget", None)
            if lw:
                chan_reg = getattr(lw, "_channel_registry", None)
                if isinstance(chan_reg, dict):
                    for reg_marker, entry in chan_reg.items():
                        if reg_marker.lower() in color_map and isinstance(entry, dict):
                            entry["color"] = color_map[reg_marker.lower()]

                mirrors_map = getattr(lw, "_channel_row_mirrors", None)
                all_rows = list(getattr(lw, "channel_rows", []) or [])
                if isinstance(mirrors_map, dict):
                    seen_row_ids = {id(r) for r in all_rows}
                    for mirror_list in mirrors_map.values():
                        for m_row in mirror_list:
                            if id(m_row) not in seen_row_ids:
                                seen_row_ids.add(id(m_row))
                                all_rows.append(m_row)

                emitted_markers: set[str] = set()
                for row in all_rows:
                    r_name = getattr(row, "name", "")
                    if r_name.lower() in color_map:
                        c = color_map[r_name.lower()]
                        row.update_swatch_display(c)
                        if r_name not in emitted_markers:
                            emitted_markers.add(r_name)
                            row.colorChanged.emit(row.name, c)
                            updated += 1

            # 4. Update any existing viewer layers
            for layer in ctx.viewer.layers:
                layer_base = get_layer_base_name(layer)
                if layer_base.lower() in color_map and hasattr(layer, "colormap"):
                    c = color_map[layer_base.lower()]
                    self._apply_colormap_to_layer(layer, c)

            unique_markers = len({k.lower() for k in color_map.keys()})
            iris_log("IRIS-Viewer", "Color", f"Applied {unique_markers} marker color(s) from {Path(filepath).name}.")
            if show_dialog:
                QMessageBox.information(
                    ctx.control_widget, "Success",
                    f"Updated {unique_markers} marker color(s).",
                )
        except Exception as exc:
            if show_dialog:
                QMessageBox.critical(
                    ctx.control_widget, "Error",
                    f"Failed to load channel colors:\n{exc}",
                )

    # Cell-type colours

    def load_celltype_colors(self, filepath: str, show_dialog: bool = True) -> None:
        """Load a cell-type color map from *filepath* and update layers and Legend."""
        ctx = self.ctx
        try:
            import re
            df = self._read_color_file(filepath)
            if df is None:
                return

            col_norm = {re.sub(r'[^a-z0-9]', '', str(c).lower()): c for c in df.columns}
            ct_col = next((col_norm[k] for k in ["celltypes", "celltype", "phenotype", "phenotypes", "label", "labels", "cluster", "clusters"] if k in col_norm), None)
            c_col = next((col_norm[k] for k in ["colors", "color", "colours", "colour", "hex", "code"] if k in col_norm), None)

            if ct_col is None or c_col is None:
                if show_dialog:
                    QMessageBox.warning(
                        ctx.control_widget, "Invalid Format",
                        f"File must contain a cell type column (e.g. 'cell_type', 'celltypes', 'phenotype') and a color column (e.g. 'colors', 'color', 'hex').\nFound columns: {list(df.columns)}",
                    )
                return

            color_map: dict[str, str] = {}
            for _, row in df.iterrows():
                val_ct = row[ct_col]
                val_c = row[c_col]
                if pd.notna(val_ct) and pd.notna(val_c):
                    ct = str(val_ct).strip()
                    cv = str(val_c).strip()
                    if mcolors.is_color_like(cv):
                        hex_val = mcolors.to_hex(cv)
                        self.celltype_colors[ct.lower()] = hex_val
                        self.celltype_colors[ct] = hex_val
                        color_map[ct.lower()] = hex_val
                        color_map[ct] = hex_val

            # Persist to state
            if hasattr(ctx, "state"):
                if hasattr(ctx.state, "celltype_colors"):
                    ctx.state.celltype_colors.update(color_map)
                if hasattr(ctx.state, "persistent_settings"):
                    for ct_key, hex_val in color_map.items():
                        colors = np.array([[0, 0, 0, 0], list(mcolors.to_rgb(hex_val)) + [1]])
                        cmap = Colormap(colors, name=f"custom_{ct_key}")
                        ctx.state.persistent_settings.setdefault(ct_key, {})["colormap"] = cmap

            updated = 0
            lw = getattr(ctx, "legend_widget", None)
            if lw:
                for r_list in [
                    getattr(lw, "ref_ct_rows", []),
                    getattr(lw, "seg_rows", []),
                    getattr(lw, "channel_rows", []),
                    getattr(lw, "cn_rows", []),
                    getattr(lw, "spatial_overlay_rows", []),
                    getattr(lw, "disagreement_rows", []),
                ]:
                    for row in r_list:
                        r_name = getattr(row, "name", "")
                        if r_name.lower() in self.celltype_colors:
                            c = self.celltype_colors[r_name.lower()]
                            row.update_swatch_display(c)
                            row.colorChanged.emit(row.name, c)
                            updated += 1

            for layer in ctx.viewer.layers:
                if is_phenotype_labels_layer(layer):
                    meta = getattr(layer, "metadata", None)
                    if isinstance(meta, dict):
                        t_rgba = meta.setdefault("type_to_rgba", {})
                        changed = False
                        for ct_key in list(t_rgba.keys()):
                            c = self.celltype_colors.get(ct_key.lower()) or self.celltype_colors.get(ct_key)
                            if c:
                                t_rgba[ct_key] = hex_to_rgba_tuple(c)
                                changed = True
                        if changed:
                            update_phenotype_labels_colormap(layer, sync_visibility=True)
                    continue
                layer_base = get_layer_base_name(layer)
                if layer_base.lower() in self.celltype_colors:
                    c = self.celltype_colors[layer_base.lower()]
                    if hasattr(layer, "colormap"):
                        self._apply_colormap_to_layer(layer, c)
                    elif self._is_points_layer(layer) and get_layer_type(layer) != "centroids":
                        self._apply_points_color_to_layer(layer, c)

            self.refresh_phenotype_linked_layers()
            cw = getattr(ctx, "control_widget", None)
            if cw is not None:
                for attr in ("canvas_legend", "custom_legend", "legend_overlay"):
                    ov = getattr(cw, attr, None)
                    if ov is not None and hasattr(ov, "refresh"):
                        ov.refresh()
                        break

            unique_cts = len({k.lower() for k in color_map.keys()})
            iris_log("IRIS-Viewer", "Color", f"Applied {unique_cts} cell type color(s) from {Path(filepath).name}.")
            if show_dialog:
                QMessageBox.information(
                    ctx.control_widget, "Success",
                    f"Updated {unique_cts} cell type color(s).",
                )
        except Exception as exc:
            if show_dialog:
                QMessageBox.critical(
                    ctx.control_widget, "Error",
                    f"Failed to load cell type colors:\n{exc}",
                )

    # Helpers

    def _read_color_file(self, filepath: str) -> "pd.DataFrame | None":
        """Return a DataFrame from *filepath* (CSV or XLSX)."""
        path = Path(filepath)
        try:
            return (
                pd.read_excel(filepath)
                if path.suffix.lower() in (".xlsx", ".xls")
                else pd.read_csv(filepath)
            )
        except Exception as exc:
            QMessageBox.critical(
                self.ctx.control_widget, "Read Error",
                f"Could not read colour file:\n{exc}",
            )
            return None

    def _apply_colormap_to_layer(self, layer: Any, hex_color: str) -> None:
        """Push a new two-stop colormap to a specific canvas layer."""
        try:
            colors = np.array([[0, 0, 0, 0], list(mcolors.to_rgb(hex_color)) + [1]])
            layer.colormap = Colormap(colors, name=f"custom_{layer.name}")
            layer_base = get_layer_base_name(layer)
            if hasattr(self.ctx.state, "persistent_settings"):
                self.ctx.state.persistent_settings.setdefault(layer_base, {})["colormap"] = layer.colormap
                self.ctx.state.persistent_settings.setdefault(layer_base.lower(), {})["colormap"] = layer.colormap
                self.ctx.state.persistent_settings.setdefault(layer_base.upper(), {})["colormap"] = layer.colormap
        except Exception as exc:
            log_warn("IRIS-Viewer", "Color", f"Could not set colormap for {layer.name}: {exc}")

    @staticmethod
    def _is_points_layer(layer: Any) -> bool:
        if layer is None:
            return False
        if type(layer).__name__ == "Points" or getattr(layer, "layer_type", None) == "points":
            return True
        meta = getattr(layer, "metadata", None)
        if isinstance(meta, dict) and meta.get("representation") == "centroid":
            return True
        return bool(
            hasattr(layer, "face_color")
            and not hasattr(layer, "colormap")
            and not hasattr(layer, "shape_type")
        )

    @staticmethod
    def _apply_points_color_to_layer(layer: Any, hex_color: str) -> None:
        """Update face color on a centroid Points layer cleanly (preserving phenotype alpha)."""
        try:
            meta = getattr(layer, "metadata", None)
            has_pheno_alpha = isinstance(meta, dict) and (
                "phenotype_alpha" in meta or "cell_phenotypes" in meta
            )
            color_val: Any = hex_color
            alpha: Optional[float] = None
            if has_pheno_alpha:
                try:
                    alpha = float(meta.get("phenotype_alpha", 0.5))
                except (TypeError, ValueError):
                    alpha = 0.5
                rgb = mcolors.to_rgb(hex_color)
                color_val = [float(rgb[0]), float(rgb[1]), float(rgb[2]), alpha]

            if hasattr(layer, "current_face_color"):
                layer.current_face_color = color_val
            if isinstance(meta, dict) and get_layer_type(layer) == "phenotype":
                meta["legend_color"] = hex_color
            data = getattr(layer, "data", None)
            if data is not None and len(data) == 0:
                return
            if hasattr(layer, "face_color"):
                if alpha is not None and data is not None and len(data) > 0:
                    layer.face_color = np.tile(
                        np.array(color_val, dtype=np.float32),
                        (len(data), 1),
                    )
                else:
                    layer.face_color = color_val
        except Exception as exc:
            log_warn(
                "IRIS-Viewer",
                "Color",
                f"Could not set face_color for {getattr(layer, 'name', 'Points')}: {exc}",
            )

    def _apply_colormap_to_layers(self, cell_type: str, hex_color: str) -> None:
        """Push a new color/colormap to every canvas layer matching *cell_type*."""
        target_low = cell_type.lower()
        layer_idx = get_viewer_layer_index(self.ctx.viewer)
        if layer_idx is not None:
            candidates = list(layer_idx.get_by_base_name(cell_type))
            candidates.extend(layer_idx.get_by_base_name("Phenotypes"))
            if not candidates:
                candidates = list(self.ctx.viewer.layers)
        else:
            candidates = list(self.ctx.viewer.layers)

        seen_ids: set[int] = set()
        matched_any = False

        def _apply_one(layer: Any) -> bool:
            if is_phenotype_labels_layer(layer):
                meta = getattr(layer, "metadata", None)
                if isinstance(meta, dict):
                    t_rgba = meta.setdefault("type_to_rgba", {})
                    matched_key = next(
                        (k for k in t_rgba.keys() if str(k).lower() == target_low),
                        None,
                    )
                    if matched_key is not None:
                        t_rgba[matched_key] = hex_to_rgba_tuple(hex_color)
                        update_phenotype_labels_colormap(layer, sync_visibility=True)
                        return True
                return False
            layer_base = get_layer_base_name(layer)
            if layer_base.lower() == target_low:
                if hasattr(layer, "colormap"):
                    self._apply_colormap_to_layer(layer, hex_color)
                elif self._is_points_layer(layer) and get_layer_type(layer) != "centroids":
                    self._apply_points_color_to_layer(layer, hex_color)
                return True
            return False

        for layer in candidates:
            if id(layer) in seen_ids:
                continue
            seen_ids.add(id(layer))
            if _apply_one(layer):
                matched_any = True

        if not matched_any and layer_idx is not None:
            for layer in self.ctx.viewer.layers:
                if id(layer) in seen_ids:
                    continue
                seen_ids.add(id(layer))
                _apply_one(layer)
