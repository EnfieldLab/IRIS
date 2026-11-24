"""
iris_viewer.app.services.multi_sample_service
=============================================
Orchestrates loading of TMA cores / tissue sections onto the napari canvas.

Responsibilities
----------------
- Loading image + mask + annotations for multiple samples
- TMA grid auto-alignment using the ``_rxcx_`` sample-name convention
- Bounding-box construction and per-sample layer synchronisation
- Cell-type phenotype overlay rendering via ``IrisPhenotypeMapper``
- Tissue boundary save / restore

Annotation loading is handled by :class:`AnnotationService`.
Colour file loading is handled by :class:`ColorService`.
All state mutations go through ``self.ctx`` (the shared ``SimpleNamespace``).
Thread-safety: all napari calls happen on the Qt main thread;
pixel-level I/O runs inside a ``thread_worker``.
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
from iris_viewer.core.layers import get_layer_base_name, get_layer_sample_name, get_layer_type
from iris_viewer.engine.geometry import ensure_spatial_coordinates
from iris_viewer.io.data_adapter import IrisPhenotypeMapper
from iris_viewer.io.loaders import load_existing_mask, load_multichannel_tiff

try:
    from napari.layers import Image, Labels, Points, Shapes
except ImportError:
    Image = Labels = Points = Shapes = ()  # type: ignore


def get_sample_sub_df(df: pd.DataFrame, sample_name: str) -> pd.DataFrame:
    """Extract rows belonging to a sample with tiered name matching.

    Args:
        df: Input DataFrame containing an 'Image' or sample identifier column.
        sample_name: Target sample name or filename to extract.

    Returns:
        Filtered DataFrame subset containing cells belonging to the specified sample.
    """
    if df is None or df.empty:
        return pd.DataFrame()
    res = pd.DataFrame()
    if "Image" not in df.columns:
        res = df.copy()
    else:
        # Exact match
        m = df["Image"].astype(str) == str(sample_name)
        if m.any():
            res = df[m].copy()
        else:
            # Stripped extension/suffix match
            def _clean(s: str) -> str:
                s = str(s).strip()
                for ext in (".tiff", ".tif", "_image", "_mask"):
                    if s.endswith(ext):
                        s = s[:-len(ext)]
                return s

            target_clean = _clean(sample_name)
            col_clean = df["Image"].astype(str).map(_clean)
            m2 = col_clean == target_clean
            if m2.any():
                res = df[m2].copy()
            else:
                # Substring match fallback
                m3 = col_clean.apply(lambda x: bool(x and target_clean and (x == target_clean or x in target_clean or target_clean in x)))
                if m3.any():
                    res = df[m3].copy()

    if not res.empty:
        try:
            ensure_spatial_coordinates(res)
        except (ValueError, KeyError):
            pass

    return res


class MultiSampleService:
    """
    Manages multi-sample canvas operations for the IRIS-Viewer.

    Context requirements (ctx fields accessed)
    -------------------------------------------
    viewer, state, control_widget, legend_widget, comparison_widget
    state.image_dir, state.file_map, state.markers
    state.master_df, state.resolved_dfs, state.masks_map,
    state.sample_layers_map, state.areas_map, state.current_mapped_df,
    state.cytoplasm_mask, state.current_mask, state.persistent_settings
    """

    def __init__(self, ctx: types.SimpleNamespace) -> None:
        self.ctx = ctx
        self._added_master_legends: set = set()
        self._syncing_visibility = False
        self._syncing_colormap   = False
        self._syncing_opacity    = False
        self._syncing_contrast   = False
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

        # Draw overlays for any samples that were already loaded on the canvas
        self.update_phenotypes_on_canvas()

    def update_phenotypes_on_canvas(self) -> None:
        """
        Scans existing canvas samples and adds phenotype overlays if missing,
        based on the currently loaded master_df and selected reference column.
        """
        ctx = self.ctx
        if ctx.state.master_df is None or ctx.state.master_df.empty:
            return

        cw = getattr(ctx, "control_widget", None)
        ref_col = cw.combo_ref.currentText() if hasattr(cw, "combo_ref") else "cell_type"
        scale_val = cw.spin_scale.value() if hasattr(cw, "spin_scale") else 1.0

        for sample_name, sample_layers in list(ctx.state.sample_layers_map.items()):
            mask = ctx.state.masks_map.get(sample_name)
            if mask is None:
                continue

            sub_df = get_sample_sub_df(ctx.state.master_df, sample_name)
            if sub_df.empty and len(ctx.state.sample_layers_map) == 1:
                sub_df = ctx.state.master_df.copy()

            if sub_df.empty:
                log_warn(
                    "IRIS-Viewer",
                    "TMA",
                    f"No matching annotation rows for '{sample_name}' (mask present).",
                )
                continue

            # If a bounding box exists, get its translation to align overlays perfectly
            bbox_lyr = next((l for l in sample_layers if l.name == f"Bounds - {sample_name}"), None)
            translation = bbox_lyr.translate if bbox_lyr else (0.0, 0.0)

            # Check and add Centroids if they don't exist yet
            has_centroids = any(l.name == "Centroids" for l in sample_layers)
            if not has_centroids and {"Pos_X", "Pos_Y"}.issubset(sub_df.columns):
                coords = sub_df[["Pos_Y", "Pos_X"]].values
                pts = ctx.viewer.add_points(
                    coords, name="Centroids", size=5,
                    visible=True, scale=(scale_val, scale_val),
                    metadata={"sample_name": sample_name, "layer_type": "centroids"},
                )
                pts.face_color = "white"
                pts.translate = translation
                sample_layers.append(pts)
                self._register_layer(pts, "Centroids")
                has_centroid_legend = False
                if hasattr(ctx, "legend_widget") and hasattr(ctx.legend_widget, "seg_rows"):
                    has_centroid_legend = any(r.name == "Centroids" for r in ctx.legend_widget.seg_rows)
                else:
                    has_centroid_legend = "Centroids" in self._added_master_legends

                if not has_centroid_legend:
                    ctx.legend_widget.add_ref_row(pts, "Centroids", "#FFFFFF", layer_type="points")
                    self._added_master_legends.add("Centroids")

            # Remove existing phenotype layers for this sample before adding new ones
            base_markers = set(ctx.state.markers) if ctx.state.markers else set()
            layers_to_remove = []
            for l in list(sample_layers):
                l_base = get_layer_base_name(l)
                is_img = (isinstance(l, Image) if Image else False) or getattr(l, "__class__", type(l)).__name__ == 'Image'
                if is_img and l_base not in base_markers:
                    layers_to_remove.append(l)

            for l in layers_to_remove:
                if l in ctx.viewer.layers:
                    ctx.viewer.layers.remove(l)
                if l in sample_layers:
                    sample_layers.remove(l)

                l_base = get_layer_base_name(l)
                if hasattr(ctx, "legend_widget") and hasattr(ctx.legend_widget, "remove_row"):
                    ctx.legend_widget.remove_row(l_base)
                if hasattr(self, "_added_master_legends") and l_base in self._added_master_legends:
                    self._added_master_legends.discard(l_base)
                if hasattr(ctx, "added_legend_entries") and l_base in ctx.added_legend_entries:
                    ctx.added_legend_entries.discard(l_base)

            # Check and add Cell Phenotypes via IrisPhenotypeMapper
            mapper = IrisPhenotypeMapper(mask, sub_df, target_col=ref_col)
            layer_data_ref = mapper.get_masks_by_type()

            iris_log(
                "IRIS-Viewer",
                "TMA",
                f"Mapped {len(layer_data_ref)} phenotype layer(s) for '{sample_name}'.",
            )

            for type_name in sorted(layer_data_ref.keys()):
                # Skip if a layer with this phenotype name already exists in this sample's group
                if any(get_layer_base_name(l) == type_name for l in sample_layers):
                    continue

                mask_bin, hex_color = layer_data_ref[type_name]
                if hasattr(ctx, "state") and hasattr(ctx.state, "celltype_colors") and type_name.lower() in ctx.state.celltype_colors:
                    hex_color = ctx.state.celltype_colors[type_name.lower()]
                elif type_name.lower() in self.CELLTYPE_COLORS:
                    hex_color = self.CELLTYPE_COLORS[type_name.lower()]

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

        # Transition cleanly from Single-Sample browse mode into Multi-Sample TMA mode
        if ctx.state.raw_image is not None and not ctx.state.multi_sample_images:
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

        # Skip samples that are already loaded on canvas
        sample_names = [sn for sn in sample_names if sn not in ctx.state.sample_layers_map]
        if not sample_names:
            if hasattr(ctx, "comparison_widget"):
                ctx.comparison_widget.set_loading_done()
            return

        scale_val = ctx.control_widget.spin_scale.value()

        # Snapshot everything the worker needs to avoid Qt calls in the thread
        file_map_snap = dict(ctx.state.file_map)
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
                mask_path = img_path.parent / f"{sample_name}_mask.tiff"

                # Sub-DataFrame
                sub_df = get_sample_sub_df(master_df_snap, sample_name)
                if sub_df.empty and master_df_snap is not None and len(sample_names) == 1:
                    sub_df = master_df_snap.copy()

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
                        lo = float(np.percentile(small_chan, 1))
                        hi = float(np.percentile(small_chan, 99.9))
                        if lo >= hi:
                            hi = lo + 1.0
                        img_data.append((m, chan, [lo, hi]))

                # Mask
                mask_channels = []
                saved_seg_dict: Dict[str, Dict[str, Optional[np.ndarray]]] = {}
                if mask_path.exists():
                    mask_raw = tifffile.imread(str(mask_path)).astype(np.uint32)
                    if mask_raw.ndim == 2:
                        mask_channels = [mask_raw]
                    else:
                        mask_channels = [mask_raw[i] for i in range(mask_raw.shape[0])]
                else:
                    mask_channels, saved_seg_dict = self._load_fallback_saved_masks(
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
                        saved_seg_dict,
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
        if chosen.get("nuclear") is not None:
            mask_channels.append(chosen["nuclear"])
            if chosen.get("cytoplasm") is not None:
                mask_channels.append(chosen["cytoplasm"])
        elif chosen.get("cytoplasm") is not None:
            mask_channels.append(chosen["cytoplasm"])

        return mask_channels, loaded_seg

    # On-load: build napari layers

    def _on_samples_loaded(
        self,
        loaded_results: list,
        target_sample_names: List[str],
        scale_val: float,
    ) -> None:
        ctx = self.ctx

        for item in loaded_results:
            if len(item) >= 7:
                (
                    sample_name,
                    img_data,
                    mask_channels,
                    sub_df,
                    ref_col_text,
                    raw,
                    saved_seg_dict,
                ) = item[:7]
            else:
                sample_name, img_data, mask_channels, sub_df, ref_col_text, raw = item[:6]
                saved_seg_dict = {}

            ctx.state.resolved_dfs[sample_name] = sub_df
            ctx.state.multi_sample_images[sample_name] = raw
            if saved_seg_dict:
                ctx.state.batch_results.setdefault(sample_name, {}).update(saved_seg_dict)
            sample_layers = []
            sample_h, sample_w = 2000, 2000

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
            if mask_channels:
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

            # Centroids
            if not sub_df.empty and {"Pos_X", "Pos_Y"}.issubset(sub_df.columns):
                coords = sub_df[["Pos_Y", "Pos_X"]].values
                pts = ctx.viewer.add_points(
                    coords,
                    name="Centroids",
                    size=5,
                    visible=True,
                    scale=(scale_val, scale_val),
                    metadata={
                        "sample_name": sample_name,
                        "base_name": "Centroids",
                        "layer_type": "centroids",
                    },
                )
                pts.face_color = "white"
                sample_layers.append(pts)
                self._register_layer(pts, "Centroids")
                has_centroid_legend = False
                if hasattr(ctx, "legend_widget") and hasattr(ctx.legend_widget, "seg_rows"):
                    has_centroid_legend = any(r.name == "Centroids" for r in ctx.legend_widget.seg_rows)
                else:
                    has_centroid_legend = "Centroids" in self._added_master_legends

                if not has_centroid_legend:
                    ctx.legend_widget.add_ref_row(pts, "Centroids", "#FFFFFF", layer_type="points")
                    self._added_master_legends.add("Centroids")
                elif hasattr(ctx.legend_widget, "register_sample_mask_layer"):
                    ctx.legend_widget.register_sample_mask_layer(
                        sample_name,
                        pts,
                        "Centroids",
                        "#FFFFFF",
                        layer_type="points",
                    )

            # Cell type overlays
            if not sub_df.empty and mask_channels:
                mapper = IrisPhenotypeMapper(
                    mask_channels[0], sub_df, target_col=ref_col_text
                )
                layer_data_ref = mapper.get_masks_by_type()

                for type_name in sorted(layer_data_ref.keys()):
                    mask_bin, hex_color = layer_data_ref[type_name]
                    if hasattr(ctx, "state") and hasattr(ctx.state, "celltype_colors") and type_name.lower() in ctx.state.celltype_colors:
                        hex_color = ctx.state.celltype_colors[type_name.lower()]
                    elif type_name.lower() in self.CELLTYPE_COLORS:
                        hex_color = self.CELLTYPE_COLORS[type_name.lower()]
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

            # Bounding box
            pad = 40
            if not sub_df.empty and {"Pos_X", "Pos_Y"}.issubset(sub_df.columns):
                min_y = sub_df["Pos_Y"].min() - pad
                max_y = sub_df["Pos_Y"].max() + pad
                min_x = sub_df["Pos_X"].min() - pad
                max_x = sub_df["Pos_X"].max() + pad
            elif mask_channels:
                ys, xs = np.nonzero(mask_channels[0])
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
                    sample_name, boundary_path, mask_channels, scale_val, sample_layers
                )

        if getattr(ctx.state, "channel_groups", None) and hasattr(
            ctx.legend_widget, "set_channel_groups"
        ):
            ctx.legend_widget.set_channel_groups(ctx.state.channel_groups, emit=False)

        # Align and finalise
        self._finalize_canvas(target_sample_names)
        if hasattr(ctx, "segmentation_panel") and hasattr(ctx.segmentation_panel, "sync_sample_scope"):
            all_s = sorted(
                set(ctx.state.file_map.keys()) | set(ctx.state.sample_layers_map.keys())
            )
            active_s = list(ctx.state.sample_layers_map.keys())
            ctx.segmentation_panel.sync_sample_scope(all_s, active_samples=active_s)
        iris_log(
            "IRIS-Viewer",
            "TMA",
            f"Loaded {len(loaded_results)} sample(s) onto canvas.",
        )

    # Canvas Alignment

    def align_samples_on_canvas(
        self, sample_names: List[str], gap: Optional[int] = None
    ) -> None:
        """
        Parse _rxcx_ metadata from sample names and translate them onto
        a proportionally spaced grid.

        Samples whose names don't contain _rxcx_ are appended at the bottom.
        """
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

        target_y: Dict[int, float] = {}
        cy = 0.0
        for r in unique_rows:
            target_y[r] = cy + row_heights[r] / 2.0
            cy += row_heights[r] + gap

        target_x: Dict[int, float] = {}
        cx = 0.0
        for c in unique_cols:
            target_x[c] = cx + col_widths[c] / 2.0
            cx += col_widths[c] + gap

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
                area_val, _ = recompute_area_from_vertices(hull_verts, m_shape, scale_val)
                ctx.state.areas_map[sample_name] = area_val

                @t_lyr.events.data.connect
                def _on_polygon_change(event):
                    if len(t_lyr.data) > 0:
                        s_val = ctx.control_widget.spin_scale.value()
                        new_a, _ = recompute_area_from_vertices(t_lyr.data[0], m_shape, s_val)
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

        scale_val = 1.0
        cw = getattr(ctx, "control_widget", None)
        if cw is not None and hasattr(cw, "spin_scale"):
            try:
                val = float(cw.spin_scale.value())
                if val > 0:
                    scale_val = val
            except Exception:
                pass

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

    def _register_layer(self, layer, base_name: str) -> None:
        """Attach visibility / colormap / opacity / contrast sync callbacks."""
        ctx = self.ctx
        settings = ctx.state.persistent_settings

        if base_name not in settings:
            settings[base_name] = {"visible": layer.visible, "opacity": layer.opacity}
            if hasattr(layer, "colormap"):
                settings[base_name]["colormap"] = layer.colormap
            if hasattr(layer, "contrast_limits"):
                settings[base_name]["contrast_limits"] = layer.contrast_limits
        else:
            cfg = settings[base_name]
            if "visible" in cfg:
                layer.visible = cfg["visible"]
            if "opacity" in cfg:
                layer.opacity = cfg["opacity"]
            if "colormap" in cfg and hasattr(layer, "colormap"):
                try:
                    layer.colormap = cfg["colormap"]
                except Exception:
                    pass
            if "contrast_limits" in cfg and hasattr(layer, "contrast_limits"):
                try:
                    layer.contrast_limits = cfg["contrast_limits"]
                except Exception:
                    pass

        @layer.events.visible.connect
        def _vis(event):
            if self._syncing_visibility or getattr(self, "_suppress_global_vis_sync", False):
                return
            self._syncing_visibility = True
            try:
                is_vis = layer.visible
                settings.setdefault(base_name, {})["visible"] = is_vis
                for lyr in ctx.viewer.layers:
                    if self._matches_base_name(lyr, base_name) and lyr.visible != is_vis:
                        lyr.visible = is_vis
                self._sync_legend_checkbox(base_name, is_vis)
            finally:
                self._syncing_visibility = False

        if hasattr(layer.events, "colormap"):
            @layer.events.colormap.connect
            def _cmap(event):
                if self._syncing_colormap:
                    return
                self._syncing_colormap = True
                try:
                    cmap = layer.colormap
                    settings.setdefault(base_name, {})["colormap"] = cmap
                    try:
                        if hasattr(cmap, "colors") and len(cmap.colors) > 0:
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
                            and hasattr(lyr, "colormap")
                        ):
                            lyr.colormap = cmap
                finally:
                    self._syncing_colormap = False

        if hasattr(layer.events, "opacity"):
            @layer.events.opacity.connect
            def _opac(event):
                if self._syncing_opacity:
                    return
                self._syncing_opacity = True
                try:
                    op = layer.opacity
                    settings.setdefault(base_name, {})["opacity"] = op
                    for lyr in ctx.viewer.layers:
                        if self._matches_base_name(lyr, base_name) and lyr is not layer:
                            lyr.opacity = op
                finally:
                    self._syncing_opacity = False

        if hasattr(layer.events, "contrast_limits"):
            @layer.events.contrast_limits.connect
            def _clim(event):
                if self._syncing_contrast:
                    return
                self._syncing_contrast = True
                try:
                    clims = layer.contrast_limits
                    settings.setdefault(base_name, {})["contrast_limits"] = clims
                    for lyr in ctx.viewer.layers:
                        if (
                            self._matches_base_name(lyr, base_name)
                            and lyr is not layer
                            and hasattr(lyr, "contrast_limits")
                        ):
                            lyr.contrast_limits = clims
                except Exception:
                    pass
                finally:
                    self._syncing_contrast = False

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
