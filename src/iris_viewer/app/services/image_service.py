"""Image discovery, single-sample loading, channel colors, and scale sync service.

- Discovers image stacks and saved masks via ``loaders`` and ``mask_store``
- Loads multi-channel stacks and companion masks into viewer state and legend
"""
from __future__ import annotations

import types
from pathlib import Path
from typing import Any, Dict, List, Optional

import matplotlib.colors as mcolors
import numpy as np
from napari.qt import thread_worker
from napari.utils.colormaps import Colormap
from qtpy.QtWidgets import QMessageBox

from iris_common.logging import iris_log, log_error, log_warn
from iris_viewer.app.services.color_service import ColorService
from iris_viewer.engine.pipeline import _count_labels, _has_positive_labels
from iris_viewer.io.loaders import (
    discover_image_files,
    load_existing_mask,
    load_multichannel_tiff,
    probe_channel_count,
)
from iris_viewer.widgets.config_dialogs import ViewerPanelConfigDialog
from iris_viewer.widgets.styles import DEFAULT_MARKER_COLORS


def _discover_masks_safe(image_dir: Path, mask_root: Optional[Path] = None) -> tuple:
    """Safely discover saved masks on disk via mask_store."""
    try:
        from iris_viewer.io.mask_store import (
            discover_saved_masks_in_directory,
            get_default_mask_root,
        )
    except ImportError:
        return Path(image_dir) / "iris_masks", {}

    resolved_root = mask_root if mask_root is not None else get_default_mask_root(image_dir)
    discovered = discover_saved_masks_in_directory(image_dir, mask_root=resolved_root)
    return resolved_root, discovered


def _load_sample_masks_safe(
    image_dir: Optional[Path],
    sample_name: str,
    mask_root: Optional[Path],
    saved_entries: Optional[Dict[str, Path]] = None,
) -> Dict[str, Dict[str, Optional[np.ndarray]]]:
    """Load saved pipeline masks for *sample_name* via mask_store."""
    try:
        from iris_viewer.io.mask_store import (
            load_saved_pipeline_mask,
            load_saved_sample_masks,
        )
    except ImportError:
        return {}

    loaded = load_saved_sample_masks(image_dir, sample_name, mask_root=mask_root)
    if saved_entries:
        for p_name, p_path in saved_entries.items():
            if p_name not in loaded and p_path is not None and Path(p_path).is_file():
                res = load_saved_pipeline_mask(Path(p_path))
                if res.get("nuclear") is not None or res.get("cytoplasm") is not None:
                    loaded[p_name] = res
    return loaded


class ImageService:
    """Single-sample image discovery, display, mask loading, and scale coordinator.

    - Discovers image directories and streams Dask stacks into viewer layers
    - Loads saved pipeline/companion masks, colors, and scale calibrations
    """

    def __init__(self, ctx: types.SimpleNamespace) -> None:
        self.ctx = ctx

    def get_marker_color(self, marker: str) -> str | Colormap:
        """Resolve hex or named colour for a marker, respecting user overrides."""
        ctx = self.ctx
        if hasattr(ctx, "color_svc"):
            return ctx.color_svc.get_marker_color(marker)
        if hasattr(ctx, "multi_sample_svc"):
            return ctx.multi_sample_svc.get_marker_color(marker)
        if hasattr(ctx, "state") and hasattr(ctx.state, "channel_colors"):
            cc = ctx.state.channel_colors
            for k in (marker, marker.lower(), marker.upper()):
                if k in cc:
                    return cc[k]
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
        return DEFAULT_MARKER_COLORS.get(marker.upper(), 'gray')

    # Directory & Sample Loading

    def on_load_directory(self, dir_path: str) -> None:
        """Discover images and prompt the user to assign marker channels."""
        ctx = self.ctx
        ctx.state.image_dir = Path(dir_path)
        ctx.state.file_map = discover_image_files(ctx.state.image_dir)

        if not ctx.state.file_map:
            QMessageBox.warning(
                ctx.control_widget, "No Images Found",
                f"No TIFF images found in:\n{dir_path}\n\n"
                "Expected files matching *_image.tiff or *.tiff / *.tif."
            )
            return

        sample_names = sorted(ctx.state.file_map.keys())

        # Only re-run the channel assignment dialog when markers are not yet set
        if not ctx.state.markers:
            first_path = ctx.state.file_map[sample_names[0]]
            num_channels = probe_channel_count(first_path)
            dialog = ViewerPanelConfigDialog(num_channels, parent=ctx.control_widget)
            if not dialog.exec_():
                QMessageBox.warning(
                    ctx.control_widget, "Cancelled",
                    "Channel assignment was cancelled.  No images loaded."
                )
                return

            ctx.state.markers = dialog.marker_panel
        if ctx.state.markers:
            if hasattr(ctx, "segmentation_panel") and hasattr(
                ctx.segmentation_panel, "update_channel_dropdowns"
            ):
                ctx.segmentation_panel.update_channel_dropdowns(ctx.state.markers)
            if hasattr(ctx, "expression_widget") and hasattr(
                ctx.expression_widget, "set_data"
            ):
                ctx.expression_widget.set_data(markers=ctx.state.markers)
            if hasattr(ctx, "phenotyper_panel") and hasattr(
                ctx.phenotyper_panel, "set_data"
            ):
                ctx.phenotyper_panel.set_data(markers=ctx.state.markers)

        ctx.control_widget.update_sample_list(sample_names)
        if hasattr(ctx, 'comparison_widget'):
            ctx.comparison_widget.update_sample_list(sample_names)
        if hasattr(ctx, "segmentation_panel") and hasattr(ctx.segmentation_panel, "sync_sample_scope"):
            ctx.segmentation_panel.sync_sample_scope(sample_names, active_samples=sample_names[:1])

        mask_root, discovered_masks = _discover_masks_safe(ctx.state.image_dir)
        if hasattr(ctx.state, "saved_masks_dir"):
            ctx.state.saved_masks_dir = mask_root
        if hasattr(ctx.state, "saved_mask_index"):
            ctx.state.saved_mask_index.clear()
            ctx.state.saved_mask_index.update(discovered_masks)
        if discovered_masks:
            n_pipe_entries = sum(len(v) for v in discovered_masks.values())
            iris_log(
                "IRIS-Viewer",
                "ImageLoader",
                f"Discovered saved masks for {len(discovered_masks)} sample(s) "
                f"({n_pipe_entries} pipeline entry/entries) in {mask_root}.",
            )

        qc_samples = sorted(
            set(discovered_masks.keys())
            | set(getattr(ctx.state, "batch_results", {}).keys())
        )
        dp = getattr(ctx, "disagreement_panel", None)
        if dp is not None and hasattr(dp, "update_available_samples"):
            active_qc = (
                sample_names[0]
                if sample_names and sample_names[0] in qc_samples
                else (qc_samples[0] if qc_samples else None)
            )
            dp.update_available_samples(qc_samples, active_sample=active_qc)

        fp = getattr(ctx, "feature_panel", None)
        if fp is not None and hasattr(fp, "update_mask_sources"):
            saved_methods: List[str] = []
            seen_m: set[str] = set()
            for p_map in discovered_masks.values():
                for p_name in p_map.keys():
                    if p_name and p_name not in seen_m:
                        seen_m.add(p_name)
                        saved_methods.append(p_name)
            if saved_methods:
                fp.update_mask_sources(saved_methods)

        iris_log(
            "IRIS-Viewer",
            "ImageLoader",
            f"Discovered {len(sample_names)} sample(s) in {dir_path}.",
        )

        if sample_names:
            ctx.control_widget.combo_sample.setCurrentIndex(0)
            self.on_sample_selected(sample_names[0])

    def on_sample_selected(self, sample_name: str) -> None:
        """Clear the current view and asynchronously load the selected sample."""
        ctx = self.ctx
        if not sample_name or sample_name not in ctx.state.file_map:
            return

        ctx.viewer.layers.clear()
        ctx.legend_widget.clear()
        ctx.added_legend_entries.clear()
        if hasattr(ctx, "multi_sample_svc") and hasattr(ctx.multi_sample_svc, "_added_master_legends"):
            ctx.multi_sample_svc._added_master_legends.clear()
        ctx.state.sample_layers_map.clear()
        ctx.state.reset_sample_state()
        ctx.state.current_sample_name = sample_name
        img_path = ctx.state.file_map[sample_name]

        @thread_worker
        def _load() -> tuple:
            return load_multichannel_tiff(img_path)

        worker = _load()
        worker.returned.connect(lambda res: self._on_image_loaded(res, sample_name))
        if callable(getattr(ctx, "track_worker", None)):
            ctx.track_worker(
                worker,
                on_error=lambda exc: self._on_image_load_error(exc, sample_name),
                error_title="Image Load Error",
                error_prefix=f"Failed to load image for sample '{sample_name}'",
            )
        else:
            worker.errored.connect(lambda exc: self._on_image_load_error(exc, sample_name))
            if hasattr(ctx, "active_workers"):
                ctx.active_workers.append(worker)
        worker.start()

    def _on_image_load_error(self, exc: Exception, sample_name: str) -> None:
        """Handle image loading failure gracefully with user feedback."""
        ctx = self.ctx
        log_error("IRIS-Viewer", "ImageLoader", f"Failed to load sample '{sample_name}': {exc}")
        if hasattr(ctx, "control_widget"):
            QMessageBox.critical(
                ctx.control_widget,
                "Image Load Error",
                f"Failed to load image for sample '{sample_name}':\n{exc}"
            )

    def _on_image_loaded(self, result: tuple, sample_name: str) -> None:
        """Add multi-channel layers to the viewer after the dask array is loaded."""
        ctx = self.ctx
        raw_image, n_channels = result
        ctx.state.raw_image = raw_image
        scale_val = ctx.control_widget.spin_scale.value()

        if sample_name not in ctx.state.sample_layers_map:
            ctx.state.sample_layers_map[sample_name] = []

        for i, marker in enumerate(ctx.state.markers):
            if i >= raw_image.shape[0]:
                break

            chan_data = raw_image[i]

            # Compute contrast limits from a sub-sampled view (avoids computing
            # the full dask array) and cache them in state for later reuse.
            step_h = max(1, chan_data.shape[0] // 500)
            step_w = max(1, chan_data.shape[1] // 500)
            small_chan = chan_data[::step_h, ::step_w]
            if hasattr(small_chan, 'compute'):
                small_chan = small_chan.compute()

            lo = float(np.percentile(small_chan, 1))
            hi = float(np.percentile(small_chan, 99.9))
            if lo >= hi:
                hi = lo + 1.0
            clims = [lo, hi]
            ctx.state.channel_contrast_limits[marker] = clims

            cname = self.get_marker_color(marker)
            is_vis = marker.upper() in {
                'DAPI', 'HOECHST', 'CK', 'PANCK', 'ASMA', 'SMA', 'CD45'
            }

            if isinstance(cname, Colormap):
                cmap = cname
            elif isinstance(cname, str) and (
                cname.startswith("#")
                or (mcolors.is_color_like(cname) and cname.lower() not in ('gray', 'red', 'green', 'blue', 'cyan', 'magenta', 'yellow'))
            ):
                try:
                    rgb = list(mcolors.to_rgb(cname))
                    cmap = Colormap(np.array([[0, 0, 0, 0], rgb + [1.0]]), name=f"custom_{marker}")
                except Exception:
                    cmap = cname
            else:
                cmap = cname

            layer = ctx.viewer.add_image(
                chan_data,
                name=marker,
                colormap=cmap,
                blending='additive',
                visible=is_vis,
                contrast_limits=clims,
                scale=(scale_val, scale_val),
                metadata={"sample_name": sample_name, "marker": marker, "layer_type": "channel"},
            )
            ctx.state.sample_layers_map[sample_name].append(layer)

            # Persist layer colormap so it survives sample switching
            if hasattr(ctx.state, "persistent_settings"):
                ctx.state.persistent_settings.setdefault(marker, {})["colormap"] = layer.colormap
                ctx.state.persistent_settings.setdefault(marker.lower(), {})["colormap"] = layer.colormap
                ctx.state.persistent_settings.setdefault(marker.upper(), {})["colormap"] = layer.colormap

            if marker not in ctx.added_legend_entries:
                if isinstance(cname, str) and (cname.startswith("#") or mcolors.is_color_like(cname)):
                    init_color = mcolors.to_hex(cname)
                else:
                    try:
                        mapped = layer.colormap.map([1.0])[0]
                        init_color = mcolors.to_hex(mapped) if not isinstance(mapped, str) or not mapped.startswith("#") else mapped
                    except Exception:
                        init_color = '#FFFFFF'
                ctx.legend_widget.add_channel_row(layer, marker, init_color)
                ctx.added_legend_entries.add(marker)

        if getattr(ctx.state, "channel_groups", None) and hasattr(
            ctx.legend_widget, "set_channel_groups"
        ):
            ctx.legend_widget.set_channel_groups(ctx.state.channel_groups, emit=False)

        # Auto-load companion mask if it exists alongside the image
        img_path = ctx.state.file_map[sample_name]
        mask_path = img_path.with_name(f"{sample_name}_mask.tiff")
        if mask_path.exists():
            self.load_and_display_mask(mask_path, sample_name, scale_val)

        # Auto-load companion tissue boundary if it exists
        boundary_path = img_path.with_name(f"{sample_name}_boundary.json")
        if boundary_path.exists():
            try:
                import json
                with open(boundary_path, "r", encoding="utf-8") as fh:
                    saved = json.load(fh)
                hull_verts = np.array(saved["vertices"])
                lname = f"Boundary - {sample_name}"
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
                ctx.legend_widget.add_ref_row(t_lyr, lname, "#FFFFFF", layer_type="shapes")
                if sample_name not in ctx.state.sample_layers_map:
                    ctx.state.sample_layers_map[sample_name] = []
                ctx.state.sample_layers_map[sample_name].append(t_lyr)

                if ctx.state.current_mask is not None:
                    m_shape = ctx.state.current_mask.shape
                    from iris_viewer.engine.geometry import recompute_area_from_vertices

                    is_cal = bool(getattr(ctx.state, "scale_calibrated", False))
                    area_val, _ = recompute_area_from_vertices(
                        hull_verts, m_shape, scale_val, calibrated=is_cal
                    )
                    ctx.state.areas_map[sample_name] = area_val

                    @t_lyr.events.data.connect
                    def _on_single_polygon_change(event):
                        if len(t_lyr.data) > 0:
                            s_val = ctx.control_widget.spin_scale.value()
                            cal_now = bool(getattr(ctx.state, "scale_calibrated", False))
                            new_a, _ = recompute_area_from_vertices(
                                t_lyr.data[0], m_shape, s_val, calibrated=cal_now
                            )
                            ctx.state.areas_map[sample_name] = new_a
            except Exception as exc:
                log_warn("IRIS-Viewer", "Boundary", f"Failed to load boundary for {sample_name}: {exc}")

        # Lazy-load saved pipeline masks for this sample if indexed or on disk
        self._load_saved_pipelines_for_sample(sample_name, img_path, mask_path, scale_val)

        # Auto-load saved Artifact QC annotations, annotated region masks, and exclusion masks
        self._load_saved_artifact_qc_for_sample(sample_name, img_path, scale_val)

        if hasattr(ctx, "segmentation_panel") and hasattr(ctx.segmentation_panel, "sync_sample_scope"):
            all_samples = sorted(ctx.state.file_map.keys()) if ctx.state.file_map else [sample_name]
            if sample_name not in all_samples:
                all_samples.append(sample_name)
            ctx.segmentation_panel.sync_sample_scope(all_samples, active_samples=[sample_name])

        h, w = raw_image.shape[-2], raw_image.shape[-1]
        iris_log(
            "IRIS-Viewer",
            "ImageLoader",
            f"Loaded sample '{sample_name}' ({n_channels} ch, {w}x{h}).",
        )

        if ctx.state.master_df is not None and hasattr(ctx, "multi_sample_svc"):
            ctx.multi_sample_svc.update_phenotypes_on_canvas()
        elif hasattr(ctx, "expression_widget"):
            cw = getattr(ctx, "control_widget", None)
            ref_col = cw.combo_ref.currentText() if cw and hasattr(cw, "combo_ref") else "cell_type"
            active_df = (
                ctx.state.master_df
                if (ctx.state.master_df is not None and not ctx.state.master_df.empty)
                else ctx.state.current_mapped_df
            )
            ctx.expression_widget.set_data(
                df=active_df,
                markers=ctx.state.markers,
                celltype_col=ref_col,
                selected_samples=[sample_name],
            )

    # Mask Loading

    def on_load_existing_mask(self, filepath: str) -> None:
        """Public slot — load a mask chosen by the user via the file dialog."""
        ctx = self.ctx
        scale_val = ctx.control_widget.spin_scale.value()
        sample_name = ctx.state.current_sample_name or "External"
        self.load_and_display_mask(Path(filepath), sample_name, scale_val)

    def load_and_display_mask(
        self, mask_path: Path, sample_name: str, scale_val: float
    ) -> None:
        """Load a mask TIFF and add it as a Labels layer (or layers for multi-channel)."""
        ctx = self.ctx
        mask_data = load_existing_mask(mask_path)
        if mask_data is None:
            return

        def _add_labels(data: np.ndarray, name: str, opacity: float = 0.8):
            layer = ctx.viewer.add_labels(
                data, name=name, opacity=opacity, visible=True,
                scale=(scale_val, scale_val),
                metadata={
                    "sample_name": sample_name,
                    "layer_type": "segmentation",
                    "base_name": name,
                    "segmentation_name": name,
                },
            )
            try:
                layer.contour = 0
            except Exception:
                pass
            if sample_name not in ctx.state.sample_layers_map:
                ctx.state.sample_layers_map[sample_name] = []
            ctx.state.sample_layers_map[sample_name].append(layer)
            if name not in ctx.added_legend_entries:
                ctx.legend_widget.add_segmentation_row(layer, name, '#888888')
                ctx.added_legend_entries.add(name)
            return layer

        if mask_data.ndim == 3:
            has_ch0 = _has_positive_labels(mask_data[0])
            has_ch1 = mask_data.shape[0] > 1 and _has_positive_labels(mask_data[1])
            for ch in range(mask_data.shape[0]):
                if ch == 0:
                    lname = "Nuclear Segmentation"
                    opac = 0.8
                elif ch == 1:
                    lname = "Cytoplasm Segmentation"
                    opac = 0.5
                else:
                    lname = f"Segmentation Ch{ch}"
                    opac = 0.5
                lyr = _add_labels(mask_data[ch], lname, opacity=opac)
                if ch == 0 and not has_ch0 and has_ch1:
                    lyr.visible = False
                elif ch == 1 and not has_ch0 and has_ch1:
                    lyr.visible = True
                elif ch > 0:
                    lyr.visible = False
            ctx.state.segmentation_results["Loaded"] = {
                'nuclear': mask_data[0],
                'cytoplasm': mask_data[1] if mask_data.shape[0] > 1 else None,
            }
            primary = mask_data[1] if (not has_ch0 and has_ch1) else mask_data[0]
            ctx.state.current_mask = primary
            ctx.state.masks_map[sample_name] = primary
        else:
            _add_labels(mask_data, "Nuclear Segmentation", opacity=0.8)
            ctx.state.segmentation_results["Loaded"] = {
                'nuclear': mask_data, 'cytoplasm': None,
            }
            ctx.state.current_mask = mask_data
            ctx.state.masks_map[sample_name] = mask_data

    def _load_saved_pipelines_for_sample(
        self,
        sample_name: str,
        img_path: Path,
        mask_path: Path,
        scale_val: float,
    ) -> None:
        """Lazy-load saved pipeline masks for *sample_name* into state and Napari."""
        ctx = self.ctx
        saved_idx = getattr(ctx.state, "saved_mask_index", {}) or {}
        saved_root = getattr(ctx.state, "saved_masks_dir", None)
        sample_dir = Path(saved_root) / sample_name if saved_root is not None else None
        image_dir = getattr(ctx.state, "image_dir", None) or img_path.parent
        default_sample_dir = Path(image_dir) / "iris_masks" / sample_name
        seg_mask_companion = img_path.with_name(f"{sample_name}_segmentation_mask.tiff")

        has_saved = (
            sample_name in saved_idx
            or (sample_dir is not None and sample_dir.is_dir())
            or default_sample_dir.is_dir()
            or seg_mask_companion.is_file()
        )
        if not has_saved:
            return

        loaded = _load_sample_masks_safe(
            image_dir,
            sample_name,
            saved_root,
            saved_idx.get(sample_name),
        )
        if not loaded:
            return

        added_any = False
        mask_resolved = mask_path.resolve() if mask_path.exists() else None
        sample_entries = saved_idx.get(sample_name, {})

        def _is_duplicate_saved_mask(nuc_arr: Optional[np.ndarray]) -> bool:
            if "Loaded" in ctx.state.segmentation_results:
                cand_path = sample_entries.get("Saved Mask")
                if (
                    mask_resolved is not None
                    and cand_path is not None
                    and Path(cand_path).resolve() == mask_resolved
                ):
                    return True
                loaded_nuc = ctx.state.segmentation_results["Loaded"].get("nuclear")
                if (
                    nuc_arr is not None
                    and loaded_nuc is not None
                    and np.array_equal(loaded_nuc, nuc_arr)
                ):
                    return True
            if nuc_arr is not None:
                for other_name, other_entry in loaded.items():
                    if other_name == "Saved Mask":
                        continue
                    other_nuc = other_entry.get("nuclear")
                    if other_nuc is not None and np.array_equal(other_nuc, nuc_arr):
                        return True
                for other_name, other_entry in ctx.state.segmentation_results.items():
                    if other_name in ("Saved Mask", "Loaded"):
                        continue
                    other_nuc = other_entry.get("nuclear")
                    if other_nuc is not None and np.array_equal(other_nuc, nuc_arr):
                        return True
            return False

        for p_name, p_masks in loaded.items():
            if p_name in ctx.state.segmentation_results:
                continue
            nuc = p_masks.get("nuclear")
            cyto = p_masks.get("cytoplasm")
            if p_name == "Saved Mask" and _is_duplicate_saved_mask(nuc):
                continue
            if nuc is None and cyto is None:
                continue

            ctx.state.segmentation_results[p_name] = {"nuclear": nuc, "cytoplasm": cyto}
            added_any = True

            for arr, suffix, opac in (
                (nuc, "Nuclear Mask", 0.8),
                (cyto, "Cyto Mask", 0.5),
            ):
                if arr is None:
                    continue
                lname = f"{p_name} {suffix}"
                meta = {
                    "sample_name": sample_name,
                    "layer_type": "segmentation",
                    "base_name": lname,
                    "segmentation_name": lname,
                }
                lyr = ctx.viewer.add_labels(
                    arr,
                    name=lname,
                    opacity=opac,
                    visible=False,
                    scale=(scale_val, scale_val),
                    metadata=meta,
                )
                try:
                    lyr.contour = 0
                except Exception:
                    pass
                ctx.state.sample_layers_map.setdefault(sample_name, []).append(lyr)
                if hasattr(ctx, "legend_widget") and hasattr(
                    ctx.legend_widget, "add_segmentation_row"
                ):
                    ctx.legend_widget.add_segmentation_row(lyr, lname, "#888888")
                    if hasattr(ctx, "added_legend_entries") and isinstance(
                        ctx.added_legend_entries, set
                    ):
                        ctx.added_legend_entries.add(lname)

        if not added_any:
            return

        if callable(getattr(ctx, "sync_segmentation_sources", None)):
            ctx.sync_segmentation_sources()
        else:
            methods = [
                m
                for m, r in ctx.state.segmentation_results.items()
                if r.get("nuclear") is not None or r.get("cytoplasm") is not None
            ]
            if methods:
                active = ctx.state.active_segmentation_method
                if not active or active not in methods:
                    active = methods[0]
                if hasattr(ctx, "review_svc") and hasattr(
                    ctx.review_svc, "set_active_mask_layers"
                ):
                    nuc, _cyto = ctx.review_svc.set_active_mask_layers(active)
                else:
                    nuc, _cyto = ctx.state.set_active_segmentation_method(active)
                primary = (
                    nuc
                    if _has_positive_labels(nuc)
                    else (_cyto if _has_positive_labels(_cyto) else nuc)
                )
                if primary is not None:
                    ctx.state.masks_map[sample_name] = primary
                sp = getattr(ctx, "segmentation_panel", None)
                if sp is not None and hasattr(sp, "sync_available_results"):
                    cell_counts = {
                        m: _count_labels(
                            ctx.state.segmentation_results[m].get("nuclear")
                            if _has_positive_labels(ctx.state.segmentation_results[m].get("nuclear"))
                            else ctx.state.segmentation_results[m].get("cytoplasm")
                        )
                        for m in methods
                    }
                    try:
                        sp.sync_available_results(
                            methods, active_method=active, cell_counts=cell_counts
                        )
                    except TypeError:
                        sp.sync_available_results(methods, active_method=active)

    def _load_saved_artifact_qc_for_sample(
        self,
        sample_name: str,
        img_path: Path,
        scale_val: float,
    ) -> None:
        """Auto-load saved region annotations, annotated regions mask, and exclusion mask."""
        ctx = self.ctx
        state = getattr(ctx, "state", None)
        if state is None:
            return

        try:
            from iris_viewer.engine.artifact_qc import (
                CUSTOM_COMPARTMENT_PALETTE,
                RegionClassSpec,
                coerce_region_classes,
                normalize_qc_class_name,
            )
            from iris_viewer.io.mask_store import (
                get_default_mask_root,
                load_annotated_regions_mask_for_sample,
                load_exclusion_mask_for_sample,
                load_region_annotations_for_sample,
            )
        except ImportError:
            return

        image_dir = getattr(state, "image_dir", None) or img_path.parent
        mask_root = getattr(state, "saved_masks_dir", None)
        fallback_dir = img_path.parent if (mask_root is None and Path(image_dir) != img_path.parent) else None

        loaded_classes: List[Dict[str, Any]] = []
        ann_map = getattr(state, "artifact_annotations", None)
        loaded_anns: List[Dict[str, Any]] = []
        if isinstance(ann_map, dict) and not ann_map.get(sample_name):
            try:
                loaded_anns, ann_cls = load_region_annotations_for_sample(
                    image_dir, sample_name, mask_root=mask_root
                )
                if not loaded_anns and not ann_cls and fallback_dir is not None:
                    loaded_anns, ann_cls = load_region_annotations_for_sample(
                        fallback_dir,
                        sample_name,
                        mask_root=get_default_mask_root(fallback_dir),
                    )
                if ann_cls:
                    loaded_classes.extend(ann_cls)
            except Exception:
                loaded_anns = []

        ann_masks = getattr(state, "annotated_region_masks", None)
        ann_mask = ann_masks.get(sample_name) if isinstance(ann_masks, dict) else None
        if ann_mask is None:
            try:
                loaded_ann_mask, mask_cls = load_annotated_regions_mask_for_sample(
                    image_dir, sample_name, mask_root=mask_root
                )
                if loaded_ann_mask is None and fallback_dir is not None:
                    loaded_ann_mask, mask_cls = load_annotated_regions_mask_for_sample(
                        fallback_dir,
                        sample_name,
                        mask_root=get_default_mask_root(fallback_dir),
                    )
                if mask_cls:
                    loaded_classes.extend(mask_cls)
                if loaded_ann_mask is not None and isinstance(ann_masks, dict):
                    ann_mask = loaded_ann_mask
                    ann_masks[sample_name] = loaded_ann_mask
            except Exception:
                pass

        excl_masks = getattr(state, "exclusion_masks", None)
        excl_mask = excl_masks.get(sample_name) if isinstance(excl_masks, dict) else None
        cls_maps = getattr(state, "artifact_class_maps", None)
        cls_map = cls_maps.get(sample_name) if isinstance(cls_maps, dict) else None
        if excl_mask is None:
            try:
                loaded_excl, loaded_cls = load_exclusion_mask_for_sample(
                    image_dir, sample_name, mask_root=mask_root
                )
                if loaded_excl is None and fallback_dir is not None:
                    loaded_excl, loaded_cls = load_exclusion_mask_for_sample(
                        fallback_dir,
                        sample_name,
                        mask_root=get_default_mask_root(fallback_dir),
                    )
                if loaded_excl is not None and isinstance(excl_masks, dict):
                    excl_mask = loaded_excl
                    excl_masks[sample_name] = loaded_excl
                    if loaded_cls is not None and isinstance(cls_maps, dict):
                        cls_map = loaded_cls
                        cls_maps[sample_name] = loaded_cls
            except Exception:
                pass

        if loaded_classes or loaded_anns:
            base_specs = coerce_region_classes(getattr(state, "region_classes", None))
            by_name: Dict[str, Dict[str, Any]] = {s.name: s.to_dict() for s in base_specs}
            for spec in coerce_region_classes(loaded_classes):
                norm_name = normalize_qc_class_name(spec.name, base_specs)
                if not norm_name or spec.builtin or norm_name in by_name:
                    continue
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
            cur_specs = coerce_region_classes(list(by_name.values()))
            for entry in loaded_anns:
                raw_cls = (
                    entry.get("qc_class") or entry.get("class_name")
                    if isinstance(entry, dict)
                    else getattr(entry, "class_name", "")
                )
                norm_cls = normalize_qc_class_name(str(raw_cls or ""), cur_specs)
                if norm_cls and norm_cls not in by_name:
                    used_ids = {int(v["class_id"]) for v in by_name.values()}
                    cid = max(used_ids, default=3) + 1
                    pal_idx = max(0, cid - 4) % len(CUSTOM_COMPARTMENT_PALETTE)
                    by_name[norm_cls] = {
                        "class_id": cid,
                        "name": norm_cls,
                        "color": CUSTOM_COMPARTMENT_PALETTE[pal_idx],
                        "is_excluded": False,
                        "builtin": False,
                    }
                    cur_specs = coerce_region_classes(list(by_name.values()))
            merged = coerce_region_classes(list(by_name.values()))
            if hasattr(state, "region_classes"):
                state.region_classes = [s.to_dict() for s in merged]
            ap = getattr(ctx, "artifact_qc_panel", None)
            if ap is None:
                sp = getattr(ctx, "segmentation_panel", None)
                ap = getattr(sp, "artifact_qc_panel", None) if sp is not None else None
            if ap is not None and hasattr(ap, "set_region_classes"):
                ap.set_region_classes(state.region_classes, emit=False)

        if loaded_anns and isinstance(ann_map, dict):
            specs_now = coerce_region_classes(getattr(state, "region_classes", None))
            normalized_anns: List[Dict[str, Any]] = []
            for entry in loaded_anns:
                if not isinstance(entry, dict):
                    continue
                raw_cls = str(entry.get("qc_class") or entry.get("class_name") or "")
                norm_cls = normalize_qc_class_name(raw_cls, specs_now)
                if not norm_cls:
                    continue
                poly = entry.get("polygon_yx")
                if poly is None:
                    continue
                normalized_anns.append(
                    {
                        "sample_name": str(entry.get("sample_name") or sample_name),
                        "qc_class": norm_cls,
                        "class_name": norm_cls,
                        "polygon_yx": np.asarray(poly, dtype=np.float64),
                    }
                )
            if normalized_anns:
                ann_map[sample_name] = normalized_anns

        if getattr(ctx, "_has_controller_artifact_qc_sync", False):
            return

        # Standalone ImageService fallback (without ViewerController wrapper)
        viewer = getattr(ctx, "viewer", None)
        if viewer is None:
            return
        try:
            from napari.utils.colormaps import DirectLabelColormap

            from iris_viewer.app.services.multi_sample_service import (
                _build_annotated_regions_colormap,
                _build_artifact_exclusion_colormap,
            )
        except Exception:
            DirectLabelColormap = None
            _build_annotated_regions_colormap = None
            _build_artifact_exclusion_colormap = None

        region_classes_now = getattr(state, "region_classes", None)
        lw = getattr(ctx, "legend_widget", None)
        entries = getattr(ctx, "added_legend_entries", None)

        if ann_mask is not None and np.any(np.asarray(ann_mask) > 0):
            ann_disp = np.asarray(ann_mask, dtype=np.uint8)
            ann_kwargs: Dict[str, Any] = {
                "name": "Annotated Regions Mask",
                "opacity": 0.45,
                "visible": False,
                "scale": (scale_val, scale_val),
                "metadata": {
                    "sample_name": sample_name,
                    "layer_type": "annotated_regions",
                    "base_name": "Annotated Regions Mask",
                    "selection_scope": "global",
                },
            }
            if _build_annotated_regions_colormap is not None:
                cmap = _build_annotated_regions_colormap(region_classes_now)
                if DirectLabelColormap is not None:
                    ann_kwargs["colormap"] = cmap
                else:
                    ann_kwargs["color"] = cmap
            ann_lyr = viewer.add_labels(ann_disp, **ann_kwargs)
            state.sample_layers_map.setdefault(sample_name, []).append(ann_lyr)
            if lw is not None and hasattr(lw, "add_segmentation_row"):
                lw.add_segmentation_row(ann_lyr, "Annotated Regions Mask", "#888888")
                if isinstance(entries, set):
                    entries.add("Annotated Regions Mask")

        if excl_mask is not None:
            if cls_map is not None:
                disp = np.asarray(cls_map, dtype=np.uint8).copy()
                disp = np.where((disp == 0) & (np.asarray(excl_mask) > 0), np.uint8(2), disp)
            else:
                disp = np.where(np.asarray(excl_mask) > 0, np.uint8(2), np.uint8(0)).astype(np.uint8)
            if np.any(disp > 0):
                excl_kwargs: Dict[str, Any] = {
                    "name": "Artifact Exclusion Mask",
                    "opacity": 0.45,
                    "visible": True,
                    "scale": (scale_val, scale_val),
                    "metadata": {
                        "sample_name": sample_name,
                        "layer_type": "artifact_exclusion",
                        "base_name": "Artifact Exclusion Mask",
                        "selection_scope": "global",
                    },
                }
                if _build_artifact_exclusion_colormap is not None:
                    ecmap = _build_artifact_exclusion_colormap(region_classes_now)
                    if DirectLabelColormap is not None:
                        excl_kwargs["colormap"] = ecmap
                    else:
                        excl_kwargs["color"] = ecmap
                excl_lyr = viewer.add_labels(disp, **excl_kwargs)
                state.sample_layers_map.setdefault(sample_name, []).append(excl_lyr)
                if lw is not None and hasattr(lw, "add_segmentation_row"):
                    lw.add_segmentation_row(excl_lyr, "Artifact Exclusion Mask", "#888888")
                    if isinstance(entries, set):
                        entries.add("Artifact Exclusion Mask")

    # Channel Colours

    def load_channel_colors(self, filepath: str) -> None:
        """Import a marker→colour mapping from CSV/XLSX, updating state, legend, and canvas."""
        if hasattr(self.ctx, "color_svc"):
            self.ctx.color_svc.load_channel_colors(filepath)
        elif hasattr(self.ctx, "multi_sample_svc"):
            self.ctx.multi_sample_svc.load_channel_colors(filepath)
        else:
            ColorService(self.ctx).load_channel_colors(filepath)

    # Scale

    def update_scale(self, scale_val: float) -> None:
        """Apply a new physical scale (µm/px) to all existing viewer layers."""
        ctx = self.ctx
        try:
            ctx.viewer.scale_bar.visible = False
        except AttributeError:
            pass

        for layer in ctx.viewer.layers:
            if hasattr(layer, 'scale'):
                layer.scale = (scale_val, scale_val)
