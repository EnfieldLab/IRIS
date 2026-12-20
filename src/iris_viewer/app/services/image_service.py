"""Image discovery, single-sample loading, channel colors, and scale sync service.

- Discovers image stacks and saved masks via ``loaders`` and ``mask_store``
- Loads multi-channel stacks and companion masks into viewer state and legend
"""
from __future__ import annotations

import types
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import matplotlib.colors as mcolors
import numpy as np
from napari.qt import thread_worker
from napari.utils.colormaps import Colormap
from qtpy.QtCore import Qt
from qtpy.QtWidgets import QMessageBox, QProgressDialog, QWidget

from iris_common.logging import iris_log, log_error, log_warn
from iris_viewer.app.services.color_service import ColorService
from iris_viewer.engine.pipeline import _count_labels, _has_positive_labels
from iris_viewer.io.loaders import (
    SampleImageSource,
    _align_channel_names,
    _collect_source_input_paths,
    _probe_tiff_shape_and_channels,
    build_multiscale_labels_pyramid,
    deduplicate_marker_names,
    discover_sample_sources,
    discover_single_file_sample_source,
    is_default_visible_marker,
    load_existing_mask,
    load_multichannel_tiff_pyramid,
    probe_channel_count,
    probe_ome_channel_names,
    probe_panel_metadata,
    select_reference_sample_name,
    strip_subset_suffix,
    validate_directory_sample_sources,
    write_standardized_image_tiff,
)
from iris_viewer.widgets.config_dialogs import ViewerPanelConfigDialog
from iris_viewer.widgets.styles import DEFAULT_MARKER_COLORS


def resolve_napari_scale_bar(viewer: Any) -> Any:
    """Return Napari's scale bar overlay, preferring canvas.overlays over viewer.scale_bar."""
    if viewer is None:
        return None
    # Napari >= 0.9 deprecated viewer.scale_bar in favor of viewer.canvas.overlays.scale_bar.
    overlays = getattr(getattr(viewer, "canvas", None), "overlays", None)
    sb = getattr(overlays, "scale_bar", None) if overlays is not None else None
    if sb is not None:
        return sb
    return getattr(viewer, "scale_bar", None)


def compute_channel_contrast_limits(small_chan: Any) -> List[float]:
    """Compute finite foreground-aware ``[1%, 99.9%]`` contrast limits for a sub-sampled channel."""
    if hasattr(small_chan, "compute"):
        small_chan = small_chan.compute()
    arr = np.asarray(small_chan, dtype=np.float64)
    if arr.size == 0:
        return [0.0, 1.0]
    finite = arr[np.isfinite(arr)]
    if finite.size == 0:
        return [0.0, 1.0]
    pos = finite[finite > 0.0]
    pool = pos if pos.size >= 16 else finite
    lo_val, hi_val = np.percentile(pool, [1.0, 99.9])
    lo = float(lo_val)
    hi = float(hi_val)
    if not np.isfinite(lo):
        lo = 0.0
    if not np.isfinite(hi) or lo >= hi:
        hi = lo + 1.0
    return [lo, hi]


def _compute_contrast_limits(chan_or_pyramid: Any) -> List[float]:
    """Compute foreground-aware ``[p1, p99.9]`` limits from a bounded-stride sample of ``lvl0``."""
    levels = (
        list(chan_or_pyramid)
        if isinstance(chan_or_pyramid, (list, tuple)) and len(chan_or_pyramid) > 0
        else [chan_or_pyramid]
    )
    target = levels[0]
    if target is None or getattr(target, "ndim", 0) < 2:
        return [0.0, 1.0]
    h, w = int(target.shape[-2]), int(target.shape[-1])
    if h <= 0 or w <= 0:
        return [0.0, 1.0]

    if max(h, w) > 16384:
        if len(levels) > 1:
            target = next(
                (
                    lvl
                    for lvl in levels
                    if getattr(lvl, "ndim", 0) >= 2
                    and max(int(lvl.shape[-2]), int(lvl.shape[-1])) <= 8192
                ),
                levels[-1],
            )
            h, w = int(target.shape[-2]), int(target.shape[-1])
        else:
            chunks = getattr(target, "chunks", None)
            if (
                chunks is not None
                and hasattr(target, "blocks")
                and len(chunks) >= 2
                and len(chunks[-2]) * len(chunks[-1]) > 256
            ):
                by = max(1, len(chunks[-2]) // 16)
                bx = max(1, len(chunks[-1]) // 16)
                target = target.blocks[::by, ::bx]
                h, w = int(target.shape[-2]), int(target.shape[-1])

    step = max(1, max(h, w) // 2048)
    small_chan = target[::step, ::step]
    if hasattr(small_chan, "compute"):
        small_chan = small_chan.compute()
    vals = np.asarray(small_chan, dtype=np.float64).ravel()
    vals = vals[np.isfinite(vals)]
    pos = vals[vals > 0]
    return compute_channel_contrast_limits(pos if pos.size >= 16 else vals)


def _labels_layer_args(
    data: Any,
    kwargs: Dict[str, Any],
    multiscale_threshold: int = 2048,
) -> Tuple[Any, Dict[str, Any]]:
    """Wrap 2-D label masks with ``max(H, W) > multiscale_threshold`` into a multiscale pyramid."""
    out_kwargs = dict(kwargs)
    shape = getattr(data, "shape", None)
    if (
        shape is not None
        and len(shape) >= 2
        and max(int(shape[-2]), int(shape[-1])) > int(multiscale_threshold)
    ):
        pyr = build_multiscale_labels_pyramid(data)
        if len(pyr) > 1:
            out_kwargs["multiscale"] = True
            return pyr, out_kwargs
    return data, out_kwargs


def _resolve_qt_parent(ctx: Any) -> Optional[QWidget]:
    """Return a valid QWidget parent from *ctx* for modal dialogs."""
    cw = getattr(ctx, "control_widget", None)
    if isinstance(cw, QWidget):
        return cw
    viewer = getattr(ctx, "viewer", None)
    window = getattr(viewer, "window", None)
    qt_win = getattr(window, "_qt_window", None)
    if isinstance(qt_win, QWidget):
        return qt_win
    return None


def _show_source_conflict_warning(ctx: Any, conflict: Dict[str, Any]) -> None:
    """Display a QMessageBox warning describing directory subset or channel conflicts."""
    title = (
        "Conflicting Subset Images Found"
        if conflict.get("kind") == "subset_conflict"
        else "Channel Count Mismatch"
    )
    QMessageBox.warning(_resolve_qt_parent(ctx), title, str(conflict.get("message", "")))


def _sample_channel_count(src: SampleImageSource) -> int:
    """Return total source channel count for a discovered ``SampleImageSource``."""
    channel_paths = getattr(src, "channel_paths", None)
    if not getattr(src, "is_standardized", False) and channel_paths:
        return len(channel_paths)
    return int(probe_channel_count(src.primary_path))


def _sample_hw(src: SampleImageSource) -> Optional[Tuple[int, int]]:
    """Return cached ``(H, W)`` of *src*'s primary image if available."""
    primary = getattr(src, "primary_path", None)
    if primary is None:
        return None
    probed = _probe_tiff_shape_and_channels(Path(primary))
    return probed[1] if probed is not None else None


def _sample_needs_standardization(
    src: SampleImageSource,
    selected_indices: Optional[Sequence[int]],
) -> bool:
    """Return True for 1-ch folders or non-WSI files requiring channel subsetting."""
    if not getattr(src, "is_standardized", False) and getattr(src, "channel_paths", None):
        return True
    n_ch = _sample_channel_count(src)
    if selected_indices is None:
        return False
    sel_list = [int(i) for i in selected_indices]
    if sel_list == list(range(n_ch)):
        return False
    hw = _sample_hw(src)
    if hw is not None and max(hw) > 4096:
        return False
    return True


def _resolve_standardization_target_path(
    sample_name: str,
    src: SampleImageSource,
    is_subset: bool = False,
) -> Path:
    """Resolve standardized/subset target path without stacking ``_subset`` suffixes.

    Channel subsets always go to ``<stem>_subset_image.tiff`` so they never shadow the
    full-panel ``<sample>_image.tiff`` name on rediscovery.
    """
    out_dir = Path(src.output_dir)
    try:
        from iris_viewer.io.mask_store import resolve_writable_workspace_dir

        out_dir = resolve_writable_workspace_dir(out_dir, create=True)
    except ImportError:
        pass
    if is_subset or getattr(src, "is_standardized", False):
        clean_stem = strip_subset_suffix(sample_name) or sample_name
        return out_dir / f"{clean_stem}_subset_image.tiff"
    return out_dir / Path(src.standardized_image_path).name


def _can_reuse_existing_standardized_target(
    src: SampleImageSource,
    target_path: Path,
    sel_list: Optional[List[int]],
    marker_names: Optional[Sequence[str]],
) -> bool:
    """Return True if *target_path* already exists with matching channel count and OME names."""
    if not target_path.is_file():
        return False
    try:
        if target_path.resolve() in _collect_source_input_paths(src):
            return False
    except OSError:
        return False

    src_ch = _sample_channel_count(src)
    if sel_list is not None:
        if not sel_list or any(idx < 0 or idx >= src_ch for idx in sel_list):
            return False
        expected_ch = len(sel_list)
    else:
        expected_ch = src_ch
    if expected_ch <= 0:
        return False

    try:
        existing_ch = int(probe_channel_count(target_path))
        if existing_ch != expected_ch:
            return False
        existing_names = probe_ome_channel_names(target_path)
    except Exception:
        return False

    if not existing_names or len(existing_names) != expected_ch:
        return False

    if marker_names:
        provided = list(marker_names)
        if (
            sel_list is not None
            and len(provided) == src_ch
            and len(sel_list) != src_ch
            and all(0 <= idx < len(provided) for idx in sel_list)
        ):
            chosen_names = [provided[idx] for idx in sel_list]
        else:
            chosen_names = provided
        expected_names = _align_channel_names(chosen_names, expected_ch)
        if existing_names != expected_names:
            return False

    return True


def _resolve_reusable_standardized_target(
    sample_name: str,
    src: SampleImageSource,
    sel_list: Optional[List[int]],
    marker_names: Optional[Sequence[str]],
) -> Tuple[Path, Optional[Path]]:
    """Return ``(write_target_path, reusable_existing_path_or_None)`` for *src*."""
    target_path = _resolve_standardization_target_path(
        sample_name, src, is_subset=_is_subset_selection(src, sel_list)
    )
    if _can_reuse_existing_standardized_target(src, target_path, sel_list, marker_names):
        return target_path, target_path
    legacy_std = Path(src.standardized_image_path)
    if legacy_std != target_path and _can_reuse_existing_standardized_target(
        src, legacy_std, sel_list, marker_names
    ):
        return target_path, legacy_std
    return target_path, None


def _is_subset_selection(src: SampleImageSource, sel_list: Optional[Sequence[int]]) -> bool:
    """Return True when *sel_list* selects fewer channels than *src* provides."""
    return sel_list is not None and len(sel_list) < _sample_channel_count(src)


def standardize_directory_samples(
    sources: Dict[str, SampleImageSource],
    selected_indices: Optional[Sequence[int]],
    marker_names: Optional[Sequence[str]],
    progress_callback: Optional[Callable[[int, int, str], None]] = None,
) -> Dict[str, Path]:
    """Ensure every sample has a standardized OME-TIFF without overwriting raw files.

    - Reuses already-standardized full-panel and matching target files with zero rewriting
    - Converts non-standardized or channel-subsetted samples via ``write_standardized_image_tiff``
    """
    out_paths: Dict[str, Path] = {}
    to_convert: List[tuple[str, SampleImageSource, Path, Optional[List[int]]]] = []
    sel_list = [int(i) for i in selected_indices] if selected_indices is not None else None
    marker_list = list(marker_names) if marker_names is not None else None

    for sample_name, src in sources.items():
        if _sample_needs_standardization(src, sel_list):
            target_path, reusable = _resolve_reusable_standardized_target(
                sample_name, src, sel_list, marker_list
            )
            if reusable is not None:
                out_paths[sample_name] = reusable
            else:
                to_convert.append((sample_name, src, target_path, sel_list))
        else:
            out_paths[sample_name] = src.primary_path

    total = len(to_convert)
    for idx, (sample_name, src, target_path, sel) in enumerate(to_convert):
        if progress_callback is not None:
            progress_callback(idx, total, sample_name)
        written = write_standardized_image_tiff(
            src,
            target_path,
            selected_indices=sel,
            channel_names=list(marker_list) if marker_list is not None else None,
        )
        out_paths[sample_name] = Path(written)

    if progress_callback is not None and total > 0:
        progress_callback(total, total, "")
    return out_paths


def _discover_masks_safe(
    image_dir: Path,
    mask_root: Optional[Path] = None,
    sample_names: Optional[Sequence[str]] = None,
) -> tuple:
    """Safely discover saved masks on disk via mask_store."""
    try:
        from iris_viewer.io.mask_store import (
            discover_saved_masks_in_directory,
            get_default_mask_root,
        )
    except ImportError:
        return Path(image_dir) / "iris_masks", {}

    def _call_discover(root_dir: Optional[Path]) -> Dict[str, Dict[str, Path]]:
        if sample_names is not None:
            try:
                return discover_saved_masks_in_directory(
                    image_dir,
                    mask_root=root_dir,
                    sample_names=list(sample_names),
                )
            except TypeError:
                pass
        return discover_saved_masks_in_directory(image_dir, mask_root=root_dir)

    resolved_root = mask_root if mask_root is not None else get_default_mask_root(image_dir)
    discovered = _call_discover(resolved_root)

    if mask_root is None:
        resolved_abs = resolved_root.resolve()
        has_iris_entries = resolved_root.is_dir() and any(
            resolved_abs in Path(p).resolve().parents
            for p_map in discovered.values()
            for p in p_map.values()
            if p is not None
        )
        if not has_iris_entries:
            for sub_name in ("masks", "segmentation"):
                cand_dir = Path(image_dir) / sub_name
                if not cand_dir.is_dir():
                    continue
                alt = _call_discover(cand_dir)
                cand_abs = cand_dir.resolve()
                has_cand_entries = any(
                    cand_abs in Path(p).resolve().parents
                    for p_map in alt.values()
                    for p in p_map.values()
                    if p is not None
                )
                if has_cand_entries:
                    return cand_dir, alt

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

    try:
        loaded = load_saved_sample_masks(
            image_dir,
            sample_name,
            mask_root=mask_root,
            discovered_entries=saved_entries,
        )
    except TypeError:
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
        self._sample_load_seq: int = 0

    @staticmethod
    def _close_pyramid_safe(pyr: Any) -> None:
        if pyr is None:
            return
        close_stores_fn = getattr(pyr, "close_stores", None)
        if callable(close_stores_fn):
            try:
                close_stores_fn()
            except Exception:
                pass
            return
        for st in getattr(pyr, "_zarr_stores", ()) or ():
            close_fn = getattr(st, "close", None)
            if callable(close_fn):
                try:
                    close_fn()
                except Exception:
                    pass

    def _lookup_persistent_layer_settings(
        self, name: str, *, case_insensitive: bool = True
    ) -> Dict[str, Any]:
        ps = getattr(getattr(self.ctx, "state", None), "persistent_settings", None)
        if not isinstance(ps, dict):
            return {}
        keys = (
            (name, name.lower(), name.upper())
            if case_insensitive
            else (name,)
        )
        merged: Dict[str, Any] = {}
        for k in keys:
            cfg = ps.get(k)
            if isinstance(cfg, dict):
                for prop, val in cfg.items():
                    if prop not in merged and val is not None:
                        merged[prop] = val
        return merged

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

    def _reset_cohort_dataset_state(
        self,
        dir_path: Path,
        *,
        preserve_cli_scale: bool = False,
    ) -> None:
        """Reset stale scale calibration, cohort tables, batch results, and QC state before loading a new dataset."""
        ctx = self.ctx
        state = getattr(ctx, "state", None)
        if state is None:
            return
        batch_res = getattr(state, "batch_results", None)
        if isinstance(batch_res, dict):
            batch_res.clear()
        state.features_df = None
        if hasattr(state, "features_adata"):
            state.features_adata = None
        areas = getattr(state, "areas_map", None)
        if isinstance(areas, dict):
            areas.clear()
        sl_map = getattr(state, "sample_layers_map", None)
        if isinstance(sl_map, dict):
            sl_map.clear()
        ms_svc = getattr(ctx, "multi_sample_svc", None)
        if ms_svc is not None and callable(getattr(ms_svc, "reset_mosaic_cache", None)):
            ms_svc.reset_mosaic_cache(cancel_in_flight=True)
        fp = getattr(ctx, "feature_panel", None)
        if fp is not None and hasattr(fp, "clear_sample_state") and callable(fp.clear_sample_state):
            fp.clear_sample_state()

        for qc_attr in (
            "exclusion_masks",
            "artifact_class_maps",
            "annotated_region_masks",
            "artifact_annotations",
        ):
            qc_map = getattr(state, qc_attr, None)
            if isinstance(qc_map, dict):
                qc_map.clear()
        qc_hook = getattr(ctx, "on_directory_loaded_artifact_qc", None)
        if callable(qc_hook):
            qc_hook(str(dir_path))
        if hasattr(state, "session_bundle_dir"):
            state.session_bundle_dir = None

        if not preserve_cli_scale:
            if hasattr(state, "scale_user_overridden"):
                state.scale_user_overridden = False
            if hasattr(state, "scale_placeholder_from_table"):
                state.scale_placeholder_from_table = False
            if hasattr(state, "set_scale_calibration"):
                state.set_scale_calibration(1.0, False)
            else:
                state.scale_factor = 1.0
                state.scale_calibrated = False
            cw = getattr(ctx, "control_widget", None)
            if cw is not None and hasattr(cw, "set_scale_calibration"):
                cw.set_scale_calibration(1.0, False, emit=True)
            comp = getattr(ctx, "comparison_widget", None)
            if comp is not None and hasattr(comp, "set_scale_calibration"):
                comp.set_scale_calibration(1.0, False)

    def on_load_directory(
        self,
        dir_path: str,
        *,
        selected_indices: Optional[Sequence[int]] = None,
        markers_override: Optional[Sequence[str]] = None,
    ) -> None:
        """Discover images, prompt for panel mapping/subsetting, and standardize."""
        ctx = self.ctx
        target_dir = Path(dir_path)
        sources = discover_sample_sources(target_dir)

        if not sources:
            qc_hook = getattr(ctx, "on_directory_loaded_artifact_qc", None)
            if callable(qc_hook):
                qc_hook(str(target_dir))
            ctx.state.image_dir = target_dir
            ctx.state.sample_sources = sources
            ctx.state.file_map = {}
            QMessageBox.warning(
                _resolve_qt_parent(ctx),
                "No Images Found",
                f"No supported TIFF images found in:\n{dir_path}\n\n"
                "Expected *_image.tiff, *.ome.tiff, *.qptiff, *.tiff/*.tif, "
                "or 1-channel-per-TIFF folders.",
            )
            return

        initial_conflict = validate_directory_sample_sources(sources)
        if initial_conflict is not None:
            _show_source_conflict_warning(ctx, initial_conflict)
            return

        sample_names = sorted(sources.keys())
        ref_sample_name = select_reference_sample_name(sources) or sample_names[0]
        sel_indices: Optional[Sequence[int]] = selected_indices
        already_loaded = bool(getattr(ctx.state, "_directory_loaded_once", False))
        skip_dialog = (markers_override is not None) or (
            bool(ctx.state.markers)
            and not already_loaded
            and not getattr(ctx.state, "_markers_from_annotation_only", False)
        )
        preserve_cli_scale = bool(
            not already_loaded
            and not bool(getattr(ctx.state, "file_map", None))
            and getattr(ctx.state, "image_dir", None) is None
            and bool(getattr(ctx.state, "markers", None))
            and not bool(getattr(ctx.state, "scale_placeholder_from_table", False))
        )

        probed_meta: Optional[Dict[str, Any]] = None
        is_real_cal = (
            preserve_cli_scale
            and bool(getattr(ctx.state, "scale_calibrated", False))
            and not bool(getattr(ctx.state, "scale_placeholder_from_table", False))
        )
        if not skip_dialog or not is_real_cal:
            probed_meta = probe_panel_metadata(
                sources[ref_sample_name], directory=target_dir
            )

        if markers_override is not None:
            resolved_markers = deduplicate_marker_names(list(markers_override))
        elif not skip_dialog:
            meta = probed_meta or {}
            num_channels = int(meta.get("num_channels") or 1)
            initial_markers = list(meta.get("channel_names") or [])
            dialog = ViewerPanelConfigDialog(
                num_channels,
                parent=_resolve_qt_parent(ctx),
                initial_markers=initial_markers,
            )
            if not dialog.exec():
                QMessageBox.warning(
                    _resolve_qt_parent(ctx),
                    "Cancelled",
                    "Channel assignment was cancelled.  No images loaded.",
                )
                return

            resolved_markers = list(dialog.marker_panel)
            sel_indices = list(dialog.selected_channel_indices)
        else:
            resolved_markers = list(ctx.state.markers)

        post_conflict = validate_directory_sample_sources(sources, sel_indices)
        if post_conflict is not None:
            _show_source_conflict_warning(ctx, post_conflict)
            return

        sel_list = [int(i) for i in sel_indices] if sel_indices is not None else None
        needs_conversion = any(
            _sample_needs_standardization(src, sel_list)
            and _resolve_reusable_standardized_target(
                sn, src, sel_list, resolved_markers
            )[1]
            is None
            for sn, src in sources.items()
        )
        progress_dlg = None
        cw = getattr(ctx, "control_widget", None)
        if needs_conversion and cw is not None and callable(getattr(cw, "isVisible", None)):
            try:
                if cw.isVisible():
                    progress_dlg = QProgressDialog(
                        "Standardizing multi-channel images...",
                        "",
                        0,
                        len(sources),
                        cw,
                    )
                    progress_dlg.setWindowTitle("IRIS — Standardizing Images")
                    progress_dlg.setWindowModality(Qt.WindowModal)
                    progress_dlg.setCancelButton(None)
                    progress_dlg.setMinimumDuration(0)
                    progress_dlg.show()
            except Exception:
                progress_dlg = None

        def _on_std_progress(done: int, total: int, sample_name: str) -> None:
            if progress_dlg is None:
                return
            progress_dlg.setMaximum(max(1, total))
            progress_dlg.setValue(done)
            if sample_name:
                progress_dlg.setLabelText(
                    f"Standardizing {sample_name} ({done + 1}/{total})..."
                )

        std_error: Optional[Exception] = None
        file_map: Dict[str, Path] = {}
        try:
            file_map = standardize_directory_samples(
                sources,
                sel_indices,
                resolved_markers,
                progress_callback=_on_std_progress if progress_dlg is not None else None,
            )
        except (IndexError, ValueError) as exc:
            std_error = exc
        finally:
            if progress_dlg is not None:
                progress_dlg.close()

        if std_error is not None:
            log_warn(
                "IRIS-Viewer",
                "ImageLoader",
                f"Standardization aborted for {dir_path}: {std_error}",
            )
            QMessageBox.warning(
                _resolve_qt_parent(ctx),
                "Image Standardization Error",
                "Unable to standardize the selected image folder:\n"
                f"{std_error}",
            )
            return

        self._reset_cohort_dataset_state(
            target_dir,
            preserve_cli_scale=preserve_cli_scale,
        )
        if probed_meta and probed_meta.get("pixel_size_um") is not None:
            self._apply_detected_pixel_size_um(probed_meta.get("pixel_size_um"))

        ctx.state.image_dir = target_dir
        ctx.state.markers = resolved_markers
        ctx.state._markers_from_annotation_only = False
        ctx.state._directory_loaded_once = True
        ctx.state.single_image_mode = False
        ctx.state.file_map = file_map
        ctx.state.sample_sources = sources
        virtual_sel_map: Dict[str, List[int]] = {}
        if sel_list is not None:
            for sn, src in sources.items():
                if getattr(src, "channel_paths", None):
                    continue
                if sel_list == list(range(_sample_channel_count(src))):
                    continue
                hw = _sample_hw(src)
                if hw is not None and max(hw) > 4096:
                    virtual_sel_map[sn] = list(sel_list)
        setattr(ctx.state, "selected_channel_indices_map", virtual_sel_map)
        setattr(
            ctx.state,
            "selected_channel_indices",
            list(sel_list) if sel_list is not None else None,
        )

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

        mask_root, discovered_masks = _discover_masks_safe(
            ctx.state.image_dir,
            sample_names=sample_names,
        )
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

    def on_load_file(
        self,
        filepath: str,
        *,
        selected_indices: Optional[Sequence[int]] = None,
        markers_override: Optional[Sequence[str]] = None,
    ) -> None:
        """Load a single multiplexed TIFF / OME-TIFF image without scanning siblings."""
        ctx = self.ctx
        target_file = Path(filepath).expanduser()
        if not target_file.is_file():
            QMessageBox.warning(
                _resolve_qt_parent(ctx),
                "File Not Found",
                f"Image file not found:\n{filepath}",
            )
            return

        try:
            src = discover_single_file_sample_source(target_file)
        except Exception as exc:
            log_warn("IRIS-Viewer", "ImageLoader", f"Could not open '{filepath}': {exc}")
            QMessageBox.warning(
                _resolve_qt_parent(ctx),
                "Image Load Error",
                f"Unable to open selected image:\n{exc}",
            )
            return

        sample_name = str(src.sample_name)
        sources: Dict[str, SampleImageSource] = {sample_name: src}
        probed_meta = probe_panel_metadata(
            src, directory=target_file.parent, scan_directory=True
        )
        num_channels = max(1, int((probed_meta or {}).get("num_channels") or 1))
        probed_names = [
            str(m)
            for m in ((probed_meta or {}).get("channel_names") or [])
            if str(m).strip()
        ]
        sel_indices: Optional[Sequence[int]] = selected_indices
        if markers_override is not None:
            resolved_markers = deduplicate_marker_names(list(markers_override))
        elif len(probed_names) == num_channels:
            resolved_markers = deduplicate_marker_names(probed_names)
        elif probed_meta and probed_meta.get("is_rgb"):
            resolved_markers = ["Red", "Green", "Blue"][:num_channels]
        else:
            dialog = ViewerPanelConfigDialog(
                num_channels,
                parent=_resolve_qt_parent(ctx),
                initial_markers=probed_names,
            )
            if not dialog.exec():
                QMessageBox.warning(
                    _resolve_qt_parent(ctx),
                    "Cancelled",
                    "Channel assignment was cancelled.  No images loaded.",
                )
                return
            resolved_markers = list(dialog.marker_panel)
            sel_indices = list(dialog.selected_channel_indices)

        sel_list = [int(i) for i in sel_indices] if sel_indices is not None else None
        try:
            file_map = standardize_directory_samples(
                sources,
                sel_indices,
                resolved_markers,
            )
        except (IndexError, ValueError) as exc:
            QMessageBox.warning(
                _resolve_qt_parent(ctx),
                "Image Standardization Error",
                f"Unable to prepare image '{target_file.name}':\n{exc}",
            )
            return

        self._reset_cohort_dataset_state(target_file.parent, preserve_cli_scale=False)
        if probed_meta and probed_meta.get("pixel_size_um") is not None:
            self._apply_detected_pixel_size_um(probed_meta.get("pixel_size_um"))

        ctx.state.image_dir = target_file.parent
        ctx.state.markers = resolved_markers
        ctx.state._markers_from_annotation_only = False
        ctx.state._directory_loaded_once = True
        ctx.state.single_image_mode = True
        ctx.state.file_map = file_map
        ctx.state.sample_sources = sources
        virtual_sel_map: Dict[str, List[int]] = {}
        if sel_list is not None:
            hw = _sample_hw(src)
            if hw is not None and max(hw) > 4096 and sel_list != list(range(_sample_channel_count(src))):
                virtual_sel_map[sample_name] = list(sel_list)
        setattr(ctx.state, "selected_channel_indices_map", virtual_sel_map)
        setattr(
            ctx.state,
            "selected_channel_indices",
            list(sel_list) if sel_list is not None else None,
        )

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

        if hasattr(ctx, "control_widget"):
            if hasattr(ctx.control_widget, "lbl_dir_path"):
                ctx.control_widget.lbl_dir_path.setText(str(target_file))
            ctx.control_widget.update_sample_list([sample_name])
        if hasattr(ctx, "comparison_widget"):
            ctx.comparison_widget.update_sample_list([sample_name])
        if hasattr(ctx, "segmentation_panel") and hasattr(
            ctx.segmentation_panel, "sync_sample_scope"
        ):
            ctx.segmentation_panel.sync_sample_scope(
                [sample_name], active_samples=[sample_name]
            )

        mask_root, discovered_masks = _discover_masks_safe(
            target_file.parent,
            sample_names=[sample_name],
        )
        if hasattr(ctx.state, "saved_masks_dir"):
            ctx.state.saved_masks_dir = mask_root
        if hasattr(ctx.state, "saved_mask_index"):
            ctx.state.saved_mask_index.clear()
            ctx.state.saved_mask_index.update(discovered_masks)

        iris_log(
            "IRIS-Viewer",
            "ImageLoader",
            f"Loaded single image '{target_file.name}' as sample '{sample_name}'.",
        )
        if hasattr(ctx, "control_widget") and hasattr(ctx.control_widget, "combo_sample"):
            ctx.control_widget.combo_sample.setCurrentIndex(0)
        self.on_sample_selected(sample_name)

    def on_sample_selected(self, sample_name: str) -> None:
        """Clear the current view and asynchronously load the selected sample."""
        ctx = self.ctx
        if not sample_name:
            return
        if sample_name not in ctx.state.file_map:
            # Support annotation-only single-sample selection when file_map is empty
            m_df = getattr(ctx.state, "master_df", None)
            if (
                not ctx.state.file_map
                and m_df is not None
                and not m_df.empty
                and hasattr(ctx, "multi_sample_svc")
                and ctx.multi_sample_svc is not None
            ):
                has_anno_sample = (
                    any(str(x).strip() == sample_name for x in m_df["Image"].dropna().unique())
                    if "Image" in m_df.columns
                    else True
                )
                if has_anno_sample:
                    self._sample_load_seq += 1
                    if callable(getattr(ctx.multi_sample_svc, "reset_mosaic_cache", None)):
                        ctx.multi_sample_svc.reset_mosaic_cache(cancel_in_flight=True)
                    ctx.viewer.layers.clear()
                    ctx.legend_widget.clear()
                    ctx.added_legend_entries.clear()
                    if hasattr(ctx.multi_sample_svc, "_added_master_legends"):
                        ctx.multi_sample_svc._added_master_legends.clear()
                    ctx.state.sample_layers_map.clear()
                    try:
                        ctx.state.reset_sample_state(preserve_cohort_tables=True)
                    except TypeError:
                        ctx.state.reset_sample_state()
                    setattr(ctx.state, "raw_image_pyramid", [])
                    ctx.state.current_sample_name = sample_name
                    ctx.multi_sample_svc.update_phenotypes_on_canvas()
            return

        load_seq = self._sample_load_seq + 1
        self._sample_load_seq = load_seq
        if hasattr(ctx, "multi_sample_svc") and callable(
            getattr(ctx.multi_sample_svc, "reset_mosaic_cache", None)
        ):
            ctx.multi_sample_svc.reset_mosaic_cache(cancel_in_flight=True)

        ctx.viewer.layers.clear()
        ctx.legend_widget.clear()
        ctx.added_legend_entries.clear()
        if hasattr(ctx, "multi_sample_svc") and hasattr(ctx.multi_sample_svc, "_added_master_legends"):
            ctx.multi_sample_svc._added_master_legends.clear()
        ctx.state.sample_layers_map.clear()
        try:
            ctx.state.reset_sample_state(preserve_cohort_tables=True)
        except TypeError:
            ctx.state.reset_sample_state()
        setattr(ctx.state, "raw_image_pyramid", [])
        ctx.state.current_sample_name = sample_name
        img_path = ctx.state.file_map[sample_name]
        if (
            not bool(getattr(ctx.state, "scale_calibrated", False))
            or bool(getattr(ctx.state, "scale_placeholder_from_table", False))
        ) and not bool(getattr(ctx.state, "scale_user_overridden", False)):
            src_map = getattr(ctx.state, "sample_sources", {}) or {}
            probe_src = src_map.get(sample_name) or img_path
            try:
                sample_meta = probe_panel_metadata(
                    probe_src, directory=getattr(ctx.state, "image_dir", None)
                )
                if sample_meta and sample_meta.get("pixel_size_um") is not None:
                    self._apply_detected_pixel_size_um(sample_meta.get("pixel_size_um"))
            except Exception:
                pass

        sel_map = getattr(ctx.state, "selected_channel_indices_map", None) or {}
        sel_indices = sel_map.get(sample_name)
        probed_hw = _probe_tiff_shape_and_channels(Path(img_path))
        # Single images up to 16384 px render at native scale (no virtual levels, no "resolution:").
        allow_virtual = not (probed_hw is not None and max(probed_hw[1]) <= 16384)

        @thread_worker
        def _load() -> tuple:
            try:
                pyramid, _names = load_multichannel_tiff_pyramid(
                    img_path,
                    compute_contrast=False,
                    selected_channels=sel_indices,
                    allow_virtual_pyramid=allow_virtual,
                )
            except TypeError:
                pyramid, _names = load_multichannel_tiff_pyramid(img_path)
                if sel_indices is not None:
                    orig_stores = list(getattr(pyramid, "_zarr_stores", ()) or ())
                    pyramid = [lvl[sel_indices] for lvl in pyramid]
                    if orig_stores and pyramid:
                        try:
                            pyramid[0]._zarr_stores = orig_stores
                        except Exception:
                            pass
            n_ch = int(pyramid[0].shape[0])
            precomputed_clims: Dict[int, List[float]] = {}
            for ch_idx in range(n_ch):
                precomputed_clims[ch_idx] = _compute_contrast_limits(
                    [lvl[ch_idx] for lvl in pyramid]
                )
            return pyramid, n_ch, precomputed_clims

        worker = _load()
        worker.returned.connect(
            lambda res, seq=load_seq: self._on_image_loaded(
                res, sample_name, load_seq=seq
            )
        )
        if callable(getattr(ctx, "track_worker", None)):
            ctx.track_worker(
                worker,
                on_error=lambda exc, seq=load_seq: self._on_image_load_error(
                    exc, sample_name, load_seq=seq
                ),
                error_title="Image Load Error",
                error_prefix=f"Failed to load image for sample '{sample_name}'",
            )
        else:
            worker.errored.connect(
                lambda exc, seq=load_seq: self._on_image_load_error(
                    exc, sample_name, load_seq=seq
                )
            )
            if hasattr(ctx, "active_workers"):
                ctx.active_workers.append(worker)
        worker.start()

    @staticmethod
    def _compute_contrast_limits(chan_or_pyramid: Any) -> List[float]:
        """Compute contrast limits from the coarsest pyramid level."""
        return _compute_contrast_limits(chan_or_pyramid)

    def _on_image_load_error(
        self,
        exc: Exception,
        sample_name: str,
        *,
        load_seq: Optional[int] = None,
    ) -> None:
        """Handle image loading failure gracefully with user feedback."""
        if load_seq is not None and load_seq != self._sample_load_seq:
            return
        ctx = self.ctx
        log_error("IRIS-Viewer", "ImageLoader", f"Failed to load sample '{sample_name}': {exc}")
        if hasattr(ctx, "control_widget"):
            QMessageBox.critical(
                ctx.control_widget,
                "Image Load Error",
                f"Failed to load image for sample '{sample_name}':\n{exc}"
            )

    def _on_image_loaded(
        self,
        result: tuple,
        sample_name: str,
        *,
        load_seq: Optional[int] = None,
    ) -> None:
        """Add multi-channel layers to the viewer after the dask array is loaded."""
        ctx = self.ctx
        if len(result) >= 3:
            first, second, precomputed_clims = result[0], result[1], result[2]
        else:
            first, second = result[0], result[1]
            precomputed_clims = None

        if load_seq is not None and (
            load_seq != self._sample_load_seq
            or getattr(ctx.state, "current_sample_name", None) != sample_name
        ):
            self._close_pyramid_safe(first)
            return

        if isinstance(first, (list, tuple)):
            pyramid = list(first)
            raw_image = pyramid[0]
        else:
            raw_image = first
            pyramid = [raw_image]
        if hasattr(ctx.state, "register_open_pyramid"):
            ctx.state.register_open_pyramid(first)
            ctx.state.register_open_pyramid(raw_image)

        n_channels = (
            int(second)
            if isinstance(second, (int, np.integer))
            else int(raw_image.shape[0])
        )
        ctx.state.raw_image = raw_image
        setattr(ctx.state, "raw_image_pyramid", pyramid)
        scale_val = self._get_effective_scale()

        if sample_name not in ctx.state.sample_layers_map:
            ctx.state.sample_layers_map[sample_name] = []

        n_img_ch = int(raw_image.shape[0])
        markers = list(ctx.state.markers or [])
        if len(markers) < n_img_ch:
            markers = _align_channel_names(markers, n_img_ch)
            ctx.state.markers = markers
        channel_layers: List[Tuple[Any, str]] = []
        any_saved_hidden = False

        for i, marker in enumerate(markers[:n_img_ch]):
            chan_pyramid = [lvl[i] for lvl in pyramid]
            saved_cfg = self._lookup_persistent_layer_settings(
                marker, case_insensitive=True
            )
            saved_clims = saved_cfg.get("contrast_limits")
            if (
                isinstance(saved_clims, (list, tuple))
                and len(saved_clims) >= 2
                and np.isfinite(float(saved_clims[0]))
                and np.isfinite(float(saved_clims[1]))
                and float(saved_clims[0]) < float(saved_clims[1])
            ):
                clims = [float(saved_clims[0]), float(saved_clims[1])]
            elif isinstance(precomputed_clims, dict) and i in precomputed_clims:
                clims = list(precomputed_clims[i])
            else:
                clims = self._compute_contrast_limits(chan_pyramid)
            ctx.state.channel_contrast_limits[marker] = clims

            cname = self.get_marker_color(marker)
            default_vis = is_default_visible_marker(marker)
            if "visible" in saved_cfg and not bool(saved_cfg["visible"]):
                any_saved_hidden = True
            is_vis = (
                bool(saved_cfg["visible"])
                if "visible" in saved_cfg
                else default_vis
            )
            opacity_val = (
                float(saved_cfg["opacity"])
                if "opacity" in saved_cfg
                else 1.0
            )
            blending_val = (
                str(saved_cfg["blending"])
                if "blending" in saved_cfg
                else "additive"
            )

            if "colormap" in saved_cfg and saved_cfg["colormap"] is not None:
                cmap = saved_cfg["colormap"]
            elif isinstance(cname, Colormap):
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

            layer_data: Any = chan_pyramid if len(chan_pyramid) > 1 else chan_pyramid[0]
            add_kwargs: Dict[str, Any] = {
                "name": marker,
                "colormap": cmap,
                "blending": blending_val,
                "opacity": opacity_val,
                "visible": is_vis,
                "contrast_limits": clims,
                "scale": (scale_val, scale_val),
                "metadata": {"sample_name": sample_name, "marker": marker, "layer_type": "channel"},
            }
            if len(chan_pyramid) > 1:
                add_kwargs["multiscale"] = True
            layer = ctx.viewer.add_image(layer_data, **add_kwargs)
            ctx.state.sample_layers_map[sample_name].append(layer)
            channel_layers.append((layer, marker))

            # Persist layer styling so it survives sample switching
            if hasattr(ctx.state, "persistent_settings"):
                for p_key in (marker, marker.lower(), marker.upper()):
                    entry = ctx.state.persistent_settings.setdefault(p_key, {})
                    entry["colormap"] = layer.colormap
                    entry.setdefault("visible", bool(layer.visible))
                    entry.setdefault("opacity", float(layer.opacity))
                    entry.setdefault("blending", str(layer.blending))
                    if "contrast_limits" in saved_cfg:
                        entry.setdefault("contrast_limits", list(clims))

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

        # Never open onto a pitch-black canvas unless the user hid every channel explicitly.
        if channel_layers and not any_saved_hidden and not any(
            bool(lyr.visible) for lyr, _m in channel_layers
        ):
            n_on = 3 if len(channel_layers) == 3 and getattr(first, "is_rgb", False) else 1
            for lyr, m_name in channel_layers[:n_on]:
                lyr.visible = True
                ps = getattr(ctx.state, "persistent_settings", None)
                if isinstance(ps, dict):
                    for p_key in (m_name, m_name.lower(), m_name.upper()):
                        ps.setdefault(p_key, {})["visible"] = True

        if getattr(ctx.state, "channel_groups", None) and hasattr(
            ctx.legend_widget, "set_channel_groups"
        ):
            ctx.legend_widget.set_channel_groups(ctx.state.channel_groups, emit=False)

        # Auto-load companion mask if it exists alongside the image or in workspace cache
        img_path = ctx.state.file_map[sample_name]
        mask_path = img_path.with_name(f"{sample_name}_mask.tiff")
        if not mask_path.exists():
            alt_mask_path = img_path.with_name(f"{sample_name}_mask.tif")
            if alt_mask_path.exists():
                mask_path = alt_mask_path
        if not mask_path.exists():
            try:
                from iris_viewer.io.mask_store import resolve_sidecar_read_path

                ws_mask = (
                    resolve_sidecar_read_path(img_path.parent, f"{sample_name}_mask.tiff")
                    or resolve_sidecar_read_path(img_path.parent, f"{sample_name}_mask.tif")
                )
                if ws_mask is not None and ws_mask.exists():
                    mask_path = ws_mask
            except ImportError:
                pass
        skip_companion_load = False
        if mask_path.exists():
            try:
                from iris_viewer.io.mask_store import (
                    _is_duplicate_companion_file,
                    _resolve_candidate_roots,
                    _scan_sample_subdir,
                )

                image_dir = getattr(ctx.state, "image_dir", None) or img_path.parent
                saved_root = getattr(ctx.state, "saved_masks_dir", None)
                cand_roots = list(_resolve_candidate_roots(image_dir, saved_root))
                if Path(img_path.parent) != Path(image_dir):
                    for extra_root in _resolve_candidate_roots(img_path.parent, saved_root):
                        if extra_root not in cand_roots:
                            cand_roots.append(extra_root)
                if (Path(image_dir) / sample_name / "manifest.json").is_file() and Path(image_dir) not in cand_roots:
                    cand_roots.append(Path(image_dir))
                for cand_root in cand_roots:
                    s_dir = cand_root / sample_name
                    if not s_dir.is_dir():
                        continue
                    scanned = _scan_sample_subdir(s_dir)
                    if scanned is None:
                        continue
                    _sn, _entries, manifest, indexed_paths = scanned
                    if indexed_paths and (
                        _is_duplicate_companion_file(mask_path, manifest, indexed_paths)
                        or bool(manifest.get("pipelines"))
                    ):
                        skip_companion_load = True
                        break
            except ImportError:
                pass
        if mask_path.exists() and not skip_companion_load:
            self.load_and_display_mask(mask_path, sample_name, scale_val)

        # Auto-load saved Artifact QC annotations, annotated region masks, and exclusion masks
        # before boundary area computation so viable tissue area subtracts active exclusions.
        self._load_saved_artifact_qc_for_sample(sample_name, img_path, scale_val)

        # Auto-load companion tissue boundary if it exists in session bundle, alongside image, or in workspace cache
        boundary_name = f"{sample_name}_boundary.json"
        bundle_dir = getattr(ctx.state, "session_bundle_dir", None)
        bundle_bnd = (
            Path(bundle_dir) / "boundaries" / boundary_name
            if bundle_dir is not None
            else None
        )
        if bundle_bnd is not None and bundle_bnd.is_file():
            boundary_path = bundle_bnd
        else:
            boundary_path = img_path.with_name(boundary_name)
            if not boundary_path.exists():
                try:
                    from iris_viewer.io.mask_store import resolve_sidecar_read_path

                    ws_bnd = resolve_sidecar_read_path(img_path.parent, boundary_name)
                    if ws_bnd is not None and ws_bnd.exists():
                        boundary_path = ws_bnd
                except ImportError:
                    pass
        if boundary_path.exists():
            try:
                import json

                from iris_analyzer.density import _infer_polygon_shape_hw
                from iris_viewer.engine.geometry import compute_viable_tissue_area

                with open(boundary_path, "r", encoding="utf-8") as fh:
                    saved = json.load(fh)
                raw_incl = saved.get("inclusion_polygons")
                if isinstance(raw_incl, list) and raw_incl:
                    incl_polys = [
                        np.asarray(p, dtype=float)
                        for p in raw_incl
                        if p is not None and len(p) >= 3
                    ]
                else:
                    incl_polys = []
                if not incl_polys:
                    incl_polys = [np.asarray(saved["vertices"], dtype=float)]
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

                lname = f"Boundary - {sample_name}"
                saved_b_cfg = self._lookup_persistent_layer_settings(
                    "Tissue Boundaries", case_insensitive=False
                ) or self._lookup_persistent_layer_settings(
                    lname, case_insensitive=False
                )
                init_b_vis = bool(saved_b_cfg.get("visible", False))
                t_lyr = ctx.viewer.add_shapes(
                    incl_polys,
                    shape_type="polygon",
                    name=lname,
                    edge_width=2,
                    edge_color="white",
                    face_color="white",
                    opacity=float(saved_b_cfg.get("opacity", 0.5)),
                    visible=init_b_vis,
                    scale=(scale_val, scale_val),
                    metadata={
                        "sample_name": sample_name,
                        "layer_type": "tissue_boundary",
                        "base_name": "Tissue Boundaries",
                        "exclusion_polygons": excl_polys,
                    },
                )
                ctx.legend_widget.add_ref_row(t_lyr, lname, "#FFFFFF", layer_type="shapes")
                if sample_name not in ctx.state.sample_layers_map:
                    ctx.state.sample_layers_map[sample_name] = []
                ctx.state.sample_layers_map[sample_name].append(t_lyr)

                if ctx.state.current_mask is not None and len(ctx.state.current_mask.shape) >= 2:
                    m_shape = (
                        int(ctx.state.current_mask.shape[-2]),
                        int(ctx.state.current_mask.shape[-1]),
                    )
                elif raw_image is not None and hasattr(raw_image, "shape") and len(raw_image.shape) >= 2:
                    m_shape = (int(raw_image.shape[-2]), int(raw_image.shape[-1]))
                else:
                    inf_h, inf_w = _infer_polygon_shape_hw(incl_polys, excl_polys)
                    m_shape = (inf_h + 16, inf_w + 16)

                def _calc_loaded_boundary_area(polys_list: List[np.ndarray], s_now: float) -> float:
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

                ctx.state.areas_map[sample_name] = _calc_loaded_boundary_area(
                    incl_polys, scale_val
                )

                @t_lyr.events.data.connect
                def _on_single_polygon_change(event):
                    if len(t_lyr.data) > 0:
                        cur_polys = [np.asarray(p, dtype=float) for p in t_lyr.data]
                        ctx.state.areas_map[sample_name] = _calc_loaded_boundary_area(
                            cur_polys, self._get_effective_scale()
                        )
            except Exception as exc:
                log_warn("IRIS-Viewer", "Boundary", f"Failed to load boundary for {sample_name}: {exc}")

        # Lazy-load saved pipeline masks for this sample if indexed or on disk
        self._load_saved_pipelines_for_sample(sample_name, img_path, mask_path, scale_val)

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

        reconcile_fn = getattr(ctx, "reconcile_annotation_coordinates", None)
        if callable(reconcile_fn) and getattr(ctx.state, "master_df", None) is not None:
            reconcile_fn()

        active_fn = getattr(ctx.state, "get_active_df", None)
        active_df = active_fn() if callable(active_fn) else None
        if active_df is None:
            for attr in ("master_df", "features_df", "current_mapped_df"):
                cand = getattr(ctx.state, attr, None)
                if cand is not None and not cand.empty:
                    active_df = cand
                    break

        if active_df is not None and hasattr(ctx, "multi_sample_svc"):
            ctx.multi_sample_svc.update_phenotypes_on_canvas()
        if hasattr(ctx, "expression_widget") and ctx.expression_widget is not None:
            cw = getattr(ctx, "control_widget", None)
            ref_col = cw.combo_ref.currentText() if cw and hasattr(cw, "combo_ref") else "cell_type"
            if ref_col == "(No Phenotype Column)" or not str(ref_col).strip():
                ref_col = "cell_type"
            ctx.expression_widget.set_data(
                df=active_df,
                markers=ctx.state.markers,
                celltype_col=ref_col,
                selected_samples=[sample_name],
            )
        refresh_oc = getattr(ctx, "refresh_outer_contours", None)
        if callable(refresh_oc):
            refresh_oc()

    # Mask Loading

    def on_load_existing_mask(self, filepath: str) -> None:
        """Public slot — load a mask chosen by the user via the file dialog."""
        ctx = self.ctx
        scale_val = self._get_effective_scale()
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

        def _add_labels(data: np.ndarray, name: str, opacity: float = 0.8, default_vis: bool = True):
            saved_m_cfg = self._lookup_persistent_layer_settings(
                name, case_insensitive=False
            )
            eff_opacity = (
                float(saved_m_cfg["opacity"])
                if "opacity" in saved_m_cfg
                else opacity
            )
            eff_vis = (
                bool(saved_m_cfg["visible"])
                if "visible" in saved_m_cfg
                else default_vis
            )
            eff_contour = int(saved_m_cfg.get("contour", 0) or 0)
            m_kwargs: Dict[str, Any] = {
                "name": name,
                "opacity": eff_opacity,
                "visible": eff_vis,
                "scale": (scale_val, scale_val),
                "metadata": {
                    "sample_name": sample_name,
                    "layer_type": "segmentation",
                    "base_name": name,
                    "segmentation_name": name,
                },
            }
            if "blending" in saved_m_cfg:
                m_kwargs["blending"] = str(saved_m_cfg["blending"])
            lbl_data, lbl_kwargs = _labels_layer_args(data, m_kwargs, multiscale_threshold=16384)
            layer = ctx.viewer.add_labels(lbl_data, **lbl_kwargs)
            try:
                layer.contour = eff_contour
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
            if has_ch0 and has_ch1:
                from iris_viewer.engine.segmentation.base import (
                    reconcile_nuclear_and_cytoplasm_masks,
                )

                nuc_r, cyto_r = reconcile_nuclear_and_cytoplasm_masks(mask_data[0], mask_data[1])
                mask_data[0] = nuc_r
                if cyto_r is not None:
                    mask_data[1] = cyto_r
            for ch in range(mask_data.shape[0]):
                if ch == 0:
                    lname = "Nuclear Segmentation"
                    opac = 0.8
                    def_vis = not (not has_ch0 and has_ch1)
                elif ch == 1:
                    lname = "Cytoplasm Segmentation"
                    opac = 0.5
                    def_vis = bool(has_ch1)
                else:
                    lname = f"Segmentation Ch{ch}"
                    opac = 0.5
                    def_vis = False
                _add_labels(mask_data[ch], lname, opacity=opac, default_vis=def_vis)
            ctx.state.segmentation_results["Loaded"] = {
                'nuclear': mask_data[0],
                'cytoplasm': mask_data[1] if mask_data.shape[0] > 1 else None,
            }
            primary = mask_data[1] if (not has_ch0 and has_ch1) else mask_data[0]
            ctx.state.current_mask = primary
            ctx.state.masks_map[sample_name] = primary
            if mask_data.shape[0] > 1:
                ctx.state.cytoplasm_mask = mask_data[1]
        else:
            _add_labels(mask_data, "Nuclear Segmentation", opacity=0.8)
            ctx.state.segmentation_results["Loaded"] = {
                'nuclear': mask_data, 'cytoplasm': None,
            }
            ctx.state.current_mask = mask_data
            ctx.state.masks_map[sample_name] = mask_data
        if not getattr(ctx.state, "active_segmentation_method", None):
            ctx.state.active_segmentation_method = "Loaded"
        refresh_oc = getattr(ctx, "refresh_outer_contours", None)
        if callable(refresh_oc):
            refresh_oc()
        if callable(getattr(ctx, "sync_segmentation_sources", None)):
            ctx.sync_segmentation_sources()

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
        seg_mask_companion = any(
            img_path.with_name(f"{sample_name}{sfx}").is_file()
            for sfx in ("_segmentation_mask.tiff", "_segmentation_mask.tif")
        )

        has_saved = (
            sample_name in saved_idx
            or (sample_dir is not None and sample_dir.is_dir())
            or default_sample_dir.is_dir()
            or seg_mask_companion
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

        def _same_cyto(other_cyto: Any, cyto_arr: Optional[np.ndarray]) -> bool:
            return cyto_arr is None or (
                other_cyto is not None
                and other_cyto.shape == cyto_arr.shape
                and np.array_equal(other_cyto, cyto_arr)
            )

        def _is_duplicate_saved_mask(
            nuc_arr: Optional[np.ndarray], cyto_arr: Optional[np.ndarray] = None
        ) -> bool:
            if "Loaded" in ctx.state.segmentation_results:
                cand_path = sample_entries.get("Saved Mask")
                if (
                    mask_resolved is not None
                    and cand_path is not None
                    and Path(cand_path).resolve() == mask_resolved
                ):
                    return True
                loaded_entry = ctx.state.segmentation_results["Loaded"]
                loaded_nuc = loaded_entry.get("nuclear")
                if (
                    nuc_arr is not None
                    and loaded_nuc is not None
                    and np.array_equal(loaded_nuc, nuc_arr)
                    and _same_cyto(loaded_entry.get("cytoplasm"), cyto_arr)
                ):
                    return True
            if nuc_arr is not None:
                for other_name, other_entry in loaded.items():
                    if other_name == "Saved Mask":
                        continue
                    other_nuc = other_entry.get("nuclear")
                    if (
                        other_nuc is not None
                        and np.array_equal(other_nuc, nuc_arr)
                        and _same_cyto(other_entry.get("cytoplasm"), cyto_arr)
                    ):
                        return True
                for other_name, other_entry in ctx.state.segmentation_results.items():
                    if other_name in ("Saved Mask", "Loaded"):
                        continue
                    other_nuc = other_entry.get("nuclear")
                    if (
                        other_nuc is not None
                        and np.array_equal(other_nuc, nuc_arr)
                        and _same_cyto(other_entry.get("cytoplasm"), cyto_arr)
                    ):
                        return True
            return False

        for p_name, p_masks in loaded.items():
            if p_name in ctx.state.segmentation_results:
                continue
            nuc = p_masks.get("nuclear")
            cyto = p_masks.get("cytoplasm")
            if p_name == "Saved Mask" and _is_duplicate_saved_mask(nuc, cyto):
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
                lbl_data, lbl_kwargs = _labels_layer_args(
                    arr,
                    {
                        "name": lname,
                        "opacity": opac,
                        "visible": False,
                        "scale": (scale_val, scale_val),
                        "metadata": meta,
                    },
                    multiscale_threshold=16384,
                )
                lyr = ctx.viewer.add_labels(lbl_data, **lbl_kwargs)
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
            refresh_oc = getattr(ctx, "refresh_outer_contours", None)
            if callable(refresh_oc):
                refresh_oc()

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
        raw_bdir = getattr(state, "session_bundle_dir", None)
        bundle_mask_root = (
            Path(raw_bdir) / "iris_masks"
            if raw_bdir is not None and (Path(raw_bdir) / "iris_masks").is_dir()
            else None
        )
        fallback_dir = img_path.parent if (mask_root is None and Path(image_dir) != img_path.parent) else None

        loaded_classes: List[Dict[str, Any]] = []
        ann_map = getattr(state, "artifact_annotations", None)
        loaded_anns: List[Dict[str, Any]] = []
        if isinstance(ann_map, dict) and not ann_map.get(sample_name):
            try:
                loaded_anns, ann_cls = load_region_annotations_for_sample(
                    image_dir, sample_name, mask_root=mask_root
                )
                if not loaded_anns and not ann_cls and bundle_mask_root is not None:
                    loaded_anns, ann_cls = load_region_annotations_for_sample(
                        image_dir, sample_name, mask_root=bundle_mask_root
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
                if loaded_ann_mask is None and bundle_mask_root is not None:
                    loaded_ann_mask, mask_cls = load_annotated_regions_mask_for_sample(
                        image_dir, sample_name, mask_root=bundle_mask_root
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
                if loaded_excl is None and bundle_mask_root is not None:
                    loaded_excl, loaded_cls = load_exclusion_mask_for_sample(
                        image_dir, sample_name, mask_root=bundle_mask_root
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
            lbl_ann_data, lbl_ann_kwargs = _labels_layer_args(
                ann_disp, ann_kwargs, multiscale_threshold=16384
            )
            ann_lyr = viewer.add_labels(lbl_ann_data, **lbl_ann_kwargs)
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
                lbl_excl_data, lbl_excl_kwargs = _labels_layer_args(
                    disp, excl_kwargs, multiscale_threshold=16384
                )
                excl_lyr = viewer.add_labels(lbl_excl_data, **lbl_excl_kwargs)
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

    def _apply_detected_pixel_size_um(self, pixel_size_um: Any) -> None:
        """Auto-apply finite positive TIFF/OME physical pixel size when uncalibrated."""
        ctx = self.ctx
        state = getattr(ctx, "state", None)
        if (
            state is None
            or bool(getattr(state, "scale_user_overridden", False))
            or (
                bool(getattr(state, "scale_calibrated", False))
                and not bool(getattr(state, "scale_placeholder_from_table", False))
            )
        ):
            return
        try:
            mpp = float(pixel_size_um)
        except (TypeError, ValueError):
            return
        if not np.isfinite(mpp) or mpp <= 0.0:
            return
        if hasattr(state, "scale_placeholder_from_table"):
            state.scale_placeholder_from_table = False
        if hasattr(state, "set_scale_calibration"):
            state.set_scale_calibration(mpp, True)
        else:
            state.scale_factor = mpp
            state.scale_calibrated = True
        cw = getattr(ctx, "control_widget", None)
        if cw is not None and hasattr(cw, "set_scale_calibration"):
            cw.set_scale_calibration(mpp, True, emit=True)
        else:
            self.update_scale(mpp)
        comp = getattr(ctx, "comparison_widget", None)
        if comp is not None and hasattr(comp, "set_scale_calibration"):
            comp.set_scale_calibration(mpp, True)
        reconcile_fn = getattr(ctx, "reconcile_annotation_coordinates", None)
        if callable(reconcile_fn):
            reconcile_fn()

    def update_scale(self, scale_val: float) -> None:
        """Apply a new physical scale (µm/px) and proportionally rescale translations."""
        ctx = self.ctx
        sb = resolve_napari_scale_bar(getattr(ctx, "viewer", None))
        if sb is not None:
            try:
                if hasattr(sb, "visible"):
                    sb.visible = False
                if hasattr(sb, "unit"):
                    sb.unit = None
            except AttributeError:
                pass

        try:
            target_scale = float(scale_val)
        except (TypeError, ValueError):
            target_scale = 1.0
        if not np.isfinite(target_scale) or target_scale <= 0.0:
            target_scale = 1.0

        snapshots: List[Tuple[Any, float, float, float, float]] = []
        for layer in ctx.viewer.layers:
            if not hasattr(layer, "scale"):
                continue
            cur_scale = getattr(layer, "scale", (1.0, 1.0))
            try:
                if np.ndim(cur_scale) >= 1 and len(cur_scale) >= 2:
                    old_sy = float(cur_scale[-2])
                    old_sx = float(cur_scale[-1])
                else:
                    old_sy = old_sx = float(cur_scale)
            except (TypeError, ValueError, IndexError):
                old_sy = old_sx = 1.0
            if not np.isfinite(old_sy) or old_sy <= 0.0:
                old_sy = 1.0
            if not np.isfinite(old_sx) or old_sx <= 0.0:
                old_sx = 1.0

            cur_tr = getattr(layer, "translate", (0.0, 0.0))
            try:
                if np.ndim(cur_tr) >= 1 and len(cur_tr) >= 2:
                    old_ty = float(cur_tr[-2])
                    old_tx = float(cur_tr[-1])
                else:
                    old_ty = old_tx = float(cur_tr)
            except (TypeError, ValueError, IndexError):
                old_ty = old_tx = 0.0
            if not np.isfinite(old_ty):
                old_ty = 0.0
            if not np.isfinite(old_tx):
                old_tx = 0.0
            snapshots.append((layer, old_sy, old_sx, old_ty, old_tx))

        for layer, old_sy, old_sx, old_ty, old_tx in snapshots:
            prev_sync = getattr(layer, "_iris_prop_syncing", False)
            layer._iris_prop_syncing = True
            try:
                layer.scale = (target_scale, target_scale)
                if hasattr(layer, "translate"):
                    new_ty = old_ty * (target_scale / old_sy)
                    new_tx = old_tx * (target_scale / old_sx)
                    layer.translate = (new_ty, new_tx)
            finally:
                layer._iris_prop_syncing = prev_sync
