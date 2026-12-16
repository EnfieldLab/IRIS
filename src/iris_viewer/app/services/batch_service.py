"""Sequential multi-sample batch processing service.

- Executes configured pipeline groups inside per-sample worker threads
- Exports masks/features CSV and computes >= 2 model disagreement reports
"""
from __future__ import annotations

import gc
import os
import threading
import types
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from napari.qt import thread_worker
from qtpy.QtWidgets import QMessageBox

from iris_common.logging import iris_log, log_error, log_warn
from iris_viewer.engine.artifact_qc import coerce_region_classes
from iris_viewer.engine.disagreement import compute_model_disagreement
from iris_viewer.engine.feature_extraction import extract_cell_features
from iris_viewer.engine.pipeline import (
    SegmentationSequence,
    _has_positive_labels,
    execute_group_sync,
    resolve_device_safe,
)
from iris_viewer.io.exporters import (
    export_disagreement_map,
    export_features_csv,
    export_segmentation_mask,
)
from iris_viewer.io.loaders import load_multichannel_tiff, probe_panel_metadata
from iris_viewer.io.mask_store import load_annotated_regions_mask_for_sample


def _save_companion_mask_safe(
    output_dir: Path,
    sample_name: str,
    nuclear_mask,
    cytoplasm_mask=None,
    mask_root: Optional[Path] = None,
    source_pipeline: Optional[str] = None,
) -> Optional[Path]:
    """Save ``<sample_name>_mask.tiff`` alongside the sample image via mask_store."""
    try:
        from iris_viewer.io.mask_store import save_companion_sample_mask

        return save_companion_sample_mask(
            output_dir,
            sample_name,
            nuclear_mask,
            cytoplasm_mask=cytoplasm_mask,
            mask_root=mask_root,
            source_pipeline=source_pipeline,
        )
    except ImportError:
        if nuclear_mask is None and cytoplasm_mask is None:
            return None
        out_path = Path(output_dir) / f"{sample_name}_mask.tiff"
        primary = nuclear_mask if _has_positive_labels(nuclear_mask) else cytoplasm_mask
        if primary is None:
            primary = nuclear_mask
        cyto_arg = cytoplasm_mask if (_has_positive_labels(nuclear_mask) and _has_positive_labels(cytoplasm_mask)) else None
        export_segmentation_mask(out_path, primary, cyto_arg)
        return out_path


def _resolve_writable_mask_root_safe(image_dir: Path, *, create: bool = True) -> Path:
    try:
        from iris_viewer.io.mask_store import resolve_writable_mask_root

        return resolve_writable_mask_root(image_dir, create=create)
    except ImportError:
        try:
            from iris_viewer.io.mask_store import get_default_mask_root

            return get_default_mask_root(image_dir)
        except ImportError:
            return Path(image_dir) / "iris_masks"


def _resolve_sidecar_write_path_safe(source_dir: Path, sidecar_name: str) -> Path:
    try:
        from iris_viewer.io.mask_store import resolve_sidecar_write_path

        return resolve_sidecar_write_path(source_dir, sidecar_name)
    except ImportError:
        return Path(source_dir) / sidecar_name


def _save_mask_to_store(
    image_dir: Path,
    sample_name: str,
    pipeline_name: str,
    nuclear_mask,
    cytoplasm_mask=None,
    mask_root: Optional[Path] = None,
) -> Optional[Path]:
    """Save a pipeline mask into a writable ``iris_masks/<sample_name>/`` root."""
    try:
        from iris_viewer.io.mask_store import save_pipeline_mask_for_sample
    except ImportError:
        return None
    resolved_root = (
        Path(mask_root)
        if mask_root is not None
        else _resolve_writable_mask_root_safe(image_dir, create=True)
    )
    return save_pipeline_mask_for_sample(
        resolved_root,
        sample_name,
        pipeline_name,
        nuclear_mask,
        cytoplasm_mask,
    )


def _get_default_mask_root_safe(image_dir: Path) -> Path:
    return _resolve_writable_mask_root_safe(image_dir, create=False)


def _load_exclusion_mask_safe(
    image_dir: Optional[Path],
    sample_name: str,
    mask_root: Optional[Path] = None,
):
    try:
        from iris_viewer.io.mask_store import load_exclusion_mask_for_sample

        return load_exclusion_mask_for_sample(image_dir, sample_name, mask_root=mask_root)
    except ImportError:
        return None, None


def _save_exclusion_mask_safe(
    mask_root: Path,
    sample_name: str,
    exclusion_mask,
    class_map=None,
) -> Optional[Path]:
    try:
        from iris_viewer.io.mask_store import save_exclusion_mask_for_sample

        return save_exclusion_mask_for_sample(
            mask_root, sample_name, exclusion_mask, class_map=class_map
        )
    except ImportError:
        return None


try:
    from iris_viewer.engine.segmentation.base import (
        resolve_segmentation_device as _BASE_RESOLVE_DEVICE,
    )
except (ImportError, AttributeError):
    _BASE_RESOLVE_DEVICE = None

resolve_segmentation_device = _BASE_RESOLVE_DEVICE


def _detect_device(preferred: Optional[str] = None) -> str:
    """Resolve segmentation compute device via ``resolve_segmentation_device`` with fallback."""
    if (
        resolve_segmentation_device is not _BASE_RESOLVE_DEVICE
        and callable(resolve_segmentation_device)
    ):
        return str(resolve_segmentation_device(preferred))
    return resolve_device_safe(preferred)


def _coerce_sequence(val: object) -> SegmentationSequence:
    """Convert a sequence or step list into a ``SegmentationSequence`` preserving fallback config."""
    if isinstance(val, SegmentationSequence):
        return val
    steps_list = list(val)  # type: ignore[arg-type]
    params_list = [
        st.params
        for st in reversed(steps_list)
        if isinstance(getattr(st, "params", None), dict)
    ]

    def _find_param(key: str, default: object = None) -> object:
        for p in params_list:
            if key in p:
                return p[key]
        return default

    auto_comp = _find_param("auto_complete_cytoplasm")
    fb_rad = _find_param("fallback_dilation_radius", 5)
    fb_mode = _find_param("fallback_dilation_mode", "distance")
    fb_mem = _find_param("fallback_membrane_channels")
    return SegmentationSequence(
        steps=steps_list,
        auto_complete_cytoplasm=bool(auto_comp) if auto_comp is not None else None,
        fallback_dilation_radius=int(fb_rad) if fb_rad is not None else 5,
        fallback_dilation_mode=str(fb_mode) if fb_mode is not None else "distance",
        fallback_membrane_channels=list(fb_mem) if fb_mem is not None else None,
    )


class BatchService:
    """Sequential multi-sample batch processor using configured pipeline groups."""

    def __init__(self, ctx: types.SimpleNamespace) -> None:
        self.ctx = ctx
        self._gpu_lock = threading.Lock()

    # Public API

    def run_batch_processing(self) -> None:
        """Entry point: validate state, snapshot pipeline config, start the queue."""
        ctx = self.ctx

        if not ctx.state.file_map:
            QMessageBox.warning(
                ctx.control_widget,
                "No Directory",
                "Load an image directory first.",
            )
            return

        groups = self._get_pipeline_groups()
        if not groups:
            QMessageBox.warning(
                ctx.control_widget,
                "No Pipeline Configured",
                "Configure at least one pipeline group with steps before running batch.\n\n"
                "Go to the Segmentation tab and add groups/steps.",
            )
            return

        sample_names = sorted(ctx.state.file_map.keys())
        ctx.state.batch_queue = sample_names.copy()
        ctx.state.batch_results.clear()

        n = len(sample_names)
        iris_log("IRIS-Viewer", "Batch", f"Starting batch processing across {n} sample(s)...")
        ctx.control_widget.btn_batch.setText(f"Processing 0/{n}...")
        ctx.control_widget.btn_batch.setEnabled(False)

        self._batch_process_next(groups)

    # Internal Queue Loop

    def _batch_process_next(self, groups: dict) -> None:
        """Pop the next sample and start its worker; call _on_batch_complete when done."""
        ctx = self.ctx

        if not ctx.state.batch_queue:
            self._on_batch_complete()
            return

        sample_name = ctx.state.batch_queue.pop(0)
        img_path = ctx.state.file_map[sample_name]

        # Snapshot all UI configuration on main thread BEFORE entering worker
        scale_calibrated: bool = bool(getattr(ctx.state, "scale_calibrated", False))
        scale_val: float = (
            float(ctx.control_widget.spin_scale.value())
            if scale_calibrated and getattr(ctx, "control_widget", None) is not None
            else (
                float(getattr(ctx.state, "scale_factor", 1.0) or 1.0)
                if scale_calibrated
                else 1.0
            )
        )
        ann_map = getattr(ctx.state, "annotated_region_masks", None)
        snap_ann = ann_map.get(sample_name) if isinstance(ann_map, dict) else None
        snapshot_annotated_region_mask = (
            np.asarray(snap_ann) if snap_ann is not None else None
        )
        try:
            snap_region_classes = coerce_region_classes(
                getattr(ctx.state, "region_classes", None)
            )
            snapshot_region_id_to_name: Optional[Dict[int, str]] = (
                {
                    int(spec.class_id): str(spec.name)
                    for spec in snap_region_classes
                    if int(spec.class_id) > 0
                }
                or None
            )
        except Exception as exc:
            log_warn(
                "IRIS-Viewer",
                "Batch",
                f"Failed to resolve region classes for '{sample_name}': {exc}",
            )
            snapshot_region_id_to_name = None
        markers: list = list(ctx.state.markers)
        preferred = (
            getattr(ctx.state, "compute_device", None)
            or os.environ.get("IRIS_COMPUTE_DEVICE", "auto")
        )
        device: str = _detect_device(preferred)
        backends: dict = dict(ctx.pipeline_service.backends)

        group_sequences: dict = {
            name: _coerce_sequence(val)
            for name, val in groups.items()
        }

        dp = getattr(ctx, "disagreement_panel", None)
        threshold: float = dp.get_threshold() if dp is not None else 0.65
        compare_mode: str = (
            dp.combo_compare.currentText()
            if dp is not None and hasattr(dp, "combo_compare")
            else "Nuclear Masks"
        )
        preferred_method: Optional[str] = getattr(ctx.state, "active_segmentation_method", None)
        if not preferred_method and dp is not None and hasattr(dp, "get_active_method"):
            preferred_method = dp.get_active_method() or None
        selected_qc_methods: Optional[List[str]] = None
        if dp is not None and hasattr(dp, "get_selected_methods") and getattr(dp, "_methods", []):
            sel = dp.get_selected_methods()
            if sel:
                selected_qc_methods = sel

        fp = getattr(ctx, "feature_panel", None)
        compartments: Optional[List[str]] = (
            fp.get_selected_compartments()
            if fp is not None and hasattr(fp, "get_selected_compartments")
            else None
        )
        selected_morphology: Optional[List[str]] = (
            [k for k, chk in fp.morph_checkboxes.items() if chk.isChecked()]
            if fp is not None and hasattr(fp, "morph_checkboxes")
            else None
        )
        selected_intensity: Optional[List[str]] = (
            [k for k, chk in fp.intensity_checkboxes.items() if chk.isChecked()]
            if fp is not None and hasattr(fp, "intensity_checkboxes")
            else None
        )

        apply_artifact_exclusion: bool = bool(
            getattr(ctx.state, "apply_artifact_exclusion", True)
        )
        excl_map = getattr(ctx.state, "exclusion_masks", None)
        snap_excl = excl_map.get(sample_name) if isinstance(excl_map, dict) else None
        snapshot_exclusion_mask = np.asarray(snap_excl) if snap_excl is not None else None
        artifact_classifier = getattr(ctx.state, "artifact_classifier", None)
        image_dir = getattr(ctx.state, "image_dir", None)
        saved_masks_dir = getattr(ctx.state, "saved_masks_dir", None)
        ap = getattr(ctx, "artifact_qc_panel", None)
        if ap is None and getattr(ctx, "segmentation_panel", None) is not None:
            ap = getattr(ctx.segmentation_panel, "artifact_qc_panel", None)
        pred_cfg = (
            ap.get_prediction_config()
            if ap is not None and hasattr(ap, "get_prediction_config")
            else {}
        )
        prob_threshold = float(pred_cfg.get("prob_threshold", 0.55))
        qc_min_area = 200
        min_area_px = int(pred_cfg.get("min_area_px", qc_min_area))

        ps_lock = getattr(getattr(ctx, "pipeline_service", None), "_gpu_lock", None)
        gpu_lock = ps_lock if ps_lock is not None else self._gpu_lock

        @thread_worker
        def _process_sample():
            raw_image = None
            excl_mask = None
            batch_seg: Dict[str, Dict[str, Optional[object]]] = {}
            saved_paths: Dict[str, str] = {}
            try:
                raw_image, _ = load_multichannel_tiff(img_path)

                if apply_artifact_exclusion:
                    if snapshot_exclusion_mask is not None:
                        excl_mask = snapshot_exclusion_mask
                    else:
                        loaded_excl, _loaded_cls = _load_exclusion_mask_safe(
                            image_dir or img_path.parent,
                            sample_name,
                            mask_root=saved_masks_dir,
                        )
                        if loaded_excl is not None:
                            excl_mask = loaded_excl
                        elif artifact_classifier is not None:
                            from iris_viewer.engine.artifact_qc import predict_artifact_regions

                            meta_probe = probe_panel_metadata(img_path)
                            probed_names = meta_probe.get("channel_names")
                            if not probed_names and (
                                getattr(raw_image, "ndim", 0) == 3
                                and len(markers) == int(raw_image.shape[0])
                            ):
                                probed_names = markers
                            pred_res = predict_artifact_regions(
                                raw_image,
                                artifact_classifier,
                                prob_threshold=prob_threshold,
                                min_area_px=min_area_px,
                                channel_names=probed_names,
                            )
                            excl_mask = pred_res.exclusion_mask
                            mask_root = (
                                Path(saved_masks_dir)
                                if saved_masks_dir is not None
                                else _resolve_writable_mask_root_safe(
                                    image_dir or img_path.parent, create=True
                                )
                            )
                            _save_exclusion_mask_safe(
                                mask_root,
                                sample_name,
                                pred_res.exclusion_mask,
                                pred_res.class_map,
                            )

                sample_mask_root = (
                    Path(saved_masks_dir)
                    if saved_masks_dir is not None
                    else _resolve_writable_mask_root_safe(img_path.parent, create=True)
                )
                for grp_name, sequence in group_sequences.items():
                    result = execute_group_sync(
                        group_name=grp_name,
                        sequence=sequence,
                        image=raw_image,
                        backends=backends,
                        device=device,
                        gpu_lock=gpu_lock,
                        exclusion_mask=excl_mask,
                    )
                    nuc_g = result.get("nuclear")
                    cyto_g = result.get("cytoplasm")
                    if nuc_g is not None or cyto_g is not None:
                        batch_seg[grp_name] = result
                        saved_p = _save_mask_to_store(
                            img_path.parent,
                            sample_name,
                            grp_name,
                            nuc_g,
                            cyto_g,
                            mask_root=sample_mask_root,
                        )
                        if saved_p is not None:
                            saved_paths[grp_name] = str(saved_p)

                if not batch_seg:
                    return sample_name, None

                active_name = (
                    preferred_method
                    if preferred_method and preferred_method in batch_seg
                    else next(iter(batch_seg))
                )
                active_res = batch_seg[active_name]
                nuc = active_res.get("nuclear")
                cyto = active_res.get("cytoplasm")
                has_nuc = _has_positive_labels(nuc)
                has_cyto = _has_positive_labels(cyto)
                primary_mask = nuc if has_nuc else cyto
                cyto_arg = cyto if (has_nuc and has_cyto) else None

                ann_mask = snapshot_annotated_region_mask
                local_region_id_to_name = snapshot_region_id_to_name
                if ann_mask is None:
                    try:
                        loaded_ann, loaded_ann_cls = load_annotated_regions_mask_for_sample(
                            image_dir or img_path.parent,
                            sample_name,
                            mask_root=saved_masks_dir,
                        )
                        if loaded_ann is not None:
                            ann_mask = loaded_ann
                        if loaded_ann_cls and not local_region_id_to_name:
                            parsed_id_map: Dict[int, str] = {}
                            for rc in loaded_ann_cls:
                                if isinstance(rc, dict):
                                    raw_cid = rc.get("class_id", rc.get("id"))
                                    raw_name = rc.get("name")
                                else:
                                    raw_cid = getattr(
                                        rc, "class_id", getattr(rc, "id", None)
                                    )
                                    raw_name = getattr(rc, "name", None)
                                if (
                                    raw_cid is not None
                                    and raw_name
                                    and int(raw_cid) > 0
                                ):
                                    parsed_id_map[int(raw_cid)] = str(raw_name)
                            local_region_id_to_name = parsed_id_map or None
                    except Exception as exc:
                        log_warn(
                            "IRIS-Viewer",
                            "Batch",
                            f"Failed to load annotated regions mask for '{sample_name}': {exc}",
                        )

                features_df = extract_cell_features(
                    mask=primary_mask,
                    raw_image=raw_image,
                    markers=markers,
                    scale_factor=scale_val,
                    calibrated=scale_calibrated,
                    selected_morphology=selected_morphology,
                    selected_intensity=selected_intensity,
                    cytoplasm_mask=cyto_arg,
                    compartments=compartments,
                    annotated_region_mask=ann_mask,
                    region_id_to_name=local_region_id_to_name,
                )

                out_dir = img_path.parent
                companion_mask_root = (
                    Path(saved_masks_dir)
                    if saved_masks_dir is not None
                    else _resolve_writable_mask_root_safe(out_dir, create=True)
                )
                _save_companion_mask_safe(
                    out_dir,
                    sample_name,
                    primary_mask,
                    cyto_arg,
                    mask_root=companion_mask_root,
                    source_pipeline=active_name,
                )
                features_out_path = _resolve_sidecar_write_path_safe(
                    out_dir, f"{sample_name}_features.csv"
                )
                export_features_csv(
                    features_out_path,
                    features_df,
                    sample_name,
                )

                total_cells = int(len(features_df))
                methods_used = list(batch_seg.keys())

                if len(batch_seg) >= 2:
                    # Filter segmentation dicts per compare_mode so missing compartments don't crash
                    filtered_seg: Dict[str, Dict[str, Optional[object]]] = {}
                    for m_name, res in batch_seg.items():
                        if compare_mode == "Nuclear Masks" and res.get("nuclear") is not None:
                            filtered_seg[m_name] = {"nuclear": res["nuclear"], "cytoplasm": None}
                        elif compare_mode == "Cytoplasm Masks" and res.get("cytoplasm") is not None:
                            filtered_seg[m_name] = {"nuclear": None, "cytoplasm": res["cytoplasm"]}
                        elif compare_mode == "Both":
                            filtered_seg[m_name] = res

                    if len(filtered_seg) >= 2:
                        ref = active_name if active_name in filtered_seg else None
                        report = compute_model_disagreement(
                            filtered_seg,
                            compare_mode=compare_mode,
                            reference_method=ref,
                            iou_threshold=threshold,
                            selected_methods=selected_qc_methods,
                        )
                        disagree_out_path = _resolve_sidecar_write_path_safe(
                            out_dir, f"{sample_name}_disagreement_map.tiff"
                        )
                        export_disagreement_map(
                            disagree_out_path,
                            report.disagreement_heatmap,
                        )
                        n_split = int(report.category_counts.get("Split", 0))
                        n_merge = int(report.category_counts.get("Merge", 0))
                        n_shift = int(report.category_counts.get("Boundary Shift", 0))
                        n_excl = int(report.category_counts.get("Model-Exclusive", 0))
                        return sample_name, {
                            "active_method": active_name,
                            "total_cells": total_cells,
                            "agreed_cells": int(report.agreed_cells),
                            "flagged_regions": int(report.flagged_regions),
                            "mean_iou": float(report.mean_iou),
                            "split_count": n_split,
                            "merge_count": n_merge,
                            "boundary_shift_count": n_shift,
                            "model_exclusive_count": n_excl,
                            "high_conf": int(report.agreed_cells),
                            "med_conf": n_shift,
                            "low_conf": n_split + n_merge + n_excl,
                            "mean_confidence": float(report.mean_iou),
                            "methods": methods_used,
                            "saved_paths": saved_paths,
                        }

                return sample_name, {
                    "active_method": active_name,
                    "total_cells": total_cells,
                    "agreed_cells": total_cells,
                    "flagged_regions": 0,
                    "mean_iou": 1.0,
                    "split_count": 0,
                    "merge_count": 0,
                    "boundary_shift_count": 0,
                    "model_exclusive_count": 0,
                    "high_conf": total_cells,
                    "med_conf": 0,
                    "low_conf": 0,
                    "mean_confidence": 1.0,
                    "methods": methods_used,
                    "saved_paths": saved_paths,
                }
            finally:
                raw_image = None
                batch_seg.clear()
                gc.collect()

        worker = _process_sample()
        worker.returned.connect(lambda res: self._on_sample_done(res, groups))
        if hasattr(ctx, "track_worker") and callable(ctx.track_worker):
            ctx.track_worker(
                worker,
                on_error=lambda exc: self._on_sample_error(sample_name, exc, groups),
                error_title="Batch Error",
                error_prefix=f"Processing sample '{sample_name}' failed",
            )
        else:
            worker.errored.connect(lambda exc: self._on_sample_error(sample_name, exc, groups))
            if hasattr(ctx, "active_workers"):
                ctx.active_workers.append(worker)
        worker.start()

    def _on_sample_error(self, sample_name: str, exc: Exception, groups: dict) -> None:
        """Handle error for a single sample so the remaining batch queue does not freeze."""
        ctx = self.ctx
        log_error("IRIS-Viewer", "Batch", f"Sample '{sample_name}' failed: {exc}")
        ctx.state.batch_results[sample_name] = {
            "active_method": "",
            "total_cells": 0,
            "agreed_cells": 0,
            "flagged_regions": 0,
            "mean_iou": 0.0,
            "split_count": 0,
            "merge_count": 0,
            "boundary_shift_count": 0,
            "model_exclusive_count": 0,
            "high_conf": 0,
            "med_conf": 0,
            "low_conf": 0,
            "mean_confidence": 0.0,
            "methods": [],
            "error": str(exc),
        }

        done = len(ctx.state.batch_results)
        total = done + len(ctx.state.batch_queue)
        ctx.control_widget.btn_batch.setText(f"Processing {done}/{total}...")

        self._batch_process_next(groups)

    def _on_sample_done(self, result: tuple, groups: dict) -> None:
        ctx = self.ctx
        sample_name, stats = result

        saved_paths = {}
        if isinstance(stats, dict) and "saved_paths" in stats:
            saved_paths = stats.pop("saved_paths") or {}

        if saved_paths:
            idx_map = getattr(ctx.state, "saved_mask_index", None)
            if isinstance(idx_map, dict):
                entry = idx_map.setdefault(sample_name, {})
                for grp_name, p_str in saved_paths.items():
                    entry[grp_name] = Path(p_str)
            if getattr(ctx.state, "saved_masks_dir", None) is None and ctx.state.image_dir:
                ctx.state.saved_masks_dir = _get_default_mask_root_safe(ctx.state.image_dir)

        ctx.state.batch_results[sample_name] = stats or {
            "active_method": "",
            "total_cells": 0,
            "agreed_cells": 0,
            "flagged_regions": 0,
            "mean_iou": 0.0,
            "split_count": 0,
            "merge_count": 0,
            "boundary_shift_count": 0,
            "model_exclusive_count": 0,
            "high_conf": 0,
            "med_conf": 0,
            "low_conf": 0,
            "mean_confidence": 0.0,
            "methods": [],
        }

        done = len(ctx.state.batch_results)
        total = done + len(ctx.state.batch_queue)
        n_cells = int(stats.get("total_cells", 0)) if stats else 0
        iris_log(
            "IRIS-Viewer",
            "Batch",
            f"[{done}/{total}] '{sample_name}' complete ({n_cells:,} cells).",
        )
        ctx.control_widget.btn_batch.setText(f"Processing {done}/{total}...")
        gc.collect()

        self._batch_process_next(groups)

    def _on_batch_complete(self) -> None:
        ctx = self.ctx
        ctx.control_widget.btn_batch.setText("Batch Process All Samples")
        ctx.control_widget.btn_batch.setEnabled(True)

        summary_path: Optional[Path] = None
        if ctx.state.batch_results and ctx.state.image_dir:
            summary_path = _resolve_sidecar_write_path_safe(
                Path(ctx.state.image_dir), "batch_summary.csv"
            )
            summary_path.parent.mkdir(parents=True, exist_ok=True)
            rows = []
            for sample_name, res in ctx.state.batch_results.items():
                res_d = res if isinstance(res, dict) else {}
                err_txt = str(res_d.get("error", "") or "")
                total_cells = int(res_d.get("total_cells", 0) or 0)
                status = (
                    "Error"
                    if err_txt
                    else ("OK" if total_cells > 0 else "Empty")
                )
                agreed_cells = int(res_d.get("agreed_cells", res_d.get("high_conf", 0)) or 0)
                flagged_regions = int(
                    res_d.get("flagged_regions", res_d.get("low_conf", 0)) or 0
                )
                mean_iou = float(
                    res_d.get("mean_iou", res_d.get("mean_confidence", 0.0)) or 0.0
                )
                rows.append(
                    {
                        "Sample": sample_name,
                        "Status": status,
                        "Error": err_txt,
                        "Active_Method": res_d.get("active_method", ""),
                        "Total_Cells": total_cells,
                        "Agreed_Cells": agreed_cells,
                        "Flagged_Regions": flagged_regions,
                        "Mean_IoU": mean_iou,
                        "Split_Count": int(res_d.get("split_count", 0) or 0),
                        "Merge_Count": int(res_d.get("merge_count", 0) or 0),
                        "Boundary_Shift_Count": int(
                            res_d.get("boundary_shift_count", 0) or 0
                        ),
                        "Model_Exclusive_Count": int(
                            res_d.get("model_exclusive_count", 0) or 0
                        ),
                        "High_Confidence_Cells": int(res_d.get("high_conf", agreed_cells) or 0),
                        "Medium_Confidence_Cells": int(res_d.get("med_conf", 0) or 0),
                        "Low_Confidence_Cells": int(res_d.get("low_conf", flagged_regions) or 0),
                        "Mean_Confidence": float(res_d.get("mean_confidence", mean_iou) or 0.0),
                        "Methods_Used": ", ".join(res_d.get("methods", []) or []),
                    }
                )
            tmp_summary = summary_path.with_name(
                f".{summary_path.name}.{os.getpid()}.{threading.get_ident()}.tmp"
            )
            try:
                pd.DataFrame(rows).to_csv(str(tmp_summary), index=False, encoding="utf-8")
                os.replace(tmp_summary, summary_path)
            except Exception:
                if tmp_summary.exists():
                    try:
                        tmp_summary.unlink()
                    except OSError:
                        pass
                raise

        n_samples = len(ctx.state.batch_results)
        n_success = sum(
            1
            for s in ctx.state.batch_results.values()
            if s and int(s.get("total_cells", 0) or 0) > 0 and not s.get("error")
        )
        iris_log(
            "IRIS-Viewer",
            "Batch",
            f"Batch complete: {n_success}/{n_samples} sample(s) succeeded.",
        )

        QMessageBox.information(
            ctx.control_widget,
            "Batch Complete",
            f"Processed {n_samples} samples ({n_success} successful).\n"
            "Results saved to writable workspace/image folder."
            + (f"\nSummary: {summary_path}" if summary_path is not None else ""),
        )

    # Helpers

    def _get_pipeline_groups(self) -> dict:
        """Read the current tab-based pipeline configuration from the UI."""
        ctx = self.ctx
        panel = ctx.segmentation_panel
        tw = (
            panel.pipeline_builder.tab_widget
            if hasattr(panel, "pipeline_builder")
            else panel.tab_widget
        )
        groups: dict = {}
        for i in range(tw.count()):
            name = tw.tabText(i)
            widget = tw.widget(i)
            if widget is None:
                continue
            if hasattr(widget, "get_sequence") and callable(widget.get_sequence):
                seq = widget.get_sequence()
                if getattr(seq, "steps", None):
                    groups[name] = seq
            else:
                steps = widget.get_steps()
                if steps:
                    groups[name] = steps
        return groups
