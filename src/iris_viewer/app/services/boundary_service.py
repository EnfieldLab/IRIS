"""
IRIS Common Boundary Service
============================
Orchestrates tissue boundary auto-segmentation, manual vertex adjustment,
polygon visualization in napari, and sidecar JSON persistence.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Optional, Sequence

import numpy as np
import pandas as pd
from qtpy.QtWidgets import QMessageBox

from iris_common.logging import iris_log, log_error
from iris_viewer.engine.geometry import (
    compute_tissue_boundary_mask,
    compute_viable_tissue_area,
    recompute_area_from_vertices,
)


class BoundaryService:
    """Service handling tissue boundary segmentation and persistence."""

    def __init__(self, ctx: Any) -> None:
        self.ctx = ctx

    def _is_scale_calibrated(self) -> bool:
        """Resolve whether physical µm/px scale calibration is active."""
        ctx = getattr(self, "ctx", None)
        state = getattr(ctx, "state", None) if ctx is not None else None
        if state is not None and isinstance(getattr(state, "scale_calibrated", None), bool):
            return bool(state.scale_calibrated)
        cw = getattr(ctx, "control_widget", None) if ctx is not None else None
        if cw is not None and hasattr(cw, "is_scale_calibrated") and callable(
            cw.is_scale_calibrated
        ):
            try:
                res = cw.is_scale_calibrated()
                if isinstance(res, bool):
                    return res
            except Exception:
                pass
        return False

    def _resolve_scale_val(self) -> float:
        """Resolve active scale factor from control widget or state."""
        ctx = getattr(self, "ctx", None)
        cw = getattr(ctx, "control_widget", None) if ctx is not None else None
        if cw is not None and hasattr(cw, "spin_scale"):
            try:
                val = float(cw.spin_scale.value())
                if val > 0:
                    return val
            except Exception:
                pass
        state = getattr(ctx, "state", None) if ctx is not None else None
        if state is not None and hasattr(state, "scale_factor"):
            try:
                val = float(state.scale_factor)
                if val > 0:
                    return val
            except Exception:
                pass
        return 1.0

    def auto_segment_boundary(self) -> None:
        """Computes convex-hull tissue boundaries across all active samples."""
        ctx = self.ctx
        df = ctx.state.current_mapped_df
        if df is None or df.empty:
            if ctx.state.master_df is not None and not ctx.state.master_df.empty:
                df = ctx.state.master_df
            elif hasattr(ctx.state, "features_df") and ctx.state.features_df is not None and not ctx.state.features_df.empty:
                df = ctx.state.features_df
            else:
                QMessageBox.warning(
                    ctx.control_widget,
                    "No Sample Loaded",
                    "Load image data and annotations before computing tissue boundaries.",
                )
                return

        scale_val = self._resolve_scale_val()
        is_cal = self._is_scale_calibrated()
        samples = list(ctx.state.sample_layers_map.keys())
        if not samples and ctx.state.current_sample_name:
            samples = [ctx.state.current_sample_name]

        if not samples:
            QMessageBox.warning(
                ctx.control_widget,
                "No Sample Active",
                "Please load at least one sample onto the canvas.",
            )
            return

        segmented_count = 0
        for sample_name in samples:
            sub_df = pd.DataFrame()
            if hasattr(ctx.state, "resolved_dfs") and sample_name in ctx.state.resolved_dfs:
                sub_df = ctx.state.resolved_dfs[sample_name]
            elif df is not None and not df.empty:
                if 'Image' in df.columns:
                    sub_df = df[df['Image'] == sample_name]
                else:
                    sub_df = df

            mask = ctx.state.masks_map.get(sample_name)
            if mask is None:
                mask = ctx.state.current_mask
            if mask is None or sub_df.empty:
                continue

            try:
                m_shape = (mask.shape[-2], mask.shape[-1]) if mask.ndim >= 2 else mask.shape
                hull_vertices, _, area_val, area_text = compute_tissue_boundary_mask(
                    sub_df, m_shape, scale_val, calibrated=is_cal
                )
                excl_mask = self._resolve_exclusion_mask(sample_name)
                if excl_mask is not None:
                    area_val, area_text, _excl_area = compute_viable_tissue_area(
                        hull_vertices, m_shape, excl_mask, scale_val, calibrated=is_cal
                    )
                ctx.state.areas_map[sample_name] = float(area_val)

                layer_name = f"Boundary - {sample_name}"
                bounds_layer = next(
                    (l for l in ctx.viewer.layers if l.name == f"Bounds - {sample_name}"), None
                )

                if layer_name in ctx.viewer.layers:
                    t_layer = ctx.viewer.layers[layer_name]
                    t_layer.data = [hull_vertices]
                    t_layer.scale = (scale_val, scale_val)
                    if isinstance(getattr(t_layer, "metadata", None), dict):
                        t_layer.metadata.setdefault("sample_name", sample_name)
                        t_layer.metadata.setdefault("layer_type", "tissue_boundary")
                        t_layer.metadata["base_name"] = "Tissue Boundaries"
                    if bounds_layer:
                        t_layer.translate = bounds_layer.translate
                else:
                    t_layer = ctx.viewer.add_shapes(
                        [hull_vertices],
                        shape_type='polygon',
                        name=layer_name,
                        edge_width=2,
                        edge_color='white',
                        face_color='white',
                        opacity=0.5,
                        scale=(scale_val, scale_val),
                        metadata={
                            "sample_name": sample_name,
                            "layer_type": "tissue_boundary",
                            "base_name": "Tissue Boundaries",
                        },
                    )
                    if bounds_layer:
                        t_layer.translate = bounds_layer.translate

                    ctx.legend_widget.add_ref_row(
                        t_layer, layer_name, "#FFFFFF", layer_type='shapes'
                    )
                    ms_svc = getattr(ctx, "multi_sample_svc", None)
                    if (
                        ms_svc is not None
                        and callable(getattr(ms_svc, "_register_layer", None))
                        and (
                            len(samples) > 1
                            or bool(getattr(ctx.state, "multi_sample_images", None))
                        )
                    ):
                        ms_svc._register_layer(t_layer, "Tissue Boundaries")
                        t_layer.visible = True
                        if hasattr(ctx.state, "persistent_settings"):
                            ctx.state.persistent_settings.setdefault(
                                "Tissue Boundaries", {}
                            )["visible"] = True

                    # Dynamic recomputation on vertex edit
                    self._bind_boundary_change_event(t_layer, sample_name, m_shape)

                if sample_name in ctx.state.sample_layers_map:
                    if t_layer not in ctx.state.sample_layers_map[sample_name]:
                        ctx.state.sample_layers_map[sample_name].append(t_layer)

                segmented_count += 1
            except Exception as exc:
                log_error("IRIS-Viewer", "Boundary", f"Computation error for {sample_name}: {exc}")

        if segmented_count > 0:
            iris_log(
                "IRIS-Viewer",
                "Boundary",
                f"Auto-segmented tissue boundary for {segmented_count} sample(s).",
            )
        else:
            QMessageBox.warning(
                ctx.control_widget,
                "Boundary Generation Incomplete",
                "Unable to generate boundary. Verify cell coordinates and mask availability.",
            )

    def _resolve_exclusion_mask(self, sample_name: str) -> Optional[np.ndarray]:
        """Resolve per-sample artifact exclusion mask when exclusion is enabled."""
        ctx = self.ctx
        if not bool(getattr(ctx.state, "apply_artifact_exclusion", True)):
            return None
        excl_masks = getattr(ctx.state, "exclusion_masks", None)
        if isinstance(excl_masks, dict) and sample_name in excl_masks:
            arr = excl_masks[sample_name]
            if arr is not None:
                return arr

        image_dir = getattr(ctx.state, "image_dir", None)
        if image_dir is None and getattr(ctx.state, "file_map", None):
            fp = ctx.state.file_map.get(sample_name)
            if fp is not None:
                image_dir = Path(fp).parent
        mask_root = getattr(ctx.state, "saved_masks_dir", None)
        if image_dir is not None or mask_root is not None:
            try:
                from iris_viewer.io.mask_store import load_exclusion_mask_for_sample

                excl_arr, _cls_arr = load_exclusion_mask_for_sample(
                    image_dir, sample_name, mask_root=mask_root
                )
                if excl_arr is not None:
                    return excl_arr
            except Exception:
                pass
        return None

    def _resolve_sample_shape(self, sample_name: str) -> Optional[tuple]:
        """Infer 2D (H, W) shape for *sample_name* from masks or loaded images."""
        ctx = self.ctx
        candidates = [
            getattr(ctx.state, "masks_map", {}).get(sample_name),
            (
                getattr(ctx.state, "current_mask", None)
                if sample_name == getattr(ctx.state, "current_sample_name", None)
                else None
            ),
            getattr(ctx.state, "exclusion_masks", {}).get(sample_name),
            getattr(ctx.state, "multi_sample_images", {}).get(sample_name),
            (
                getattr(ctx.state, "raw_image", None)
                if sample_name == getattr(ctx.state, "current_sample_name", None)
                else None
            ),
        ]
        for arr in candidates:
            if arr is not None and hasattr(arr, "shape") and len(arr.shape) >= 2:
                return (int(arr.shape[-2]), int(arr.shape[-1]))
        return None

    def _compute_sample_area(
        self,
        sample_name: str,
        vertices: np.ndarray,
        mask_shape: tuple,
        scale_val: float,
    ) -> float:
        """Compute tissue area (viable area when exclusion mask is active)."""
        verts = np.asarray(vertices, dtype=float)
        is_cal = self._is_scale_calibrated()
        excl_mask = self._resolve_exclusion_mask(sample_name)
        if excl_mask is not None:
            area_val, _area_text, _excl_area = compute_viable_tissue_area(
                verts, mask_shape, excl_mask, scale_val, calibrated=is_cal
            )
            return float(area_val)
        area_val, _ = recompute_area_from_vertices(
            verts, mask_shape, scale_val, calibrated=is_cal
        )
        return float(area_val)

    def recompute_sample_viable_areas(
        self, sample_names: Optional[Sequence[str]] = None
    ) -> Dict[str, float]:
        """Refresh ``state.areas_map`` for samples with existing boundary polygons."""
        ctx = self.ctx
        if sample_names is not None:
            targets = [str(s) for s in sample_names if str(s).strip()]
        else:
            seen: set[str] = set()
            targets = []
            for src in (
                list(getattr(ctx.state, "areas_map", {}).keys()),
                list(getattr(ctx.state, "sample_layers_map", {}).keys()),
            ):
                for s in src:
                    if s and s not in seen:
                        seen.add(s)
                        targets.append(s)
            viewer = getattr(ctx, "viewer", None)
            if viewer is not None:
                for lyr in getattr(viewer, "layers", []):
                    lname = str(getattr(lyr, "name", "") or "").strip()
                    if lname.startswith("Boundary - "):
                        s = lname[len("Boundary - "):].strip()
                        if s and s not in seen:
                            seen.add(s)
                            targets.append(s)

        scale_val = self._resolve_scale_val()
        updated: Dict[str, float] = {}
        for sample_name in targets:
            sl_layers = getattr(ctx.state, "sample_layers_map", {}).get(sample_name, [])
            boundary_layer = next(
                (lyr for lyr in sl_layers if getattr(lyr, "name", "") == f"Boundary - {sample_name}"),
                None,
            )
            if boundary_layer is None and getattr(ctx, "viewer", None) is not None:
                boundary_layer = next(
                    (
                        lyr
                        for lyr in ctx.viewer.layers
                        if getattr(lyr, "name", "") == f"Boundary - {sample_name}"
                    ),
                    None,
                )
            if boundary_layer is None or not getattr(boundary_layer, "data", None):
                continue

            m_shape = self._resolve_sample_shape(sample_name)
            if m_shape is None:
                continue

            new_area = self._compute_sample_area(
                sample_name,
                np.asarray(boundary_layer.data[0], dtype=float),
                m_shape,
                scale_val,
            )
            ctx.state.areas_map[sample_name] = new_area
            updated[sample_name] = new_area

        if updated:
            iris_log(
                "IRIS-Viewer",
                "Boundary",
                f"Recomputed viable tissue area for {len(updated)} sample(s).",
            )
        return updated

    def _bind_boundary_change_event(self, t_layer, sample_name: str, mask_shape: tuple) -> None:
        """Connects a callback to update areas_map when the polygon is edited in napari."""

        @t_layer.events.data.connect
        def _on_polygon_data_change(event):
            if len(t_layer.data) > 0:
                vertices = t_layer.data[0]
                scale_val = self._resolve_scale_val()
                ctx = self.ctx
                ctx.state.areas_map[sample_name] = self._compute_sample_area(
                    sample_name, vertices, mask_shape, scale_val
                )

    def save_sample_boundaries(self) -> None:
        """Serializes tissue boundary polygon vertices to {sample_name}_boundary.json."""
        ctx = self.ctx
        target_dir = ctx.state.image_dir
        if not target_dir and ctx.state.file_map:
            first_path = next(iter(ctx.state.file_map.values()), None)
            if first_path:
                target_dir = first_path.parent

        if not target_dir:
            QMessageBox.warning(
                ctx.control_widget,
                "No Directory",
                "No image directory is currently loaded.",
            )
            return

        target_dir = Path(target_dir)
        saved_count = 0

        # Check all active sample layers
        sample_dict = ctx.state.sample_layers_map
        if not sample_dict and ctx.state.current_sample_name:
            sample_dict = {ctx.state.current_sample_name: list(ctx.viewer.layers)}

        for sample_name, layers in sample_dict.items():
            boundary_layer = next(
                (l for l in layers if l.name == f"Boundary - {sample_name}"), None
            )
            if boundary_layer is None:
                # Also check directly in viewer layers
                boundary_layer = next(
                    (l for l in ctx.viewer.layers if l.name == f"Boundary - {sample_name}"), None
                )

            if boundary_layer and len(boundary_layer.data) > 0:
                vertices = np.asarray(boundary_layer.data[0]).tolist()
                scale_val = (
                    boundary_layer.scale[0]
                    if hasattr(boundary_layer, 'scale') and len(boundary_layer.scale) > 0
                    else 1.0
                )
                out_dir = target_dir
                if getattr(ctx.state, "file_map", None) and sample_name in ctx.state.file_map:
                    out_dir = Path(ctx.state.file_map[sample_name]).parent
                out_path = Path(out_dir) / f"{sample_name}_boundary.json"
                try:
                    with open(out_path, 'w', encoding='utf-8') as f:
                        json.dump(
                            {
                                'sample_name': sample_name,
                                'vertices': vertices,
                                'scale': float(scale_val),
                            },
                            f,
                            indent=4,
                        )
                    saved_count += 1
                except Exception as exc:
                    log_error("IRIS-Viewer", "Boundary", f"Failed saving boundary for {sample_name}: {exc}")

        if saved_count > 0:
            iris_log("IRIS-Viewer", "Boundary", f"Saved {saved_count} tissue boundary file(s).")
            QMessageBox.information(
                ctx.control_widget,
                "Success",
                f"Saved {saved_count} tissue boundary file(s) to image folder.",
            )
        else:
            QMessageBox.warning(
                ctx.control_widget,
                "No Boundaries",
                "No tissue boundaries found on canvas. Run 'Auto-Segment Boundary' first.",
            )
