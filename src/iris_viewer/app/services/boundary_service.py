"""Tissue boundary service for segmentation, polygon editing, and sidecar JSON persistence."""
from __future__ import annotations

import json
import os
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from qtpy.QtWidgets import QMessageBox

from iris_analyzer.density import (
    _infer_polygon_shape_hw,
    generate_concave_hull_region,
    generate_intensity_tissue_mask_and_polygons,
    generate_mask_roi_polygons,
)
from iris_common.logging import iris_log, log_error
from iris_viewer.core.layers import get_layer_base_name, get_layer_sample_name, get_layer_type
from iris_viewer.engine.geometry import (
    compute_tissue_boundary_mask,
    compute_viable_tissue_area,
    ensure_spatial_coordinates,
    recompute_area_from_vertices,
)


class _Lazy2DLayerStack:
    """Zero-copy 3D ``(C, H, W)`` view over 2D Napari image channel layers."""

    def __init__(self, planes: Sequence[Any]) -> None:
        self._planes = list(planes)
        h, w = int(self._planes[0].shape[-2]), int(self._planes[0].shape[-1])
        self.ndim = 3
        self.shape = (len(self._planes), h, w)

    def __getitem__(self, item: Any) -> Any:
        if isinstance(item, tuple):
            return self._planes[int(item[0])][item[1:]]
        return self._planes[int(item)]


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

    def _resolve_sample_image_and_channels(
        self,
        sample_name: str,
        total_samples: int,
    ) -> Tuple[Any, List[int]]:
        """Resolve lazy image stack and visible/loaded channel indices for *sample_name*."""
        ctx = self.ctx
        state = getattr(ctx, "state", None)
        if state is None:
            return None, []

        multi_imgs = getattr(state, "multi_sample_images", None) or {}
        raw_img = multi_imgs.get(sample_name)
        if raw_img is None and (
            sample_name == getattr(state, "current_sample_name", None)
            or (not multi_imgs and total_samples <= 1)
        ):
            raw_img = getattr(state, "raw_image", None)

        markers = [str(m) for m in (getattr(state, "markers", None) or [])]
        marker_to_idx = {m: idx for idx, m in enumerate(markers)}
        marker_set = set(markers)

        sl_map = getattr(state, "sample_layers_map", None) or {}
        if sample_name in sl_map:
            cand_layers = list(sl_map.get(sample_name) or [])
            scoped_to_sample = True
        else:
            viewer = getattr(ctx, "viewer", None)
            cand_layers = list(getattr(viewer, "layers", []) or [])
            scoped_to_sample = False

        ch_layers: List[Any] = []
        for lyr in cand_layers:
            ltype = get_layer_type(lyr)
            lsample = get_layer_sample_name(lyr)
            if ltype == "channel":
                if scoped_to_sample or lsample in (None, "", sample_name) or total_samples <= 1:
                    ch_layers.append(lyr)
            elif ltype is None:
                data = getattr(lyr, "data", None)
                bname = get_layer_base_name(lyr)
                if (
                    data is not None
                    and getattr(data, "ndim", 0) == 2
                    and bname in marker_set
                    and (scoped_to_sample or lsample in (None, "", sample_name))
                ):
                    ch_layers.append(lyr)

        if raw_img is not None and hasattr(raw_img, "ndim") and hasattr(raw_img, "shape"):
            n_ch = 1 if int(raw_img.ndim) == 2 else int(raw_img.shape[0])
            if n_ch <= 0:
                return None, []
            vis_indices: List[int] = []
            all_indices: List[int] = []
            for pos, lyr in enumerate(ch_layers):
                meta = getattr(lyr, "metadata", None)
                meta_dict = meta if isinstance(meta, dict) else {}
                ch_idx: Optional[int] = None
                if isinstance(meta_dict.get("channel_index"), int):
                    ch_idx = int(meta_dict["channel_index"])
                else:
                    m_name = str(meta_dict.get("marker") or get_layer_base_name(lyr))
                    if m_name in marker_to_idx:
                        ch_idx = marker_to_idx[m_name]
                    elif pos < n_ch:
                        ch_idx = pos
                if ch_idx is not None and 0 <= ch_idx < n_ch:
                    if ch_idx not in all_indices:
                        all_indices.append(ch_idx)
                    if bool(getattr(lyr, "visible", True)) and ch_idx not in vis_indices:
                        vis_indices.append(ch_idx)
            chosen = vis_indices or all_indices or list(range(min(n_ch, 16)))
            return raw_img, chosen

        valid_2d_layers = [
            lyr
            for lyr in ch_layers
            if getattr(lyr, "data", None) is not None and getattr(lyr.data, "ndim", 0) == 2
        ]
        if valid_2d_layers:
            vis_layers = [lyr for lyr in valid_2d_layers if bool(getattr(lyr, "visible", True))]
            use_layers = vis_layers or valid_2d_layers
            h0, w0 = int(use_layers[0].data.shape[-2]), int(use_layers[0].data.shape[-1])
            planes = [
                lyr.data
                for lyr in use_layers
                if (int(lyr.data.shape[-2]), int(lyr.data.shape[-1])) == (h0, w0)
            ]
            if planes:
                stack = planes[0] if len(planes) == 1 else _Lazy2DLayerStack(planes)
                return stack, list(range(len(planes)))

        return None, []

    def auto_segment_boundary(self) -> None:
        """Compute tissue boundaries from loaded image channels, masks, or concave cell hulls."""
        ctx = self.ctx
        df = ctx.state.current_mapped_df
        if df is None or df.empty:
            if ctx.state.master_df is not None and not ctx.state.master_df.empty:
                df = ctx.state.master_df
            elif (
                hasattr(ctx.state, "features_df")
                and ctx.state.features_df is not None
                and not ctx.state.features_df.empty
            ):
                df = ctx.state.features_df

        samples = list(ctx.state.sample_layers_map.keys())
        if not samples and getattr(ctx.state, "multi_sample_images", None):
            samples = list(ctx.state.multi_sample_images.keys())
        if not samples and ctx.state.current_sample_name:
            samples = [ctx.state.current_sample_name]
        if not samples and getattr(ctx, "viewer", None) is not None:
            seen_s: List[str] = []
            has_ch_layer = False
            for lyr in getattr(ctx.viewer, "layers", []):
                if get_layer_type(lyr) == "channel":
                    has_ch_layer = True
                    sname = get_layer_sample_name(lyr)
                    if sname and sname not in seen_s:
                        seen_s.append(sname)
            if seen_s:
                samples = seen_s
            elif has_ch_layer:
                samples = ["Sample"]
        if not samples and getattr(ctx.state, "raw_image", None) is not None:
            samples = ["Sample"]
        if not samples and df is not None and not df.empty:
            if "Image" in df.columns:
                samples = [
                    str(s) for s in df["Image"].dropna().unique().tolist() if str(s).strip()
                ]
            else:
                samples = ["Sample"]

        has_any_image = (
            getattr(ctx.state, "raw_image", None) is not None
            or bool(getattr(ctx.state, "multi_sample_images", None))
            or any(
                get_layer_type(lyr) == "channel"
                for lyr in (getattr(getattr(ctx, "viewer", None), "layers", []) or [])
            )
        )
        has_any_mask = (
            getattr(ctx.state, "current_mask", None) is not None
            or bool(getattr(ctx.state, "masks_map", None))
        )
        has_any_df = (df is not None and not df.empty) or bool(
            getattr(ctx.state, "resolved_dfs", None)
        )

        if not (has_any_image or has_any_mask or has_any_df):
            QMessageBox.warning(
                ctx.control_widget,
                "No Sample Loaded",
                "Load image data or annotations before computing tissue boundaries.",
            )
            return

        if not samples:
            QMessageBox.warning(
                ctx.control_widget,
                "No Sample Active",
                "Please load at least one sample onto the canvas.",
            )
            return

        scale_val = self._resolve_scale_val()
        is_cal = self._is_scale_calibrated()
        eff_mpp = scale_val if (is_cal and scale_val > 0.0) else 1.0

        segmented_count = 0
        for sample_name in samples:
            sub_df = pd.DataFrame()
            if hasattr(ctx.state, "resolved_dfs") and sample_name in ctx.state.resolved_dfs:
                sub_df = ctx.state.resolved_dfs[sample_name]
            elif df is not None and not df.empty:
                if "Image" in df.columns:
                    sub_df = df[df["Image"] == sample_name]
                else:
                    sub_df = df

            mask = ctx.state.masks_map.get(sample_name)
            if mask is None and (
                sample_name == getattr(ctx.state, "current_sample_name", None)
                or len(samples) == 1
            ):
                mask = ctx.state.current_mask

            img_source, ch_indices = self._resolve_sample_image_and_channels(
                sample_name, len(samples)
            )

            try:
                incl_polys: List[np.ndarray] = []
                excl_polys: List[np.ndarray] = []
                m_shape = self._resolve_sample_shape(sample_name)

                if img_source is not None:
                    if m_shape is None:
                        m_shape = (int(img_source.shape[-2]), int(img_source.shape[-1]))
                    coords_arg: Optional[np.ndarray] = None
                    if not sub_df.empty:
                        try:
                            df_tmp = sub_df.copy()
                            ensure_spatial_coordinates(df_tmp)
                            coords_arg = df_tmp[["Pos_Y", "Pos_X"]].dropna().to_numpy(dtype=float)
                        except ValueError:
                            coords_arg = None
                    _t_mask, incl_polys, excl_polys = generate_intensity_tissue_mask_and_polygons(
                        img_source,
                        channel_indices=ch_indices or [0],
                        microns_per_pixel=eff_mpp,
                        cell_mask=mask,
                        cell_coords_yx=coords_arg,
                    )

                if not incl_polys and mask is not None:
                    m_arr = np.asarray(mask)
                    if m_shape is None and m_arr.ndim >= 2:
                        m_shape = (int(m_arr.shape[-2]), int(m_arr.shape[-1]))
                    has_pos_mask = bool(m_arr.size > 0 and np.any(m_arr > 0))
                    if has_pos_mask and sub_df.empty:
                        incl_polys, excl_polys = generate_mask_roi_polygons(
                            m_arr, microns_per_pixel=eff_mpp
                        )
                    elif not sub_df.empty and m_shape is not None:
                        hull_vertices, _, _, _ = compute_tissue_boundary_mask(
                            sub_df.copy(), m_shape, scale_val, calibrated=is_cal
                        )
                        incl_polys = [hull_vertices]
                        excl_polys = []

                if not incl_polys and not sub_df.empty:
                    df_coords = sub_df.copy()
                    ensure_spatial_coordinates(df_coords)
                    pts = df_coords[["Pos_Y", "Pos_X"]].dropna().to_numpy(dtype=float)
                    incl_polys, excl_polys = generate_concave_hull_region(pts)
                    if m_shape is None and incl_polys:
                        inferred_h, inferred_w = _infer_polygon_shape_hw(incl_polys, excl_polys)
                        m_shape = (inferred_h + 16, inferred_w + 16)

                if not incl_polys or m_shape is None:
                    continue

                area_val = self._compute_sample_area(
                    sample_name,
                    incl_polys,
                    m_shape,
                    scale_val,
                    exclusion_polygons=excl_polys or None,
                )
                ctx.state.areas_map[sample_name] = float(area_val)

                layer_name = f"Boundary - {sample_name}"
                mosaic_slots = getattr(ctx.state, "mosaic_core_slots", None)
                sample_translate: Optional[Tuple[float, float]] = None
                layer_scale = (scale_val, scale_val)
                if isinstance(mosaic_slots, dict) and mosaic_slots:
                    slot = mosaic_slots.get(sample_name)
                    if isinstance(slot, dict):
                        sy = sx = scale_val
                        for ref_lyr in (
                            ctx.state.sample_layers_map.get(sample_name, ())
                            or getattr(ctx.viewer, "layers", ())
                        ):
                            sc = getattr(ref_lyr, "scale", None)
                            if isinstance(sc, (tuple, list, np.ndarray)) and len(sc) >= 2:
                                sy_v, sx_v = float(sc[-2]), float(sc[-1])
                                if (
                                    np.isfinite(sy_v)
                                    and sy_v > 0.0
                                    and np.isfinite(sx_v)
                                    and sx_v > 0.0
                                ):
                                    sy, sx = sy_v, sx_v
                                    break
                        layer_scale = (sy, sx)
                        sample_translate = (
                            (float(slot["ty"]) - float(slot.get("origin_y", 0.0))) * sy,
                            (float(slot["tx"]) - float(slot.get("origin_x", 0.0))) * sx,
                        )
                if sample_translate is None:
                    bounds_layer = next(
                        (l for l in ctx.viewer.layers if l.name == f"Bounds - {sample_name}"),
                        None,
                    )
                    if bounds_layer is not None:
                        sample_translate = bounds_layer.translate

                if layer_name in ctx.viewer.layers:
                    t_layer = ctx.viewer.layers[layer_name]
                    t_layer.data = incl_polys
                    t_layer.scale = layer_scale
                    if isinstance(getattr(t_layer, "metadata", None), dict):
                        t_layer.metadata.setdefault("sample_name", sample_name)
                        t_layer.metadata.setdefault("layer_type", "tissue_boundary")
                        t_layer.metadata["base_name"] = "Tissue Boundaries"
                        t_layer.metadata["exclusion_polygons"] = excl_polys
                    if sample_translate is not None:
                        t_layer.translate = sample_translate
                    t_layer.visible = True
                    if hasattr(ctx.state, "persistent_settings"):
                        ctx.state.persistent_settings.setdefault(
                            "Tissue Boundaries", {}
                        )["visible"] = True
                    if not getattr(t_layer, "_iris_boundary_event_bound", False):
                        self._bind_boundary_change_event(t_layer, sample_name, m_shape)
                else:
                    t_layer = ctx.viewer.add_shapes(
                        incl_polys,
                        shape_type="polygon",
                        name=layer_name,
                        edge_width=2,
                        edge_color="white",
                        face_color="white",
                        opacity=0.5,
                        visible=True,
                        scale=layer_scale,
                        metadata={
                            "sample_name": sample_name,
                            "layer_type": "tissue_boundary",
                            "base_name": "Tissue Boundaries",
                            "exclusion_polygons": excl_polys,
                        },
                    )
                    if sample_translate is not None:
                        t_layer.translate = sample_translate

                    ctx.legend_widget.add_ref_row(
                        t_layer, layer_name, "#FFFFFF", layer_type="shapes"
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
                    self._bind_boundary_change_event(t_layer, sample_name, m_shape)

                ms_svc = getattr(ctx, "multi_sample_svc", None)
                if ms_svc is not None and callable(
                    getattr(ms_svc, "_sync_legend_checkbox", None)
                ):
                    ms_svc._sync_legend_checkbox("Tissue Boundaries", True)
                    ms_svc._sync_legend_checkbox(layer_name, True)
                else:
                    lw = getattr(ctx, "legend_widget", None)
                    if lw is not None:
                        for r_list in (
                            getattr(lw, "seg_rows", ()),
                            getattr(lw, "spatial_overlay_rows", ()),
                        ):
                            for row in r_list or ():
                                if getattr(row, "name", "") in (
                                    "Tissue Boundaries",
                                    layer_name,
                                ):
                                    row.checkbox.blockSignals(True)
                                    row.checkbox.setChecked(True)
                                    row.checkbox.blockSignals(False)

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
                "Unable to generate boundary. Verify image channels, cell coordinates, or mask availability.",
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
        vertices: Any,
        mask_shape: tuple,
        scale_val: float,
        *,
        exclusion_polygons: Any = None,
    ) -> float:
        """Compute tissue area across one or more boundary polygons minus exclusions."""
        is_cal = self._is_scale_calibrated()
        excl_mask = self._resolve_exclusion_mask(sample_name)
        if isinstance(vertices, np.ndarray) and excl_mask is None and not exclusion_polygons:
            area_val, _ = recompute_area_from_vertices(
                np.asarray(vertices, dtype=float), mask_shape, scale_val, calibrated=is_cal
            )
            return float(area_val)
        area_val, _area_text, _excl_area = compute_viable_tissue_area(
            vertices,
            mask_shape,
            excl_mask,
            scale_val,
            calibrated=is_cal,
            exclusion_polygons=exclusion_polygons,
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

            poly_data = [np.asarray(p, dtype=float) for p in boundary_layer.data]
            meta = getattr(boundary_layer, "metadata", None)
            excl_polys = meta.get("exclusion_polygons") if isinstance(meta, dict) else None
            m_shape = self._resolve_sample_shape(sample_name)
            if m_shape is None:
                inferred_h, inferred_w = _infer_polygon_shape_hw(poly_data, excl_polys or [])
                m_shape = (inferred_h + 16, inferred_w + 16)

            verts_arg: Any = poly_data[0] if len(poly_data) == 1 else poly_data
            new_area = self._compute_sample_area(
                sample_name,
                verts_arg,
                m_shape,
                scale_val,
                exclusion_polygons=excl_polys,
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
        t_layer._iris_boundary_event_bound = True

        @t_layer.events.data.connect
        def _on_polygon_data_change(event):
            if len(t_layer.data) > 0:
                poly_data = [np.asarray(p, dtype=float) for p in t_layer.data]
                verts_arg: Any = poly_data[0] if len(poly_data) == 1 else poly_data
                meta = getattr(t_layer, "metadata", None)
                excl_polys = meta.get("exclusion_polygons") if isinstance(meta, dict) else None
                scale_val = self._resolve_scale_val()
                ctx = self.ctx
                ctx.state.areas_map[sample_name] = self._compute_sample_area(
                    sample_name,
                    verts_arg,
                    mask_shape,
                    scale_val,
                    exclusion_polygons=excl_polys,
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
                incl_list = [
                    np.asarray(poly, dtype=float).tolist()
                    for poly in boundary_layer.data[:]
                    if poly is not None and len(poly) >= 3
                ]
                if not incl_list:
                    continue
                vertices = incl_list[0]
                meta = getattr(boundary_layer, "metadata", None)
                raw_excl = (
                    meta.get("exclusion_polygons", [])
                    if isinstance(meta, dict)
                    else []
                )
                excl_list = [
                    np.asarray(poly, dtype=float).tolist()
                    for poly in (raw_excl or [])
                    if poly is not None and len(poly) >= 3
                ]
                scale_val = (
                    boundary_layer.scale[0]
                    if hasattr(boundary_layer, 'scale') and len(boundary_layer.scale) > 0
                    else 1.0
                )
                out_dir = target_dir
                if getattr(ctx.state, "file_map", None) and sample_name in ctx.state.file_map:
                    out_dir = Path(ctx.state.file_map[sample_name]).parent
                sidecar_name = f"{sample_name}_boundary.json"
                try:
                    from iris_viewer.io.mask_store import resolve_sidecar_write_path

                    out_path = resolve_sidecar_write_path(out_dir, sidecar_name)
                except ImportError:
                    out_path = Path(out_dir) / sidecar_name
                out_path.parent.mkdir(parents=True, exist_ok=True)
                tmp_path = out_path.with_name(
                    f".{out_path.name}.{os.getpid()}.{threading.get_ident()}.tmp"
                )
                try:
                    with open(tmp_path, "w", encoding="utf-8") as f:
                        json.dump(
                            {
                                "sample_name": sample_name,
                                "vertices": vertices,
                                "inclusion_polygons": incl_list,
                                "exclusion_polygons": excl_list,
                                "scale": float(scale_val),
                            },
                            f,
                            indent=4,
                        )
                    os.replace(tmp_path, out_path)
                    saved_count += 1
                except Exception as exc:
                    if tmp_path.exists():
                        try:
                            tmp_path.unlink()
                        except OSError:
                            pass
                    log_error(
                        "IRIS-Viewer",
                        "Boundary",
                        f"Failed saving boundary for {sample_name}: {exc}",
                    )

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
