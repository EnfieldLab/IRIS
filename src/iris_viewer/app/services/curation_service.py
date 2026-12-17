"""Interactive user curation service for phenotype inspection and reclassification.

- Supports right-click inspection/reassignment and quick-click curation
- Syncs edits across mapped, resolved, and master DataFrames
"""
from __future__ import annotations

import types
from typing import Any, List, Optional, Tuple

import matplotlib.colors as mcolors
import numpy as np
import pandas as pd
from napari.utils.colormaps import Colormap
from qtpy.QtGui import QCursor
from qtpy.QtWidgets import QInputDialog, QMenu

try:
    from napari.layers import Image, Labels, Points
except ImportError:
    Image = Labels = Points = ()  # type: ignore

from iris_common.logging import iris_log
from iris_common.schema import normalize_sample_id
from iris_viewer.app.services.multi_sample_service import get_sample_sub_df
from iris_viewer.core.layers import (
    get_layer_base_name,
    get_layer_sample_name,
    get_layer_type,
    get_viewer_layer_index,
    hex_to_rgba_tuple,
    is_consolidated_centroid_layer,
    is_phenotype_labels_layer,
    refresh_consolidated_centroid_layer,
    resolve_points_blending,
    update_phenotype_labels_colormap,
)
from iris_viewer.engine.geometry import ensure_spatial_coordinates
from iris_viewer.engine.pipeline import _has_positive_labels
from iris_viewer.widgets.styles import DEFAULT_CELLTYPE_PALETTE, SHARED_DARK_THEME

_NO_PHENOTYPE_PLACEHOLDER = "(No Phenotype Column)"


def _normalize_curation_ref_col(raw_col: Optional[str]) -> str:
    """Return a usable phenotype column name, mapping empty/placeholder values to 'cell_type'."""
    clean = str(raw_col or "").strip()
    if not clean or clean == _NO_PHENOTYPE_PLACEHOLDER:
        return "cell_type"
    return clean


class CurationService:
    """Interactive phenotype curation handlers for the napari canvas."""

    def __init__(self, ctx: types.SimpleNamespace) -> None:
        self.ctx = ctx

    def on_right_click(self, viewer: Any, event: Any):
        """Right-click opens a context menu for inspecting and reassigning phenotypes."""
        if event.button != 2:
            return

        obj_id, sample_name = self.get_cell_at_position(event.position)

        yield
        while event.type == 'mouse_move':
            yield
        if event.type == 'mouse_release' and obj_id is not None:
            self.show_context_menu(obj_id, sample_name)

    def on_quick_curate_click(self, viewer: Any, event: Any):
        """Left-click with quick curate toggled instantly applies selected phenotype."""
        if event.button != 1:
            return

        cw = getattr(self.ctx, "control_widget", None)
        msw = getattr(self.ctx, "comparison_widget", None)

        is_checked = False
        target_type = None
        ref_col = None

        if cw and hasattr(cw, "chk_quick_curate") and cw.chk_quick_curate.isChecked():
            is_checked = True
            target_type = cw.combo_quick_type.currentText().strip() if hasattr(cw, "combo_quick_type") else None
            ref_col = cw.combo_ref.currentText().strip() if hasattr(cw, "combo_ref") else None
        elif msw and hasattr(msw, "chk_quick_curate") and msw.chk_quick_curate.isChecked():
            is_checked = True
            target_type = msw.combo_quick_type.currentText().strip() if hasattr(msw, "combo_quick_type") else None
            ref_col = msw.combo_ref.currentText().strip() if hasattr(msw, "combo_ref") else None

        alt_pressed = hasattr(event, "modifiers") and any("Alt" in str(m) for m in event.modifiers)
        if not is_checked and not alt_pressed:
            return

        if not target_type:
            target_type = (
                (cw.combo_quick_type.currentText().strip() if cw and hasattr(cw, "combo_quick_type") else None)
                or (msw.combo_quick_type.currentText().strip() if msw and hasattr(msw, "combo_quick_type") else None)
            )
        if ref_col == _NO_PHENOTYPE_PLACEHOLDER:
            ref_col = None
        if not ref_col:
            cand_cw = cw.combo_ref.currentText().strip() if cw and hasattr(cw, "combo_ref") else ""
            cand_msw = msw.combo_ref.currentText().strip() if msw and hasattr(msw, "combo_ref") else ""
            ref_col = _normalize_curation_ref_col(
                (cand_cw if cand_cw != _NO_PHENOTYPE_PLACEHOLDER else "")
                or (cand_msw if cand_msw != _NO_PHENOTYPE_PLACEHOLDER else "")
            )
        else:
            ref_col = _normalize_curation_ref_col(ref_col)

        obj_id, sample_name = self.get_cell_at_position(event.position)

        if obj_id is not None and target_type and ref_col:
            self.apply_quick_phenotype_change(obj_id, target_type, ref_col, sample_name)

        yield

    @staticmethod
    def _is_centroid_phenotype_layer(
        layer: Any,
        sample_name: Optional[str] = None,
        target_name: Optional[str] = None,
    ) -> bool:
        """Return True when *layer* is a maskless per-phenotype centroid Points layer."""
        if layer is None:
            return False
        is_pts = (
            (isinstance(layer, Points) if Points else False)
            or getattr(layer, "__class__", type(layer)).__name__ == "Points"
            or getattr(layer, "layer_type", None) == "points"
        )
        if not is_pts:
            return False
        ltype = get_layer_type(layer)
        if ltype != "phenotype":
            return False
        if sample_name:
            l_sn = get_layer_sample_name(layer)
            if l_sn and l_sn != sample_name:
                return False
        if target_name is not None:
            if get_layer_base_name(layer).lower() != target_name.strip().lower():
                return False
        return True

    def _world_to_sample_data_yx(
        self, position: Any, sample_name: str, layers: list
    ) -> Tuple[float, float]:
        """Convert world *position* to sample-local ``(y, x)`` pixel coordinates."""
        bbox_lyr = next(
            (
                l
                for l in layers
                if get_layer_type(l) == "bounds"
                or getattr(l, "name", "") == f"Bounds - {sample_name}"
            ),
            None,
        )
        ref_lyr = (
            bbox_lyr
            or next((l for l in layers if self._is_centroid_phenotype_layer(l, sample_name)), None)
            or next((l for l in layers if get_layer_type(l) == "channel"), None)
            or (layers[0] if layers else None)
        )
        if ref_lyr is not None and hasattr(ref_lyr, "world_to_data"):
            try:
                dc = ref_lyr.world_to_data(position)
                if len(dc) >= 2:
                    return float(dc[-2]), float(dc[-1])
            except Exception:
                pass
        tr = tuple(getattr(ref_lyr, "translate", (0.0, 0.0))) if ref_lyr is not None else (0.0, 0.0)
        sc = tuple(getattr(ref_lyr, "scale", (1.0, 1.0))) if ref_lyr is not None else (1.0, 1.0)
        ty = float(tr[-2]) if len(tr) >= 2 else 0.0
        tx = float(tr[-1]) if len(tr) >= 2 else 0.0
        sy = float(sc[-2]) if len(sc) >= 2 and sc[-2] != 0 else 1.0
        sx = float(sc[-1]) if len(sc) >= 2 and sc[-1] != 0 else 1.0
        return (float(position[-2]) - ty) / sy, (float(position[-1]) - tx) / sx

    @staticmethod
    def _unwrap_level0(data: Any) -> Any:
        if isinstance(data, (list, tuple)) and len(data) > 0:
            return data[0]
        return data

    @classmethod
    def _sample_mask_pixel(cls, mask: Any, y: int, x: int) -> int:
        mask_arr = cls._unwrap_level0(mask)
        if mask_arr is None or not hasattr(mask_arr, "shape") or len(mask_arr.shape) < 2:
            return 0
        h, w = int(mask_arr.shape[-2]), int(mask_arr.shape[-1])
        if not (0 <= y < h and 0 <= x < w):
            return 0
        val = mask_arr[y, x]
        if hasattr(val, "compute"):
            val = val.compute()
        return int(val)

    @classmethod
    def _is_active_mask_without_full_compute(cls, mask: Any, seg_layer: Any) -> bool:
        mask_arr = cls._unwrap_level0(mask)
        if mask_arr is None or getattr(mask_arr, "size", 0) == 0:
            return False
        if hasattr(mask_arr, "compute"):
            # Avoid full-WSI .compute(); treat attached non-empty Dask segmentation as active
            return seg_layer is not None or getattr(mask_arr, "size", 0) > 0
        return _has_positive_labels(mask_arr)

    def _find_phenotype_labels_layers(self, sample_name: str) -> List[Any]:
        """Return matching consolidated phenotype Labels layers for *sample_name*."""
        viewer = getattr(self.ctx, "viewer", None)
        if viewer is None or not hasattr(viewer, "layers"):
            return []
        layer_idx = get_viewer_layer_index(viewer)
        candidates: List[Any] = []
        if layer_idx is not None:
            if sample_name:
                candidates.extend(layer_idx.get_by_sample(sample_name))
            candidates.extend(layer_idx.get_by_base_name("Phenotypes"))
        if not candidates:
            candidates = list(viewer.layers)
        matched: List[Any] = []
        seen: set[int] = set()
        for lyr in candidates:
            if id(lyr) in seen or not is_phenotype_labels_layer(lyr):
                continue
            meta = getattr(lyr, "metadata", None) or {}
            lyr_sn = get_layer_sample_name(lyr)
            if meta.get("mosaic") or not sample_name or lyr_sn in (sample_name, None, ""):
                seen.add(id(lyr))
                matched.append(lyr)
        return matched

    def _resolve_active_source_df(self) -> Optional[pd.DataFrame]:
        """Return ``master_df`` when loaded, falling back to ``features_df`` when ``master_df is None``."""
        m_df = getattr(self.ctx.state, "master_df", None)
        if m_df is not None:
            return m_df
        return getattr(self.ctx.state, "features_df", None)

    def _find_nearest_centroid_for_sample(
        self,
        sample_name: str,
        y_f: float,
        x_f: float,
        layers: list,
        hit_radius: float,
        total_samples: int,
    ) -> Optional[Tuple[float, int, str]]:
        best_match: Optional[Tuple[float, int, str]] = None
        s_df = None
        if hasattr(self.ctx.state, "resolved_dfs") and sample_name in self.ctx.state.resolved_dfs:
            s_df = self.ctx.state.resolved_dfs[sample_name]
        m_df = self._resolve_active_source_df()
        if (s_df is None or s_df.empty) and m_df is not None:
            s_df = get_sample_sub_df(m_df, sample_name)
            if s_df.empty and total_samples == 1:
                is_single_df = True
                if "Image" in m_df.columns:
                    non_empty = {
                        str(v).strip()
                        for v in m_df["Image"].dropna().tolist()
                        if str(v).strip()
                        and str(v).strip().lower() not in {"nan", "none", "<na>"}
                    }
                    is_single_df = len(non_empty) <= 1
                if is_single_df:
                    s_df = m_df.copy()
        if s_df is not None and not s_df.empty and not {"Pos_X", "Pos_Y"}.issubset(s_df.columns):
            try:
                s_df = s_df.copy()
                ensure_spatial_coordinates(s_df)
            except (ValueError, KeyError):
                pass

        if s_df is not None and not s_df.empty and {"Pos_X", "Pos_Y"}.issubset(s_df.columns):
            xs = pd.to_numeric(s_df["Pos_X"], errors="coerce").to_numpy(dtype=np.float64)
            ys = pd.to_numeric(s_df["Pos_Y"], errors="coerce").to_numpy(dtype=np.float64)
            valid = np.isfinite(xs) & np.isfinite(ys)
            if valid.any():
                dists = np.hypot(ys[valid] - y_f, xs[valid] - x_f)
                best_local = int(np.argmin(dists))
                min_dist = float(dists[best_local])
                if min_dist <= hit_radius:
                    row_idx = int(np.where(valid)[0][best_local])
                    if "ObjectNumber" in s_df.columns:
                        oid_val = pd.to_numeric(s_df["ObjectNumber"].iloc[row_idx], errors="coerce")
                        cand_id = int(oid_val) if pd.notna(oid_val) and int(oid_val) > 0 else row_idx + 1
                    else:
                        cand_id = row_idx + 1
                    return min_dist, cand_id, sample_name

        for lyr in layers:
            if not (self._is_centroid_phenotype_layer(lyr, sample_name) or is_consolidated_centroid_layer(lyr)):
                continue
            pts = np.asarray(getattr(lyr, "data", np.empty((0, 2))), dtype=np.float64)
            if pts.ndim != 2 or pts.shape[0] == 0 or pts.shape[1] < 2:
                continue
            dists = np.hypot(pts[:, -2] - y_f, pts[:, -1] - x_f)
            best_local = int(np.argmin(dists))
            min_dist = float(dists[best_local])
            if min_dist <= hit_radius:
                meta = getattr(lyr, "metadata", None)
                oid_list = meta.get("object_ids") if isinstance(meta, dict) else None
                if isinstance(oid_list, list) and best_local < len(oid_list):
                    cand_id = int(oid_list[best_local])
                else:
                    cand_id = best_local + 1
                if best_match is None or min_dist < best_match[0]:
                    best_match = (min_dist, cand_id, sample_name)
        return best_match

    def get_cell_at_position(self, position: Any) -> Tuple[Optional[int], Optional[str]]:
        """Return ``(cell_id, sample_name)`` under world cursor *position*, or ``(None, None)``."""
        if position is None or len(position) < 2:
            return None, None

        centroid_pt_size = float(getattr(self.ctx.state, "centroid_point_size", 6) or 6)
        hit_radius = max(centroid_pt_size * 1.5, 8.0)

        # Fast O(1) lookup path when Virtual Dask TMA Mosaic slots are active
        mosaic_slots = getattr(self.ctx.state, "mosaic_core_slots", None) or {}
        if mosaic_slots:
            wy, wx = float(position[-2]), float(position[-1])
            hit: Optional[Tuple[str, float, float]] = None
            msvc = getattr(self.ctx, "multi_sample_svc", None)
            if msvc is not None and hasattr(msvc, "resolve_mosaic_point"):
                hit = msvc.resolve_mosaic_point(wy, wx)
            else:
                for s_name, slot in mosaic_slots.items():
                    ty = float(slot.get("ty", 0.0))
                    tx = float(slot.get("tx", 0.0))
                    h = float(slot.get("h", 0.0))
                    w = float(slot.get("w", 0.0))
                    if ty <= wy < ty + h and tx <= wx < tx + w:
                        hit = (s_name, wy - ty, wx - tx)
                        break
            if hit is not None:
                m_sample, local_y, local_x = hit
                m_mask = self.ctx.state.masks_map.get(m_sample)
                if m_mask is not None:
                    obj_id = self._sample_mask_pixel(
                        m_mask, int(round(local_y)), int(round(local_x))
                    )
                    if obj_id > 0:
                        return obj_id, m_sample
                s_layers = self.ctx.state.sample_layers_map.get(m_sample, [])
                c_hit = self._find_nearest_centroid_for_sample(
                    m_sample,
                    local_y,
                    local_x,
                    s_layers,
                    hit_radius,
                    len(mosaic_slots),
                )
                if c_hit is not None:
                    return c_hit[1], c_hit[2]
                return None, None

        # Gather all active samples on canvas
        sample_names = list(self.ctx.state.sample_layers_map.keys())
        if not sample_names and hasattr(self.ctx.state, "masks_map"):
            sample_names = list(self.ctx.state.masks_map.keys())
        if not sample_names and hasattr(self.ctx.state, "resolved_dfs"):
            sample_names = list(self.ctx.state.resolved_dfs.keys())

        best_centroid_match: Optional[Tuple[float, int, str]] = None

        for sample_name in sample_names:
            layers = self.ctx.state.sample_layers_map.get(sample_name, [])
            mask = self.ctx.state.masks_map.get(sample_name)
            if mask is None and sample_name == getattr(self.ctx.state, "current_sample_name", None):
                mask = getattr(self.ctx.state, "current_mask", None)

            bbox_lyr = next((l for l in layers if get_layer_type(l) == "bounds" or l.name == f"Bounds - {sample_name}"), None)
            seg_layer = next(
                (l for l in layers if ((isinstance(l, Labels) if Labels else False) or getattr(l, "__class__", type(l)).__name__ == 'Labels') and ("segmentation" in l.name.lower() or "mask" in l.name.lower())),
                None,
            )

            if mask is None and seg_layer is not None:
                mask = seg_layer.data

            if self._is_active_mask_without_full_compute(mask, seg_layer):
                y, x = None, None
                if seg_layer is not None and hasattr(seg_layer, "world_to_data"):
                    try:
                        data_coord = seg_layer.world_to_data(position)
                        if len(data_coord) >= 2:
                            y, x = int(round(data_coord[-2])), int(round(data_coord[-1]))
                    except Exception:
                        y, x = None, None

                if y is None or x is None:
                    ref_lyr = bbox_lyr or seg_layer or (layers[0] if layers else None)
                    ty, tx = getattr(ref_lyr, "translate", (0.0, 0.0)) if ref_lyr else (0.0, 0.0)
                    sy, sx = getattr(ref_lyr, "scale", (1.0, 1.0)) if ref_lyr else (1.0, 1.0)
                    sy = sy if sy != 0 else 1.0
                    sx = sx if sx != 0 else 1.0
                    y = int(round((position[-2] - ty) / sy))
                    x = int(round((position[-1] - tx) / sx))

                obj_id = self._sample_mask_pixel(mask, y, x)
                if obj_id > 0:
                    return obj_id, sample_name
                continue

            # Maskless nearest-centroid Euclidean lookup
            y_f, x_f = self._world_to_sample_data_yx(position, sample_name, layers)
            c_hit = self._find_nearest_centroid_for_sample(
                sample_name,
                y_f,
                x_f,
                layers,
                hit_radius,
                len(sample_names),
            )
            if c_hit is not None and (
                best_centroid_match is None or c_hit[0] < best_centroid_match[0]
            ):
                best_centroid_match = c_hit

        if best_centroid_match is not None:
            return best_centroid_match[1], best_centroid_match[2]

        return None, None

    def show_context_menu(self, obj_id: int, sample_name: str) -> None:
        """Pops up a dropdown menu near the mouse cursor to inspect and reclassify phenotype."""
        cw = getattr(self.ctx, "control_widget", None)
        msw = getattr(self.ctx, "comparison_widget", None)

        cand_cw = cw.combo_ref.currentText().strip() if cw and hasattr(cw, "combo_ref") else ""
        cand_msw = msw.combo_ref.currentText().strip() if msw and hasattr(msw, "combo_ref") else ""
        ref_col = _normalize_curation_ref_col(
            (cand_cw if cand_cw != _NO_PHENOTYPE_PLACEHOLDER else "")
            or (cand_msw if cand_msw != _NO_PHENOTYPE_PLACEHOLDER else "")
        )

        current_type = self._get_cell_phenotype(obj_id, sample_name, ref_col)

        parent_widget = (
            (cw if cw and hasattr(cw, "winId") else None)
            or (msw if msw and hasattr(msw, "winId") else None)
            or (self.ctx.viewer.window._qt_window if hasattr(self.ctx.viewer, "window") else None)
        )
        menu = QMenu(parent_widget)
        menu.setStyleSheet(SHARED_DARK_THEME)

        sample_label = f"{sample_name} | " if sample_name else ""
        title_action = menu.addAction(f"{sample_label}Cell #{obj_id} | Phenotype: {current_type}")
        title_action.setEnabled(False)
        menu.addSeparator()

        unique_types = self._get_available_phenotypes(ref_col)
        for ctype in unique_types:
            if ctype != current_type:
                action = menu.addAction(ctype)
                action.triggered.connect(
                    lambda checked=False, t=ctype, oid=obj_id, s=sample_name, c=ref_col:
                    self.apply_quick_phenotype_change(oid, t, c, s)
                )

        menu.addSeparator()
        add_new_action = menu.addAction("Add New Phenotype Label")
        add_new_action.triggered.connect(
            lambda: self.prompt_new_phenotype(obj_id, ref_col, sample_name)
        )
        menu.exec(QCursor.pos())

    def prompt_new_phenotype(self, obj_id: int, ref_col: str, sample_name: str) -> None:
        """Allows creating a brand new phenotypic label ad-hoc."""
        parent_widget = getattr(self.ctx, "control_widget", None) or getattr(self.ctx, "comparison_widget", None)
        new_type, ok = QInputDialog.getText(parent_widget, "New Phenotype", "Enter label designation:")
        if ok and new_type.strip():
            label = new_type.strip()
            self.apply_quick_phenotype_change(obj_id, label, ref_col, sample_name)
            for w in (getattr(self.ctx, "control_widget", None), getattr(self.ctx, "comparison_widget", None)):
                if w and hasattr(w, "combo_quick_type"):
                    idx = w.combo_quick_type.findText(label)
                    if idx >= 0:
                        w.combo_quick_type.setCurrentIndex(idx)

    def _get_cell_phenotype(self, obj_id: int, sample_name: str, ref_col: str) -> str:
        """Find the cell phenotype across resolved_dfs, current_mapped_df, master_df, or canvas layers."""
        # 1. Check resolved_dfs[sample_name]
        if hasattr(self.ctx.state, "resolved_dfs") and sample_name in self.ctx.state.resolved_dfs:
            s_df = self.ctx.state.resolved_dfs[sample_name]
            if s_df is not None and not s_df.empty and "ObjectNumber" in s_df.columns:
                m = s_df["ObjectNumber"] == obj_id
                if m.any() and ref_col in s_df.columns:
                    val = s_df.loc[m, ref_col].iloc[0]
                    if pd.notna(val) and str(val).strip():
                        return str(val).strip()

        # 2. Check current_mapped_df
        df_sub = getattr(self.ctx.state, "current_mapped_df", None)
        if df_sub is not None and not df_sub.empty and "ObjectNumber" in df_sub.columns:
            if "Image" in df_sub.columns and sample_name:
                matched_sub = get_sample_sub_df(df_sub, sample_name)
                if not matched_sub.empty:
                    m = matched_sub["ObjectNumber"] == obj_id
                    if m.any() and ref_col in matched_sub.columns:
                        val = matched_sub.loc[m, ref_col].iloc[0]
                        if pd.notna(val) and str(val).strip():
                            return str(val).strip()
            else:
                m = df_sub["ObjectNumber"] == obj_id
                if m.any() and ref_col in df_sub.columns:
                    val = df_sub.loc[m, ref_col].iloc[0]
                    if pd.notna(val) and str(val).strip():
                        return str(val).strip()

        # 3. Check master_df (falling back to features_df when master_df is None)
        m_df = self._resolve_active_source_df()
        if m_df is not None and not m_df.empty and "ObjectNumber" in m_df.columns:
            if "Image" in m_df.columns and sample_name:
                matched_sub = get_sample_sub_df(m_df, sample_name)
                if not matched_sub.empty:
                    m = matched_sub["ObjectNumber"] == obj_id
                    if m.any() and ref_col in matched_sub.columns:
                        val = matched_sub.loc[m, ref_col].iloc[0]
                        if pd.notna(val) and str(val).strip():
                            return str(val).strip()
            else:
                m = m_df["ObjectNumber"] == obj_id
                if m.any() and ref_col in m_df.columns:
                    val = m_df.loc[m, ref_col].iloc[0]
                    if pd.notna(val) and str(val).strip():
                        return str(val).strip()

        # 4. Check consolidated phenotype_labels and legacy phenotype layers
        for p_lyr in self._find_phenotype_labels_layers(sample_name):
            p_meta = getattr(p_lyr, "metadata", None) or {}
            c2t = p_meta.get("cell_to_type") or {}
            if p_meta.get("mosaic"):
                slot = (getattr(self.ctx.state, "mosaic_core_slots", None) or {}).get(sample_name) or {}
                lookup_id = int(slot.get("id_offset", 0)) + int(obj_id)
            else:
                lookup_id = int(obj_id)
            if lookup_id in c2t:
                return str(c2t[lookup_id])

        s_layers = self.ctx.state.sample_layers_map.get(sample_name, [])
        mask = self.ctx.state.masks_map.get(sample_name)
        if mask is None and sample_name == getattr(self.ctx.state, "current_sample_name", None):
            mask = getattr(self.ctx.state, "current_mask", None)

        if _has_positive_labels(mask):
            if hasattr(mask, "compute"):
                mask = mask.compute()
            mask_np = np.asarray(mask)
            mask_bool = (mask_np == obj_id)
            base_markers = set(self.ctx.state.markers) if getattr(self.ctx.state, "markers", None) else set()
            for lyr in s_layers:
                is_img = isinstance(lyr, Image) if Image else False
                if not (is_img or getattr(lyr, "__class__", type(lyr)).__name__ == 'Image'):
                    continue
                if getattr(lyr.data, "shape", None) != mask_bool.shape:
                    continue
                if not isinstance(lyr.data, np.ndarray) or hasattr(lyr.data, "compute"):
                    continue
                b_name = get_layer_base_name(lyr)
                if (
                    b_name in base_markers
                    or "segmentation" in b_name.lower()
                    or "mask" in b_name.lower()
                    or "bounds" in b_name.lower()
                    or "centroid" in b_name.lower()
                ):
                    continue
                if np.any(lyr.data[mask_bool] > 0):
                    return b_name
        else:
            for lyr in s_layers:
                if is_consolidated_centroid_layer(lyr):
                    meta = getattr(lyr, "metadata", None) or {}
                    oid_list = meta.get("object_ids")
                    phenos = meta.get("cell_phenotypes") or []
                    if isinstance(oid_list, list) and obj_id in oid_list:
                        idx = oid_list.index(obj_id)
                        if idx < len(phenos) and phenos[idx]:
                            return str(phenos[idx])
                if self._is_centroid_phenotype_layer(lyr, sample_name):
                    meta = getattr(lyr, "metadata", None)
                    oid_list = meta.get("object_ids") if isinstance(meta, dict) else None
                    if isinstance(oid_list, list) and obj_id in oid_list:
                        return get_layer_base_name(lyr)

        return "Unassigned"

    def _get_available_phenotypes(self, ref_col: str) -> List[str]:
        """Aggregate unique phenotype labels from active annotation dataframes, dropdowns, and canvas layers."""
        types_set = set()

        m_df = self._resolve_active_source_df()
        if m_df is not None and not m_df.empty and ref_col in m_df.columns:
            types_set.update(str(x).strip() for x in m_df[ref_col].dropna().unique() if str(x).strip())

        curr_df = getattr(self.ctx.state, "current_mapped_df", None)
        if curr_df is not None and not curr_df.empty and ref_col in curr_df.columns:
            types_set.update(str(x).strip() for x in curr_df[ref_col].dropna().unique() if str(x).strip())

        if hasattr(self.ctx.state, "resolved_dfs"):
            for s_df in self.ctx.state.resolved_dfs.values():
                if s_df is not None and not s_df.empty and ref_col in s_df.columns:
                    types_set.update(str(x).strip() for x in s_df[ref_col].dropna().unique() if str(x).strip())

        for w in (getattr(self.ctx, "control_widget", None), getattr(self.ctx, "comparison_widget", None)):
            if w and hasattr(w, "combo_quick_type"):
                types_set.update(
                    w.combo_quick_type.itemText(i).strip()
                    for i in range(w.combo_quick_type.count())
                    if w.combo_quick_type.itemText(i).strip()
                )

        return sorted(x for x in types_set if x)

    def _update_df_row(self, df: pd.DataFrame, obj_id: int, sample_name: str, new_type: str, ref_col: str) -> Optional[str]:
        """Update a cell's phenotype in a DataFrame, returning its previous phenotype if found."""
        if df is None or df.empty or "ObjectNumber" not in df.columns:
            return None

        target_indices = None
        if "Image" in df.columns and sample_name:
            sub = get_sample_sub_df(df, sample_name)
            if not sub.empty and "ObjectNumber" in sub.columns:
                m = sub["ObjectNumber"] == obj_id
                if m.any():
                    target_indices = sub[m].index

        if target_indices is None or len(target_indices) == 0:
            m = df["ObjectNumber"] == obj_id
            if m.any():
                target_indices = df[m].index

        if target_indices is None or len(target_indices) == 0:
            return None

        ref_col = _normalize_curation_ref_col(ref_col)
        old_val = None
        if ref_col not in df.columns:
            df[ref_col] = "Unassigned"
        else:
            val = df.loc[target_indices[0], ref_col]
            if pd.notna(val) and str(val).strip():
                old_val = str(val).strip()

        state = getattr(self.ctx, "state", None)
        replaced_cols = (
            getattr(state, "_replaced_phenotype_cols", None)
            if state is not None
            else None
        )
        prev_src_col = (
            getattr(state, "verified_celltype_source_col", None)
            if state is not None
            else None
        )
        needs_refork = "Verified_CellType" not in df.columns or (
            bool(ref_col)
            and ref_col != "Verified_CellType"
            and ref_col in df.columns
            and (
                (prev_src_col is not None and prev_src_col != ref_col)
                or (isinstance(replaced_cols, set) and ref_col in replaced_cols)
            )
        )
        if needs_refork:
            df["Verified_CellType"] = (
                df[ref_col].copy() if ref_col in df.columns else "Unassigned"
            )
            if state is not None and hasattr(state, "verified_celltype_source_col"):
                state.verified_celltype_source_col = (
                    str(ref_col).strip() if ref_col else None
                )
            if isinstance(replaced_cols, set) and ref_col:
                replaced_cols.discard(ref_col)

        if (
            df[ref_col].dtype.name == "category"
            and new_type not in df[ref_col].cat.categories
        ):
            df[ref_col] = df[ref_col].cat.add_categories([new_type])
        df.loc[target_indices, ref_col] = new_type

        if (
            df["Verified_CellType"].dtype.name == "category"
            and new_type not in df["Verified_CellType"].cat.categories
        ):
            df["Verified_CellType"] = df["Verified_CellType"].cat.add_categories(
                [new_type]
            )
        df.loc[target_indices, "Verified_CellType"] = new_type

        return old_val

    def apply_quick_phenotype_change(self, obj_id: int, new_type: str, ref_col: str, sample_name: str) -> None:
        """Updates the DataFrame and swaps the active visual mask overlay."""
        new_type = str(new_type).strip()
        if not new_type:
            return
        ref_col = _normalize_curation_ref_col(ref_col)

        # 1. Update UI dropdowns (sync both combo_ref and combo_quick_type)
        for w in (getattr(self.ctx, "control_widget", None), getattr(self.ctx, "comparison_widget", None)):
            if w and hasattr(w, "combo_ref"):
                combo_r = w.combo_ref
                if hasattr(combo_r, "blockSignals"):
                    combo_r.blockSignals(True)
                if hasattr(combo_r, "findText"):
                    p_idx = combo_r.findText(_NO_PHENOTYPE_PLACEHOLDER)
                    if isinstance(p_idx, int) and p_idx >= 0 and hasattr(combo_r, "removeItem"):
                        combo_r.removeItem(p_idx)
                    r_idx = combo_r.findText(ref_col)
                    if isinstance(r_idx, int):
                        if r_idx < 0 and hasattr(combo_r, "addItem"):
                            combo_r.addItem(ref_col)
                            if hasattr(combo_r, "setCurrentText"):
                                combo_r.setCurrentText(ref_col)
                        elif r_idx >= 0 and hasattr(combo_r, "setCurrentIndex"):
                            combo_r.setCurrentIndex(r_idx)
                if hasattr(combo_r, "setEnabled"):
                    combo_r.setEnabled(True)
                if hasattr(combo_r, "blockSignals"):
                    combo_r.blockSignals(False)
            if w and hasattr(w, "combo_quick_type"):
                items = [w.combo_quick_type.itemText(i).strip() for i in range(w.combo_quick_type.count())]
                if new_type not in items:
                    w.combo_quick_type.addItem(new_type)
        if hasattr(self.ctx.state, "selected_phenotype_col"):
            self.ctx.state.selected_phenotype_col = ref_col

        old_type = self._get_cell_phenotype(obj_id, sample_name, ref_col)
        if old_type == "Unassigned":
            old_type = None

        if old_type == new_type:
            return

        # 2. Update resolved_dfs for sample_name
        if hasattr(self.ctx.state, "resolved_dfs") and sample_name in self.ctx.state.resolved_dfs:
            s_df = self.ctx.state.resolved_dfs[sample_name]
            prev = self._update_df_row(s_df, obj_id, sample_name, new_type, ref_col)
            if prev and not old_type:
                old_type = prev

        # 3. Update current_mapped_df
        curr_df = getattr(self.ctx.state, "current_mapped_df", None)
        curr_updated = False
        if curr_df is not None:
            prev = self._update_df_row(curr_df, obj_id, sample_name, new_type, ref_col)
            curr_updated = prev is not None
            if prev and not old_type:
                old_type = prev

        # 4. Update master_df (or features_df when master_df is None)
        m_df = self._resolve_active_source_df()
        if m_df is not None:
            prev = self._update_df_row(m_df, obj_id, sample_name, new_type, ref_col)
            if prev and not old_type:
                old_type = prev

        # Mirror into features_df, master_df, suffix-variant resolved_dfs keys, and AnnData
        sync_fn = getattr(self.ctx.state, "sync_phenotype_column", None)
        if callable(sync_fn):
            for col in dict.fromkeys(("Verified_CellType", ref_col)):
                sync_fn(col, m_df)

        # Rebuild current_mapped_df from resolved_dfs only if it was missing or unpopulated
        if (
            (curr_df is None or not curr_updated)
            and hasattr(self.ctx.state, "resolved_dfs")
            and self.ctx.state.resolved_dfs
        ):
            loaded_keys = [
                sn
                for sn in self.ctx.state.sample_layers_map.keys()
                if sn in self.ctx.state.resolved_dfs
            ]
            if not loaded_keys:
                loaded_keys = list(self.ctx.state.resolved_dfs.keys())
            if loaded_keys:
                all_dfs = [self.ctx.state.resolved_dfs[sn] for sn in loaded_keys]
                self.ctx.state.current_mapped_df = pd.concat(all_dfs, ignore_index=True)

        # 5. Visual Mask / Phenotype Labels / Centroid Points Updating on Napari Canvas
        pheno_labels_layers = self._find_phenotype_labels_layers(sample_name)
        handled_by_pheno_labels = False
        if pheno_labels_layers:
            hex_c = self._resolve_phenotype_color(new_type)
            rgba = hex_to_rgba_tuple(hex_c)
            mosaic_slot = (getattr(self.ctx.state, "mosaic_core_slots", None) or {}).get(sample_name) or {}
            for p_lyr in pheno_labels_layers:
                p_meta = getattr(p_lyr, "metadata", None)
                if not isinstance(p_meta, dict):
                    continue
                target_cid = (
                    int(mosaic_slot.get("id_offset", 0)) + int(obj_id)
                    if p_meta.get("mosaic")
                    else int(obj_id)
                )
                p_meta.setdefault("cell_to_type", {})[target_cid] = new_type
                p_meta.setdefault("type_to_rgba", {}).setdefault(new_type, rgba)
                p_meta.setdefault("phenotype_visible", {})[new_type] = True
                if p_meta.get("id_mode") == "lut":
                    type_to_code = p_meta.setdefault("type_to_code", {})
                    if new_type not in type_to_code:
                        next_code = max([0, *[int(c) for c in type_to_code.values()]]) + 1
                        type_to_code[new_type] = next_code
                    lut_arr = p_meta.get("lut_arr")
                    if lut_arr is not None and 0 <= target_cid < len(lut_arr):
                        lut_arr[target_cid] = np.uint16(type_to_code[new_type])
                        if hasattr(p_lyr, "data"):
                            p_lyr.data = p_lyr.data
                update_phenotype_labels_colormap(p_lyr, sync_visibility=True)
                handled_by_pheno_labels = True
            lw = getattr(self.ctx, "legend_widget", None)
            if lw is not None and hasattr(lw, "add_ref_ct_row"):
                existing_names = {getattr(r, "name", "") for r in getattr(lw, "ref_ct_rows", ())}
                if new_type not in existing_names:
                    lw.add_ref_ct_row(pheno_labels_layers[0], new_type, hex_c, layers=pheno_labels_layers)

        mask = self.ctx.state.masks_map.get(sample_name)
        if mask is None and sample_name == getattr(self.ctx.state, "current_sample_name", None):
            mask = getattr(self.ctx.state, "current_mask", None)

        s_layers = self.ctx.state.sample_layers_map.get(sample_name, [])
        if not s_layers and getattr(self.ctx, "viewer", None) is not None:
            s_layers = list(self.ctx.viewer.layers)

        base_markers = set(self.ctx.state.markers) if getattr(self.ctx.state, "markers", None) else set()
        raw_mask_0 = self._unwrap_level0(mask)
        mask_shape_2d = (
            (int(raw_mask_0.shape[-2]), int(raw_mask_0.shape[-1]))
            if (raw_mask_0 is not None and getattr(raw_mask_0, "ndim", 0) >= 2)
            else None
        )

        def _is_phenotype_layer(l, target_name: Optional[str] = None) -> bool:
            is_img = isinstance(l, Image) if Image else False
            if not (is_img or getattr(l, "__class__", type(l)).__name__ == 'Image'):
                return False
            if mask_shape_2d is not None and getattr(l.data, "shape", None) != mask_shape_2d:
                return False
            if not isinstance(l.data, np.ndarray) or hasattr(l.data, "compute"):
                return False
            b_name = get_layer_base_name(l)
            if target_name is not None and b_name.lower() != target_name.strip().lower():
                return False
            if (
                b_name in base_markers
                or "segmentation" in b_name.lower()
                or "mask" in b_name.lower()
                or "bounds" in b_name.lower()
                or "centroid" in b_name.lower()
            ):
                return False
            return True

        has_legacy_img_pheno = any(_is_phenotype_layer(lyr) for lyr in s_layers)
        if (not handled_by_pheno_labels or has_legacy_img_pheno) and _has_positive_labels(raw_mask_0):
            if hasattr(raw_mask_0, "compute"):
                raw_mask_0 = raw_mask_0.compute()
            mask_np = np.asarray(raw_mask_0)
            mask_bool = (mask_np == obj_id)

            # 1. Unconditionally clear this cell from ALL other phenotype layers for this sample
            for lyr in s_layers:
                if _is_phenotype_layer(lyr):
                    b_name = get_layer_base_name(lyr)
                    if b_name.lower() != new_type.lower():
                        if np.any(lyr.data[mask_bool] > 0):
                            new_data = lyr.data.copy()
                            new_data[mask_bool] = 0
                            lyr.data = new_data

            # 2. Add this cell to the target phenotype layer for this sample
            new_layer = next((l for l in s_layers if _is_phenotype_layer(l, new_type)), None)
            if new_layer is not None:
                new_data = new_layer.data.copy()
                new_data[mask_bool] = 1
                new_layer.data = new_data
                new_layer.visible = True
            elif not handled_by_pheno_labels:
                self._create_phenotype_layer(sample_name, new_type, mask_bool, s_layers)
        elif not handled_by_pheno_labels and not self._try_recolor_consolidated_layer(
            int(obj_id), new_type, sample_name, s_layers
        ):
            self._move_cell_between_centroid_layers(
                obj_id=int(obj_id),
                new_type=new_type,
                sample_name=sample_name,
                s_layers=s_layers,
            )

        # 6. Trigger metrics, expression, phenotyper, and analyzer sync
        iris_log(
            "IRIS-Viewer",
            "Curation",
            f"Reclassified cell #{obj_id} ({sample_name or 'active'}) -> '{new_type}'.",
        )
        if hasattr(self.ctx, "_update_dashboard_metrics"):
            self.ctx._update_dashboard_metrics()
        if hasattr(self.ctx, "expression_widget") and hasattr(self.ctx.expression_widget, "refresh"):
            self.ctx.expression_widget.refresh()
        active_fn = getattr(self.ctx.state, "get_active_df", None)
        active_df = active_fn() if callable(active_fn) else None
        if active_df is None or active_df.empty:
            src_df = self._resolve_active_source_df()
            active_df = (
                src_df
                if (src_df is not None and not src_df.empty)
                else getattr(self.ctx.state, "current_mapped_df", None)
            )
        sync_fn = getattr(self.ctx, "sync_downstream_panels", None)
        if callable(sync_fn):
            sync_fn(df=active_df, col=ref_col)
        else:
            ap = getattr(self.ctx, "analyzer_panel", None)
            if ap is not None and hasattr(ap, "set_data") and active_df is not None:
                cw = getattr(self.ctx, "control_widget", None)
                scale_val = (
                    float(cw.spin_scale.value())
                    if cw is not None and hasattr(cw, "spin_scale")
                    else float(getattr(self.ctx.state, "scale_factor", 1.0) or 1.0)
                )
                ap.set_data(
                    df=active_df,
                    markers=list(getattr(self.ctx.state, "markers", []) or []),
                    celltype_col=ref_col,
                    scale_factor=scale_val,
                    ctx=self.ctx,
                )

    def _resolve_phenotype_color(self, type_name: str) -> str:
        """Resolve and persist hex color for *type_name*."""
        ctx = self.ctx
        if hasattr(ctx.state, "celltype_colors") and type_name.lower() in ctx.state.celltype_colors:
            hex_color = ctx.state.celltype_colors[type_name.lower()]
        elif hasattr(ctx.state, "celltype_colors") and type_name in ctx.state.celltype_colors:
            hex_color = ctx.state.celltype_colors[type_name]
        elif hasattr(ctx, "color_svc") and type_name.lower() in ctx.color_svc.celltype_colors:
            hex_color = ctx.color_svc.celltype_colors[type_name.lower()]
        elif hasattr(ctx, "multi_sample_svc") and type_name.lower() in ctx.multi_sample_svc.CELLTYPE_COLORS:
            hex_color = ctx.multi_sample_svc.CELLTYPE_COLORS[type_name.lower()]
        else:
            idx = abs(hash(type_name)) % len(DEFAULT_CELLTYPE_PALETTE)
            hex_color = DEFAULT_CELLTYPE_PALETTE[idx]

        if hasattr(ctx.state, "celltype_colors"):
            ctx.state.celltype_colors[type_name] = hex_color
            ctx.state.celltype_colors[type_name.lower()] = hex_color
        if hasattr(ctx, "color_svc"):
            ctx.color_svc.celltype_colors[type_name.lower()] = hex_color
        if hasattr(ctx, "multi_sample_svc"):
            ctx.multi_sample_svc.CELLTYPE_COLORS[type_name.lower()] = hex_color
        return hex_color

    def _resolve_cell_coords_yx(
        self, obj_id: int, sample_name: str, s_layers: list
    ) -> Optional[Tuple[float, float]]:
        """Look up ``(Pos_Y, Pos_X)`` for *obj_id* from state DataFrames or Points layers."""
        candidates: List[Optional[pd.DataFrame]] = []
        if hasattr(self.ctx.state, "resolved_dfs") and sample_name in self.ctx.state.resolved_dfs:
            candidates.append(self.ctx.state.resolved_dfs[sample_name])
        candidates.append(getattr(self.ctx.state, "current_mapped_df", None))
        candidates.append(self._resolve_active_source_df())

        for df in candidates:
            if df is None or df.empty or "ObjectNumber" not in df.columns:
                continue
            sub = get_sample_sub_df(df, sample_name) if ("Image" in df.columns and sample_name) else df
            if sub.empty or "ObjectNumber" not in sub.columns:
                continue
            if not {"Pos_X", "Pos_Y"}.issubset(sub.columns):
                try:
                    sub = sub.copy()
                    ensure_spatial_coordinates(sub)
                except (ValueError, KeyError):
                    continue
            m = pd.to_numeric(sub["ObjectNumber"], errors="coerce") == obj_id
            if m.any():
                row = sub.loc[m].iloc[0]
                yv = float(pd.to_numeric(row["Pos_Y"], errors="coerce"))
                xv = float(pd.to_numeric(row["Pos_X"], errors="coerce"))
                if np.isfinite(yv) and np.isfinite(xv):
                    return yv, xv

        for lyr in s_layers:
            if not self._is_centroid_phenotype_layer(lyr, sample_name):
                continue
            meta = getattr(lyr, "metadata", None)
            oid_list = meta.get("object_ids") if isinstance(meta, dict) else None
            if isinstance(oid_list, list) and obj_id in oid_list:
                idx = oid_list.index(obj_id)
                pts = np.asarray(getattr(lyr, "data", np.empty((0, 2))), dtype=np.float64)
                if pts.ndim == 2 and idx < pts.shape[0]:
                    return float(pts[idx, -2]), float(pts[idx, -1])
        return None

    @staticmethod
    def _is_mosaic_centroids_layer(lyr: Any) -> bool:
        """Return True for the viewer-level Virtual Mosaic Centroids layer keyed by sample + object."""
        meta = getattr(lyr, "metadata", None)
        if not isinstance(meta, dict):
            return False
        return bool(meta.get("consolidated_mosaic_centroids")) or (
            getattr(lyr, "name", "") == "Centroids"
            and "sample_names" in meta
            and "object_ids" in meta
        )

    def _try_recolor_consolidated_layer(
        self, obj_id: int, new_type: str, sample_name: str, s_layers: list
    ) -> bool:
        """Recolor *obj_id* in place on consolidated Centroids layers; return True when handled."""
        viewer = getattr(self.ctx, "viewer", None)
        mosaic_lyrs = [
            lyr
            for lyr in (list(viewer.layers) if viewer is not None else s_layers)
            if self._is_mosaic_centroids_layer(lyr)
        ]
        if mosaic_lyrs:
            target = normalize_sample_id(sample_name)
            targets: List[Tuple[Any, List[int]]] = []
            for lyr in mosaic_lyrs:
                meta = lyr.metadata
                hits = [
                    i
                    for i, (sn, oid) in enumerate(
                        zip(meta.get("sample_names") or (), meta.get("object_ids") or ())
                    )
                    if int(oid) == obj_id and normalize_sample_id(sn) == target
                ]
                if hits:
                    targets.append((lyr, hits))
        else:
            consolidated = [
                lyr for lyr in s_layers if is_consolidated_centroid_layer(lyr)
            ]
            if not consolidated or any(
                self._is_centroid_phenotype_layer(lyr, sample_name) for lyr in s_layers
            ):
                return False
            targets = []
            for lyr in consolidated:
                oid_list = lyr.metadata.get("object_ids")
                hits = [oid_list.index(obj_id)] if isinstance(oid_list, list) and obj_id in oid_list else []
                targets.append((lyr, hits))

        new_hex = self._resolve_phenotype_color(new_type)
        lw = getattr(self.ctx, "legend_widget", None)
        for c_lyr, hits in targets:
            c_meta = c_lyr.metadata
            phenos = list(c_meta.get("cell_phenotypes") or ())
            for idx in hits:
                if idx < len(phenos):
                    phenos[idx] = new_type
            # new list object invalidates refresh_consolidated_centroid_layer's LUT cache
            c_meta["cell_phenotypes"] = phenos
            leg = c_meta.setdefault("_iris_phenotype_legend", {})
            if isinstance(leg, dict):
                leg[new_type] = new_hex
            c_meta.setdefault("phenotype_visible", {})[new_type] = True
            refresh_consolidated_centroid_layer(c_lyr, sync_visibility=True)
            if lw is not None and hasattr(lw, "add_ref_ct_row") and not any(
                getattr(r, "name", "") == new_type for r in getattr(lw, "ref_ct_rows", ())
            ):
                lw.add_ref_ct_row(c_lyr, new_type, new_hex, layers=[c_lyr])
        # A mosaic canvas never gets per-sample Points layers (they would land at (0, 0))
        return True

    def _move_cell_between_centroid_layers(
        self,
        *,
        obj_id: int,
        new_type: str,
        sample_name: str,
        s_layers: list,
    ) -> None:
        """Move *obj_id* coordinates between maskless per-phenotype Points layers."""
        coords_yx = self._resolve_cell_coords_yx(obj_id, sample_name, s_layers)
        pt_size = float(getattr(self.ctx.state, "centroid_point_size", 6) or 6)

        for lyr in list(s_layers):
            if not self._is_centroid_phenotype_layer(lyr, sample_name):
                continue
            if get_layer_base_name(lyr).lower() == new_type.lower():
                continue
            meta = getattr(lyr, "metadata", None)
            oid_list = list(meta.get("object_ids") or []) if isinstance(meta, dict) else []
            if obj_id not in oid_list:
                continue
            keep_indices = [i for i, oid in enumerate(oid_list) if oid != obj_id]
            meta["object_ids"] = [oid_list[i] for i in keep_indices]
            pts = np.asarray(getattr(lyr, "data", np.empty((0, 2))), dtype=np.float64)
            if len(keep_indices) == 0 or pts.ndim != 2:
                lyr.data = np.empty((0, 2), dtype=np.float64)
            else:
                lyr.data = pts[keep_indices]
                src_hex = self._resolve_phenotype_color(get_layer_base_name(lyr))
                try:
                    if hasattr(lyr, "size"):
                        lyr.size = pt_size
                    if hasattr(lyr, "face_color"):
                        lyr.face_color = src_hex
                except Exception:
                    pass
            if hasattr(lyr, "refresh"):
                try:
                    lyr.refresh()
                except Exception:
                    pass

        if coords_yx is None:
            return

        new_pt = np.array([[coords_yx[0], coords_yx[1]]], dtype=np.float64)
        new_layer = next(
            (l for l in s_layers if self._is_centroid_phenotype_layer(l, sample_name, new_type)),
            None,
        )
        if new_layer is not None:
            meta = getattr(new_layer, "metadata", None)
            if not isinstance(meta, dict):
                meta = {}
                new_layer.metadata = meta
            oid_list = list(meta.get("object_ids") or [])
            if obj_id not in oid_list:
                oid_list.append(int(obj_id))
                meta["object_ids"] = oid_list
                old_pts = np.asarray(
                    getattr(new_layer, "data", np.empty((0, 2))), dtype=np.float64
                )
                if old_pts.size == 0 or old_pts.ndim != 2:
                    new_layer.data = new_pt
                else:
                    new_layer.data = np.vstack([old_pts, new_pt])
                target_hex = self._resolve_phenotype_color(new_type)
                try:
                    if hasattr(new_layer, "current_size"):
                        new_layer.current_size = pt_size
                    if hasattr(new_layer, "size"):
                        new_layer.size = pt_size
                    if hasattr(new_layer, "current_face_color"):
                        new_layer.current_face_color = target_hex
                    if hasattr(new_layer, "face_color"):
                        new_layer.face_color = target_hex
                    if hasattr(new_layer, "border_color"):
                        new_layer.border_color = "transparent"
                    if hasattr(new_layer, "border_width"):
                        new_layer.border_width = 0.05
                except Exception:
                    pass
                if hasattr(new_layer, "refresh"):
                    try:
                        new_layer.refresh()
                    except Exception:
                        pass
            new_layer.visible = True
        else:
            self._create_centroid_phenotype_layer(
                sample_name, new_type, new_pt, [int(obj_id)], s_layers
            )

    def _register_new_phenotype_layer(
        self, lyr: Any, sample_name: str, type_name: str, hex_color: str, s_layers: list
    ) -> None:
        """Attach newly created phenotype layer to sample map, sync service, and Legend."""
        ctx = self.ctx
        if lyr not in s_layers:
            s_layers.append(lyr)
        if sample_name:
            if sample_name not in ctx.state.sample_layers_map:
                ctx.state.sample_layers_map[sample_name] = []
            if lyr not in ctx.state.sample_layers_map[sample_name]:
                ctx.state.sample_layers_map[sample_name].append(lyr)

        if hasattr(ctx, "multi_sample_svc"):
            ctx.multi_sample_svc._register_layer(lyr, type_name)
            already_in_legend = False
            if hasattr(ctx, "legend_widget") and hasattr(ctx.legend_widget, "ref_ct_rows"):
                already_in_legend = any(r.name == type_name for r in ctx.legend_widget.ref_ct_rows)
            elif hasattr(ctx.multi_sample_svc, "_added_master_legends"):
                already_in_legend = type_name in ctx.multi_sample_svc._added_master_legends

            if not already_in_legend and hasattr(ctx, "legend_widget"):
                ctx.legend_widget.add_ref_ct_row(lyr, type_name, hex_color)
                ctx.multi_sample_svc._added_master_legends.add(type_name)
        elif hasattr(ctx, "legend_widget"):
            already_in_legend = any(
                r.name == type_name for r in getattr(ctx.legend_widget, "ref_ct_rows", [])
            )
            if not already_in_legend:
                ctx.legend_widget.add_ref_ct_row(lyr, type_name, hex_color)

    def _create_centroid_phenotype_layer(
        self,
        sample_name: str,
        type_name: str,
        coords: np.ndarray,
        obj_ids: List[int],
        s_layers: list,
    ) -> None:
        """Create a new centroid Points layer and Legend row for a brand-new phenotype."""
        ctx = self.ctx
        hex_color = self._resolve_phenotype_color(type_name)
        ref_lyr = next(
            (l for l in s_layers if f"Bounds - {sample_name}" in getattr(l, "name", "")),
            None,
        ) or (s_layers[0] if s_layers else None)
        scale_val = ref_lyr.scale if ref_lyr is not None else (1.0, 1.0)
        translation = ref_lyr.translate if ref_lyr is not None else (0.0, 0.0)
        pt_size = float(getattr(ctx.state, "centroid_point_size", 6) or 6)
        blending_mode = resolve_points_blending()
        pts_kwargs = {
            "name": type_name,
            "size": pt_size,
            "face_color": hex_color,
            "border_width": 0.05,
            "border_width_is_relative": True,
            "border_color": "transparent",
            "opacity": 0.9,
            "visible": True,
            "scale": scale_val,
            "translate": translation,
            "metadata": {
                "sample_name": sample_name,
                "cell_type": type_name,
                "base_name": type_name,
                "layer_type": "phenotype",
                "representation": "centroid",
                "_iris_phenotype_legend": {type_name: hex_color},
                "object_ids": list(obj_ids),
            },
        }
        try:
            lyr = ctx.viewer.add_points(coords, blending=blending_mode, **pts_kwargs)
        except Exception:
            lyr = ctx.viewer.add_points(coords, blending="translucent", **pts_kwargs)
        try:
            lyr.translate = translation
        except Exception:
            pass
        self._register_new_phenotype_layer(lyr, sample_name, type_name, hex_color, s_layers)
        if hasattr(ctx, "legend_widget") and hasattr(
            ctx.legend_widget, "set_centroid_mode_active"
        ):
            ctx.legend_widget.set_centroid_mode_active(True, pt_size)

    def _create_phenotype_layer(self, sample_name: str, type_name: str, mask_bool: np.ndarray, s_layers: list) -> None:
        """Create a new binary mask overlay layer for a previously unrepresented phenotype."""
        ctx = self.ctx
        hex_color = self._resolve_phenotype_color(type_name)

        ref_lyr = next((l for l in s_layers if f"Bounds - {sample_name}" in l.name), None) or (s_layers[0] if s_layers else None)
        scale_val = ref_lyr.scale if ref_lyr is not None else (1.0, 1.0)
        translation = ref_lyr.translate if ref_lyr is not None else (0.0, 0.0)

        mask_bin = np.zeros(mask_bool.shape, dtype=np.uint8)
        mask_bin[mask_bool] = 1

        colors = np.array([[0, 0, 0, 0], list(mcolors.to_rgb(hex_color)) + [1.0]])
        lyr = ctx.viewer.add_image(
            mask_bin, name=type_name, opacity=0.8, visible=True,
            blending="translucent", colormap=Colormap(colors),
            contrast_limits=[0, 1], scale=scale_val,
            metadata={"sample_name": sample_name, "cell_type": type_name, "layer_type": "phenotype"},
        )
        lyr.translate = translation
        self._register_new_phenotype_layer(lyr, sample_name, type_name, hex_color, s_layers)
