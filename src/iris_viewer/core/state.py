"""Runtime application state container and JSON session serializer.

- Holds shared in-place collections for images, masks, QC, and features
- Serializes lightweight scalars to session JSON without storing large arrays
"""
from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from iris_viewer.engine.artifact_qc import coerce_region_classes, default_region_classes


def normalize_coordinate_units(units: Optional[str]) -> str:
    """Normalize a coordinate-unit specifier to 'auto', 'px', or 'um'."""
    if units is None:
        return "auto"
    norm = str(units).strip().lower()
    if norm in ("auto", "auto (px / µm)", "auto (px / um)", ""):
        return "auto"
    if norm in ("px", "pixel", "pixels", "pixels (px)"):
        return "px"
    if norm in (
        "um",
        "µm",
        "μm",
        "micron",
        "microns",
        "micrometer",
        "micrometers",
        "micrometres",
        "micrometers (µm)",
        "micrometers (um)",
    ):
        return "um"
    return "auto"


class ViewerAppState:
    """Complete runtime state for IRIS-Viewer."""

    def __init__(self) -> None:
        # Image & File Management
        self.image_dir: Optional[Path] = None
        self.file_map: Dict[str, Path] = {}        # sample_name -> Path
        self.markers: List[str] = []
        self.current_sample_name: Optional[str] = None
        self.raw_image: Optional[np.ndarray] = None        # (C, H, W)
        self.raw_image_pyramid: List[Any] = []
        self.channel_contrast_limits: Dict[str, list] = {} # marker -> [lo, hi]
        # Persistent Marker & Cell-Type Color Maps
        self.channel_colors: Dict[str, str] = {}            # marker_name -> hex_color
        self.celltype_colors: Dict[str, str] = {}           # celltype_name -> hex_color

        # Segmentation Results
        # method_name -> {'nuclear': ndarray, 'cytoplasm': ndarray|None}
        self.segmentation_results: Dict[str, Dict[str, Optional[np.ndarray]]] = {}
        self.segmentation_status: Dict[str, str] = {}     # step_key -> status

        # Active Method & Multi-Model Disagreement Analysis
        self.active_segmentation_method: Optional[str] = None
        self.disagreement_report: Any = None
        self.disagreement_heatmap: Optional[np.ndarray] = None
        self.preview_roi_bbox: Optional[Tuple[int, int, int, int]] = None

        # Feature Extraction
        self.features_df: Optional[pd.DataFrame] = None
        self.features_adata: Any = None

        # Active Mask References
        self.current_mask: Optional[np.ndarray] = None     # active nuclear mask
        self.cytoplasm_mask: Optional[np.ndarray] = None   # active/last loaded cytoplasm mask

        # Multi-Sample Canvas
        # sample_name -> raw multi-channel image array (C, H, W)
        self.multi_sample_images: Dict[str, np.ndarray] = {}
        # sample_name -> list of napari layers for that sample
        self.sample_layers_map: Dict[str, List[Any]] = {}
        # sample_name -> nuclear mask (uint32)
        self.masks_map: Dict[str, np.ndarray] = {}
        # sample_name -> resolved annotation DataFrame
        self.resolved_dfs: Dict[str, pd.DataFrame] = {}
        # sample_name -> tissue area (px² or µm²)
        self.areas_map: Dict[str, float] = {}
        # concat of all currently displayed sample DataFrames
        self.current_mapped_df: Optional[pd.DataFrame] = None
        # IrisDataAdapter instance (set by MultiSampleService)
        self._data_adapter = None
        self.tma_canvas_mode: str = "auto"
        self.virtual_mosaic_threshold: int = 16
        self.mosaic_core_slots: Dict[str, Dict[str, Any]] = {}
        self.mosaic_id_ranges: List[Tuple[int, int, str]] = []

        # Annotation Master File
        self.master_df: Optional[pd.DataFrame] = None
        self.master_adata: Any = None

        # Batch Processing
        self.batch_queue: List[str] = []
        self.batch_results: Dict[str, Dict] = {}      # sample -> result dict

        # Persistent UI Settings
        self.persistent_settings: Dict[str, Any] = {}

        # User-Defined Channel Groups, Pipeline Presets & Saved Mask Index
        self.channel_groups: Dict[str, List[str]] = {}
        self.pipeline_configs: List[Dict[str, Any]] = []
        self.saved_mask_index: Dict[str, Dict[str, Path]] = {}
        self.saved_masks_dir: Optional[Path] = None

        # Workspace Session & Centroid Representation Settings
        self.annotation_path: Optional[Path] = None
        self.active_canvas_samples: List[str] = []
        self.canvas_grid_cols: int = 4
        self.canvas_grid_gap: int = 10
        self.selected_phenotype_col: str = "cell_type"
        self.centroid_point_size: int = 6
        self.compute_device: str = "auto"

        # Artifact QC & Region Exclusion
        self.exclusion_masks: Dict[str, np.ndarray] = {}
        self.annotated_region_masks: Dict[str, np.ndarray] = {}
        self.artifact_class_maps: Dict[str, np.ndarray] = {}
        self.artifact_annotations: Dict[str, List[Dict[str, Any]]] = {}
        self.region_classes: List[Dict[str, Any]] = [
            c.to_dict() for c in default_region_classes()
        ]
        self.artifact_classifier: Any = None
        self.apply_artifact_exclusion: bool = True

        # Spatial Scale Calibration
        self.scale_factor: float = 1.0
        self.scale_calibrated: bool = False
        self.coordinate_units: str = "auto"

        # Independent Outer Segmentation Contour
        self.outer_contour_enabled: bool = False
        self.outer_contour_color: str = "#111111"
        self.outer_contour_width: int = 1

    # Spatial Scale Calibration

    def set_coordinate_units(self, units: Optional[str]) -> str:
        """Update preferred input coordinate units ('auto', 'px', or 'um')."""
        self.coordinate_units = normalize_coordinate_units(units)
        return self.coordinate_units

    def set_scale_calibration(self, scale_factor: float, calibrated: bool) -> None:
        """Update physical pixel calibration factor (um/px) and unit mode."""
        is_cal = bool(calibrated)
        if not is_cal:
            val = 1.0
        else:
            try:
                val = float(scale_factor)
            except (TypeError, ValueError):
                val = 1.0
            if not np.isfinite(val) or val <= 0.0:
                val = 1.0
        self.scale_factor = val
        self.scale_calibrated = is_cal

    def length_unit(self) -> str:
        """Return active linear spatial unit ('µm' if calibrated, else 'px')."""
        return "µm" if self.scale_calibrated else "px"

    def area_unit(self) -> str:
        """Return active areal spatial unit ('µm²' if calibrated, else 'px²')."""
        return "µm²" if self.scale_calibrated else "px²"

    # Active Mask Selection

    def get_active_masks(self) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        """Return ``(nuclear_mask, cytoplasm_mask)`` for the active segmentation method.

        Falls back to ``(self.current_mask, self.cytoplasm_mask)`` when no active
        method is selected or not yet populated in ``segmentation_results``.
        """
        method = self.active_segmentation_method
        if method and method in self.segmentation_results:
            entry = self.segmentation_results[method]
            return entry.get("nuclear"), entry.get("cytoplasm")
        return self.current_mask, self.cytoplasm_mask

    def set_active_segmentation_method(
        self, method_name: Optional[str]
    ) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        """Select *method_name* from ``segmentation_results`` and sync mask pointers.

        Returns ``(nuclear_mask, cytoplasm_mask)`` for the selected method, or
        ``(None, None)`` if *method_name* is ``None`` or absent.
        """
        if not method_name or method_name not in self.segmentation_results:
            self.active_segmentation_method = None
            self.current_mask = None
            self.cytoplasm_mask = None
            return None, None

        entry = self.segmentation_results[method_name]
        nuc = entry.get("nuclear")
        cyto = entry.get("cytoplasm")
        self.active_segmentation_method = method_name
        self.current_mask = nuc
        self.cytoplasm_mask = cyto
        return nuc, cyto

    # Lifecycle

    def reset_sample_state(self) -> None:
        """Reset per-sample volatile data while preserving global config."""
        self.raw_image = None
        self.raw_image_pyramid.clear()
        self.mosaic_core_slots.clear()
        self.mosaic_id_ranges.clear()
        self.channel_contrast_limits.clear()
        self.segmentation_results.clear()
        self.segmentation_status.clear()
        self.active_segmentation_method = None
        self.disagreement_report = None
        self.disagreement_heatmap = None
        self.preview_roi_bbox = None
        self.features_df = None
        self.features_adata = None
        self.current_mask = None
        self.cytoplasm_mask = None
        self.multi_sample_images.clear()
        self.sample_layers_map.clear()
        self.active_canvas_samples.clear()
        self.masks_map.clear()
        self.resolved_dfs.clear()
        self.areas_map.clear()
        self.current_mapped_df = None
        self.annotated_region_masks.clear()

    def reset_all(self) -> None:
        """Full state reset — clears everything including directory and markers."""
        self.__init__()

    # AnnData Synchronization

    def _sync_df_to_anndata(
        self, current_adata: Any, df: Optional[pd.DataFrame]
    ) -> Any:
        """Synchronize *df* into *current_adata* via lazy ``iris_common.anndata_io``."""
        if df is None or not isinstance(df, pd.DataFrame) or df.empty:
            return current_adata
        try:
            from iris_common.anndata_io import (
                dataframe_to_anndata,
                sync_dataframe_to_anndata,
            )
        except ImportError:
            return current_adata

        markers = list(self.markers) if getattr(self, "markers", None) else None
        try:
            if current_adata is None:
                adata = dataframe_to_anndata(df, markers=markers)
            else:
                adata = sync_dataframe_to_anndata(current_adata, df, markers=markers)
        except Exception:
            try:
                adata = dataframe_to_anndata(df, markers=markers)
            except Exception:
                return current_adata

        if adata is not None and isinstance(getattr(adata, "uns", None), dict):
            iris_uns = adata.uns.setdefault("iris", {})
            if isinstance(iris_uns, dict):
                iris_uns["scale_factor"] = (
                    float(self.scale_factor) if self.scale_calibrated else 1.0
                )
                iris_uns["scale_calibrated"] = bool(self.scale_calibrated)
        return adata

    def sync_master_anndata(self, df: Optional[pd.DataFrame] = None) -> Any:
        """Synchronize ``master_df`` (or *df*) into ``self.master_adata``."""
        target_df = df if df is not None else self.master_df
        if target_df is None:
            return self.master_adata
        self.master_adata = self._sync_df_to_anndata(self.master_adata, target_df)
        return self.master_adata

    def sync_features_anndata(self, df: Optional[pd.DataFrame] = None) -> Any:
        """Synchronize ``features_df`` (or *df*) into ``self.features_adata``."""
        target_df = df if df is not None else self.features_df
        if target_df is None:
            return self.features_adata
        self.features_adata = self._sync_df_to_anndata(self.features_adata, target_df)
        return self.features_adata

    # Session Persistence

    def to_session_dict(self, disagreement_threshold: float = 0.65) -> dict:
        """Serialize recoverable session scalar/config fields to a JSON-safe dict."""
        return {
            "version": 2,
            "image_dir": str(self.image_dir) if self.image_dir else None,
            "saved_masks_dir": str(self.saved_masks_dir) if self.saved_masks_dir else None,
            "annotation_path": str(self.annotation_path) if self.annotation_path else None,
            "markers": list(self.markers),
            "current_sample_name": self.current_sample_name,
            "active_canvas_samples": [str(s) for s in (self.active_canvas_samples or [])],
            "canvas_grid_cols": int(self.canvas_grid_cols),
            "canvas_grid_gap": int(self.canvas_grid_gap),
            "selected_phenotype_col": str(self.selected_phenotype_col or "cell_type"),
            "centroid_point_size": (
                int(round(self.centroid_point_size))
                if abs(
                    float(self.centroid_point_size)
                    - round(float(self.centroid_point_size))
                )
                < 1e-6
                else round(float(self.centroid_point_size), 3)
            ),
            "compute_device": str(self.compute_device or "auto"),
            "active_segmentation_method": self.active_segmentation_method,
            "disagreement_threshold": float(disagreement_threshold),
            "persistent_settings": self.persistent_settings,
            "channel_colors": self.channel_colors,
            "celltype_colors": self.celltype_colors,
            "channel_groups": {
                str(group): [str(marker) for marker in members]
                for group, members in self.channel_groups.items()
            },
            "pipeline_configs": copy.deepcopy(self.pipeline_configs),
            "region_classes": [
                c.to_dict() for c in coerce_region_classes(self.region_classes)
            ],
            "apply_artifact_exclusion": bool(self.apply_artifact_exclusion),
            "scale_factor": (
                float(self.scale_factor) if self.scale_calibrated else 1.0
            ),
            "scale_calibrated": bool(self.scale_calibrated),
            "coordinate_units": normalize_coordinate_units(
                getattr(self, "coordinate_units", "auto")
            ),
            "outer_contour_enabled": bool(self.outer_contour_enabled),
            "outer_contour_color": str(self.outer_contour_color or "#111111"),
            "outer_contour_width": max(1, min(5, int(self.outer_contour_width))),
        }

    @classmethod
    def from_session_dict(cls, data: dict) -> "ViewerAppState":
        """Restore a ``ViewerAppState`` from a plain dict (loaded from JSON)."""
        state = cls()
        if data.get("image_dir"):
            state.image_dir = Path(data["image_dir"])
        if data.get("saved_masks_dir"):
            state.saved_masks_dir = Path(data["saved_masks_dir"])
        if data.get("annotation_path"):
            state.annotation_path = Path(data["annotation_path"])
        state.markers = list(data.get("markers", []))
        state.current_sample_name = data.get("current_sample_name")
        raw_active = data.get("active_canvas_samples") or []
        if isinstance(raw_active, (list, tuple)):
            state.active_canvas_samples = [str(s) for s in raw_active if str(s).strip()]
        try:
            state.canvas_grid_cols = max(1, int(data.get("canvas_grid_cols", 4)))
        except (TypeError, ValueError):
            state.canvas_grid_cols = 4
        try:
            state.canvas_grid_gap = max(0, int(data.get("canvas_grid_gap", 10)))
        except (TypeError, ValueError):
            state.canvas_grid_gap = 10
        sel_col = data.get("selected_phenotype_col")
        state.selected_phenotype_col = str(sel_col).strip() if sel_col else "cell_type"
        try:
            pt_sz = max(1.0, min(200.0, float(data.get("centroid_point_size", 6))))
            state.centroid_point_size = (
                int(round(pt_sz)) if abs(pt_sz - round(pt_sz)) < 1e-6 else round(pt_sz, 3)
            )
        except (TypeError, ValueError):
            state.centroid_point_size = 6
        dev = data.get("compute_device")
        state.compute_device = str(dev).strip() if dev else "auto"
        active_method = data.get("active_segmentation_method")
        state.active_segmentation_method = str(active_method) if active_method else None
        state.persistent_settings = dict(data.get("persistent_settings", {}))
        state.channel_colors = dict(data.get("channel_colors", {}))
        state.celltype_colors = dict(data.get("celltype_colors", {}))
        raw_channel_groups = data.get("channel_groups") or {}
        if isinstance(raw_channel_groups, dict):
            state.channel_groups = {
                str(group): [str(marker) for marker in members]
                for group, members in raw_channel_groups.items()
                if isinstance(members, (list, tuple))
            }
        raw_pipeline_configs = data.get("pipeline_configs") or []
        if isinstance(raw_pipeline_configs, list):
            state.pipeline_configs = [
                copy.deepcopy(cfg)
                for cfg in raw_pipeline_configs
                if isinstance(cfg, dict)
            ]
        raw_region_classes = data.get("region_classes")
        if isinstance(raw_region_classes, list) and raw_region_classes:
            state.region_classes = [
                c.to_dict() for c in coerce_region_classes(raw_region_classes)
            ]
        else:
            state.region_classes = [c.to_dict() for c in default_region_classes()]
        state.apply_artifact_exclusion = bool(data.get("apply_artifact_exclusion", True))
        state.set_scale_calibration(
            data.get("scale_factor", 1.0),
            bool(data.get("scale_calibrated", False)),
        )
        state.set_coordinate_units(data.get("coordinate_units", "auto"))
        state.outer_contour_enabled = bool(data.get("outer_contour_enabled", False))
        raw_oc_color = data.get("outer_contour_color")
        state.outer_contour_color = (
            str(raw_oc_color).strip() if raw_oc_color else "#111111"
        )
        try:
            oc_w = int(data.get("outer_contour_width", 1))
            state.outer_contour_width = max(1, min(5, oc_w))
        except (TypeError, ValueError):
            state.outer_contour_width = 1
        return state

    def save_session(self, path: Path, disagreement_threshold: float = 0.65) -> None:
        """Write session JSON to *path*."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(self.to_session_dict(disagreement_threshold), fh, indent=2)

    @classmethod
    def load_session(cls, path: Path) -> tuple:
        """Load saved session JSON from *path* and return ``(ViewerAppState, raw_data)``."""
        with open(path, "r", encoding="utf-8") as fh:
            data = json.load(fh)
        return cls.from_session_dict(data), data
