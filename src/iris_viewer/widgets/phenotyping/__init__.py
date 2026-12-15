"""Modular subpackage for single-cell multiplex spatial phenotyping.

Provides:
  - ``thresholding``: Mathematical transforms and automated thresholding helpers
  - ``hierarchy``: Hierarchical gating tree node representation
  - ``sample_impact_dialog``: Cohort-level sample impact and cross-core analysis
  - ``gating_studio_dialog``: Interactive multi-dimensional gating studio dialog
  - ``manual_gating``: Dock subpanel widget for manual gating
  - ``diagnostics_dialog``: Phenotyping diagnostics, Nimbus heatmap, and concordance
  - ``ensemble_inspector_widgets``: Patch renderer, quantitative profile, prior
    matrix editor, and single-cell evidence inspector
  - ``patch_gallery_widget``: Disk-backed patch provider, spatial gallery,
    ``IRISGridDialog``, and configuration dialogs
  - ``canvas_patch_grid``: Canvas-native Napari patch-grid projection and HUD
  - ``ensemble_studio_dialog``: Four-stage HITL active-learning ensemble studio
  - ``panel``: Main ``PhenotyperPanelWidget`` coordinating all phenotyping modes
"""

import importlib
from typing import Any

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "arcsinh_transform": ("iris_viewer.widgets.phenotyping.thresholding", "arcsinh_transform"),
    "log10_transform": ("iris_viewer.widgets.phenotyping.thresholding", "log10_transform"),
    "compute_optimal_threshold": (
        "iris_viewer.widgets.phenotyping.thresholding",
        "compute_optimal_threshold",
    ),
    "assess_gating_quality": (
        "iris_viewer.widgets.phenotyping.thresholding",
        "assess_gating_quality",
    ),
    "find_sample_column": ("iris_viewer.widgets.phenotyping.thresholding", "find_sample_column"),
    "GatingHierarchyNode": ("iris_viewer.widgets.phenotyping.hierarchy", "GatingHierarchyNode"),
    "SampleImpactDialog": (
        "iris_viewer.widgets.phenotyping.sample_impact_dialog",
        "SampleImpactDialog",
    ),
    "GatingStudioDialog": (
        "iris_viewer.widgets.phenotyping.gating_studio_dialog",
        "GatingStudioDialog",
    ),
    "ManualGatingWidget": ("iris_viewer.widgets.phenotyping.manual_gating", "ManualGatingWidget"),
    "PhenotyperPanelWidget": ("iris_viewer.widgets.phenotyping.panel", "PhenotyperPanelWidget"),
    "HITLEnsembleStudioDialog": (
        "iris_viewer.widgets.phenotyping.ensemble_studio_dialog",
        "HITLEnsembleStudioDialog",
    ),
    "CanvasPatchGridController": (
        "iris_viewer.widgets.phenotyping.canvas_patch_grid",
        "CanvasPatchGridController",
    ),
    "GRID_MODE_ALL_CLUSTERS": (
        "iris_viewer.widgets.phenotyping.canvas_patch_grid",
        "GRID_MODE_ALL_CLUSTERS",
    ),
    "GRID_MODE_SELECTED_CLUSTER": (
        "iris_viewer.widgets.phenotyping.canvas_patch_grid",
        "GRID_MODE_SELECTED_CLUSTER",
    ),
    "GRID_MODE_MARKER_SPLIT": (
        "iris_viewer.widgets.phenotyping.canvas_patch_grid",
        "GRID_MODE_MARKER_SPLIT",
    ),
    "CANVAS_GRID_MODES": (
        "iris_viewer.widgets.phenotyping.canvas_patch_grid",
        "CANVAS_GRID_MODES",
    ),
    "SpatialPatchGalleryWidget": (
        "iris_viewer.widgets.phenotyping.patch_gallery_widget",
        "SpatialPatchGalleryWidget",
    ),
    "DiskBackedFOVPatchProvider": (
        "iris_viewer.widgets.phenotyping.patch_gallery_widget",
        "DiskBackedFOVPatchProvider",
    ),
    "ChannelRolesDialog": (
        "iris_viewer.widgets.phenotyping.patch_gallery_widget",
        "ChannelRolesDialog",
    ),
    "IRISGridDialog": ("iris_viewer.widgets.phenotyping.patch_gallery_widget", "IRISGridDialog"),
    "PriorMarkerMatrixDialog": (
        "iris_viewer.widgets.phenotyping.patch_gallery_widget",
        "PriorMarkerMatrixDialog",
    ),
    "QuantitativeProfileDialog": (
        "iris_viewer.widgets.phenotyping.patch_gallery_widget",
        "QuantitativeProfileDialog",
    ),
    "combine_whole_cell_mask": (
        "iris_viewer.widgets.phenotyping.ensemble_inspector_widgets",
        "combine_whole_cell_mask",
    ),
    "extract_positive_cell_id": (
        "iris_viewer.widgets.phenotyping.ensemble_inspector_widgets",
        "extract_positive_cell_id",
    ),
    "resolve_patch_mask_and_target_id": (
        "iris_viewer.widgets.phenotyping.ensemble_inspector_widgets",
        "resolve_patch_mask_and_target_id",
    ),
    "extract_patch_contour_polylines": (
        "iris_viewer.widgets.phenotyping.ensemble_inspector_widgets",
        "extract_patch_contour_polylines",
    ),
}

__all__ = list(_LAZY_EXPORTS.keys())


def __getattr__(name: str) -> Any:
    """Lazily resolve phenotyping symbols on demand (PEP 562)."""
    target = _LAZY_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_path, attr_name = target
    module = importlib.import_module(module_path)
    value = getattr(module, attr_name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    """Include lazy exports in dir() listings."""
    return sorted(set(globals().keys()) | set(__all__))
