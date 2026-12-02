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

from typing import Any

from iris_viewer.widgets.phenotyping.canvas_patch_grid import (
    CANVAS_GRID_MODES,
    GRID_MODE_ALL_CLUSTERS,
    GRID_MODE_MARKER_SPLIT,
    GRID_MODE_SELECTED_CLUSTER,
    CanvasPatchGridController,
)
from iris_viewer.widgets.phenotyping.ensemble_inspector_widgets import (
    combine_whole_cell_mask,
    extract_patch_contour_polylines,
    extract_positive_cell_id,
    resolve_patch_mask_and_target_id,
)
from iris_viewer.widgets.phenotyping.gating_studio_dialog import GatingStudioDialog
from iris_viewer.widgets.phenotyping.hierarchy import GatingHierarchyNode
from iris_viewer.widgets.phenotyping.manual_gating import ManualGatingWidget
from iris_viewer.widgets.phenotyping.panel import PhenotyperPanelWidget
from iris_viewer.widgets.phenotyping.patch_gallery_widget import (
    ChannelRolesDialog,
    DiskBackedFOVPatchProvider,
    IRISGridDialog,
    PriorMarkerMatrixDialog,
    QuantitativeProfileDialog,
    SpatialPatchGalleryWidget,
)
from iris_viewer.widgets.phenotyping.sample_impact_dialog import SampleImpactDialog
from iris_viewer.widgets.phenotyping.thresholding import (
    arcsinh_transform,
    assess_gating_quality,
    compute_optimal_threshold,
    find_sample_column,
    log10_transform,
)

__all__ = [
    "arcsinh_transform",
    "log10_transform",
    "compute_optimal_threshold",
    "assess_gating_quality",
    "find_sample_column",
    "GatingHierarchyNode",
    "SampleImpactDialog",
    "GatingStudioDialog",
    "ManualGatingWidget",
    "PhenotyperPanelWidget",
    "HITLEnsembleStudioDialog",
    "CanvasPatchGridController",
    "GRID_MODE_ALL_CLUSTERS",
    "GRID_MODE_SELECTED_CLUSTER",
    "GRID_MODE_MARKER_SPLIT",
    "CANVAS_GRID_MODES",
    "SpatialPatchGalleryWidget",
    "DiskBackedFOVPatchProvider",
    "ChannelRolesDialog",
    "IRISGridDialog",
    "PriorMarkerMatrixDialog",
    "QuantitativeProfileDialog",
    "combine_whole_cell_mask",
    "extract_positive_cell_id",
    "resolve_patch_mask_and_target_id",
    "extract_patch_contour_polylines",
]


def __getattr__(name: str) -> Any:
    """Lazily resolve heavy studio symbols on demand."""
    if name == "HITLEnsembleStudioDialog":
        from iris_viewer.widgets.phenotyping.ensemble_studio_dialog import (
            HITLEnsembleStudioDialog,
        )

        return HITLEnsembleStudioDialog
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
