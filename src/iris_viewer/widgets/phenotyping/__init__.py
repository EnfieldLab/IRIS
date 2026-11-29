"""
iris_viewer.widgets.phenotyping
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Modular subpackage for single-cell multiplex spatial phenotyping, containing:
  - thresholding: Mathematical transforms & automated Otsu/valley thresholding
  - hierarchy: Hierarchical gating tree node representation
  - sample_impact_dialog: Cohort-level sample impact and cross-core distribution analysis
  - gating_studio_dialog: Interactive multi-dimensional gating studio dialog
  - manual_gating: Dock subpanel widget for manual gating
  - diagnostics_dialog: Phenotyping diagnostics, Nimbus heatmap, and method concordance
  - ensemble_studio_dialog: 4-stage HITL Ensemble Phenotyping Studio
  - panel: Main PhenotyperPanelWidget coordinating gating, clustering, ASTIR, MAPS, and HITL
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
    if name == "HITLEnsembleStudioDialog":
        from iris_viewer.widgets.phenotyping.ensemble_studio_dialog import (
            HITLEnsembleStudioDialog,
        )

        return HITLEnsembleStudioDialog
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
