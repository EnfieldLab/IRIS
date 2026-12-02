"""Re-exported single-cell phenotyping widgets, transforms, and gating utilities.

- Mathematical transforms (`arcsinh_transform`, `log10_transform`) and automated thresholding
- Hierarchical gating nodes (`GatingHierarchyNode`), `ManualGatingWidget`, and `GatingStudioDialog`
- `SampleImpactDialog` and `PhenotyperPanelWidget` coordinating gating, clustering, and ML/DL phenotyping
"""

from iris_viewer.widgets.phenotyping import (
    GatingHierarchyNode,
    GatingStudioDialog,
    ManualGatingWidget,
    PhenotyperPanelWidget,
    SampleImpactDialog,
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
]
