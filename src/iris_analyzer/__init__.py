"""IRIS Analyzer spatial statistics, interaction, and microenvironment package.

- ``density``: polygonal ROI/hole geometry, concave hull estimation, tissue masking, and calibrated cell density
- ``proportion``: total, parent-lineage, and ROI-compartment proportions, CLR transform, and Shannon/Simpson diversity
- ``graph`` & ``interactions``: sample-isolated spatial graphs, SpMM classical/COZI interactions, NND, and co-occurrence
- ``neighborhoods``: Moving-Window/COZI cellular neighborhoods and Jacobi-CG/ADMM Spatial-LDA topic modeling
- ``batch_export``: headless spatial batch processing and report/figure export engine
- ``widgets``: lazy-loaded Qt dock panels and Figure Studio dialogs
"""
from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

from .batch_export import (
    EXPORT_MODES,
    SpatialBatchExportConfig,
    SpatialBatchExportResult,
    run_spatial_batch_export,
)
from .density import (
    DensityResult,
    ROISpec,
    build_shapely_region,
    compute_cell_density,
    compute_polygon_area_and_filter,
    generate_concave_hull_polygon,
    generate_concave_hull_region,
    generate_intensity_tissue_mask_and_polygons,
    generate_intensity_tissue_polygons,
    generate_mask_roi_polygons,
    load_boundary_json_rois,
    load_tissue_mask_bundle,
    rasterize_roi_polygons_to_mask,
    save_tissue_mask_bundle,
)
from .graph import (
    ConcentricLayerResult,
    SpatialGraphResult,
    VoronoiTessellationResult,
    build_spatial_graph,
    compute_clipped_voronoi_cells,
    compute_concentric_neighbor_layers,
    extract_graph_edge_segments_yx,
    extract_pair_edges_yx,
    normalize_graph_mode,
)
from .interactions import (
    COHORT_STATS_COLUMNS,
    PAIRWISE_COLUMNS,
    InteractionResult,
    NearestNeighborDistanceResult,
    compute_nearest_neighbor_distances,
    compute_spatial_co_occurrence,
    run_cozi_interactions,
    run_pairwise_interactions,
)
from .neighborhoods import (
    MovingWindowCNResult,
    SpatialLDAResult,
    compute_cn_cohort_stats,
    compute_cn_replicates_df,
    compute_inter_cn_coordination,
    run_cozi_neighborhood_cn,
    run_moving_window_cn,
    run_spatial_lda,
)
from .proportion import (
    ProportionResult,
    compute_cell_proportions,
    compute_local_shannon_diversity,
    compute_sample_diversity,
)

if TYPE_CHECKING:
    from .widgets import (
        CellDensityStudioDialog,
        CellDensityWidget,
        CellProportionStudioDialog,
        CellProportionWidget,
        CellularNeighborhoodStudioDialog,
        CellularNeighborhoodsWidget,
        IrisAnalyzerPanelWidget,
        PairwiseInteractionStudioDialog,
        PairwiseInteractionsWidget,
    )

__version__ = "1.0.0"

_LAZY_WIDGET_EXPORTS = {
    "IrisAnalyzerPanelWidget": "iris_analyzer.widgets.analyzer_panel",
    "CellDensityWidget": "iris_analyzer.widgets.density_widget",
    "CellDensityStudioDialog": "iris_analyzer.widgets.density_widget",
    "CellProportionWidget": "iris_analyzer.widgets.proportion_widget",
    "CellProportionStudioDialog": "iris_analyzer.widgets.proportion_widget",
    "PairwiseInteractionsWidget": "iris_analyzer.widgets.interactions_widget",
    "PairwiseInteractionStudioDialog": "iris_analyzer.widgets.interactions_widget",
    "CellularNeighborhoodsWidget": "iris_analyzer.widgets.neighborhoods_widget",
    "CellularNeighborhoodStudioDialog": "iris_analyzer.widgets.neighborhoods_widget",
}


def __getattr__(name: str) -> Any:
    if name in _LAZY_WIDGET_EXPORTS:
        module = importlib.import_module(_LAZY_WIDGET_EXPORTS[name])
        value = getattr(module, name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))


__all__ = [
    "__version__",
    # Density & ROI geometry
    "ROISpec",
    "DensityResult",
    "build_shapely_region",
    "compute_polygon_area_and_filter",
    "generate_concave_hull_polygon",
    "generate_concave_hull_region",
    "generate_mask_roi_polygons",
    "generate_intensity_tissue_mask_and_polygons",
    "generate_intensity_tissue_polygons",
    "rasterize_roi_polygons_to_mask",
    "save_tissue_mask_bundle",
    "load_tissue_mask_bundle",
    "load_boundary_json_rois",
    "compute_cell_density",
    # Proportions & diversity
    "ProportionResult",
    "compute_sample_diversity",
    "compute_local_shannon_diversity",
    "compute_cell_proportions",
    # Spatial graphs, Voronoi tessellation & pairwise/COZI interactions
    "SpatialGraphResult",
    "VoronoiTessellationResult",
    "ConcentricLayerResult",
    "build_spatial_graph",
    "compute_clipped_voronoi_cells",
    "compute_concentric_neighbor_layers",
    "extract_graph_edge_segments_yx",
    "extract_pair_edges_yx",
    "normalize_graph_mode",
    "PAIRWISE_COLUMNS",
    "COHORT_STATS_COLUMNS",
    "InteractionResult",
    "NearestNeighborDistanceResult",
    "run_pairwise_interactions",
    "run_cozi_interactions",
    "compute_nearest_neighbor_distances",
    "compute_spatial_co_occurrence",
    # Cellular neighborhoods & Spatial-LDA
    "SpatialLDAResult",
    "MovingWindowCNResult",
    "run_spatial_lda",
    "run_moving_window_cn",
    "run_cozi_neighborhood_cn",
    "compute_cn_replicates_df",
    "compute_cn_cohort_stats",
    "compute_inter_cn_coordination",
    # Headless batch export
    "EXPORT_MODES",
    "SpatialBatchExportConfig",
    "SpatialBatchExportResult",
    "run_spatial_batch_export",
    # Lazy Qt widgets & studio dialogs
    "IrisAnalyzerPanelWidget",
    "CellDensityWidget",
    "CellDensityStudioDialog",
    "CellProportionWidget",
    "CellProportionStudioDialog",
    "PairwiseInteractionsWidget",
    "PairwiseInteractionStudioDialog",
    "CellularNeighborhoodsWidget",
    "CellularNeighborhoodStudioDialog",
]
