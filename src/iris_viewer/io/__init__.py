"""
IRIS-Viewer I/O Engine

Image loading, spatial data ingestion (CSV, Parquet, AnnData), and multi-format exporters.
"""
from __future__ import annotations

from .data_adapter import (
    IrisDataAdapter,
    IrisPhenotypeMapper,
)
from .exporters import (
    export_batch_summary,
    export_confidence_map,
    export_disagreement_map,
    export_features_csv,
    export_segmentation_mask,
)
from .loaders import (
    SampleImageSource,
    deduplicate_marker_names,
    discover_companion_channel_sheet,
    discover_image_files,
    discover_sample_sources,
    is_nuclear_marker_name,
    load_existing_mask,
    load_multichannel_tiff,
    normalize_array_to_chw,
    parse_channel_mapping_dict,
    parse_channel_mapping_sheet,
    probe_channel_count,
    probe_ome_channel_names,
    probe_panel_metadata,
    probe_qpi_channel_names,
    write_standardized_image_tiff,
)
from .mask_store import save_companion_sample_mask

__all__ = [
    "SampleImageSource",
    "deduplicate_marker_names",
    "discover_companion_channel_sheet",
    "discover_image_files",
    "discover_sample_sources",
    "is_nuclear_marker_name",
    "load_multichannel_tiff",
    "load_existing_mask",
    "normalize_array_to_chw",
    "parse_channel_mapping_dict",
    "parse_channel_mapping_sheet",
    "probe_channel_count",
    "probe_ome_channel_names",
    "probe_panel_metadata",
    "probe_qpi_channel_names",
    "save_companion_sample_mask",
    "write_standardized_image_tiff",
    "export_segmentation_mask",
    "export_disagreement_map",
    "export_features_csv",
    "export_confidence_map",
    "export_batch_summary",
    "IrisDataAdapter",
    "IrisPhenotypeMapper",
]
