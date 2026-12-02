"""Interactive Qt dock widgets and canvas overlays for IRIS-Viewer."""
from __future__ import annotations

from .canvas_legend import CanvasLegendOverlay
from .canvas_scalebar import CanvasScaleBarOverlay
from .disagreement_panel import DisagreementPanelWidget
from .feature_panel import FeaturePanelWidget
from .image_control import ImageControlWidget
from .legend import ViewerLegendWidget
from .marker_expression import IrisMarkerExpressionWidget
from .multi_sample import MultiSampleComparisonWidget
from .phenotyping_panel import (
    GatingStudioDialog,
    ManualGatingWidget,
    PhenotyperPanelWidget,
    SampleImpactDialog,
)
from .segmentation_panel import (
    IrisSegmentationWidget,
    SegmentationPanelWidget,
    SegmentationStudioDialog,
)
from .styles import SHARED_DARK_THEME

__all__ = [
    "ImageControlWidget",
    "ViewerLegendWidget",
    "MultiSampleComparisonWidget",
    "IrisMarkerExpressionWidget",
    "DisagreementPanelWidget",
    "FeaturePanelWidget",
    "SegmentationPanelWidget",
    "IrisSegmentationWidget",
    "SegmentationStudioDialog",
    "PhenotyperPanelWidget",
    "ManualGatingWidget",
    "GatingStudioDialog",
    "SampleImpactDialog",
    "CanvasLegendOverlay",
    "CanvasScaleBarOverlay",
    "SHARED_DARK_THEME",
]
