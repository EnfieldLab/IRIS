"""Interactive Qt dock widgets and canvas overlays for IRIS-Viewer."""
from __future__ import annotations

import importlib
from typing import Any, Dict, List, Tuple

_LAZY_EXPORTS: Dict[str, Tuple[str, str]] = {
    "ImageControlWidget": ("iris_viewer.widgets.image_control", "ImageControlWidget"),
    "ViewerLegendWidget": ("iris_viewer.widgets.legend", "ViewerLegendWidget"),
    "MultiSampleComparisonWidget": (
        "iris_viewer.widgets.multi_sample",
        "MultiSampleComparisonWidget",
    ),
    "IrisMarkerExpressionWidget": (
        "iris_viewer.widgets.marker_expression",
        "IrisMarkerExpressionWidget",
    ),
    "DisagreementPanelWidget": (
        "iris_viewer.widgets.disagreement_panel",
        "DisagreementPanelWidget",
    ),
    "FeaturePanelWidget": ("iris_viewer.widgets.feature_panel", "FeaturePanelWidget"),
    "SegmentationPanelWidget": (
        "iris_viewer.widgets.segmentation_panel",
        "SegmentationPanelWidget",
    ),
    "IrisSegmentationWidget": (
        "iris_viewer.widgets.segmentation_panel",
        "IrisSegmentationWidget",
    ),
    "SegmentationStudioDialog": (
        "iris_viewer.widgets.segmentation_panel",
        "SegmentationStudioDialog",
    ),
    "PhenotyperPanelWidget": (
        "iris_viewer.widgets.phenotyping_panel",
        "PhenotyperPanelWidget",
    ),
    "ManualGatingWidget": ("iris_viewer.widgets.phenotyping_panel", "ManualGatingWidget"),
    "GatingStudioDialog": ("iris_viewer.widgets.phenotyping_panel", "GatingStudioDialog"),
    "SampleImpactDialog": ("iris_viewer.widgets.phenotyping_panel", "SampleImpactDialog"),
    "CanvasLegendOverlay": ("iris_viewer.widgets.canvas_legend", "CanvasLegendOverlay"),
    "CanvasScaleBarOverlay": (
        "iris_viewer.widgets.canvas_scalebar",
        "CanvasScaleBarOverlay",
    ),
    "IrisCanvasLogoOverlay": (
        "iris_viewer.widgets.welcome_overlay",
        "IrisCanvasLogoOverlay",
    ),
    "IrisWelcomeLaunchpad": ("iris_viewer.widgets.welcome_overlay", "IrisWelcomeLaunchpad"),
    "SHARED_DARK_THEME": ("iris_viewer.widgets.styles", "SHARED_DARK_THEME"),
}

__all__ = list(_LAZY_EXPORTS.keys())


def __getattr__(name: str) -> Any:
    """Lazily resolve exported widget classes on attribute access (PEP 562)."""
    target = _LAZY_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod_name, attr_name = target
    mod = importlib.import_module(mod_name)
    val = getattr(mod, attr_name)
    globals()[name] = val
    return val


def __dir__() -> List[str]:
    """Return sorted public attribute names including lazy widget exports."""
    return sorted(set(globals().keys()) | set(__all__))
