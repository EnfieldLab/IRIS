"""IRIS Analyzer Qt Dock Widgets and Publication Studio Dialogs.

- Exports the unified analyzer panel and individual density, proportion,
  pairwise interaction, and cellular neighborhood widgets and studio dialogs.
- Exposes shared cell-type color resolution and plot-style helper functions
  for publication figure generation.
"""
from __future__ import annotations

from .analyzer_panel import IrisAnalyzerPanelWidget
from .density_widget import (
    CellDensityStudioDialog,
    CellDensityWidget,
    build_styled_plot_config,
    resolve_ctx_celltype_colors,
)
from .interactions_widget import PairwiseInteractionStudioDialog, PairwiseInteractionsWidget
from .neighborhoods_widget import CellularNeighborhoodStudioDialog, CellularNeighborhoodsWidget
from .proportion_widget import CellProportionStudioDialog, CellProportionWidget

__all__ = [
    "IrisAnalyzerPanelWidget",
    "CellDensityWidget",
    "CellDensityStudioDialog",
    "CellProportionWidget",
    "CellProportionStudioDialog",
    "PairwiseInteractionsWidget",
    "PairwiseInteractionStudioDialog",
    "CellularNeighborhoodsWidget",
    "CellularNeighborhoodStudioDialog",
    "resolve_ctx_celltype_colors",
    "build_styled_plot_config",
]
