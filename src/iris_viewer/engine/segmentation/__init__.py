"""Segmentation backend registry and mask reconciliation exports."""
from __future__ import annotations

from typing import List

from .base import SegmentationBackend, reconcile_nuclear_and_cytoplasm_masks
from .cellpose_backend import CellposeBackend
from .cellsam_backend import CellSAMBackend
from .instanseg_backend import InstanSegBackend
from .stardist_backend import StardistBackend

AVAILABLE_BACKENDS = [
    CellposeBackend,
    StardistBackend,
    CellSAMBackend,
    InstanSegBackend,
]


__all__ = [
    "SegmentationBackend",
    "reconcile_nuclear_and_cytoplasm_masks",
    "CellposeBackend",
    "CellSAMBackend",
    "InstanSegBackend",
    "StardistBackend",
    "AVAILABLE_BACKENDS",
    "get_available_backends",
]


def get_available_backends(only_available: bool = True) -> List[SegmentationBackend]:
    """Return instantiated ``SegmentationBackend`` instances (optionally filtering available)."""
    backends: List[SegmentationBackend] = [cls() for cls in AVAILABLE_BACKENDS]
    if only_available:
        return [b for b in backends if b.is_available()]
    return backends


