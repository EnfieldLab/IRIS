"""Gating hierarchy tree model for sequential manual gating workflows.

- Tracks unique full population paths, parent-child links, boolean cell masks, colors, and yields.
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from iris_phenotyper.gating import GateDefinition, GatingHierarchyEngine


class GatingHierarchyNode:
    """Node in a sequential hierarchical gating tree."""

    def __init__(
        self,
        name: str,
        parent: Optional["GatingHierarchyNode"] = None,
        cell_mask: Optional[np.ndarray] = None,
        color: str = "#00E5FF",
        markers: Tuple[str, ...] = (),
        criteria_desc: str = "",
        total_cells_count: int = 0,
        gate_definition: Optional[GateDefinition] = None,
        scope_mask: Optional[np.ndarray] = None,
    ) -> None:
        """Initialize a population node and attach it to *parent* if given.

        Args:
            name: Display label for this population gate.
            parent: Parent node in the hierarchy, or ``None`` for the root.
            cell_mask: Boolean mask selecting cells in this population.
            color: Display hex color associated with this population.
            markers: Marker names used to define the gate.
            criteria_desc: Human-readable gating rule description.
            total_cells_count: Fallback cell count when *cell_mask* is omitted.
            gate_definition: Optional headless :class:`GateDefinition` for dynamic re-evaluation.
            scope_mask: Optional per-sample boolean scope mask preserved on mask recomputation.
        """
        self.name = name
        self.parent = parent
        self.cell_mask = (
            np.asarray(cell_mask, dtype=bool) if cell_mask is not None else None
        )
        self.scope_mask = (
            np.asarray(scope_mask, dtype=bool) if scope_mask is not None else None
        )
        self._governed_masks_by_col: Dict[str, np.ndarray] = {}
        self.color = color
        self.markers = markers
        self.criteria_desc = criteria_desc
        self.total_cells_count = int(total_cells_count or 0)
        self.gate_definition = gate_definition
        self.children: List["GatingHierarchyNode"] = []
        if parent is not None:
            parent.children.append(self)

    def record_governed_scope(self, target_col: str, mask: np.ndarray) -> None:
        """Record rows governed by manual gating for *target_col* on the root node."""
        root = self.get_root()
        col_key = str(target_col or "").strip()
        if not col_key:
            return
        arr = np.asarray(mask, dtype=bool)
        existing = root._governed_masks_by_col.get(col_key)
        if existing is not None and len(existing) == len(arr):
            root._governed_masks_by_col[col_key] = existing | arr
        else:
            root._governed_masks_by_col[col_key] = arr.copy()

    @property
    def cell_count(self) -> int:
        """Return the number of cells belonging to this population node."""
        if self.cell_mask is not None:
            return int(np.asarray(self.cell_mask, dtype=bool).sum())
        return int(self.total_cells_count)

    @property
    def parent_percentage(self) -> float:
        """Return cell count percentage relative to the immediate parent."""
        if self.parent is None:
            return 100.0
        parent_cnt = self.parent.cell_count
        if parent_cnt <= 0:
            return 0.0
        pct = (float(self.cell_count) / float(parent_cnt)) * 100.0
        return pct if math.isfinite(pct) else 0.0

    @property
    def total_percentage(self) -> float:
        """Return cell count percentage relative to the root population."""
        if self.parent is None:
            return 100.0
        root = self.get_root()
        root_cnt = root.cell_count if root is not None else 0
        if root_cnt <= 0:
            return 0.0
        pct = (float(self.cell_count) / float(root_cnt)) * 100.0
        return pct if math.isfinite(pct) else 0.0

    def recompute_masks(
        self,
        df: Optional[Any] = None,
        *,
        parent_mask: Optional[np.ndarray] = None,
    ) -> None:
        """Recursively recalculate masks from parent to child descendants."""
        if self.parent is None:
            if df is not None and self.cell_mask is None:
                cur_mask = np.ones(len(df), dtype=bool)
                self.total_cells_count = len(df)
            elif self.cell_mask is not None:
                cur_mask = np.asarray(self.cell_mask, dtype=bool)
            else:
                cur_mask = None
        else:
            p_mask = parent_mask if parent_mask is not None else self.parent.cell_mask
            if self.gate_definition is not None and df is not None:
                local_mask = np.asarray(self.gate_definition.evaluate(df), dtype=bool)
                if self.scope_mask is not None and len(self.scope_mask) == len(local_mask):
                    local_mask = local_mask & self.scope_mask
                cur_mask = (
                    (local_mask & np.asarray(p_mask, dtype=bool))
                    if p_mask is not None
                    else local_mask
                )
            elif self.cell_mask is not None:
                local_mask = np.asarray(self.cell_mask, dtype=bool)
                if self.scope_mask is not None and len(self.scope_mask) == len(local_mask):
                    local_mask = local_mask & self.scope_mask
                cur_mask = (
                    (local_mask & np.asarray(p_mask, dtype=bool))
                    if (p_mask is not None and len(p_mask) == len(local_mask))
                    else local_mask
                )
            else:
                cur_mask = np.asarray(p_mask, dtype=bool).copy() if p_mask is not None else None
            self.cell_mask = cur_mask
            if cur_mask is not None:
                self.total_cells_count = len(cur_mask)

        for child in self.children:
            child.recompute_masks(df, parent_mask=cur_mask)

    def update_gate(
        self,
        *,
        cell_mask: Optional[np.ndarray] = None,
        gate_definition: Optional[GateDefinition] = None,
        scope_mask: Optional[np.ndarray] = None,
        df: Optional[Any] = None,
    ) -> None:
        """Update this gate's definition/mask and dynamically recalculate descendants."""
        if gate_definition is not None:
            self.gate_definition = gate_definition
        if scope_mask is not None:
            self.scope_mask = np.asarray(scope_mask, dtype=bool)
        if cell_mask is not None:
            mask_arr = np.asarray(cell_mask, dtype=bool)
            if self.scope_mask is not None and len(self.scope_mask) == len(mask_arr):
                mask_arr = mask_arr & self.scope_mask
            if self.parent is not None and self.parent.cell_mask is not None:
                p_mask = np.asarray(self.parent.cell_mask, dtype=bool)
                if len(p_mask) == len(mask_arr):
                    mask_arr = mask_arr & p_mask
            self.cell_mask = mask_arr
            self.total_cells_count = len(mask_arr)
            for child in self.children:
                child.recompute_masks(df, parent_mask=self.cell_mask)
            return
        parent_mask = self.parent.cell_mask if self.parent is not None else None
        self.recompute_masks(df, parent_mask=parent_mask)

    def to_engine(self) -> GatingHierarchyEngine:
        """Convert this node tree (where GateDefinitions are available) into an engine."""
        root = self.get_root()
        engine = GatingHierarchyEngine(root_name=root.name)
        for node in root.get_all_nodes():
            if node is root or node.gate_definition is None:
                continue
            parent_path = (
                None if (node.parent is None or node.parent is root) else node.parent.get_path_string()
            )
            engine.add_gate(node.gate_definition, parent=parent_path, overwrite=True)
        return engine

    def get_root(self) -> "GatingHierarchyNode":
        """Traverse up the tree and return the root node."""
        curr = self
        while curr.parent is not None:
            curr = curr.parent
        return curr

    def find_by_path(self, path: str) -> Optional["GatingHierarchyNode"]:
        """Search recursively for a node matching full path *path*.

        Args:
            path: Exact breadcrumb path returned by ``get_path_string()``.

        Returns:
            Matching ``GatingHierarchyNode`` or ``None`` if not found.
        """
        target = str(path or "").strip()
        for node in self.get_all_nodes():
            if node.get_path_string() == target:
                return node
        return None

    def find_node(self, name: str) -> Optional["GatingHierarchyNode"]:
        """Search for a node by unique full path, falling back to unique short name.

        Args:
            name: Full path string (``get_path_string()``) or unique node name.

        Returns:
            Matching ``GatingHierarchyNode``, or ``None`` if missing or ambiguous.
        """
        target = str(name or "").strip()
        if not target:
            return None
        by_path = self.find_by_path(target)
        if by_path is not None:
            return by_path
        matches = [n for n in self.get_all_nodes() if n.name == target]
        if len(matches) == 1:
            return matches[0]
        return None

    def get_all_nodes(self) -> List["GatingHierarchyNode"]:
        """Return a depth-first list containing this node and all descendants."""
        nodes = [self]
        for child in self.children:
            nodes.extend(child.get_all_nodes())
        return nodes

    def get_path_string(self) -> str:
        """Return the breadcrumb path string (e.g. ``'Leukocytes / T cells'``)."""
        parts = []
        curr: Optional["GatingHierarchyNode"] = self
        while curr is not None and curr.parent is not None:
            parts.append(curr.name)
            curr = curr.parent
        parts.reverse()
        return " / ".join(parts) if parts else self.name

    def remove_child(self, name: str) -> bool:
        """Detach and remove a direct child node by path or name.

        Args:
            name: Full path or exact name of the direct child to remove.

        Returns:
            ``True`` if a matching child was removed, otherwise ``False``.
        """
        for i, child in enumerate(self.children):
            if child.get_path_string() == name or child.name == name:
                child.parent = None
                self.children.pop(i)
                return True
        return False
