"""Gating hierarchy tree model for sequential manual gating workflows.

- Tracks unique full population paths, parent-child links, boolean cell masks, colors, and yields.
"""
from __future__ import annotations

from typing import List, Optional, Tuple

import numpy as np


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
        """
        self.name = name
        self.parent = parent
        self.cell_mask = cell_mask
        self.color = color
        self.markers = markers
        self.criteria_desc = criteria_desc
        self.total_cells_count = total_cells_count
        self.children: List["GatingHierarchyNode"] = []
        if parent is not None:
            parent.children.append(self)

    @property
    def cell_count(self) -> int:
        """Return the number of cells belonging to this population node."""
        if self.cell_mask is not None:
            return int(self.cell_mask.sum())
        return self.total_cells_count

    @property
    def parent_percentage(self) -> float:
        """Return cell count percentage relative to the immediate parent."""
        if self.parent and self.parent.cell_count > 0:
            return (self.cell_count / self.parent.cell_count) * 100.0
        return 100.0

    @property
    def total_percentage(self) -> float:
        """Return cell count percentage relative to the root population."""
        root = self.get_root()
        if root and root.cell_count > 0:
            return (self.cell_count / root.cell_count) * 100.0
        return 100.0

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
