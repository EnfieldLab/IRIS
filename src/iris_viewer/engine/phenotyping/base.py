"""Viewer ``PhenotypeBackend`` Abstract Base Class.

- Defines canonical ``fit()``, ``predict()``, ``is_available()``, and ``get_default_params()`` interfaces.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional

import pandas as pd


class PhenotypeBackend(ABC):
    """Abstract base class for cell phenotyping backends.

    Subclasses define ``name``, ``requires_training``, ``requires_raw_image``,
    and ``requires_spatial``, and implement ``is_available()``, ``fit()``,
    ``predict()``, and ``get_default_params()``. ``predict()`` returns
    ``Dict[int, Dict[str, float]]`` mapping ``cell_id`` to per-type
    probabilities summing approximately to 1.0 (re-normalized by the ensemble).
    """

    name: str = "BasePhenotypeBackend"
    requires_training: bool = False
    requires_raw_image: bool = False
    requires_spatial: bool = False

    @abstractmethod
    def is_available(self) -> bool:
        """Return True if this backend's Python dependencies are importable."""
        ...

    @abstractmethod
    def fit(self, features: pd.DataFrame, cell_type_panel: Optional[Any] = None, **kwargs) -> None:
        """Train the phenotyping model.

        Args:
            features: Cell-level feature table containing ``ObjectNumber``,
                ``Pos_X``, ``Pos_Y``, and ``<Marker>_mean`` intensity columns.
            cell_type_panel: Optional ``CellTypePanel`` marker-to-type schema.
            **kwargs: Backend-specific training keyword arguments.
        """
        ...

    @abstractmethod
    def predict(
        self,
        features: pd.DataFrame,
        cell_type_panel: Optional[Any] = None,
        **kwargs,
    ) -> Dict[int, Dict[str, float]]:
        """Assign per-cell type probabilities.

        Args:
            features: Feature table matching the schema expected by ``fit()``.
            cell_type_panel: Optional ``CellTypePanel`` marker-to-type schema.
            **kwargs: Backend-specific prediction keyword arguments.

        Returns:
            Mapping ``cell_id -> {cell_type: probability}`` keyed by
            ``ObjectNumber`` from *features*.
        """
        ...

    @abstractmethod
    def get_default_params(self) -> Dict[str, Any]:
        """Return a dict of default parameters for UI population."""
        ...

    # Utility

    @staticmethod
    def _extract_intensity_matrix(
        features: pd.DataFrame,
        stat: str = "mean",
    ) -> pd.DataFrame:
        """Extract a ``cells x markers`` intensity matrix from a features DataFrame.

        Args:
            features: Feature DataFrame with columns like ``DAPI_mean``, ``CD45_mean``, etc.
            stat: Intensity suffix to extract (``'mean'``, ``'median'``, ``'sum'``, or ``'max'``).

        Returns:
            DataFrame indexed by ``ObjectNumber`` with marker names as columns.
        """
        suffix = f"_{stat}"
        cols = [c for c in features.columns if c.endswith(suffix)]

        # If no suffix found, assume the user provided raw marker columns without suffixes
        if not cols:
            # We filter out typical non-marker numeric columns or metadata
            exclude = {"file", "cell_id", "objectnumber", "pos_x", "pos_y", "x", "y", "centroid-0", "centroid-1", "area", "perimeter", "eccentricity", "voron_x", "voron_y", "group"}
            import pandas.api.types as ptypes
            cols = [c for c in features.columns if c.lower() not in exclude and ptypes.is_numeric_dtype(features[c])]
            markers = cols
        else:
            markers = [c.replace(suffix, '') for c in cols]

        if not cols:
            raise ValueError(
                f"No suitable intensity columns found in features DataFrame. "
                f"Available columns: {list(features.columns)[:20]}"
            )

        idx = features['ObjectNumber'].values if 'ObjectNumber' in features.columns else features.index
        df = features[cols].copy()
        df.index = idx
        df.columns = markers
        return df

    @staticmethod
    def _cell_ids(features: pd.DataFrame) -> List[int]:
        if 'ObjectNumber' in features.columns:
            return features['ObjectNumber'].astype(int).tolist()
        return list(range(len(features)))
