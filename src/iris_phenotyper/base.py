"""IRIS Phenotyper Base Contract.

Defines the canonical prediction result dataclass and abstract base class
for all single-cell phenotyping methods in ``iris_phenotyper``.
"""
from __future__ import annotations

import inspect
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Callable, ClassVar, Dict, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from iris_common.anndata_io import anndata_to_dataframe, is_anndata


@dataclass
class PhenotypingPredictionResult:
    """Standardized output returned by every ``PhenotyperMethodBase.predict()`` call.

    Attributes:
        method_name: Identifier of the phenotyping method (e.g., ``"MAPS"``, ``"STELLAR"``).
        labels: Predicted cell-type labels indexed by integer ``ObjectNumber``.
        probabilities: Optional per-class posterior/confidence matrix indexed by
            ``ObjectNumber`` with columns corresponding to cell-type names and values in ``[0, 1]``.
        confidence: Per-cell confidence or maximum posterior score indexed by ``ObjectNumber``.
        is_novel: Optional boolean Series indexed by ``ObjectNumber`` indicating novel
            or out-of-distribution cell populations (e.g., STELLAR novel discovery).
        marker_positivity: Optional per-cell, per-marker positivity score table indexed by
            ``ObjectNumber`` (e.g., Nimbus marker positivity probabilities).
        metadata: Free-form dictionary for run metadata (timings, checkpoint path, device, etc.).
    """

    method_name: str
    labels: pd.Series
    probabilities: Optional[pd.DataFrame]
    confidence: pd.Series
    is_novel: Optional[pd.Series] = None
    marker_positivity: Optional[pd.DataFrame] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    def validate(self) -> None:
        """Validate index alignment, value ranges, and structural invariants."""
        if not isinstance(self.labels, pd.Series):
            raise TypeError(f"labels must be a pd.Series, got {type(self.labels).__name__}")
        if not isinstance(self.confidence, pd.Series):
            raise TypeError(
                f"confidence must be a pd.Series, got {type(self.confidence).__name__}"
            )
        if not self.labels.index.equals(self.confidence.index):
            raise ValueError("labels and confidence indices must match exactly.")

        if self.probabilities is not None:
            if not isinstance(self.probabilities, pd.DataFrame):
                raise TypeError(
                    "probabilities must be a pd.DataFrame or None, "
                    f"got {type(self.probabilities).__name__}"
                )
            if not self.probabilities.index.equals(self.labels.index):
                raise ValueError("probabilities index must match labels index.")
            if not self.probabilities.empty:
                vals = self.probabilities.to_numpy(dtype=float, copy=False)
                if not np.all(np.isfinite(vals)):
                    raise ValueError("probabilities contains non-finite values.")
                if np.any(vals < -1e-6) or np.any(vals > 1.0 + 1e-6):
                    raise ValueError("probabilities values must lie in [0, 1].")

        if self.is_novel is not None:
            if not isinstance(self.is_novel, pd.Series):
                raise TypeError(
                    f"is_novel must be a pd.Series or None, got {type(self.is_novel).__name__}"
                )
            if not self.is_novel.index.equals(self.labels.index):
                raise ValueError("is_novel index must match labels index.")

        if self.marker_positivity is not None:
            if not isinstance(self.marker_positivity, pd.DataFrame):
                raise TypeError(
                    "marker_positivity must be a pd.DataFrame or None, "
                    f"got {type(self.marker_positivity).__name__}"
                )
            if not self.marker_positivity.index.equals(self.labels.index):
                raise ValueError("marker_positivity index must match labels index.")

    def to_dataframe(
        self,
        include_probabilities: bool = True,
        prob_prefix: str = "prob_",
    ) -> pd.DataFrame:
        """Convert the prediction result into a cell-level summary DataFrame."""
        out = pd.DataFrame(
            {
                "ObjectNumber": pd.Index(self.labels.index).astype(int),
                "cell_type": self.labels.astype(str).to_numpy(),
                "confidence": pd.to_numeric(self.confidence, errors="coerce").to_numpy(),
                "method_name": self.method_name,
            }
        )
        if self.is_novel is not None:
            out["is_novel"] = self.is_novel.astype(bool).to_numpy()
        if include_probabilities and self.probabilities is not None and not self.probabilities.empty:
            for col in self.probabilities.columns:
                out[f"{prob_prefix}{col}"] = self.probabilities[col].to_numpy(dtype=float)
        return out

    def to_legacy_dict(self) -> Dict[int, Dict[str, float]]:
        """Convert predictions to legacy ``{cell_id: {cell_type: probability}}`` mapping."""
        result: Dict[int, Dict[str, float]] = {}
        if self.probabilities is not None and not self.probabilities.empty:
            cols = [str(c) for c in self.probabilities.columns]
            for cid, row in zip(self.probabilities.index, self.probabilities.to_numpy(dtype=float)):
                result[int(cid)] = dict(zip(cols, (float(v) for v in row)))
            return result

        for cid, label, conf in zip(
            self.labels.index,
            self.labels.astype(str).to_numpy(),
            pd.to_numeric(self.confidence, errors="coerce").fillna(0.0).to_numpy(),
        ):
            result[int(cid)] = {label: float(conf)}
        return result

    def _alignment_positions(self, adata: Any) -> np.ndarray:
        """Compute row positions into ``self.labels`` aligned to ``adata.obs``."""
        n_obs = int(adata.n_obs)
        n_pred = len(self.labels)
        if n_obs == 0:
            return np.empty(0, dtype=np.int64)

        obs = adata.obs
        id_col = next(
            (c for c in ("ObjectNumber", "object_number", "cell_id", "Cell_ID") if c in obs.columns),
            None,
        )
        if id_col is not None and n_pred > 0:
            adata_ids = pd.to_numeric(obs[id_col], errors="coerce")
            pred_ids = pd.to_numeric(pd.Series(self.labels.index), errors="coerce")
            if adata_ids.notna().all() and pred_ids.notna().all():
                a_arr = adata_ids.to_numpy(dtype=np.int64)
                p_arr = pred_ids.to_numpy(dtype=np.int64)
                if n_pred == n_obs and np.array_equal(a_arr, p_arr):
                    return np.arange(n_obs, dtype=np.int64)
                if pd.Index(p_arr).is_unique:
                    pos_by_id = {int(oid): idx for idx, oid in enumerate(p_arr)}
                    if any(int(oid) in pos_by_id for oid in a_arr):
                        return np.array([pos_by_id.get(int(oid), -1) for oid in a_arr], dtype=np.int64)

        if n_pred == n_obs:
            return np.arange(n_obs, dtype=np.int64)

        raise ValueError(
            f"Cannot align {n_pred} predictions to AnnData with {n_obs} observations "
            "without matching ObjectNumber IDs."
        )

    def write_to_anndata(
        self,
        adata: Any,
        *,
        col_prefix: Optional[str] = None,
    ) -> Any:
        """Write predictions, confidences, novelty flags, probabilities, and positivity to AnnData."""
        if not (is_anndata(adata) or (hasattr(adata, "obs") and hasattr(adata, "obsm") and hasattr(adata, "n_obs"))):
            raise TypeError(f"Expected AnnData, got {type(adata).__name__}")

        n_obs = int(adata.n_obs)
        positions = self._alignment_positions(adata)
        valid_mask = positions >= 0

        labels_arr = self.labels.astype(str).to_numpy()
        aligned_labels = np.full(n_obs, "Unassigned", dtype=object)
        if valid_mask.any():
            aligned_labels[valid_mask] = labels_arr[positions[valid_mask]]

        conf_arr = pd.to_numeric(self.confidence, errors="coerce").to_numpy(dtype=np.float64)
        aligned_conf = np.full(n_obs, np.nan, dtype=np.float64)
        if valid_mask.any():
            aligned_conf[valid_mask] = conf_arr[positions[valid_mask]]

        method = str(self.method_name or "Phenotyper").strip()
        prefix = str(col_prefix).strip() if col_prefix is not None else method

        if prefix:
            adata.obs[prefix] = pd.Series(aligned_labels, index=adata.obs.index, dtype=object)
            adata.obs[f"{prefix}_confidence"] = aligned_conf
            if col_prefix is None or "cell_type" not in adata.obs.columns:
                adata.obs["cell_type"] = pd.Series(
                    aligned_labels, index=adata.obs.index, dtype=object
                )
        else:
            adata.obs["cell_type"] = pd.Series(aligned_labels, index=adata.obs.index, dtype=object)
            adata.obs["confidence"] = aligned_conf

        if self.is_novel is not None:
            novel_arr = self.is_novel.fillna(False).to_numpy(dtype=bool)
            aligned_novel = np.zeros(n_obs, dtype=bool)
            if valid_mask.any():
                aligned_novel[valid_mask] = novel_arr[positions[valid_mask]]
            adata.obs["is_novel"] = aligned_novel
            if prefix:
                adata.obs[f"{prefix}_is_novel"] = aligned_novel

        if self.probabilities is not None:
            probs_arr = self.probabilities.to_numpy(dtype=np.float32)
            aligned_probs = np.zeros((n_obs, probs_arr.shape[1]), dtype=np.float32)
            if valid_mask.any():
                aligned_probs[valid_mask] = probs_arr[positions[valid_mask]]
            adata.obsm[f"probs_{method}"] = aligned_probs
            adata.uns[f"probs_{method}_classes"] = [str(c) for c in self.probabilities.columns]

        if self.marker_positivity is not None:
            pos_arr = self.marker_positivity.to_numpy(dtype=np.float32)
            aligned_pos = np.zeros((n_obs, pos_arr.shape[1]), dtype=np.float32)
            if valid_mask.any():
                aligned_pos[valid_mask] = pos_arr[positions[valid_mask]]
            adata.obsm[f"positivity_{method}"] = aligned_pos
            adata.uns[f"positivity_{method}_markers"] = [
                str(c) for c in self.marker_positivity.columns
            ]

        return adata


class PhenotyperMethodBase(ABC):
    """Abstract base class for all IRIS single-cell phenotyping methods."""

    VALID_MODALITIES: ClassVar[tuple[str, ...]] = (
        "tabular",
        "spatial_tabular",
        "image_and_mask",
    )

    name: str = "BasePhenotyper"
    input_modality: str = "tabular"
    requires_training: bool = False

    @abstractmethod
    def is_available(self) -> bool:
        """Return True if all runtime dependencies for this method are available."""

    @abstractmethod
    def get_default_params(self) -> Dict[str, Any]:
        """Return default hyperparameters and configuration options."""

    @abstractmethod
    def fit(self, *args: Any, **kwargs: Any) -> Any:
        """Fit or configure the phenotyper on training or reference data."""

    @abstractmethod
    def predict(self, *args: Any, **kwargs: Any) -> PhenotypingPredictionResult:
        """Run inference and return a ``PhenotypingPredictionResult``."""

    _KWARG_ALIAS_GROUPS: ClassVar[Tuple[Tuple[str, ...], ...]] = (
        ("cell_type_col", "label_col", "gating_col"),
        ("sample_col", "group_col"),
        ("random_state", "seed"),
        ("arcsinh_cofactor", "cofactor"),
    )

    @classmethod
    def normalize_method_kwargs(
        cls,
        target_fn: Callable[..., Any],
        kwargs: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Resolve standard IRIS keyword aliases against *target_fn*'s signature.

        Supports aliasing between ``cell_type_col`` / ``label_col`` / ``gating_col``,
        ``sample_col`` / ``group_col``, ``random_state`` / ``seed``, and
        ``arcsinh_cofactor`` / ``cofactor``.
        """
        sig = inspect.signature(target_fn)
        params = sig.parameters
        accepts_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())

        out: Dict[str, Any] = {}
        handled_keys = set()
        for group in cls._KWARG_ALIAS_GROUPS:
            present = [(k, kwargs[k]) for k in group if k in kwargs and kwargs[k] is not None]
            if not present:
                continue
            for k in group:
                handled_keys.add(k)
            val = present[0][1]
            matched_param = next((k for k in group if k in params), None)
            if matched_param is not None:
                out[matched_param] = val
            elif accepts_var_kw:
                out[present[0][0]] = val

        for k, v in kwargs.items():
            if k in handled_keys:
                continue
            if k in params or accepts_var_kw:
                out[k] = v
        return out

    def fit_predict(
        self,
        data: Any,
        *args: Any,
        target_data: Any = None,
        **kwargs: Any,
    ) -> PhenotypingPredictionResult:
        """Fit on *data* and immediately predict on *target_data* (or *data* if omitted).

        Standardizes keyword aliases (``cell_type_col``/``label_col``, ``sample_col``,
        ``random_state``/``seed``, ``arcsinh_cofactor``/``cofactor``) before dispatching
        to subclass ``fit()`` and ``predict()`` implementations.
        """
        fit_in = dict(kwargs)
        if target_data is not None:
            fit_in["target_data"] = target_data
        fit_kwargs = self.normalize_method_kwargs(self.fit, fit_in)
        pred_kwargs = self.normalize_method_kwargs(self.predict, kwargs)

        self.fit(data, *args, **fit_kwargs)
        pred_input = data if target_data is None else target_data
        return self.predict(pred_input, *args, **pred_kwargs)

    @staticmethod
    def coerce_tabular_input(
        data: Any,
        markers: Optional[Sequence[str]] = None,
        *,
        layer: Optional[str] = None,
        max_dense_markers: Optional[int] = None,
    ) -> pd.DataFrame:
        """Normalize a ``pd.DataFrame``, ``AnnData``, or matrix tuple into a ``pd.DataFrame``."""
        if isinstance(data, pd.DataFrame):
            return data.copy()
        if is_anndata(data) or (hasattr(data, "obs") and hasattr(data, "var_names") and hasattr(data, "X")):
            return anndata_to_dataframe(
                data,
                include_markers=True,
                markers=markers,
                max_dense_markers=max_dense_markers,
                layer=layer,
            )
        if isinstance(data, tuple) and len(data) == 3:
            x_mat, feature_names, cell_names = data
            df_out = pd.DataFrame(
                np.asarray(x_mat),
                columns=[str(f) for f in feature_names],
            )
            num_ids = pd.to_numeric(pd.Series(list(cell_names)), errors="coerce")
            if len(df_out) > 0 and num_ids.notna().all():
                df_out.insert(0, "ObjectNumber", num_ids.to_numpy(dtype=np.int64))
            else:
                df_out.insert(0, "ObjectNumber", np.arange(1, len(df_out) + 1, dtype=np.int64))
            return df_out
        raise TypeError(f"Unsupported tabular input type: {type(data).__name__}")

    @staticmethod
    def extract_object_ids(df: Any, id_col: str = "ObjectNumber") -> pd.Index:
        """Extract canonical 1-indexed integer ObjectNumber index from a cell table or AnnData."""
        table = df.obs if (is_anndata(df) or (hasattr(df, "obs") and hasattr(df, "n_obs"))) else df
        if id_col in table.columns:
            ids = pd.to_numeric(table[id_col], errors="coerce").fillna(0).astype(int)
            return pd.Index(ids, name="ObjectNumber")
        for alias in ("object_number", "Cell_ID", "cell_id", "id"):
            if alias in table.columns:
                ids = pd.to_numeric(table[alias], errors="coerce").fillna(0).astype(int)
                return pd.Index(ids, name="ObjectNumber")
        return pd.Index(np.arange(1, len(table) + 1, dtype=int), name="ObjectNumber")
