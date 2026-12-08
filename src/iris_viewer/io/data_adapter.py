"""Data adapter normalizing external spatial-omics tables into IRIS internal schema.

- Normalizes sample names, coordinates, 1-indexed cell IDs, and cell-type labels
- Auto-detects fluorescence markers and builds per-type binary overlays
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from iris_common.anndata_io import (
    anndata_to_dataframe,
    dataframe_to_anndata,
    is_anndata,
    read_spatial_anndata,
    sync_dataframe_to_anndata,
)
from iris_common.schema import (
    CANONICAL_CELLTYPE_PALETTE,
    X_COORD_ALIASES,
    X_COORD_UM_ALIASES,
    Y_COORD_ALIASES,
    Y_COORD_UM_ALIASES,
    detect_coordinate_columns_and_unit,
    find_sample_column,
)

# Known column aliases (ordered tuples for deterministic detection + set views)

_COORD_X_PX_PRIORITY: Tuple[str, ...] = (
    "pos_x",
    "voron_x",
    "centroid_x",
    "x_centroid",
    "center_x",
    "centroid-1",
    "x",
)
_COORD_Y_PX_PRIORITY: Tuple[str, ...] = (
    "pos_y",
    "voron_y",
    "centroid_y",
    "y_centroid",
    "center_y",
    "centroid-0",
    "y",
)
_EXTRA_X_UM: Tuple[str, ...] = (
    "pos_x_µm",
    "centroid_x_µm",
    "x_centroid_um",
    "x_centroid_µm",
    "center_x_um",
    "pos_x_micron",
    "centroid_x_micron",
)
_EXTRA_Y_UM: Tuple[str, ...] = (
    "pos_y_µm",
    "centroid_y_µm",
    "y_centroid_um",
    "y_centroid_µm",
    "center_y_um",
    "pos_y_micron",
    "centroid_y_micron",
)


def _dedup_aliases(*groups: Sequence[str]) -> Tuple[str, ...]:
    seen: set[str] = set()
    ordered: List[str] = []
    for grp in groups:
        for item in grp:
            key = str(item).strip().lower().replace("\u03bc", "\u00b5")
            if key and key not in seen:
                seen.add(key)
                ordered.append(key)
    return tuple(ordered)


_X_UM_PRIORITY: Tuple[str, ...] = _dedup_aliases(X_COORD_UM_ALIASES, _EXTRA_X_UM)
_Y_UM_PRIORITY: Tuple[str, ...] = _dedup_aliases(Y_COORD_UM_ALIASES, _EXTRA_Y_UM)
_X_UM_SET = set(_X_UM_PRIORITY)
_Y_UM_SET = set(_Y_UM_PRIORITY)
_UM_UNIT_RE = re.compile(
    r"(?:^|[\s_(])(?:um|\u00b5m|microns?|micrometers?|micrometres?)(?:$|[\s_)])"
)

_COORD_X_PRIORITY: Tuple[str, ...] = _dedup_aliases(
    _COORD_X_PX_PRIORITY, X_COORD_ALIASES, _X_UM_PRIORITY
)
_COORD_Y_PRIORITY: Tuple[str, ...] = _dedup_aliases(
    _COORD_Y_PX_PRIORITY, Y_COORD_ALIASES, _Y_UM_PRIORITY
)
_COORD_X_UM_FIRST_PRIORITY: Tuple[str, ...] = _dedup_aliases(
    _X_UM_PRIORITY, _COORD_X_PX_PRIORITY, X_COORD_ALIASES
)
_COORD_Y_UM_FIRST_PRIORITY: Tuple[str, ...] = _dedup_aliases(
    _Y_UM_PRIORITY, _COORD_Y_PX_PRIORITY, Y_COORD_ALIASES
)

_CELLTYPE_PRIORITY: Tuple[str, ...] = (
    "cell_type",
    "verified_celltype",
    "manual_label",
    "celltype",
    "phenotype",
    "group",
    "label",
    "class",
)
_ID_PRIORITY: Tuple[str, ...] = (
    "objectnumber",
    "object_number",
    "cell_id",
    "label_id",
    "id",
)
_SAMPLE_PRIORITY: Tuple[str, ...] = (
    "image",
    "sample",
    "sample_id",
    "sample_name",
    "core",
    "tma_core",
    "library_id",
    "filename",
    "file",
    "slide",
)

_COORD_X_ALIASES = set(_COORD_X_PRIORITY)
_COORD_Y_ALIASES = set(_COORD_Y_PRIORITY)
_CELLTYPE_ALIASES = set(_CELLTYPE_PRIORITY)
_ID_ALIASES = set(_ID_PRIORITY)
_SAMPLE_ALIASES = {
    "image",
    "sample",
    "core",
    "filename",
    "file",
    "sample_id",
    "sample_name",
    "tma_core",
    "slide",
    "library_id",
}


def _normalize_adapter_coord_unit(coordinate_units: Optional[str]) -> str:
    raw = str(coordinate_units or "auto").strip().lower().replace("\u03bc", "\u00b5")
    if raw in ("auto", "auto (px / \u00b5m)", "auto (px / um)", ""):
        return "auto"
    if raw in ("px", "pixel", "pixels", "pixels (px)"):
        return "px"
    if raw in (
        "um",
        "\u00b5m",
        "micron",
        "microns",
        "micrometer",
        "micrometers",
        "micrometres",
        "micrometers (\u00b5m)",
        "micrometers (um)",
    ):
        return "um"
    raise ValueError(
        f"Unsupported coordinate_units {coordinate_units!r}. Expected 'auto', 'px', or 'um'."
    )


def _is_um_coordinate_column(col_name: Optional[str], um_set: set[str]) -> bool:
    if not col_name:
        return False
    norm = str(col_name).strip().lower().replace("\u03bc", "\u00b5")
    return norm in um_set or bool(_UM_UNIT_RE.search(norm))

_NULL_STRINGS = {"", "nan", "none", "<na>"}


def _clean_sample_series(series: pd.Series) -> pd.Series:
    """Clean sample identifiers by stripping image suffixes without creating 'nan' strings."""
    cleaned = series.astype(object).where(series.notna(), "").astype(str).str.strip()
    cleaned = cleaned.where(~cleaned.str.lower().isin(_NULL_STRINGS), "")
    return cleaned.str.replace(
        r"(?:_image)?(?:\.ome)?\.tiff?$|_image$",
        "",
        regex=True,
        case=False,
    ).str.strip()

# Morphology columns to pass through as-is
_MORPH_COLS = {
    "area", "perimeter", "eccentricity", "solidity",
    "major_axis_length", "minor_axis_length", "orientation",
    "extent", "equivalent_diameter_area", "elongation",
    "circularity", "compactness",
    "dilated_area", "annular_area", "sphericity",
    "nuclear_area", "cyto_area", "nc_area_ratio",
}

# Columns to always exclude from marker detection
_NON_MARKER_COLS = (
    _COORD_X_ALIASES | _COORD_Y_ALIASES | _CELLTYPE_ALIASES |
    _ID_ALIASES | _SAMPLE_ALIASES | _MORPH_COLS |
    {
        "unnamed: 0", "index", "file", "row", "col", "notes", "batch",
        "dna_amount", "integrated_dna", "global_id",
        "hitlensemble", "hitlensemble_openworld", "hitlensemble_prioronly",
        "maps", "stellar", "astir", "nimbus", "manual_gate",
        "cellular_neighborhood", "cellular_neighborhood_id",
        "spatial_context", "spatiallda_entropy",
        "local_shannon_diversity", "local_cell_density",
        "leiden", "louvain", "cluster", "clusters", "seurat_clusters",
        "annotated_region", "qc_class", "qc_flag",
    }
)

_NON_MARKER_TOKENS = (
    "_confidence", "_prob", "_probability", "_nimbus_positivity",
    "nimbus_pos_", "is_novel", "isnovel", "is_low_conf",
    "triage", "eval_split", "openworld", "prioronly",
    "_nuc_", "_cyto_", "_mem_", "_nc_ratio", "spatiallda_",
)


class IrisDataAdapter:
    """Normalize external spatial-omics tables into IRIS schema.

    - Populates ``Image``, 1-indexed ``ObjectNumber``, ``Pos_X``/``Pos_Y``, and ``cell_type``
    - Detects marker and morphology columns and exports matrices or ``AnnData``
    """

    def __init__(
        self,
        df: Any,
        sample_col: Optional[str] = None,
        celltype_col: Optional[str] = None,
        intensity_stat: str = "mean",
        *,
        adata: Optional[Any] = None,
        markers: Optional[Sequence[str]] = None,
        max_dense_markers: Optional[int] = 256,
        coordinate_units: str = "auto",
        microns_per_pixel: Optional[float] = None,
    ) -> None:
        self.coordinate_units_requested: str = _normalize_adapter_coord_unit(
            coordinate_units
        )
        eff_mpp: Optional[float] = None
        if microns_per_pixel is not None:
            try:
                mpp_val = float(microns_per_pixel)
                if np.isfinite(mpp_val) and mpp_val > 0.0:
                    eff_mpp = mpp_val
            except (TypeError, ValueError):
                eff_mpp = None
        self.microns_per_pixel: Optional[float] = eff_mpp

        raw_adata_unit: Optional[str] = None
        if is_anndata(df):
            adata = df
            if getattr(adata, "obs", None) is not None:
                _, _, raw_adata_unit = detect_coordinate_columns_and_unit(adata.obs)
            df = anndata_to_dataframe(
                df,
                include_markers=True,
                markers=markers,
                max_dense_markers=max_dense_markers,
                coordinate_units=self.coordinate_units_requested,
                microns_per_pixel=self.microns_per_pixel,
            )
        elif adata is not None and getattr(adata, "obs", None) is not None:
            _, _, raw_adata_unit = detect_coordinate_columns_and_unit(adata.obs)

        self._adata: Optional[Any] = adata
        self._raw = df.copy()
        self._intensity_stat = intensity_stat

        # Normalise column names for detection (lowercase, strip, normalize mu)
        self._col_lower: Dict[str, str] = {}
        for c in self._raw.columns:
            norm_key = str(c).lower().strip().replace("\u03bc", "\u00b5")
            if norm_key not in self._col_lower:
                self._col_lower[norm_key] = c

        self.sample_col_original = self._detect_col(
            sample_col, _SAMPLE_PRIORITY, required=False
        )
        self.celltype_col_original = self._detect_col(
            celltype_col, _CELLTYPE_PRIORITY, required=False
        )
        already_converted = bool(
            getattr(self._raw, "attrs", {}).get("coordinates_converted_from_um", False)
        )
        x_aliases = (
            _COORD_X_UM_FIRST_PRIORITY
            if self.coordinate_units_requested == "um" and not already_converted
            else _COORD_X_PRIORITY
        )
        y_aliases = (
            _COORD_Y_UM_FIRST_PRIORITY
            if self.coordinate_units_requested == "um" and not already_converted
            else _COORD_Y_PRIORITY
        )
        self._x_col = self._detect_col(None, x_aliases, required=True)
        self._y_col = self._detect_col(None, y_aliases, required=True)
        self._id_col = self._detect_col(None, _ID_PRIORITY, required=False)

        x_is_um = _is_um_coordinate_column(self._x_col, _X_UM_SET)
        y_is_um = _is_um_coordinate_column(self._y_col, _Y_UM_SET)
        raw_attr_unit = str(
            getattr(self._raw, "attrs", {}).get("detected_coordinate_unit") or ""
        ).lower()
        if already_converted:
            self.detected_coordinate_unit: str = "um"
        elif x_is_um or y_is_um:
            self.detected_coordinate_unit = "um"
        elif raw_adata_unit == "um":
            self.detected_coordinate_unit = "um"
        elif raw_attr_unit == "um":
            self.detected_coordinate_unit = "um"
        else:
            self.detected_coordinate_unit = "px"

        self.effective_coordinate_unit: str = (
            self.detected_coordinate_unit
            if self.coordinate_units_requested == "auto"
            else self.coordinate_units_requested
        )
        self.coordinates_converted_from_um: bool = already_converted

        if self._adata is not None:
            col_set = {str(c) for c in self._raw.columns}
            if markers is not None:
                var_lower = {str(v).strip().lower(): str(v) for v in self._adata.var_names}
                mat_markers = []
                for m in markers:
                    ms = str(m).strip()
                    matched = ms if ms in self._adata.var_names else var_lower.get(ms.lower())
                    if matched is not None and matched in col_set and matched not in mat_markers:
                        mat_markers.append(matched)
            else:
                mat_markers = [str(v) for v in self._adata.var_names if str(v) in col_set]
            self.markers = (
                mat_markers
                if (mat_markers or int(getattr(self._adata, "n_vars", 0)) == 0)
                else self._detect_markers()
            )
        else:
            self.markers = self._detect_markers()
        self.morph_cols: List[str] = self._detect_morph_cols()

        self.normalised: pd.DataFrame = self._build_normalised()

    # Detection helpers

    def _detect_col(
        self, override: Optional[str], aliases: Sequence[str] | set, required: bool
    ) -> Optional[str]:
        """Return the highest-priority column matching *aliases*."""
        if override is not None:
            return override
        ordered = aliases if isinstance(aliases, (list, tuple)) else sorted(aliases)
        for alias in ordered:
            norm_alias = str(alias).strip().lower().replace("\u03bc", "\u00b5")
            if norm_alias in self._col_lower:
                return self._col_lower[norm_alias]
        if required:
            raise ValueError(
                f"Could not auto-detect a column from aliases {aliases}. "
                f"Available columns: {list(self._raw.columns)}"
            )
        return None

    def _detect_markers(self) -> List[str]:
        """Return numeric marker column names, excluding coordinates, IDs, morphology, and QC metadata."""
        skip = {
            self.sample_col_original,
            self.celltype_col_original,
            self._x_col, self._y_col, self._id_col,
        }
        skip = {str(s).lower().strip() if s else None for s in skip}

        try:
            from iris_phenotyper.hitl_ensemble.schema_bridge import _is_non_marker_column
        except ImportError:
            _is_non_marker_column = None

        markers = []
        for col in self._raw.columns:
            cl = str(col).lower().strip()
            if cl in skip or cl in _NON_MARKER_COLS:
                continue
            if cl.startswith("unnamed"):
                continue
            if any(tok in cl for tok in _NON_MARKER_TOKENS):
                continue
            if _is_non_marker_column is not None and _is_non_marker_column(str(col)):
                continue
            if pd.api.types.is_bool_dtype(self._raw[col]):
                continue
            if not pd.api.types.is_numeric_dtype(self._raw[col]):
                continue
            markers.append(col)
        return markers

    def _detect_morph_cols(self) -> List[str]:
        """Return morphology column names present in the DataFrame."""
        return [
            orig for lower, orig in self._col_lower.items()
            if lower in _MORPH_COLS
        ]

    # Normalisation

    def _build_normalised(self) -> pd.DataFrame:
        """Construct the IRIS internal DataFrame while preserving all original columns."""
        out = self._raw.copy()

        # Sample identifier
        if self.sample_col_original:
            out["Image"] = _clean_sample_series(self._raw[self.sample_col_original])
        elif "Image" not in out.columns and len(self._raw.columns) > 0:
            first_col = self._raw.columns[0]
            first_lower = str(first_col).lower().strip()
            if (
                self._adata is None
                and not pd.api.types.is_numeric_dtype(self._raw[first_col])
                and first_lower
                not in (_COORD_X_ALIASES | _COORD_Y_ALIASES | _ID_ALIASES | _CELLTYPE_ALIASES | _MORPH_COLS)
            ):
                out["Image"] = _clean_sample_series(self._raw[first_col])
            else:
                out["Image"] = "Sample_1"

        # Cell ID (synthesize 1-indexed per-sample ObjectNumber if missing, NaN, or non-finite)
        if self._id_col:
            raw_ids = pd.to_numeric(self._raw[self._id_col], errors="coerce").astype(
                float
            )
            invalid_mask = ~np.isfinite(raw_ids.to_numpy(dtype=float))
            if invalid_mask.any():
                raw_ids = raw_ids.where(~invalid_mask, np.nan)
                if "Image" in out.columns:
                    synth = out.groupby("Image", sort=False).cumcount() + 1
                else:
                    synth = pd.Series(np.arange(1, len(out) + 1), index=out.index)
                raw_ids = raw_ids.fillna(synth)
            out["ObjectNumber"] = np.round(raw_ids.to_numpy(dtype=float)).astype(int)
        else:
            if "Image" in out.columns:
                out["ObjectNumber"] = (
                    out.groupby("Image", sort=False).cumcount() + 1
                ).astype(int)
            else:
                out["ObjectNumber"] = np.arange(1, len(out) + 1, dtype=int)

        # Coordinates (normalized into canonical 0-based image pixels when possible)
        pos_x = pd.to_numeric(self._raw[self._x_col], errors="coerce").astype(float)
        pos_y = pd.to_numeric(self._raw[self._y_col], errors="coerce").astype(float)
        if (
            not self.coordinates_converted_from_um
            and self.effective_coordinate_unit == "um"
            and self.microns_per_pixel is not None
            and self.microns_per_pixel > 0.0
        ):
            mpp = float(self.microns_per_pixel)
            pos_x = pos_x / mpp
            pos_y = pos_y / mpp
            self.coordinates_converted_from_um = True

        out["Pos_X"] = pos_x
        out["Pos_Y"] = pos_y
        if self.coordinates_converted_from_um:
            out.attrs["coordinate_units"] = "px"
            out.attrs["coordinates_converted_from_um"] = True
        out.attrs["detected_coordinate_unit"] = self.detected_coordinate_unit

        # Cell type
        ct_src = (
            out["cell_type"]
            if "cell_type" in out.columns
            else (self._raw[self.celltype_col_original] if self.celltype_col_original else None)
        )
        if ct_src is not None:
            ct_clean = ct_src.astype(object).where(ct_src.notna(), "").astype(str).str.strip()
            is_missing = ct_clean.str.lower().isin(_NULL_STRINGS)
            out["cell_type"] = ct_clean.where(~is_missing, "Unassigned")

        return out

    # Public helpers

    def per_sample(self) -> Dict[str, pd.DataFrame]:
        """Return a dict mapping sample name to normalised DataFrame slice."""
        if "Image" not in self.normalised.columns:
            return {"all": self.normalised}
        return {
            name: grp.reset_index(drop=True)
            for name, grp in self.normalised.groupby("Image")
        }

    def intensity_matrix(self, stat: Optional[str] = None) -> pd.DataFrame:
        """Extract a ``cells x markers`` intensity matrix indexed by ``ObjectNumber``."""
        s = stat or self._intensity_stat
        suffix = f"_{s}"
        cols = [c for c in self.normalised.columns if str(c).endswith(suffix)]

        if cols:
            marker_names = [str(c)[:-len(suffix)] for c in cols]
            mat = self.normalised[cols].copy()
            mat.columns = marker_names
        else:
            cols = [m for m in self.markers if m in self.normalised.columns]
            mat = self.normalised[cols].copy()

        mat.index = self.normalised["ObjectNumber"].values
        return mat

    def cell_type_labels(self) -> Optional[pd.Series]:
        """Return the ``cell_type`` series indexed by ``ObjectNumber``, or None."""
        if "cell_type" in self.normalised.columns:
            return self.normalised.set_index("ObjectNumber")["cell_type"]
        return None

    # AnnData bridge

    def to_anndata(self, sample_name: Optional[str] = None):
        """Convert or sync the adapter table to a Scanpy/Squidpy ``anndata.AnnData`` object."""
        if self._adata is not None:
            if sample_name:
                df_full = self.normalised
                sample_mask = (
                    (df_full["Image"].astype(str) == str(sample_name)).to_numpy()
                    if "Image" in df_full.columns
                    else np.zeros(len(df_full), dtype=bool)
                )
                if not sample_mask.any():
                    s_col = find_sample_column(self._adata)
                    if s_col is not None and s_col in self._adata.obs.columns:
                        cleaned_obs_s = _clean_sample_series(self._adata.obs[s_col])
                        sample_mask = (cleaned_obs_s == str(sample_name)).to_numpy()
                sub_adata = self._adata[sample_mask].copy()
                sub_df = df_full.loc[sample_mask].reset_index(drop=True)
                return sync_dataframe_to_anndata(sub_adata, sub_df)
            return sync_dataframe_to_anndata(self._adata.copy(), self.normalised)

        df = self.normalised
        if sample_name:
            df = df[df["Image"] == sample_name].reset_index(drop=True)

        suffix = f"_{self._intensity_stat}"
        marker_cols = [
            c
            for c in df.columns
            if str(c).endswith(suffix)
            and not any(tok in str(c).lower() for tok in ("_nuc_", "_cyto_", "_mem_"))
        ]
        if marker_cols:
            marker_names = [str(c)[:-len(suffix)] for c in marker_cols]
        else:
            marker_cols = [m for m in self.markers if m in df.columns]
            marker_names = [str(m) for m in marker_cols]

        return dataframe_to_anndata(df, markers=marker_names, modality="protein")

    # Factory classmethods

    @classmethod
    def from_anndata(
        cls,
        adata: Any,
        *,
        markers: Optional[Sequence[str]] = None,
        max_dense_markers: Optional[int] = 256,
        layer: Optional[str] = None,
        sample_col: Optional[str] = None,
        celltype_col: Optional[str] = None,
        intensity_stat: str = "mean",
        coordinate_units: str = "auto",
        microns_per_pixel: Optional[float] = None,
    ) -> "IrisDataAdapter":
        """Initialize an ``IrisDataAdapter`` from an ``AnnData`` without full sparse densification."""
        if not is_anndata(adata):
            raise TypeError(f"Expected anndata.AnnData, got {type(adata).__name__}")
        norm_unit = _normalize_adapter_coord_unit(coordinate_units)
        effective_max = None if markers is not None else max_dense_markers
        df = anndata_to_dataframe(
            adata,
            include_markers=True,
            markers=markers,
            max_dense_markers=effective_max,
            layer=layer,
            coordinate_units=norm_unit,
            microns_per_pixel=microns_per_pixel,
        )
        return cls(
            df,
            sample_col=sample_col,
            celltype_col=celltype_col,
            intensity_stat=intensity_stat,
            adata=adata,
            markers=markers,
            max_dense_markers=effective_max,
            coordinate_units=norm_unit,
            microns_per_pixel=microns_per_pixel,
        )

    @classmethod
    def from_file(
        cls,
        path: str | Path,
        sheet_name: int | str = 0,
        **kwargs,
    ) -> "IrisDataAdapter":
        """Load an XLSX/CSV/TSV/Parquet/AnnData (.h5ad) file into ``IrisDataAdapter``."""
        path = Path(path)
        suffix = path.suffix.lower()
        if suffix == ".h5ad":
            adata = read_spatial_anndata(path)
            return cls.from_anndata(adata, **kwargs)
        if suffix in (".xlsx", ".xls", ".xlsm"):
            df = pd.read_excel(path, sheet_name=sheet_name)
        elif suffix == ".csv":
            df = pd.read_csv(path)
        elif suffix in (".tsv", ".txt"):
            df = pd.read_csv(path, sep="\t")
        elif suffix == ".parquet":
            df = pd.read_parquet(path)
        else:
            raise ValueError(f"Unsupported file format: {path.suffix}")
        return cls(df, **kwargs)


# IrisPhenotypeMapper

class IrisPhenotypeMapper:
    """Map segmentation mask cell IDs to cell types and build per-type binary overlays."""

    DEFAULT_COLORS = list(CANONICAL_CELLTYPE_PALETTE)

    def __init__(
        self,
        mask: np.ndarray,
        df: pd.DataFrame,
        target_col: str = "cell_type",
        max_id_bound: Optional[int] = None,
    ) -> None:
        if mask.ndim > 2:
            mask = mask[0] if mask.shape[0] < mask.shape[-1] else mask[..., 0]
        self.mask = mask
        self.df = df.copy()
        self.target_col = target_col if target_col in df.columns else self._fallback_col(df)
        self._max_id_bound: Optional[int] = (
            int(max_id_bound) if max_id_bound is not None else None
        )

    def _get_max_id_bound(self) -> int:
        """Return and cache the maximum integer label ID present in the mask."""
        if self._max_id_bound is not None:
            return self._max_id_bound
        if self.mask.size == 0:
            self._max_id_bound = 0
            return 0
        raw_max = self.mask.max()
        if hasattr(raw_max, "compute"):
            raw_max = raw_max.compute()
        self._max_id_bound = int(raw_max)
        return self._max_id_bound

    def _sample_mask_coords(self, ys: np.ndarray, xs: np.ndarray) -> np.ndarray:
        """Sample mask values at vectorized integer pixel coordinates."""
        if ys.size == 0:
            return np.empty(0, dtype=np.int64)
        if hasattr(self.mask, "vindex"):
            return np.asarray(self.mask.vindex[ys, xs].compute(), dtype=np.int64)
        return np.asarray(self.mask[ys, xs], dtype=np.int64)

    def _lookup_3x3_neighbors(self, ys: np.ndarray, xs: np.ndarray, h: int, w: int) -> np.ndarray:
        """Sample the 8 immediate neighbors only at miss coordinates (O(N_zero))."""
        if ys.size == 0 or h <= 0 or w <= 0:
            return np.zeros(ys.size, dtype=np.int64)
        offsets = (
            (-1, -1), (-1, 0), (-1, 1),
            (0, -1), (0, 1),
            (1, -1), (1, 0), (1, 1),
        )
        fallback = np.zeros(ys.size, dtype=np.int64)
        if hasattr(self.mask, "vindex"):
            import dask

            tasks = [
                self.mask.vindex[np.clip(ys + dy, 0, h - 1), np.clip(xs + dx, 0, w - 1)]
                for dy, dx in offsets
            ]
            for nbr in dask.compute(*tasks):
                np.maximum(fallback, np.asarray(nbr, dtype=np.int64), out=fallback)
            return fallback

        for dy, dx in offsets:
            ny = np.clip(ys + dy, 0, h - 1)
            nx = np.clip(xs + dx, 0, w - 1)
            nbr = np.asarray(self.mask[ny, nx], dtype=np.int64)
            np.maximum(fallback, nbr, out=fallback)
        return fallback

    def _fallback_col(self, df: pd.DataFrame) -> str:
        for c in ("cell_type", "Verified_CellType", "CellType", "GROUP", "Phenotype", "Label"):
            if c in df.columns:
                return c

        # If still not found, return the last object/string column or just the first column
        for c in df.columns:
            if df[c].dtype == object or df[c].dtype.name == 'category':
                return c

        return df.columns[0] if len(df.columns) > 0 else "cell_type"

    def resolve_ids(self) -> pd.DataFrame:
        """Resolve ``ObjectNumber`` in O(N_cells) via bound validation and 3x3 miss lookup."""
        df = self.df.copy()
        h, w = self.mask.shape[-2], self.mask.shape[-1]

        if "ObjectNumber" in df.columns:
            existing_ids = (
                pd.to_numeric(df["ObjectNumber"], errors="coerce")
                .replace([np.inf, -np.inf], np.nan)
                .fillna(0)
                .astype(np.int64)
            )
        else:
            existing_ids = pd.Series(0, index=df.index, dtype=np.int64)

        pos_mask = existing_ids > 0
        has_valid_obj = bool(pos_mask.any())
        existing_arr = existing_ids.to_numpy()
        lookup_ids: Optional[np.ndarray] = None

        if {"Pos_X", "Pos_Y"}.issubset(df.columns) and h > 0 and w > 0:
            x_num = pd.to_numeric(df["Pos_X"], errors="coerce")
            y_num = pd.to_numeric(df["Pos_Y"], errors="coerce")
            valid = x_num.notna() & y_num.notna()

            xs = np.round(x_num.fillna(-1).values).astype(np.int64, copy=False)
            ys = np.round(y_num.fillna(-1).values).astype(np.int64, copy=False)

            in_bounds = valid.values & (xs >= 0) & (xs < w) & (ys >= 0) & (ys < h)
            lookup_ids = np.zeros(len(df), dtype=np.int64)

            if in_bounds.any():
                v_idx = np.flatnonzero(in_bounds)
                v_xs = xs[v_idx]
                v_ys = ys[v_idx]

                direct_vals = self._sample_mask_coords(v_ys, v_xs)
                lookup_ids[v_idx] = direct_vals

                zero_idx = np.flatnonzero(direct_vals == 0)
                if zero_idx.size > 0:
                    fallback_vals = self._lookup_3x3_neighbors(
                        v_ys[zero_idx], v_xs[zero_idx], h, w
                    )
                    lookup_ids[v_idx[zero_idx]] = fallback_vals

        trust_existing = False
        if has_valid_obj and self.mask.size > 0:
            pos_vals = existing_arr[pos_mask.to_numpy()]
            max_id_bound = self._get_max_id_bound()
            if max_id_bound > 0:
                bound_ok = (pos_vals > 0) & (pos_vals <= max_id_bound)
                trust_existing = float(bound_ok.mean()) >= 0.5
                if trust_existing and lookup_ids is not None:
                    paired = (existing_arr > 0) & (lookup_ids > 0)
                    if paired.any():
                        spatial_agree = float(
                            (existing_arr[paired] == lookup_ids[paired]).mean()
                        )
                        if spatial_agree < 0.5:
                            trust_existing = False

        if lookup_ids is not None:
            if has_valid_obj and trust_existing:
                df["ObjectNumber"] = np.where(existing_arr > 0, existing_arr, lookup_ids)
            elif has_valid_obj:
                df["ObjectNumber"] = np.where(lookup_ids > 0, lookup_ids, existing_arr)
            else:
                df["ObjectNumber"] = lookup_ids
        elif "ObjectNumber" not in df.columns:
            df["ObjectNumber"] = np.arange(1, len(df) + 1)

        self.df = df
        return df

    def get_masks_by_type(self) -> Dict[str, Tuple[np.ndarray, str]]:
        """Build uint8 binary masks and hex colors per unique cell type."""
        if self.target_col not in self.df.columns:
            return {}

        self.resolve_ids()

        unique_types = sorted(
            s
            for s in (str(ct).strip() for ct in self.df[self.target_col].dropna().unique())
            if s and s.lower() not in _NULL_STRINGS
        )
        palette = {
            ct: self.DEFAULT_COLORS[i % len(self.DEFAULT_COLORS)]
            for i, ct in enumerate(unique_types)
        }

        # Filter strictly for cells with positive ObjectNumber (oid > 0)
        # Background is ALWAYS 0 in segmentation masks and must NEVER be mapped as a cell!
        valid_df = self.df[pd.to_numeric(self.df["ObjectNumber"], errors="coerce").fillna(0) > 0]

        result: Dict[str, Tuple[np.ndarray, str]] = {}
        h, w = self.mask.shape[-2], self.mask.shape[-1]

        max_id = self._get_max_id_bound()
        # Fast path: Vectorized categorical LUT indexing (single pass over the image array)
        if 0 < max_id < 2_000_000 and len(valid_df) > 0:
            lut = np.zeros(max_id + 1, dtype=np.uint16)
            for type_idx, cell_type in enumerate(unique_types, start=1):
                t_ids = (
                    valid_df.loc[
                        valid_df[self.target_col].astype(str) == cell_type,
                        "ObjectNumber",
                    ]
                    .astype(np.int64)
                    .values
                )
                valid_t_ids = t_ids[(t_ids > 0) & (t_ids <= max_id)]
                if len(valid_t_ids) > 0:
                    lut[valid_t_ids] = type_idx

            cat_mask = lut[self.mask]
            for type_idx, cell_type in enumerate(unique_types, start=1):
                binary = (cat_mask == type_idx).astype(np.uint8)
                result[cell_type] = (binary, palette[cell_type])
        else:
            # Fallback path for empty masks or sparse large IDs
            for cell_type in unique_types:
                type_rows = valid_df[valid_df[self.target_col].astype(str) == cell_type]
                target_ids = type_rows["ObjectNumber"].astype(np.int64).unique()
                target_ids = target_ids[target_ids > 0]
                if len(target_ids) == 0:
                    binary = np.zeros((h, w), dtype=np.uint8)
                else:
                    binary = np.isin(self.mask, target_ids).astype(np.uint8)
                result[cell_type] = (binary, palette[cell_type])

        return result
