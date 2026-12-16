"""Data adapter normalizing external spatial-omics tables into IRIS internal schema.

- Normalizes sample names, coordinates, 1-indexed cell IDs, and cell-type labels
- Auto-detects fluorescence markers and builds per-type binary overlays
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from iris_common.anndata_io import (
    _convert_um_coords_to_px,
    _has_multiblock_pixel_metadata,
    _resolve_anndata_coord_conversion,
    anndata_to_dataframe,
    dataframe_to_anndata,
    is_anndata,
    read_spatial_anndata,
    sync_dataframe_to_anndata,
)
from iris_common.schema import (
    _QUPATH_COMPARTMENT_RE,
    CANONICAL_CELLTYPE_PALETTE,
    INTENSITY_STAT_PRIORITY,
    X_COORD_ALIASES,
    X_COORD_UM_ALIASES,
    Y_COORD_ALIASES,
    Y_COORD_UM_ALIASES,
    _resolve_canonical_cell_ids,
    detect_coordinate_columns_and_unit,
    find_sample_column,
    normalize_tma_core_id,
    resolve_marker_column,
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

_CELLTYPE_PRE_GROUP_PRIORITY: Tuple[str, ...] = (
    "cell_type",
    "verified_celltype",
    "manual_label",
    "celltype",
    "phenotype",
)
_CELLTYPE_POST_GROUP_PRIORITY: Tuple[str, ...] = (
    "label",
    "class",
)
_CELLTYPE_PRIORITY: Tuple[str, ...] = (
    *_CELLTYPE_PRE_GROUP_PRIORITY,
    *_CELLTYPE_POST_GROUP_PRIORITY,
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
    "tma core",
    "library_id",
    "filename",
    "file",
    "slide",
)

_COORD_X_ALIASES = set(_COORD_X_PRIORITY) | {"voron_x_px", "pos_x_px"}
_COORD_Y_ALIASES = set(_COORD_Y_PRIORITY) | {"voron_y_px", "pos_y_px"}
_CELLTYPE_ALIASES = set(_CELLTYPE_PRIORITY)
_ID_ALIASES = set(_ID_PRIORITY) | {"cell_uid"}
_SAMPLE_ALIASES = {
    "image",
    "sample",
    "core",
    "core_id",
    "block_id",
    "filename",
    "file",
    "raw_file",
    "sample_id",
    "sample_name",
    "tma_core",
    "tma core",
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
    "area", "area_px2", "area_um2", "perimeter", "eccentricity", "solidity",
    "major_axis_length", "minor_axis_length", "orientation",
    "extent", "equivalent_diameter_area", "elongation",
    "circularity", "compactness", "roundness", "cellsize", "cell_size",
    "dilated_area", "annular_area", "sphericity",
    "nuclear_area", "cyto_area", "nc_area_ratio",
}

_ALWAYS_EXCLUDED_TECH_LOWER = frozenset(
    {
        "hoechst",
        "hoechst33342",
        "hoechst 33342",
        "hoechst_33342",
        "autofluorescence",
        "af",
        "dna",
        "dna1",
        "dna2",
        "dna_amount",
        "integrated_dna",
    }
)

_COUNTERSTAIN_CHANNEL_LOWER = frozenset(
    {
        "dapi",
        "tritc",
        "cy5",
    }
) | _ALWAYS_EXCLUDED_TECH_LOWER

_STAT_SUFFIX_STRIP_RE = re.compile(
    r"^(?P<base>.+?)_(?:" + "|".join(INTENSITY_STAT_PRIORITY) + r")$",
    re.IGNORECASE,
)


def _normalize_channel_base_lower(col_name: str) -> str:
    """Extract normalized lowercase channel base name across raw, stat-suffixed, and QuPath headers."""
    raw = str(col_name).strip()
    m_qp = _QUPATH_COMPARTMENT_RE.match(raw)
    if m_qp is not None:
        return m_qp.group("marker").strip().lower()
    m_st = _STAT_SUFFIX_STRIP_RE.match(raw)
    if m_st is not None:
        return m_st.group("base").strip().lower()
    return raw.lower()


def _is_technical_channel_col(col_name: str, *, include_counterstains: bool = True) -> bool:
    """Return True when *col_name* is a technical counterstain, DNA, or autofluorescence channel."""
    base = _normalize_channel_base_lower(col_name)
    target = _COUNTERSTAIN_CHANNEL_LOWER if include_counterstains else _ALWAYS_EXCLUDED_TECH_LOWER
    return base in target or str(col_name).strip().lower() in target


# Columns to always exclude from marker detection
_NON_MARKER_COLS = (
    _COORD_X_ALIASES | _COORD_Y_ALIASES | _CELLTYPE_ALIASES |
    _ID_ALIASES | _SAMPLE_ALIASES | _MORPH_COLS | _ALWAYS_EXCLUDED_TECH_LOWER |
    {
        "unnamed: 0", "index", "file", "row", "col", "notes", "batch",
        "global_id", "source_row_idx", "_source_row_idx", "_orig_object_number",
        "pixel_size_um", "microns_per_pixel", "scale_factor",
        "study_id", "patient_id", "donor_id", "subject_id", "replicate_id",
        "replicate", "donor", "tissue", "path_case_no", "is_control_core",
        "has_tiff_and_boundary", "histology_type",
        "qc_artifact_mask", "qc_artifact_reason", "aleatoric_entropy", "epistemic_jsd",
        "hitlensemble", "hitlensemble_openworld", "hitlensemble_prioronly",
        "maps", "stellar", "astir", "nimbus", "manual_gate",
        "cellular_neighborhood", "cellular_neighborhood_id",
        "spatial_context", "spatiallda_entropy",
        "local_shannon_diversity", "local_cell_density",
        "leiden", "louvain", "cluster", "clusters", "seurat_clusters",
        "annotated_region", "qc_class", "qc_flag",
        "hitl_model_agreement", "hitl_confidence", "reviewed_round",
        "round_num", "event_idx", "group",
    }
)
_NON_MARKER_LOWER = _NON_MARKER_COLS

_NON_MARKER_TOKENS = (
    "_nuclear_fraction",
    "_confidence", "_prob", "_probability", "_nimbus_positivity",
    "nimbus_pos_", "is_novel", "isnovel", "is_low_conf",
    "triage", "eval_split", "openworld", "prioronly",
    "_nuc_", "_cyto_", "_mem_", "_nc_ratio", "spatiallda_",
    "hitl_", "qc_artifact_",
)

_DNA_BARCODE_RE = re.compile(r"^[ACGTNacgtn]{10,}(?:-\d+)?$")
_UUID_OR_HEX_RE = re.compile(
    r"^(?:[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}|[0-9a-fA-F]{16,})$"
)
_CELL_BARCODE_RE = re.compile(r"^(?:cell|spot|bead|obs|bc)[_-]?\d{3,}$", re.IGNORECASE)
_BARCODE_COL_NAMES = frozenset(
    {
        "barcode",
        "cell_barcode",
        "cell_id",
        "spot_id",
        "bead_id",
        "obs_name",
        "obs_id",
        "uuid",
        "unnamed: 0",
        "index",
    }
)


def _looks_like_sample_fallback_col(col_name: Any, series: pd.Series) -> bool:
    """Return True if column 0 has low cardinality and non-barcode values safe for ``COL_SAMPLE``."""
    col_lower = str(col_name).strip().lower()
    if (
        not col_lower
        or col_lower in _BARCODE_COL_NAMES
        or col_lower.startswith("unnamed:")
        or "barcode" in col_lower
        or "uuid" in col_lower
        or col_lower in (_COORD_X_ALIASES | _COORD_Y_ALIASES | _ID_ALIASES | _CELLTYPE_ALIASES | _MORPH_COLS)
    ):
        return False
    if pd.api.types.is_numeric_dtype(series) or pd.api.types.is_bool_dtype(series):
        return False
    n_rows = len(series)
    if n_rows <= 0:
        return False
    non_null = series.dropna()
    if len(non_null) == 0:
        return False
    n_unique = int(non_null.nunique(dropna=True))
    if not (n_unique < 0.5 * n_rows):
        return False

    sample_strs = [str(v).strip() for v in non_null.iloc[:200] if str(v).strip()]
    if not sample_strs:
        return False
    barcode_hits = sum(
        1
        for s in sample_strs
        if _DNA_BARCODE_RE.match(s) or _UUID_OR_HEX_RE.match(s) or _CELL_BARCODE_RE.match(s)
    )
    return (barcode_hits / len(sample_strs)) < 0.25


_BLOCK_PREFIX_RE = re.compile(r"^([A-Z])(?=[A-Z][a-z]|[0-9_-]|$)")
_BLOCK_WORD_RE = re.compile(r"^block[_\s-]+([A-Za-z0-9]+)", re.IGNORECASE)


def _infer_block_id_from_path(path: Path, idx: int) -> str:
    """Infer TMA block identifier from *path* stem or fallback to ``Block_<idx+1>``."""
    stem = path.stem.strip()
    if stem.lower().endswith(".ome"):
        stem = stem[:-4].strip()
    m_word = _BLOCK_WORD_RE.match(stem)
    if m_word is not None:
        return m_word.group(1)
    m_lead = _BLOCK_PREFIX_RE.match(stem)
    if m_lead is not None:
        return m_lead.group(1)
    return stem or f"Block_{idx + 1}"


def _lookup_block_pixel_size(block_id: str, block_pixel_size_um: Mapping[str, float]) -> float:
    """Resolve positive finite ``µm/px`` scale factor for *block_id*."""
    if block_id in block_pixel_size_um:
        raw = block_pixel_size_um[block_id]
    else:
        low_map = {str(k).strip().lower(): v for k, v in block_pixel_size_um.items()}
        b_low = block_id.strip().lower()
        if b_low in low_map:
            raw = low_map[b_low]
        elif len(b_low) >= 1 and b_low[0] in low_map:
            raw = low_map[b_low[0]]
        else:
            raise KeyError(
                f"Missing pixel size (um/px) for block_id {block_id!r} in block_pixel_size_um."
            )
    mpp = float(raw)
    if not np.isfinite(mpp) or mpp <= 0.0:
        raise ValueError(
            f"block_pixel_size_um[{block_id!r}] must be positive and finite, got {raw!r}."
        )
    return mpp


def _read_tabular_file(path: Path, sheet_name: Union[int, str] = 0) -> pd.DataFrame:
    """Load a single tabular cohort file into a DataFrame."""
    suffix = path.suffix.lower()
    if suffix == ".h5ad":
        return anndata_to_dataframe(read_spatial_anndata(path), include_markers=True)
    if suffix in (".xlsx", ".xls", ".xlsm"):
        return pd.read_excel(path, sheet_name=sheet_name)
    if suffix == ".csv":
        return pd.read_csv(path, encoding="utf-8")
    if suffix in (".tsv", ".txt"):
        return pd.read_csv(path, sep="\t", encoding="utf-8")
    if suffix == ".parquet":
        return pd.read_parquet(path)
    raise ValueError(f"Unsupported file format: {path.suffix}")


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
        exclude_counterstains: bool = False,
        exclude_technical: Optional[bool] = None,
    ) -> None:
        self.exclude_counterstains: bool = bool(
            exclude_counterstains if exclude_technical is None else exclude_technical
        )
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
            iris_uns_in = getattr(adata, "uns", {}).get("iris")
            pre_conv = (
                bool(iris_uns_in.get("coordinates_converted_from_um", False))
                if isinstance(iris_uns_in, Mapping)
                else False
            )
            df = anndata_to_dataframe(
                df,
                include_markers=True,
                markers=markers,
                max_dense_markers=max_dense_markers,
                coordinate_units=self.coordinate_units_requested if pre_conv else "px",
                microns_per_pixel=self.microns_per_pixel if pre_conv else None,
            )
        elif adata is not None and getattr(adata, "obs", None) is not None:
            _, _, raw_adata_unit = detect_coordinate_columns_and_unit(adata.obs)

        self._adata: Optional[Any] = adata
        self._raw_adata_unit: Optional[str] = raw_adata_unit
        self._raw = df.copy(deep=False)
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
        self.celltype_col_original = self._detect_celltype_col(celltype_col)
        self._id_col = self._detect_col(None, _ID_PRIORITY, required=False)
        self._refresh_coordinate_column_detection()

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
                mat_markers = [
                    str(v)
                    for v in self._adata.var_names
                    if str(v) in col_set
                    and not (
                        self.exclude_counterstains
                        and _is_technical_channel_col(str(v), include_counterstains=True)
                    )
                ]
            self.markers = (
                mat_markers
                if (mat_markers or int(getattr(self._adata, "n_vars", 0)) == 0)
                else self._detect_markers()
            )
        else:
            self.markers = self._detect_markers()
        self.biological_markers: List[str] = [
            m for m in self.markers if not _is_technical_channel_col(str(m), include_counterstains=True)
        ]
        self.morph_cols: List[str] = self._detect_morph_cols()

        self.normalised: pd.DataFrame = self._build_normalised()

    @property
    def raw(self) -> pd.DataFrame:
        """Return the un-mutated raw input DataFrame."""
        return self._raw

    # Detection helpers

    def _detect_col(
        self,
        override: Optional[str],
        aliases: Sequence[str] | set,
        required: bool,
        *,
        prefer_numeric: bool = False,
    ) -> Optional[str]:
        """Return the highest-priority column matching *aliases*."""
        if override is not None:
            return override
        ordered = aliases if isinstance(aliases, (list, tuple)) else sorted(aliases)
        fallback_col: Optional[str] = None
        for alias in ordered:
            norm_alias = str(alias).strip().lower().replace("\u03bc", "\u00b5")
            if norm_alias in self._col_lower:
                col_name = self._col_lower[norm_alias]
                if not prefer_numeric:
                    return col_name
                ser = self._raw[col_name]
                if pd.api.types.is_numeric_dtype(ser) and not pd.api.types.is_bool_dtype(ser):
                    return col_name
                if fallback_col is None:
                    fallback_col = col_name
        if fallback_col is not None:
            return fallback_col
        if required:
            raise ValueError(
                f"Could not auto-detect a column from aliases {aliases}. "
                f"Available columns: {list(self._raw.columns)}"
            )
        return None

    def _detect_celltype_col(self, override: Optional[str]) -> Optional[str]:
        """Detect phenotype column while matching legacy ``GROUP`` case-sensitively only."""
        if override is not None:
            return override
        hit = self._detect_col(None, _CELLTYPE_PRE_GROUP_PRIORITY, required=False)
        if hit is not None:
            return hit
        if "GROUP" in self._raw.columns:
            ser = self._raw["GROUP"]
            if not pd.api.types.is_numeric_dtype(ser) and not pd.api.types.is_bool_dtype(ser):
                return "GROUP"
        return self._detect_col(None, _CELLTYPE_POST_GROUP_PRIORITY, required=False)

    def _detect_markers(self) -> List[str]:
        """Return deduplicated biological marker base names, excluding metadata and morphology."""
        skip = {
            self.sample_col_original,
            self.celltype_col_original,
            self._x_col,
            self._y_col,
            self._id_col,
        }
        skip_low = {str(s).lower().strip() for s in skip if s}

        try:
            from iris_phenotyper.hitl_ensemble.schema_bridge import _is_non_marker_column
        except ImportError:
            _is_non_marker_column = None

        stat_rank = {stat: idx for idx, stat in enumerate(INTENSITY_STAT_PRIORITY)}
        candidates: Dict[str, Tuple[int, int, str]] = {}
        order_counter = 0

        for col in self._raw.columns:
            col_str = str(col).strip()
            cl = col_str.lower()
            if not cl or cl.startswith(("_", "unnamed", "raw::", "prior_")):
                continue
            if cl in skip_low or cl in _NON_MARKER_COLS:
                continue
            if _is_technical_channel_col(
                col_str, include_counterstains=self.exclude_counterstains
            ):
                continue
            if any(tok in cl for tok in _NON_MARKER_TOKENS):
                continue
            if _is_non_marker_column is not None and _is_non_marker_column(col_str):
                continue
            if pd.api.types.is_bool_dtype(self._raw[col]) or not pd.api.types.is_numeric_dtype(
                self._raw[col]
            ):
                continue

            m_qp = _QUPATH_COMPARTMENT_RE.match(col_str)
            if m_qp is not None:
                comp = m_qp.group("comp").strip().lower()
                raw_stat = m_qp.group("stat").strip().lower()
                norm_stat = "std" if raw_stat.startswith("std") else raw_stat
                if comp not in ("cell", "cytoplasm") or norm_stat not in stat_rank:
                    continue
                base = m_qp.group("marker").strip()
                rank = (10 if comp == "cell" else 20) + stat_rank[norm_stat]
            else:
                m_st = _STAT_SUFFIX_STRIP_RE.match(col_str)
                if m_st is not None:
                    base = m_st.group("base").strip()
                    stat_part = col_str[len(m_st.group("base")) + 1 :].lower()
                    rank = stat_rank.get(stat_part, 99) + 1
                else:
                    base = col_str
                    rank = 0

            base_low = base.lower()
            if (
                not base
                or base_low in skip_low
                or base_low in _NON_MARKER_COLS
                or _is_technical_channel_col(
                    base, include_counterstains=self.exclude_counterstains
                )
                or (_is_non_marker_column is not None and _is_non_marker_column(base))
            ):
                continue
            if base_low not in candidates:
                candidates[base_low] = (order_counter, rank, base)
                order_counter += 1
            else:
                prev_ord, prev_rank, prev_name = candidates[base_low]
                if rank < prev_rank:
                    candidates[base_low] = (prev_ord, rank, base)
                else:
                    candidates[base_low] = (prev_ord, prev_rank, prev_name)

        if not candidates:
            flat_suffixes = (("_nuc_mean", 0), ("_mem_mean", 1), ("_cyto_mean", 2))
            for col in self._raw.columns:
                col_str = str(col).strip()
                cl = col_str.lower()
                if not cl or cl in skip_low:
                    continue
                if pd.api.types.is_bool_dtype(self._raw[col]) or not pd.api.types.is_numeric_dtype(
                    self._raw[col]
                ):
                    continue
                for suf, rank in flat_suffixes:
                    if cl.endswith(suf):
                        base = col_str[: len(col_str) - len(suf)].strip()
                        base_low = base.lower()
                        if (
                            not base
                            or base_low in skip_low
                            or base_low in _NON_MARKER_COLS
                            or _is_technical_channel_col(
                                base, include_counterstains=self.exclude_counterstains
                            )
                            or (_is_non_marker_column is not None and _is_non_marker_column(base))
                        ):
                            break
                        if base_low not in candidates:
                            candidates[base_low] = (order_counter, rank, base)
                            order_counter += 1
                        else:
                            prev_ord, prev_rank, prev_name = candidates[base_low]
                            if rank < prev_rank:
                                candidates[base_low] = (prev_ord, rank, base)
                            else:
                                candidates[base_low] = (prev_ord, prev_rank, prev_name)
                        break

        return [item[2] for item in sorted(candidates.values(), key=lambda x: x[0])]

    def _detect_morph_cols(self) -> List[str]:
        """Return morphology column names present in the DataFrame."""
        return [
            orig for lower, orig in self._col_lower.items()
            if lower in _MORPH_COLS
        ]

    def _refresh_coordinate_column_detection(self) -> None:
        """Select active raw X/Y columns and resolve detected/effective coordinate units."""
        raw_attrs = getattr(self._raw, "attrs", {}) or {}
        already_converted = bool(raw_attrs.get("coordinates_converted_from_um", False))
        raw_coord_unit = ""
        if raw_attrs.get("coordinate_units") is not None:
            try:
                raw_coord_unit = _normalize_adapter_coord_unit(
                    str(raw_attrs.get("coordinate_units"))
                )
            except ValueError:
                raw_coord_unit = ""
        prefer_um_cols = (
            self.coordinate_units_requested == "um"
            or (self.coordinate_units_requested == "auto" and raw_coord_unit == "um")
        ) and not already_converted
        x_aliases = _COORD_X_UM_FIRST_PRIORITY if prefer_um_cols else _COORD_X_PRIORITY
        y_aliases = _COORD_Y_UM_FIRST_PRIORITY if prefer_um_cols else _COORD_Y_PRIORITY
        self._x_col = self._detect_col(None, x_aliases, required=True, prefer_numeric=True)
        self._y_col = self._detect_col(None, y_aliases, required=True, prefer_numeric=True)

        x_is_um = _is_um_coordinate_column(self._x_col, _X_UM_SET)
        y_is_um = _is_um_coordinate_column(self._y_col, _Y_UM_SET)
        raw_attr_unit = str(raw_attrs.get("detected_coordinate_unit") or "").lower()
        if already_converted:
            self.detected_coordinate_unit: str = "um"
        elif raw_coord_unit == "um" or x_is_um or y_is_um:
            self.detected_coordinate_unit = "um"
        elif self._raw_adata_unit == "um":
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

    def _resolve_coordinates_arrays(
        self,
        *,
        allow_row_mpp_without_scalar: bool = False,
        use_adata_uns_fallback: bool = True,
    ) -> Tuple[np.ndarray, np.ndarray, bool]:
        """Compute canonical ``(Pos_X, Pos_Y, converted_from_um)`` from ``self._raw``."""
        pos_x = pd.to_numeric(self._raw[self._x_col], errors="coerce").to_numpy(
            dtype=np.float64, copy=True
        )
        pos_y = pd.to_numeric(self._raw[self._y_col], errors="coerce").to_numpy(
            dtype=np.float64, copy=True
        )
        if len(self._raw) > 0:
            if np.isinf(pos_x).any() or np.isinf(pos_y).any():
                raise ValueError(
                    f"Spatial coordinates ({self._x_col!r}, {self._y_col!r}) contain infinite values."
                )
            if not np.any(np.isfinite(pos_x) & np.isfinite(pos_y)):
                raise ValueError(
                    f"Spatial coordinates ({self._x_col!r}, {self._y_col!r}) contain no finite values."
                )

        raw_attrs = getattr(self._raw, "attrs", {}) or {}
        raw_already_conv = bool(raw_attrs.get("coordinates_converted_from_um", False))
        if raw_already_conv or self.effective_coordinate_unit != "um":
            return pos_x, pos_y, raw_already_conv

        conv_mpp = self.microns_per_pixel
        if conv_mpp is None and use_adata_uns_fallback and self._adata is not None:
            iris_uns = getattr(self._adata, "uns", {}).get("iris")
            _eu, uns_mpp = _resolve_anndata_coord_conversion(
                iris_uns,
                self.coordinate_units_requested,
                None,
                self.detected_coordinate_unit,
                obs_df=self._raw,
            )
            conv_mpp = uns_mpp

        bmap = (
            raw_attrs.get("block_pixel_size_um")
            if isinstance(raw_attrs.get("block_pixel_size_um"), Mapping)
            else None
        )
        can_convert = (conv_mpp is not None and conv_mpp > 0.0) or (
            allow_row_mpp_without_scalar
            and _has_multiblock_pixel_metadata(self._raw, raw_attrs)
        )
        if not can_convert:
            return pos_x, pos_y, False

        prefer_row = self.microns_per_pixel is None or _has_multiblock_pixel_metadata(
            self._raw, raw_attrs
        )
        conv_x, conv_y, did_conv = _convert_um_coords_to_px(
            self._raw,
            pos_x,
            pos_y,
            conv_mpp,
            block_pixel_size_um=bmap,
            prefer_row_metadata=prefer_row,
        )
        return conv_x, conv_y, did_conv

    def reconcile_coordinates(
        self,
        target_df: Optional[pd.DataFrame] = None,
        *,
        coordinate_units: str = "auto",
        microns_per_pixel: Optional[float] = None,
        allow_row_mpp_without_scalar: bool = False,
    ) -> Tuple[pd.DataFrame, bool]:
        """Re-normalize ``Pos_X, Pos_Y`` from raw table columns for updated units/scale."""
        self.coordinate_units_requested = _normalize_adapter_coord_unit(coordinate_units)
        eff_mpp: Optional[float] = None
        if microns_per_pixel is not None:
            try:
                mpp_val = float(microns_per_pixel)
                if np.isfinite(mpp_val) and mpp_val > 0.0:
                    eff_mpp = mpp_val
            except (TypeError, ValueError):
                eff_mpp = None
        self.microns_per_pixel = eff_mpp
        self._refresh_coordinate_column_detection()

        new_x, new_y, did_conv = self._resolve_coordinates_arrays(
            allow_row_mpp_without_scalar=allow_row_mpp_without_scalar,
            use_adata_uns_fallback=False,
        )
        self.coordinates_converted_from_um = did_conv

        ref_df = (
            target_df
            if (target_df is not None and len(target_df) == len(self._raw))
            else self.normalised
        )
        old_x = pd.to_numeric(ref_df["Pos_X"], errors="coerce").to_numpy(dtype=np.float64)
        old_y = pd.to_numeric(ref_df["Pos_Y"], errors="coerce").to_numpy(dtype=np.float64)
        coords_changed = not (
            len(old_x) == len(new_x)
            and np.allclose(old_x, new_x, rtol=1e-9, atol=1e-9, equal_nan=True)
            and np.allclose(old_y, new_y, rtol=1e-9, atol=1e-9, equal_nan=True)
        )

        eff_attr_unit = (
            "px"
            if (did_conv or self.effective_coordinate_unit == "px")
            else "um"
        )
        for df_upd in (self.normalised, target_df):
            if df_upd is None or len(df_upd) != len(self._raw):
                continue
            df_upd["Pos_X"] = new_x
            df_upd["Pos_Y"] = new_y
            df_upd.attrs["coordinate_units"] = eff_attr_unit
            df_upd.attrs["coordinates_converted_from_um"] = bool(did_conv)
            df_upd.attrs["detected_coordinate_unit"] = self.detected_coordinate_unit

        return (target_df if target_df is not None else self.normalised), coords_changed

    # Normalisation

    def _build_normalised(self) -> pd.DataFrame:
        """Construct the IRIS internal DataFrame while preserving all original columns."""
        out = self._raw.copy(deep=False)
        out.attrs = dict(getattr(self._raw, "attrs", {}) or {})

        # Sample identifier
        if self.sample_col_original:
            out["Image"] = _clean_sample_series(self._raw[self.sample_col_original])
        elif "Image" not in out.columns and len(self._raw.columns) > 0:
            first_col = self._raw.columns[0]
            if self._adata is None and _looks_like_sample_fallback_col(
                first_col, self._raw[first_col]
            ):
                out["Image"] = _clean_sample_series(self._raw[first_col])
            else:
                out["Image"] = "Sample_1"

        if "Image" in out.columns and "core_id" not in out.columns:
            out["core_id"] = normalize_tma_core_id(out["Image"])

        # Cell ID (preserve valid 0-based IDs; synthesize collision-free IDs when missing or non-finite)
        sample_ser = out["Image"] if "Image" in out.columns else None
        if self._id_col:
            raw_ids = pd.to_numeric(self._raw[self._id_col], errors="coerce").round()
            out["ObjectNumber"] = _resolve_canonical_cell_ids(
                raw_ids, sample_ser, len(out)
            )
        else:
            out["ObjectNumber"] = _resolve_canonical_cell_ids(
                None, sample_ser, len(out)
            )

        # Coordinates (normalized into canonical 0-based image pixels when possible)
        pos_x, pos_y, did_conv = self._resolve_coordinates_arrays()
        self.coordinates_converted_from_um = did_conv

        out["Pos_X"] = pos_x
        out["Pos_Y"] = pos_y
        if self.coordinates_converted_from_um:
            out.attrs["coordinate_units"] = "px"
            out.attrs["coordinates_converted_from_um"] = True
        elif self.effective_coordinate_unit == "um":
            out.attrs["coordinate_units"] = "um"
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
        base_attrs = dict(getattr(self.normalised, "attrs", {}) or {})
        out_map: Dict[str, pd.DataFrame] = {}
        for name, grp in self.normalised.groupby("Image"):
            sub = grp.reset_index(drop=True)
            sub.attrs = dict(base_attrs)
            out_map[name] = sub
        return out_map

    def core_ids(self) -> pd.Series:
        """Return normalized TMA core identifiers (stripping ``_ALL_NM``/image suffixes) for clinical joins."""
        if "core_id" in self.normalised.columns:
            return self.normalised["core_id"].copy(deep=False)
        if "Image" in self.normalised.columns:
            return normalize_tma_core_id(self.normalised["Image"])
        return pd.Series(dtype=object)

    def _build_cell_index(self) -> pd.Index:
        """Return unique ``ObjectNumber`` index or ``(Image, ObjectNumber)`` MultiIndex for multi-sample cohorts."""
        ids = self.normalised["ObjectNumber"].to_numpy()
        if "Image" in self.normalised.columns:
            imgs = self.normalised["Image"]
            if imgs.nunique(dropna=False) > 1 or self.normalised["ObjectNumber"].duplicated().any():
                return pd.MultiIndex.from_arrays(
                    [imgs.to_numpy(), ids],
                    names=["Image", "ObjectNumber"],
                )
        return pd.Index(ids, name="ObjectNumber")

    def intensity_matrix(self, stat: Optional[str] = None) -> pd.DataFrame:
        """Extract a ``cells x markers`` float32 intensity matrix indexed by cell identity."""
        s = stat or self._intensity_stat
        suffix = f"_{s}"
        cols = [
            c
            for c in self.normalised.columns
            if str(c).endswith(suffix)
            and not _is_technical_channel_col(
                str(c), include_counterstains=self.exclude_counterstains
            )
            and not any(tok in str(c).lower() for tok in ("_nuc_", "_cyto_", "_mem_"))
        ]

        if cols:
            marker_names = [str(c)[:-len(suffix)] for c in cols]
            mat = self.normalised[cols].copy(deep=False)
            mat.columns = marker_names
        else:
            pairs = [
                (str(m), col)
                for m in self.markers
                if (col := resolve_marker_column(self.normalised, str(m), preferred_stat=s))
                is not None
            ]
            mat = self.normalised[[col for _, col in pairs]].copy(deep=False)
            mat.columns = [name for name, _ in pairs]

        mat = mat.astype(np.float32, copy=False)
        mat.index = self._build_cell_index()
        return mat

    def cell_type_labels(self) -> Optional[pd.Series]:
        """Return the ``cell_type`` series indexed by cell identity, or None."""
        if "cell_type" in self.normalised.columns:
            ser = self.normalised["cell_type"].copy(deep=False)
            ser.index = self._build_cell_index()
            return ser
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

        base_attrs = dict(getattr(self.normalised, "attrs", {}) or {})
        df = self.normalised
        if sample_name:
            df = df[df["Image"] == sample_name].reset_index(drop=True)
            df.attrs = dict(base_attrs)

        suffix = f"_{self._intensity_stat}"
        marker_cols = [
            c
            for c in df.columns
            if str(c).endswith(suffix)
            and not _is_technical_channel_col(
                str(c), include_counterstains=self.exclude_counterstains
            )
            and not any(tok in str(c).lower() for tok in ("_nuc_", "_cyto_", "_mem_"))
        ]
        if marker_cols:
            marker_names = [str(c)[:-len(suffix)] for c in marker_cols]
        else:
            marker_names = [
                str(m)
                for m in self.markers
                if resolve_marker_column(df, str(m), preferred_stat=self._intensity_stat)
                is not None
            ]

        extra_iris: Dict[str, Any] = {}
        for k in (
            "coordinate_units",
            "scale_calibrated",
            "scale_factor",
            "coordinates_converted_from_um",
            "block_pixel_size_um",
        ):
            if k in base_attrs:
                extra_iris[k] = base_attrs[k]
        uns_arg = {"iris": extra_iris} if extra_iris else None
        return dataframe_to_anndata(df, markers=marker_names, modality="protein", uns=uns_arg)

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
        exclude_counterstains: bool = False,
        exclude_technical: Optional[bool] = None,
    ) -> "IrisDataAdapter":
        """Initialize an ``IrisDataAdapter`` from an ``AnnData`` without full sparse densification."""
        if not is_anndata(adata):
            raise TypeError(f"Expected anndata.AnnData, got {type(adata).__name__}")
        norm_unit = _normalize_adapter_coord_unit(coordinate_units)
        effective_max = None if markers is not None else max_dense_markers
        iris_uns_in = getattr(adata, "uns", {}).get("iris")
        pre_conv = (
            bool(iris_uns_in.get("coordinates_converted_from_um", False))
            if isinstance(iris_uns_in, Mapping)
            else False
        )
        df = anndata_to_dataframe(
            adata,
            include_markers=True,
            markers=markers,
            max_dense_markers=effective_max,
            layer=layer,
            coordinate_units=norm_unit if pre_conv else "px",
            microns_per_pixel=microns_per_pixel if pre_conv else None,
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
            exclude_counterstains=exclude_counterstains,
            exclude_technical=exclude_technical,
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
        if path.suffix.lower() == ".h5ad":
            adata = read_spatial_anndata(path, coordinate_units="px")
            return cls.from_anndata(adata, **kwargs)
        df = _read_tabular_file(path, sheet_name=sheet_name)
        return cls(df, **kwargs)

    @classmethod
    def from_files(
        cls,
        paths: Union[Sequence[Union[str, Path]], Mapping[str, Union[str, Path]]],
        *,
        block_ids: Optional[Sequence[str]] = None,
        block_pixel_size_um: Optional[Mapping[str, float]] = None,
        sheet_name: Union[int, str] = 0,
        **kwargs: Any,
    ) -> "IrisDataAdapter":
        """Load and unify multiple cohort tables with block tagging and optional per-block ``µm`` calibration."""
        if isinstance(paths, (str, Path)):
            raw_paths: List[Path] = [Path(paths)]
            explicit_bids: Optional[List[str]] = (
                [str(b).strip() for b in block_ids] if block_ids is not None else None
            )
        elif isinstance(paths, Mapping):
            raw_paths = [Path(p) for p in paths.values()]
            if block_ids is not None:
                explicit_bids = [str(b).strip() for b in block_ids]
            else:
                explicit_bids = [str(k).strip() for k in paths.keys()]
        else:
            raw_paths = [Path(p) for p in paths]
            explicit_bids = (
                [str(b).strip() for b in block_ids] if block_ids is not None else None
            )

        if not raw_paths:
            raise ValueError("paths must contain at least one cohort file path.")
        if explicit_bids is not None:
            if len(explicit_bids) != len(raw_paths):
                raise ValueError(
                    f"block_ids length ({len(explicit_bids)}) must match paths length ({len(raw_paths)})."
                )
            resolved_bids = explicit_bids
        else:
            inferred = [_infer_block_id_from_path(p, i) for i, p in enumerate(raw_paths)]
            if len(set(inferred)) < len(inferred):
                counts: Dict[str, int] = {}
                resolved_bids = []
                for bid in inferred:
                    cnt = counts.get(bid, 0) + 1
                    counts[bid] = cnt
                    resolved_bids.append(bid if cnt == 1 else f"{bid}_{cnt}")
            else:
                resolved_bids = inferred

        sample_col_override = kwargs.get("sample_col")
        frames: List[pd.DataFrame] = []
        for bid, file_path in zip(resolved_bids, raw_paths):
            part = _read_tabular_file(file_path, sheet_name=sheet_name).copy()
            n_part = len(part)
            part["block_id"] = bid
            part["source_row_idx"] = np.arange(n_part, dtype=np.int64)

            s_col = (
                sample_col_override
                if (sample_col_override and sample_col_override in part.columns)
                else find_sample_column(part)
            )
            if s_col is not None:
                if "core_id" not in part.columns:
                    part["core_id"] = normalize_tma_core_id(part[s_col])
            elif "Image" not in part.columns:
                part["Image"] = bid
                if "core_id" not in part.columns:
                    part["core_id"] = normalize_tma_core_id(part["Image"])

            if block_pixel_size_um is not None:
                mpp = _lookup_block_pixel_size(bid, block_pixel_size_um)
                x_col, y_col, det_u = detect_coordinate_columns_and_unit(part)
                if x_col is None or y_col is None:
                    lower_cols = {
                        str(c).strip().lower().replace("\u03bc", "\u00b5"): str(c)
                        for c in part.columns
                    }
                    if x_col is None:
                        x_col = next(
                            (lower_cols[a] for a in _COORD_X_PRIORITY if a in lower_cols),
                            None,
                        )
                    if y_col is None:
                        y_col = next(
                            (lower_cols[a] for a in _COORD_Y_PRIORITY if a in lower_cols),
                            None,
                        )
                if x_col is None or y_col is None:
                    raise ValueError(
                        f"Could not auto-detect X/Y coordinate columns in {file_path}."
                    )

                had_cal_scale = False
                if "pixel_size_um" in part.columns:
                    ex_mpp = pd.to_numeric(part["pixel_size_um"], errors="coerce")
                    had_cal_scale = bool((np.isfinite(ex_mpp) & (ex_mpp > 0.0)).any())
                had_area_um2 = any(str(c).strip().lower() == "area_um2" for c in part.columns)

                x_vals = pd.to_numeric(part[x_col], errors="coerce").to_numpy(dtype=np.float64)
                y_vals = pd.to_numeric(part[y_col], errors="coerce").to_numpy(dtype=np.float64)
                is_already_um = det_u == "um" or _is_um_coordinate_column(x_col, _X_UM_SET)
                if is_already_um:
                    x_um, y_um = x_vals, y_vals
                    x_px, y_px = x_vals / mpp, y_vals / mpp
                else:
                    x_px, y_px = x_vals, y_vals
                    x_um, y_um = x_vals * mpp, y_vals * mpp

                part["voron_x_px"] = x_px
                part["voron_y_px"] = y_px
                part["pixel_size_um"] = float(mpp)
                part["Centroid X \u00b5m"] = x_um
                part["Centroid Y \u00b5m"] = y_um
                part["Pos_X"] = x_um
                part["Pos_Y"] = y_um
                if x_col not in ("voron_x_px", "Centroid X \u00b5m", "Pos_X"):
                    part[x_col] = x_um
                if y_col not in ("voron_y_px", "Centroid Y \u00b5m", "Pos_Y"):
                    part[y_col] = y_um

                area_col = next(
                    (c for c in part.columns if str(c).strip().lower() == "area"),
                    None,
                )
                if area_col is not None:
                    area_vals = pd.to_numeric(part[area_col], errors="coerce").to_numpy(
                        dtype=np.float64
                    )
                    if is_already_um or had_cal_scale or had_area_um2:
                        area_um2 = (
                            pd.to_numeric(part["area_um2"], errors="coerce").to_numpy(
                                dtype=np.float64
                            )
                            if had_area_um2 and "area_um2" in part.columns
                            else area_vals
                        )
                        area_px2 = (
                            pd.to_numeric(part["area_px2"], errors="coerce").to_numpy(
                                dtype=np.float64
                            )
                            if "area_px2" in part.columns
                            else area_um2 / (mpp * mpp)
                        )
                    else:
                        area_px2 = area_vals
                        area_um2 = area_vals * (mpp * mpp)
                    part["area_px2"] = area_px2
                    part["area_um2"] = area_um2
                    part[area_col] = area_um2

            frames.append(part)

        combined_df = pd.concat(frames, ignore_index=True)
        if block_pixel_size_um is not None:
            combined_df.attrs["coordinate_units"] = "um"
            combined_df.attrs["detected_coordinate_unit"] = "um"
            combined_df.attrs["scale_calibrated"] = True
            combined_df.attrs["scale_factor"] = 1.0
            combined_df.attrs["block_pixel_size_um"] = {
                str(k): float(v) for k, v in block_pixel_size_um.items()
            }
        return cls(combined_df, **kwargs)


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
        self.df = df.copy(deep=False)
        self.target_col = target_col if target_col in df.columns else self._fallback_col(df)
        self._max_id_bound: Optional[int] = (
            int(max_id_bound) if max_id_bound is not None else None
        )
        self._id_offset: int = 0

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
        """Resolve ``ObjectNumber`` in O(N_cells) via bound validation, 0-based handling, and 3x3 miss lookup."""
        df = self.df.copy(deep=False)
        h, w = self.mask.shape[-2], self.mask.shape[-1]

        has_id_col = "ObjectNumber" in df.columns
        if has_id_col:
            raw_id_num = pd.to_numeric(df["ObjectNumber"], errors="coerce").replace(
                [np.inf, -np.inf], np.nan
            )
            id_notna_mask = raw_id_num.notna().to_numpy()
            existing_arr = np.where(
                id_notna_mask,
                np.round(raw_id_num.fillna(-1).to_numpy(dtype=np.float64)),
                -1,
            ).astype(np.int64)
        else:
            id_notna_mask = np.zeros(len(df), dtype=bool)
            existing_arr = np.full(len(df), -1, dtype=np.int64)

        valid_nonneg_mask = id_notna_mask & (existing_arr >= 0)
        has_valid_obj = bool(valid_nonneg_mask.any())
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

        self._id_offset = 0
        trust_existing = False
        if has_valid_obj and self.mask.size > 0:
            valid_vals = existing_arr[valid_nonneg_mask]
            max_id_bound = self._get_max_id_bound()
            if max_id_bound > 0:
                has_zero = bool((valid_vals == 0).any())
                if has_zero and int(np.max(valid_vals)) + 1 <= max_id_bound:
                    direct_paired = (
                        (existing_arr > 0) & (lookup_ids > 0)
                        if lookup_ids is not None
                        else None
                    )
                    offset_paired = (
                        valid_nonneg_mask & (lookup_ids > 0)
                        if lookup_ids is not None
                        else None
                    )
                    direct_agree = (
                        float((existing_arr[direct_paired] == lookup_ids[direct_paired]).mean())
                        if (direct_paired is not None and direct_paired.any())
                        else -1.0
                    )
                    offset_agree = (
                        float(
                            ((existing_arr[offset_paired] + 1) == lookup_ids[offset_paired]).mean()
                        )
                        if (offset_paired is not None and offset_paired.any())
                        else -1.0
                    )
                    if offset_agree >= 0.5 and offset_agree > direct_agree:
                        self._id_offset = 1
                        trust_existing = True
                    elif lookup_ids is None and int(np.min(valid_vals)) == 0:
                        self._id_offset = 1
                        trust_existing = True

                if self._id_offset == 0:
                    pos_vals = valid_vals[valid_vals > 0]
                    if pos_vals.size > 0:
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
        elif has_valid_obj:
            trust_existing = True

        if lookup_ids is not None:
            if has_valid_obj and trust_existing:
                if self._id_offset > 0:
                    fallback_ids = np.where(
                        lookup_ids > 0, lookup_ids - self._id_offset, 0
                    )
                else:
                    fallback_ids = lookup_ids
                df["ObjectNumber"] = np.where(
                    valid_nonneg_mask, existing_arr, fallback_ids
                )
            elif has_valid_obj:
                df["ObjectNumber"] = np.where(
                    lookup_ids > 0,
                    lookup_ids,
                    np.where(valid_nonneg_mask, existing_arr, 0),
                )
            else:
                df["ObjectNumber"] = lookup_ids
        elif not has_id_col:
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

        # Distinguish missing NaNs from explicit 0-based IDs using pd.notna();
        # apply self._id_offset when 0-based IDs align to a 1-based segmentation mask.
        obj_num = pd.to_numeric(self.df["ObjectNumber"], errors="coerce").replace(
            [np.inf, -np.inf], np.nan
        )
        valid_mask = obj_num.notna() & (obj_num >= 0)
        valid_df = self.df.loc[valid_mask].copy(deep=False)
        if len(valid_df) > 0:
            mapped_ids = (
                np.round(obj_num.loc[valid_df.index].to_numpy(dtype=np.float64)).astype(
                    np.int64
                )
                + int(self._id_offset)
            )
            valid_df["_resolved_mask_id"] = mapped_ids
            valid_df = valid_df[valid_df["_resolved_mask_id"] > 0]
        else:
            valid_df["_resolved_mask_id"] = pd.Series(dtype=np.int64)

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
                        "_resolved_mask_id",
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
                target_ids = type_rows["_resolved_mask_id"].astype(np.int64).unique()
                target_ids = target_ids[target_ids > 0]
                if len(target_ids) == 0:
                    binary = np.zeros((h, w), dtype=np.uint8)
                else:
                    binary = np.isin(self.mask, target_ids).astype(np.uint8)
                result[cell_type] = (binary, palette[cell_type])

        return result
