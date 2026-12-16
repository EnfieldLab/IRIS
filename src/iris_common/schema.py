"""IRIS canonical single-cell DataFrame schema and column resolution.

- Canonical columns: ``Image`` (sample), ``ObjectNumber`` (1-indexed ID), ``Pos_X``, ``Pos_Y``, ``cell_type``
- ``find_sample_column``: case-insensitive lookup across sample/FOV/TMA core column aliases
- ``resolve_marker_column``: match marker names across exact, preferred-stat, and fallback intensity suffixes
- ``ensure_canonical_dataframe``: populate canonical columns from aliases without mutating existing data
"""
from __future__ import annotations

import os
import re
import sys
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

COL_SAMPLE: str = "Image"
COL_CELL_ID: str = "ObjectNumber"
COL_X: str = "Pos_X"
COL_Y: str = "Pos_Y"
COL_CELL_TYPE: str = "cell_type"

CANONICAL_CELLTYPE_PALETTE: Tuple[str, ...] = (
    "#4477EE",
    "#44AA44",
    "#EE4444",
    "#FFAA22",
    "#AA44EE",
    "#22AACC",
    "#FF6688",
    "#88CC44",
    "#AA8822",
    "#44CCAA",
    "#CC4488",
    "#6688FF",
    "#FFCC44",
    "#44DDFF",
    "#FF8844",
)

INTENSITY_STAT_PRIORITY: Tuple[str, ...] = ("mean", "median", "sum", "max", "min", "std")

SAMPLE_COLUMN_CANDIDATES: Tuple[str, ...] = (
    "Image",
    "Sample",
    "sample_id",
    "Sample_ID",
    "Sample_Name",
    "sample_name",
    "Core",
    "core",
    "TMA_Core",
    "tma_core",
    "TMA core",
    "tma core",
    "sample",
    "image",
    "filename",
    "file",
    "slide",
    "FOV",
    "fov",
    "region",
    "roi",
    "library_id",
)

SAMPLE_COL_ALIASES: Tuple[str, ...] = SAMPLE_COLUMN_CANDIDATES

SAMPLE_ALIASES: Tuple[str, ...] = SAMPLE_COLUMN_CANDIDATES + (
    "core_id",
    "block_id",
    "raw_file",
    "unique_region",
    "tile_name",
)

DONOR_ALIASES: Tuple[str, ...] = (
    "replicate",
    "replicate_id",
    "biological_replicate",
    "study_id",
    "path_case_no",
    "donor",
    "donor_id",
    "patient",
    "patient_id",
    "subject_id",
    "subject",
    "case",
    "case_id",
)

CELL_ID_ALIASES: Tuple[str, ...] = (
    "ObjectNumber",
    "object_number",
    "objectnumber",
    "Cell_ID",
    "cell_id",
    "label_id",
    "label",
    "id",
)

_X_COORD_PX_ALIASES: Tuple[str, ...] = (
    "Pos_X",
    "pos_x",
    "voron_x",
    "Centroid_X",
    "centroid_x",
    "x_centroid",
    "center_x",
    "centroid-1",
    "X_centroid",
    "X",
    "x",
)

_Y_COORD_PX_ALIASES: Tuple[str, ...] = (
    "Pos_Y",
    "pos_y",
    "voron_y",
    "Centroid_Y",
    "centroid_y",
    "y_centroid",
    "center_y",
    "centroid-0",
    "Y_centroid",
    "Y",
    "y",
)

X_COORD_UM_ALIASES: Tuple[str, ...] = (
    "centroid x \u00b5m",
    "centroid x um",
    "x (\u00b5m)",
    "x (um)",
    "x_um",
    "x_\u00b5m",
    "pos_x_um",
    "x_micron",
    "x_microns",
    "centroid_x_um",
)

Y_COORD_UM_ALIASES: Tuple[str, ...] = (
    "centroid y \u00b5m",
    "centroid y um",
    "y (\u00b5m)",
    "y (um)",
    "y_um",
    "y_\u00b5m",
    "pos_y_um",
    "y_micron",
    "y_microns",
    "centroid_y_um",
)

X_COORD_ALIASES: Tuple[str, ...] = _X_COORD_PX_ALIASES + X_COORD_UM_ALIASES

Y_COORD_ALIASES: Tuple[str, ...] = _Y_COORD_PX_ALIASES + Y_COORD_UM_ALIASES

CELL_TYPE_ALIASES: Tuple[str, ...] = (
    "cell_type",
    "CellType",
    "celltype",
    "Verified_CellType",
    "verified_celltype",
    "Phenotype",
    "phenotype",
    "manual_label",
    "class",
    "label",
)

_PRE_GROUP_CELL_TYPE_ALIASES: Tuple[str, ...] = (
    "cell_type",
    "CellType",
    "celltype",
    "Verified_CellType",
    "verified_celltype",
    "Phenotype",
    "phenotype",
)
_POST_GROUP_CELL_TYPE_ALIASES: Tuple[str, ...] = (
    "manual_label",
    "class",
    "label",
)


_CLUSTER_CELLTYPE_FALLBACKS: Tuple[str, ...] = (
    "leiden",
    "louvain",
    "cluster",
    "clusters",
    "seurat_clusters",
)


def _is_anndata_obj(obj: Any) -> bool:
    """Return True when *obj* is an ``AnnData`` instance without eager imports."""
    if obj is None or isinstance(obj, pd.DataFrame):
        return False
    anndata_mod = sys.modules.get("anndata")
    if anndata_mod is not None:
        ad_cls = getattr(anndata_mod, "AnnData", None)
        if ad_cls is not None and isinstance(obj, ad_cls):
            return True
    cls = type(obj)
    return cls.__name__ == "AnnData" and cls.__module__.startswith("anndata")


def find_sample_column(df_or_adata: Optional[Any]) -> Optional[str]:
    """Identify the column representing sample, FOV, or TMA core identity."""
    if df_or_adata is None:
        return None
    if _is_anndata_obj(df_or_adata):
        return find_sample_column(df_or_adata.obs)
    if len(df_or_adata.columns) == 0:
        return None

    cols = list(df_or_adata.columns)
    for candidate in SAMPLE_COLUMN_CANDIDATES:
        if candidate in cols:
            return candidate

    lower_map = {str(c).strip().lower(): str(c) for c in cols}
    for candidate in SAMPLE_COLUMN_CANDIDATES:
        key = candidate.lower()
        if key in lower_map:
            return lower_map[key]
    return None


_QUPATH_COMPARTMENT_RE = re.compile(
    r"^(?P<comp>Cell|Cytoplasm|Nucleus|Membrane):\s*(?P<marker>.+?)\s+(?P<stat>mean|median|max|min|std\.?(?:\s*dev\.?)?)$",
    re.IGNORECASE,
)
_QUPATH_COMP_PRIORITY: Dict[str, int] = {
    "cell": 0,
    "cytoplasm": 1,
    "nucleus": 2,
    "membrane": 3,
}


def _resolve_marker_in_names(
    cols: Sequence[str],
    marker: str,
    preferred_stat: str = "mean",
    *,
    allow_stat_fallback: bool = True,
) -> Optional[str]:
    """Match *marker* against *cols* across exact, stat-suffixed, flat compartment, and QuPath names."""
    if not marker or not cols:
        return None

    col_set = set(cols)
    if marker in col_set:
        return marker

    pref_col = f"{marker}_{preferred_stat}"
    if pref_col in col_set:
        return pref_col

    lower_map: Dict[str, str] = {}
    for c in cols:
        c_low = c.strip().lower()
        if c_low not in lower_map:
            lower_map[c_low] = c

    marker_clean = marker.strip()
    marker_lower = marker_clean.lower()
    if marker_lower in lower_map:
        return lower_map[marker_lower]

    pref_s = preferred_stat.strip().lower()
    pref_lower = f"{marker_lower}_{pref_s}"
    if pref_lower in lower_map:
        return lower_map[pref_lower]

    if not allow_stat_fallback:
        return None

    for stat in INTENSITY_STAT_PRIORITY:
        cand = f"{marker}_{stat}"
        if cand in col_set:
            return cand
        cand_lower = f"{marker_lower}_{stat}"
        if cand_lower in lower_map:
            return lower_map[cand_lower]

    target_lowers = {marker_lower}
    for stat in INTENSITY_STAT_PRIORITY:
        suffix = f"_{stat}"
        if marker_lower.endswith(suffix):
            base = marker[: len(marker) - len(suffix)]
            if base in col_set:
                return base
            base_lower = base.strip().lower()
            if base_lower in lower_map:
                return lower_map[base_lower]
            if base_lower:
                target_lowers.add(base_lower)

    for comp_suffix in ("_nuc_mean", "_mem_mean", "_cyto_mean"):
        cand = f"{marker_clean}{comp_suffix}"
        if cand in col_set:
            return cand
        cand_lower = f"{marker_lower}{comp_suffix}"
        if cand_lower in lower_map:
            return lower_map[cand_lower]

    if pref_s.startswith("std"):
        pref_s = "std"
    qupath_stats = ("mean", "median", "max", "min", "std")
    stat_order = (
        [pref_s] + [s for s in qupath_stats if s != pref_s]
        if pref_s in qupath_stats
        else list(qupath_stats)
    )
    stat_rank_map = {s: idx for idx, s in enumerate(stat_order)}

    best_col: Optional[str] = None
    best_key: Optional[Tuple[int, int, int, int]] = None
    for idx, col in enumerate(cols):
        m = _QUPATH_COMPARTMENT_RE.match(col.strip())
        if m is None:
            continue
        m_marker = m.group("marker").strip()
        if m_marker.lower() not in target_lowers:
            continue
        raw_stat = m.group("stat").strip().lower()
        norm_stat = "std" if raw_stat.startswith("std") else raw_stat
        comp_rank = _QUPATH_COMP_PRIORITY.get(m.group("comp").strip().lower(), 99)
        stat_rank = stat_rank_map.get(norm_stat, 99)
        case_rank = 0 if m_marker == marker_clean else 1
        cand_key = (stat_rank, comp_rank, case_rank, idx)
        if best_key is None or cand_key < best_key:
            best_key = cand_key
            best_col = col

    if best_col is not None:
        return best_col

    raw_pref = f"raw::{marker_clean}"
    if raw_pref in col_set:
        return raw_pref
    raw_pref_low = f"raw::{marker_lower}"
    if raw_pref_low in lower_map:
        return lower_map[raw_pref_low]
    return None


def resolve_marker_column(
    df_or_adata: Optional[Any],
    marker: str,
    preferred_stat: str = "mean",
    *,
    allow_stat_fallback: bool = True,
) -> Optional[str]:
    """Resolve *marker* to its matching intensity column or ``var_names`` entry."""
    if df_or_adata is None or not marker:
        return None
    if _is_anndata_obj(df_or_adata):
        var_cols = [str(v) for v in df_or_adata.var_names]
        hit = _resolve_marker_in_names(
            var_cols,
            marker,
            preferred_stat=preferred_stat,
            allow_stat_fallback=allow_stat_fallback,
        )
        if hit is not None:
            return hit
        if hasattr(df_or_adata, "obs") and df_or_adata.obs is not None:
            obs_cols = [str(c) for c in df_or_adata.obs.columns]
            return _resolve_marker_in_names(
                obs_cols,
                marker,
                preferred_stat=preferred_stat,
                allow_stat_fallback=allow_stat_fallback,
            )
        return None

    if len(df_or_adata.columns) == 0:
        return None
    return _resolve_marker_in_names(
        [str(c) for c in df_or_adata.columns],
        marker,
        preferred_stat=preferred_stat,
        allow_stat_fallback=allow_stat_fallback,
    )


_SAMPLE_ID_EXT_RE = re.compile(r"(?:_image|_mask)?(?:\.ome)?\.tiff?$", re.IGNORECASE)
_SAMPLE_ID_ROLE_RE = re.compile(r"(?:_image|_mask)$", re.IGNORECASE)
_TMA_CORE_SUFFIX_RE = re.compile(
    r"(?:_(?:all_nm|image|mask)|(?:\.ome)?\.tiff?)+$",
    re.IGNORECASE,
)


def normalize_sample_id(val: Any) -> str:
    """Normalize a sample identifier by stripping image/mask/TIFF suffixes."""
    if val is None:
        return ""
    try:
        if pd.isna(val):
            return ""
    except (TypeError, ValueError):
        pass
    txt = str(val).strip()
    if not txt or txt.lower() in {"nan", "none", "<na>"}:
        return ""
    txt = _SAMPLE_ID_EXT_RE.sub("", txt)
    txt = _SAMPLE_ID_ROLE_RE.sub("", txt)
    return txt.strip()


def normalize_tma_core_id(value_or_series: Any) -> Any:
    """Strip trailing ``_ALL_NM``, ``_image``, ``_mask``, and OME/TIFF suffixes while preserving block prefixes."""
    if isinstance(value_or_series, pd.Series):
        cleaned = (
            value_or_series.astype(object)
            .where(value_or_series.notna(), "")
            .astype(str)
            .str.strip()
        )
        cleaned = cleaned.where(~cleaned.str.lower().isin({"", "nan", "none", "<na>"}), "")
        return cleaned.str.replace(_TMA_CORE_SUFFIX_RE, "", regex=True).str.strip()
    if isinstance(value_or_series, pd.Index):
        norm_ser = normalize_tma_core_id(pd.Series(value_or_series))
        return pd.Index(norm_ser.to_numpy(), name=value_or_series.name)
    if value_or_series is None:
        return ""
    if isinstance(value_or_series, os.PathLike):
        txt = os.path.basename(os.fspath(value_or_series)).strip()
    else:
        try:
            if pd.isna(value_or_series):
                return ""
        except (TypeError, ValueError):
            pass
        txt = str(value_or_series).strip()
    if not txt or txt.lower() in {"nan", "none", "<na>"}:
        return ""
    return _TMA_CORE_SUFFIX_RE.sub("", txt).strip()


def _normalize_coordinate_unit_arg(coordinate_units: str) -> str:
    """Validate and normalize coordinate unit selector into ``'auto'``, ``'px'``, or ``'um'``."""
    raw = str(coordinate_units or "auto").strip().lower().replace("\u03bc", "\u00b5")
    if raw in ("auto", ""):
        return "auto"
    if raw in ("px", "pixel", "pixels"):
        return "px"
    if raw in ("um", "\u00b5m", "micron", "microns", "micrometer", "micrometers"):
        return "um"
    raise ValueError(
        f"Unsupported coordinate_units {coordinate_units!r}. Expected 'auto', 'px', or 'um'."
    )


def _find_matching_column(
    df: pd.DataFrame,
    aliases: Tuple[str, ...],
    *,
    numeric_only: Optional[bool] = None,
) -> Optional[str]:
    """Find the first column matching *aliases* (exact, then case-insensitive)."""
    cols = list(df.columns)
    lower_map: Dict[str, str] = {}
    for c in cols:
        key = str(c).strip().lower().replace("\u03bc", "\u00b5")
        if key not in lower_map:
            lower_map[key] = str(c)

    for alias in aliases:
        matched: Optional[str] = None
        if alias in df.columns:
            matched = alias
        else:
            norm_alias = alias.lower().replace("\u03bc", "\u00b5")
            if norm_alias in lower_map:
                matched = lower_map[norm_alias]

        if matched is None:
            continue

        is_num = pd.api.types.is_numeric_dtype(df[matched]) and not pd.api.types.is_bool_dtype(
            df[matched]
        )
        if numeric_only is True and not is_num:
            continue
        if numeric_only is False and is_num:
            continue
        return matched
    return None


def _find_cell_type_column(
    df: pd.DataFrame,
    *,
    include_cluster_fallbacks: bool = True,
) -> Optional[str]:
    """Resolve canonical phenotype column, matching legacy ``GROUP`` case-sensitively only."""
    hit = _find_matching_column(df, _PRE_GROUP_CELL_TYPE_ALIASES, numeric_only=False)
    if hit is not None:
        return hit
    if "GROUP" in df.columns:
        ser = df["GROUP"]
        if not pd.api.types.is_numeric_dtype(ser) and not pd.api.types.is_bool_dtype(ser):
            return "GROUP"
    hit = _find_matching_column(df, _POST_GROUP_CELL_TYPE_ALIASES, numeric_only=False)
    if hit is not None:
        return hit
    if include_cluster_fallbacks:
        hit = _find_matching_column(df, _CLUSTER_CELLTYPE_FALLBACKS, numeric_only=False)
        if hit is None:
            hit = _find_matching_column(df, _CLUSTER_CELLTYPE_FALLBACKS, numeric_only=None)
        return hit
    return None


def detect_coordinate_columns_and_unit(
    df: pd.DataFrame,
) -> Tuple[Optional[str], Optional[str], str]:
    """Detect X/Y spatial coordinate columns and infer coordinate unit (``'px'`` or ``'um'``)."""
    if len(df.columns) == 0:
        return None, None, "px"

    x_px = _find_matching_column(df, _X_COORD_PX_ALIASES, numeric_only=True)
    y_px = _find_matching_column(df, _Y_COORD_PX_ALIASES, numeric_only=True)

    x_unit: Optional[str] = None
    y_unit: Optional[str] = None
    if x_px is not None:
        x_col: Optional[str] = x_px
        x_unit = "px"
    else:
        x_um = _find_matching_column(df, X_COORD_UM_ALIASES, numeric_only=True)
        x_col = x_um
        if x_um is not None:
            x_unit = "um"

    if y_px is not None:
        y_col: Optional[str] = y_px
        y_unit = "px"
    else:
        y_um = _find_matching_column(df, Y_COORD_UM_ALIASES, numeric_only=True)
        y_col = y_um
        if y_um is not None:
            y_unit = "um"

    is_um = (x_unit == "um" and y_unit in ("um", None)) or (
        y_unit == "um" and x_unit in ("um", None)
    )
    detected_unit = "um" if is_um else "px"
    return x_col, y_col, detected_unit


def resolve_data_scale_calibration(
    data: Any,
    scale_factor: Optional[float] = None,
    scale_calibrated: Optional[bool] = None,
) -> Tuple[float, bool, str]:
    """Resolve ``(scale_factor, scale_calibrated, coord_unit)`` from AnnData or DataFrame metadata and columns."""
    meta: Mapping[str, Any] = {}
    obs_df: Optional[pd.DataFrame] = None
    if _is_anndata_obj(data):
        uns_obj = getattr(data, "uns", None)
        if isinstance(uns_obj, Mapping):
            iris_meta = uns_obj.get("iris", {})
            if isinstance(iris_meta, Mapping):
                meta = iris_meta
        raw_obs = getattr(data, "obs", None)
        if isinstance(raw_obs, pd.DataFrame):
            obs_df = raw_obs
            if not meta:
                obs_attrs = getattr(raw_obs, "attrs", None)
                if isinstance(obs_attrs, Mapping):
                    meta = obs_attrs
    elif isinstance(data, pd.DataFrame):
        obs_df = data
        df_attrs = getattr(data, "attrs", None)
        if isinstance(df_attrs, Mapping):
            meta = df_attrs

    stored_sf: Optional[float] = None
    for key in ("scale_factor", "microns_per_pixel", "pixel_size_um"):
        raw_sf = meta.get(key)
        if raw_sf is not None and not isinstance(raw_sf, (bool, np.bool_)):
            try:
                val = float(raw_sf)
                if np.isfinite(val) and val > 0.0:
                    stored_sf = val
                    break
            except (TypeError, ValueError):
                pass

    raw_cal = meta.get("scale_calibrated")
    stored_cal: Optional[bool] = bool(raw_cal) if raw_cal is not None else None
    converted_from_um = bool(meta.get("coordinates_converted_from_um", False))

    stored_unit: Optional[str] = None
    raw_unit = meta.get("coordinate_units")
    if raw_unit is not None:
        try:
            norm_u = _normalize_coordinate_unit_arg(str(raw_unit))
            if norm_u in ("um", "px"):
                stored_unit = norm_u
        except ValueError:
            stored_unit = None

    coord_unit = "px"
    if converted_from_um or stored_unit == "px":
        coord_unit = "px"
    elif stored_unit == "um":
        coord_unit = "um"
    elif obs_df is not None and len(obs_df.columns) > 0:
        _, _, det_unit = detect_coordinate_columns_and_unit(obs_df)
        if det_unit == "um":
            coord_unit = "um"
        else:
            canon_drop = [
                c for c in obs_df.columns if str(c).strip().lower() in {"pos_x", "pos_y"}
            ]
            if canon_drop and len(canon_drop) < len(obs_df.columns):
                non_canon = obs_df.drop(columns=canon_drop)
                x_nc, _, nc_unit = detect_coordinate_columns_and_unit(non_canon)
                if nc_unit == "um":
                    if COL_X in obs_df.columns and x_nc is not None and len(obs_df) > 0:
                        px_arr = pd.to_numeric(obs_df[COL_X], errors="coerce").to_numpy(
                            dtype=np.float64, copy=False
                        )
                        um_arr = pd.to_numeric(obs_df[x_nc], errors="coerce").to_numpy(
                            dtype=np.float64, copy=False
                        )
                        valid = np.isfinite(px_arr) & np.isfinite(um_arr)
                        if not np.any(valid) or np.allclose(
                            px_arr[valid], um_arr[valid], rtol=1e-5, atol=1e-6
                        ):
                            coord_unit = "um"
                    else:
                        coord_unit = "um"

    arg_sf: Optional[float] = None
    if scale_factor is not None and not isinstance(scale_factor, (bool, np.bool_)):
        try:
            val = float(scale_factor)
            if np.isfinite(val) and val > 0.0:
                arg_sf = val
        except (TypeError, ValueError):
            arg_sf = None

    if scale_calibrated is not None:
        eff_sf = arg_sf if arg_sf is not None else (stored_sf if stored_sf is not None else 1.0)
        return (float(eff_sf), bool(scale_calibrated), coord_unit)
    if arg_sf is not None:
        is_cal = bool(arg_sf != 1.0 or bool(stored_cal) or coord_unit == "um")
        return (float(arg_sf), is_cal, coord_unit)
    if stored_cal is True:
        return (float(stored_sf) if stored_sf else 1.0, True, coord_unit)
    if coord_unit == "um":
        return (1.0, True, "um")
    return (1.0, False, "px")


def _resolve_canonical_cell_ids(
    raw_ids: Optional[pd.Series],
    sample_series: Optional[pd.Series],
    n_rows: int,
) -> np.ndarray:
    """Resolve finite 1-indexed int64 ObjectNumber values with collision-free per-sample fallback."""
    if n_rows == 0:
        return np.empty(0, dtype=np.int64)

    if raw_ids is None:
        arr = np.full(n_rows, np.nan, dtype=np.float64)
        valid_mask = np.zeros(n_rows, dtype=bool)
    else:
        num = pd.to_numeric(raw_ids, errors="coerce")
        arr = num.to_numpy(dtype=np.float64)
        valid_mask = np.isfinite(arr)

    if np.all(valid_mask):
        return arr.astype(np.int64)

    out_ids = np.empty(n_rows, dtype=np.int64)
    if sample_series is not None:
        groups: Dict[Tuple[bool, str], List[int]] = {}
        for pos, val in enumerate(sample_series.astype(object).tolist()):
            norm = normalize_sample_id(val)
            key = (bool(norm), norm)
            groups.setdefault(key, []).append(pos)
        idx_groups = [np.asarray(pos_list, dtype=np.int64) for pos_list in groups.values()]
    else:
        idx_groups = [np.arange(n_rows, dtype=np.int64)]

    for pos_idx in idx_groups:
        sub_valid = valid_mask[pos_idx]
        if np.all(sub_valid):
            out_ids[pos_idx] = arr[pos_idx].astype(np.int64)
            continue
        if np.any(sub_valid):
            valid_vals = arr[pos_idx[sub_valid]].astype(np.int64)
            out_ids[pos_idx[sub_valid]] = valid_vals
            start_id = max(0, int(np.max(valid_vals))) + 1
        else:
            start_id = 1
        miss_pos = pos_idx[~sub_valid]
        out_ids[miss_pos] = np.arange(start_id, start_id + miss_pos.size, dtype=np.int64)

    return out_ids


def ensure_canonical_dataframe(
    df_or_adata: Any,
    *,
    inplace: bool = False,
    default_sample: Optional[str] = None,
    clean_sample_names: bool = True,
    require_coordinates: bool = False,
    include_markers: bool = False,
    markers: Optional[Sequence[str]] = None,
    max_dense_markers: Optional[int] = None,
    coordinate_units: str = "auto",
    microns_per_pixel: Optional[float] = None,
) -> pd.DataFrame:
    """Populate canonical ``Image``, ``ObjectNumber``, ``Pos_X``, ``Pos_Y``, and ``cell_type`` columns.

    Accepts either a ``pd.DataFrame`` or an ``anndata.AnnData``. When given an
    ``AnnData`` with ``include_markers=False``, ``adata.X`` is never densified.
    When the effective coordinate unit is ``'um'`` and ``microns_per_pixel > 0``,
    ``Pos_X`` and ``Pos_Y`` are converted to canonical 0-based image pixels.
    """
    unit_req = _normalize_coordinate_unit_arg(coordinate_units)
    coords_handled_by_anndata = False
    if _is_anndata_obj(df_or_adata):
        from .anndata_io import anndata_to_dataframe

        out = anndata_to_dataframe(
            df_or_adata,
            include_markers=include_markers,
            markers=markers,
            max_dense_markers=max_dense_markers,
            coordinate_units=unit_req,
            microns_per_pixel=microns_per_pixel,
        )
        coords_handled_by_anndata = True
    else:
        out = df_or_adata if inplace else df_or_adata.copy(deep=False)

    # 1. Sample column ('Image')
    if COL_SAMPLE not in out.columns:
        sample_src = find_sample_column(out)
        if sample_src is not None:
            if clean_sample_names:
                cleaned_vals = [
                    norm if (norm := normalize_sample_id(v)) else np.nan
                    for v in out[sample_src].astype(object).tolist()
                ]
                out[COL_SAMPLE] = pd.Series(cleaned_vals, index=out.index, dtype=object)
            else:
                series = out[sample_src].astype("string").str.strip()
                out[COL_SAMPLE] = series.astype(object).where(out[sample_src].notna(), other=np.nan)
        elif default_sample is not None:
            out[COL_SAMPLE] = default_sample

    # 2. Cell ID column ('ObjectNumber')
    sample_col_series = out[COL_SAMPLE] if COL_SAMPLE in out.columns else None
    n_rows = len(out)
    if COL_CELL_ID in out.columns:
        if n_rows == 0:
            out[COL_CELL_ID] = pd.Series(dtype=np.int64)
        else:
            out[COL_CELL_ID] = _resolve_canonical_cell_ids(
                out[COL_CELL_ID], sample_col_series, n_rows
            )
    else:
        id_src = _find_matching_column(out, CELL_ID_ALIASES, numeric_only=True)
        raw_id_ser = out[id_src] if id_src is not None else None
        if n_rows == 0:
            out[COL_CELL_ID] = pd.Series(dtype=np.int64)
        else:
            out[COL_CELL_ID] = _resolve_canonical_cell_ids(
                raw_id_ser, sample_col_series, n_rows
            )

    # 3. Spatial coordinates ('Pos_X', 'Pos_Y')
    if not coords_handled_by_anndata:
        x_src, y_src, detected_unit = detect_coordinate_columns_and_unit(out)
        if COL_X not in out.columns and x_src is not None:
            out[COL_X] = pd.to_numeric(out[x_src], errors="coerce").astype(float)
        if COL_Y not in out.columns and y_src is not None:
            out[COL_Y] = pd.to_numeric(out[y_src], errors="coerce").astype(float)

        effective_unit = detected_unit if unit_req == "auto" else unit_req
        if (
            effective_unit == "um"
            and microns_per_pixel is not None
            and np.isfinite(microns_per_pixel)
            and float(microns_per_pixel) > 0.0
        ):
            mpp = float(microns_per_pixel)
            if COL_X in out.columns:
                out[COL_X] = pd.to_numeric(out[COL_X], errors="coerce").astype(float) / mpp
            if COL_Y in out.columns:
                out[COL_Y] = pd.to_numeric(out[COL_Y], errors="coerce").astype(float) / mpp

    if require_coordinates and (COL_X not in out.columns or COL_Y not in out.columns):
        raise ValueError(
            f"DataFrame missing canonical spatial coordinates ({COL_X!r}, {COL_Y!r})."
        )
    if require_coordinates and len(out) > 0:
        x_vals = pd.to_numeric(out[COL_X], errors="coerce").to_numpy(dtype=np.float64, copy=False)
        y_vals = pd.to_numeric(out[COL_Y], errors="coerce").to_numpy(dtype=np.float64, copy=False)
        if np.isinf(x_vals).any() or np.isinf(y_vals).any():
            raise ValueError(
                f"Spatial coordinates ({COL_X!r}, {COL_Y!r}) contain infinite values."
            )
        if not np.any(np.isfinite(x_vals) & np.isfinite(y_vals)):
            raise ValueError(
                f"Spatial coordinates ({COL_X!r}, {COL_Y!r}) contain no finite coordinate pairs."
            )

    # 4. Phenotype column ('cell_type')
    if COL_CELL_TYPE not in out.columns:
        ct_src = _find_cell_type_column(out, include_cluster_fallbacks=True)
        if ct_src is not None:
            raw_ct = out[ct_src]
            cleaned = raw_ct.astype("string").str.strip()
            out[COL_CELL_TYPE] = cleaned.astype(object).where(raw_ct.notna(), other=np.nan)

    return out


_SCHEMA_MORPH_LOWER: frozenset[str] = frozenset(
    {
        "area",
        "area_px2",
        "area_um2",
        "perimeter",
        "eccentricity",
        "solidity",
        "major_axis_length",
        "minor_axis_length",
        "orientation",
        "extent",
        "equivalent_diameter_area",
        "elongation",
        "circularity",
        "compactness",
        "roundness",
        "cellsize",
        "cell_size",
        "dilated_area",
        "annular_area",
        "sphericity",
        "nuclear_area",
        "cyto_area",
        "nc_area_ratio",
        "nucleus/cell area ratio",
    }
)

_SCHEMA_ALWAYS_TECH_LOWER: frozenset[str] = frozenset(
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
_SCHEMA_COUNTERSTAIN_LOWER: frozenset[str] = (
    frozenset({"dapi", "tritc", "cy5"}) | _SCHEMA_ALWAYS_TECH_LOWER
)

_SCHEMA_COORD_AND_ID_LOWER: frozenset[str] = (
    frozenset(s.lower().replace("\u03bc", "\u00b5") for s in X_COORD_ALIASES)
    | frozenset(s.lower().replace("\u03bc", "\u00b5") for s in Y_COORD_ALIASES)
    | frozenset(s.lower() for s in CELL_ID_ALIASES)
    | frozenset(
        {
            "voron_x_px",
            "voron_y_px",
            "pos_x_px",
            "pos_y_px",
            "x_cent",
            "y_cent",
            "z",
            "cell_uid",
            "global_id",
            "source_row_idx",
            "_source_row_idx",
            "_orig_object_number",
            "object id",
            "barcode",
            "cell_barcode",
            "spot_id",
            "bead_id",
            "obs_name",
            "obs_id",
            "uuid",
            "unnamed: 0",
            "index",
            "level_0",
        }
    )
)

_SCHEMA_KNOWN_PHENOTYPE_LOWER: frozenset[str] = (
    frozenset(s.lower() for s in CELL_TYPE_ALIASES)
    | frozenset(_CLUSTER_CELLTYPE_FALLBACKS)
    | frozenset(
        {
            "manual_gate",
            "cluster_phenotype",
            "final_phenotype",
            "gating_phenotype",
            "predicted_phenotype",
            "hitlensemble",
            "hitlensemble_openworld",
            "hitlensemble_prioronly",
            "hitl_ensemble_celltype",
            "hitl_final_phenotype",
            "hitl_candidate_label",
            "candidate_label",
            "candidate_label_before",
            "hc_label",
            "human_label",
            "maps",
            "maps_celltype",
            "stellar",
            "stellar_celltype",
            "astir",
            "astir_celltype",
            "nimbus",
            "nimbus_celltype",
            "cellsighter",
            "cellsighter_celltype",
            "cellular_neighborhood",
            "cellular_neighborhood_id",
            "spatial_context",
            "cell_type_a",
            "clustername",
            "cluster_id",
        }
    )
)

_SCHEMA_SAMPLE_LOWER: frozenset[str] = frozenset(s.lower() for s in SAMPLE_ALIASES)
_SCHEMA_DONOR_LOWER: frozenset[str] = frozenset(s.lower() for s in DONOR_ALIASES)
_SCHEMA_CONDITION_LOWER: frozenset[str] = frozenset(
    {
        "group",
        "condition",
        "sample_group",
        "cohort",
        "batch",
        "tissue",
        "histology_type",
        "treatment",
        "timepoint",
        "domain",
        "split",
        "eval_split",
    }
)

_SCHEMA_AUDIT_QC_LOWER: frozenset[str] = frozenset(
    {
        "annotated_region",
        "qc_class",
        "qc_flag",
        "qc_artifact_mask",
        "qc_artifact_reason",
        "hitl_model_agreement",
        "hitl_confidence",
        "hitl_confidence_level",
        "hitl_top2_candidates",
        "hitl_review_status",
        "hitl_triage_category",
        "hitl_triage_reason",
        "hitl_triage_flags",
        "hitlensemble_confidence",
        "is_high_confidence",
        "label_source",
        "sample_weight",
        "confidence",
        "confidence_level",
        "is_novel",
        "isnovel",
        "is_low_conf",
        "islowconf",
        "is_low_confidence",
        "triage_reason",
        "triage_flags",
        "triage_category",
        "top2_prob_margin",
        "prior_sim_margin",
        "top2_candidates",
        "max_marker_threshold_ratio",
        "max_conflict_score",
        "conflict_markers",
        "conflict_details",
        "review_status",
        "review_notes",
        "reviewed_round",
        "round_num",
        "event_idx",
        "adjudication_granularity",
        "action_mode",
        "cluster_size",
        "aleatoric_entropy",
        "epistemic_jsd",
        "spatiallda_entropy",
        "local_shannon_diversity",
        "local_cell_density",
        "pixel_size_um",
        "microns_per_pixel",
        "scale_factor",
        "is_control_core",
        "has_tiff_and_boundary",
        "method_name",
        "notes",
        "row",
        "col",
        "pointnum",
        "parent",
        "name",
        "openworld",
        "prioronly",
    }
)

_SCHEMA_NON_MARKER_LOWER: frozenset[str] = (
    _SCHEMA_MORPH_LOWER
    | _SCHEMA_COORD_AND_ID_LOWER
    | _SCHEMA_KNOWN_PHENOTYPE_LOWER
    | _SCHEMA_SAMPLE_LOWER
    | _SCHEMA_DONOR_LOWER
    | _SCHEMA_CONDITION_LOWER
    | _SCHEMA_AUDIT_QC_LOWER
)

_SCHEMA_NON_MARKER_PREFIXES: Tuple[str, ...] = (
    "_",
    "hitl_",
    "hitlensemble_",
    "qc_artifact_",
    "pred_",
    "prob_",
    "sim_",
    "ensemble_",
    "nimbus_",
    "triage_",
    "review_",
    "confidence_",
    "isnovel_",
    "is_novel_",
    "islowconf_",
    "is_low_conf_",
    "spatiallda_",
    "spatial_lda_",
    "unnamed:",
    "raw::",
    "prior_",
)

_SCHEMA_NON_MARKER_SUFFIXES: Tuple[str, ...] = (
    "_nuclear_fraction",
    "_nc_ratio",
    "_agreement",
    "_nimbus_positivity",
    "_confidence",
    "_confidencelevel",
    "_triagereason",
    "_triage_reason",
    "_isnovel",
    "_is_novel",
    "_islowconf",
    "_is_low_conf",
    "_is_low_confidence",
    "_prob",
    "_probability",
)

_SCHEMA_COMPARTMENT_STAT_RE = re.compile(
    r"^(?P<marker>.+?)_(?P<comp>nuc|nuclear|cyto|cytoplasm|mem|membrane|whole_cell)_(?P<stat>"
    + "|".join(INTENSITY_STAT_PRIORITY)
    + r")$",
    re.IGNORECASE,
)

_SCHEMA_STAT_SUFFIX_RE = re.compile(
    r"^(?P<marker>.+?)_(?P<stat>" + "|".join(INTENSITY_STAT_PRIORITY) + r")$",
    re.IGNORECASE,
)

_SCHEMA_QUPATH_MORPH_RE = re.compile(
    r"^(?:cell|cytoplasm|nucleus|membrane)\s*:\s*(?:area|perimeter|circularity|solidity|"
    r"max\s+caliper|min\s+caliper|eccentricity|length|diameter|roundness|extent|centroid)\b",
    re.IGNORECASE,
)


def _is_schema_non_marker_name(name: str, *, exclude_counterstains: bool = False) -> bool:
    """Return True if *name* is metadata, morphology, technical DNA, or audit output."""
    low = str(name).strip().lower().replace("\u03bc", "\u00b5")
    if not low or low in _SCHEMA_NON_MARKER_LOWER:
        return True
    tech_set = _SCHEMA_COUNTERSTAIN_LOWER if exclude_counterstains else _SCHEMA_ALWAYS_TECH_LOWER
    if low in tech_set:
        return True
    if low.startswith(_SCHEMA_NON_MARKER_PREFIXES) or low.endswith(_SCHEMA_NON_MARKER_SUFFIXES):
        return True
    if _SCHEMA_QUPATH_MORPH_RE.match(low):
        return True
    return False


def _is_sample_constant_series(
    series: pd.Series,
    s_codes: Optional[np.ndarray],
    n_samples: int,
) -> Tuple[bool, int]:
    """Return ``(is_constant_within_each_sample, n_unique_non_null)``."""
    try:
        v_codes_raw, v_uniques = pd.factorize(series, use_na_sentinel=True)
    except TypeError:
        v_codes_raw, v_uniques = pd.factorize(series.astype(str), use_na_sentinel=True)
    n_u = len(v_uniques)
    if n_u == 0:
        return False, 0
    if s_codes is not None and n_samples > 0:
        v_codes = np.asarray(v_codes_raw, dtype=np.int64)
        valid_pair = (s_codes >= 0) & (v_codes >= 0)
        if np.any(valid_pair):
            min_vc = np.full(n_samples, n_u + 1, dtype=np.int64)
            max_vc = np.full(n_samples, -1, dtype=np.int64)
            sc_v = s_codes[valid_pair]
            vc_v = v_codes[valid_pair]
            np.minimum.at(min_vc, sc_v, vc_v)
            np.maximum.at(max_vc, sc_v, vc_v)
            seen_s = max_vc >= 0
            if np.any(min_vc[seen_s] != max_vc[seen_s]):
                return False, n_u
    return True, n_u


def list_biological_markers(
    df: pd.DataFrame,
    *,
    exclude_counterstains: bool = False,
) -> List[str]:
    """Return deduplicated biological protein marker base names from *df*."""
    if df is None:
        return []
    if _is_anndata_obj(df):
        out_ad: List[str] = []
        seen_ad: set[str] = set()
        for v in df.var_names:
            vs = str(v).strip()
            v_low = vs.lower()
            if (
                vs
                and v_low not in seen_ad
                and not _is_schema_non_marker_name(vs, exclude_counterstains=exclude_counterstains)
            ):
                seen_ad.add(v_low)
                out_ad.append(vs)
        return out_ad

    if len(df.columns) == 0:
        return []

    stat_rank = {stat: idx for idx, stat in enumerate(INTENSITY_STAT_PRIORITY)}
    candidates: Dict[str, Tuple[int, int, str]] = {}
    order_counter = 0
    n_rows_bm = len(df)
    s_codes_bm: Optional[np.ndarray] = None
    n_samples_bm = -1

    for col in df.columns:
        col_str = str(col).strip()
        if not col_str:
            continue
        series = df[col]
        if pd.api.types.is_bool_dtype(series) or not pd.api.types.is_numeric_dtype(series):
            continue
        if _is_schema_non_marker_name(col_str, exclude_counterstains=exclude_counterstains):
            continue
        if _SCHEMA_COMPARTMENT_STAT_RE.match(col_str):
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
            m_stat = _SCHEMA_STAT_SUFFIX_RE.match(col_str)
            if m_stat is not None:
                base = m_stat.group("marker").strip()
                rank = stat_rank.get(m_stat.group("stat").lower(), 99) + 1
            else:
                if pd.api.types.is_integer_dtype(series):
                    col_low_bare = col_str.lower()
                    if any(
                        tok in col_low_bare
                        for tok in ("cluster", "niche", "leiden", "louvain")
                    ):
                        continue
                    if n_samples_bm < 0:
                        s_col_bm = find_sample_column(df)
                        if s_col_bm is not None and s_col_bm in df.columns:
                            sc_raw, sc_uniq = pd.factorize(df[s_col_bm], use_na_sentinel=True)
                            s_codes_bm = np.asarray(sc_raw, dtype=np.int64)
                            n_samples_bm = len(sc_uniq)
                        else:
                            n_samples_bm = 0
                    if n_samples_bm > 0 and n_rows_bm > n_samples_bm:
                        is_const, n_u_bm = _is_sample_constant_series(
                            series, s_codes_bm, n_samples_bm
                        )
                        if is_const and 1 <= n_u_bm < max(2, int(0.5 * n_rows_bm)):
                            continue
                base = col_str
                rank = 0

        if not base or _is_schema_non_marker_name(
            base, exclude_counterstains=exclude_counterstains
        ):
            continue
        base_low = base.lower()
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
        for col in df.columns:
            col_str = str(col).strip()
            col_low = col_str.lower()
            series = df[col]
            if pd.api.types.is_bool_dtype(series) or not pd.api.types.is_numeric_dtype(series):
                continue
            for suf, rank in flat_suffixes:
                if col_low.endswith(suf):
                    base = col_str[: len(col_str) - len(suf)].strip()
                    if not base or _is_schema_non_marker_name(
                        base, exclude_counterstains=exclude_counterstains
                    ):
                        break
                    base_low = base.lower()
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

    ordered = sorted(candidates.values(), key=lambda item: item[0])
    return [item[2] for item in ordered]


_PRIORITY_PHENOTYPE_COLS_ORDER: Tuple[str, ...] = (
    "cell_type",
    "Verified_CellType",
    "CellType",
    "GROUP",
    "Phenotype",
    "Manual_Gate",
    "Cluster_Phenotype",
    "Final_Phenotype",
    "Gating_Phenotype",
    "Predicted_Phenotype",
    "HITLEnsemble",
    "HITLEnsemble_OpenWorld",
    "HITLEnsemble_PriorOnly",
    "HITL_Ensemble_CellType",
    "HITL_Final_Phenotype",
    "MAPS",
    "MAPS_CellType",
    "STELLAR",
    "STELLAR_CellType",
    "ASTIR",
    "ASTIR_CellType",
    "Nimbus",
    "Nimbus_CellType",
    "CellSighter",
    "CellSighter_CellType",
    "Cellular_Neighborhood",
    "leiden",
    "louvain",
    "cluster",
    "clusters",
    "seurat_clusters",
    "manual_label",
    "Label",
    "Class",
)

_EXCLUDED_PHENOTYPE_LOWER: frozenset[str] = (
    _SCHEMA_SAMPLE_LOWER
    | _SCHEMA_DONOR_LOWER
    | _SCHEMA_CONDITION_LOWER
    | _SCHEMA_COORD_AND_ID_LOWER
    | _SCHEMA_MORPH_LOWER
    | _SCHEMA_AUDIT_QC_LOWER
    | _SCHEMA_ALWAYS_TECH_LOWER
)

_EXCLUDED_PHENOTYPE_TOKENS: Tuple[str, ...] = (
    "_nuc_",
    "_cyto_",
    "_mem_",
    "nimbus_pos_",
)


def _count_series_unique_non_null(series: pd.Series) -> int:
    """Count unique non-null, non-empty values in *series* quickly."""
    if len(series) == 0:
        return 0
    if isinstance(series.dtype, pd.CategoricalDtype):
        codes = np.asarray(series.cat.codes)
        present_idx = np.unique(codes[codes >= 0])
        if present_idx.size == 0:
            return 0
        cats = series.cat.categories
        return sum(1 for i in present_idx.tolist() if str(cats[i]).strip() != "")
    try:
        return int(series.dropna().nunique(dropna=True))
    except TypeError:
        return len({str(v) for v in series.dropna().tolist() if str(v).strip()})


def list_phenotype_columns(
    df: pd.DataFrame,
    *,
    markers: Optional[Sequence[str]] = None,
) -> List[str]:
    """Return valid categorical phenotype columns in *df* ordered by priority (never falling back to all columns)."""
    if df is None or not isinstance(df, pd.DataFrame) or len(df.columns) == 0:
        return []

    n_rows = len(df)
    max_card = max(200, int(0.05 * max(n_rows, 1)))
    markers_lower = {m.lower() for m in list_biological_markers(df)}
    if markers:
        markers_lower.update(str(m).strip().lower() for m in markers if str(m).strip())

    prio_rank_map: Dict[str, int] = {}
    for idx_p, pname in enumerate(_PRIORITY_PHENOTYPE_COLS_ORDER):
        if pname == "GROUP":
            continue
        prio_rank_map.setdefault(pname.lower(), idx_p)
    group_prio_idx = _PRIORITY_PHENOTYPE_COLS_ORDER.index("GROUP")

    eligible: List[Tuple[Tuple[int, int], str]] = []
    for col_idx, col in enumerate(df.columns):
        col_str = str(col)
        col_clean = col_str.strip()
        if not col_clean or col_clean.startswith("_"):
            continue
        col_low = col_clean.lower()
        is_exact_group = col_clean == "GROUP"

        series = df[col]
        is_int_cluster_like = pd.api.types.is_integer_dtype(series) and any(
            tok in col_low for tok in ("cluster", "niche", "leiden", "louvain")
        )

        if not is_exact_group and (
            col_low in _EXCLUDED_PHENOTYPE_LOWER
            or (col_low in markers_lower and not is_int_cluster_like)
            or col_low.startswith(("unnamed", "raw::", "prior_", "prob_", "sim_", "qc_artifact_"))
        ):
            continue
        if col_low.endswith(_SCHEMA_NON_MARKER_SUFFIXES) or _SCHEMA_STAT_SUFFIX_RE.match(col_clean):
            continue
        if any(tok in col_low for tok in _EXCLUDED_PHENOTYPE_TOKENS):
            continue
        if _QUPATH_COMPARTMENT_RE.match(col_clean) or _SCHEMA_QUPATH_MORPH_RE.match(col_low):
            continue

        if pd.api.types.is_bool_dtype(series) or pd.api.types.is_float_dtype(series):
            continue

        prio_idx: Optional[int] = (
            group_prio_idx if is_exact_group else prio_rank_map.get(col_low)
        )
        is_priority = (
            prio_idx is not None
            or col_low in _SCHEMA_KNOWN_PHENOTYPE_LOWER
            or col_low.endswith(("_celltype", "_phenotype", "_gate"))
        )

        if pd.api.types.is_integer_dtype(series):
            if not (is_priority or is_int_cluster_like or "celltype" in col_low):
                continue
        elif not (
            isinstance(series.dtype, (pd.CategoricalDtype, pd.StringDtype))
            or series.dtype == object
        ):
            continue

        if n_rows > 0:
            n_uniq = _count_series_unique_non_null(series)
            if n_uniq < 1:
                continue
            if not is_priority and n_uniq > max_card:
                continue

        if prio_idx is not None:
            rank_key = (0, prio_idx)
        elif col_low.startswith(("hitlensemble", "hitl_ensemble")):
            rank_key = (1, col_idx)
        elif col_low.startswith(("maps", "stellar", "astir", "nimbus", "cellsighter")):
            rank_key = (2, col_idx)
        elif is_priority or "celltype" in col_low or "phenotype" in col_low:
            rank_key = (3, col_idx)
        else:
            rank_key = (4, col_idx)
        eligible.append((rank_key, col_str))

    eligible.sort(key=lambda item: item[0])
    return [col_name for _, col_name in eligible]


def list_sample_level_metadata_columns(
    df: pd.DataFrame,
    sample_col: Optional[str] = None,
) -> List[str]:
    """Return replicate/donor/condition metadata columns constant within each sample."""
    if df is None or not isinstance(df, pd.DataFrame) or df.empty or len(df.columns) == 0:
        return []

    resolved_s_col = (
        sample_col
        if (sample_col is not None and sample_col in df.columns)
        else find_sample_column(df)
    )
    s_col_low = str(resolved_s_col).strip().lower() if resolved_s_col is not None else ""
    markers_lower = {m.lower() for m in list_biological_markers(df)}

    excluded_low = (
        _SCHEMA_SAMPLE_LOWER
        | _SCHEMA_KNOWN_PHENOTYPE_LOWER
        | _SCHEMA_COORD_AND_ID_LOWER
        | _SCHEMA_MORPH_LOWER
        | _SCHEMA_AUDIT_QC_LOWER
        | _SCHEMA_ALWAYS_TECH_LOWER
    )
    if s_col_low:
        excluded_low = excluded_low | {s_col_low}

    s_codes: Optional[np.ndarray] = None
    n_samples = 0
    if resolved_s_col is not None and resolved_s_col in df.columns:
        s_codes_raw, s_uniques = pd.factorize(df[resolved_s_col], use_na_sentinel=True)
        s_codes = np.asarray(s_codes_raw, dtype=np.int64)
        n_samples = len(s_uniques)

    donor_rank_map = {alias.lower(): idx for idx, alias in enumerate(DONOR_ALIASES)}
    n_rows = len(df)
    valid_cols: List[Tuple[Tuple[int, int], str]] = []

    for col_idx, col in enumerate(df.columns):
        col_str = str(col)
        col_clean = col_str.strip()
        if not col_clean or col_clean == "GROUP" or col_clean.startswith("_"):
            continue
        col_low = col_clean.lower()
        if col_low in excluded_low:
            continue
        if (
            col_low.startswith(_SCHEMA_NON_MARKER_PREFIXES)
            or col_low.endswith(_SCHEMA_NON_MARKER_SUFFIXES)
            or col_low.endswith(("_celltype", "_phenotype", "_gate"))
            or _SCHEMA_STAT_SUFFIX_RE.match(col_clean)
            or _SCHEMA_COMPARTMENT_STAT_RE.match(col_clean)
            or any(tok in col_low for tok in _EXCLUDED_PHENOTYPE_TOKENS)
            or _QUPATH_COMPARTMENT_RE.match(col_clean)
            or _SCHEMA_QUPATH_MORPH_RE.match(col_low)
        ):
            continue

        series = df[col]
        if pd.api.types.is_bool_dtype(series):
            continue
        is_int = pd.api.types.is_integer_dtype(series)
        if is_int and any(tok in col_low for tok in ("cluster", "niche", "leiden", "louvain")):
            continue
        if col_low in markers_lower and not is_int:
            continue
        is_donor_alias = col_low in donor_rank_map
        if pd.api.types.is_float_dtype(series) and not is_donor_alias:
            continue
        if is_int and not is_donor_alias:
            n_u = _count_series_unique_non_null(series)
            if not (1 <= n_u < max(2, int(0.5 * n_rows))):
                continue

        is_const, n_u_val = _is_sample_constant_series(series, s_codes, n_samples)
        if not is_const or n_u_val == 0:
            continue

        if is_donor_alias:
            rank_key = (0, donor_rank_map[col_low])
        else:
            rank_key = (1, col_idx)
        valid_cols.append((rank_key, col_str))

    valid_cols.sort(key=lambda item: item[0])
    return [col_name for _, col_name in valid_cols]


def merge_scoped_columns(
    target_df: Optional[pd.DataFrame],
    updated_df: Optional[pd.DataFrame],
    cols: Sequence[str],
    *,
    sample_col: Optional[str] = None,
    target_sample: Optional[str] = None,
) -> Optional[pd.DataFrame]:
    """Merge *cols* from a (possibly sample-scoped) *updated_df* into *target_df* without RangeIndex collisions."""
    if (
        not isinstance(target_df, pd.DataFrame)
        or target_df.empty
        or not isinstance(updated_df, pd.DataFrame)
        or updated_df.empty
        or not cols
    ):
        return target_df

    upd_scol = (
        sample_col
        if (sample_col and sample_col in updated_df.columns)
        else find_sample_column(updated_df)
    )
    if target_sample is not None and upd_scol in updated_df.columns:
        sub = updated_df[updated_df[upd_scol].astype(str) == str(target_sample)]
        return (
            target_df.assign(**{c: sub[c].to_numpy() for c in cols})
            if len(sub) == len(target_df)
            else target_df
        )

    s_col = upd_scol if (upd_scol and upd_scol in target_df.columns) else None
    if len(target_df) == len(updated_df) and target_df.index.equals(updated_df.index):
        if s_col is None or bool(
            (target_df[s_col].astype(str).to_numpy() == updated_df[s_col].astype(str).to_numpy()).all()
        ):
            return target_df.assign(**{c: updated_df[c].to_numpy() for c in cols})

    out = target_df.copy()

    def _put(loc_key: Any, src: pd.DataFrame) -> None:
        for c in cols:
            if c not in out.columns:
                out[c] = pd.NA
            elif isinstance(out[c].dtype, pd.CategoricalDtype):
                out[c] = out[c].astype(object)
            out.loc[loc_key, c] = src[c].to_numpy()

    if (
        len(updated_df) <= len(out)
        and out.index.is_unique
        and updated_df.index.is_unique
        and bool(updated_df.index.isin(out.index).all())
        and (
            s_col is None
            or bool(
                (
                    out.loc[updated_df.index, s_col].astype(str).to_numpy()
                    == updated_df[s_col].astype(str).to_numpy()
                ).all()
            )
        )
    ):
        _put(updated_df.index, updated_df)
        return out

    if s_col is not None:
        out_s, upd_s = out[s_col].astype(str), updated_df[s_col].astype(str)
        for sname in upd_s.unique():
            sub_new, mask = updated_df[upd_s == str(sname)], (out_s == str(sname))
            if len(sub_new) > 0 and int(mask.sum()) == len(sub_new):
                _put(mask, sub_new)
    return out


__all__ = [
    "CANONICAL_CELLTYPE_PALETTE",
    "COL_SAMPLE",
    "COL_CELL_ID",
    "COL_X",
    "COL_Y",
    "COL_CELL_TYPE",
    "CELL_ID_ALIASES",
    "CELL_TYPE_ALIASES",
    "DONOR_ALIASES",
    "INTENSITY_STAT_PRIORITY",
    "SAMPLE_ALIASES",
    "SAMPLE_COL_ALIASES",
    "SAMPLE_COLUMN_CANDIDATES",
    "X_COORD_ALIASES",
    "Y_COORD_ALIASES",
    "X_COORD_UM_ALIASES",
    "Y_COORD_UM_ALIASES",
    "detect_coordinate_columns_and_unit",
    "ensure_canonical_dataframe",
    "find_sample_column",
    "list_biological_markers",
    "list_phenotype_columns",
    "list_sample_level_metadata_columns",
    "merge_scoped_columns",
    "normalize_sample_id",
    "normalize_tma_core_id",
    "resolve_data_scale_calibration",
    "resolve_marker_column",
]
