"""IRIS canonical single-cell DataFrame schema and column resolution.

- Canonical columns: ``Image`` (sample), ``ObjectNumber`` (1-indexed ID), ``Pos_X``, ``Pos_Y``, ``cell_type``
- ``find_sample_column``: case-insensitive lookup across sample/FOV/TMA core column aliases
- ``resolve_marker_column``: match marker names across exact, preferred-stat, and fallback intensity suffixes
- ``ensure_canonical_dataframe``: populate canonical columns from aliases without mutating existing data
"""
from __future__ import annotations

import re
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple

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
    "GROUP",
    "group",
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


def _resolve_marker_in_names(
    cols: Sequence[str],
    marker: str,
    preferred_stat: str = "mean",
) -> Optional[str]:
    """Match *marker* against *cols* across exact and stat-suffixed names."""
    if not marker or not cols:
        return None

    col_set = set(cols)
    if marker in col_set:
        return marker

    pref_col = f"{marker}_{preferred_stat}"
    if pref_col in col_set:
        return pref_col

    lower_map = {c.strip().lower(): c for c in cols}
    marker_lower = marker.strip().lower()
    if marker_lower in lower_map:
        return lower_map[marker_lower]

    pref_lower = f"{marker_lower}_{preferred_stat.strip().lower()}"
    if pref_lower in lower_map:
        return lower_map[pref_lower]

    for stat in INTENSITY_STAT_PRIORITY:
        cand = f"{marker}_{stat}"
        if cand in col_set:
            return cand
        cand_lower = f"{marker_lower}_{stat}"
        if cand_lower in lower_map:
            return lower_map[cand_lower]

    for stat in INTENSITY_STAT_PRIORITY:
        suffix = f"_{stat}"
        if marker_lower.endswith(suffix):
            base = marker[: len(marker) - len(suffix)]
            if base in col_set:
                return base
            base_lower = base.strip().lower()
            if base_lower in lower_map:
                return lower_map[base_lower]

    return None


def resolve_marker_column(
    df_or_adata: Optional[Any],
    marker: str,
    preferred_stat: str = "mean",
) -> Optional[str]:
    """Resolve *marker* to its matching intensity column or ``var_names`` entry."""
    if df_or_adata is None or not marker:
        return None
    if _is_anndata_obj(df_or_adata):
        var_cols = [str(v) for v in df_or_adata.var_names]
        hit = _resolve_marker_in_names(var_cols, marker, preferred_stat=preferred_stat)
        if hit is not None:
            return hit
        if hasattr(df_or_adata, "obs") and df_or_adata.obs is not None:
            obs_cols = [str(c) for c in df_or_adata.obs.columns]
            return _resolve_marker_in_names(obs_cols, marker, preferred_stat=preferred_stat)
        return None

    if len(df_or_adata.columns) == 0:
        return None
    return _resolve_marker_in_names(
        [str(c) for c in df_or_adata.columns], marker, preferred_stat=preferred_stat
    )


_SAMPLE_ID_EXT_RE = re.compile(r"(?:_image|_mask)?(?:\.ome)?\.tiff?$", re.IGNORECASE)
_SAMPLE_ID_ROLE_RE = re.compile(r"(?:_image|_mask)$", re.IGNORECASE)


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
        out = df_or_adata if inplace else df_or_adata.copy()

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

    # 4. Phenotype column ('cell_type')
    if COL_CELL_TYPE not in out.columns:
        ct_src = _find_matching_column(out, CELL_TYPE_ALIASES, numeric_only=False)
        if ct_src is None:
            ct_src = _find_matching_column(out, _CLUSTER_CELLTYPE_FALLBACKS, numeric_only=None)
        if ct_src is not None:
            raw_ct = out[ct_src]
            cleaned = raw_ct.astype("string").str.strip()
            out[COL_CELL_TYPE] = cleaned.astype(object).where(raw_ct.notna(), other=np.nan)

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
    "INTENSITY_STAT_PRIORITY",
    "SAMPLE_COLUMN_CANDIDATES",
    "X_COORD_ALIASES",
    "Y_COORD_ALIASES",
    "X_COORD_UM_ALIASES",
    "Y_COORD_UM_ALIASES",
    "detect_coordinate_columns_and_unit",
    "ensure_canonical_dataframe",
    "find_sample_column",
    "normalize_sample_id",
    "resolve_marker_column",
]
