"""Headless Scanpy and Squidpy compatible AnnData I/O and conversion helpers.

Supports dense spatial proteomics and sparse ``scipy.sparse.csr_matrix``
spatial transcriptomics tables without eagerly loading Qt, Napari, or PyTorch.
"""
from __future__ import annotations

import os
import re
import sys
import warnings
from pathlib import Path
from typing import (
    TYPE_CHECKING,
    Any,
    Dict,
    Iterable,
    List,
    Mapping,
    Optional,
    Sequence,
    Tuple,
    Union,
)

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import numpy as np
import pandas as pd
from scipy import sparse as sp

from iris_common.logging import log_warn

from .schema import (
    CELL_ID_ALIASES,
    CELL_TYPE_ALIASES,
    COL_CELL_ID,
    COL_CELL_TYPE,
    COL_SAMPLE,
    COL_X,
    COL_Y,
    INTENSITY_STAT_PRIORITY,
    SAMPLE_COLUMN_CANDIDATES,
    X_COORD_ALIASES,
    Y_COORD_ALIASES,
    _find_cell_type_column,
    _normalize_coordinate_unit_arg,
    _resolve_canonical_cell_ids,
    detect_coordinate_columns_and_unit,
    normalize_sample_id,
)

if TYPE_CHECKING:
    import anndata as ad

IRIS_ANNDATA_SCHEMA_VERSION: str = "1.0.0"

_CLUSTER_CELLTYPE_ALIASES: Tuple[str, ...] = (
    "leiden",
    "louvain",
    "cluster",
    "clusters",
    "seurat_clusters",
)

_COMPARTMENT_LAYER_SUFFIXES: Tuple[Tuple[str, str], ...] = (
    ("nuclear", "_nuc_mean"),
    ("cytoplasm", "_cyto_mean"),
    ("membrane", "_mem_mean"),
)

_COMPARTMENT_STAT_RE = re.compile(
    r"^(?P<marker>.+?)_(?P<comp>nuc|nuclear|cyto|cytoplasm|mem|membrane|whole_cell)_(?P<stat>"
    + "|".join(INTENSITY_STAT_PRIORITY)
    + r")$",
    re.IGNORECASE,
)

_STAT_SUFFIX_RE = re.compile(
    r"^(?P<marker>.+?)_(?P<stat>" + "|".join(INTENSITY_STAT_PRIORITY) + r")$",
    re.IGNORECASE,
)

_MORPHOLOGY_COLS_LOWER: frozenset[str] = frozenset(
    {
        "area",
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
        "dilated_area",
        "annular_area",
        "sphericity",
        "nuclear_area",
        "cyto_area",
        "nc_area_ratio",
        "roundness",
        "cellsize",
        "cell_size",
    }
)

_NON_MARKER_EXACT_LOWER: frozenset[str] = (
    frozenset(s.lower() for s in SAMPLE_COLUMN_CANDIDATES)
    | frozenset(s.lower() for s in CELL_ID_ALIASES)
    | frozenset(s.lower() for s in X_COORD_ALIASES)
    | frozenset(s.lower() for s in Y_COORD_ALIASES)
    | frozenset(s.lower() for s in CELL_TYPE_ALIASES)
    | frozenset(_CLUSTER_CELLTYPE_ALIASES)
    | _MORPHOLOGY_COLS_LOWER
    | frozenset(
        {
            "cellular_neighborhood",
            "cellular_neighborhood_id",
            "spatial_context",
            "spatiallda_entropy",
            "local_shannon_diversity",
            "local_cell_density",
            "annotated_region",
            "qc_class",
            "qc_flag",
            "global_id",
            "manual_gate",
            "hitlensemble",
            "hitlensemble_openworld",
            "hitlensemble_prioronly",
            "maps",
            "stellar",
            "astir",
            "nimbus",
            "is_high_confidence",
            "hc_label",
            "label_source",
            "sample_weight",
            "candidate_label",
            "confidence",
            "confidence_level",
            "is_novel",
            "isnovel",
            "is_low_conf",
            "islowconf",
            "is_low_confidence",
            "triage_reason",
            "triage_flags",
            "top2_prob_margin",
            "prior_sim_margin",
            "top2_candidates",
            "max_marker_threshold_ratio",
            "max_conflict_score",
            "conflict_markers",
            "conflict_details",
            "review_status",
            "human_label",
            "review_notes",
            "reviewed_round",
            "method_name",
            "dna_amount",
            "integrated_dna",
            "unnamed: 0",
            "index",
            "level_0",
            "source_row_idx",
            "_source_row_idx",
            "_orig_object_number",
            "cell_uid",
            "block_id",
            "core_id",
            "pixel_size_um",
            "microns_per_pixel",
            "scale_factor",
            "area_px2",
            "area_um2",
            "qc_artifact_mask",
            "qc_artifact_reason",
            "hitl_model_agreement",
            "hitl_confidence",
            "is_control_core",
            "has_tiff_and_boundary",
            "aleatoric_entropy",
            "epistemic_jsd",
            "group",
            "batch",
            "donor",
            "tissue",
            "notes",
            "row",
            "col",
            "tile_name",
            "pointnum",
            "unique_region",
            "eval_split",
            "openworld",
            "prioronly",
        }
    )
)

_NON_MARKER_PREFIXES: Tuple[str, ...] = (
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

_NON_MARKER_SUFFIXES: Tuple[str, ...] = (
    "_nuclear_fraction",
    "_nc_ratio",
    "_agreement",
    "_nimbus_positivity",
    "_confidence",
    "_confidencelevel",
    "_triagereason",
    "_isnovel",
    "_is_novel",
    "_islowconf",
    "_is_low_conf",
    "_is_low_confidence",
    "_prob",
    "_probability",
)


def _get_anndata() -> Any:
    """Import ``anndata`` lazily after setting macOS OpenMP coexistence."""
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
    import anndata as ad_mod

    return ad_mod


def is_anndata(obj: Any) -> bool:
    """Return True when *obj* is an ``anndata.AnnData`` instance without eager imports."""
    if obj is None:
        return False
    anndata_mod = sys.modules.get("anndata")
    if anndata_mod is not None:
        ad_cls = getattr(anndata_mod, "AnnData", None)
        if ad_cls is not None and isinstance(obj, ad_cls):
            return True
    cls = type(obj)
    return cls.__name__ == "AnnData" and cls.__module__.startswith("anndata")


_SENTINEL_INT_NA_COLS: frozenset[str] = frozenset({"Cellular_Neighborhood_ID", "CN_ID"})

_CATEGORICAL_PREFERRED_COLS_LOWER: frozenset[str] = frozenset(
    {
        "image",
        "sample",
        "sample_id",
        "sample_name",
        "core",
        "core_id",
        "tma_core",
        "slide",
        "roi",
        "region",
        "cell_type",
        "celltype",
        "phenotype",
        "cluster",
        "leiden",
        "louvain",
        "final_phenotype",
        "gating_phenotype",
        "predicted_phenotype",
        "group",
        "condition",
        "patient",
        "patient_id",
        "batch",
        "cohort",
        "tissue",
        "domain",
        "split",
        "sample_group",
    }
)


def _index_as_str_list_fast(idx: pd.Index) -> pd.Index:
    """Convert an index to unique-preserving string dtype without an N-row Python loop."""
    if len(idx) == 0:
        return pd.Index([], dtype=object, name=None)
    if isinstance(idx, pd.RangeIndex):
        return pd.Index(idx.astype(str), dtype=object, name=None)
    if idx.dtype == object or isinstance(idx.dtype, pd.StringDtype):
        if not idx.hasnans:
            try:
                converted = idx.astype(str)
                converted.name = None
                return converted
            except Exception:
                pass
    return pd.Index([str(val) for val in idx], dtype=object, name=None)


def _build_categorical_from_mapped_cats(
    codes: np.ndarray,
    mapped_vals: Sequence[Optional[str]],
    *,
    ordered: bool = False,
) -> pd.Categorical:
    """Assemble a deduplicated ``pd.Categorical`` from integer codes and mapped categories."""
    n_cats = len(mapped_vals)
    new_cats: List[str] = []
    cat_to_idx: Dict[str, int] = {}
    remap = np.full(n_cats, -1, dtype=np.int32)
    for old_idx, val in enumerate(mapped_vals):
        if val is None:
            remap[old_idx] = -1
            continue
        new_idx = cat_to_idx.get(val)
        if new_idx is None:
            new_idx = len(new_cats)
            cat_to_idx[val] = new_idx
            new_cats.append(val)
        remap[old_idx] = new_idx
    new_codes = np.where(codes >= 0, remap[codes], -1) if n_cats > 0 else np.full(len(codes), -1, dtype=np.int32)
    return pd.Categorical.from_codes(
        new_codes,
        categories=pd.Index(new_cats, dtype=object),
        ordered=ordered,
    )


def _expand_codes_to_object(
    codes: np.ndarray,
    mapped_vals: Sequence[Optional[str]],
    *,
    missing_value: Any,
    index: pd.Index,
) -> pd.Series:
    """Expand deduplicated category lookup codes into an ``object`` Series in C."""
    cat_arr = _build_categorical_from_mapped_cats(codes, mapped_vals, ordered=False)
    cats_list = cat_arr.categories.tolist()
    lookup = np.array([*cats_list, missing_value], dtype=object)
    out_arr = lookup[cat_arr.codes]
    return pd.Series(out_arr, index=index, dtype=object)


def _normalize_categorical_series(
    series: pd.Series,
    *,
    strip: bool = False,
    empty_or_na_word_to_nan: bool = False,
    clean_sample_suffixes: bool = False,
) -> pd.Series:
    """Normalize categorical levels in O(K) categories while preserving NaN codes (-1)."""
    cat = series.array
    if not isinstance(cat, pd.Categorical):
        cat = pd.Categorical(series)
    cats = cat.categories
    codes = np.asarray(cat.codes)
    ordered = bool(cat.ordered)
    n_cats = len(cats)
    if n_cats == 0:
        return pd.Series(
            pd.Categorical.from_codes(codes, categories=pd.Index([], dtype=object), ordered=ordered),
            index=series.index,
        )

    mapped_vals: List[Optional[str]] = []
    changed = cats.dtype != object
    for item in cats.tolist():
        if item is None or pd.isna(item):
            mapped_vals.append(None)
            changed = True
            continue
        txt = str(item)
        if not isinstance(item, str):
            changed = True
        if strip:
            stripped = txt.strip()
            if stripped != txt:
                changed = True
            txt = stripped
        if empty_or_na_word_to_nan and (not txt or txt.lower() in {"nan", "none", "<na>"}):
            mapped_vals.append(None)
            changed = True
            continue
        if clean_sample_suffixes:
            norm = normalize_sample_id(txt)
            if norm != txt:
                changed = True
            txt = norm
            if empty_or_na_word_to_nan and not txt:
                mapped_vals.append(None)
                changed = True
                continue
        mapped_vals.append(txt)

    if not changed and len(set(mapped_vals)) == n_cats:
        return series

    cat_arr = _build_categorical_from_mapped_cats(codes, mapped_vals, ordered=ordered)
    return pd.Series(cat_arr, index=series.index)


def _normalize_string_items(
    items: Iterable[Any],
    *,
    strip: bool,
    empty_or_na_word_to_nan: bool,
    clean_sample_suffixes: bool,
    missing_value: Any,
) -> List[Any]:
    """Normalize arbitrary scalar values to clean strings or ``missing_value``."""
    out: List[Any] = []
    for item in items:
        if item is None or pd.isna(item):
            out.append(missing_value)
            continue
        txt = str(item).strip() if strip else str(item)
        if empty_or_na_word_to_nan and (not txt or txt.lower() in {"nan", "none", "<na>"}):
            out.append(missing_value)
            continue
        if clean_sample_suffixes:
            txt = normalize_sample_id(txt)
            if empty_or_na_word_to_nan and not txt:
                out.append(missing_value)
                continue
        out.append(txt)
    return out


def _transform_string_series_fast(
    series: pd.Series,
    col_name: str = "",
    *,
    strip: bool = False,
    empty_or_na_word_to_nan: bool = False,
    clean_sample_suffixes: bool = False,
    na_to_empty_if_object: bool = False,
    force_preserve_categorical: bool = False,
) -> pd.Series:
    """Normalize string/categorical column in O(K) uniques, preserving low-cardinality Categoricals."""
    if isinstance(series.dtype, pd.CategoricalDtype):
        return _normalize_categorical_series(
            series,
            strip=strip,
            empty_or_na_word_to_nan=empty_or_na_word_to_nan,
            clean_sample_suffixes=clean_sample_suffixes,
        )

    n_rows = len(series)
    col_lower = col_name.strip().lower()
    is_preferred = force_preserve_categorical or (col_lower in _CATEGORICAL_PREFERRED_COLS_LOWER)
    if n_rows == 0:
        if is_preferred:
            return pd.Series(
                pd.Categorical([], categories=pd.Index([], dtype=object)),
                index=series.index,
            )
        return pd.Series([], index=series.index, dtype=object)

    missing_fill = "" if na_to_empty_if_object else np.nan
    if not is_preferred and n_rows > 2048:
        try:
            sample_nunique = int(series.iloc[:1024].nunique(dropna=True))
        except TypeError:
            sample_nunique = n_rows
        if sample_nunique > 512:
            if (
                isinstance(series.dtype, pd.StringDtype)
                and not (strip or empty_or_na_word_to_nan or clean_sample_suffixes)
                and not bool(series.isna().any())
            ):
                return pd.Series(series.to_numpy(dtype=object, copy=False), index=series.index, dtype=object)
            vals = _normalize_string_items(
                series.tolist(),
                strip=strip,
                empty_or_na_word_to_nan=empty_or_na_word_to_nan,
                clean_sample_suffixes=clean_sample_suffixes,
                missing_value=missing_fill,
            )
            return pd.Series(vals, index=series.index, dtype=object)

    try:
        codes, uniques = pd.factorize(series, use_na_sentinel=True)
    except TypeError:
        vals_fb = _normalize_string_items(
            series.tolist(),
            strip=strip,
            empty_or_na_word_to_nan=empty_or_na_word_to_nan,
            clean_sample_suffixes=clean_sample_suffixes,
            missing_value=missing_fill,
        )
        return pd.Series(vals_fb, index=series.index, dtype=object)

    n_uniques = len(uniques)
    mapped_vals = _normalize_string_items(
        uniques.tolist(),
        strip=strip,
        empty_or_na_word_to_nan=empty_or_na_word_to_nan,
        clean_sample_suffixes=clean_sample_suffixes,
        missing_value=None,
    )
    has_empty = "" in mapped_vals

    has_na = bool(np.any(codes < 0)) or any(v is None for v in mapped_vals)
    if is_preferred:
        use_cat = n_uniques <= max(1024, n_rows // 2)
    else:
        use_cat = (n_rows >= 256 and n_uniques <= min(256, max(16, n_rows // 4))) or (
            na_to_empty_if_object and has_empty and has_na
        )

    if use_cat:
        cat_arr = _build_categorical_from_mapped_cats(codes, mapped_vals, ordered=False)
        return pd.Series(cat_arr, index=series.index)

    missing_fill = "" if na_to_empty_if_object else np.nan
    return _expand_codes_to_object(
        codes,
        mapped_vals,
        missing_value=missing_fill,
        index=series.index,
    )


def _clean_sample_series(
    series: pd.Series,
    *,
    clean_suffixes: bool = True,
    preserve_categorical: bool = True,
) -> pd.Series:
    """Convert sample identifiers to stripped strings while preserving missing entries."""
    return _transform_string_series_fast(
        series,
        col_name=COL_SAMPLE,
        strip=True,
        empty_or_na_word_to_nan=True,
        clean_sample_suffixes=clean_suffixes,
        na_to_empty_if_object=False,
        force_preserve_categorical=preserve_categorical,
    )


def _find_df_col(
    df: pd.DataFrame,
    candidates: Sequence[str],
    *,
    numeric_only: Optional[bool] = None,
) -> Optional[str]:
    """Return the first column in *df* matching *candidates* (exact, then case-insensitive)."""
    if len(df.columns) == 0:
        return None
    lower_map = {str(c).strip().lower(): str(c) for c in df.columns}
    col_set = {str(c) for c in df.columns}
    for cand in candidates:
        matched: Optional[str] = None
        if cand in col_set:
            matched = cand
        elif cand.lower() in lower_map:
            matched = lower_map[cand.lower()]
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


def _is_non_marker_column(col_name: str) -> bool:
    """Return True if *col_name* belongs to metadata, morphology, or spatial annotations."""
    low = str(col_name).strip().lower()
    if low in _NON_MARKER_EXACT_LOWER:
        return True
    if low.startswith(_NON_MARKER_PREFIXES) or low.endswith(_NON_MARKER_SUFFIXES):
        return True
    return False


def _detect_markers_and_columns(
    df: pd.DataFrame,
    *,
    markers: Optional[Sequence[str]] = None,
    excluded_cols: Iterable[str] = (),
) -> Tuple[List[str], Dict[str, str], set[str]]:
    """Resolve marker names, source columns in *df*, and consumed column names."""
    col_strs = [str(c) for c in df.columns]
    col_set = set(col_strs)
    lower_map = {c.strip().lower(): c for c in col_strs}
    excluded_lower = {str(c).strip().lower() for c in excluded_cols if c}

    if markers is not None:
        selected_markers: List[str] = []
        source_map: Dict[str, str] = {}
        consumed: set[str] = set()
        seen: set[str] = set()
        for raw_m in markers:
            m = str(raw_m).strip()
            if not m or m in seen:
                continue
            matched_col: Optional[str] = None
            if m in col_set:
                matched_col = m
            elif f"{m}_mean" in col_set:
                matched_col = f"{m}_mean"
            elif m.lower() in lower_map:
                matched_col = lower_map[m.lower()]
            elif f"{m.lower()}_mean" in lower_map:
                matched_col = lower_map[f"{m.lower()}_mean"]
            else:
                for stat in INTENSITY_STAT_PRIORITY:
                    cand = f"{m}_{stat}"
                    if cand in col_set:
                        matched_col = cand
                        break
                    cand_low = f"{m.lower()}_{stat}"
                    if cand_low in lower_map:
                        matched_col = lower_map[cand_low]
                        break
                if matched_col is None:
                    for comp_suf in ("_nuc_mean", "_mem_mean", "_cyto_mean"):
                        cand = f"{m}{comp_suf}"
                        if cand in col_set:
                            matched_col = cand
                            break
                        cand_low = f"{m.lower()}{comp_suf}"
                        if cand_low in lower_map:
                            matched_col = lower_map[cand_low]
                            break
            if matched_col is not None:
                seen.add(m)
                selected_markers.append(m)
                source_map[m] = matched_col
                consumed.add(matched_col)
                for _layer_name, suffix in _COMPARTMENT_LAYER_SUFFIXES:
                    comp_col = f"{m}{suffix}"
                    if comp_col in col_set:
                        consumed.add(comp_col)
                    elif comp_col.lower() in lower_map:
                        consumed.add(lower_map[comp_col.lower()])
        return selected_markers, source_map, consumed

    stat_rank = {stat: idx for idx, stat in enumerate(INTENSITY_STAT_PRIORITY)}
    candidates: Dict[str, Tuple[int, int, str]] = {}
    order_counter = 0

    for col in df.columns:
        col_str = str(col)
        col_low = col_str.strip().lower()
        if col_low in excluded_lower or _is_non_marker_column(col_str):
            continue
        series = df[col]
        if pd.api.types.is_bool_dtype(series) or not pd.api.types.is_numeric_dtype(series):
            continue
        if _COMPARTMENT_STAT_RE.match(col_str):
            continue

        m_stat = _STAT_SUFFIX_RE.match(col_str)
        if m_stat:
            base = m_stat.group("marker").strip()
            stat = m_stat.group("stat").lower()
            if not base or base.lower() in excluded_lower or _is_non_marker_column(base):
                continue
            rank = stat_rank.get(stat, 99) + 1
        else:
            base = col_str.strip()
            rank = 0

        if base not in candidates:
            candidates[base] = (order_counter, rank, col_str)
            order_counter += 1
        else:
            prev_ord, prev_rank, _prev_col = candidates[base]
            if rank < prev_rank:
                candidates[base] = (prev_ord, rank, col_str)

    if not candidates:
        flat_suffixes = (("_nuc_mean", 0), ("_mem_mean", 1), ("_cyto_mean", 2))
        for col in df.columns:
            col_str = str(col).strip()
            col_low = col_str.lower()
            if col_low in excluded_lower:
                continue
            series = df[col]
            if pd.api.types.is_bool_dtype(series) or not pd.api.types.is_numeric_dtype(series):
                continue
            for suf, rank in flat_suffixes:
                if col_low.endswith(suf):
                    base = col_str[: len(col_str) - len(suf)].strip()
                    if not base or base.lower() in excluded_lower or _is_non_marker_column(base):
                        break
                    if base not in candidates:
                        candidates[base] = (order_counter, rank, str(col))
                        order_counter += 1
                    else:
                        prev_ord, prev_rank, _prev_col = candidates[base]
                        if rank < prev_rank:
                            candidates[base] = (prev_ord, rank, str(col))
                    break

    ordered = sorted(candidates.items(), key=lambda kv: kv[1][0])
    selected_markers = [name for name, _ in ordered]
    source_map = {name: meta[2] for name, meta in ordered}
    consumed = set(source_map.values())
    for m in selected_markers:
        for _layer_name, suffix in _COMPARTMENT_LAYER_SUFFIXES:
            comp_col = f"{m}{suffix}"
            if comp_col in col_set:
                consumed.add(comp_col)
            elif comp_col.lower() in lower_map:
                consumed.add(lower_map[comp_col.lower()])
    return selected_markers, source_map, consumed


def sanitize_df_for_h5ad(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize DataFrame index and column dtypes for reliable ``.h5ad`` serialization.

    Handles categoricals, nullable booleans, nullable/NaN integers, floats,
    and string/mixed object columns without modifying the input DataFrame.
    """
    clean = df.copy(deep=False)
    clean.index = _index_as_str_list_fast(clean.index)
    clean.columns = [str(c) for c in clean.columns]

    for col in clean.columns:
        s = clean[col]
        if isinstance(s.dtype, pd.BooleanDtype) or pd.api.types.is_bool_dtype(s.dtype):
            clean[col] = s.fillna(False).astype(bool)
        elif isinstance(s.dtype, pd.CategoricalDtype):
            clean[col] = _normalize_categorical_series(
                s,
                strip=False,
                empty_or_na_word_to_nan=False,
                clean_sample_suffixes=False,
            )
        elif pd.api.types.is_integer_dtype(s.dtype):
            if s.isna().any():
                if col in _SENTINEL_INT_NA_COLS:
                    clean[col] = s.fillna(-1).astype(np.int64)
                else:
                    clean[col] = pd.to_numeric(s, errors="coerce").astype(np.float64)
            elif s.dtype != np.int64:
                clean[col] = s.astype(np.int64)
        elif pd.api.types.is_float_dtype(s.dtype):
            if s.dtype != np.float64:
                clean[col] = pd.to_numeric(s, errors="coerce").astype(np.float64)
        else:
            clean[col] = _transform_string_series_fast(
                s,
                col_name=col,
                strip=False,
                empty_or_na_word_to_nan=False,
                clean_sample_suffixes=False,
                na_to_empty_if_object=True,
                force_preserve_categorical=False,
            )
    return clean


def _extract_spatial_from_adata(adata: Any, n_obs: int) -> Optional[np.ndarray]:
    """Return ``(N, 2)`` float64 spatial coordinates from ``adata.obsm`` when available."""
    obsm = getattr(adata, "obsm", None)
    if obsm is None:
        return None
    for key in ("spatial", "X_spatial"):
        if key in obsm:
            coords = np.asarray(obsm[key], dtype=np.float64)
            if coords.ndim == 2 and coords.shape[0] == n_obs and coords.shape[1] >= 2:
                return coords[:, :2]
    return None


def _select_marker_indices(
    adata: Any,
    markers: Optional[Sequence[str]],
    max_dense_markers: Optional[int],
) -> Tuple[List[int], List[str]]:
    """Select integer column indices and names on ``adata.var_names``."""
    var_names = [str(v) for v in adata.var_names]
    n_vars = len(var_names)
    if n_vars == 0:
        return [], []

    if markers is not None:
        exact_idx = {name: i for i, name in enumerate(var_names)}
        lower_idx: Dict[str, int] = {}
        for i, name in enumerate(var_names):
            low = name.strip().lower()
            if low not in lower_idx:
                lower_idx[low] = i

        sel_idx: List[int] = []
        sel_names: List[str] = []
        seen_idx: set[int] = set()
        for raw_m in markers:
            m = str(raw_m).strip()
            idx: Optional[int] = exact_idx.get(m)
            if idx is None:
                idx = lower_idx.get(m.lower())
            if idx is not None and idx not in seen_idx:
                seen_idx.add(idx)
                sel_idx.append(idx)
                sel_names.append(var_names[idx])
        return sel_idx, sel_names

    limit = int(max_dense_markers) if max_dense_markers is not None else n_vars
    if limit < 0:
        limit = 0
    if n_vars <= limit:
        return list(range(n_vars)), var_names

    priority_idx: List[int] = []
    if hasattr(adata, "var") and adata.var is not None:
        for flag_col in ("highly_variable", "used_for_phenotyping"):
            if flag_col in adata.var.columns:
                mask = adata.var[flag_col].fillna(False).astype(bool).to_numpy()
                priority_idx.extend(int(i) for i in np.flatnonzero(mask))

    ordered_idx: List[int] = []
    seen: set[int] = set()
    for i in priority_idx:
        if i not in seen:
            seen.add(i)
            ordered_idx.append(i)
            if len(ordered_idx) >= limit:
                break
    if len(ordered_idx) < limit:
        for i in range(n_vars):
            if i not in seen:
                seen.add(i)
                ordered_idx.append(i)
                if len(ordered_idx) >= limit:
                    break
    return ordered_idx, [var_names[i] for i in ordered_idx]


def _matrix_slice_to_dense(mat: Any) -> np.ndarray:
    """Convert a selected matrix or sparse slice into a dense 2D array using float32 views when possible."""
    if sp.issparse(mat):
        arr = np.asarray(mat.toarray())
        if arr.dtype in (np.float32, np.float64):
            return arr
        return np.asarray(arr, dtype=np.float32)
    arr = np.asarray(mat)
    if arr.dtype in (np.float32, np.float64):
        return arr
    return np.asarray(arr, dtype=np.float32)


def _to_sparse_if_nan_free(arr: np.ndarray, *, label: str) -> Any:
    """Convert *arr* to CSR float32 unless NaNs are present, warning and keeping dense to preserve NaNs."""
    arr_f32 = np.asarray(arr, dtype=np.float32)
    if np.isnan(arr_f32).any():
        msg = (
            f"dataframe_to_anndata(sparse_x=True): {label} contains NaN values; "
            "keeping dense float32 storage to preserve NaNs instead of converting "
            "NaNs to zero in CSR."
        )
        warnings.warn(msg, RuntimeWarning, stacklevel=3)
        log_warn("IRIS-Viewer", "AnnData", msg)
        return arr_f32
    return sp.csr_matrix(arr_f32, dtype=np.float32)


def _has_multiblock_pixel_metadata(
    obs_or_df: Optional[pd.DataFrame],
    iris_meta: Any,
) -> bool:
    """Return True when per-row pixel columns or per-block pixel sizes exist."""
    if isinstance(iris_meta, Mapping) and iris_meta.get("block_pixel_size_um"):
        return True
    if obs_or_df is None or not isinstance(obs_or_df, pd.DataFrame):
        return False
    cols = set(obs_or_df.columns)
    if {"voron_x_px", "voron_y_px"}.issubset(cols):
        return True
    if "pixel_size_um" in cols:
        vals = pd.to_numeric(obs_or_df["pixel_size_um"], errors="coerce")
        if bool((np.isfinite(vals) & (vals > 0.0)).any()):
            return True
    attrs = getattr(obs_or_df, "attrs", {}) or {}
    if isinstance(attrs.get("block_pixel_size_um"), Mapping) and attrs.get("block_pixel_size_um"):
        return True
    return False


def _lookup_block_mpp_safe(block_id: str, block_map: Mapping[str, Any]) -> Optional[float]:
    """Resolve positive finite ``µm/px`` scale factor for *block_id* when present."""
    b_clean = str(block_id or "").strip()
    if not b_clean:
        return None
    raw: Any = None
    if b_clean in block_map:
        raw = block_map[b_clean]
    else:
        low_map = {str(k).strip().lower(): v for k, v in block_map.items()}
        b_low = b_clean.lower()
        if b_low in low_map:
            raw = low_map[b_low]
        elif len(b_low) >= 1 and b_low[0] in low_map:
            raw = low_map[b_low[0]]
    if raw is None:
        return None
    try:
        val = float(raw)
    except (TypeError, ValueError):
        return None
    return val if (np.isfinite(val) and val > 0.0) else None


def _convert_um_coords_to_px(
    df_or_obs: Optional[pd.DataFrame],
    pos_x_um: np.ndarray,
    pos_y_um: np.ndarray,
    fallback_mpp: Optional[float],
    *,
    block_pixel_size_um: Optional[Mapping[str, Any]] = None,
    prefer_row_metadata: bool = True,
) -> Tuple[np.ndarray, np.ndarray, bool]:
    """Convert ``µm`` coordinates to core-local pixels, preferring multi-block metadata."""
    n = len(pos_x_um)
    out_x = np.array(pos_x_um, dtype=np.float64, copy=True)
    out_y = np.array(pos_y_um, dtype=np.float64, copy=True)
    resolved = np.zeros(n, dtype=bool)

    if prefer_row_metadata and isinstance(df_or_obs, pd.DataFrame) and n == len(df_or_obs):
        cols = set(df_or_obs.columns)
        if {"voron_x_px", "voron_y_px"}.issubset(cols):
            vx = pd.to_numeric(df_or_obs["voron_x_px"], errors="coerce").to_numpy(
                dtype=np.float64
            )
            vy = pd.to_numeric(df_or_obs["voron_y_px"], errors="coerce").to_numpy(
                dtype=np.float64
            )
            ok_v = np.isfinite(vx) & np.isfinite(vy)
            if ok_v.any():
                out_x[ok_v] = vx[ok_v]
                out_y[ok_v] = vy[ok_v]
                resolved |= ok_v

        if not resolved.all() and "pixel_size_um" in cols:
            rmpp = pd.to_numeric(df_or_obs["pixel_size_um"], errors="coerce").to_numpy(
                dtype=np.float64
            )
            ok_m = (~resolved) & np.isfinite(rmpp) & (rmpp > 0.0)
            if ok_m.any():
                out_x[ok_m] = out_x[ok_m] / rmpp[ok_m]
                out_y[ok_m] = out_y[ok_m] / rmpp[ok_m]
                resolved |= ok_m

        eff_bmap = block_pixel_size_um
        if not eff_bmap:
            attrs = getattr(df_or_obs, "attrs", {}) or {}
            if isinstance(attrs.get("block_pixel_size_um"), Mapping):
                eff_bmap = attrs["block_pixel_size_um"]
        if not resolved.all() and isinstance(eff_bmap, Mapping) and eff_bmap:
            b_col = next(
                (c for c in ("block_id", "Image", "core_id") if c in cols),
                None,
            )
            if b_col is not None:
                b_vals = (
                    df_or_obs[b_col]
                    .astype(object)
                    .where(df_or_obs[b_col].notna(), "")
                    .astype(str)
                )
                bmpp_arr = np.full(n, np.nan, dtype=np.float64)
                for uniq_b in b_vals.unique():
                    bm = _lookup_block_mpp_safe(uniq_b, eff_bmap)
                    if bm is not None:
                        bmpp_arr[(b_vals == uniq_b).to_numpy()] = bm
                ok_b = (~resolved) & np.isfinite(bmpp_arr) & (bmpp_arr > 0.0)
                if ok_b.any():
                    out_x[ok_b] = out_x[ok_b] / bmpp_arr[ok_b]
                    out_y[ok_b] = out_y[ok_b] / bmpp_arr[ok_b]
                    resolved |= ok_b

    if (
        not resolved.all()
        and fallback_mpp is not None
        and np.isfinite(fallback_mpp)
        and fallback_mpp > 0.0
    ):
        rem = ~resolved
        f_mpp = float(fallback_mpp)
        out_x[rem] = out_x[rem] / f_mpp
        out_y[rem] = out_y[rem] / f_mpp
        resolved |= rem

    if n == 0:
        has_fb = (
            fallback_mpp is not None and np.isfinite(fallback_mpp) and fallback_mpp > 0.0
        )
        return out_x, out_y, bool(has_fb)
    if not resolved.all():
        return (
            np.array(pos_x_um, dtype=np.float64, copy=True),
            np.array(pos_y_um, dtype=np.float64, copy=True),
            False,
        )
    return out_x, out_y, True


def _resolve_anndata_coord_conversion(
    iris_uns: Any,
    coordinate_units: str,
    microns_per_pixel: Optional[float],
    detected_unit: str,
    *,
    obs_df: Optional[pd.DataFrame] = None,
) -> Tuple[str, Optional[float]]:
    """Resolve effective coordinate unit (``'px'`` or ``'um'``) and positive microns_per_pixel."""
    unit_req = _normalize_coordinate_unit_arg(coordinate_units)
    uns_unit: Optional[str] = None
    if isinstance(iris_uns, Mapping):
        raw_u = iris_uns.get("coordinate_units")
        if raw_u is not None and str(raw_u).strip():
            try:
                norm_u = _normalize_coordinate_unit_arg(str(raw_u))
                if norm_u in ("px", "um"):
                    uns_unit = norm_u
            except ValueError:
                uns_unit = None

    effective_unit = unit_req if unit_req != "auto" else (uns_unit or detected_unit)
    has_multiblock = _has_multiblock_pixel_metadata(obs_df, iris_uns)

    eff_mpp: Optional[float] = None
    if microns_per_pixel is not None:
        val = float(microns_per_pixel)
        if np.isfinite(val) and val > 0.0:
            eff_mpp = val
    elif isinstance(iris_uns, Mapping) and not has_multiblock:
        raw_mpp = iris_uns.get("microns_per_pixel")
        if raw_mpp is not None:
            try:
                val = float(raw_mpp)
                if np.isfinite(val) and val > 0.0:
                    eff_mpp = val
            except (TypeError, ValueError):
                pass
        if eff_mpp is None and bool(iris_uns.get("scale_calibrated", False)):
            raw_sf = iris_uns.get("scale_factor")
            if raw_sf is not None:
                try:
                    val = float(raw_sf)
                    if np.isfinite(val) and val > 0.0:
                        if effective_unit == "um" and abs(val - 1.0) <= 1e-9:
                            eff_mpp = None
                        else:
                            eff_mpp = val
                except (TypeError, ValueError):
                    pass

    return effective_unit, eff_mpp


def anndata_to_dataframe(
    adata: Any,
    *,
    include_markers: bool = True,
    markers: Optional[Sequence[str]] = None,
    max_dense_markers: Optional[int] = None,
    layer: Optional[str] = None,
    coordinate_units: str = "auto",
    microns_per_pixel: Optional[float] = None,
) -> pd.DataFrame:
    """Convert an ``AnnData`` object into a canonical IRIS ``pd.DataFrame``.

    When ``include_markers=False``, ``adata.X`` and ``adata.layers`` are never
    accessed or densified. Coordinates fall back to ``adata.obsm['spatial']``
    and ``cell_type`` resolves across aliases as well as ``leiden``, ``louvain``,
    and ``cluster``. Supports ``coordinate_units`` (``'auto'``, ``'px'``, ``'um'``)
    and ``microns_per_pixel`` normalization into canonical 0-based image pixels.
    """
    if isinstance(adata, pd.DataFrame):
        return adata.copy()
    if not is_anndata(adata):
        raise TypeError(f"Expected AnnData or DataFrame, got {type(adata).__name__}")

    n_obs = int(adata.n_obs)
    out = pd.DataFrame(index=np.arange(n_obs, dtype=np.int64))

    for col in adata.obs.columns:
        col_name = str(col)
        series = adata.obs[col]
        if isinstance(series.dtype, pd.CategoricalDtype):
            norm_cat = _normalize_categorical_series(
                series,
                strip=False,
                empty_or_na_word_to_nan=False,
                clean_sample_suffixes=False,
            )
            out[col_name] = norm_cat.array
        elif isinstance(series.dtype, pd.BooleanDtype):
            out[col_name] = series.fillna(False).to_numpy(dtype=bool)
        elif isinstance(series.dtype, pd.StringDtype) or series.dtype == object:
            pos_ser = pd.Series(series.array, index=out.index)
            out[col_name] = _transform_string_series_fast(
                pos_ser,
                col_name=col_name,
                strip=False,
                empty_or_na_word_to_nan=False,
                clean_sample_suffixes=False,
                na_to_empty_if_object=False,
                force_preserve_categorical=False,
            )
        else:
            out[col_name] = series.to_numpy()

    if COL_SAMPLE not in out.columns:
        sample_src = _find_df_col(out, SAMPLE_COLUMN_CANDIDATES)
        if sample_src is not None:
            out[COL_SAMPLE] = _clean_sample_series(out[sample_src])

    sample_col_ser = out[COL_SAMPLE] if COL_SAMPLE in out.columns else None
    if n_obs == 0:
        out[COL_CELL_ID] = pd.Series(dtype=np.int64)
    elif COL_CELL_ID in out.columns:
        out[COL_CELL_ID] = _resolve_canonical_cell_ids(out[COL_CELL_ID], sample_col_ser, n_obs)
    else:
        id_src = _find_df_col(out, CELL_ID_ALIASES, numeric_only=True)
        raw_id_ser = out[id_src] if id_src is not None else None
        out[COL_CELL_ID] = _resolve_canonical_cell_ids(raw_id_ser, sample_col_ser, n_obs)

    x_det, y_det, detected_unit = detect_coordinate_columns_and_unit(out)
    spatial_coords = _extract_spatial_from_adata(adata, n_obs)
    if COL_X not in out.columns:
        if x_det is not None:
            out[COL_X] = pd.to_numeric(out[x_det], errors="coerce").to_numpy(dtype=np.float64)
        elif spatial_coords is not None:
            out[COL_X] = spatial_coords[:, 0].astype(np.float64)
    if COL_Y not in out.columns:
        if y_det is not None:
            out[COL_Y] = pd.to_numeric(out[y_det], errors="coerce").to_numpy(dtype=np.float64)
        elif spatial_coords is not None:
            out[COL_Y] = spatial_coords[:, 1].astype(np.float64)

    iris_uns = getattr(adata, "uns", {}).get("iris")
    already_conv_uns = (
        bool(iris_uns.get("coordinates_converted_from_um", False))
        if isinstance(iris_uns, Mapping)
        else False
    )
    effective_unit, eff_mpp = _resolve_anndata_coord_conversion(
        iris_uns, coordinate_units, microns_per_pixel, detected_unit, obs_df=out
    )
    converted_from_um = False
    if (
        not already_conv_uns
        and effective_unit == "um"
        and eff_mpp is not None
        and eff_mpp > 0.0
        and COL_X in out.columns
        and COL_Y in out.columns
    ):
        raw_x = pd.to_numeric(out[COL_X], errors="coerce").to_numpy(dtype=np.float64)
        raw_y = pd.to_numeric(out[COL_Y], errors="coerce").to_numpy(dtype=np.float64)
        bmap = iris_uns.get("block_pixel_size_um") if isinstance(iris_uns, Mapping) else None
        conv_x, conv_y, did_conv = _convert_um_coords_to_px(
            out,
            raw_x,
            raw_y,
            eff_mpp,
            block_pixel_size_um=bmap if isinstance(bmap, Mapping) else None,
        )
        if did_conv:
            out[COL_X] = conv_x
            out[COL_Y] = conv_y
            converted_from_um = True

    if COL_CELL_TYPE not in out.columns:
        ct_src = _find_cell_type_column(out, include_cluster_fallbacks=True)
        if ct_src is not None:
            raw_ct = out[ct_src]
            out[COL_CELL_TYPE] = _transform_string_series_fast(
                raw_ct,
                col_name=COL_CELL_TYPE,
                strip=True,
                empty_or_na_word_to_nan=True,
                clean_sample_suffixes=False,
                na_to_empty_if_object=False,
                force_preserve_categorical=True,
            )

    if isinstance(iris_uns, Mapping):
        out.attrs.update(iris_uns)
    if converted_from_um:
        out.attrs["coordinate_units"] = "px"
        out.attrs["coordinates_converted_from_um"] = True
    elif effective_unit == "um" and not already_conv_uns:
        out.attrs["coordinate_units"] = "um"

    if not include_markers:
        return out

    col_indices, sel_names = _select_marker_indices(adata, markers, max_dense_markers)
    if not col_indices:
        return out

    sub = adata[:, col_indices]
    if layer is not None:
        if layer in sub.layers:
            mat = sub.layers[layer]
        elif layer == "X":
            mat = sub.X
        else:
            raise KeyError(
                f"Requested layer {layer!r} not found in AnnData layers: {list(adata.layers.keys())}"
            )
    else:
        mat = sub.X

    dense_blocks: List[pd.DataFrame] = [out]
    x_arr = _matrix_slice_to_dense(mat)
    x_cols_new = [m for m in sel_names if m not in out.columns]
    if x_cols_new:
        keep_pos = [i for i, m in enumerate(sel_names) if m not in out.columns]
        dense_blocks.append(
            pd.DataFrame(x_arr[:, keep_pos], index=out.index, columns=x_cols_new)
        )

    layer_valid_map = (
        iris_uns.get("layer_valid_markers") if isinstance(iris_uns, Mapping) else None
    )
    if layer is None and hasattr(sub, "layers"):
        for comp_layer, suffix in _COMPARTMENT_LAYER_SUFFIXES:
            if comp_layer not in sub.layers:
                continue
            valid_markers_set: Optional[set[str]] = None
            if isinstance(layer_valid_map, Mapping) and comp_layer in layer_valid_map:
                raw_valid = layer_valid_map[comp_layer]
                if raw_valid is not None:
                    valid_markers_set = {str(v) for v in raw_valid}
            comp_arr = _matrix_slice_to_dense(sub.layers[comp_layer])
            comp_cols: List[str] = []
            comp_pos: List[int] = []
            for j, m in enumerate(sel_names):
                col_name = f"{m}{suffix}"
                if col_name in out.columns:
                    continue
                if valid_markers_set is not None and m not in valid_markers_set:
                    continue
                if comp_arr.shape[0] > 0 and np.all(np.isnan(comp_arr[:, j])):
                    continue
                comp_cols.append(col_name)
                comp_pos.append(j)
            if comp_cols:
                dense_blocks.append(
                    pd.DataFrame(comp_arr[:, comp_pos], index=out.index, columns=comp_cols)
                )

    if len(dense_blocks) == 1:
        return out
    result = pd.concat(dense_blocks, axis=1)
    if isinstance(iris_uns, Mapping):
        result.attrs.update(iris_uns)
    if converted_from_um:
        result.attrs["coordinate_units"] = "px"
        result.attrs["coordinates_converted_from_um"] = True
    elif effective_unit == "um" and not already_conv_uns:
        result.attrs["coordinate_units"] = "um"
    return result


def _build_unique_obs_names(df: pd.DataFrame) -> pd.Index:
    """Create unique string observation names preserving non-default string indices."""
    n_rows = len(df)
    if n_rows == 0:
        return pd.Index([], dtype=object, name=None)
    if not isinstance(df.index, pd.RangeIndex):
        try:
            has_na = bool(df.index.hasnans)
            if not has_na:
                stripped = pd.Index(df.index.astype(str).str.strip(), dtype=object, name=None)
                if stripped.is_unique and not bool((stripped == "").any()):
                    return stripped
        except Exception:
            pass
    return pd.Index(pd.RangeIndex(n_rows).astype(str), dtype=object, name=None)


def dataframe_to_anndata(
    df: pd.DataFrame,
    *,
    markers: Optional[Sequence[str]] = None,
    sample_col: Optional[str] = None,
    cell_type_col: Optional[str] = None,
    sparse_x: bool = False,
    spatial_connectivities: Optional[Any] = None,
    spatial_distances: Optional[Any] = None,
    uns: Optional[Mapping[str, Any]] = None,
    modality: str = "protein",
) -> "ad.AnnData":
    """Convert an IRIS single-cell ``pd.DataFrame`` into a Scanpy/Squidpy ``AnnData``."""
    if is_anndata(df):
        return df.copy()
    if not isinstance(df, pd.DataFrame):
        raise TypeError(f"Expected pd.DataFrame, got {type(df).__name__}")

    ad = _get_anndata()
    n_obs = len(df)

    resolved_sample = (
        sample_col
        if (sample_col is not None and sample_col in df.columns)
        else _find_df_col(df, SAMPLE_COLUMN_CANDIDATES)
    )
    resolved_x, resolved_y, _ = detect_coordinate_columns_and_unit(df)
    resolved_id = _find_df_col(df, CELL_ID_ALIASES, numeric_only=True)
    resolved_ct = (
        cell_type_col
        if (cell_type_col is not None and cell_type_col in df.columns)
        else _find_cell_type_column(df, include_cluster_fallbacks=True)
    )

    excluded = [c for c in (resolved_sample, resolved_x, resolved_y, resolved_id, resolved_ct) if c]
    selected_markers, source_map, consumed_cols = _detect_markers_and_columns(
        df, markers=markers, excluded_cols=excluded
    )

    if selected_markers:
        mat_cols = [source_map[m] for m in selected_markers]
        if all(
            pd.api.types.is_numeric_dtype(df[c].dtype)
            and not pd.api.types.is_bool_dtype(df[c].dtype)
            for c in mat_cols
        ):
            x_dense = df[mat_cols].to_numpy(dtype=np.float32, copy=True)
        else:
            x_dense = (
                df[mat_cols]
                .apply(pd.to_numeric, errors="coerce")
                .to_numpy(dtype=np.float32, copy=True)
            )
        if sparse_x:
            x_mat: Any = _to_sparse_if_nan_free(x_dense, label="X")
        else:
            x_mat = x_dense
    else:
        if sparse_x:
            x_mat = sp.csr_matrix((n_obs, 0), dtype=np.float32)
        else:
            x_mat = np.empty((n_obs, 0), dtype=np.float32)

    layers: Dict[str, Any] = {}
    layer_valid_markers: Dict[str, List[str]] = {}
    if selected_markers:
        col_set = {str(c) for c in df.columns}
        for comp_layer, suffix in _COMPARTMENT_LAYER_SUFFIXES:
            comp_cols = [f"{m}{suffix}" for m in selected_markers]
            if not any(c in col_set for c in comp_cols):
                continue
            comp_arr = np.full((n_obs, len(selected_markers)), np.nan, dtype=np.float32)
            measured_markers: List[str] = []
            for j, (marker_name, comp_col) in enumerate(zip(selected_markers, comp_cols)):
                if comp_col in col_set:
                    s_comp = df[comp_col]
                    if (
                        pd.api.types.is_numeric_dtype(s_comp.dtype)
                        and not pd.api.types.is_bool_dtype(s_comp.dtype)
                    ):
                        vals = s_comp.to_numpy(dtype=np.float32, copy=False)
                    else:
                        vals = pd.to_numeric(s_comp, errors="coerce").to_numpy(
                            dtype=np.float32
                        )
                    comp_arr[:, j] = vals
                    if n_obs == 0 or not np.all(np.isnan(vals)):
                        measured_markers.append(marker_name)
            if n_obs > 0 and not measured_markers:
                continue
            layer_valid_markers[comp_layer] = measured_markers
            if sparse_x:
                layers[comp_layer] = _to_sparse_if_nan_free(
                    comp_arr, label=f"layers[{comp_layer!r}]"
                )
            else:
                layers[comp_layer] = comp_arr

    obs_cols = [str(c) for c in df.columns if str(c) not in consumed_cols]
    obs_raw = df[obs_cols].copy(deep=False)
    obs_raw.columns = [str(c) for c in obs_raw.columns]

    if COL_SAMPLE not in obs_raw.columns and resolved_sample is not None:
        obs_raw[COL_SAMPLE] = _clean_sample_series(df[resolved_sample])
    sample_ser = obs_raw[COL_SAMPLE] if COL_SAMPLE in obs_raw.columns else None
    if n_obs == 0:
        obs_raw[COL_CELL_ID] = pd.Series(dtype=np.int64)
    elif COL_CELL_ID not in obs_raw.columns:
        raw_id_ser = df[resolved_id] if resolved_id is not None else None
        obs_raw[COL_CELL_ID] = _resolve_canonical_cell_ids(raw_id_ser, sample_ser, n_obs)
    else:
        obs_raw[COL_CELL_ID] = _resolve_canonical_cell_ids(
            obs_raw[COL_CELL_ID], sample_ser, n_obs
        )

    spatial_arr: Optional[np.ndarray] = None
    if resolved_x is not None and resolved_y is not None:
        px = pd.to_numeric(df[resolved_x], errors="coerce").to_numpy(dtype=np.float64)
        py = pd.to_numeric(df[resolved_y], errors="coerce").to_numpy(dtype=np.float64)
        obs_raw[COL_X] = px
        obs_raw[COL_Y] = py
        spatial_arr = np.column_stack([px, py]).astype(np.float64)

    if COL_CELL_TYPE not in obs_raw.columns and resolved_ct is not None:
        raw_ct = df[resolved_ct]
        obs_raw[COL_CELL_TYPE] = _transform_string_series_fast(
            raw_ct,
            col_name=COL_CELL_TYPE,
            strip=True,
            empty_or_na_word_to_nan=False,
            clean_sample_suffixes=False,
            na_to_empty_if_object=False,
            force_preserve_categorical=True,
        )

    obs_raw.index = _build_unique_obs_names(df)
    obs_clean = sanitize_df_for_h5ad(obs_raw)

    var_df = pd.DataFrame(
        {
            "marker": selected_markers,
            "modality": [str(modality)] * len(selected_markers),
        },
        index=pd.Index(selected_markers, dtype=object, name=None),
    )
    var_clean = sanitize_df_for_h5ad(var_df)

    obsm: Dict[str, Any] = {}
    if spatial_arr is not None:
        obsm["spatial"] = spatial_arr

    obsp: Dict[str, Any] = {}
    if spatial_connectivities is not None:
        obsp["spatial_connectivities"] = (
            spatial_connectivities
            if sp.issparse(spatial_connectivities)
            else sp.csr_matrix(spatial_connectivities)
        )
    if spatial_distances is not None:
        obsp["spatial_distances"] = (
            spatial_distances
            if sp.issparse(spatial_distances)
            else sp.csr_matrix(spatial_distances)
        )

    attrs = getattr(df, "attrs", {}) or {}
    iris_meta: Dict[str, Any] = {
        "schema_version": IRIS_ANNDATA_SCHEMA_VERSION,
        "scale_factor": float(attrs.get("scale_factor", 1.0)),
        "scale_calibrated": bool(attrs.get("scale_calibrated", False)),
        "markers": list(selected_markers),
        "modality": str(modality),
    }
    for opt_k in ("coordinate_units", "coordinates_converted_from_um", "block_pixel_size_um"):
        if opt_k in attrs:
            iris_meta[opt_k] = attrs[opt_k]
    if layer_valid_markers:
        iris_meta["layer_valid_markers"] = layer_valid_markers
    uns_dict: Dict[str, Any] = dict(uns) if uns is not None else {}
    existing_iris = uns_dict.get("iris")
    if isinstance(existing_iris, Mapping):
        merged_iris = dict(iris_meta)
        merged_iris.update(existing_iris)
        uns_dict["iris"] = merged_iris
    else:
        uns_dict["iris"] = iris_meta

    return ad.AnnData(
        X=x_mat,
        obs=obs_clean,
        var=var_clean,
        layers=layers or None,
        obsm=obsm or None,
        obsp=obsp or None,
        uns=uns_dict,
    )


def sync_dataframe_to_anndata(
    adata: Optional[Any],
    df: pd.DataFrame,
    *,
    markers: Optional[Sequence[str]] = None,
) -> "ad.AnnData":
    """Update ``adata.obs`` and ``adata.obsm['spatial']`` from *df* without densifying ``X``.

    Falls back to ``dataframe_to_anndata`` when *adata* is ``None``, not an
    ``AnnData`` instance, or has a different observation count than *df*.
    """
    if adata is None or not is_anndata(adata) or int(adata.n_obs) != len(df):
        return dataframe_to_anndata(df, markers=markers)

    var_names_set = {str(v) for v in adata.var_names}
    if markers is not None:
        var_names_set.update(str(m) for m in markers)
    skip_cols = set(var_names_set)
    for m in var_names_set:
        for stat in INTENSITY_STAT_PRIORITY:
            skip_cols.add(f"{m}_{stat}")
        for _layer_name, suffix in _COMPARTMENT_LAYER_SUFFIXES:
            skip_cols.add(f"{m}{suffix}")

    obs_updated = adata.obs.copy(deep=False)
    for col in df.columns:
        col_str = str(col)
        if col_str in skip_cols:
            continue
        col_ser = df[col]
        obs_updated[col_str] = (
            col_ser.array
            if isinstance(col_ser.dtype, pd.CategoricalDtype)
            else col_ser.to_numpy()
        )

    if COL_CELL_ID in obs_updated.columns:
        sample_ser = obs_updated[COL_SAMPLE] if COL_SAMPLE in obs_updated.columns else None
        obs_updated[COL_CELL_ID] = _resolve_canonical_cell_ids(
            obs_updated[COL_CELL_ID], sample_ser, len(obs_updated)
        )

    x_col, y_col, _ = detect_coordinate_columns_and_unit(df)
    if x_col is not None and y_col is not None:
        px = pd.to_numeric(df[x_col], errors="coerce").to_numpy(dtype=np.float64)
        py = pd.to_numeric(df[y_col], errors="coerce").to_numpy(dtype=np.float64)
        obs_updated[COL_X] = px
        obs_updated[COL_Y] = py
        adata.obsm["spatial"] = np.column_stack([px, py]).astype(np.float64)

    orig_names = _index_as_str_list_fast(adata.obs_names)
    obs_clean = sanitize_df_for_h5ad(obs_updated)
    obs_clean.index = orig_names
    adata.obs = obs_clean

    attrs = getattr(df, "attrs", {}) or {}
    iris_uns = adata.uns.get("iris")
    if not isinstance(iris_uns, dict):
        iris_uns = dict(iris_uns) if isinstance(iris_uns, Mapping) else {}
    iris_uns.setdefault("schema_version", IRIS_ANNDATA_SCHEMA_VERSION)
    if "scale_factor" in attrs:
        iris_uns["scale_factor"] = float(attrs["scale_factor"])
    if "scale_calibrated" in attrs:
        iris_uns["scale_calibrated"] = bool(attrs["scale_calibrated"])
    if "markers" not in iris_uns:
        iris_uns["markers"] = [str(v) for v in adata.var_names]
    iris_uns.setdefault("modality", "protein")
    adata.uns["iris"] = iris_uns
    return adata


def read_spatial_anndata(
    path: Union[str, Path],
    *,
    coordinate_units: str = "auto",
    microns_per_pixel: Optional[float] = None,
) -> "ad.AnnData":
    """Read an ``.h5ad`` file into memory using lazy OpenMP-safe ``anndata`` import.

    Respects ``adata.uns['iris'].get('coordinate_units')`` and optional
    ``coordinate_units`` / ``microns_per_pixel`` overrides, converting micrometer
    coordinates into canonical 0-based image pixels when calibrated.
    """
    in_path = Path(path)
    if not in_path.exists():
        raise FileNotFoundError(f"AnnData file not found: {in_path}")
    unit_req = _normalize_coordinate_unit_arg(coordinate_units)
    ad = _get_anndata()
    adata = ad.read_h5ad(in_path)

    iris_uns = adata.uns.get("iris") if hasattr(adata, "uns") else None
    already_conv = (
        bool(iris_uns.get("coordinates_converted_from_um", False))
        if isinstance(iris_uns, Mapping)
        else False
    )
    x_det, y_det, detected_unit = detect_coordinate_columns_and_unit(adata.obs)
    effective_unit, eff_mpp = _resolve_anndata_coord_conversion(
        iris_uns, unit_req, microns_per_pixel, detected_unit, obs_df=adata.obs
    )
    if not already_conv and effective_unit == "um" and eff_mpp is not None and eff_mpp > 0.0:
        x_src_col = COL_X if COL_X in adata.obs.columns else x_det
        y_src_col = COL_Y if COL_Y in adata.obs.columns else y_det
        bmap = iris_uns.get("block_pixel_size_um") if isinstance(iris_uns, Mapping) else None
        did_conv = False
        if x_src_col is not None and y_src_col is not None:
            raw_x = pd.to_numeric(adata.obs[x_src_col], errors="coerce").to_numpy(dtype=np.float64)
            raw_y = pd.to_numeric(adata.obs[y_src_col], errors="coerce").to_numpy(dtype=np.float64)
            conv_x, conv_y, did_conv = _convert_um_coords_to_px(
                adata.obs,
                raw_x,
                raw_y,
                eff_mpp,
                block_pixel_size_um=bmap if isinstance(bmap, Mapping) else None,
            )
            if did_conv:
                adata.obs[COL_X] = conv_x
                adata.obs[COL_Y] = conv_y
                for sp_key in ("spatial", "X_spatial"):
                    if hasattr(adata, "obsm") and sp_key in adata.obsm:
                        arr = np.array(adata.obsm[sp_key], dtype=np.float64, copy=True)
                        if arr.ndim == 2 and arr.shape[0] == len(conv_x) and arr.shape[1] >= 2:
                            arr[:, 0] = conv_x
                            arr[:, 1] = conv_y
                            adata.obsm[sp_key] = arr
        else:
            for sp_key in ("spatial", "X_spatial"):
                if hasattr(adata, "obsm") and sp_key in adata.obsm:
                    arr = np.array(adata.obsm[sp_key], dtype=np.float64, copy=True)
                    if arr.ndim == 2 and arr.shape[1] >= 2:
                        cx, cy, c_ok = _convert_um_coords_to_px(
                            adata.obs,
                            arr[:, 0],
                            arr[:, 1],
                            eff_mpp,
                            block_pixel_size_um=bmap if isinstance(bmap, Mapping) else None,
                        )
                        if c_ok:
                            arr[:, 0] = cx
                            arr[:, 1] = cy
                            adata.obsm[sp_key] = arr
                            did_conv = True

        if did_conv:
            iris_dict = dict(iris_uns) if isinstance(iris_uns, Mapping) else {}
            iris_dict.setdefault("schema_version", IRIS_ANNDATA_SCHEMA_VERSION)
            iris_dict["coordinate_units"] = "px"
            iris_dict["coordinates_converted_from_um"] = True
            if (
                microns_per_pixel is not None
                and np.isfinite(microns_per_pixel)
                and float(microns_per_pixel) > 0.0
            ):
                iris_dict["scale_factor"] = float(eff_mpp)
                iris_dict["scale_calibrated"] = True
            adata.uns["iris"] = iris_dict
    elif effective_unit == "um" and isinstance(iris_uns, Mapping) and not already_conv:
        iris_dict = dict(iris_uns)
        iris_dict.setdefault("coordinate_units", "um")
        adata.uns["iris"] = iris_dict

    return adata


def write_spatial_anndata(
    data: Any,
    path: Union[str, Path],
    **kwargs: Any,
) -> Path:
    """Write an ``AnnData`` or ``pd.DataFrame`` safely to ``.h5ad``."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    compression = kwargs.pop("compression", None)

    if is_anndata(data):
        to_save = data.copy()
        orig_obs_names = _index_as_str_list_fast(to_save.obs_names)
        orig_var_names = _index_as_str_list_fast(to_save.var_names)
        obs_clean = sanitize_df_for_h5ad(to_save.obs)
        obs_clean.index = orig_obs_names
        var_clean = sanitize_df_for_h5ad(to_save.var)
        var_clean.index = orig_var_names
        to_save.obs = obs_clean
        to_save.var = var_clean
        if "iris" not in to_save.uns or not isinstance(to_save.uns["iris"], Mapping):
            to_save.uns["iris"] = {
                "schema_version": IRIS_ANNDATA_SCHEMA_VERSION,
                "scale_factor": 1.0,
                "scale_calibrated": False,
                "markers": [str(v) for v in to_save.var_names],
                "modality": "transcriptomics" if sp.issparse(to_save.X) else "protein",
            }
    elif isinstance(data, pd.DataFrame):
        to_save = dataframe_to_anndata(data, **kwargs)
    else:
        raise TypeError(f"Unsupported data type for .h5ad export: {type(data).__name__}")

    if compression is not None:
        to_save.write_h5ad(out_path, compression=compression)
    else:
        to_save.write_h5ad(out_path)
    return out_path


__all__ = [
    "IRIS_ANNDATA_SCHEMA_VERSION",
    "is_anndata",
    "sanitize_df_for_h5ad",
    "anndata_to_dataframe",
    "dataframe_to_anndata",
    "sync_dataframe_to_anndata",
    "read_spatial_anndata",
    "write_spatial_anndata",
]
