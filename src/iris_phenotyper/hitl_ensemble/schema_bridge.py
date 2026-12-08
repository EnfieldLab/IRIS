"""Schema Bridge & Cohort Ingestion.

Bridges IRIS feature-extraction tables, raw multiplexed single-cell tables,
prior marker knowledge matrices, gating hierarchies, and external files into
canonical HITL ensemble DataFrames.
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from iris_common.schema import (
    CELL_ID_ALIASES,
    CELL_TYPE_ALIASES,
    INTENSITY_STAT_PRIORITY,
    SAMPLE_COLUMN_CANDIDATES,
    X_COORD_ALIASES,
    Y_COORD_ALIASES,
    resolve_marker_column,
)

from .config import (
    DEFAULT_EXCLUDED_FUNCTIONAL,
    GROUP_COL,
    MANUAL_GATING_COL,
    MORPHOLOGICAL_FEATURES,
    TECHNICAL_CHANNEL_ALIASES,
)

_METADATA_COLS_LOWER: frozenset[str] = frozenset(
    {s.lower() for s in (*CELL_ID_ALIASES, *X_COORD_ALIASES, *Y_COORD_ALIASES)}
    | {s.lower() for s in SAMPLE_COLUMN_CANDIDATES}
    | {s.lower() for s in CELL_TYPE_ALIASES}
    | {
        "annotated_region",
        "cluster",
        "clustername",
        "celltype",
        "verified_celltype",
        "cell_type_a",
        "hc_label",
        "is_high_confidence",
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
        "unique_region",
        "donor",
        "tissue",
        "pointnum",
        "tile_name",
        "unnamed: 0",
        "index",
        "level_0",
        "_source_row_idx",
        "_orig_object_number",
    }
)

_MORPH_COLS_LOWER: frozenset[str] = frozenset(
    {
        "area",
        "dilated_area",
        "annular_area",
        "nuclear_area",
        "cyto_area",
        "dna_amount",
        "integrated_dna",
        "voron_x",
        "voron_y",
        "sphericity",
        "elongation",
        "perimeter",
        "eccentricity",
        "solidity",
        "major_axis_length",
        "minor_axis_length",
        "orientation",
        "extent",
        "equivalent_diameter_area",
        "cellsize",
        "cell_size",
        "nc_area_ratio",
        "circularity",
        "compactness",
        "roundness",
    }
)

_META_PREFIXES: Tuple[str, ...] = (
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
    "unnamed:",
)

_META_SUFFIXES: Tuple[str, ...] = (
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

_TECH_ALIASES_LOWER: frozenset[str] = frozenset(
    {t.strip().lower() for t in TECHNICAL_CHANNEL_ALIASES}
)
_FUNC_ALIASES_LOWER: frozenset[str] = frozenset(
    {f.strip().lower().replace("-", "").replace("_", "") for f in DEFAULT_EXCLUDED_FUNCTIONAL}
)


def _find_col(
    df: pd.DataFrame,
    candidates: Sequence[str],
    *,
    numeric_only: Optional[bool] = None,
) -> Optional[str]:
    """Return the first column in ``df`` matching ``candidates`` (exact then case-insensitive)."""
    lower_map = {str(c).strip().lower(): str(c) for c in df.columns}
    for cand in candidates:
        matched: Optional[str] = None
        if cand in df.columns:
            matched = cand
        elif cand.lower() in lower_map:
            matched = lower_map[cand.lower()]
        if matched is None:
            continue
        if numeric_only is True and not pd.api.types.is_numeric_dtype(df[matched]):
            continue
        if numeric_only is False and pd.api.types.is_numeric_dtype(df[matched]):
            continue
        return matched
    return None


def _is_non_marker_column(col: str) -> bool:
    """Return True if ``col`` is metadata, morphology, prediction, or QC output."""
    low = str(col).strip().lower()
    if low in _METADATA_COLS_LOWER or low in _MORPH_COLS_LOWER:
        return True
    if low.startswith(_META_PREFIXES):
        return True
    if low.endswith(_META_SUFFIXES):
        return True
    if any(
        tok in low
        for tok in (
            "isnovel",
            "is_novel",
            "islowconf",
            "is_low_conf",
            "triage",
            "confidence",
            "nimbus_positivity",
            "dna_amount",
            "integrated_dna",
        )
    ):
        return True
    return False


def detect_available_markers(df: pd.DataFrame) -> List[str]:
    """Detect available biological/channel markers from raw or feature-extracted columns.

    Handles both raw marker columns (e.g., ``CD3``, ``CD4``) and IRIS feature
    extraction columns (e.g., ``CD3_mean``, ``CD4_mean``), while filtering out
    coordinates, IDs, morphology, and phenotyping/triage/QC metadata columns.
    """
    if df is None or df.empty and len(df.columns) == 0:
        return []

    stat_rank = {stat: i for i, stat in enumerate(INTENSITY_STAT_PRIORITY)}
    candidates: Dict[str, Tuple[int, int]] = {}
    order_counter = 0

    for col in df.columns:
        col_str = str(col)
        if not pd.api.types.is_numeric_dtype(df[col]):
            continue
        if pd.api.types.is_bool_dtype(df[col]):
            continue
        if _is_non_marker_column(col_str):
            continue
        if _COMPARTMENT_STAT_RE.match(col_str):
            continue

        m_stat = _STAT_SUFFIX_RE.match(col_str)
        if m_stat:
            base = m_stat.group("marker").strip()
            stat = m_stat.group("stat").lower()
            if not base or _is_non_marker_column(base):
                continue
            rank = stat_rank.get(stat, 99) + 1
        else:
            base = col_str.strip()
            rank = 0

        if base not in candidates:
            candidates[base] = (order_counter, rank)
            order_counter += 1
        else:
            prev_ord, prev_rank = candidates[base]
            if rank < prev_rank:
                candidates[base] = (prev_ord, rank)

    ordered = sorted(candidates.items(), key=lambda kv: kv[1][0])
    return [name for name, _ in ordered]


def classify_default_channel_roles(markers: Sequence[str]) -> Dict[str, str]:
    """Classify each marker as ``phenotyping``, ``functional_state``, or ``technical``."""
    roles: Dict[str, str] = {}
    for m in markers:
        name = str(m).strip()
        low = name.lower()
        norm = low.replace("-", "").replace("_", "").replace(" ", "")
        if (
            low in _TECH_ALIASES_LOWER
            or low.startswith(("dapi", "hoechst", "autofluorescen"))
            or low in {"tritc", "cy5", "af", "blank", "empty"}
        ):
            roles[name] = "technical"
        elif norm in _FUNC_ALIASES_LOWER:
            roles[name] = "functional_state"
        else:
            roles[name] = "phenotyping"
    return roles


def clean_cell_features(
    df: pd.DataFrame,
    markers: Optional[Sequence[str]] = None,
    morph_cols: Optional[Sequence[str]] = MORPHOLOGICAL_FEATURES,
) -> pd.DataFrame:
    """Clean marker intensities and morphological segmentation artefacts.

    - Clips negative marker intensities to 0 (background subtraction artefacts).
    - Repairs non-positive ``area``, out-of-range ``sphericity`` outside ``[0.01, 1.0]``,
      and impossible ``elongation`` outside ``[1.0, 25.0]``.
    """
    out = df.copy()
    if markers is None:
        markers = detect_available_markers(out)

    for m in markers:
        if m in out.columns:
            vals = pd.to_numeric(out[m], errors="coerce").fillna(0.0)
            out[m] = vals.clip(lower=0.0).astype(np.float64)

    morph_set = set(morph_cols or ())
    if "area" in morph_set and "area" in out.columns:
        area_s = pd.to_numeric(out["area"], errors="coerce")
        pos_areas = area_s[area_s > 0]
        med_area = float(pos_areas.median()) if len(pos_areas) > 0 else 100.0
        out["area"] = area_s.where(area_s > 0, med_area).astype(np.float64)

    if "sphericity" in morph_set and "sphericity" in out.columns:
        sph_s = pd.to_numeric(out["sphericity"], errors="coerce")
        valid_sph = sph_s[(sph_s > 0) & (sph_s <= 1.0)]
        med_sph = float(valid_sph.median()) if len(valid_sph) > 0 else 0.8
        out["sphericity"] = sph_s.fillna(med_sph).clip(lower=0.01, upper=1.0).astype(np.float64)

    if "elongation" in morph_set and "elongation" in out.columns:
        elo_s = pd.to_numeric(out["elongation"], errors="coerce")
        valid_elo = elo_s[(elo_s >= 1.0) & (elo_s <= 25.0)]
        med_elo = float(valid_elo.median()) if len(valid_elo) > 0 else 1.3
        out["elongation"] = (
            elo_s.where(elo_s >= 1.0, med_elo).fillna(med_elo).clip(upper=25.0).astype(np.float64)
        )

    return out


def _derive_morphology_columns(
    src_df: pd.DataFrame,
    out_df: pd.DataFrame,
) -> Dict[str, str]:
    """Resolve or derive ``area``, ``sphericity``, and ``elongation`` with safe fallbacks."""
    sources: Dict[str, str] = {}
    n_rows = len(src_df)

    area_col = _find_col(src_df, ("area", "cellSize", "cell_size"), numeric_only=True)
    if area_col is not None:
        area_vals = pd.to_numeric(src_df[area_col], errors="coerce").to_numpy(dtype=np.float64)
        sources["area"] = area_col
    else:
        area_vals = np.full(n_rows, 100.0, dtype=np.float64)
        sources["area"] = "default_fallback"
    out_df["area"] = area_vals

    perim_col = _find_col(src_df, ("perimeter",), numeric_only=True)
    ecc_col = _find_col(src_df, ("eccentricity",), numeric_only=True)
    maj_col = _find_col(src_df, ("major_axis_length",), numeric_only=True)
    min_col = _find_col(src_df, ("minor_axis_length",), numeric_only=True)

    sph_col = _find_col(src_df, ("sphericity",), numeric_only=True)
    if sph_col is not None:
        out_df["sphericity"] = pd.to_numeric(src_df[sph_col], errors="coerce").to_numpy(
            dtype=np.float64
        )
        sources["sphericity"] = sph_col
    elif area_col is not None and perim_col is not None:
        perim = pd.to_numeric(src_df[perim_col], errors="coerce").to_numpy(dtype=np.float64)
        sph = (4.0 * np.pi * area_vals) / np.maximum(perim ** 2, 1e-6)
        out_df["sphericity"] = np.clip(sph, 0.01, 1.0)
        sources["sphericity"] = f"derived:{area_col},{perim_col}"
    elif ecc_col is not None:
        ecc = pd.to_numeric(src_df[ecc_col], errors="coerce").to_numpy(dtype=np.float64)
        out_df["sphericity"] = np.sqrt(np.maximum(1.0 - ecc ** 2, 0.01))
        sources["sphericity"] = f"derived:{ecc_col}"
    else:
        out_df["sphericity"] = np.full(n_rows, 0.8, dtype=np.float64)
        sources["sphericity"] = "default_fallback"

    elo_col = _find_col(src_df, ("elongation",), numeric_only=True)
    if elo_col is not None:
        out_df["elongation"] = pd.to_numeric(src_df[elo_col], errors="coerce").to_numpy(
            dtype=np.float64
        )
        sources["elongation"] = elo_col
    elif maj_col is not None and min_col is not None:
        maj = pd.to_numeric(src_df[maj_col], errors="coerce").to_numpy(dtype=np.float64)
        min_ax = pd.to_numeric(src_df[min_col], errors="coerce").to_numpy(dtype=np.float64)
        elo = maj / np.maximum(min_ax, 1e-6)
        out_df["elongation"] = np.clip(elo, 1.0, 25.0)
        sources["elongation"] = f"derived:{maj_col},{min_col}"
    elif ecc_col is not None:
        ecc = pd.to_numeric(src_df[ecc_col], errors="coerce").to_numpy(dtype=np.float64)
        out_df["elongation"] = 1.0 / np.maximum(np.sqrt(np.maximum(1.0 - ecc ** 2, 1e-4)), 0.04)
        sources["elongation"] = f"derived:{ecc_col}"
    else:
        out_df["elongation"] = np.full(n_rows, 1.3, dtype=np.float64)
        sources["elongation"] = "default_fallback"

    return sources


def prepare_cohort_dataframe(
    df: pd.DataFrame,
    markers: Optional[Sequence[str]] = None,
    *,
    sample_col: Optional[str] = None,
    gating_col: Optional[str] = None,
    include_morphology: bool = True,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Normalize any IRIS or external single-cell DataFrame into the canonical HITL schema.

    Guarantees:
    - Unique contiguous int64 ``cell_id`` (``0..N-1`` when input lacks globally unique ``cell_id``),
      plus ``_source_row_idx`` and ``_orig_object_number`` (if ``ObjectNumber`` existed).
    - Sample column ``file`` (str), spatial coordinates ``voron_x`` / ``voron_y`` (float64),
      and optional manual gating column ``GROUP``.
    - Clean float64 ``<marker>`` columns resolved from raw or ``<marker>_mean`` columns.
    - Derived and cleaned ``area``, ``sphericity``, and ``elongation`` when
      ``include_morphology=True``.
    """
    if df is None:
        raise ValueError("Input DataFrame cannot be None.")

    n_rows = len(df)
    out = pd.DataFrame(index=np.arange(n_rows, dtype=np.int64))
    out["_source_row_idx"] = np.arange(n_rows, dtype=np.int64)

    orig_obj_col = _find_col(df, ("ObjectNumber", "object_number"), numeric_only=True)
    if orig_obj_col is not None:
        out["_orig_object_number"] = pd.to_numeric(df[orig_obj_col], errors="coerce").to_numpy()

    cell_id_regenerated = True
    if "cell_id" in df.columns:
        cid_num = pd.to_numeric(df["cell_id"], errors="coerce")
        if (
            n_rows > 0
            and cid_num.notna().all()
            and np.all(np.isfinite(cid_num.to_numpy(dtype=np.float64)))
            and np.all(np.floor(cid_num.to_numpy()) == cid_num.to_numpy())
            and cid_num.astype(np.int64).is_unique
        ):
            out["cell_id"] = cid_num.astype(np.int64).to_numpy()
            cell_id_regenerated = False
        elif n_rows == 0:
            out["cell_id"] = np.empty(0, dtype=np.int64)
            cell_id_regenerated = False
        else:
            out["cell_id"] = np.arange(n_rows, dtype=np.int64)
    else:
        out["cell_id"] = np.arange(n_rows, dtype=np.int64)

    # Sample identifier -> 'file'
    if sample_col is not None:
        if sample_col not in df.columns:
            raise ValueError(f"Requested sample_col {sample_col!r} not found in DataFrame.")
        resolved_sample_col = sample_col
    else:
        resolved_sample_col = _find_col(
            df,
            (
                "file",
                "sample_id",
                "Sample_ID",
                "Sample",
                "SampleName",
                "Sample_Name",
                "Image",
                "Core",
                "core",
                "TMA_Core",
                "filename",
                "sample",
                "image",
                "FOV",
                "fov",
            ),
        )

    if resolved_sample_col is not None:
        sample_series = df[resolved_sample_col].astype(object)
        sample_vals = np.array(
            [
                str(v).strip() if (v is not None and pd.notna(v) and str(v).strip()) else "Sample_1"
                for v in sample_series
            ],
            dtype=object,
        )
        out[GROUP_COL] = sample_vals
    else:
        out[GROUP_COL] = np.full(n_rows, "Sample_1", dtype=object)

    # Spatial coordinates -> 'voron_x', 'voron_y'
    x_col = _find_col(
        df,
        ("voron_x", "Pos_X", "pos_x", "centroid_x", "Centroid_X", "centroid-1", "x_cent", "x", "X"),
        numeric_only=True,
    )
    y_col = _find_col(
        df,
        ("voron_y", "Pos_Y", "pos_y", "centroid_y", "Centroid_Y", "centroid-0", "y_cent", "y", "Y"),
        numeric_only=True,
    )
    out["voron_x"] = (
        pd.to_numeric(df[x_col], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
        if x_col is not None
        else np.zeros(n_rows, dtype=np.float64)
    )
    out["voron_y"] = (
        pd.to_numeric(df[y_col], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
        if y_col is not None
        else np.zeros(n_rows, dtype=np.float64)
    )

    # Manual gating / ground truth -> 'GROUP'
    if gating_col is not None:
        if gating_col not in df.columns:
            raise ValueError(f"Requested gating_col {gating_col!r} not found in DataFrame.")
        resolved_gating_col: Optional[str] = gating_col
    else:
        resolved_gating_col = _find_col(
            df,
            ("GROUP", "CellType", "Verified_CellType", "cell_type", "Cluster"),
            numeric_only=False,
        )

    if resolved_gating_col is not None:
        grp_raw = df[resolved_gating_col].astype(object)
        out[MANUAL_GATING_COL] = np.array(
            [
                str(v).strip() if (v is not None and pd.notna(v) and str(v).strip()) else np.nan
                for v in grp_raw
            ],
            dtype=object,
        )

    # Marker intensities
    target_markers = (
        [str(m) for m in markers] if markers is not None else detect_available_markers(df)
    )
    if not target_markers:
        raise ValueError("No numeric marker columns detected or specified in DataFrame.")

    resolved_marker_cols: Dict[str, str] = {}
    missing_markers: List[str] = []
    for m in target_markers:
        src = resolve_marker_column(df, m, preferred_stat="mean")
        if src is None:
            missing_markers.append(m)
            continue
        resolved_marker_cols[m] = src
        vals = pd.to_numeric(df[src], errors="coerce").replace([np.inf, -np.inf], np.nan)
        out[m] = vals.fillna(0.0).to_numpy(dtype=np.float64)

    if missing_markers:
        raise ValueError(
            f"Missing requested marker columns in DataFrame: {missing_markers}. "
            f"Available columns: {list(df.columns)[:25]}"
        )

    # Morphology
    morph_sources: Dict[str, str] = {}
    if include_morphology:
        morph_sources = _derive_morphology_columns(df, out)

    # Preserve review / high-confidence metadata columns if already present
    passthrough_cols = (
        "is_high_confidence",
        "hc_label",
        "review_status",
        "human_label",
        "review_notes",
        "reviewed_round",
    )
    for col in passthrough_cols:
        if col in df.columns and col not in out.columns:
            out[col] = df[col].to_numpy()

    out = clean_cell_features(
        out,
        markers=target_markers,
        morph_cols=MORPHOLOGICAL_FEATURES if include_morphology else (),
    )

    unique_samples = sorted(pd.Series(out[GROUP_COL]).astype(str).unique().tolist())
    info: Dict[str, Any] = {
        "n_cells": int(n_rows),
        "markers": list(target_markers),
        "resolved_marker_cols": resolved_marker_cols,
        "sample_col_used": resolved_sample_col,
        "gating_col_used": resolved_gating_col,
        "has_gating_col": resolved_gating_col is not None,
        "has_spatial_coords": (x_col is not None and y_col is not None),
        "morphology_sources": morph_sources,
        "cell_id_regenerated": cell_id_regenerated,
        "had_orig_object_number": orig_obj_col is not None,
        "n_samples": len(unique_samples),
        "samples": unique_samples,
    }
    return out, info


def _coerce_prior_entry(val: Any) -> float:
    """Coerce a prior matrix cell entry to 1.0, 0.0, or np.nan."""
    if val is None or (isinstance(val, float) and np.isnan(val)) or pd.isna(val):
        return np.nan
    if isinstance(val, (bool, np.bool_)):
        return 1.0 if bool(val) else 0.0
    if isinstance(val, (int, float, np.integer, np.floating)):
        fval = float(val)
        if fval < 0:
            return np.nan
        return 1.0 if fval >= 0.5 else 0.0
    s = str(val).strip().lower()
    if s in {"", "nan", "na", "none", "ignore", "ignored", "irrelevant", "-1", "?"}:
        return np.nan
    if s in {"1", "1.0", "+", "pos", "positive", "true", "yes", "high"}:
        return 1.0
    if s in {"0", "0.0", "-", "neg", "negative", "false", "no", "low"}:
        return 0.0
    try:
        fval = float(s)
        if fval < 0:
            return np.nan
        return 1.0 if fval >= 0.5 else 0.0
    except ValueError:
        return np.nan


def load_prior_marker_info(
    source: Union[str, Path, pd.DataFrame],
    markers: Optional[Sequence[str]] = None,
    sheet_name: Optional[Union[str, int]] = None,
) -> pd.DataFrame:
    """Load and normalize a prior marker x cell type matrix (1.0, 0.0, np.nan)."""
    if isinstance(source, pd.DataFrame):
        raw = source.copy()
    else:
        path = Path(source)
        suffix = path.suffix.lower()
        if suffix in {".xlsx", ".xls"}:
            if sheet_name is None:
                with pd.ExcelFile(path) as xl:
                    target_sheet: Union[str, int] = (
                        "lineage" if "lineage" in xl.sheet_names else 0
                    )
                    raw = pd.read_excel(xl, sheet_name=target_sheet)
            else:
                raw = pd.read_excel(path, sheet_name=sheet_name)
        elif suffix in {".csv", ".tsv", ".txt"}:
            sep = "\t" if suffix == ".tsv" else ","
            raw = pd.read_csv(path, sep=sep)
        else:
            raise ValueError(f"Unsupported prior marker file format: {path.suffix}")

    idx_col = _find_col(
        raw, ("CellTypes", "CellType", "cell_types", "cell_type", "Phenotype", "label")
    )
    if idx_col is not None:
        raw = raw.set_index(idx_col)
    elif raw.index.name is None and len(raw.columns) > 0:
        first_col = raw.columns[0]
        if not pd.api.types.is_numeric_dtype(raw[first_col]):
            raw = raw.set_index(first_col)

    valid_cols = [c for c in raw.columns if not str(c).startswith("Unnamed")]
    prior = raw[valid_cols].copy()

    # Clean index labels
    idx_clean: List[str] = []
    keep_rows: List[bool] = []
    for idx_val in prior.index:
        if idx_val is None or pd.isna(idx_val) or str(idx_val).strip() == "":
            idx_clean.append("")
            keep_rows.append(False)
        else:
            idx_clean.append(str(idx_val).strip())
            keep_rows.append(True)
    prior.index = pd.Index(idx_clean, name="CellTypes")
    prior = prior.loc[keep_rows].copy()

    for col in prior.columns:
        prior[col] = [_coerce_prior_entry(v) for v in prior[col].tolist()]
        prior[col] = pd.to_numeric(prior[col], errors="coerce").astype(np.float64)

    prior = prior.dropna(how="all")
    prior.index.name = "CellTypes"
    if prior.index.has_duplicates:
        prior = prior[~prior.index.duplicated(keep="last")].copy()

    if markers is not None:
        col_lower = {str(c).strip().lower(): str(c) for c in prior.columns}
        selected: List[str] = []
        rename_map: Dict[str, str] = {}
        for m in markers:
            ms = str(m).strip()
            if ms in prior.columns:
                selected.append(ms)
            elif ms.lower() in col_lower:
                orig = col_lower[ms.lower()]
                selected.append(orig)
                rename_map[orig] = ms
        prior = prior[selected]
        if rename_map:
            prior = prior.rename(columns=rename_map)

    return prior


def save_prior_marker_info(prior: pd.DataFrame, path: Union[str, Path]) -> Path:
    """Persist a prior marker matrix to ``.xlsx`` (sheet ``lineage``) or ``.csv``."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df_out = prior.copy()
    df_out.index.name = "CellTypes"

    suffix = out_path.suffix.lower()
    if suffix in {".xlsx", ".xls"}:
        with pd.ExcelWriter(out_path, engine="openpyxl") as writer:
            df_out.to_excel(writer, sheet_name="lineage", index=True, index_label="CellTypes")
    else:
        df_out.to_csv(out_path, index=True, index_label="CellTypes")
    return out_path


def _resolve_rule_marker(marker_name: str, marker_lookup: Dict[str, str]) -> Optional[str]:
    """Resolve a rule marker string (handling ``_mean`` suffix and case) onto panel markers."""
    raw = str(marker_name).strip()
    if not raw:
        return None
    if raw.lower() in marker_lookup:
        return marker_lookup[raw.lower()]
    for stat in INTENSITY_STAT_PRIORITY:
        suffix = f"_{stat}"
        if raw.lower().endswith(suffix):
            base = raw[: -len(suffix)].strip().lower()
            if base in marker_lookup:
                return marker_lookup[base]
    return None


def _extract_rule_spec(
    rule: Any,
    marker_lookup: Dict[str, str],
) -> Optional[Tuple[str, List[str], List[str]]]:
    """Extract ``(cell_type, pos_markers, neg_markers)`` from a node, rule, or mapping."""
    if isinstance(rule, dict):
        name = rule.get("name") or rule.get("cell_type")
        pos_raw = rule.get("markers_positive")
        if pos_raw is None:
            pos_raw = rule.get("markers") or ()
        neg_raw = rule.get("markers_negative") or ()
    else:
        name = getattr(rule, "name", None) or getattr(rule, "cell_type", None)
        pos_raw = getattr(rule, "markers_positive", None)
        if pos_raw is None:
            pos_raw = getattr(rule, "markers", ()) or ()
        neg_raw = getattr(rule, "markers_negative", ()) or ()

    if not name or str(name).strip().lower().startswith("root"):
        return None

    pos: List[str] = []
    for m in pos_raw:
        resolved = _resolve_rule_marker(m, marker_lookup)
        if resolved and resolved not in pos:
            pos.append(resolved)

    neg: List[str] = []
    for m in neg_raw:
        resolved = _resolve_rule_marker(m, marker_lookup)
        if resolved and resolved not in neg and resolved not in pos:
            neg.append(resolved)

    if not pos:
        return None
    return str(name).strip(), pos, neg


def build_prior_from_rules(
    rules: Any,
    markers: Sequence[str],
) -> pd.DataFrame:
    """Build a prior marker matrix from ``GatingHierarchyNode`` trees, rules, or dicts.

    If fewer than 2 valid rules are supplied, supplements with distinct single-marker
    positive prototype rows so Stage 1 similarity scoring can initialize cleanly.
    """
    marker_list = [str(m).strip() for m in markers]
    marker_lookup = {m.lower(): m for m in marker_list}

    raw_items: List[Any]
    if hasattr(rules, "rules"):
        raw_items = list(rules.rules)
    elif hasattr(rules, "get_all_nodes"):
        raw_items = list(rules.get_all_nodes())
    else:
        raw_items = list(rules or ())
        if len(raw_items) == 1 and hasattr(raw_items[0], "get_all_nodes"):
            raw_items = list(raw_items[0].get_all_nodes())

    rows: Dict[str, List[float]] = {}
    for item in raw_items:
        spec = _extract_rule_spec(item, marker_lookup)
        if spec is None:
            continue
        ct_name, pos_m, neg_m = spec
        if neg_m:
            row_vals = [
                1.0 if m in pos_m else (0.0 if m in neg_m else np.nan) for m in marker_list
            ]
        else:
            row_vals = [1.0 if m in pos_m else 0.0 for m in marker_list]
        rows[ct_name] = row_vals

    if len(rows) < 2:
        for m in marker_list:
            proto_name = f"{m}+ cells"
            if proto_name in rows:
                continue
            rows[proto_name] = [1.0 if col == m else 0.0 for col in marker_list]
            if len(rows) >= max(2, min(len(marker_list), 4)):
                break

    prior = pd.DataFrame.from_dict(rows, orient="index", columns=marker_list, dtype=np.float64)
    prior.index.name = "CellTypes"
    return prior


def load_external_cohort_table(path: Union[str, Path]) -> Tuple[pd.DataFrame, Optional[Any]]:
    """Load an external cohort table (.h5ad, .xlsx, .xls, .csv, .tsv, or .parquet).

    Returns ``(dataframe, adata_or_None)``.
    """
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"Cohort file not found: {file_path}")

    suffix = file_path.suffix.lower()
    if suffix == ".h5ad":
        from .adata_io import extract_dataframe_view, load_cohort_adata

        adata = load_cohort_adata(file_path)
        layer = "eb_aligned" if "eb_aligned" in adata.layers else None
        df = extract_dataframe_view(adata, layer=layer, include_morphology=True)
        return df, adata
    if suffix in {".xlsx", ".xls"}:
        return pd.read_excel(file_path), None
    if suffix == ".csv":
        return pd.read_csv(file_path), None
    if suffix in {".tsv", ".txt"}:
        return pd.read_csv(file_path, sep="\t"), None
    if suffix == ".parquet":
        return pd.read_parquet(file_path), None
    raise ValueError(f"Unsupported cohort file format: {file_path.suffix}")


__all__ = [
    "build_prior_from_rules",
    "classify_default_channel_roles",
    "clean_cell_features",
    "detect_available_markers",
    "load_external_cohort_table",
    "load_prior_marker_info",
    "prepare_cohort_dataframe",
    "save_prior_marker_info",
]
