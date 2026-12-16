"""Schema Bridge & Cohort Ingestion.

Bridges IRIS feature-extraction tables, raw multiplexed single-cell tables,
prior marker knowledge matrices, gating hierarchies, and external files into
canonical HITL ensemble DataFrames.
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple, Union

import numpy as np
import pandas as pd

from iris_common.logging import log_warn
from iris_common.schema import (
    CELL_ID_ALIASES,
    CELL_TYPE_ALIASES,
    INTENSITY_STAT_PRIORITY,
    SAMPLE_COLUMN_CANDIDATES,
    X_COORD_ALIASES,
    X_COORD_UM_ALIASES,
    Y_COORD_ALIASES,
    Y_COORD_UM_ALIASES,
    detect_coordinate_columns_and_unit,
    normalize_tma_core_id,
    resolve_marker_column,
)

from .config import (
    DEFAULT_EXCLUDED_FUNCTIONAL,
    GROUP_COL,
    MANUAL_GATING_COL,
    MORPHOLOGICAL_FEATURES,
    ORDERED_MARKERS,
    TECHNICAL_CHANNEL_ALIASES,
)

_METADATA_COLS_LOWER: frozenset[str] = frozenset(
    {s.lower().replace("\u03bc", "\u00b5") for s in (*CELL_ID_ALIASES, *X_COORD_ALIASES, *Y_COORD_ALIASES)}
    | {s.lower() for s in SAMPLE_COLUMN_CANDIDATES}
    | {s.lower() for s in CELL_TYPE_ALIASES}
    | {
        "tma core",
        "block_id",
        "core_id",
        "cell_uid",
        "source_row_idx",
        "qc_artifact_mask",
        "qc_artifact_reason",
        "study_id",
        "patient_id",
        "donor_id",
        "subject_id",
        "histology_type",
        "is_control_core",
        "aleatoric_entropy",
        "epistemic_jsd",
        "adjudication_granularity",
        "action_mode",
        "cluster_id",
        "cluster_size",
        "event_idx",
        "round_num",
        "candidate_label_before",
        "final_phenotype",
        "hitlensemble",
        "hitlensemble_openworld",
        "hitlensemble_prioronly",
        "maps",
        "stellar",
        "astir",
        "nimbus",
        "cellsighter",
        "object id",
        "parent",
        "name",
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
        "group",
        "hitl_model_agreement",
        "hitl_confidence",
        "microns_per_pixel",
        "scale_factor",
        "has_tiff_and_boundary",
    }
)

_MORPH_COLS_LOWER: frozenset[str] = frozenset(
    {
        "area",
        "area_px2",
        "area_um2",
        "pixel_size_um",
        "dilated_area",
        "annular_area",
        "nuclear_area",
        "cyto_area",
        "dna_amount",
        "integrated_dna",
        "voron_x",
        "voron_y",
        "voron_x_px",
        "voron_y_px",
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
        "nucleus/cell area ratio",
        "circularity",
        "compactness",
        "roundness",
    }
)

_META_PREFIXES: Tuple[str, ...] = (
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

_META_SUFFIXES: Tuple[str, ...] = (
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

_QUPATH_INTENSITY_RE = re.compile(
    r"^(?P<comp>Cell|Cytoplasm|Nucleus|Membrane)\s*:\s*(?P<marker>.+?)\s+(?P<stat>"
    + "|".join(INTENSITY_STAT_PRIORITY)
    + r"|std\.?\s*dev\.?)$",
    re.IGNORECASE,
)

_QUPATH_MORPH_RE = re.compile(
    r"^(?:cell|cytoplasm|nucleus|membrane)\s*:\s*(?:area|perimeter|circularity|solidity|"
    r"max\s+caliper|min\s+caliper|eccentricity|length|diameter|roundness|extent|centroid)\b",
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
    lower_map: Dict[str, str] = {}
    for c in df.columns:
        key = str(c).strip().lower().replace("\u03bc", "\u00b5")
        if key not in lower_map:
            lower_map[key] = str(c)
    for cand in candidates:
        matched: Optional[str] = None
        if cand in df.columns:
            matched = cand
        else:
            norm_cand = cand.strip().lower().replace("\u03bc", "\u00b5")
            if norm_cand in lower_map:
                matched = lower_map[norm_cand]
        if matched is None:
            continue
        if numeric_only is True and (
            not pd.api.types.is_numeric_dtype(df[matched])
            or pd.api.types.is_bool_dtype(df[matched])
        ):
            continue
        if numeric_only is False and (
            pd.api.types.is_numeric_dtype(df[matched])
            and not pd.api.types.is_bool_dtype(df[matched])
        ):
            continue
        return matched
    return None


def _is_non_marker_column(col: str) -> bool:
    """Return True if ``col`` is metadata, morphology, prediction, or QC output."""
    low = str(col).strip().lower().replace("\u03bc", "\u00b5")
    if low in _METADATA_COLS_LOWER or low in _MORPH_COLS_LOWER:
        return True
    if low.startswith(_META_PREFIXES):
        return True
    if low.endswith(_META_SUFFIXES):
        return True
    if _QUPATH_MORPH_RE.match(low):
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


def _resolve_cohort_marker_column(
    df: pd.DataFrame,
    marker: str,
    preferred_stat: str = "mean",
) -> Optional[str]:
    """Resolve *marker* across exact, ``<Marker>_<stat>``, and QuPath ``Cell/Cytoplasm: <Marker> <stat>``."""
    hit = resolve_marker_column(df, marker, preferred_stat=preferred_stat)
    if hit is not None:
        return hit
    if df is None or len(df.columns) == 0 or not marker:
        return None

    target_low = str(marker).strip().lower()
    pref_low = str(preferred_stat or "mean").strip().lower()
    stats_order = [pref_low] + [s for s in INTENSITY_STAT_PRIORITY if s != pref_low]

    qp_matches: Dict[Tuple[str, str], str] = {}
    for col in df.columns:
        col_str = str(col)
        m_qp = _QUPATH_INTENSITY_RE.match(col_str.strip())
        if not m_qp:
            continue
        comp_low = m_qp.group("comp").strip().lower()
        mk_low = m_qp.group("marker").strip().lower()
        stat_low = m_qp.group("stat").strip().lower()
        if mk_low == target_low and comp_low in ("cell", "cytoplasm"):
            qp_matches.setdefault((comp_low, stat_low), col_str)

    for comp_low in ("cell", "cytoplasm"):
        for st in stats_order:
            cand = qp_matches.get((comp_low, st))
            if cand is not None:
                return cand
    return None


def detect_available_markers(df: pd.DataFrame) -> List[str]:
    """Detect available biological/channel markers from raw, IRIS, or QuPath columns.

    Handles raw marker columns (e.g., ``CD3``), IRIS feature extraction columns
    (e.g., ``CD3_mean``), and QuPath measurement columns (e.g., ``Cell: CD3 mean``,
    ``Cytoplasm: CD3 mean``), while filtering out coordinates, IDs, morphology,
    and phenotyping/triage/QC metadata columns.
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

        m_qp = _QUPATH_INTENSITY_RE.match(col_str.strip())
        if m_qp:
            comp = m_qp.group("comp").strip().lower()
            stat = m_qp.group("stat").strip().lower()
            if comp not in ("cell", "cytoplasm") or stat not in stat_rank:
                continue
            base = m_qp.group("marker").strip()
            if not base or _is_non_marker_column(base):
                continue
            rank = (10 if comp == "cell" else 20) + stat_rank[stat]
        else:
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

    if not candidates:
        flat_suffixes = (("_nuc_mean", 0), ("_mem_mean", 1), ("_cyto_mean", 2))
        for col in df.columns:
            col_str = str(col).strip()
            if not pd.api.types.is_numeric_dtype(df[col]) or pd.api.types.is_bool_dtype(df[col]):
                continue
            col_low = col_str.lower()
            for suf, rank in flat_suffixes:
                if col_low.endswith(suf):
                    base = col_str[: len(col_str) - len(suf)].strip()
                    if not base or _is_non_marker_column(base):
                        break
                    if base not in candidates:
                        candidates[base] = (order_counter, rank)
                        order_counter += 1
                    else:
                        prev_ord, prev_rank = candidates[base]
                        if rank < prev_rank:
                            candidates[base] = (prev_ord, rank)
                    break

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

    area_col = _find_col(
        src_df,
        ("area", "cellSize", "cell_size", "Cell: Area \u00b5m^2", "Cell: Area um^2", "Cell: Area"),
        numeric_only=True,
    )
    if area_col is not None:
        area_vals = pd.to_numeric(src_df[area_col], errors="coerce").to_numpy(dtype=np.float64)
        sources["area"] = area_col
    else:
        area_vals = np.full(n_rows, 100.0, dtype=np.float64)
        sources["area"] = "default_fallback"
    out_df["area"] = area_vals

    perim_col = _find_col(
        src_df,
        ("perimeter", "Cell: Perimeter \u00b5m", "Cell: Perimeter um", "Cell: Perimeter"),
        numeric_only=True,
    )
    ecc_col = _find_col(src_df, ("eccentricity", "Cell: Eccentricity"), numeric_only=True)
    maj_col = _find_col(src_df, ("major_axis_length", "Cell: Max caliper"), numeric_only=True)
    min_col = _find_col(src_df, ("minor_axis_length", "Cell: Min caliper"), numeric_only=True)

    sph_col = _find_col(
        src_df,
        ("sphericity", "circularity", "Cell: Circularity"),
        numeric_only=True,
    )
    if sph_col is not None:
        out_df["sphericity"] = pd.to_numeric(src_df[sph_col], errors="coerce").to_numpy(
            dtype=np.float64
        )
        sources["sphericity"] = sph_col
    elif area_col is not None and perim_col is not None:
        raw_area_px2_col = _find_col(src_df, ("area_px2",), numeric_only=True)
        perim_low = str(perim_col).strip().lower().replace("\u03bc", "\u00b5")
        area_for_perim = (
            pd.to_numeric(src_df[raw_area_px2_col], errors="coerce").to_numpy(dtype=np.float64)
            if (raw_area_px2_col is not None and not perim_low.endswith(("um", "\u00b5m")))
            else area_vals
        )
        perim = pd.to_numeric(src_df[perim_col], errors="coerce").to_numpy(dtype=np.float64)
        sph = (4.0 * np.pi * area_for_perim) / np.maximum(perim ** 2, 1e-6)
        out_df["sphericity"] = np.clip(sph, 0.01, 1.0)
        sources["sphericity"] = f"derived:{raw_area_px2_col or area_col},{perim_col}"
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


def _clean_categorical_strings(series: pd.Series, empty_fill: Any) -> np.ndarray:
    """Strip non-null values via unique-level factorization without per-row Python loops."""
    if len(series) == 0:
        return np.empty(0, dtype=object)
    codes, uniques = pd.factorize(series, sort=False, use_na_sentinel=True)
    cleaned = [str(u).strip() for u in uniques]
    lut = np.empty(len(cleaned) + 1, dtype=object)
    for idx, val in enumerate(cleaned):
        lut[idx] = val if val else empty_fill
    lut[-1] = empty_fill
    return lut[codes]


def _normalize_core_id_series(series: pd.Series) -> np.ndarray:
    """Vectorized ``core_id`` normalization over unique sample strings."""
    if len(series) == 0:
        return np.empty(0, dtype=object)
    codes, uniques = pd.factorize(series, sort=False, use_na_sentinel=True)
    lut = np.empty(len(uniques) + 1, dtype=object)
    for idx, val in enumerate(uniques):
        lut[idx] = normalize_tma_core_id(val)
    lut[-1] = ""
    return lut[codes]


def _compute_pre_qc_flags(
    df: pd.DataFrame,
    marker_cols: Sequence[str],
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute pre-imputation ``(qc_artifact_mask, qc_artifact_reason)`` on raw cells."""
    n_rows = len(df)
    if n_rows == 0:
        return np.empty(0, dtype=bool), np.empty(0, dtype=object)

    valid_m_cols = [c for c in marker_cols if c in df.columns]
    if valid_m_cols:
        mat = np.column_stack(
            [pd.to_numeric(df[c], errors="coerce").to_numpy(dtype=np.float64) for c in valid_m_cols]
        )
        sentinel_neg = np.all(mat < 0.0, axis=1)
    else:
        sentinel_neg = np.zeros(n_rows, dtype=bool)

    raw_area_col = _find_col(df, ("area",), numeric_only=True)
    if raw_area_col is not None:
        area_num = pd.to_numeric(df[raw_area_col], errors="coerce").to_numpy(dtype=np.float64)
        zero_area = area_num <= 0.0
    else:
        zero_area = np.zeros(n_rows, dtype=bool)

    qc_mask = sentinel_neg | zero_area
    reasons = np.full(n_rows, "", dtype=object)
    if qc_mask.any():
        only_neg = sentinel_neg & (~zero_area)
        only_area = zero_area & (~sentinel_neg)
        both = sentinel_neg & zero_area
        reasons[only_neg] = "sentinel_neg_one_intensity"
        reasons[only_area] = "degenerate_zero_area"
        reasons[both] = "sentinel_neg_one_intensity;degenerate_zero_area"
    return qc_mask, reasons


def prepare_cohort_dataframe(
    df: pd.DataFrame,
    markers: Optional[Sequence[str]] = None,
    *,
    sample_col: Optional[str] = None,
    gating_col: Optional[str] = None,
    include_morphology: bool = True,
    extra_passthrough_cols: Optional[Sequence[str]] = None,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Normalize any IRIS, QuPath, or external single-cell DataFrame into the canonical HITL schema.

    Guarantees:
    - Unique contiguous int64 ``cell_id`` (``0..N-1`` when input lacks globally unique ``cell_id``),
      plus ``_source_row_idx`` and ``_orig_object_number`` (if ``ObjectNumber`` existed).
    - Sample column ``file`` (str), spatial coordinates ``voron_x`` / ``voron_y`` (float64),
      and optional manual gating column ``GROUP``.
    - Clean float64 ``<marker>`` columns resolved from raw, ``<marker>_mean``, or QuPath columns.
    - Pre-imputation QC columns ``qc_artifact_mask`` and ``qc_artifact_reason`` preserved.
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
        orig_obj_arr = pd.to_numeric(df[orig_obj_col], errors="coerce").to_numpy()
        out["ObjectNumber"] = (
            orig_obj_arr.astype(np.int64)
            if (n_rows == 0 or np.all(np.isfinite(orig_obj_arr)))
            else orig_obj_arr
        )
        out["_orig_object_number"] = orig_obj_arr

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
                "TMA core",
                "tma_core",
                "filename",
                "sample",
                "image",
                "FOV",
                "fov",
                *SAMPLE_COLUMN_CANDIDATES,
            ),
        )

    if resolved_sample_col is not None:
        out[GROUP_COL] = _clean_categorical_strings(df[resolved_sample_col], "Sample_1")
    else:
        out[GROUP_COL] = np.full(n_rows, "Sample_1", dtype=object)

    # Spatial coordinates -> 'voron_x', 'voron_y'
    x_col = _find_col(
        df,
        (
            "voron_x",
            "Pos_X",
            "pos_x",
            "centroid_x",
            "Centroid_X",
            "centroid-1",
            "x_cent",
            *X_COORD_UM_ALIASES,
            *X_COORD_ALIASES,
        ),
        numeric_only=True,
    )
    y_col = _find_col(
        df,
        (
            "voron_y",
            "Pos_Y",
            "pos_y",
            "centroid_y",
            "Centroid_Y",
            "centroid-0",
            "y_cent",
            *Y_COORD_UM_ALIASES,
            *Y_COORD_ALIASES,
        ),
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

    um_x_norm = {a.lower().replace("\u03bc", "\u00b5") for a in X_COORD_UM_ALIASES}
    um_y_norm = {a.lower().replace("\u03bc", "\u00b5") for a in Y_COORD_UM_ALIASES}
    detected_um = bool(
        (x_col is not None and str(x_col).strip().lower().replace("\u03bc", "\u00b5") in um_x_norm)
        or (y_col is not None and str(y_col).strip().lower().replace("\u03bc", "\u00b5") in um_y_norm)
    )

    # Manual gating / ground truth -> 'GROUP'
    if gating_col is not None:
        if gating_col not in df.columns:
            raise ValueError(f"Requested gating_col {gating_col!r} not found in DataFrame.")
        resolved_gating_col: Optional[str] = gating_col
    elif (
        "GROUP" in df.columns
        and not pd.api.types.is_numeric_dtype(df["GROUP"])
        and not pd.api.types.is_bool_dtype(df["GROUP"])
    ):
        resolved_gating_col = "GROUP"
    else:
        resolved_gating_col = _find_col(
            df,
            ("CellType", "Verified_CellType", "cell_type", "Cluster"),
            numeric_only=False,
        )

    if resolved_gating_col is not None:
        out[MANUAL_GATING_COL] = _clean_categorical_strings(df[resolved_gating_col], np.nan)

    # Marker intensities
    target_markers = (
        [str(m) for m in markers] if markers is not None else detect_available_markers(df)
    )
    if not target_markers:
        raise ValueError("No numeric marker columns detected or specified in DataFrame.")

    resolved_marker_cols: Dict[str, str] = {}
    missing_markers: List[str] = []
    for m in target_markers:
        src = _resolve_cohort_marker_column(df, m, preferred_stat="mean")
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

    # Pre-imputation QC quarantine (computed BEFORE clean_cell_features clips/imputes!)
    if "qc_artifact_mask" in df.columns:
        qc_mask = (
            pd.Series(df["qc_artifact_mask"], copy=False)
            .fillna(False)
            .astype(bool)
            .to_numpy()
        )
        if "qc_artifact_reason" in df.columns:
            qc_reason = (
                pd.Series(df["qc_artifact_reason"], copy=False)
                .fillna("")
                .astype(str)
                .to_numpy(dtype=object)
            )
        else:
            qc_reason = np.where(qc_mask, "qc_excluded_artifact", "").astype(object)
    else:
        qc_mask, qc_reason = _compute_pre_qc_flags(df, list(resolved_marker_cols.values()))
    out["qc_artifact_mask"] = qc_mask
    out["qc_artifact_reason"] = qc_reason

    # Morphology
    morph_sources: Dict[str, str] = {}
    if include_morphology:
        morph_sources = _derive_morphology_columns(df, out)

    # Preserve multiblock, spatial calibration, replicate metadata, and review columns
    rep_meta_cols = tuple(
        str(c) for c in (getattr(df, "attrs", {}) or {}).get("replicate_metadata_cols", ())
    )
    extra_cols = tuple(str(c) for c in (extra_passthrough_cols or ()))
    passthrough_cols = (
        "cell_uid",
        "block_id",
        "core_id",
        "source_row_idx",
        "voron_x_px",
        "voron_y_px",
        "area_px2",
        "area_um2",
        "pixel_size_um",
        "Centroid X \u00b5m",
        "Centroid Y \u00b5m",
        "Pos_X",
        "Pos_Y",
        "study_id",
        "patient_id",
        "donor_id",
        "donor",
        "subject_id",
        "histology_type",
        "is_control_core",
        "adjudication_granularity",
        "action_mode",
        "cluster_id",
        "cluster_size",
        "aleatoric_entropy",
        "epistemic_jsd",
        "is_high_confidence",
        "hc_label",
        "review_status",
        "human_label",
        "review_notes",
        "reviewed_round",
        *rep_meta_cols,
        *extra_cols,
    )
    for col in dict.fromkeys(passthrough_cols):
        if col in df.columns and col not in out.columns:
            out[col] = df[col].to_numpy()

    saved_attrs = dict(getattr(df, "attrs", {}) or {})
    if detected_um and "coordinate_units" not in saved_attrs:
        saved_attrs["coordinate_units"] = "um"

    out = clean_cell_features(
        out,
        markers=target_markers,
        morph_cols=MORPHOLOGICAL_FEATURES if include_morphology else (),
    )
    out.attrs = saved_attrs

    unique_samples = sorted(str(x) for x in pd.unique(out[GROUP_COL]))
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
            with pd.ExcelFile(path) as xl:
                if sheet_name is None:
                    target_sheet: Union[str, int] = (
                        "lineage" if "lineage" in xl.sheet_names else 0
                    )
                else:
                    target_sheet = sheet_name
                resolved_sheet = (
                    xl.sheet_names[target_sheet]
                    if isinstance(target_sheet, int)
                    else str(target_sheet)
                )
                raw = pd.read_excel(xl, sheet_name=target_sheet)
                ignored_sheets: List[str] = []
                for other_sheet in xl.sheet_names:
                    if other_sheet == resolved_sheet:
                        continue
                    other_df = pd.read_excel(xl, sheet_name=other_sheet)
                    if not other_df.dropna(how="all").empty:
                        ignored_sheets.append(str(other_sheet))
                if ignored_sheets:
                    log_warn(
                        "IRIS-Phenotyper",
                        "HITLEnsemble",
                        f"Ignoring non-empty sheet(s) {ignored_sheets} in prior workbook "
                        f"{path.name!r} (loaded sheet {resolved_sheet!r}).",
                    )
        elif suffix in {".csv", ".tsv", ".txt"}:
            sep = "\t" if suffix == ".tsv" else ","
            raw = pd.read_csv(path, sep=sep, encoding="utf-8")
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
        df_out.to_csv(out_path, index=True, index_label="CellTypes", encoding="utf-8")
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
        return pd.read_csv(file_path, encoding="utf-8"), None
    if suffix in {".tsv", ".txt"}:
        return pd.read_csv(file_path, sep="\t", encoding="utf-8"), None
    if suffix == ".parquet":
        return pd.read_parquet(file_path), None
    raise ValueError(f"Unsupported cohort file format: {file_path.suffix}")


_BLOCK_STEM_PREFIX_RE = re.compile(r"^([A-Z])(?:(?=OneCyto)|(?=[_-]))")
_BLOCK_STEM_TOKEN_RE = re.compile(r"(?:^|[_-])block[_-]?([A-Z])(?:$|[_-])", re.IGNORECASE)


def _infer_block_id_from_path(path: Path, index_0: int) -> str:
    """Infer deterministic block ID from filename stem (``[A-Z]`` before ``OneCyto``/``_`` or ``Block_1..N``)."""
    stem = path.stem
    m_pref = _BLOCK_STEM_PREFIX_RE.match(stem)
    if m_pref:
        return m_pref.group(1)
    m_tok = _BLOCK_STEM_TOKEN_RE.search(stem)
    if m_tok:
        return m_tok.group(1).upper()
    return f"Block_{index_0 + 1}"


def _parse_channel_list_spec(
    spec: Union[str, Path, Sequence[str], pd.DataFrame],
) -> List[str]:
    """Parse an ordered list of channel names from a file path, DataFrame, or string sequence."""
    if isinstance(spec, (str, Path)):
        ch_path = Path(spec)
        if not ch_path.exists():
            raise FileNotFoundError(f"Channel list file not found: {ch_path}")
        suf = ch_path.suffix.lower()
        if suf in {".xlsx", ".xls"}:
            ch_df = pd.read_excel(ch_path)
        elif suf in {".csv", ".tsv", ".txt"}:
            ch_df = pd.read_csv(ch_path, sep="\t" if suf == ".tsv" else ",", encoding="utf-8")
        else:
            raise ValueError(f"Unsupported channel list file format: {ch_path.suffix}")
    elif isinstance(spec, pd.DataFrame):
        ch_df = spec
    elif isinstance(spec, Sequence):
        return [str(x).strip() for x in spec if str(x).strip()]
    else:
        raise TypeError(f"Unsupported channel_lists entry type: {type(spec).__name__}")

    col = _find_col(
        ch_df,
        ("markers", "marker", "marker_name", "channel_name", "channels", "channel"),
        numeric_only=False,
    )
    if col is None:
        raise ValueError(
            f"Channel list table must contain a string 'markers' or 'channels' column; got {list(ch_df.columns)}"
        )
    return [str(v).strip() for v in ch_df[col].dropna().tolist() if str(v).strip()]


def load_multiblock_cohort_tables(
    paths_or_map: Union[
        Mapping[str, Union[str, Path, pd.DataFrame]],
        Sequence[Union[str, Path]],
    ],
    *,
    block_pixel_size_um: Optional[Mapping[str, float]] = None,
    channel_lists: Optional[
        Mapping[str, Union[str, Path, Sequence[str], pd.DataFrame]]
    ] = None,
    replicate_metadata_df: Optional[pd.DataFrame] = None,
    replicate_join_col: str = "core_id",
    sheet_name: Union[int, str] = 0,
) -> pd.DataFrame:
    """Load, verify, pre-QC, physically calibrate, and concatenate multi-block TMA tables."""
    if isinstance(paths_or_map, (str, Path)):
        entries: List[Tuple[str, Union[str, Path, pd.DataFrame]]] = [
            (_infer_block_id_from_path(Path(paths_or_map), 0), Path(paths_or_map))
        ]
    elif isinstance(paths_or_map, Mapping):
        entries = [(str(k).strip(), v) for k, v in paths_or_map.items()]
    elif isinstance(paths_or_map, Sequence):
        entries = []
        seen_bids: Set[str] = set()
        for idx, p in enumerate(paths_or_map):
            p_obj = Path(p)
            bid = _infer_block_id_from_path(p_obj, idx)
            if bid in seen_bids:
                bid = f"Block_{idx + 1}"
            seen_bids.add(bid)
            entries.append((bid, p_obj))
    else:
        raise TypeError(f"Unsupported paths_or_map type: {type(paths_or_map).__name__}")

    if not entries:
        raise ValueError("paths_or_map must contain at least one block table.")

    block_frames: List[pd.DataFrame] = []
    all_marker_cols: Set[str] = set()

    for block_id, src in entries:
        if isinstance(src, pd.DataFrame):
            raw_df = src.copy()
        else:
            src_path = Path(src)
            if not src_path.exists():
                raise FileNotFoundError(f"Cohort table for block {block_id!r} not found: {src_path}")
            suf = src_path.suffix.lower()
            if suf in {".xlsx", ".xls"}:
                raw_df = pd.read_excel(src_path, sheet_name=sheet_name)
            else:
                raw_df, _ = load_external_cohort_table(src_path)

        detected_markers = detect_available_markers(raw_df)
        if channel_lists is not None and block_id in channel_lists and channel_lists[block_id] is not None:
            expected_channels = _parse_channel_list_spec(channel_lists[block_id])
            if list(detected_markers) != list(expected_channels):
                raise ValueError(
                    f"Channel list mismatch for block {block_id!r}: "
                    f"expected {list(expected_channels)}, got {list(detected_markers)}"
                )

        resolved_m_cols: List[str] = []
        for m in detected_markers:
            src_col = _resolve_cohort_marker_column(raw_df, m, preferred_stat="mean")
            if src_col is not None:
                resolved_m_cols.append(src_col)
                if src_col != m and m not in raw_df.columns:
                    raw_df[m] = pd.to_numeric(raw_df[src_col], errors="coerce")
                all_marker_cols.add(m)

        # Pre-imputation QC BEFORE any intensity clipping or area imputation!
        qc_mask, qc_reason = _compute_pre_qc_flags(raw_df, resolved_m_cols)

        n_rows = len(raw_df)
        s_col = _find_col(
            raw_df,
            ("file", "Image", "TMA core", "TMA_Core", *SAMPLE_COLUMN_CANDIDATES),
        )
        if s_col is not None:
            raw_file_arr = _clean_categorical_strings(raw_df[s_col], f"{block_id}_Sample_1")
        else:
            raw_file_arr = np.full(n_rows, f"{block_id}_Sample_1", dtype=object)

        src_idx = np.arange(n_rows, dtype=np.int64)
        raw_df[GROUP_COL] = raw_file_arr
        raw_df["block_id"] = str(block_id)
        raw_df["source_row_idx"] = src_idx
        raw_df["core_id"] = _normalize_core_id_series(pd.Series(raw_file_arr))
        raw_df["cell_uid"] = [
            f"{block_id}::{rf}::{ri}"
            for rf, ri in zip(raw_file_arr.tolist(), src_idx.tolist())
        ]
        raw_df["qc_artifact_mask"] = qc_mask.astype(bool)
        raw_df["qc_artifact_reason"] = qc_reason.astype(str)

        if block_pixel_size_um is not None:
            if block_id not in block_pixel_size_um:
                raise ValueError(
                    f"Missing pixel size (µm/px) for block {block_id!r} in block_pixel_size_um."
                )
            um_per_px = float(block_pixel_size_um[block_id])
            if not np.isfinite(um_per_px) or um_per_px <= 0.0:
                raise ValueError(
                    f"Invalid pixel size {um_per_px!r} for block {block_id!r}; expected > 0."
                )
            det_x, det_y, det_unit = detect_coordinate_columns_and_unit(raw_df)
            raw_voron_x = _find_col(raw_df, ("voron_x",), numeric_only=True)
            raw_voron_y = _find_col(raw_df, ("voron_y",), numeric_only=True)
            um_x_col = _find_col(raw_df, X_COORD_UM_ALIASES, numeric_only=True)
            um_y_col = _find_col(raw_df, Y_COORD_UM_ALIASES, numeric_only=True)

            raw_attr_unit = (
                str((getattr(raw_df, "attrs", {}) or {}).get("coordinate_units", ""))
                .strip()
                .lower()
                .replace("\u03bc", "\u00b5")
            )
            is_already_um = det_unit == "um" or raw_attr_unit in {"um", "\u00b5m"}
            if (
                not is_already_um
                and raw_attr_unit not in {"px", "pixel", "pixels"}
                and (um_x_col is not None or um_y_col is not None)
            ):
                px_ref_col = raw_voron_x or det_x
                um_ref_col = um_x_col
                if px_ref_col is None or um_ref_col is None:
                    px_ref_col = raw_voron_y or det_y
                    um_ref_col = um_y_col
                if px_ref_col is not None and um_ref_col is not None and len(raw_df) > 0:
                    px_ref = pd.to_numeric(raw_df[px_ref_col], errors="coerce").to_numpy(
                        dtype=np.float64, copy=False
                    )
                    um_ref = pd.to_numeric(raw_df[um_ref_col], errors="coerce").to_numpy(
                        dtype=np.float64, copy=False
                    )
                    valid_pair = np.isfinite(px_ref) & np.isfinite(um_ref)
                    if np.any(valid_pair) and (
                        np.any(px_ref[valid_pair] != 0.0) or "voron_x_px" in raw_df.columns
                    ):
                        is_already_um = bool(
                            np.allclose(px_ref[valid_pair], um_ref[valid_pair], rtol=1e-5, atol=1e-6)
                        )

            if is_already_um:
                x_col = um_x_col or det_x or _find_col(
                    raw_df, (*X_COORD_UM_ALIASES, *X_COORD_ALIASES, "x_cent"), numeric_only=True
                )
                y_col = um_y_col or det_y or _find_col(
                    raw_df, (*Y_COORD_UM_ALIASES, *Y_COORD_ALIASES, "y_cent"), numeric_only=True
                )
            else:
                x_col = raw_voron_x or det_x or _find_col(
                    raw_df, ("voron_x", *X_COORD_ALIASES, "x_cent"), numeric_only=True
                )
                y_col = raw_voron_y or det_y or _find_col(
                    raw_df, ("voron_y", *Y_COORD_ALIASES, "y_cent"), numeric_only=True
                )

            x_vals = (
                pd.to_numeric(raw_df[x_col], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
                if x_col is not None
                else np.zeros(n_rows, dtype=np.float64)
            )
            y_vals = (
                pd.to_numeric(raw_df[y_col], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
                if y_col is not None
                else np.zeros(n_rows, dtype=np.float64)
            )
            if is_already_um:
                vx_um = x_vals
                vy_um = y_vals
                raw_vx_px_col = _find_col(raw_df, ("voron_x_px",), numeric_only=True)
                raw_vy_px_col = _find_col(raw_df, ("voron_y_px",), numeric_only=True)
                vx_px = (
                    pd.to_numeric(raw_df[raw_vx_px_col], errors="coerce")
                    .fillna(0.0)
                    .to_numpy(dtype=np.float64)
                    if raw_vx_px_col is not None
                    else vx_um / um_per_px
                )
                vy_px = (
                    pd.to_numeric(raw_df[raw_vy_px_col], errors="coerce")
                    .fillna(0.0)
                    .to_numpy(dtype=np.float64)
                    if raw_vy_px_col is not None
                    else vy_um / um_per_px
                )
            else:
                vx_px = x_vals
                vy_px = y_vals
                vx_um = vx_px * um_per_px
                vy_um = vy_px * um_per_px

            has_existing_cal_scale = False
            if "pixel_size_um" in raw_df.columns:
                ex_mpp = pd.to_numeric(raw_df["pixel_size_um"], errors="coerce")
                has_existing_cal_scale = bool((np.isfinite(ex_mpp) & (ex_mpp > 0.0)).any())
            has_existing_area_um2 = _find_col(raw_df, ("area_um2",), numeric_only=True) is not None
            raw_area_unit = (
                str((getattr(raw_df, "attrs", {}) or {}).get("area_unit", ""))
                .strip()
                .lower()
                .replace("\u03bc", "\u00b5")
            )
            area_already_cal = (
                is_already_um
                or has_existing_cal_scale
                or has_existing_area_um2
                or raw_area_unit
                in {"um2", "um^2", "um\u00b2", "\u00b5m2", "\u00b5m^2", "\u00b5m\u00b2"}
            )

            um_area_candidates = ("area_um2", "Cell: Area \u00b5m^2", "Cell: Area um^2")
            px_area_candidates = ("area", "cellSize", "cell_size", "Cell: Area")
            area_col = _find_col(
                raw_df,
                (*um_area_candidates, *px_area_candidates)
                if area_already_cal
                else (*px_area_candidates, *um_area_candidates),
                numeric_only=True,
            )
            area_vals = (
                pd.to_numeric(raw_df[area_col], errors="coerce").to_numpy(dtype=np.float64)
                if area_col is not None
                else np.full(n_rows, np.nan, dtype=np.float64)
            )
            area_is_um2 = area_already_cal or (
                area_col is not None
                and str(area_col).strip().lower().replace("\u03bc", "\u00b5")
                in {c.lower() for c in um_area_candidates}
            )
            if area_is_um2:
                area_um2 = area_vals
                raw_area_px2_col = _find_col(raw_df, ("area_px2",), numeric_only=True)
                area_px2 = (
                    pd.to_numeric(raw_df[raw_area_px2_col], errors="coerce").to_numpy(
                        dtype=np.float64
                    )
                    if raw_area_px2_col is not None
                    else area_um2 / (um_per_px ** 2)
                )
            else:
                area_px2 = area_vals
                area_um2 = area_px2 * (um_per_px ** 2)

            raw_df["voron_x_px"] = vx_px
            raw_df["voron_y_px"] = vy_px
            raw_df["area_px2"] = area_px2
            raw_df["pixel_size_um"] = np.full(n_rows, um_per_px, dtype=np.float64)
            raw_df["voron_x"] = vx_um
            raw_df["voron_y"] = vy_um
            raw_df["Centroid X \u00b5m"] = vx_um
            raw_df["Centroid Y \u00b5m"] = vy_um
            raw_df["Pos_X"] = vx_um
            raw_df["Pos_Y"] = vy_um
            raw_df["area_um2"] = area_um2
            if area_col is not None:
                raw_df["area"] = area_um2

        block_frames.append(raw_df)

    out = pd.concat(block_frames, ignore_index=True)
    out["cell_id"] = np.arange(len(out), dtype=np.int64)

    rep_cols_added: List[str] = []
    if replicate_metadata_df is not None:
        rep_df = replicate_metadata_df.copy()
        if replicate_join_col not in rep_df.columns and rep_df.index.name == replicate_join_col:
            rep_df = rep_df.reset_index()
        if replicate_join_col not in rep_df.columns:
            raise ValueError(
                f"replicate_join_col {replicate_join_col!r} not found in replicate_metadata_df."
            )
        rep_keys = _normalize_core_id_series(rep_df[replicate_join_col])
        rep_valid = rep_df.assign(_join_key=rep_keys)
        rep_valid = (
            rep_valid[rep_valid["_join_key"] != ""]
            .drop_duplicates(subset=["_join_key"], keep="first")
            .set_index("_join_key")
        )
        for col in rep_df.columns:
            if col == replicate_join_col or col in out.columns:
                continue
            out[col] = out["core_id"].map(rep_valid[col])
            rep_cols_added.append(str(col))

    # Canonically order columns: metadata -> prior markers -> alphabetically sorted non-prior markers -> morphology/rest
    prior_marker_cols = [m for m in ORDERED_MARKERS if m in all_marker_cols and m in out.columns]
    non_prior_marker_cols = sorted(
        [m for m in all_marker_cols if m not in set(ORDERED_MARKERS) and m in out.columns],
        key=str,
    )
    lead_pref = [
        "cell_id",
        "cell_uid",
        "block_id",
        "core_id",
        GROUP_COL,
        "source_row_idx",
        "voron_x",
        "voron_y",
        "voron_x_px",
        "voron_y_px",
        "Centroid X \u00b5m",
        "Centroid Y \u00b5m",
        "Pos_X",
        "Pos_Y",
        "pixel_size_um",
        MANUAL_GATING_COL,
        "qc_artifact_mask",
        "qc_artifact_reason",
        *rep_cols_added,
    ]
    lead_cols = [c for c in dict.fromkeys(lead_pref) if c in out.columns and c not in all_marker_cols]
    placed = set(lead_cols) | set(prior_marker_cols) | set(non_prior_marker_cols)
    morph_pref = [
        "area",
        "area_um2",
        "area_px2",
        "dilated_area",
        "annular_area",
        "DNA_Amount",
        "circularity",
        "sphericity",
        "eccentricity",
        "elongation",
    ]
    morph_tail = [c for c in morph_pref if c in out.columns and c not in placed]
    placed |= set(morph_tail)
    other_tail = sorted([c for c in out.columns if c not in placed], key=str)
    out = out[lead_cols + prior_marker_cols + non_prior_marker_cols + morph_tail + other_tail]

    if rep_cols_added:
        out.attrs["replicate_metadata_cols"] = list(rep_cols_added)
    if block_pixel_size_um is not None:
        out.attrs.update(
            {
                "coordinate_units": "um",
                "scale_factor": 1.0,
                "scale_calibrated": True,
                "block_pixel_size_um": {str(k): float(v) for k, v in block_pixel_size_um.items()},
            }
        )
    return out


__all__ = [
    "build_prior_from_rules",
    "classify_default_channel_roles",
    "clean_cell_features",
    "detect_available_markers",
    "load_external_cohort_table",
    "load_multiblock_cohort_tables",
    "load_prior_marker_info",
    "prepare_cohort_dataframe",
    "save_prior_marker_info",
]
