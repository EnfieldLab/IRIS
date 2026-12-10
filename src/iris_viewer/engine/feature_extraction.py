"""Single-cell morphological and multi-channel intensity feature extraction.

- Extracts morphology via single-pass CSR geometry + scikit-image boundary/shape props
- Streams each image channel once across all compartments using vectorized CSR reduceat/lexsort
- Supports whole-cell, nuclear, cytoplasm, membrane, and N/C ratio compartments
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from skimage.measure import regionprops_table
from skimage.segmentation import find_boundaries

from iris_viewer.engine.artifact_qc import QC_ID_TO_CLASS

MORPHOLOGY_FEATURES: Dict[str, str] = {
    "area": "Area (px²)",
    "perimeter": "Perimeter (px)",
    "eccentricity": "Eccentricity",
    "solidity": "Solidity",
    "major_axis_length": "Major Axis Length (px)",
    "minor_axis_length": "Minor Axis Length (px)",
    "orientation": "Orientation (rad)",
    "extent": "Extent",
    "equivalent_diameter_area": "Equivalent Diameter (px)",
    "circularity": "Circularity",
    "compactness": "Compactness",
    "elongation": "Elongation",
}

_DERIVED_MORPHOLOGY_DEPS: Dict[str, tuple[str, ...]] = {
    "circularity": ("area", "perimeter"),
    "compactness": ("area", "perimeter"),
    "elongation": ("major_axis_length", "minor_axis_length"),
}

INTENSITY_FEATURES: List[str] = ["mean", "median", "std", "min", "max", "sum"]

_INTENSITY_STAT_EMIT_ORDER: Tuple[str, ...] = ("mean", "max", "min", "sum", "median", "std")

_SKIMAGE_ONLY_MORPH_PROPS: frozenset[str] = frozenset({"perimeter", "solidity"})
_MOMENT_MORPH_PROPS: frozenset[str] = frozenset(
    {"eccentricity", "major_axis_length", "minor_axis_length", "orientation"}
)


@dataclass(frozen=True)
class _CompartmentCSR:
    """Pre-sorted CSR pixel index for one labeled compartment mask."""

    unique_ids: np.ndarray
    sorted_flat_idx: np.ndarray
    seg_starts: np.ndarray
    counts: np.ndarray
    counts_f64: np.ndarray
    max_count: int
    seg_codes: Optional[np.ndarray]
    pos_in_seg: Optional[np.ndarray]


def _has_positive_labels(mask: Optional[np.ndarray]) -> bool:
    """Return True when *mask* contains at least one positive instance label."""
    return mask is not None and bool(np.any(np.asarray(mask) > 0))


def _sanitize_label_mask(mask: Optional[np.ndarray]) -> Optional[np.ndarray]:
    """Clamp negative sentinel values (< 0 -> 0) and ensure integer labels."""
    if mask is None:
        return None
    arr = np.asarray(mask)
    if np.issubdtype(arr.dtype, np.unsignedinteger):
        return arr
    if np.issubdtype(arr.dtype, np.integer):
        if np.any(arr < 0):
            return np.where(arr > 0, arr, 0)
        return arr
    return np.where(arr > 0, arr, 0).astype(np.int64, copy=False)


def _label_pixel_counts(mask: np.ndarray, object_ids: pd.Series) -> np.ndarray:
    """Count pixels per positive instance ID safely for arbitrary sparse IDs."""
    arr = _sanitize_label_mask(mask)
    if arr is None or arr.size == 0 or len(object_ids) == 0:
        return np.zeros(len(object_ids), dtype=np.float64)
    pos = arr > 0
    if not np.any(pos):
        return np.zeros(len(object_ids), dtype=np.float64)
    nz = np.asarray(arr[pos], dtype=np.int64)
    uniq_ids, counts = np.unique(nz, return_counts=True)
    mapping = dict(zip(uniq_ids.tolist(), counts.tolist()))
    return object_ids.map(mapping).fillna(0.0).to_numpy(dtype=np.float64)


def custom_sum_intensity(mask: np.ndarray, intensity: np.ndarray) -> float:
    """Compute sum of pixel intensities within the segmented cell mask."""
    return float(np.sum(intensity[mask]))


def custom_median_intensity(mask: np.ndarray, intensity: np.ndarray) -> float:
    """Compute median of pixel intensities within the segmented cell mask."""
    return float(np.median(intensity[mask])) if np.any(mask) else 0.0


def _build_compartment_csr(
    mask: Optional[np.ndarray],
    *,
    need_seg_codes: bool = False,
) -> Optional[_CompartmentCSR]:
    """Sort positive mask pixels once by label ID into CSR segments."""
    safe = _sanitize_label_mask(mask)
    if safe is None or safe.size == 0:
        return None
    contig = np.ascontiguousarray(safe)
    flat = contig.ravel()
    nz_flat_idx = np.flatnonzero(flat > 0)
    if nz_flat_idx.size == 0:
        return None

    nz_labels = flat[nz_flat_idx].astype(np.int64, copy=False)
    order = np.argsort(nz_labels, kind="mergesort")
    sorted_flat_idx = nz_flat_idx[order]
    sorted_labels = nz_labels[order]

    is_start = np.empty(sorted_labels.size, dtype=bool)
    is_start[0] = True
    is_start[1:] = sorted_labels[1:] != sorted_labels[:-1]
    seg_starts = np.flatnonzero(is_start).astype(np.int64, copy=False)
    unique_ids = sorted_labels[seg_starts]

    counts = np.empty(seg_starts.size, dtype=np.int64)
    counts[:-1] = seg_starts[1:] - seg_starts[:-1]
    counts[-1] = sorted_labels.size - seg_starts[-1]
    counts_f64 = counts.astype(np.float64)
    max_count = int(counts.max()) if counts.size > 0 else 0
    if need_seg_codes:
        seg_codes = np.repeat(np.arange(unique_ids.size, dtype=np.int64), counts)
        if max_count <= 1024 and unique_ids.size * max_count <= 4 * max(sorted_labels.size, 1):
            pos_in_seg: Optional[np.ndarray] = (
                np.arange(sorted_labels.size, dtype=np.int64) - np.repeat(seg_starts, counts)
            )
        else:
            pos_in_seg = None
    else:
        seg_codes = None
        pos_in_seg = None
    return _CompartmentCSR(
        unique_ids=unique_ids,
        sorted_flat_idx=sorted_flat_idx,
        seg_starts=seg_starts,
        counts=counts,
        counts_f64=counts_f64,
        max_count=max_count,
        seg_codes=seg_codes,
        pos_in_seg=pos_in_seg,
    )


def _with_seg_codes(csr: Optional[_CompartmentCSR]) -> Optional[_CompartmentCSR]:
    """Ensure ``csr.seg_codes`` (and ``pos_in_seg`` when compact) are populated for median."""
    if csr is None or csr.seg_codes is not None:
        return csr
    seg_codes = np.repeat(np.arange(csr.unique_ids.size, dtype=np.int64), csr.counts)
    total_nz = csr.sorted_flat_idx.size
    if csr.max_count <= 1024 and csr.unique_ids.size * csr.max_count <= 4 * max(total_nz, 1):
        pos_in_seg: Optional[np.ndarray] = (
            np.arange(total_nz, dtype=np.int64) - np.repeat(csr.seg_starts, csr.counts)
        )
    else:
        pos_in_seg = None
    return _CompartmentCSR(
        unique_ids=csr.unique_ids,
        sorted_flat_idx=csr.sorted_flat_idx,
        seg_starts=csr.seg_starts,
        counts=csr.counts,
        counts_f64=csr.counts_f64,
        max_count=csr.max_count,
        seg_codes=seg_codes,
        pos_in_seg=pos_in_seg,
    )


def _map_ids_to_object_rows(
    object_ids_arr: np.ndarray,
    comp_ids: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, bool]:
    """Map sorted ``comp_ids`` onto sorted ``object_ids_arr`` rows."""
    n_rows = object_ids_arr.size
    if n_rows == 0 or comp_ids.size == 0:
        return np.empty(0, dtype=np.int64), np.zeros(comp_ids.size, dtype=bool), False
    if comp_ids.size == n_rows and np.array_equal(comp_ids, object_ids_arr):
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=bool), True
    idx = np.searchsorted(object_ids_arr, comp_ids)
    clipped = np.minimum(idx, n_rows - 1)
    valid = (idx < n_rows) & (object_ids_arr[clipped] == comp_ids)
    return idx[valid], valid, False


def _align_comp_values(
    values: Optional[np.ndarray],
    n_rows: int,
    target_rows: np.ndarray,
    valid_mask: np.ndarray,
    is_exact: bool,
    *,
    fill_value: float = np.nan,
) -> np.ndarray:
    """Align compartment-ordered values to ``object_ids_arr`` rows, filling missing slots."""
    if values is None:
        return np.full(n_rows, fill_value, dtype=np.float64)
    if is_exact:
        return values.astype(np.float64, copy=False)
    out = np.full(n_rows, fill_value, dtype=np.float64)
    if target_rows.size > 0:
        out[target_rows] = values[valid_mask]
    return out


def _compute_csr_stats_for_plane(
    ch_flat: np.ndarray,
    csr: _CompartmentCSR,
    stats_needed: Sequence[str],
    *,
    need_mean: bool = False,
) -> Dict[str, np.ndarray]:
    """Compute intensity statistics for one 2D channel plane using CSR reduceat/lexsort."""
    vals = ch_flat[csr.sorted_flat_idx].astype(np.float64, copy=False)
    stats_set = set(stats_needed)
    want_sum = "sum" in stats_set
    want_mean = need_mean or ("mean" in stats_set)
    want_std = "std" in stats_set

    out: Dict[str, np.ndarray] = {}
    means: Optional[np.ndarray] = None
    if want_sum or want_mean or want_std:
        sums = np.add.reduceat(vals, csr.seg_starts)
        if want_sum:
            out["sum"] = sums
        if want_mean or want_std:
            means = sums / csr.counts_f64
        if want_mean:
            assert means is not None
            out["mean"] = means

    if "min" in stats_set:
        out["min"] = np.minimum.reduceat(vals, csr.seg_starts)
    if "max" in stats_set:
        out["max"] = np.maximum.reduceat(vals, csr.seg_starts)
    if want_std:
        assert means is not None
        centered = vals - np.repeat(means, csr.counts)
        var_v = np.add.reduceat(centered * centered, csr.seg_starts) / csr.counts_f64
        out["std"] = np.sqrt(np.maximum(0.0, var_v))
    if "median" in stats_set:
        assert csr.seg_codes is not None
        if csr.pos_in_seg is not None and not np.isnan(vals).any():
            n_segs = csr.unique_ids.size
            grid = np.full((n_segs, csr.max_count), np.inf, dtype=np.float64)
            grid[csr.seg_codes, csr.pos_in_seg] = vals
            sgrid = np.sort(grid, axis=1, kind="quicksort")
            row_idx = np.arange(n_segs, dtype=np.int64)
            out["median"] = 0.5 * (
                sgrid[row_idx, (csr.counts - 1) >> 1] + sgrid[row_idx, csr.counts >> 1]
            )
        else:
            med_order = np.lexsort((vals, csr.seg_codes))
            sorted_vals = vals[med_order]
            mid_lo = csr.seg_starts + ((csr.counts - 1) >> 1)
            mid_hi = csr.seg_starts + (csr.counts >> 1)
            out["median"] = 0.5 * (sorted_vals[mid_lo] + sorted_vals[mid_hi])

    return out


def _compute_csr_morphology(
    base_mask: np.ndarray,
    base_csr: _CompartmentCSR,
    native_morph_keys: List[str],
) -> Dict[str, np.ndarray]:
    """Extract centroids and requested morphological properties via CSR + minimal regionprops."""
    width = int(base_mask.shape[1])
    starts = base_csr.seg_starts
    counts = base_csr.counts
    counts_f = base_csr.counts_f64

    ys = (base_csr.sorted_flat_idx // width).astype(np.float64)
    xs = (base_csr.sorted_flat_idx % width).astype(np.float64)
    cy = np.add.reduceat(ys, starts) / counts_f
    cx = np.add.reduceat(xs, starts) / counts_f

    props: Dict[str, np.ndarray] = {
        "Pos_Y": cy,
        "Pos_X": cx,
    }
    key_set = set(native_morph_keys)

    if "area" in key_set:
        props["area"] = counts_f.copy()
    if "equivalent_diameter_area" in key_set:
        props["equivalent_diameter_area"] = 2.0 * np.sqrt(counts_f / np.pi)
    if "extent" in key_set:
        min_y = np.minimum.reduceat(ys, starts)
        max_y = np.maximum.reduceat(ys, starts)
        min_x = np.minimum.reduceat(xs, starts)
        max_x = np.maximum.reduceat(xs, starts)
        box_area = (max_y - min_y + 1.0) * (max_x - min_x + 1.0)
        props["extent"] = counts_f / box_area

    if key_set & _MOMENT_MORPH_PROPS:
        dy = ys - np.repeat(cy, counts)
        dx = xs - np.repeat(cx, counts)
        mu20 = np.add.reduceat(dy * dy, starts) / counts_f
        mu02 = np.add.reduceat(dx * dx, starts) / counts_f
        mu11 = np.add.reduceat(dy * dx, starts) / counts_f
        common = np.sqrt(4.0 * mu11 * mu11 + (mu20 - mu02) ** 2)
        lam1 = 0.5 * (mu20 + mu02 + common)
        lam2 = np.maximum(0.0, 0.5 * (mu20 + mu02 - common))
        if "eccentricity" in key_set:
            props["eccentricity"] = np.where(
                lam1 > 0.0,
                np.sqrt(np.maximum(0.0, 1.0 - lam2 / np.where(lam1 > 0.0, lam1, 1.0))),
                0.0,
            )
        if "major_axis_length" in key_set:
            props["major_axis_length"] = 4.0 * np.sqrt(lam1)
        if "minor_axis_length" in key_set:
            props["minor_axis_length"] = 4.0 * np.sqrt(lam2)
        if "orientation" in key_set:
            diff = mu20 - mu02
            props["orientation"] = np.where(
                diff == 0.0,
                np.where(mu11 > 0.0, np.pi / 4.0, -np.pi / 4.0),
                0.5 * np.arctan2(2.0 * mu11, diff),
            )

    ski_props = [k for k in native_morph_keys if k in _SKIMAGE_ONLY_MORPH_PROPS]
    if ski_props:
        try:
            ski_table = regionprops_table(base_mask, properties=["label"] + ski_props)
            ski_ids = np.asarray(ski_table["label"], dtype=np.int64)
            target_rows, valid_mask, is_exact = _map_ids_to_object_rows(
                base_csr.unique_ids, ski_ids
            )
            n_rows = base_csr.unique_ids.size
            for sk in ski_props:
                vals = np.asarray(ski_table[sk], dtype=np.float64)
                props[sk] = _align_comp_values(
                    vals, n_rows, target_rows, valid_mask, is_exact, fill_value=np.nan
                )
        except Exception:
            pass

    return props


def _compute_compartment_intensities(
    comp_mask: np.ndarray,
    raw_image: np.ndarray,
    markers: List[str],
    intensity_stats: List[str],
    object_ids: pd.Series,
    infix: str = "",
) -> Dict[str, np.ndarray]:
    """Extract intensity stats per marker on a compartment mask aligned to ``object_ids``."""
    out: Dict[str, np.ndarray] = {}
    n_channels = min(int(raw_image.shape[0]), len(markers))
    if n_channels == 0 or not intensity_stats:
        return out

    stat_order = [s for s in _INTENSITY_STAT_EMIT_ORDER if s in intensity_stats]
    if not stat_order:
        return out

    col_prefix = f"_{infix}" if infix else ""
    n_rows = len(object_ids)
    obj_ids_arr = object_ids.to_numpy(dtype=np.int64, copy=False)
    is_sorted = bool(n_rows <= 1 or np.all(obj_ids_arr[:-1] < obj_ids_arr[1:]))
    csr = _build_compartment_csr(comp_mask, need_seg_codes=("median" in stat_order))

    if csr is None:
        nan_col = np.full(n_rows, np.nan, dtype=np.float64)
        for ch_idx in range(n_channels):
            marker_name = markers[ch_idx]
            for stat in stat_order:
                out[f"{marker_name}{col_prefix}_{stat}"] = nan_col.copy()
        return out

    if is_sorted:
        target_rows, valid_mask, is_exact = _map_ids_to_object_rows(obj_ids_arr, csr.unique_ids)
    else:
        target_rows, valid_mask, is_exact = np.empty(0, dtype=np.int64), np.empty(0, dtype=bool), False

    for ch_idx in range(n_channels):
        marker_name = markers[ch_idx]
        plane = raw_image[ch_idx]
        if hasattr(plane, "compute"):
            plane = plane.compute()
        ch_data = np.asarray(plane)
        if not ch_data.flags.c_contiguous:
            ch_data = np.ascontiguousarray(ch_data)
        ch_stats = _compute_csr_stats_for_plane(ch_data.ravel(), csr, stat_order)

        for stat in stat_order:
            vals = ch_stats[stat]
            if is_sorted:
                out[f"{marker_name}{col_prefix}_{stat}"] = _align_comp_values(
                    vals, n_rows, target_rows, valid_mask, is_exact, fill_value=np.nan
                )
            else:
                mapping = dict(zip(csr.unique_ids.tolist(), vals.tolist()))
                out[f"{marker_name}{col_prefix}_{stat}"] = (
                    object_ids.map(mapping).to_numpy(dtype=np.float64)
                )

        del plane, ch_data

    return out


def _assign_annotated_regions(
    df: pd.DataFrame,
    base_mask: np.ndarray,
    annotated_region_mask: np.ndarray,
    region_id_to_name: Optional[Dict[int, str]],
) -> None:
    """Assign ``df['Annotated_Region']`` via positive-ID majority vote with centroid fallback."""
    reg_arr = _sanitize_label_mask(annotated_region_mask)
    base_arr = _sanitize_label_mask(base_mask)
    if (
        reg_arr is None
        or base_arr is None
        or reg_arr.ndim != 2
        or reg_arr.shape != base_arr.shape
        or len(df) == 0
    ):
        return

    h, w = base_arr.shape
    obj_ids = df["ObjectNumber"].to_numpy(dtype=np.int64)
    best_rid_map: Dict[int, int] = {}

    pos = (base_arr > 0) & (reg_arr > 0)
    if np.any(pos):
        cell_nz = np.asarray(base_arr[pos], dtype=np.int64)
        reg_nz = np.asarray(reg_arr[pos], dtype=np.int64)
        uniq_cells, cell_inv = np.unique(cell_nz, return_inverse=True)
        n_uniq = len(uniq_cells)
        best_count = np.zeros(n_uniq, dtype=np.int64)
        best_rid = np.zeros(n_uniq, dtype=np.int64)
        for rid in np.unique(reg_nz):
            rid_int = int(rid)
            if rid_int <= 0:
                continue
            counts = np.bincount(cell_inv[reg_nz == rid_int], minlength=n_uniq)
            better = counts > best_count
            best_count = np.where(better, counts, best_count)
            best_rid = np.where(better, rid_int, best_rid)
        best_rid_map = {
            int(cid): int(rid_val)
            for cid, rid_val in zip(uniq_cells.tolist(), best_rid.tolist())
            if rid_val > 0
        }

    id_lookup = QC_ID_TO_CLASS if region_id_to_name is None else region_id_to_name
    pos_y = df["Pos_Y"].to_numpy(dtype=np.float64)
    pos_x = df["Pos_X"].to_numpy(dtype=np.float64)

    region_names: List[str] = []
    for cid, py, px in zip(obj_ids, pos_y, pos_x):
        assigned_rid = best_rid_map.get(int(cid), 0)
        if assigned_rid <= 0:
            ry = min(h - 1, max(0, int(round(float(py)))))
            rx = min(w - 1, max(0, int(round(float(px)))))
            assigned_rid = int(reg_arr[ry, rx])
        if assigned_rid <= 0:
            region_names.append("Unannotated")
        else:
            region_names.append(str(id_lookup.get(assigned_rid, f"Region_{assigned_rid}")))

    df["Annotated_Region"] = region_names


def extract_cell_features(
    mask: np.ndarray,
    raw_image: Optional[np.ndarray],
    markers: List[str],
    scale_factor: float = 1.0,
    selected_morphology: Optional[List[str]] = None,
    selected_intensity: Optional[List[str]] = None,
    cytoplasm_mask: Optional[np.ndarray] = None,
    compartments: Optional[List[str]] = None,
    calibrated: Optional[bool] = None,
    annotated_region_mask: Optional[np.ndarray] = None,
    region_id_to_name: Optional[Dict[int, str]] = None,
) -> pd.DataFrame:
    """Extract single-cell morphology and multi-channel intensity statistics.

    - Promotes ``cytoplasm_mask`` to the primary mask when nuclear labels are empty
    - Resolves requested compartments once and streams each channel in a single CSR pass
    - Emits ``np.nan`` for missing-compartment intensities while preserving ``area == 0``
    """
    raw_scale = float(scale_factor)
    is_cal = (raw_scale != 1.0) if calibrated is None else bool(calibrated)
    eff_scale = raw_scale if (is_cal and raw_scale > 0.0) else 1.0
    length_unit = "µm" if is_cal else "px"
    area_unit = "µm²" if is_cal else "px²"

    mask = _sanitize_label_mask(mask)
    cytoplasm_mask = _sanitize_label_mask(cytoplasm_mask)
    annotated_region_mask = _sanitize_label_mask(annotated_region_mask)

    has_nuc = _has_positive_labels(mask)
    has_cyto_in = _has_positive_labels(cytoplasm_mask)
    if not has_nuc and not has_cyto_in:
        empty_df = pd.DataFrame()
        empty_df.attrs["length_unit"] = length_unit
        empty_df.attrs["area_unit"] = area_unit
        return empty_df

    if not has_nuc and has_cyto_in:
        mask = np.asarray(cytoplasm_mask)
        cytoplasm_mask = None
        has_cyto = False
    else:
        has_cyto = has_cyto_in

    morph_keys = (
        list(MORPHOLOGY_FEATURES.keys())
        if selected_morphology is None
        else [k for k in selected_morphology if k in MORPHOLOGY_FEATURES]
    )
    intensity_stats = (
        INTENSITY_FEATURES.copy()
        if selected_intensity is None
        else [s for s in selected_intensity if s in INTENSITY_FEATURES]
    )

    if compartments is not None:
        active_compartments = set(compartments)
        multi_compartment = len(active_compartments) > 0
    else:
        multi_compartment = cytoplasm_mask is not None
        active_compartments = (
            {"whole_cell", "nuclear", "cytoplasm", "membrane", "nc_ratio"}
            if multi_compartment
            else set()
        )

    assert mask is not None
    whole_mask = np.where(cytoplasm_mask > 0, cytoplasm_mask, mask) if has_cyto else mask
    base_is_nuc = not (multi_compartment and has_cyto and "whole_cell" in active_compartments)
    base_mask = mask if base_is_nuc else whole_mask

    native_morph_set = set(morph_keys) - set(_DERIVED_MORPHOLOGY_DEPS.keys())
    temp_dep_cols: set[str] = set()
    for dkey in morph_keys:
        for dep in _DERIVED_MORPHOLOGY_DEPS.get(dkey, ()):
            if dep not in native_morph_set:
                native_morph_set.add(dep)
                temp_dep_cols.add(dep)

    native_morph_keys = [
        k for k in MORPHOLOGY_FEATURES if k not in _DERIVED_MORPHOLOGY_DEPS and k in native_morph_set
    ]

    stat_order = [s for s in _INTENSITY_STAT_EMIT_ORDER if s in intensity_stats]
    has_image = raw_image is not None and len(markers) > 0
    n_channels = min(int(raw_image.shape[0]), len(markers)) if has_image else 0
    need_median = "median" in stat_order

    do_base = bool(n_channels > 0 and stat_order and (not multi_compartment or "whole_cell" in active_compartments))
    do_nuc = bool(n_channels > 0 and multi_compartment and stat_order and "nuclear" in active_compartments)
    do_cyto = bool(n_channels > 0 and multi_compartment and stat_order and "cytoplasm" in active_compartments)
    do_mem = bool(n_channels > 0 and multi_compartment and stat_order and "membrane" in active_compartments)
    do_nc = bool(n_channels > 0 and multi_compartment and "nc_ratio" in active_compartments)

    base_csr = _build_compartment_csr(base_mask, need_seg_codes=bool(do_base and need_median))
    if base_csr is None:
        empty_df = pd.DataFrame()
        empty_df.attrs["length_unit"] = length_unit
        empty_df.attrs["area_unit"] = area_unit
        return empty_df

    object_ids_arr = base_csr.unique_ids
    n_rows = object_ids_arr.size

    morph_vals = _compute_csr_morphology(base_mask, base_csr, native_morph_keys)
    columns_dict: Dict[str, np.ndarray] = {
        "ObjectNumber": object_ids_arr.astype(np.int64, copy=False),
        "Pos_Y": morph_vals["Pos_Y"],
        "Pos_X": morph_vals["Pos_X"],
    }
    for k in native_morph_keys:
        if k in morph_vals:
            columns_dict[k] = morph_vals[k]

    if "circularity" in morph_keys or "compactness" in morph_keys:
        if "area" in columns_dict and "perimeter" in columns_dict:
            area_px = columns_dict["area"]
            perim_px = columns_dict["perimeter"]
            if "circularity" in morph_keys:
                columns_dict["circularity"] = np.where(
                    perim_px > 0.0,
                    np.clip(
                        (4.0 * np.pi * area_px) / np.where(perim_px > 0.0, perim_px ** 2, 1.0),
                        0.0,
                        1.0,
                    ),
                    np.nan,
                )
            if "compactness" in morph_keys:
                columns_dict["compactness"] = np.where(
                    area_px > 0.0,
                    (perim_px ** 2) / np.where(area_px > 0.0, 4.0 * np.pi * area_px, 1.0),
                    np.nan,
                )

    if "elongation" in morph_keys and (
        "major_axis_length" in columns_dict and "minor_axis_length" in columns_dict
    ):
        maj_px = columns_dict["major_axis_length"]
        min_px = columns_dict["minor_axis_length"]
        columns_dict["elongation"] = np.where(
            min_px > 1e-12,
            maj_px / np.where(min_px > 1e-12, min_px, 1.0),
            np.nan,
        )

    for dep_col in temp_dep_cols:
        columns_dict.pop(dep_col, None)

    area_scale = eff_scale ** 2
    if eff_scale != 1.0:
        if "area" in columns_dict:
            columns_dict["area"] = columns_dict["area"] * area_scale
        for linear_col in (
            "perimeter",
            "major_axis_length",
            "minor_axis_length",
            "equivalent_diameter_area",
        ):
            if linear_col in columns_dict:
                columns_dict[linear_col] = columns_dict[linear_col] * eff_scale

    # Build compartment CSRs once up front (reusing base_csr whenever identical)
    nuc_csr: Optional[_CompartmentCSR] = None
    cyto_csr: Optional[_CompartmentCSR] = None
    mem_csr: Optional[_CompartmentCSR] = None

    if multi_compartment:
        if base_is_nuc:
            nuc_csr = _with_seg_codes(base_csr) if (do_nuc and need_median) else base_csr
        else:
            nuc_csr = _build_compartment_csr(mask, need_seg_codes=bool(do_nuc and need_median))

        if has_cyto:
            assert cytoplasm_mask is not None
            cyto_ring_mask = np.where((cytoplasm_mask > 0) & (mask == 0), cytoplasm_mask, 0)
            cyto_csr = _build_compartment_csr(
                cyto_ring_mask, need_seg_codes=bool(do_cyto and need_median)
            )
            del cyto_ring_mask
        else:
            cyto_csr = None

        if nuc_csr is not None:
            nuc_trows, nuc_vmask, nuc_exact = _map_ids_to_object_rows(
                object_ids_arr, nuc_csr.unique_ids
            )
            nuc_area_arr = _align_comp_values(
                nuc_csr.counts_f64 * area_scale,
                n_rows,
                nuc_trows,
                nuc_vmask,
                nuc_exact,
                fill_value=0.0,
            )
        else:
            nuc_trows, nuc_vmask, nuc_exact = np.empty(0, dtype=np.int64), np.empty(0, dtype=bool), False
            nuc_area_arr = np.zeros(n_rows, dtype=np.float64)

        if cyto_csr is not None:
            cyto_trows, cyto_vmask, cyto_exact = _map_ids_to_object_rows(
                object_ids_arr, cyto_csr.unique_ids
            )
            cyto_area_arr = _align_comp_values(
                cyto_csr.counts_f64 * area_scale,
                n_rows,
                cyto_trows,
                cyto_vmask,
                cyto_exact,
                fill_value=0.0,
            )
        else:
            cyto_trows, cyto_vmask, cyto_exact = np.empty(0, dtype=np.int64), np.empty(0, dtype=bool), False
            cyto_area_arr = np.zeros(n_rows, dtype=np.float64)

        columns_dict["nuclear_area"] = nuc_area_arr
        columns_dict["cyto_area"] = cyto_area_arr
        columns_dict["nc_area_ratio"] = np.where(
            cyto_area_arr > 0.0,
            nuc_area_arr / np.where(cyto_area_arr > 0.0, cyto_area_arr, 1.0),
            np.nan,
        )
    else:
        nuc_trows, nuc_vmask, nuc_exact = np.empty(0, dtype=np.int64), np.empty(0, dtype=bool), False
        cyto_trows, cyto_vmask, cyto_exact = np.empty(0, dtype=np.int64), np.empty(0, dtype=bool), False

    if do_mem:
        mem_bounds = find_boundaries(whole_mask, mode="inner")
        mem_mask = np.where(mem_bounds, whole_mask, 0)
        mem_csr = _build_compartment_csr(mem_mask, need_seg_codes=need_median)
        del mem_bounds, mem_mask
        if mem_csr is not None:
            mem_trows, mem_vmask, mem_exact = _map_ids_to_object_rows(
                object_ids_arr, mem_csr.unique_ids
            )
        else:
            mem_trows, mem_vmask, mem_exact = np.empty(0, dtype=np.int64), np.empty(0, dtype=bool), False
    else:
        mem_trows, mem_vmask, mem_exact = np.empty(0, dtype=np.int64), np.empty(0, dtype=bool), False

    # Single-pass channel streaming across all active compartments
    if n_channels > 0 and (do_base or do_nuc or do_cyto or do_mem or do_nc):
        assert raw_image is not None
        base_cols: Dict[str, np.ndarray] = {}
        nuc_cols: Dict[str, np.ndarray] = {}
        cyto_cols: Dict[str, np.ndarray] = {}
        mem_cols: Dict[str, np.ndarray] = {}
        nc_cols: Dict[str, np.ndarray] = {}

        nan_template = np.full(n_rows, np.nan, dtype=np.float64)
        base_is_same_as_nuc = base_is_nuc

        for ch_idx in range(n_channels):
            mname = markers[ch_idx]
            plane = raw_image[ch_idx]
            if hasattr(plane, "compute"):
                plane = plane.compute()
            ch_data = np.asarray(plane)
            if not ch_data.flags.c_contiguous:
                ch_data = np.ascontiguousarray(ch_data)
            ch_flat = ch_data.ravel()

            base_stats: Optional[Dict[str, np.ndarray]] = None
            if do_base:
                base_stats = _compute_csr_stats_for_plane(
                    ch_flat,
                    base_csr,
                    stat_order,
                    need_mean=bool(do_nc and base_is_same_as_nuc),
                )
                for st in stat_order:
                    base_cols[f"{mname}_{st}"] = base_stats[st]

            nuc_mean_aligned: Optional[np.ndarray] = None
            if do_nuc or do_nc:
                if base_stats is not None and base_is_same_as_nuc:
                    nuc_stats = base_stats
                elif nuc_csr is not None:
                    nuc_stats = _compute_csr_stats_for_plane(
                        ch_flat,
                        nuc_csr,
                        stat_order if do_nuc else (),
                        need_mean=do_nc,
                    )
                else:
                    nuc_stats = None

                if do_nuc:
                    for st in stat_order:
                        nuc_cols[f"{mname}_nuc_{st}"] = _align_comp_values(
                            None if nuc_stats is None else nuc_stats[st],
                            n_rows,
                            nuc_trows,
                            nuc_vmask,
                            nuc_exact,
                            fill_value=np.nan,
                        )
                if do_nc:
                    if do_nuc and f"{mname}_nuc_mean" in nuc_cols:
                        nuc_mean_aligned = nuc_cols[f"{mname}_nuc_mean"]
                    else:
                        nuc_mean_aligned = _align_comp_values(
                            None if nuc_stats is None else nuc_stats["mean"],
                            n_rows,
                            nuc_trows,
                            nuc_vmask,
                            nuc_exact,
                            fill_value=np.nan,
                        )

            cyto_mean_aligned: Optional[np.ndarray] = None
            if do_cyto or do_nc:
                if cyto_csr is not None:
                    cyto_stats = _compute_csr_stats_for_plane(
                        ch_flat,
                        cyto_csr,
                        stat_order if do_cyto else (),
                        need_mean=do_nc,
                    )
                else:
                    cyto_stats = None

                if do_cyto:
                    for st in stat_order:
                        cyto_cols[f"{mname}_cyto_{st}"] = _align_comp_values(
                            None if cyto_stats is None else cyto_stats[st],
                            n_rows,
                            cyto_trows,
                            cyto_vmask,
                            cyto_exact,
                            fill_value=np.nan,
                        )
                if do_nc:
                    if do_cyto and f"{mname}_cyto_mean" in cyto_cols:
                        cyto_mean_aligned = cyto_cols[f"{mname}_cyto_mean"]
                    else:
                        cyto_mean_aligned = _align_comp_values(
                            None if cyto_stats is None else cyto_stats["mean"],
                            n_rows,
                            cyto_trows,
                            cyto_vmask,
                            cyto_exact,
                            fill_value=np.nan,
                        )

            if do_mem:
                if mem_csr is not None:
                    mem_stats = _compute_csr_stats_for_plane(ch_flat, mem_csr, stat_order)
                    for st in stat_order:
                        mem_cols[f"{mname}_mem_{st}"] = _align_comp_values(
                            mem_stats[st],
                            n_rows,
                            mem_trows,
                            mem_vmask,
                            mem_exact,
                            fill_value=np.nan,
                        )
                else:
                    for st in stat_order:
                        mem_cols[f"{mname}_mem_{st}"] = nan_template.copy()

            if do_nc:
                assert nuc_mean_aligned is not None and cyto_mean_aligned is not None
                valid_nc = (
                    np.isfinite(nuc_mean_aligned)
                    & np.isfinite(cyto_mean_aligned)
                    & (cyto_mean_aligned > 1e-12)
                )
                nc_arr = np.full(n_rows, np.nan, dtype=np.float64)
                nc_arr[valid_nc] = nuc_mean_aligned[valid_nc] / cyto_mean_aligned[valid_nc]
                nc_cols[f"{mname}_nc_ratio"] = nc_arr

            del plane, ch_data, ch_flat

        columns_dict.update(base_cols)
        columns_dict.update(nuc_cols)
        columns_dict.update(cyto_cols)
        columns_dict.update(mem_cols)
        columns_dict.update(nc_cols)

    df = pd.DataFrame(columns_dict)

    if annotated_region_mask is not None:
        _assign_annotated_regions(df, base_mask, annotated_region_mask, region_id_to_name)

    df.attrs["length_unit"] = length_unit
    df.attrs["area_unit"] = area_unit
    return df
