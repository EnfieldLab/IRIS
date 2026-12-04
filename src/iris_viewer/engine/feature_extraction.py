"""Single-cell morphological and multi-channel intensity feature extraction.

- Extracts morphology via scikit-image ``regionprops_table``
- Supports whole-cell, nuclear, cytoplasm, membrane, and N/C ratio compartments
"""
from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from skimage.measure import regionprops_table

from iris_viewer.engine.artifact_qc import QC_ID_TO_CLASS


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

_INTENSITY_PROP_MAP: Dict[str, str] = {
    "mean": "intensity_mean",
    "max": "intensity_max",
    "min": "intensity_min",
}


def custom_sum_intensity(mask: np.ndarray, intensity: np.ndarray) -> float:
    """Compute sum of pixel intensities within the segmented cell mask."""
    return float(np.sum(intensity[mask]))


def custom_median_intensity(mask: np.ndarray, intensity: np.ndarray) -> float:
    """Compute median of pixel intensities within the segmented cell mask."""
    return float(np.median(intensity[mask])) if np.any(mask) else 0.0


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
    n_channels = min(raw_image.shape[0], len(markers))
    if n_channels == 0 or not intensity_stats:
        return out

    safe_mask = _sanitize_label_mask(comp_mask)
    has_cells = safe_mask is not None and int(np.max(safe_mask)) > 0
    skimage_props = [_INTENSITY_PROP_MAP[s] for s in intensity_stats if s in _INTENSITY_PROP_MAP]
    extra_props = []
    if "sum" in intensity_stats:
        extra_props.append(custom_sum_intensity)
    if "median" in intensity_stats:
        extra_props.append(custom_median_intensity)
    need_std = "std" in intensity_stats

    if not skimage_props and not extra_props and not need_std:
        return out

    std_pos: Optional[np.ndarray] = None
    std_uniq: Optional[np.ndarray] = None
    std_inv: Optional[np.ndarray] = None
    std_counts: Optional[np.ndarray] = None
    if has_cells and need_std:
        assert safe_mask is not None
        std_pos = safe_mask > 0
        nz_lbls = np.asarray(safe_mask[std_pos], dtype=np.int64)
        std_uniq, std_inv = np.unique(nz_lbls, return_inverse=True)
        std_counts = np.bincount(std_inv, minlength=len(std_uniq)).astype(np.float64)

    zeros = np.zeros(len(object_ids), dtype=np.float64)
    col_prefix = f"_{infix}" if infix else ""

    for ch_idx in range(n_channels):
        marker_name = markers[ch_idx]
        if not has_cells:
            for stat in intensity_stats:
                out[f"{marker_name}{col_prefix}_{stat}"] = zeros.copy()
            continue

        assert safe_mask is not None
        plane = raw_image[ch_idx]
        if hasattr(plane, "compute"):
            plane = plane.compute()
        ch_data = np.asarray(plane)

        if skimage_props or extra_props:
            ch_table = regionprops_table(
                safe_mask,
                intensity_image=ch_data,
                properties=["label"] + skimage_props,
                extra_properties=extra_props,
            )
            lbls = ch_table["label"]

            for req_stat, ski_key in _INTENSITY_PROP_MAP.items():
                if req_stat in intensity_stats:
                    mapping = dict(zip(lbls, ch_table[ski_key]))
                    out[f"{marker_name}{col_prefix}_{req_stat}"] = (
                        object_ids.map(mapping).fillna(0.0).to_numpy(dtype=np.float64)
                    )

            if "sum" in intensity_stats:
                mapping = dict(zip(lbls, ch_table["custom_sum_intensity"]))
                out[f"{marker_name}{col_prefix}_sum"] = (
                    object_ids.map(mapping).fillna(0.0).to_numpy(dtype=np.float64)
                )
            if "median" in intensity_stats:
                mapping = dict(zip(lbls, ch_table["custom_median_intensity"]))
                out[f"{marker_name}{col_prefix}_median"] = (
                    object_ids.map(mapping).fillna(0.0).to_numpy(dtype=np.float64)
                )

        if need_std and std_pos is not None and std_uniq is not None and std_inv is not None:
            assert std_counts is not None
            vals_nz = np.asarray(ch_data[std_pos], dtype=np.float64)
            if vals_nz.size == 0:
                out[f"{marker_name}{col_prefix}_std"] = zeros.copy()
            else:
                shift = float(np.mean(vals_nz))
                shifted = vals_nz - shift
                n_lbls = len(std_uniq)
                sum_v = np.bincount(std_inv, weights=shifted, minlength=n_lbls)
                sum_v2 = np.bincount(std_inv, weights=shifted * shifted, minlength=n_lbls)
                mean_v = sum_v / np.maximum(std_counts, 1.0)
                var_v = np.maximum(0.0, (sum_v2 / np.maximum(std_counts, 1.0)) - mean_v * mean_v)
                std_vals = np.sqrt(var_v)
                mapping = dict(zip(std_uniq.tolist(), std_vals.tolist()))
                out[f"{marker_name}{col_prefix}_std"] = (
                    object_ids.map(mapping).fillna(0.0).to_numpy(dtype=np.float64)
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
    - Resolves requested compartments and computes un-infixed stats for base/whole_cell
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

    whole_mask = np.where(cytoplasm_mask > 0, cytoplasm_mask, mask) if has_cyto else mask
    base_mask = (
        whole_mask
        if (multi_compartment and has_cyto and "whole_cell" in active_compartments)
        else mask
    )

    # Resolve native regionprops properties plus dependencies needed for derived metrics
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
    base_props = ["label", "centroid"]
    regionprops_keys = base_props + native_morph_keys

    try:
        props_table = regionprops_table(base_mask, properties=regionprops_keys)
    except Exception:
        props_table = regionprops_table(base_mask, properties=base_props)

    df = pd.DataFrame(props_table)
    df.rename(
        columns={"label": "ObjectNumber", "centroid-1": "Pos_X", "centroid-0": "Pos_Y"},
        inplace=True,
    )

    # Compute derived scale-invariant shape metrics before dropping dependency columns
    if "circularity" in morph_keys or "compactness" in morph_keys:
        if "area" in df.columns and "perimeter" in df.columns:
            area_px = df["area"].to_numpy(dtype=np.float64)
            perim_px = df["perimeter"].to_numpy(dtype=np.float64)
            if "circularity" in morph_keys:
                df["circularity"] = np.where(
                    perim_px > 0.0,
                    np.clip(
                        (4.0 * np.pi * area_px) / np.where(perim_px > 0.0, perim_px ** 2, 1.0),
                        0.0,
                        1.0,
                    ),
                    np.nan,
                )
            if "compactness" in morph_keys:
                df["compactness"] = np.where(
                    area_px > 0.0,
                    (perim_px ** 2) / np.where(area_px > 0.0, 4.0 * np.pi * area_px, 1.0),
                    np.nan,
                )

    if "elongation" in morph_keys and (
        "major_axis_length" in df.columns and "minor_axis_length" in df.columns
    ):
        maj_px = df["major_axis_length"].to_numpy(dtype=np.float64)
        min_px = df["minor_axis_length"].to_numpy(dtype=np.float64)
        df["elongation"] = np.where(
            min_px > 1e-12,
            maj_px / np.where(min_px > 1e-12, min_px, 1.0),
            np.nan,
        )

    if temp_dep_cols:
        df.drop(columns=[c for c in temp_dep_cols if c in df.columns], inplace=True)

    # Scale calibrated linear and areal metrics
    if eff_scale != 1.0:
        if "area" in df.columns:
            df["area"] *= eff_scale ** 2
        if "perimeter" in df.columns:
            df["perimeter"] *= eff_scale
        if "major_axis_length" in df.columns:
            df["major_axis_length"] *= eff_scale
        if "minor_axis_length" in df.columns:
            df["minor_axis_length"] *= eff_scale
        if "equivalent_diameter_area" in df.columns:
            df["equivalent_diameter_area"] *= eff_scale

    object_ids = df["ObjectNumber"]

    # Fast compartment masks and area ratios when multi-compartment extraction is enabled
    if multi_compartment:
        nuc_area_series = _label_pixel_counts(mask, object_ids) * (eff_scale ** 2)
        if has_cyto:
            cyto_ring_mask = np.where((cytoplasm_mask > 0) & (mask == 0), cytoplasm_mask, 0)
            cyto_area_arr = _label_pixel_counts(cyto_ring_mask, object_ids) * (eff_scale ** 2)
        else:
            cyto_ring_mask = np.zeros_like(mask)
            cyto_area_arr = np.zeros(len(df), dtype=np.float64)

        df["nuclear_area"] = nuc_area_series
        df["cyto_area"] = cyto_area_arr
        df["nc_area_ratio"] = np.where(
            cyto_area_arr > 0.0,
            nuc_area_series / np.where(cyto_area_arr > 0.0, cyto_area_arr, 1.0),
            np.nan,
        )
    else:
        cyto_ring_mask = None

    # Per-channel intensity features
    if raw_image is not None and len(markers) > 0:
        if len(intensity_stats) > 0 and (
            not multi_compartment or "whole_cell" in active_compartments
        ):
            base_cols = _compute_compartment_intensities(
                base_mask, raw_image, markers, intensity_stats, object_ids, infix=""
            )
            for col_name, values in base_cols.items():
                df[col_name] = values

        if multi_compartment:
            if "nuclear" in active_compartments and len(intensity_stats) > 0:
                nuc_cols = _compute_compartment_intensities(
                    mask, raw_image, markers, intensity_stats, object_ids, infix="nuc"
                )
                for col_name, values in nuc_cols.items():
                    df[col_name] = values

            if "cytoplasm" in active_compartments and len(intensity_stats) > 0:
                cyto_cols = _compute_compartment_intensities(
                    cyto_ring_mask, raw_image, markers, intensity_stats, object_ids, infix="cyto"
                )
                for col_name, values in cyto_cols.items():
                    df[col_name] = values

            if "membrane" in active_compartments and len(intensity_stats) > 0:
                from skimage.segmentation import find_boundaries

                mem_bounds = find_boundaries(whole_mask, mode="inner")
                mem_mask = np.where(mem_bounds, whole_mask, 0)
                mem_cols = _compute_compartment_intensities(
                    mem_mask, raw_image, markers, intensity_stats, object_ids, infix="mem"
                )
                for col_name, values in mem_cols.items():
                    df[col_name] = values

            if "nc_ratio" in active_compartments:
                n_channels = min(raw_image.shape[0], len(markers))
                nuc_means: Optional[Dict[str, np.ndarray]] = None
                cyto_means: Optional[Dict[str, np.ndarray]] = None
                for ch_idx in range(n_channels):
                    mname = markers[ch_idx]
                    nuc_key = f"{mname}_nuc_mean"
                    cyto_key = f"{mname}_cyto_mean"
                    if nuc_key in df.columns:
                        nuc_vals = df[nuc_key].to_numpy(dtype=np.float64)
                    else:
                        if nuc_means is None:
                            nuc_means = _compute_compartment_intensities(
                                mask, raw_image, markers, ["mean"], object_ids, infix="nuc"
                            )
                        nuc_vals = nuc_means[nuc_key]

                    if cyto_key in df.columns:
                        cyto_vals = df[cyto_key].to_numpy(dtype=np.float64)
                    else:
                        if cyto_means is None:
                            cyto_means = _compute_compartment_intensities(
                                cyto_ring_mask,
                                raw_image,
                                markers,
                                ["mean"],
                                object_ids,
                                infix="cyto",
                            )
                        cyto_vals = cyto_means[cyto_key]

                    df[f"{mname}_nc_ratio"] = np.where(
                        cyto_vals > 1e-12,
                        nuc_vals / np.where(cyto_vals > 1e-12, cyto_vals, 1.0),
                        np.nan,
                    )

    if annotated_region_mask is not None:
        _assign_annotated_regions(df, base_mask, annotated_region_mask, region_id_to_name)

    df.attrs["length_unit"] = length_unit
    df.attrs["area_unit"] = area_unit
    return df
