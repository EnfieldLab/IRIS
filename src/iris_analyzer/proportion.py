"""IRIS compositional cell proportion and ecological diversity engine.

- ``compute_cell_proportions``: ``total``, ``parent_lineage``, and ``roi_compartment`` proportions plus CLR transform
- ``compute_sample_diversity``: per-sample richness, Shannon H (nats), Pielou J, Simpson 1-D, and inverse Simpson
- ``compute_local_shannon_diversity``: per-cell spatial neighborhood Shannon entropy H_i (nats)
- Sample-level cohort hypothesis testing with FDR adjustment across cell types and diversity metrics
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from iris_analyzer.density import (
    _STATS_COLUMNS,
    ROISpec,
    _build_normalized_sample_lookup,
    _compute_group_stats_table,
    _extract_preserved_categorical_types,
    _normalize_roi_coord_unit,
    _resolve_df_pixel_scale,
    _resolve_sample_and_type_columns,
    _resolve_sample_lookup_value,
    compute_polygon_area_and_filter,
)
from iris_analyzer.graph import (
    _coerce_analyzer_df,
    _drop_missing_donors,
    _extract_valid_donor_value,
    _is_anndata_obj,
    _is_canonical_xy_in_um,
    _sanitize_df_for_h5ad_safe,
    _sanitize_uns_value,
)
from iris_common.engine.statistics import (
    adjust_p_values,
    format_significance,
    run_group_comparison,
    warn_missing_donor_col,
)
from iris_common.schema import (
    COL_CELL_TYPE,
    COL_SAMPLE,
    COL_X,
    COL_Y,
    ensure_canonical_dataframe,
    find_sample_column,
)

_UNASSIGNED_TOKENS = frozenset({"", "unassigned", "nan", "none", "<na>"})


def _unassigned_label_mask(series: pd.Series) -> np.ndarray:
    """Return boolean mask identifying missing, blank, or ``'Unassigned'`` cell labels."""
    isna = series.isna().to_numpy(dtype=bool)
    lowered = series.where(series.notna(), "").astype(str).str.strip().str.lower()
    return isna | lowered.isin(_UNASSIGNED_TOKENS).to_numpy(dtype=bool)

_DENOMINATOR_ALIASES: Dict[str, str] = {
    "total": "total",
    "all": "total",
    "all cells": "total",
    "all_cells": "total",
    "parent_lineage": "parent_lineage",
    "parent": "parent_lineage",
    "parent lineage": "parent_lineage",
    "parent lineage subset": "parent_lineage",
    "roi_compartment": "roi_compartment",
    "roi": "roi_compartment",
    "roi compartments": "roi_compartment",
    "roi_compartments": "roi_compartment",
}


@dataclass
class ProportionResult:
    """Container for cell-type proportions, CLR transform, diversity, and cohort stats."""

    summary_df: pd.DataFrame
    replicates_df: pd.DataFrame
    diversity_df: pd.DataFrame
    clr_df: pd.DataFrame
    stats_df: pd.DataFrame
    cell_types: List[str]
    denominator_mode: str
    metadata: Dict[str, Any] = field(default_factory=dict)

    def write_to_anndata(self, adata: Any) -> Any:
        """Write compositional proportions, diversity, CLR, and stats into ``adata.uns``."""
        if not _is_anndata_obj(adata):
            raise TypeError(f"Expected anndata.AnnData, got {type(adata).__name__}.")
        adata.uns["iris_proportion"] = {
            "summary": _sanitize_df_for_h5ad_safe(self.summary_df),
            "replicates": _sanitize_df_for_h5ad_safe(self.replicates_df),
            "diversity": _sanitize_df_for_h5ad_safe(self.diversity_df),
            "clr": _sanitize_df_for_h5ad_safe(self.clr_df),
            "stats": _sanitize_df_for_h5ad_safe(self.stats_df),
            "cell_types": [str(ct) for ct in self.cell_types],
            "denominator_mode": str(self.denominator_mode),
            "metadata": _sanitize_uns_value(self.metadata),
        }
        local_shannon = self.metadata.get("local_shannon")
        if local_shannon is not None and len(local_shannon) == int(adata.n_obs):
            adata.obs["Local_Shannon_Diversity"] = np.asarray(local_shannon, dtype=np.float64)
        return adata


def _compute_multiplicative_clr(
    counts_vec: np.ndarray,
    denom: float,
    delta: float,
    *,
    include_other_residual: bool = False,
) -> Tuple[np.ndarray, Optional[float]]:
    """Compute Martín-Fernández multiplicative simplex zero-replacement CLR on closed proportions."""
    counts = np.asarray(counts_vec, dtype=float)
    k = int(counts.size)
    if k == 0 or denom <= 0.0 or not np.isfinite(denom):
        return np.full(k, np.nan, dtype=float), (float(np.nan) if include_other_residual else None)

    if include_other_residual:
        other_cnt = max(0.0, float(denom) - float(np.sum(counts)))
        full_counts = np.concatenate([counts, np.array([other_cnt], dtype=float)])
        full_denom = float(np.sum(full_counts))
    else:
        full_counts = counts
        full_denom = float(np.sum(full_counts))

    d_parts = int(full_counts.size)
    if full_denom <= 0.0:
        replaced = np.full(d_parts, 1.0 / float(d_parts), dtype=float)
    else:
        p = full_counts / full_denom
        p = p / float(np.sum(p))
        zero_mask = p <= 0.0
        n_zeros = int(np.sum(zero_mask))
        if n_zeros == 0:
            replaced = p
        elif n_zeros == d_parts:
            replaced = np.full(d_parts, 1.0 / float(d_parts), dtype=float)
        else:
            delta_eff = float(delta)
            if float(n_zeros) * delta_eff >= 1.0:
                delta_eff = 0.5 / float(n_zeros)
            scale_nonzero = 1.0 - float(n_zeros) * delta_eff
            replaced = np.where(zero_mask, delta_eff, p * scale_nonzero)

    log_r = np.log(replaced)
    clr_full = log_r - float(np.mean(log_r))
    if include_other_residual:
        return clr_full[:k], float(clr_full[-1])
    return clr_full, None


def compute_sample_diversity(
    replicates_df: pd.DataFrame,
    sample_col: str = COL_SAMPLE,
    cell_type_col: str = "cell_type",
    count_col: str = "count",
    include_unassigned: bool = False,
    *,
    stratify_by_roi: bool = False,
    donor_col: Optional[str] = None,
) -> pd.DataFrame:
    """Compute per-sample richness, Shannon H (nats), Pielou J, unbiased Simpson 1-D, and inverse Simpson."""
    base_cols = [
        sample_col,
        "richness",
        "total_count",
        "shannon_H",
        "pielou_J",
        "simpson_1_minus_D",
        "inverse_simpson",
    ]
    if stratify_by_roi:
        base_cols.insert(1, "ROI")
    if replicates_df is None or replicates_df.empty:
        return pd.DataFrame(columns=base_cols)

    resolved_sample_col = sample_col
    if resolved_sample_col not in replicates_df.columns:
        if "Sample" in replicates_df.columns:
            resolved_sample_col = "Sample"
        else:
            raise KeyError(f"Sample column {sample_col!r} not found in replicates_df.")

    resolved_count_col = count_col
    if resolved_count_col not in replicates_df.columns:
        if "Count" in replicates_df.columns:
            resolved_count_col = "Count"
        else:
            raise KeyError(f"Count column {count_col!r} not found in replicates_df.")

    if cell_type_col not in replicates_df.columns:
        raise KeyError(f"Cell type column {cell_type_col!r} not found in replicates_df.")

    has_group = "Group" in replicates_df.columns
    has_roi = stratify_by_roi and "ROI" in replicates_df.columns
    eff_donor_col = donor_col if (donor_col is not None and donor_col in replicates_df.columns) else None

    if has_roi:
        group_iter = list(
            replicates_df.groupby([resolved_sample_col, "ROI"], observed=True, sort=False)
        )
    else:
        s_str_col = replicates_df[resolved_sample_col].astype(str)
        group_iter = list(replicates_df.groupby(s_str_col, observed=True, sort=False))

    rows: List[Dict[str, Any]] = []
    for key, sub in group_iter:
        if has_roi:
            sample_name, roi_name = str(key[0]), str(key[1])
        else:
            sample_name, roi_name = str(key), None

        if not include_unassigned and not sub.empty:
            sub_valid = sub[~_unassigned_label_mask(sub[cell_type_col])]
        else:
            sub_valid = sub
        type_counts = (
            sub_valid.groupby(cell_type_col, observed=True)[resolved_count_col]
            .sum()
            .to_numpy(dtype=float)
            if not sub_valid.empty
            else np.empty(0, dtype=float)
        )
        pos_counts = type_counts[type_counts > 0.0]
        total = float(np.sum(pos_counts))
        richness = int(len(pos_counts))

        if total <= 0.0 or richness == 0:
            shannon_h = float(np.nan)
            pielou_j = float(np.nan)
            simpson = float(np.nan)
            inv_simpson = float(np.nan)
        else:
            probs = pos_counts / total
            shannon_h = float(-np.sum(probs * np.log(probs)))
            pielou_j = float(shannon_h / np.log(richness)) if richness > 1 else float(np.nan)
            if total <= 1.0:
                simpson = float(np.nan)
                inv_simpson = float(np.nan)
            else:
                dominance = float(
                    np.sum(pos_counts * (pos_counts - 1.0)) / (total * (total - 1.0))
                )
                simpson = float(1.0 - dominance)
                inv_simpson = float(1.0 / dominance) if dominance > 0.0 else float(np.nan)

        row: Dict[str, Any] = {sample_col: sample_name}
        if has_roi and roi_name is not None:
            row["ROI"] = roi_name
        if has_group:
            row["Group"] = str(sub["Group"].iloc[0])
        if eff_donor_col is not None:
            row[eff_donor_col] = _extract_valid_donor_value(sub[eff_donor_col])
        row.update(
            {
                "richness": richness,
                "total_count": int(round(total)),
                "shannon_H": shannon_h,
                "pielou_J": pielou_j,
                "simpson_1_minus_D": simpson,
                "inverse_simpson": inv_simpson,
            }
        )
        rows.append(row)

    return pd.DataFrame(rows)


def _compute_diversity_stats(
    diversity_df: pd.DataFrame,
    group_map: Optional[Dict[str, str]],
    stat_test: str,
    p_adjust: str,
    *,
    donor_col: Optional[str] = None,
    stratify_by_roi: bool = False,
) -> pd.DataFrame:
    """Compare diversity indices across sample groups with BH-FDR across the 4 metrics."""
    if diversity_df.empty or not group_map or "Group" not in diversity_df.columns:
        return pd.DataFrame()

    mapped_groups = {str(v) for v in group_map.values() if v is not None and str(v).strip()}
    if len(mapped_groups) < 2:
        return pd.DataFrame()

    sub = diversity_df[diversity_df["Group"].isin(mapped_groups)]
    if sub["Group"].nunique() < 2:
        return pd.DataFrame()

    eff_donor_col = donor_col if (donor_col is not None and donor_col in sub.columns) else None
    if eff_donor_col is not None:
        sub = _drop_missing_donors(sub, eff_donor_col)
        if sub.empty or sub["Group"].nunique() < 2:
            return pd.DataFrame()
    metrics = ("shannon_H", "pielou_J", "simpson_1_minus_D", "inverse_simpson")
    roi_slices: List[Tuple[Optional[str], pd.DataFrame]]
    if stratify_by_roi and "ROI" in sub.columns:
        roi_slices = [
            (str(r_name), sub[sub["ROI"] == r_name])
            for r_name in dict.fromkeys(sub["ROI"].astype(str).tolist())
        ]
    else:
        roi_slices = [(None, sub)]

    rows: List[Dict[str, Any]] = []
    for roi_name, sub_roi in roi_slices:
        if sub_roi["Group"].nunique() < 2:
            continue
        for metric in metrics:
            res_list = run_group_comparison(
                sub_roi,
                value_col=metric,
                group_col="Group",
                sample_col=COL_SAMPLE,
                donor_col=eff_donor_col,
                aggregate_by_sample=True,
                test=stat_test,
                correction=p_adjust,
                _warn_donor=False,
            )
            for item in res_list:
                row = item.to_dict()
                row["metric"] = metric
                if roi_name is not None:
                    row["ROI"] = roi_name
                rows.append(row)

    if not rows:
        return pd.DataFrame()

    if len(rows) > 1 and p_adjust.lower().strip() != "tukey":
        raw_ps = [r["p_value"] for r in rows]
        adj_qs = adjust_p_values(raw_ps, method=p_adjust)
        for row, q_val in zip(rows, adj_qs):
            q_clean = float(q_val) if np.isfinite(q_val) else float(np.nan)
            omn_p = row.get("omnibus_p_value")
            omn_ok = omn_p is None or (np.isfinite(omn_p) and float(omn_p) < 0.05)
            row["q_value"] = q_clean
            row["significant"] = bool(np.isfinite(q_clean) and q_clean < 0.05 and omn_ok)
            row["significance_label"] = (
                format_significance(q_clean, mode="stars")
                if (not np.isfinite(q_clean) or omn_ok)
                else "ns"
            )

    return pd.DataFrame(rows)


def aggregate_sample_proportion_rows(
    replicates_df: pd.DataFrame,
    pseudocount: float = 1e-4,
    cell_types: Optional[Sequence[str]] = None,
    *,
    group_by_roi: bool = False,
    include_other_residual: bool = False,
    donor_col: Optional[str] = None,
) -> pd.DataFrame:
    """Pool multi-ROI proportion replicates per sample (or per compartment) with closed CLR."""
    cols = [
        COL_SAMPLE,
        "Sample",
        "Group",
        "cell_type",
        "count",
        "denominator_count",
        "proportion",
        "percentage",
        "clr",
    ]
    if group_by_roi:
        cols.insert(2, "ROI")
    if replicates_df is None or replicates_df.empty:
        return pd.DataFrame(columns=cols)

    work = replicates_df.copy()
    work["proportion"] = pd.to_numeric(work["proportion"], errors="coerce")
    work["count"] = pd.to_numeric(work["count"], errors="coerce").fillna(0.0)
    work["denominator_count"] = pd.to_numeric(work["denominator_count"], errors="coerce").fillna(0.0)
    work = work[
        np.isfinite(work["proportion"].to_numpy(dtype=float))
        & (work["denominator_count"].to_numpy(dtype=float) > 0.0)
    ]
    if work.empty:
        return pd.DataFrame(columns=cols)

    eps = float(pseudocount) if (np.isfinite(float(pseudocount)) and float(pseudocount) > 0.0) else 1e-4
    cts = (
        [str(c) for c in cell_types]
        if cell_types is not None
        else list(dict.fromkeys(work["cell_type"].astype(str).tolist()))
    )
    if not cts:
        return pd.DataFrame(columns=cols)

    s_col = COL_SAMPLE if COL_SAMPLE in work.columns else "Sample"
    has_group = "Group" in work.columns
    has_roi = group_by_roi and "ROI" in work.columns
    eff_donor_col = donor_col if (donor_col is not None and donor_col in work.columns) else None
    grp_cols = [s_col, "ROI"] if has_roi else [s_col]

    rows: List[Dict[str, Any]] = []
    for key, sub_s in work.groupby(grp_cols, observed=True, sort=False):
        if has_roi:
            sample_name, roi_name = key
        else:
            sample_name, roi_name = key[0] if isinstance(key, tuple) else key, None
        grp = str(sub_s["Group"].iloc[0]) if has_group else "All"
        d_val: Optional[Any] = None
        if eff_donor_col is not None:
            d_val = _extract_valid_donor_value(sub_s[eff_donor_col])
        first_ct = str(sub_s["cell_type"].iloc[0])
        denom_sum = float(sub_s.loc[sub_s["cell_type"].astype(str) == first_ct, "denominator_count"].sum())
        if denom_sum <= 0.0:
            continue
        ct_counts = sub_s.groupby("cell_type", observed=True)["count"].sum().to_dict()
        counts_vec = np.array([float(ct_counts.get(ct, 0.0)) for ct in cts], dtype=float)
        props_vec = counts_vec / denom_sum
        pcts_vec = props_vec * 100.0
        clr_vec, _ = _compute_multiplicative_clr(
            counts_vec, denom_sum, eps, include_other_residual=include_other_residual
        )
        for idx, ct in enumerate(cts):
            row_out: Dict[str, Any] = {
                COL_SAMPLE: sample_name,
                "Sample": sample_name,
                "Group": grp,
                "cell_type": ct,
                "count": int(round(counts_vec[idx])),
                "denominator_count": int(round(denom_sum)),
                "proportion": float(props_vec[idx]),
                "percentage": float(pcts_vec[idx]),
                "clr": float(clr_vec[idx]),
            }
            if has_roi and roi_name is not None:
                row_out["ROI"] = roi_name
            if eff_donor_col is not None:
                row_out[eff_donor_col] = d_val
            rows.append(row_out)
    return pd.DataFrame(rows)


def compute_cell_proportions(
    df: Union[pd.DataFrame, Any],
    cell_type_col: str = "cell_type",
    sample_col: Optional[str] = None,
    denominator_mode: str = "total",
    parent_subset: Optional[Sequence[str]] = None,
    rois: Optional[Sequence[ROISpec]] = None,
    scale_factor: float = 1.0,
    group_map: Optional[Dict[str, str]] = None,
    stat_test: str = "mann_whitney",
    p_adjust: str = "fdr_bh",
    pseudocount: float = 1e-4,
    include_unassigned: bool = False,
    *,
    donor_col: Optional[str] = None,
    celltype_col: Optional[str] = None,
    microns_per_pixel: Optional[float] = None,
    pixel_size_um: Optional[float] = None,
    correction: Optional[str] = None,
) -> ProportionResult:
    """Compute cell-type proportions, scale-invariant CLR, diversity, and cohort stats.

    Args:
        denominator_mode: ``'total'``, ``'parent_lineage'``, or ``'roi_compartment'``.
        scale_factor: Micrometers per pixel (``um/px``) for ``ROISpec`` compartments.
        include_unassigned: Whether to include missing/blank/``'Unassigned'`` labels
            in denominators, cell-type lists, and diversity metrics.
        donor_col: Optional donor column for two-stage TMA (core -> donor) cohort testing.
    """
    if celltype_col is not None:
        cell_type_col = celltype_col
    if microns_per_pixel is not None:
        scale_factor = float(microns_per_pixel)
    elif pixel_size_um is not None:
        scale_factor = float(pixel_size_um)
    if correction is not None:
        p_adjust = correction

    mode_key = str(denominator_mode).strip().lower()
    if mode_key not in _DENOMINATOR_ALIASES:
        raise ValueError(
            f"Unsupported denominator_mode {denominator_mode!r}. "
            "Expected 'total', 'parent_lineage', or 'roi_compartment'."
        )
    mode = _DENOMINATOR_ALIASES[mode_key]

    norm_group_map, group_norm_unique = _build_normalized_sample_lookup(group_map)

    work_input = _coerce_analyzer_df(df)
    coords_in_um = _is_canonical_xy_in_um(df, work_input)
    preserved_cats = _extract_preserved_categorical_types(
        df if _is_anndata_obj(df) else work_input, cell_type_col
    )
    if not include_unassigned:
        preserved_cats = [
            c for c in preserved_cats if c.strip().lower() not in _UNASSIGNED_TOKENS
        ]
    if work_input.empty:
        return ProportionResult(
            summary_df=pd.DataFrame(),
            replicates_df=pd.DataFrame(),
            diversity_df=compute_sample_diversity(pd.DataFrame(), include_unassigned=include_unassigned),
            clr_df=pd.DataFrame(),
            stats_df=pd.DataFrame(columns=_STATS_COLUMNS),
            cell_types=preserved_cats if parent_subset is None else [],
            denominator_mode=mode,
            metadata={"n_samples": 0, "n_units": 0, "n_cells": 0, "donor_col": donor_col},
        )

    if donor_col is not None and donor_col not in work_input.columns:
        raise KeyError(f"Donor column {donor_col!r} not found in DataFrame.")

    work, s_col, ct_col = _resolve_sample_and_type_columns(work_input, cell_type_col, sample_col)
    work_by_sample: Dict[str, pd.DataFrame] = {
        str(k): v for k, v in dict(tuple(work.groupby(s_col, sort=False))).items()
    }
    all_samples = list(work_by_sample.keys())

    sample_to_donor: Dict[str, Any] = {}
    if donor_col is not None and donor_col in work.columns:
        for s_name, sub_s in work_by_sample.items():
            sample_to_donor[s_name] = _extract_valid_donor_value(sub_s[donor_col])

    if norm_group_map is not None:
        warn_missing_donor_col(all_samples, donor_col, context="compute_cell_proportions")
    work_denom = work if include_unassigned else work[~_unassigned_label_mask(work[ct_col])].copy()

    subset_list: List[str] = []
    if parent_subset is not None:
        raw_subset = [str(x).strip() for x in parent_subset if str(x).strip()]
        if not include_unassigned:
            raw_subset = [x for x in raw_subset if x.lower() not in _UNASSIGNED_TOKENS]
        subset_list = list(dict.fromkeys(raw_subset))

    if mode == "parent_lineage":
        if not subset_list:
            raise ValueError(
                "parent_subset must be a non-empty list when denominator_mode='parent_lineage'."
            )
        work_eval = work_denom[work_denom[ct_col].isin(set(subset_list))].copy()
        work_denom_source = work_eval
        cell_types = sorted(subset_list)
    else:
        if subset_list:
            work_eval = work_denom[work_denom[ct_col].isin(set(subset_list))].copy()
            cell_types = sorted(subset_list)
        else:
            work_eval = work_denom
            cell_types = sorted(set(work_eval[ct_col].unique().tolist()) | set(preserved_cats))
        work_denom_source = work_denom

    include_other_residual = bool(subset_list and mode != "parent_lineage")
    other_clr_col = "_Other_Residual" if "Other" in cell_types else "Other"

    if mode == "roi_compartment" and not rois:
        raise ValueError("rois must be provided when denominator_mode='roi_compartment'.")

    def _resolve_group(sample_name: str) -> str:
        if norm_group_map is None:
            return "All"
        _, grp_val = _resolve_sample_lookup_value(
            sample_name, norm_group_map, group_norm_unique, default="Unassigned"
        )
        return str(grp_val)

    units: List[Tuple[str, str, pd.DataFrame, pd.DataFrame]] = []
    if mode == "roi_compartment":
        raw_scale = float(scale_factor)
        if not np.isfinite(raw_scale) or raw_scale <= 0.0:
            raise ValueError(f"scale_factor must be positive and finite, got {scale_factor!r}.")
        df_px_scale = _resolve_df_pixel_scale(df, raw_scale)
        subset_set = set(subset_list)
        denom_by_sample: Dict[str, pd.DataFrame] = (
            {str(k): v for k, v in dict(tuple(work_denom_source.groupby(s_col, sort=False))).items()}
            if not work_denom_source.empty
            else {}
        )
        for roi in rois or ():
            roi_unit = _normalize_roi_coord_unit(getattr(roi, "coordinate_unit", "px"))
            roi_in_um = roi_unit == "um"
            roi_px_scale = (
                df_px_scale
                if roi_in_um
                else (
                    float(roi.microns_per_pixel)
                    if roi.microns_per_pixel is not None
                    else df_px_scale
                )
            )
            target_sample = roi.sample
            if target_sample is None and len(all_samples) == 1:
                target_sample = all_samples[0]
            if target_sample is not None and str(target_sample) in denom_by_sample:
                cand_frame = denom_by_sample[str(target_sample)].copy()
                if coords_in_um:
                    cand_frame.attrs["coordinate_units"] = "um"
                sub_roi_denom, _, _ = compute_polygon_area_and_filter(
                    cand_frame,
                    roi.inclusion_polygons,
                    roi.exclusion_polygons,
                    scale_factor=roi_px_scale,
                    sample_col=s_col,
                    sample_name=None,
                    polygon_coordinate_unit=roi_unit,
                )
            else:
                cand_all = work_denom_source.copy()
                if coords_in_um:
                    cand_all.attrs["coordinate_units"] = "um"
                sub_roi_denom, _, _ = compute_polygon_area_and_filter(
                    cand_all,
                    roi.inclusion_polygons,
                    roi.exclusion_polygons,
                    scale_factor=roi_px_scale,
                    sample_col=s_col,
                    sample_name=target_sample,
                    polygon_coordinate_unit=roi_unit,
                )
            sub_roi_eval = (
                sub_roi_denom[sub_roi_denom[ct_col].isin(subset_set)].copy()
                if subset_list
                else sub_roi_denom
            )
            if target_sample is not None:
                sample_label = str(target_sample)
            elif not sub_roi_denom.empty and sub_roi_denom[s_col].nunique() == 1:
                sample_label = str(sub_roi_denom[s_col].iloc[0])
            else:
                sample_label = roi.name
            units.append((sample_label, roi.name, sub_roi_eval, sub_roi_denom))
    else:
        eval_by_sample: Dict[str, pd.DataFrame] = (
            {str(k): v for k, v in dict(tuple(work_eval.groupby(s_col, sort=False))).items()}
            if not work_eval.empty
            else {}
        )
        denom_by_sample = (
            eval_by_sample
            if mode == "parent_lineage"
            else (
                {str(k): v for k, v in dict(tuple(work_denom_source.groupby(s_col, sort=False))).items()}
                if not work_denom_source.empty
                else {}
            )
        )
        empty_eval = work_eval.iloc[0:0]
        empty_denom = work_denom_source.iloc[0:0]
        for sample_name in all_samples:
            sub_eval = eval_by_sample.get(sample_name, empty_eval)
            sub_denom = denom_by_sample.get(sample_name, empty_denom)
            units.append((sample_name, "Whole Sample", sub_eval, sub_denom))

    eps = float(pseudocount)
    if not np.isfinite(eps) or eps <= 0.0:
        raise ValueError(f"pseudocount must be positive and finite, got {pseudocount!r}.")
    rep_rows: List[Dict[str, Any]] = []
    clr_rows: List[Dict[str, Any]] = []

    for sample_name, roi_name, sub_eval, sub_denom in units:
        grp = _resolve_group(sample_name)
        denom = int(len(sub_denom))
        counts_map = sub_eval[ct_col].value_counts().to_dict() if len(sub_eval) > 0 else {}
        counts_vec = np.array([int(counts_map.get(ct, 0)) for ct in cell_types], dtype=float)
        if denom > 0:
            props_vec = counts_vec / float(denom)
            pcts_vec = props_vec * 100.0
            clr_vec, other_clr = _compute_multiplicative_clr(
                counts_vec,
                float(denom),
                eps,
                include_other_residual=include_other_residual,
            )
        else:
            props_vec = np.full(len(cell_types), np.nan, dtype=float)
            pcts_vec = np.full(len(cell_types), np.nan, dtype=float)
            clr_vec = np.full(len(cell_types), np.nan, dtype=float)
            other_clr = float(np.nan) if include_other_residual else None

        clr_entry: Dict[str, Any] = {
            COL_SAMPLE: sample_name,
            "Sample": sample_name,
            "ROI": roi_name,
            "Group": grp,
        }
        if donor_col is not None:
            clr_entry[donor_col] = sample_to_donor.get(sample_name, np.nan)
        for idx, ct in enumerate(cell_types):
            clr_entry[ct] = float(clr_vec[idx])
            rep_entry: Dict[str, Any] = {
                COL_SAMPLE: sample_name,
                "Sample": sample_name,
                "ROI": roi_name,
                "Group": grp,
                "cell_type": ct,
                "count": int(counts_vec[idx]),
                "denominator_count": denom,
                "proportion": float(props_vec[idx]),
                "percentage": float(pcts_vec[idx]),
                "clr": float(clr_vec[idx]),
            }
            if donor_col is not None:
                rep_entry[donor_col] = sample_to_donor.get(sample_name, np.nan)
            rep_rows.append(rep_entry)
        if include_other_residual:
            clr_entry[other_clr_col] = float(other_clr) if other_clr is not None else float(np.nan)
        clr_rows.append(clr_entry)

    is_compartment_mode = mode == "roi_compartment"
    replicates_df = pd.DataFrame(rep_rows)
    clr_df = pd.DataFrame(clr_rows)
    diversity_df = compute_sample_diversity(
        replicates_df,
        sample_col=COL_SAMPLE,
        cell_type_col="cell_type",
        count_col="count",
        include_unassigned=include_unassigned,
        stratify_by_roi=is_compartment_mode,
        donor_col=donor_col,
    )

    sample_pooled_df = aggregate_sample_proportion_rows(
        replicates_df,
        pseudocount=eps,
        cell_types=cell_types,
        group_by_roi=is_compartment_mode,
        include_other_residual=include_other_residual,
        donor_col=donor_col,
    )

    summary_rows: List[Dict[str, Any]] = []
    if not sample_pooled_df.empty:
        groups_order = list(dict.fromkeys(sample_pooled_df["Group"].tolist()))
        roi_order: List[Optional[str]] = (
            list(dict.fromkeys(sample_pooled_df["ROI"].astype(str).tolist()))
            if is_compartment_mode and "ROI" in sample_pooled_df.columns
            else [None]
        )
        for grp in groups_order:
            for roi_name in roi_order:
                for ct in cell_types:
                    mask = (sample_pooled_df["Group"] == grp) & (sample_pooled_df["cell_type"] == ct)
                    if roi_name is not None:
                        mask = mask & (sample_pooled_df["ROI"].astype(str) == roi_name)
                    sub_sample = sample_pooled_df[mask]
                    if sub_sample.empty:
                        continue
                    raw_p = pd.to_numeric(sub_sample["proportion"], errors="coerce").to_numpy(dtype=float)
                    sub_finite = sub_sample[np.isfinite(raw_p)]
                    if donor_col is not None and donor_col in sub_finite.columns:
                        sub_finite = _drop_missing_donors(sub_finite, donor_col)
                    n_samples = int(len(sub_finite))
                    if n_samples == 0:
                        continue
                    total_cnt = int(sub_finite["count"].sum())
                    n_donors: Optional[int] = None
                    if donor_col is not None and donor_col in sub_finite.columns:
                        donor_sub = sub_finite.copy()
                        for num_col in ("proportion", "percentage", "clr"):
                            donor_sub[num_col] = pd.to_numeric(donor_sub[num_col], errors="coerce")
                        eval_sub = donor_sub.groupby(
                            donor_col, observed=True, sort=False, as_index=False
                        )[["proportion", "percentage", "clr"]].mean()
                        p_vals = eval_sub["proportion"].to_numpy(dtype=float)
                        p_vals = p_vals[np.isfinite(p_vals)]
                        pct_vals = eval_sub["percentage"].to_numpy(dtype=float)
                        pct_vals = pct_vals[np.isfinite(pct_vals)]
                        clr_vals = eval_sub["clr"].to_numpy(dtype=float)
                        clr_vals = clr_vals[np.isfinite(clr_vals)]
                        n_donors = int(len(p_vals))
                        n_rep = n_donors
                    else:
                        p_vals = pd.to_numeric(sub_finite["proportion"], errors="coerce").to_numpy(dtype=float)
                        p_vals = p_vals[np.isfinite(p_vals)]
                        pct_vals = pd.to_numeric(sub_finite["percentage"], errors="coerce").to_numpy(dtype=float)
                        pct_vals = pct_vals[np.isfinite(pct_vals)]
                        clr_vals = pd.to_numeric(sub_finite["clr"], errors="coerce").to_numpy(dtype=float)
                        clr_vals = clr_vals[np.isfinite(clr_vals)]
                        n_rep = n_samples
                    if n_rep == 0:
                        continue
                    rep_mask = (
                        (replicates_df["Group"] == grp)
                        & (replicates_df["cell_type"] == ct)
                        & np.isfinite(
                            pd.to_numeric(replicates_df["proportion"], errors="coerce").to_numpy(dtype=float)
                        )
                    )
                    if roi_name is not None:
                        rep_mask = rep_mask & (replicates_df["ROI"].astype(str) == roi_name)
                    finite_rep_units = replicates_df[rep_mask]
                    if donor_col is not None and donor_col in finite_rep_units.columns:
                        finite_rep_units = _drop_missing_donors(finite_rep_units, donor_col)
                    sd_p = float(np.std(p_vals, ddof=1)) if n_rep > 1 else 0.0
                    sem_p = sd_p / float(np.sqrt(n_rep)) if n_rep > 0 else 0.0
                    sd_pct = float(np.std(pct_vals, ddof=1)) if n_rep > 1 else 0.0
                    sem_pct = sd_pct / float(np.sqrt(n_rep)) if n_rep > 0 else 0.0
                    sum_row: Dict[str, Any] = {"Group": grp}
                    if roi_name is not None:
                        sum_row["ROI"] = roi_name
                    sum_row["cell_type"] = ct
                    sum_row["N_Samples"] = n_samples
                    if n_donors is not None:
                        sum_row["N_Donors"] = n_donors
                    sum_row.update(
                        {
                            "N_Units": int(len(finite_rep_units)),
                            "Total_Count": total_cnt,
                            "Mean_Proportion": float(np.mean(p_vals)),
                            "SD_Proportion": sd_p,
                            "SEM_Proportion": sem_p,
                            "Median_Proportion": float(np.median(p_vals)),
                            "Mean_Percentage": float(np.mean(pct_vals)),
                            "SD_Percentage": sd_pct,
                            "SEM_Percentage": sem_pct,
                            "Median_Percentage": float(np.median(pct_vals)),
                            "Mean_CLR": float(np.mean(clr_vals)) if clr_vals.size else float(np.nan),
                        }
                    )
                    summary_rows.append(sum_row)
    summary_df = pd.DataFrame(summary_rows)

    if is_compartment_mode and not sample_pooled_df.empty and "ROI" in sample_pooled_df.columns:
        comp_frames: List[pd.DataFrame] = []
        for roi_name in dict.fromkeys(sample_pooled_df["ROI"].astype(str).tolist()):
            sub_comp = sample_pooled_df[sample_pooled_df["ROI"].astype(str) == roi_name]
            sub_stats = _compute_group_stats_table(
                replicates_df=sub_comp,
                value_col="proportion",
                categories=cell_types,
                group_map=norm_group_map,
                stat_test=stat_test,
                p_adjust=p_adjust,
                include_all_cells=False,
                donor_col=donor_col,
            )
            if not sub_stats.empty:
                sub_stats["ROI"] = roi_name
                comp_frames.append(sub_stats)
        if comp_frames:
            stats_df = pd.concat(comp_frames, ignore_index=True)
            if len(stats_df) > 1 and p_adjust.lower().strip() != "tukey":
                adj_qs = adjust_p_values(
                    pd.to_numeric(stats_df["p_value"], errors="coerce").to_numpy(dtype=float),
                    method=p_adjust,
                )
                q_arr = np.where(np.isfinite(adj_qs), adj_qs, np.nan)
                stats_df["q_value"] = q_arr
                omn_vals = (
                    pd.to_numeric(stats_df["omnibus_p_value"], errors="coerce").to_numpy(dtype=float)
                    if "omnibus_p_value" in stats_df.columns
                    else np.full(len(stats_df), np.nan, dtype=float)
                )
                has_omn = (
                    stats_df["omnibus_p_value"].notna().to_numpy(dtype=bool)
                    if "omnibus_p_value" in stats_df.columns
                    else np.zeros(len(stats_df), dtype=bool)
                )
                sig_flags: List[bool] = []
                sig_labels: List[str] = []
                for idx_r, q in enumerate(q_arr):
                    omn_ok = (not has_omn[idx_r]) or (
                        np.isfinite(omn_vals[idx_r]) and omn_vals[idx_r] < 0.05
                    )
                    sig_flags.append(bool(np.isfinite(q) and q < 0.05 and omn_ok))
                    sig_labels.append(
                        format_significance(float(q), mode="stars")
                        if (not np.isfinite(q) or omn_ok)
                        else "ns"
                    )
                stats_df["significant"] = sig_flags
                stats_df["significance_label"] = sig_labels
        else:
            stats_df = pd.DataFrame(columns=_STATS_COLUMNS)
    else:
        stats_df = _compute_group_stats_table(
            replicates_df=sample_pooled_df,
            value_col="proportion",
            categories=cell_types,
            group_map=norm_group_map,
            stat_test=stat_test,
            p_adjust=p_adjust,
            include_all_cells=False,
            donor_col=donor_col,
        )

    diversity_stats_df = _compute_diversity_stats(
        diversity_df=diversity_df,
        group_map=norm_group_map,
        stat_test=stat_test,
        p_adjust=p_adjust,
        donor_col=donor_col,
        stratify_by_roi=is_compartment_mode,
    )

    return ProportionResult(
        summary_df=summary_df,
        replicates_df=replicates_df,
        diversity_df=diversity_df,
        clr_df=clr_df,
        stats_df=stats_df,
        cell_types=cell_types,
        denominator_mode=mode,
        metadata={
            "denominator_mode": mode,
            "parent_subset": subset_list,
            "clr_zero_replacement": "multiplicative_simplex",
            "clr_includes_other_residual": include_other_residual,
            "donor_col": donor_col,
            "stat_test": stat_test,
            "p_adjust": p_adjust,
            "pseudocount": eps,
            "include_unassigned": bool(include_unassigned),
            "n_samples": len(all_samples),
            "n_units": len(units),
            "n_cells": int(len(work_eval)),
            "cell_type_col": ct_col,
            "sample_col": s_col,
            "has_groups": bool(not stats_df.empty),
            "diversity_stats_df": diversity_stats_df,
        },
    )


def compute_local_shannon_diversity(
    df: Union[pd.DataFrame, Any],
    *,
    cell_type_col: Optional[str] = None,
    sample_col: Optional[str] = None,
    k_neighbors: Optional[int] = 15,
    max_radius_px: Optional[float] = None,
    include_unassigned: bool = False,
    celltype_col: Optional[str] = None,
    max_radius_um: Optional[float] = None,
    scale_factor: float = 1.0,
    microns_per_pixel: Optional[float] = None,
    pixel_size_um: Optional[float] = None,
) -> pd.Series:
    """Compute per-cell spatial neighborhood Shannon diversity ``H_i`` (nats) via ``cKDTree``.

    Neighborhoods are isolated per sample and consider up to ``k_neighbors`` nearest
    neighbors within ``max_radius_px`` (when provided), always including the cell itself
    when coordinates are finite so isolated cells yield ``0.0`` nats. By default
    unassigned cells are excluded and assigned ``NaN``.
    """
    if celltype_col is not None and cell_type_col is None:
        cell_type_col = celltype_col
    if microns_per_pixel is not None:
        scale_factor = float(microns_per_pixel)
    elif pixel_size_um is not None:
        scale_factor = float(pixel_size_um)
    scale = float(scale_factor)
    if max_radius_um is not None and max_radius_px is None:
        if not np.isfinite(scale) or scale <= 0.0:
            raise ValueError(f"scale_factor must be positive and finite, got {scale_factor!r}.")
    if df is None:
        return pd.Series(dtype=np.float64, name="local_shannon_H")
    work_input = _coerce_analyzer_df(df)
    if max_radius_um is not None and max_radius_px is None:
        eff_scale = 1.0 if _is_canonical_xy_in_um(df, work_input) else scale
        max_radius_px = float(max_radius_um) / eff_scale
    if work_input.empty:
        return pd.Series(
            np.empty(0, dtype=np.float64),
            index=work_input.index,
            name="local_shannon_H",
        )

    work = ensure_canonical_dataframe(work_input, inplace=False, require_coordinates=False)
    if COL_X not in work.columns or COL_Y not in work.columns:
        raise ValueError(
            f"DataFrame missing spatial coordinate columns ({COL_X!r}, {COL_Y!r})."
        )

    if cell_type_col is not None and cell_type_col in work.columns:
        ct_series = work[cell_type_col]
    elif cell_type_col is not None and cell_type_col in work_input.columns:
        ct_series = work_input[cell_type_col]
    elif COL_CELL_TYPE in work.columns:
        ct_series = work[COL_CELL_TYPE]
    else:
        raise KeyError(
            f"Cell type column {cell_type_col or COL_CELL_TYPE!r} not found in DataFrame."
        )
    unassigned_mask = _unassigned_label_mask(ct_series)
    ct_labels = (
        ct_series.where(ct_series.notna(), "Unassigned")
        .astype(str)
        .str.strip()
        .replace("", "Unassigned")
        .to_numpy()
    )

    resolved_s_col = (
        sample_col
        if (sample_col is not None and sample_col in work.columns)
        else (
            sample_col
            if (sample_col is not None and sample_col in work_input.columns)
            else find_sample_column(work)
        )
    )
    if resolved_s_col is not None:
        raw_s = (
            work_input[resolved_s_col]
            if resolved_s_col in work_input.columns
            else work[resolved_s_col]
        )
        s_vals = (
            raw_s.where(raw_s.notna(), "Sample_1")
            .astype(str)
            .str.strip()
            .replace("", "Sample_1")
            .to_numpy()
        )
        sample_slices = [
            np.asarray(idx, dtype=np.int64)
            for idx in pd.Series(s_vals).groupby(s_vals, sort=False).indices.values()
        ]
    else:
        sample_slices = [np.arange(len(work), dtype=np.int64)]

    x_all = pd.to_numeric(work[COL_X], errors="coerce").to_numpy(dtype=np.float64)
    y_all = pd.to_numeric(work[COL_Y], errors="coerce").to_numpy(dtype=np.float64)
    r_lim: Optional[float] = (
        float(max_radius_px)
        if (max_radius_px is not None and np.isfinite(max_radius_px) and float(max_radius_px) >= 0.0)
        else None
    )

    out = np.full(len(work), np.nan, dtype=np.float64)
    for s_idx in sample_slices:
        if s_idx.size == 0:
            continue
        sx = x_all[s_idx]
        sy = y_all[s_idx]
        finite_mask = np.isfinite(sx) & np.isfinite(sy)
        if not include_unassigned:
            finite_mask = finite_mask & (~unassigned_mask[s_idx])
        if not np.any(finite_mask):
            continue

        valid_global = s_idx[finite_mask]
        coords_xy = np.column_stack([sx[finite_mask], sy[finite_mask]])
        m = len(coords_xy)
        _, type_codes = np.unique(ct_labels[valid_global], return_inverse=True)
        n_types = max(1, int(type_codes.max()) + 1)
        tree = cKDTree(coords_xy)

        if k_neighbors is None:
            if r_lim is not None:
                neighbors_list = tree.query_ball_point(coords_xy, r=r_lim)
                h_vals = np.full(m, np.nan, dtype=np.float64)
                for i, nbrs in enumerate(neighbors_list):
                    if not nbrs:
                        continue
                    nbr_types = type_codes[np.asarray(nbrs, dtype=np.int64)]
                    counts = np.bincount(nbr_types, minlength=n_types).astype(np.float64)
                    probs = counts[counts > 0.0] / float(len(nbr_types))
                    h_vals[i] = float(-np.sum(probs * np.log(probs)))
                out[valid_global] = h_vals
                continue
            k_eff = m
        else:
            k_eff = max(1, min(int(k_neighbors), m))

        dists, idxs = tree.query(coords_xy, k=k_eff)
        if k_eff == 1:
            dists = dists[:, None]
            idxs = idxs[:, None]

        valid = idxs < m
        if r_lim is not None:
            valid = valid & np.isfinite(dists) & (dists <= r_lim)

        row_grid = np.broadcast_to(np.arange(m, dtype=np.int64)[:, None], idxs.shape)
        rows_v = row_grid[valid]
        nbr_v = idxs[valid]
        types_v = type_codes[nbr_v]
        flat_idx = rows_v * n_types + types_v
        counts = (
            np.bincount(flat_idx, minlength=m * n_types)
            .reshape(m, n_types)
            .astype(np.float64)
        )
        totals = counts.sum(axis=1, keepdims=True)
        probs = np.divide(counts, totals, out=np.zeros_like(counts), where=totals > 0.0)
        pos = probs > 0.0
        terms = np.zeros_like(probs)
        terms[pos] = -probs[pos] * np.log(probs[pos])
        h_vals = terms.sum(axis=1)
        h_vals[totals.ravel() <= 0.0] = np.nan
        out[valid_global] = h_vals

    return pd.Series(out, index=work_input.index, name="local_shannon_H", dtype=np.float64)


__all__ = [
    "ProportionResult",
    "aggregate_sample_proportion_rows",
    "compute_sample_diversity",
    "compute_local_shannon_diversity",
    "compute_cell_proportions",
]
