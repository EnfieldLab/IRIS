"""IRIS compositional cell proportion and ecological diversity engine.

- ``compute_cell_proportions``: ``total``, ``parent_lineage``, and ``roi_compartment`` proportions plus CLR transform
- ``compute_sample_diversity``: per-sample richness, Shannon H (nats), Pielou J, Simpson 1-D, and inverse Simpson
- ``compute_local_shannon_diversity``: per-cell spatial neighborhood Shannon entropy H_i (nats)
- Sample-level cohort hypothesis testing with FDR adjustment across cell types and diversity metrics
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from iris_analyzer.density import (
    _STATS_COLUMNS,
    ROISpec,
    _compute_group_stats_table,
    _resolve_sample_and_type_columns,
    compute_polygon_area_and_filter,
)
from iris_common.engine.statistics import adjust_p_values, format_significance, run_group_comparison
from iris_common.schema import (
    COL_CELL_TYPE,
    COL_SAMPLE,
    COL_X,
    COL_Y,
    ensure_canonical_dataframe,
    find_sample_column,
)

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


def compute_sample_diversity(
    replicates_df: pd.DataFrame,
    sample_col: str = COL_SAMPLE,
    cell_type_col: str = "cell_type",
    count_col: str = "count",
) -> pd.DataFrame:
    """Compute per-sample richness, Shannon H (nats), Pielou J, Simpson 1-D, and inverse Simpson."""
    base_cols = [
        sample_col,
        "richness",
        "total_count",
        "shannon_H",
        "pielou_J",
        "simpson_1_minus_D",
        "inverse_simpson",
    ]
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
    samples = list(dict.fromkeys(replicates_df[resolved_sample_col].astype(str).tolist()))

    rows: List[Dict[str, Any]] = []
    for sample_name in samples:
        sub = replicates_df[replicates_df[resolved_sample_col].astype(str) == sample_name]
        type_counts = (
            sub.groupby(cell_type_col, observed=True)[resolved_count_col]
            .sum()
            .to_numpy(dtype=float)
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
            pielou_j = float(shannon_h / np.log(richness)) if richness > 1 else 0.0
            dominance = float(np.sum(probs ** 2))
            simpson = float(1.0 - dominance)
            inv_simpson = float(1.0 / dominance) if dominance > 0.0 else float(np.nan)

        row: Dict[str, Any] = {sample_col: sample_name}
        if has_group:
            row["Group"] = str(sub["Group"].iloc[0])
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
) -> pd.DataFrame:
    """Compare diversity indices across sample groups when >= 2 groups are present."""
    if diversity_df.empty or not group_map or "Group" not in diversity_df.columns:
        return pd.DataFrame()

    mapped_groups = {str(v) for v in group_map.values() if v is not None and str(v).strip()}
    if len(mapped_groups) < 2:
        return pd.DataFrame()

    sub = diversity_df[diversity_df["Group"].isin(mapped_groups)]
    if sub["Group"].nunique() < 2:
        return pd.DataFrame()

    metrics = ("shannon_H", "pielou_J", "simpson_1_minus_D", "inverse_simpson")
    rows: List[Dict[str, Any]] = []
    for metric in metrics:
        res_list = run_group_comparison(
            sub,
            value_col=metric,
            group_col="Group",
            sample_col=COL_SAMPLE,
            aggregate_by_sample=True,
            test=stat_test,
            correction=p_adjust,
        )
        for item in res_list:
            row = item.to_dict()
            row["metric"] = metric
            rows.append(row)

    if not rows:
        return pd.DataFrame()

    if len(rows) > 1 and p_adjust.lower().strip() != "tukey":
        raw_ps = [r["p_value"] for r in rows]
        adj_qs = adjust_p_values(raw_ps, method=p_adjust)
        for row, q_val in zip(rows, adj_qs):
            q_clean = float(q_val) if np.isfinite(q_val) else 1.0
            row["q_value"] = q_clean
            row["significant"] = bool(q_clean < 0.05)
            row["significance_label"] = format_significance(q_clean, mode="stars")

    return pd.DataFrame(rows)


def compute_cell_proportions(
    df: pd.DataFrame,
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
) -> ProportionResult:
    """Compute cell-type proportions, CLR transform, diversity, and cohort stats per unit.

    Args:
        denominator_mode: ``'total'``, ``'parent_lineage'``, or ``'roi_compartment'``.
        scale_factor: Micrometers per pixel (``um/px``) for ``ROISpec`` compartments.
    """
    mode_key = str(denominator_mode).strip().lower()
    if mode_key not in _DENOMINATOR_ALIASES:
        raise ValueError(
            f"Unsupported denominator_mode {denominator_mode!r}. "
            "Expected 'total', 'parent_lineage', or 'roi_compartment'."
        )
    mode = _DENOMINATOR_ALIASES[mode_key]

    norm_group_map: Optional[Dict[str, str]] = (
        {str(k): str(v) for k, v in group_map.items()} if group_map is not None else None
    )

    if df is None or df.empty:
        return ProportionResult(
            summary_df=pd.DataFrame(),
            replicates_df=pd.DataFrame(),
            diversity_df=compute_sample_diversity(pd.DataFrame()),
            clr_df=pd.DataFrame(),
            stats_df=pd.DataFrame(columns=_STATS_COLUMNS),
            cell_types=[],
            denominator_mode=mode,
            metadata={"n_samples": 0, "n_units": 0, "n_cells": 0},
        )

    work, s_col, ct_col = _resolve_sample_and_type_columns(df, cell_type_col, sample_col)
    all_samples = list(dict.fromkeys(work[s_col].tolist()))

    subset_list: List[str] = []
    if parent_subset is not None:
        subset_list = list(dict.fromkeys(str(x) for x in parent_subset if str(x).strip()))

    if mode == "parent_lineage":
        if not subset_list:
            raise ValueError(
                "parent_subset must be a non-empty list when denominator_mode='parent_lineage'."
            )
        work_eval = work[work[ct_col].isin(set(subset_list))].copy()
        cell_types = sorted(subset_list)
    else:
        if subset_list:
            work_eval = work[work[ct_col].isin(set(subset_list))].copy()
        else:
            work_eval = work
        cell_types = sorted(work_eval[ct_col].unique().tolist())

    if mode == "roi_compartment" and not rois:
        raise ValueError("rois must be provided when denominator_mode='roi_compartment'.")

    def _resolve_group(sample_name: str) -> str:
        if norm_group_map is None:
            return "All"
        return norm_group_map.get(sample_name, "Unassigned")

    units: List[Tuple[str, str, pd.DataFrame]] = []
    if mode == "roi_compartment":
        scale = float(scale_factor)
        for roi in rois or ():
            roi_scale = float(roi.microns_per_pixel) if roi.microns_per_pixel is not None else scale
            target_sample = roi.sample
            if target_sample is None and len(all_samples) == 1:
                target_sample = all_samples[0]
            sub_roi, _, _ = compute_polygon_area_and_filter(
                work_eval,
                roi.inclusion_polygons,
                roi.exclusion_polygons,
                scale_factor=roi_scale,
                sample_col=s_col,
                sample_name=target_sample,
            )
            if target_sample is not None:
                sample_label = str(target_sample)
            elif not sub_roi.empty and sub_roi[s_col].nunique() == 1:
                sample_label = str(sub_roi[s_col].iloc[0])
            else:
                sample_label = roi.name
            units.append((sample_label, roi.name, sub_roi))
    else:
        for sample_name in all_samples:
            sub = work_eval[work_eval[s_col] == sample_name]
            units.append((sample_name, "Whole Sample", sub))

    eps = float(pseudocount) if pseudocount > 0.0 else 1e-4
    rep_rows: List[Dict[str, Any]] = []
    clr_rows: List[Dict[str, Any]] = []

    for sample_name, roi_name, sub_df in units:
        grp = _resolve_group(sample_name)
        denom = int(len(sub_df))
        counts_map = sub_df[ct_col].value_counts().to_dict() if denom > 0 else {}
        counts_vec = np.array([int(counts_map.get(ct, 0)) for ct in cell_types], dtype=float)
        if denom > 0:
            props_vec = counts_vec / float(denom)
            pcts_vec = props_vec * 100.0
            if len(cell_types) > 0:
                log_p = np.log(props_vec + eps)
                clr_vec = log_p - float(np.mean(log_p))
            else:
                clr_vec = np.empty(0, dtype=float)
        else:
            props_vec = np.full(len(cell_types), np.nan, dtype=float)
            pcts_vec = np.full(len(cell_types), np.nan, dtype=float)
            clr_vec = np.full(len(cell_types), np.nan, dtype=float)

        clr_entry: Dict[str, Any] = {
            COL_SAMPLE: sample_name,
            "Sample": sample_name,
            "ROI": roi_name,
            "Group": grp,
        }
        for idx, ct in enumerate(cell_types):
            clr_entry[ct] = float(clr_vec[idx])
            rep_rows.append(
                {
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
            )
        clr_rows.append(clr_entry)

    replicates_df = pd.DataFrame(rep_rows)
    clr_df = pd.DataFrame(clr_rows)
    diversity_df = compute_sample_diversity(
        replicates_df,
        sample_col=COL_SAMPLE,
        cell_type_col="cell_type",
        count_col="count",
    )

    summary_rows: List[Dict[str, Any]] = []
    if not replicates_df.empty:
        groups_order = list(dict.fromkeys(replicates_df["Group"].tolist()))
        for grp in groups_order:
            for ct in cell_types:
                sub_rep = replicates_df[
                    (replicates_df["Group"] == grp) & (replicates_df["cell_type"] == ct)
                ]
                if sub_rep.empty:
                    continue
                finite_rep = sub_rep[
                    np.isfinite(
                        pd.to_numeric(sub_rep["proportion"], errors="coerce").to_numpy(dtype=float)
                    )
                ]
                if finite_rep.empty:
                    continue
                sample_agg = finite_rep.groupby(COL_SAMPLE, observed=True)[
                    ["proportion", "percentage", "clr"]
                ].mean()
                p_vals = sample_agg["proportion"].to_numpy(dtype=float)
                p_vals = p_vals[np.isfinite(p_vals)]
                pct_vals = sample_agg["percentage"].to_numpy(dtype=float)
                pct_vals = pct_vals[np.isfinite(pct_vals)]
                clr_vals = sample_agg["clr"].to_numpy(dtype=float)
                clr_vals = clr_vals[np.isfinite(clr_vals)]
                n_samples = int(len(p_vals))
                if n_samples == 0:
                    continue
                sd_p = float(np.std(p_vals, ddof=1)) if n_samples > 1 else 0.0
                sem_p = sd_p / float(np.sqrt(n_samples)) if n_samples > 0 else 0.0
                sd_pct = float(np.std(pct_vals, ddof=1)) if n_samples > 1 else 0.0
                sem_pct = sd_pct / float(np.sqrt(n_samples)) if n_samples > 0 else 0.0
                summary_rows.append(
                    {
                        "Group": grp,
                        "cell_type": ct,
                        "N_Samples": n_samples,
                        "N_Units": int(len(finite_rep)),
                        "Total_Count": int(finite_rep["count"].sum()),
                        "Mean_Proportion": float(np.mean(p_vals)),
                        "SD_Proportion": sd_p,
                        "SEM_Proportion": sem_p,
                        "Median_Proportion": float(np.median(p_vals)),
                        "Mean_Percentage": float(np.mean(pct_vals)),
                        "SD_Percentage": sd_pct,
                        "SEM_Percentage": sem_pct,
                        "Median_Percentage": float(np.median(pct_vals)),
                        "Mean_CLR": float(np.mean(clr_vals)),
                    }
                )
    summary_df = pd.DataFrame(summary_rows)

    stats_df = _compute_group_stats_table(
        replicates_df=replicates_df,
        value_col="proportion",
        categories=cell_types,
        group_map=norm_group_map,
        stat_test=stat_test,
        p_adjust=p_adjust,
        include_all_cells=False,
    )
    diversity_stats_df = _compute_diversity_stats(
        diversity_df=diversity_df,
        group_map=norm_group_map,
        stat_test=stat_test,
        p_adjust=p_adjust,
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
            "stat_test": stat_test,
            "p_adjust": p_adjust,
            "pseudocount": eps,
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
    df: pd.DataFrame,
    *,
    cell_type_col: Optional[str] = None,
    sample_col: Optional[str] = None,
    k_neighbors: Optional[int] = 15,
    max_radius_px: Optional[float] = None,
) -> pd.Series:
    """Compute per-cell spatial neighborhood Shannon diversity ``H_i`` (nats) via ``cKDTree``.

    Neighborhoods are isolated per sample and consider up to ``k_neighbors`` nearest
    neighbors within ``max_radius_px`` (when provided), always including the cell itself
    when coordinates are finite so isolated cells yield ``0.0`` nats.
    """
    if df is None:
        return pd.Series(dtype=np.float64, name="local_shannon_H")
    if df.empty:
        return pd.Series(np.empty(0, dtype=np.float64), index=df.index, name="local_shannon_H")

    work = ensure_canonical_dataframe(df, inplace=False, require_coordinates=False)
    if COL_X not in work.columns or COL_Y not in work.columns:
        raise ValueError(
            f"DataFrame missing spatial coordinate columns ({COL_X!r}, {COL_Y!r})."
        )

    if cell_type_col is not None and cell_type_col in work.columns:
        ct_series = work[cell_type_col]
    elif cell_type_col is not None and cell_type_col in df.columns:
        ct_series = df[cell_type_col]
    elif COL_CELL_TYPE in work.columns:
        ct_series = work[COL_CELL_TYPE]
    else:
        raise KeyError(
            f"Cell type column {cell_type_col or COL_CELL_TYPE!r} not found in DataFrame."
        )
    ct_labels = (
        ct_series.fillna("Unassigned")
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
            if (sample_col is not None and sample_col in df.columns)
            else find_sample_column(work)
        )
    )
    if resolved_s_col is not None:
        raw_s = df[resolved_s_col] if resolved_s_col in df.columns else work[resolved_s_col]
        s_vals = raw_s.fillna("Sample_1").astype(str).str.strip().replace("", "Sample_1").to_numpy()
        sample_names = list(dict.fromkeys(s_vals.tolist()))
        sample_slices = [np.flatnonzero(s_vals == sn) for sn in sample_names]
    else:
        sample_slices = [np.arange(len(work), dtype=np.int64)]

    x_all = pd.to_numeric(work[COL_X], errors="coerce").to_numpy(dtype=np.float64)
    y_all = pd.to_numeric(work[COL_Y], errors="coerce").to_numpy(dtype=np.float64)
    r_lim: Optional[float] = (
        float(max_radius_px)
        if (max_radius_px is not None and np.isfinite(max_radius_px) and float(max_radius_px) > 0.0)
        else None
    )

    out = np.full(len(work), np.nan, dtype=np.float64)
    for s_idx in sample_slices:
        if s_idx.size == 0:
            continue
        sx = x_all[s_idx]
        sy = y_all[s_idx]
        finite_mask = np.isfinite(sx) & np.isfinite(sy)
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

    return pd.Series(out, index=df.index, name="local_shannon_H", dtype=np.float64)


__all__ = [
    "ProportionResult",
    "compute_sample_diversity",
    "compute_local_shannon_diversity",
    "compute_cell_proportions",
]
