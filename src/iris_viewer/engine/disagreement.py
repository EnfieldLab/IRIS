"""Multi-model segmentation disagreement scoring and diagnostic overlays.

- Quantifies pixel/instance agreement and classifies Split/Merge/Shift/Exclusive cells
- Renders disagreement heatmaps, contours, and per-method comparison overlays
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.ndimage import binary_dilation
from scipy.optimize import linear_sum_assignment
from skimage.segmentation import find_boundaries

DISAGREEMENT_CATEGORIES: Tuple[str, ...] = (
    "Agreed",
    "Boundary Shift",
    "Split",
    "Merge",
    "Model-Exclusive",
)

METHOD_QC_COLORS: Tuple[str, ...] = (
    "#00E5FF",
    "#FF2D95",
    "#FFD60A",
    "#32D74B",
    "#BF5AF2",
    "#FF9F0A",
)

# RGBA float32 colors for contour rendering
_CATEGORY_COLORS_RGBA: Dict[str, np.ndarray] = {
    "Split": np.array([1.0, 59.0 / 255.0, 48.0 / 255.0, 1.0], dtype=np.float32),
    "Merge": np.array([191.0 / 255.0, 90.0 / 255.0, 242.0 / 255.0, 1.0], dtype=np.float32),
    "Boundary Shift": np.array([1.0, 204.0 / 255.0, 0.0, 1.0], dtype=np.float32),
    "Model-Exclusive": np.array([0.0, 229.0 / 255.0, 1.0, 1.0], dtype=np.float32),
    "Agreed": np.array([52.0 / 255.0, 199.0 / 255.0, 89.0 / 255.0, 1.0], dtype=np.float32),
}


@dataclass
class DisagreementItem:
    region_id: int
    category: str  # "Boundary Shift" | "Split" | "Merge" | "Model-Exclusive"
    severity: float  # [0.0, 1.0]
    best_iou: float  # [0.0, 1.0]
    bbox: Tuple[int, int, int, int]  # (min_row, min_col, max_row, max_col)
    centroid_yx: Tuple[float, float]
    method_cell_ids: Dict[str, List[int]]  # method_name -> overlapping label IDs
    dice: float = 0.0
    overlap_coeff: float = 0.0


@dataclass
class DisagreementReport:
    methods: List[str]
    reference_method: str
    compare_mode: str  # "Nuclear Masks" | "Cytoplasm Masks" | "Both"
    iou_threshold: float
    disagreement_heatmap: np.ndarray  # (H, W) float32 in [0, 1]
    agreement_map: np.ndarray  # (H, W) float32 in [0, 1]
    pairwise_dice: pd.DataFrame  # (M, M) pixel foreground Dice
    pairwise_iou: pd.DataFrame  # (M, M) mean matched-instance IoU
    model_summary: pd.DataFrame  # ["Method", "Cell_Count", "Median_Area_px", "Mean_Peer_IoU"]
    per_cell_iou: Dict[int, float]  # ref_cell_id -> mean best peer IoU
    items: List[DisagreementItem]  # sorted descending by severity (disputed regions only)
    category_counts: Dict[str, int]
    total_ref_cells: int
    agreed_cells: int
    flagged_regions: int
    mean_iou: float


@dataclass
class _MethodMaskInfo:
    mask: np.ndarray
    max_label: int
    areas: np.ndarray
    cell_ids: np.ndarray
    area_map: Dict[int, int]
    bboxes: Dict[int, Tuple[int, int, int, int]]
    centroids: Dict[int, Tuple[float, float]]


@dataclass
class _OverlapEdge:
    a_id: int
    b_id: int
    inter: int
    iou: float
    frac_a: float
    frac_b: float
    dice: float
    overlap_coeff: float
    min_comp_iou: Optional[float] = None


def _extract_masks_for_mode(
    segmentation_results: Dict[str, Dict[str, Optional[np.ndarray]]],
    compare_mode: str,
) -> Dict[str, np.ndarray]:
    """Select and validate 2D integer label masks according to compare_mode."""
    valid_modes = {"Nuclear Masks", "Cytoplasm Masks", "Both"}
    if compare_mode not in valid_modes:
        raise ValueError(
            f"Unsupported compare_mode '{compare_mode}'. Expected one of {sorted(valid_modes)}."
        )

    valid_entries = [
        (method_name, res)
        for method_name, res in segmentation_results.items()
        if isinstance(res, dict)
        and (res.get("nuclear") is not None or res.get("cytoplasm") is not None)
    ]
    all_have_cyto = bool(valid_entries) and all(
        res.get("cytoplasm") is not None for _, res in valid_entries
    )

    masks: Dict[str, np.ndarray] = {}
    expected_shape: Optional[Tuple[int, int]] = None

    for method_name, res in valid_entries:
        nuc = res.get("nuclear")
        cyto = res.get("cytoplasm")

        chosen: Optional[np.ndarray] = None
        if compare_mode == "Nuclear Masks":
            chosen = nuc
        elif compare_mode == "Cytoplasm Masks":
            chosen = cyto
        else:
            if all_have_cyto:
                chosen = np.where(cyto > 0, cyto, nuc) if nuc is not None else cyto
            else:
                chosen = nuc

        if chosen is None:
            continue

        arr = np.asarray(chosen)
        if arr.ndim != 2:
            raise ValueError(
                f"Segmentation mask for '{method_name}' must be 2D, got shape {arr.shape}."
            )
        if expected_shape is None:
            expected_shape = arr.shape
        elif arr.shape != expected_shape:
            raise ValueError(
                f"Mask shape mismatch: '{method_name}' has {arr.shape}, expected {expected_shape}."
            )

        if np.any(arr < 0):
            arr = np.maximum(arr, 0)
        masks[method_name] = arr.astype(np.int64, copy=False)

    if not masks:
        raise ValueError(
            f"No valid segmentation masks found for compare_mode='{compare_mode}'."
        )
    return masks


def _extract_method_info(mask: np.ndarray) -> _MethodMaskInfo:
    """Compute vectorized areas, bboxes, and centroids safely for sparse or contiguous IDs."""
    h, w = mask.shape[:2]
    pos = mask > 0
    if mask.size == 0 or not np.any(pos):
        return _MethodMaskInfo(
            mask=mask,
            max_label=0,
            areas=np.zeros(0, dtype=np.int64),
            cell_ids=np.array([], dtype=np.int64),
            area_map={},
            bboxes={},
            centroids={},
        )

    y_nz, x_nz = np.nonzero(pos)
    lbl_nz = np.asarray(mask[y_nz, x_nz], dtype=np.int64)
    cell_ids, inv = np.unique(lbl_nz, return_inverse=True)
    n_cells = int(cell_ids.size)
    max_lbl = int(cell_ids[-1])

    counts = np.bincount(inv, minlength=n_cells).astype(np.int64)
    sum_y = np.bincount(inv, weights=y_nz.astype(np.float64), minlength=n_cells)
    sum_x = np.bincount(inv, weights=x_nz.astype(np.float64), minlength=n_cells)

    min_y = np.full(n_cells, h, dtype=np.int64)
    max_y = np.full(n_cells, -1, dtype=np.int64)
    min_x = np.full(n_cells, w, dtype=np.int64)
    max_x = np.full(n_cells, -1, dtype=np.int64)
    np.minimum.at(min_y, inv, y_nz)
    np.maximum.at(max_y, inv, y_nz)
    np.minimum.at(min_x, inv, x_nz)
    np.maximum.at(max_x, inv, x_nz)

    area_map: Dict[int, int] = {}
    bboxes: Dict[int, Tuple[int, int, int, int]] = {}
    centroids: Dict[int, Tuple[float, float]] = {}
    for k, cid in enumerate(cell_ids):
        cid_int = int(cid)
        c_area = int(counts[k])
        area_map[cid_int] = c_area
        bboxes[cid_int] = (
            int(min_y[k]),
            int(min_x[k]),
            int(max_y[k]) + 1,
            int(max_x[k]) + 1,
        )
        centroids[cid_int] = (float(sum_y[k] / c_area), float(sum_x[k] / c_area))

    return _MethodMaskInfo(
        mask=mask,
        max_label=max_lbl,
        areas=counts,
        cell_ids=cell_ids,
        area_map=area_map,
        bboxes=bboxes,
        centroids=centroids,
    )


def _compute_sparse_overlaps(
    info_a: _MethodMaskInfo,
    info_b: _MethodMaskInfo,
) -> Tuple[Dict[int, List[_OverlapEdge]], Dict[int, List[_OverlapEdge]], List[_OverlapEdge]]:
    """Compute sparse cell-pair intersections and IoUs in O(H*W) without quadratic loops."""
    a_to_b: Dict[int, List[_OverlapEdge]] = {}
    b_to_a: Dict[int, List[_OverlapEdge]] = {}
    edges: List[_OverlapEdge] = []

    if info_a.cell_ids.size == 0 or info_b.cell_ids.size == 0:
        return a_to_b, b_to_a, edges

    both = (info_a.mask > 0) & (info_b.mask > 0)
    if not np.any(both):
        return a_to_b, b_to_a, edges

    la = np.asarray(info_a.mask[both], dtype=np.int64)
    lb = np.asarray(info_b.mask[both], dtype=np.int64)
    idx_a_pix = np.searchsorted(info_a.cell_ids, la)
    idx_b_pix = np.searchsorted(info_b.cell_ids, lb)
    stride = int(info_b.cell_ids.size) + 1
    keys = idx_a_pix * stride + idx_b_pix
    uniq_keys, counts = np.unique(keys, return_counts=True)

    a_indices = uniq_keys // stride
    b_indices = uniq_keys % stride
    a_ids = info_a.cell_ids[a_indices]
    b_ids = info_b.cell_ids[b_indices]
    areas_a = info_a.areas[a_indices]
    areas_b = info_b.areas[b_indices]
    unions = areas_a + areas_b - counts

    ious = counts.astype(np.float64) / np.maximum(unions, 1)
    frac_a_arr = counts.astype(np.float64) / np.maximum(areas_a, 1)
    frac_b_arr = counts.astype(np.float64) / np.maximum(areas_b, 1)
    dice_arr = (2.0 * counts.astype(np.float64)) / np.maximum(areas_a + areas_b, 1)
    ov_arr = counts.astype(np.float64) / np.maximum(np.minimum(areas_a, areas_b), 1)

    for idx in range(len(uniq_keys)):
        aid = int(a_ids[idx])
        bid = int(b_ids[idx])
        edge = _OverlapEdge(
            a_id=aid,
            b_id=bid,
            inter=int(counts[idx]),
            iou=float(ious[idx]),
            frac_a=float(frac_a_arr[idx]),
            frac_b=float(frac_b_arr[idx]),
            dice=float(dice_arr[idx]),
            overlap_coeff=float(ov_arr[idx]),
        )
        edges.append(edge)
        a_to_b.setdefault(aid, []).append(edge)
        b_to_a.setdefault(bid, []).append(edge)

    return a_to_b, b_to_a, edges


def _matched_instance_metrics(
    info_a: _MethodMaskInfo,
    info_b: _MethodMaskInfo,
    edges: List[_OverlapEdge],
    *,
    f1_iou_threshold: float = 0.50,
) -> Tuple[float, float]:
    """Compute symmetric 1-to-1 matched-instance Jaccard IoU and instance F1."""
    n_a = int(info_a.cell_ids.size)
    n_b = int(info_b.cell_ids.size)
    if n_a == 0 and n_b == 0:
        return 1.0, 1.0
    if n_a == 0 or n_b == 0 or not edges:
        return 0.0, 0.0

    adj_a: Dict[int, List[_OverlapEdge]] = {}
    adj_b: Dict[int, List[_OverlapEdge]] = {}
    for edge in edges:
        adj_a.setdefault(edge.a_id, []).append(edge)
        adj_b.setdefault(edge.b_id, []).append(edge)

    visited_a: set[int] = set()
    visited_b: set[int] = set()
    iou_sum = 0.0
    n_matched = 0
    tp_f1 = 0

    for seed_a in adj_a:
        if seed_a in visited_a:
            continue
        comp_a: List[int] = []
        comp_b: List[int] = []
        comp_edges: List[_OverlapEdge] = []
        queue_a: List[int] = [seed_a]
        visited_a.add(seed_a)
        while queue_a:
            curr_a = queue_a.pop()
            comp_a.append(curr_a)
            for edge in adj_a.get(curr_a, ()):
                comp_edges.append(edge)
                if edge.b_id not in visited_b:
                    visited_b.add(edge.b_id)
                    comp_b.append(edge.b_id)
                    for back_edge in adj_b.get(edge.b_id, ()):
                        if back_edge.a_id not in visited_a:
                            visited_a.add(back_edge.a_id)
                            queue_a.append(back_edge.a_id)

        if len(comp_a) == 1 or len(comp_b) == 1:
            best_iou = max(e.iou for e in comp_edges)
            if best_iou > 0.0:
                iou_sum += best_iou
                n_matched += 1
                if best_iou >= f1_iou_threshold:
                    tp_f1 += 1
        else:
            a_idx = {aid: i for i, aid in enumerate(comp_a)}
            b_idx = {bid: j for j, bid in enumerate(comp_b)}
            score_mat = np.zeros((len(comp_a), len(comp_b)), dtype=np.float64)
            for edge in comp_edges:
                r = a_idx[edge.a_id]
                c = b_idx[edge.b_id]
                if edge.iou > score_mat[r, c]:
                    score_mat[r, c] = edge.iou
            row_ind, col_ind = linear_sum_assignment(score_mat, maximize=True)
            matched_scores = score_mat[row_ind, col_ind]
            pos_scores = matched_scores[matched_scores > 0.0]
            if pos_scores.size > 0:
                iou_sum += float(pos_scores.sum())
                n_matched += int(pos_scores.size)
                tp_f1 += int(np.count_nonzero(pos_scores >= f1_iou_threshold))

    union_denom = max(1, n_a + n_b - n_matched)
    inst_iou = float(iou_sum / float(union_denom))
    inst_f1 = float((2.0 * tp_f1) / float(n_a + n_b))
    return inst_iou, inst_f1


def _matched_instance_iou(
    info_a: _MethodMaskInfo,
    info_b: _MethodMaskInfo,
    edges: List[_OverlapEdge],
) -> float:
    """Compute symmetric 1-to-1 matched-instance IoU via Jaccard instance union."""
    inst_iou, _ = _matched_instance_metrics(info_a, info_b, edges)
    return inst_iou


def _swap_overlap_direction(
    b_to_a: Dict[int, List[_OverlapEdge]],
    a_to_b: Dict[int, List[_OverlapEdge]],
    edges: List[_OverlapEdge],
) -> Tuple[Dict[int, List[_OverlapEdge]], Dict[int, List[_OverlapEdge]], List[_OverlapEdge]]:
    """Orient overlap edges from method B -> method A so ``a_id/frac_a`` always match the first key."""
    swapped_edges: List[_OverlapEdge] = []
    out_b_to_a: Dict[int, List[_OverlapEdge]] = {}
    out_a_to_b: Dict[int, List[_OverlapEdge]] = {}
    for edge in edges:
        rev = _OverlapEdge(
            a_id=edge.b_id,
            b_id=edge.a_id,
            inter=edge.inter,
            iou=edge.iou,
            frac_a=edge.frac_b,
            frac_b=edge.frac_a,
            dice=edge.dice,
            overlap_coeff=edge.overlap_coeff,
            min_comp_iou=edge.min_comp_iou,
        )
        swapped_edges.append(rev)
        out_b_to_a.setdefault(rev.a_id, []).append(rev)
        out_a_to_b.setdefault(rev.b_id, []).append(rev)
    return out_b_to_a, out_a_to_b, swapped_edges


def _union_bboxes(bboxes: List[Tuple[int, int, int, int]]) -> Tuple[int, int, int, int]:
    min_r = min(b[0] for b in bboxes)
    min_c = min(b[1] for b in bboxes)
    max_r = max(b[2] for b in bboxes)
    max_c = max(b[3] for b in bboxes)
    return (min_r, min_c, max_r, max_c)


def _weighted_centroid(
    cids_and_infos: List[Tuple[int, _MethodMaskInfo]],
) -> Tuple[float, float]:
    total_area = 0.0
    sum_y = 0.0
    sum_x = 0.0
    for cid, info in cids_and_infos:
        area = float(info.area_map.get(cid, 0))
        cy, cx = info.centroids[cid]
        total_area += area
        sum_y += cy * area
        sum_x += cx * area
    if total_area <= 0.0:
        return (0.0, 0.0)
    return (sum_y / total_area, sum_x / total_area)


class _UnionFind:
    def __init__(self) -> None:
        self.parent: Dict[int, int] = {}

    def find(self, x: int) -> int:
        p = self.parent.setdefault(x, x)
        if p != x:
            self.parent[x] = self.find(p)
        return self.parent[x]

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[rb] = ra


def compute_model_disagreement(
    segmentation_results: Dict[str, Dict[str, Optional[np.ndarray]]],
    compare_mode: str = "Nuclear Masks",
    reference_method: Optional[str] = None,
    iou_threshold: float = 0.65,
    selected_methods: Optional[Sequence[str]] = None,
) -> DisagreementReport:
    """Compare multiple segmentation masks and identify spatial model disagreements."""
    if selected_methods is not None:
        filtered_results = {
            m: segmentation_results[m]
            for m in selected_methods
            if m in segmentation_results
        }
    else:
        filtered_results = segmentation_results

    masks = _extract_masks_for_mode(filtered_results, compare_mode)
    methods = list(masks.keys())
    n_methods = len(methods)
    h, w = next(iter(masks.values())).shape

    infos: Dict[str, _MethodMaskInfo] = {m: _extract_method_info(masks[m]) for m in methods}

    nuc_masks: Dict[str, np.ndarray] = {}
    cyto_masks: Dict[str, np.ndarray] = {}
    nuc_infos: Dict[str, _MethodMaskInfo] = {}
    cyto_infos: Dict[str, _MethodMaskInfo] = {}
    if compare_mode == "Both":
        for m in methods:
            entry = filtered_results.get(m, {})
            if not isinstance(entry, dict):
                continue
            n_raw = entry.get("nuclear")
            c_raw = entry.get("cytoplasm")
            n_arr: Optional[np.ndarray] = None
            c_arr: Optional[np.ndarray] = None
            if n_raw is not None and np.asarray(n_raw).shape == (h, w):
                n_tmp = np.asarray(n_raw)
                if np.any(n_tmp < 0):
                    n_tmp = np.maximum(n_tmp, 0)
                n_arr = n_tmp.astype(np.int64, copy=False)
            if c_raw is not None and np.asarray(c_raw).shape == (h, w):
                c_tmp = np.asarray(c_raw)
                if np.any(c_tmp < 0):
                    c_tmp = np.maximum(c_tmp, 0)
                c_arr = c_tmp.astype(np.int64, copy=False)
            if n_arr is not None and c_arr is not None:
                ov = (n_arr > 0) & (c_arr > 0)
                if np.any(ov) and not np.array_equal(n_arr[ov], c_arr[ov]):
                    from iris_viewer.engine.segmentation.base import (
                        reconcile_nuclear_and_cytoplasm_masks,
                    )

                    rn, rc = reconcile_nuclear_and_cytoplasm_masks(n_arr, c_arr)
                    n_arr = rn.astype(np.int64, copy=False)
                    if rc is not None:
                        c_arr = rc.astype(np.int64, copy=False)
            if n_arr is not None:
                nuc_masks[m] = n_arr
                nuc_infos[m] = _extract_method_info(n_arr)
            if c_arr is not None:
                cyto_masks[m] = c_arr
                cyto_infos[m] = _extract_method_info(c_arr)

    # Pairwise pixel foreground Dice, matched-instance IoU, and instance F1
    dice_mat = np.eye(n_methods, dtype=np.float64)
    iou_mat = np.eye(n_methods, dtype=np.float64)
    f1_mat = np.eye(n_methods, dtype=np.float64)

    pair_overlaps: Dict[
        Tuple[str, str],
        Tuple[Dict[int, List[_OverlapEdge]], Dict[int, List[_OverlapEdge]], List[_OverlapEdge]],
    ] = {}

    fg_masks = {m: (masks[m] > 0) for m in methods}
    fg_counts = {m: int(np.count_nonzero(fg_masks[m])) for m in methods}

    for i in range(n_methods):
        m_i = methods[i]
        for j in range(i + 1, n_methods):
            m_j = methods[j]
            both_have_dual = (
                compare_mode == "Both"
                and m_i in nuc_infos
                and m_i in cyto_infos
                and m_j in nuc_infos
                and m_j in cyto_infos
            )
            if both_have_dual:
                fn_i = nuc_masks[m_i] > 0
                fn_j = nuc_masks[m_j] > 0
                fc_i = cyto_masks[m_i] > 0
                fc_j = cyto_masks[m_j] > 0
                dn = int(np.count_nonzero(fn_i)) + int(np.count_nonzero(fn_j))
                dc = int(np.count_nonzero(fc_i)) + int(np.count_nonzero(fc_j))
                dice_n = (2.0 * int(np.count_nonzero(fn_i & fn_j)) / dn) if dn > 0 else 1.0
                dice_c = (2.0 * int(np.count_nonzero(fc_i & fc_j)) / dc) if dc > 0 else 1.0
                dice = 0.5 * (dice_n + dice_c)
                dice_mat[i, j] = dice
                dice_mat[j, i] = dice

                _, _, edges_n = _compute_sparse_overlaps(nuc_infos[m_i], nuc_infos[m_j])
                _, _, edges_c = _compute_sparse_overlaps(cyto_infos[m_i], cyto_infos[m_j])
                inst_iou_n, inst_f1_n = _matched_instance_metrics(
                    nuc_infos[m_i], nuc_infos[m_j], edges_n
                )
                inst_iou_c, inst_f1_c = _matched_instance_metrics(
                    cyto_infos[m_i], cyto_infos[m_j], edges_c
                )
                inst_iou = 0.5 * (inst_iou_n + inst_iou_c)
                inst_f1 = 0.5 * (inst_f1_n + inst_f1_c)

                n_map = {(e.a_id, e.b_id): e for e in edges_n}
                c_map = {(e.a_id, e.b_id): e for e in edges_c}
                a_to_b: Dict[int, List[_OverlapEdge]] = {}
                b_to_a: Dict[int, List[_OverlapEdge]] = {}
                edges: List[_OverlapEdge] = []
                cyto_map_i = cyto_infos[m_i].area_map
                cyto_map_j = cyto_infos[m_j].area_map
                for aid, bid in sorted(set(n_map.keys()) | set(c_map.keys())):
                    en = n_map.get((aid, bid))
                    ec = c_map.get((aid, bid))
                    if aid in cyto_map_i or bid in cyto_map_j:
                        n_iou = en.iou if en is not None else 0.0
                        c_iou = ec.iou if ec is not None else 0.0
                        avg_iou = 0.5 * (n_iou + c_iou)
                        min_c_iou = min(n_iou, c_iou)
                        avg_dice = 0.5 * (
                            (en.dice if en is not None else 0.0)
                            + (ec.dice if ec is not None else 0.0)
                        )
                        avg_ov = 0.5 * (
                            (en.overlap_coeff if en is not None else 0.0)
                            + (ec.overlap_coeff if ec is not None else 0.0)
                        )
                        fa = max(
                            en.frac_a if en is not None else 0.0,
                            ec.frac_a if ec is not None else 0.0,
                        )
                        fb = max(
                            en.frac_b if en is not None else 0.0,
                            ec.frac_b if ec is not None else 0.0,
                        )
                        inter_tot = (en.inter if en is not None else 0) + (
                            ec.inter if ec is not None else 0
                        )
                    else:
                        assert en is not None
                        avg_iou = en.iou
                        min_c_iou = en.iou
                        avg_dice = en.dice
                        avg_ov = en.overlap_coeff
                        fa = en.frac_a
                        fb = en.frac_b
                        inter_tot = en.inter
                    comb_edge = _OverlapEdge(
                        a_id=aid,
                        b_id=bid,
                        inter=inter_tot,
                        iou=avg_iou,
                        frac_a=fa,
                        frac_b=fb,
                        dice=avg_dice,
                        overlap_coeff=avg_ov,
                        min_comp_iou=min_c_iou,
                    )
                    edges.append(comb_edge)
                    a_to_b.setdefault(aid, []).append(comb_edge)
                    b_to_a.setdefault(bid, []).append(comb_edge)
            elif (
                compare_mode == "Both"
                and m_i in nuc_infos
                and m_j in nuc_infos
            ):
                fn_i = nuc_masks[m_i] > 0
                fn_j = nuc_masks[m_j] > 0
                dn = int(np.count_nonzero(fn_i)) + int(np.count_nonzero(fn_j))
                dice = (2.0 * int(np.count_nonzero(fn_i & fn_j)) / dn) if dn > 0 else 1.0
                dice_mat[i, j] = dice
                dice_mat[j, i] = dice
                a_to_b, b_to_a, edges = _compute_sparse_overlaps(nuc_infos[m_i], nuc_infos[m_j])
                inst_iou, inst_f1 = _matched_instance_metrics(
                    nuc_infos[m_i], nuc_infos[m_j], edges
                )
            else:
                inter_fg = int(np.count_nonzero(fg_masks[m_i] & fg_masks[m_j]))
                denom_fg = fg_counts[m_i] + fg_counts[m_j]
                dice = (2.0 * inter_fg / denom_fg) if denom_fg > 0 else 1.0
                dice_mat[i, j] = dice
                dice_mat[j, i] = dice
                a_to_b, b_to_a, edges = _compute_sparse_overlaps(infos[m_i], infos[m_j])
                inst_iou, inst_f1 = _matched_instance_metrics(infos[m_i], infos[m_j], edges)

            pair_overlaps[(m_i, m_j)] = (a_to_b, b_to_a, edges)
            pair_overlaps[(m_j, m_i)] = _swap_overlap_direction(b_to_a, a_to_b, edges)
            iou_mat[i, j] = inst_iou
            iou_mat[j, i] = inst_iou
            f1_mat[i, j] = inst_f1
            f1_mat[j, i] = inst_f1

    def _pick_best_f1_reference() -> str:
        if n_methods == 1:
            return methods[0]
        best_idx = 0
        best_key = (-1.0, -1.0, -1)
        for idx_m, m_name in enumerate(methods):
            peer_f1 = [f1_mat[idx_m, k] for k in range(n_methods) if k != idx_m]
            peer_iou = [iou_mat[idx_m, k] for k in range(n_methods) if k != idx_m]
            score_key = (
                float(np.mean(peer_f1)) if peer_f1 else 1.0,
                float(np.mean(peer_iou)) if peer_iou else 1.0,
                int(infos[m_name].cell_ids.size),
            )
            if score_key > best_key:
                best_key = score_key
                best_idx = idx_m
        return methods[best_idx]

    if reference_method is not None:
        if reference_method in masks:
            ref_method = reference_method
        elif reference_method in segmentation_results:
            ref_method = _pick_best_f1_reference()
        else:
            raise ValueError(f"Reference method '{reference_method}' not found in results.")
    else:
        ref_method = _pick_best_f1_reference()

    ref_info = infos[ref_method]
    peers = [m for m in methods if m != ref_method]

    pairwise_dice = pd.DataFrame(dice_mat, index=methods, columns=methods)
    pairwise_iou = pd.DataFrame(iou_mat, index=methods, columns=methods)

    # Model summary table
    summary_rows = []
    for i, m in enumerate(methods):
        m_areas = infos[m].areas
        med_area = float(np.median(m_areas)) if m_areas.size > 0 else 0.0
        if n_methods == 1:
            mean_peer_iou = 1.0
        else:
            peer_vals = [iou_mat[i, j] for j in range(n_methods) if j != i]
            mean_peer_iou = float(np.mean(peer_vals))
        summary_rows.append(
            {
                "Method": m,
                "Cell_Count": int(infos[m].cell_ids.size),
                "Median_Area_px": med_area,
                "Mean_Peer_IoU": mean_peer_iou,
            }
        )
    model_summary = pd.DataFrame(
        summary_rows,
        columns=["Method", "Cell_Count", "Median_Area_px", "Mean_Peer_IoU"],
    )

    category_counts: Dict[str, int] = {cat: 0 for cat in DISAGREEMENT_CATEGORIES}
    ref_cell_ids = [int(c) for c in ref_info.cell_ids]
    total_ref_cells = len(ref_cell_ids)

    # Single-model edge case
    if n_methods == 1:
        per_cell_iou = {cid: 1.0 for cid in ref_cell_ids}
        category_counts["Agreed"] = total_ref_cells
        disagreement_heatmap = np.zeros((h, w), dtype=np.float32)
        agreement_map = np.ones((h, w), dtype=np.float32)
        return DisagreementReport(
            methods=methods,
            reference_method=ref_method,
            compare_mode=compare_mode,
            iou_threshold=float(iou_threshold),
            disagreement_heatmap=disagreement_heatmap,
            agreement_map=agreement_map,
            pairwise_dice=pairwise_dice,
            pairwise_iou=pairwise_iou,
            model_summary=model_summary,
            per_cell_iou=per_cell_iou,
            items=[],
            category_counts=category_counts,
            total_ref_cells=total_ref_cells,
            agreed_cells=total_ref_cells,
            flagged_regions=0,
            mean_iou=1.0,
        )

    # Compute per-reference-cell best peer IoUs, Dice, and Overlap Coefficients
    per_cell_iou: Dict[int, float] = {}
    per_cell_min_comp_iou: Dict[int, float] = {}
    per_cell_max_iou: Dict[int, float] = {}
    per_cell_dice: Dict[int, float] = {}
    per_cell_overlap: Dict[int, float] = {}
    for rid in ref_cell_ids:
        peer_best_ious: List[float] = []
        peer_best_min_comp: List[float] = []
        peer_best_dices: List[float] = []
        peer_best_ovs: List[float] = []
        for p in peers:
            r_to_p = pair_overlaps[(ref_method, p)][0]
            r_edges = r_to_p.get(rid, [])
            if r_edges:
                best_edge = max(r_edges, key=lambda e: e.iou)
                peer_best_ious.append(best_edge.iou)
                peer_best_min_comp.append(
                    best_edge.iou
                    if best_edge.min_comp_iou is None
                    else best_edge.min_comp_iou
                )
                peer_best_dices.append(best_edge.dice)
                peer_best_ovs.append(best_edge.overlap_coeff)
            else:
                peer_best_ious.append(0.0)
                peer_best_min_comp.append(0.0)
                peer_best_dices.append(0.0)
                peer_best_ovs.append(0.0)
        per_cell_iou[rid] = float(np.mean(peer_best_ious))
        per_cell_min_comp_iou[rid] = float(np.mean(peer_best_min_comp))
        per_cell_max_iou[rid] = float(max(peer_best_ious, default=0.0))
        per_cell_dice[rid] = float(np.mean(peer_best_dices))
        per_cell_overlap[rid] = float(np.mean(peer_best_ovs))

    # Helper to gather overlapping cell IDs across all methods for a group of ref cells
    def _gather_method_ids(r_ids: List[int]) -> Dict[str, List[int]]:
        out: Dict[str, List[int]] = {ref_method: sorted(r_ids)}
        for p in peers:
            r_to_p = pair_overlaps[(ref_method, p)][0]
            pids = set()
            for rid in r_ids:
                for edge in r_to_p.get(rid, []):
                    if edge.iou >= 0.10 or edge.frac_a >= 0.15 or edge.frac_b >= 0.15:
                        pids.add(edge.b_id)
            if pids:
                out[p] = sorted(pids)
        return out

    def _region_bbox_and_centroid(
        method_cids: Dict[str, List[int]],
    ) -> Tuple[Tuple[int, int, int, int], Tuple[float, float]]:
        bboxes: List[Tuple[int, int, int, int]] = []
        weighted_items: List[Tuple[int, _MethodMaskInfo]] = []
        for m_name, cids in method_cids.items():
            m_info = infos[m_name]
            for cid in cids:
                bboxes.append(m_info.bboxes[cid])
                weighted_items.append((cid, m_info))
        return _union_bboxes(bboxes), _weighted_centroid(weighted_items)

    items: List[DisagreementItem] = []
    classified_ref: set = set()
    covered_peer_cells: Dict[str, set] = {p: set() for p in peers}

    # 1. Detect Split reference cells (one ref cell overlaps >= 2 distinct peer cells)
    for rid in ref_cell_ids:
        is_split = False
        for p in peers:
            r_to_p = pair_overlaps[(ref_method, p)][0]
            split_targets = [
                e
                for e in r_to_p.get(rid, [])
                if e.frac_b >= 0.15 and (e.iou >= 0.10 or e.frac_a >= 0.10)
            ]
            if len(split_targets) >= 2:
                is_split = True
                break

        if is_split:
            classified_ref.add(rid)
            m_ids = _gather_method_ids([rid])
            for p in peers:
                covered_peer_cells[p].update(m_ids.get(p, ()))
            bbox, centroid = _region_bbox_and_centroid(m_ids)
            best_iou_val = per_cell_iou[rid]
            severity = float(min(1.0, max(0.75, 1.0 - best_iou_val + 0.15)))
            items.append(
                DisagreementItem(
                    region_id=0,
                    category="Split",
                    severity=severity,
                    best_iou=best_iou_val,
                    bbox=bbox,
                    centroid_yx=centroid,
                    method_cell_ids=m_ids,
                    dice=per_cell_dice[rid],
                    overlap_coeff=per_cell_overlap[rid],
                )
            )

    # 2. Detect Merge groups (>= 2 ref cells map into the same single peer cell)
    merge_uf = _UnionFind()
    merged_ref_candidates: set = set()
    for p in peers:
        r_to_p = pair_overlaps[(ref_method, p)][0]
        p_to_ref_primary: Dict[int, List[int]] = {}
        for rid in ref_cell_ids:
            if rid in classified_ref:
                continue
            r_edges = r_to_p.get(rid, [])
            if not r_edges:
                continue
            best_edge = max(r_edges, key=lambda e: e.inter)
            if best_edge.frac_a >= 0.15 and (
                best_edge.iou >= 0.10 or best_edge.frac_a >= 0.50
            ):
                p_to_ref_primary.setdefault(best_edge.b_id, []).append(rid)

        for r_group in p_to_ref_primary.values():
            if len(r_group) >= 2:
                head = r_group[0]
                merged_ref_candidates.add(head)
                for other_rid in r_group[1:]:
                    merged_ref_candidates.add(other_rid)
                    merge_uf.union(head, other_rid)

    merge_groups: Dict[int, List[int]] = {}
    for rid in sorted(merged_ref_candidates):
        merge_groups.setdefault(merge_uf.find(rid), []).append(rid)

    for r_group in merge_groups.values():
        for rid in r_group:
            classified_ref.add(rid)
        m_ids = _gather_method_ids(r_group)
        for p in peers:
            covered_peer_cells[p].update(m_ids.get(p, ()))
        bbox, centroid = _region_bbox_and_centroid(m_ids)
        best_iou_val = float(np.mean([per_cell_iou[r] for r in r_group]))
        dice_val = float(np.mean([per_cell_dice[r] for r in r_group]))
        ov_val = float(np.mean([per_cell_overlap[r] for r in r_group]))
        severity = float(min(1.0, max(0.75, 1.0 - best_iou_val + 0.15)))
        items.append(
            DisagreementItem(
                region_id=0,
                category="Merge",
                severity=severity,
                best_iou=best_iou_val,
                bbox=bbox,
                centroid_yx=centroid,
                method_cell_ids=m_ids,
                dice=dice_val,
                overlap_coeff=ov_val,
            )
        )

    # 3. Classify remaining reference cells: Model-Exclusive, Boundary Shift, or Agreed
    agreed_cells = 0
    for rid in ref_cell_ids:
        if rid in classified_ref:
            continue
        mean_best = per_cell_iou[rid]
        max_best = per_cell_max_iou[rid]

        if max_best < 0.10:
            m_ids = {ref_method: [rid]}
            bbox, centroid = _region_bbox_and_centroid(m_ids)
            severity = float(max(0.85, 1.0 - mean_best))
            items.append(
                DisagreementItem(
                    region_id=0,
                    category="Model-Exclusive",
                    severity=min(1.0, severity),
                    best_iou=mean_best,
                    bbox=bbox,
                    centroid_yx=centroid,
                    method_cell_ids=m_ids,
                    dice=per_cell_dice[rid],
                    overlap_coeff=per_cell_overlap[rid],
                )
            )
        elif (
            mean_best < float(iou_threshold)
            or per_cell_min_comp_iou[rid] < float(iou_threshold)
        ):
            m_ids = _gather_method_ids([rid])
            for p in peers:
                covered_peer_cells[p].update(m_ids.get(p, ()))
                r_edges = pair_overlaps[(ref_method, p)][0].get(rid, [])
                if r_edges:
                    best_edge = max(r_edges, key=lambda e: e.iou)
                    if best_edge.iou >= 0.10:
                        covered_peer_cells[p].add(best_edge.b_id)
            bbox, centroid = _region_bbox_and_centroid(m_ids)
            eff_shift_iou = min(mean_best, per_cell_min_comp_iou[rid])
            severity = float(np.clip(1.0 - eff_shift_iou, 0.0, 1.0))
            items.append(
                DisagreementItem(
                    region_id=0,
                    category="Boundary Shift",
                    severity=severity,
                    best_iou=mean_best,
                    bbox=bbox,
                    centroid_yx=centroid,
                    method_cell_ids=m_ids,
                    dice=per_cell_dice[rid],
                    overlap_coeff=per_cell_overlap[rid],
                )
            )
        else:
            agreed_cells += 1
            for p in peers:
                r_to_p = pair_overlaps[(ref_method, p)][0]
                r_edges = r_to_p.get(rid, [])
                if r_edges:
                    best_edge = max(r_edges, key=lambda e: e.iou)
                    if best_edge.iou >= 0.10:
                        covered_peer_cells[p].add(best_edge.b_id)
                for edge in r_edges:
                    if edge.iou >= 0.10:
                        covered_peer_cells[p].add(edge.b_id)

    # 4. Orphan peer cells overlapping no reference cell -> Model-Exclusive
    orphan_nodes: List[Tuple[str, int]] = []
    orphan_index: Dict[Tuple[str, int], int] = {}
    for p in peers:
        p_to_ref = pair_overlaps[(p, ref_method)][0]
        for pid in infos[p].cell_ids:
            pid_int = int(pid)
            if pid_int in covered_peer_cells[p]:
                continue
            ref_edges = p_to_ref.get(pid_int, [])
            max_ref_iou = max((e.iou for e in ref_edges), default=0.0)
            if max_ref_iou < 0.10:
                idx = len(orphan_nodes)
                node = (p, pid_int)
                orphan_nodes.append(node)
                orphan_index[node] = idx

    if orphan_nodes:
        orphan_uf = _UnionFind()
        for idx in range(len(orphan_nodes)):
            orphan_uf.find(idx)
        for i_p in range(len(peers)):
            p1 = peers[i_p]
            for j_p in range(i_p + 1, len(peers)):
                p2 = peers[j_p]
                p1_to_p2 = pair_overlaps[(p1, p2)][0]
                for idx, (m_name, cid) in enumerate(orphan_nodes):
                    if m_name != p1:
                        continue
                    for edge in p1_to_p2.get(cid, []):
                        other_node = (p2, edge.b_id)
                        if other_node in orphan_index and edge.iou >= 0.10:
                            orphan_uf.union(idx, orphan_index[other_node])

        orphan_groups: Dict[int, Dict[str, List[int]]] = {}
        for idx, (m_name, cid) in enumerate(orphan_nodes):
            root = orphan_uf.find(idx)
            orphan_groups.setdefault(root, {}).setdefault(m_name, []).append(cid)

        for grp in orphan_groups.values():
            for m_name in grp:
                grp[m_name].sort()
            bbox, centroid = _region_bbox_and_centroid(grp)
            # Severity higher when isolated to fewer peers
            n_peers_present = len(grp)
            severity = float(1.0 if n_peers_present == 1 else max(0.85, 1.0 - 0.05 * n_peers_present))
            items.append(
                DisagreementItem(
                    region_id=0,
                    category="Model-Exclusive",
                    severity=min(1.0, severity),
                    best_iou=0.0,
                    bbox=bbox,
                    centroid_yx=centroid,
                    method_cell_ids=grp,
                )
            )

    # Sort descending by severity and assign 1-based region IDs
    items.sort(key=lambda it: (-it.severity, it.bbox[0], it.bbox[1]))
    for idx, item in enumerate(items, start=1):
        item.region_id = idx
        category_counts[item.category] += 1

    category_counts["Agreed"] = agreed_cells

    # Per-pixel disagreement heatmap: binary foreground vote entropy + split/merge/shift boost
    def _binary_vote_entropy(masks_by_m: Dict[str, np.ndarray], m_list: List[str]) -> np.ndarray:
        v = np.zeros((h, w), dtype=np.float32)
        for m_k in m_list:
            v += (masks_by_m[m_k] > 0).astype(np.float32)
        pr = v / float(len(m_list))
        ent = np.zeros((h, w), dtype=np.float32)
        part = (pr > 0.0) & (pr < 1.0)
        if np.any(part):
            pv = pr[part]
            ent[part] = -(pv * np.log2(pv) + (1.0 - pv) * np.log2(1.0 - pv))
        return ent

    if (
        compare_mode == "Both"
        and len(nuc_masks) == n_methods
        and len(cyto_masks) == n_methods
    ):
        heatmap = 0.5 * (
            _binary_vote_entropy(nuc_masks, methods)
            + _binary_vote_entropy(cyto_masks, methods)
        )
    else:
        heatmap = _binary_vote_entropy(masks, methods)

    for item in items:
        if item.category in ("Split", "Merge"):
            r0, c0, r1, c1 = item.bbox
            pr0, pc0 = max(0, r0 - 1), max(0, c0 - 1)
            pr1, pc1 = min(h, r1 + 1), min(w, c1 + 1)
            if pr1 <= pr0 or pc1 <= pc0:
                continue
            interior = np.zeros((pr1 - pr0, pc1 - pc0), dtype=bool)
            seam = np.zeros((pr1 - pr0, pc1 - pc0), dtype=bool)
            for m_name, cids in item.method_cell_ids.items():
                sub_mask = masks[m_name][pr0:pr1, pc0:pc1]
                sel = np.isin(sub_mask, cids)
                interior |= sel
                if len(cids) >= 2:
                    sub_sel = np.where(sel, sub_mask, 0)
                    seam |= find_boundaries(sub_sel, mode="inner")

            boost_val = float(max(0.75, item.severity))
            patch = heatmap[pr0:pr1, pc0:pc1]
            patch[interior] = np.maximum(patch[interior], boost_val)
            patch[seam] = 1.0
        elif item.category == "Boundary Shift":
            r0, c0, r1, c1 = item.bbox
            pr0, pc0 = max(0, r0 - 1), max(0, c0 - 1)
            pr1, pc1 = min(h, r1 + 1), min(w, c1 + 1)
            if pr1 <= pr0 or pc1 <= pc0:
                continue
            bound_votes = np.zeros((pr1 - pr0, pc1 - pc0), dtype=np.int32)
            n_active_m = 0
            for m_name, cids in item.method_cell_ids.items():
                if m_name not in masks or not cids:
                    continue
                n_active_m += 1
                sub_mask = masks[m_name][pr0:pr1, pc0:pc1]
                sel = (sub_mask == cids[0]) if len(cids) == 1 else np.isin(sub_mask, cids)
                if np.any(sel):
                    sub_sel = np.where(sel, sub_mask, 0)
                    bound_votes += find_boundaries(sub_sel, mode="inner").astype(np.int32)
            disputed_bounds = (bound_votes > 0) & (bound_votes < max(2, n_active_m))
            if compare_mode == "Both" and len(nuc_masks) >= 2:
                nuc_b_votes = np.zeros((pr1 - pr0, pc1 - pc0), dtype=np.int32)
                n_nuc_m = 0
                for m_name, cids in item.method_cell_ids.items():
                    if m_name not in nuc_masks or not cids:
                        continue
                    n_nuc_m += 1
                    sub_n = nuc_masks[m_name][pr0:pr1, pc0:pc1]
                    sel_n = (sub_n == cids[0]) if len(cids) == 1 else np.isin(sub_n, cids)
                    if np.any(sel_n):
                        sub_n_sel = np.where(sel_n, sub_n, 0)
                        nuc_b_votes += find_boundaries(sub_n_sel, mode="inner").astype(np.int32)
                disputed_bounds |= (nuc_b_votes > 0) & (nuc_b_votes < max(2, n_nuc_m))
            if not np.any(disputed_bounds):
                disputed_bounds = bound_votes > 0
            boost_val = float(max(0.65, item.severity))
            patch = heatmap[pr0:pr1, pc0:pc1]
            patch[disputed_bounds] = np.maximum(patch[disputed_bounds], boost_val)

    disagreement_heatmap = np.clip(heatmap, 0.0, 1.0).astype(np.float32)
    agreement_map = np.clip(1.0 - disagreement_heatmap, 0.0, 1.0).astype(np.float32)

    ref_idx = methods.index(ref_method)
    peer_ious = [iou_mat[ref_idx, j] for j in range(n_methods) if j != ref_idx]
    mean_iou = float(np.mean(peer_ious)) if peer_ious else 1.0

    return DisagreementReport(
        methods=methods,
        reference_method=ref_method,
        compare_mode=compare_mode,
        iou_threshold=float(iou_threshold),
        disagreement_heatmap=disagreement_heatmap,
        agreement_map=agreement_map,
        pairwise_dice=pairwise_dice,
        pairwise_iou=pairwise_iou,
        model_summary=model_summary,
        per_cell_iou=per_cell_iou,
        items=items,
        category_counts=category_counts,
        total_ref_cells=total_ref_cells,
        agreed_cells=agreed_cells,
        flagged_regions=len(items),
        mean_iou=mean_iou,
    )


def render_disagreement_contours_rgba(
    segmentation_results: Dict[str, Dict[str, Optional[np.ndarray]]],
    report: DisagreementReport,
    show_agreed: bool = False,
) -> np.ndarray:
    """Render color-coded inner cell boundaries by disagreement category."""
    h, w = report.disagreement_heatmap.shape
    rgba = np.zeros((h, w, 4), dtype=np.float32)
    masks = _extract_masks_for_mode(segmentation_results, report.compare_mode)

    if show_agreed and report.reference_method in masks:
        ref_mask = masks[report.reference_method]
        if ref_mask.size > 0 and np.any(ref_mask > 0):
            disputed_ref_ids = set()
            for item in report.items:
                disputed_ref_ids.update(item.method_cell_ids.get(report.reference_method, ()))

            agreed_ids = [
                int(cid)
                for cid in report.per_cell_iou
                if int(cid) > 0 and int(cid) not in disputed_ref_ids
            ]
            if agreed_ids:
                ref_bounds = find_boundaries(ref_mask, mode="inner")
                max_ref = int(ref_mask.max())
                if max_ref <= 1_000_000:
                    agreed_lookup = np.zeros(max_ref + 1, dtype=bool)
                    for cid in agreed_ids:
                        if cid <= max_ref:
                            agreed_lookup[cid] = True
                    agreed_pixels = ref_bounds & agreed_lookup[ref_mask]
                else:
                    agreed_pixels = ref_bounds & np.isin(ref_mask, agreed_ids)
                rgba[agreed_pixels] = _CATEGORY_COLORS_RGBA["Agreed"]

    # Draw lowest-severity items first so highest-severity contours sit on top
    for item in sorted(report.items, key=lambda it: it.severity):
        color = _CATEGORY_COLORS_RGBA.get(item.category)
        if color is None:
            continue
        r0, c0, r1, c1 = item.bbox
        pr0, pc0 = max(0, r0 - 1), max(0, c0 - 1)
        pr1, pc1 = min(h, r1 + 1), min(w, c1 + 1)
        if pr1 <= pr0 or pc1 <= pc0:
            continue

        patch_rgba = rgba[pr0:pr1, pc0:pc1]
        for m_name, cids in item.method_cell_ids.items():
            if m_name not in masks or not cids:
                continue
            sub = masks[m_name][pr0:pr1, pc0:pc1]
            sel = (sub == cids[0]) if len(cids) == 1 else np.isin(sub, cids)
            if not np.any(sel):
                continue
            sub_sel = np.where(sel, sub, 0)
            bounds = find_boundaries(sub_sel, mode="inner")
            patch_rgba[bounds] = color

    return rgba


def _is_valid_hex_color(value: Optional[str]) -> bool:
    """Return True if *value* is a valid #RGB or #RRGGBB hex color string."""
    if not isinstance(value, str):
        return False
    s = value.strip()
    if not s.startswith("#"):
        return False
    hex_digits = s[1:]
    if len(hex_digits) not in (3, 6):
        return False
    return all(ch in "0123456789abcdefABCDEF" for ch in hex_digits)


def _hex_to_rgb_float(hex_color: str) -> Tuple[float, float, float]:
    """Convert a #RGB or #RRGGBB hex string into normalized (r, g, b) floats in [0, 1]."""
    s = hex_color.strip().lstrip("#")
    if len(s) == 3:
        s = "".join(ch * 2 for ch in s)
    r = int(s[0:2], 16) / 255.0
    g = int(s[2:4], 16) / 255.0
    b = int(s[4:6], 16) / 255.0
    return (r, g, b)


def render_method_comparison_rgba(
    segmentation_results: Dict[str, Dict[str, Optional[np.ndarray]]],
    compare_mode: str = "Nuclear Masks",
    selected_methods: Optional[Sequence[str]] = None,
    method_colors: Optional[Dict[str, str]] = None,
    thickness: int = 2,
    fill_alpha: float = 0.0,
) -> Tuple[np.ndarray, Dict[str, str]]:
    """Render per-method color-coded hollow contours (and optional interior fill) into RGBA."""
    if selected_methods is not None:
        filtered_results = {
            m: segmentation_results[m]
            for m in selected_methods
            if m in segmentation_results
        }
    else:
        filtered_results = segmentation_results

    if not filtered_results:
        fallback_hw: Optional[Tuple[int, int]] = None
        for res in segmentation_results.values():
            if not isinstance(res, dict):
                continue
            for key in ("nuclear", "cytoplasm"):
                arr = res.get(key)
                if arr is not None and np.asarray(arr).ndim == 2:
                    fallback_hw = np.asarray(arr).shape[:2]
                    break
            if fallback_hw is not None:
                break
        if fallback_hw is None:
            raise ValueError(
                f"No valid segmentation masks found for compare_mode='{compare_mode}'."
            )
        return np.zeros((fallback_hw[0], fallback_hw[1], 4), dtype=np.float32), {}

    masks = _extract_masks_for_mode(filtered_results, compare_mode)
    h, w = next(iter(masks.values())).shape
    rgba = np.zeros((h, w, 4), dtype=np.float32)

    resolved_colors: Dict[str, str] = {}
    for idx, method_name in enumerate(masks.keys()):
        custom = method_colors.get(method_name) if method_colors else None
        if _is_valid_hex_color(custom):
            resolved_colors[method_name] = str(custom).strip()
        else:
            resolved_colors[method_name] = METHOD_QC_COLORS[idx % len(METHOD_QC_COLORS)]

    alpha_fill = float(np.clip(fill_alpha, 0.0, 1.0))
    if alpha_fill > 0.0:
        for method_name, mask in masks.items():
            fg = mask > 0
            if not np.any(fg):
                continue
            r, g, b = _hex_to_rgb_float(resolved_colors[method_name])
            src_rgb = np.array([r, g, b], dtype=np.float32)
            dst_rgb = rgba[fg, :3]
            dst_a = rgba[fg, 3:4]
            out_a = alpha_fill + dst_a * (1.0 - alpha_fill)
            out_rgb = (
                dst_rgb * dst_a * (1.0 - alpha_fill) + src_rgb * alpha_fill
            ) / np.maximum(out_a, 1e-6)
            rgba[fg, :3] = out_rgb
            rgba[fg, 3:4] = out_a

    thick = max(1, int(thickness))
    for method_name, mask in masks.items():
        if not np.any(mask > 0):
            continue
        bounds = find_boundaries(mask, mode="inner")
        if not np.any(bounds):
            continue
        if thick > 1:
            bounds = binary_dilation(bounds, iterations=thick - 1)
        r, g, b = _hex_to_rgb_float(resolved_colors[method_name])
        rgba[bounds, 0] = r
        rgba[bounds, 1] = g
        rgba[bounds, 2] = b
        rgba[bounds, 3] = 1.0

    return np.clip(rgba, 0.0, 1.0).astype(np.float32), resolved_colors


FALLBACK_PATCH_CHANNEL_COLORS: Tuple[str, ...] = (
    "#4DA6FF",
    "#00E676",
    "#FF4081",
    "#FFD740",
    "#00E5FF",
    "#FF6E40",
    "#E0E0E0",
)

_NAMED_RGB_FALLBACKS: Dict[str, Tuple[float, float, float]] = {
    "gray": (0.85, 0.87, 0.90),
    "grey": (0.85, 0.87, 0.90),
    "white": (0.94, 0.95, 0.97),
    "blue": (0.30, 0.65, 1.0),
    "cyan": (0.0, 0.90, 1.0),
    "green": (0.0, 0.90, 0.46),
    "red": (1.0, 0.25, 0.30),
    "magenta": (1.0, 0.25, 0.65),
    "yellow": (1.0, 0.84, 0.25),
    "orange": (1.0, 0.55, 0.15),
    "purple": (0.75, 0.35, 0.95),
}


def _color_spec_to_rgb(color_spec: Optional[str], default_hex: str) -> Tuple[float, float, float]:
    """Resolve a hex string or color name to normalized ``(r, g, b)`` floats."""
    if isinstance(color_spec, str):
        cleaned = color_spec.strip()
        if _is_valid_hex_color(cleaned):
            return _hex_to_rgb_float(cleaned)
        lowered = cleaned.lower()
        if lowered in _NAMED_RGB_FALLBACKS:
            return _NAMED_RGB_FALLBACKS[lowered]
        if cleaned:
            try:
                import matplotlib.colors as mcolors

                if mcolors.is_color_like(cleaned):
                    rgb = mcolors.to_rgb(cleaned)
                    return (float(rgb[0]), float(rgb[1]), float(rgb[2]))
            except Exception:
                pass
    return _hex_to_rgb_float(default_hex)


def compose_multichannel_patch_rgb(
    image: Any,
    patch_bbox: Tuple[int, int, int, int],
    channel_indices: Optional[Sequence[int]] = None,
    channel_colors: Optional[Dict[int, str]] = None,
    contrast_limits: Optional[Dict[int, Tuple[float, float]]] = None,
    local_autocontrast: bool = False,
) -> Optional[np.ndarray]:
    """Slice a lazy or dense multi-channel image crop and blend selected markers to RGB."""
    if image is None:
        return None

    pr0, pc0, pr1, pc1 = (int(v) for v in patch_bbox)
    if pr1 <= pr0 or pc1 <= pc0:
        return None
    patch_h = pr1 - pr0
    patch_w = pc1 - pc0

    ndim = getattr(image, "ndim", None)
    shape = getattr(image, "shape", None)
    if ndim is None or shape is None or ndim < 2:
        return None

    def _valid_global_limits(ch_idx: int) -> Optional[Tuple[float, float]]:
        if not contrast_limits or ch_idx not in contrast_limits:
            return None
        pair = contrast_limits[ch_idx]
        if not isinstance(pair, (tuple, list)) or len(pair) < 2:
            return None
        g_lo, g_hi = float(pair[0]), float(pair[1])
        if np.isfinite(g_lo) and np.isfinite(g_hi) and g_hi > g_lo:
            return g_lo, g_hi
        return None

    def _normalize_plane(arr_in: np.ndarray, ch_idx: int) -> np.ndarray:
        arr = np.asarray(arr_in, dtype=np.float32)
        if arr.size == 0:
            return np.zeros((patch_h, patch_w), dtype=np.float32)

        global_pair = _valid_global_limits(ch_idx)
        if not local_autocontrast and global_pair is not None:
            lo, hi = global_pair
        else:
            patch_lo = float(np.percentile(arr, 1.0))
            patch_hi = float(np.percentile(arr, 99.5))
            if patch_hi <= patch_lo:
                patch_hi = float(np.max(arr))
            if local_autocontrast and global_pair is not None:
                g_lo, g_hi = global_pair
                lo = max(patch_lo, g_lo)
                hi = max(patch_hi, g_lo + 0.25 * (g_hi - g_lo))
            else:
                lo, hi = patch_lo, patch_hi

        if hi > lo:
            return np.clip((arr - lo) / (hi - lo), 0.0, 1.0)
        return np.zeros_like(arr, dtype=np.float32)

    if ndim == 2:
        if channel_indices is not None and len(channel_indices) == 0:
            return np.zeros((patch_h, patch_w, 3), dtype=np.float32)
        crop = image[pr0:pr1, pc0:pc1]
        if hasattr(crop, "compute"):
            crop = crop.compute()
        norm = _normalize_plane(np.asarray(crop), 0)
        color_spec = channel_colors.get(0) if channel_colors else "#D8DCE6"
        r, g, b = _color_spec_to_rgb(color_spec, "#D8DCE6")
        rgb = norm[..., None] * np.array([r, g, b], dtype=np.float32)
        return np.clip(rgb, 0.0, 1.0).astype(np.float32)

    n_channels = int(shape[0])
    if channel_indices is None:
        chosen_indices = [0] if n_channels > 0 else []
    else:
        chosen_indices = [int(i) for i in channel_indices if 0 <= int(i) < n_channels]

    rgb = np.zeros((patch_h, patch_w, 3), dtype=np.float32)
    for ch_idx in chosen_indices:
        # Slice lazily on Dask arrays before calling .compute() so only this patch loads
        sub = image[ch_idx, pr0:pr1, pc0:pc1]
        if hasattr(sub, "compute"):
            sub = sub.compute()
        norm = _normalize_plane(np.asarray(sub), ch_idx)
        default_hex = FALLBACK_PATCH_CHANNEL_COLORS[ch_idx % len(FALLBACK_PATCH_CHANNEL_COLORS)]
        color_spec = channel_colors.get(ch_idx) if channel_colors else default_hex
        r, g, b = _color_spec_to_rgb(color_spec, default_hex)
        rgb += norm[..., None] * np.array([r, g, b], dtype=np.float32)

    return np.clip(rgb, 0.0, 1.0).astype(np.float32)
