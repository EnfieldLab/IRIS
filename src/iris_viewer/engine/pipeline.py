"""Pipeline Service for segmentation sequences.

- Runs nuclear, whole-cell, sequential cytoplasm, and dilation steps
- Executes asynchronously in worker threads or synchronously for batch and ROI
"""
from __future__ import annotations

import os
import sys

if sys.platform in ("darwin", "win32"):
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
    os.environ.setdefault("OMP_NUM_THREADS", "1")

import inspect
import threading
import time
from dataclasses import dataclass
from typing import Any, Callable, Dict, Iterator, List, Optional, Tuple

import numpy as np

from iris_common.logging import iris_log, log_error, log_warn
from iris_viewer.engine.segmentation import get_available_backends
from iris_viewer.engine.segmentation.base import (
    SegmentationBackend,
    compute_watershed_elevation,
    reconcile_nuclear_and_cytoplasm_masks,
    resolve_segmentation_device,
    tile_starts_1d,
)

METHOD_DEFAULT_NORM_PERCENTILES: Dict[str, Tuple[float, float]] = {
    "Cellpose": (1.0, 99.0),
    "StarDist": (1.0, 99.8),
    "InstanSeg": (0.1, 99.9),
    "CellSAM": (0.0, 99.9),
}


def resolve_device_safe(preferred: Optional[str] = None) -> str:
    """Resolve compute device via ``resolve_segmentation_device``."""
    return str(resolve_segmentation_device(preferred))


_DILATION_RULES = (
    "Cytoplasm (Dilate Remaining)",
    "Cytoplasm Expansion (Dilate / Watershed)",
)
_WSI_HALO_DILATION_THRESHOLD_PX = 16_000_000


class _ProgressEvent(dict):
    """Per-tile progress dictionary remaining safely indexable at ``[0]`` by tuple consumers."""

    def __getitem__(self, key: Any) -> Any:
        if key == 0 and 0 not in self:
            return self.get("type", "progress")
        return super().__getitem__(key)


@dataclass
class SegmentationStep:
    method_name: str
    params: dict
    rule: str = "Independent"


@dataclass
class SegmentationSequence:
    steps: List[SegmentationStep]
    auto_complete_cytoplasm: Optional[bool] = None
    fallback_dilation_radius: Optional[int] = None
    fallback_dilation_mode: Optional[str] = None
    fallback_membrane_channels: Optional[List[int]] = None
    require_nuclear_match: Optional[bool] = None


def _resolve_require_nuclear_match(
    sequence: SegmentationSequence,
    step_params: Optional[dict] = None,
) -> bool:
    """Resolve pipeline-level ``require_nuclear_match`` flag, defaulting to True."""
    if sequence.require_nuclear_match is not None:
        return bool(sequence.require_nuclear_match)
    if step_params and step_params.get("require_nuclear_match") is not None:
        return bool(step_params["require_nuclear_match"])
    for st in reversed(sequence.steps):
        p = st.params or {}
        if p.get("require_nuclear_match") is not None:
            return bool(p["require_nuclear_match"])
    return True


def _resolve_sequence_fallback(
    sequence: SegmentationSequence,
) -> Tuple[bool, int, str, Optional[List[int]]]:
    """Resolve sequence-level completion settings without magic sentinel overrides."""
    last_params = (sequence.steps[-1].params or {}) if sequence.steps else {}
    auto_complete = (
        bool(sequence.auto_complete_cytoplasm)
        if sequence.auto_complete_cytoplasm is not None
        else bool(last_params.get("auto_complete_cytoplasm", False))
    )
    raw_radius = (
        sequence.fallback_dilation_radius
        if sequence.fallback_dilation_radius is not None
        else last_params.get("fallback_dilation_radius", 5)
    )
    fb_radius = int(5 if raw_radius is None else raw_radius)
    raw_mode = (
        sequence.fallback_dilation_mode
        if sequence.fallback_dilation_mode is not None
        else last_params.get("fallback_dilation_mode", "distance")
    )
    fb_mode = str("distance" if raw_mode is None else raw_mode)
    fb_mem_cs = (
        sequence.fallback_membrane_channels
        if sequence.fallback_membrane_channels is not None
        else last_params.get("fallback_membrane_channels")
    )
    return auto_complete, fb_radius, fb_mode, fb_mem_cs


def _count_labels(mask: Optional[np.ndarray]) -> int:
    """Count distinct positive instance labels in *mask*."""
    if mask is None or getattr(mask, "size", 0) == 0:
        return 0
    if hasattr(mask, "compute") and hasattr(mask, "chunks"):
        import dask.array as da

        return int((da.unique(mask).compute() > 0).sum())
    arr = np.asarray(mask)
    if arr.dtype.kind in "iu":
        max_v = int(arr.max())
        if max_v <= 0:
            return 0
        min_v = int(arr.min())
        if min_v >= 0 and max_v <= 2_000_000:
            return int((np.bincount(arr.ravel())[1:] > 0).sum())
    return int((np.unique(arr) > 0).sum())


def _has_positive_labels(mask: Optional[np.ndarray]) -> bool:
    """Return True when *mask* contains at least one positive instance label."""
    if mask is None:
        return False
    if hasattr(mask, "compute") and hasattr(mask, "chunks"):
        return bool((mask > 0).any().compute())
    return bool(np.any(np.asarray(mask) > 0))


def _normalize_exclusion_mask(
    exclusion_mask: Optional[np.ndarray],
    expected_hw: Tuple[int, int],
) -> Optional[np.ndarray]:
    """Validate and convert *exclusion_mask* into a 2D boolean mask (or None if empty)."""
    if exclusion_mask is None:
        return None
    excl = np.asarray(exclusion_mask) > 0
    if excl.ndim != 2 or excl.shape != expected_hw:
        raise ValueError(
            f"exclusion_mask shape {excl.shape} does not match image shape {expected_hw}."
        )
    if not np.any(excl):
        return None
    return excl


def _extract_channel_2d(
    image: np.ndarray,
    ch_idx: int,
    exclusion_mask: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Materialize a single 2D channel plane from a NumPy or lazy Dask/Zarr array."""
    if image.ndim == 2:
        plane = image
    else:
        idx = max(0, min(int(ch_idx), int(image.shape[0]) - 1))
        plane = image[idx, :, :]
    if hasattr(plane, "compute"):
        plane = plane.compute()
    arr = np.asarray(plane)
    if exclusion_mask is not None:
        arr = np.array(arr, copy=True)
        arr[exclusion_mask] = 0
    return arr


def _scale_plane_for_max_proj(
    plane: np.ndarray,
    valid_mask: Optional[np.ndarray] = None,
    tissue_support: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Robust-scale one 2D membrane plane by [1.0, 99.5] percentiles into [0.0, 1.5]."""
    p = np.nan_to_num(
        np.asarray(plane, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0
    )
    if p.size == 0:
        return p
    mask: Optional[np.ndarray] = None
    if tissue_support is not None and tissue_support.shape == p.shape:
        fg = (p > 0) | tissue_support
        if valid_mask is not None and valid_mask.shape == p.shape:
            fg &= valid_mask
        if np.any(fg):
            mask = fg
    if mask is None and valid_mask is not None and valid_mask.shape == p.shape:
        mask = valid_mask
    vals = p[mask] if mask is not None else p.ravel()
    if vals.size == 0:
        return np.zeros_like(p, dtype=np.float32)
    lo_v, hi_v = np.percentile(vals, [1.0, 99.5])
    lo, hi = float(lo_v), float(hi_v)
    if hi <= lo:
        hi = float(np.max(vals))
    if hi <= lo:
        return np.zeros_like(p, dtype=np.float32)
    out = np.clip((p - np.float32(lo)) / np.float32(hi - lo), 0.0, 1.5).astype(
        np.float32, copy=False
    )
    if valid_mask is not None and valid_mask.shape == out.shape:
        out = np.where(valid_mask, out, np.float32(0.0))
    return out


def _extract_max_membrane_2d(
    image: np.ndarray,
    mem_cs: list,
    exclusion_mask: Optional[np.ndarray] = None,
) -> Optional[np.ndarray]:
    """Materialize and max-project selected membrane channels into a 2D array."""
    if not mem_cs or image.ndim < 3:
        return None
    valid_indices = [int(c) for c in mem_cs if 0 <= int(c) < int(image.shape[0])]
    if not valid_indices:
        return None
    planes = [
        np.nan_to_num(_extract_channel_2d(image, c, exclusion_mask=exclusion_mask), nan=0.0)
        for c in valid_indices
    ]
    if len(planes) == 1:
        return planes[0]
    valid_mask = (~exclusion_mask) if exclusion_mask is not None else None
    scaled = [_scale_plane_for_max_proj(p, valid_mask=valid_mask) for p in planes]
    return np.max(np.stack(scaled, axis=0), axis=0)


def _to_uint32_mask(mask: np.ndarray) -> np.ndarray:
    """Clamp negative values to 0 and upcast *mask* to a fresh uint32 array."""
    arr = np.asarray(mask)
    if np.issubdtype(arr.dtype, np.floating):
        arr = np.rint(np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0))
    if not np.issubdtype(arr.dtype, np.unsignedinteger) and np.any(arr < 0):
        arr = np.where(arr > 0, arr, 0)
    return arr.astype(np.uint32, copy=True)


def _merge_label_masks(
    base_mask: Optional[np.ndarray],
    new_mask: Optional[np.ndarray],
) -> Optional[np.ndarray]:
    """Merge a new label mask into an existing one in uint32 without overflow or collisions."""
    if new_mask is None:
        if base_mask is None:
            return None
        return base_mask if base_mask.dtype == np.uint32 else _to_uint32_mask(base_mask)
    new_u32 = _to_uint32_mask(new_mask)
    if base_mask is None:
        return new_u32
    base_u32 = _to_uint32_mask(base_mask)
    if base_u32.size == 0 or new_u32.size == 0:
        return base_u32
    max_label = int(base_u32.max())
    fill = (base_u32 == 0) & (new_u32 > 0)
    if np.any(fill):
        base_u32[fill] = (new_u32[fill].astype(np.int64) + max_label).astype(np.uint32)
    return base_u32


def _accepts_kwarg(fn: Callable[..., Any], key: str) -> bool:
    """Return True when callable *fn* accepts keyword argument *key* (not MagicMock)."""
    if getattr(fn, "_is_mock_object", False) or "Mock" in type(fn).__name__:
        return False
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return False
    if key in sig.parameters:
        return True
    return any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())


def _sample_plane_2d_for_norm(
    plane: Any,
    valid_mask: Optional[np.ndarray],
    expected_hw: Tuple[int, int],
    *,
    max_samples: int = 2_000_000,
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """Sample up to *max_samples* pixels from a 2D plane cleanly without OOM."""
    h, w = expected_hw
    total_px = h * w
    is_lazy = hasattr(plane, "compute")
    if is_lazy and 16_384 < total_px <= max_samples:
        eff_max = 4096 if total_px <= 262_144 else min(int(max_samples), 500_000)
    else:
        eff_max = int(max_samples)
    if total_px <= eff_max:
        p_arr = plane.compute() if is_lazy else plane
        arr = np.asarray(p_arr, dtype=np.float32)
        v_arr = valid_mask
    else:
        stride = max(2, int(np.ceil(np.sqrt(float(total_px) / float(eff_max)))))
        sub_p = plane[::stride, ::stride]
        p_arr = sub_p.compute() if hasattr(sub_p, "compute") else sub_p
        arr = np.asarray(p_arr, dtype=np.float32)
        v_arr = valid_mask[::stride, ::stride] if valid_mask is not None else None
    return arr, v_arr


def _plane_percentiles(
    arr: np.ndarray,
    v_arr: Optional[np.ndarray],
    p_low: float,
    p_high: float,
    tissue_support: Optional[np.ndarray] = None,
) -> Tuple[float, float]:
    """Compute ``(p_low, p_high)`` over finite tissue support ``(arr > 0) | tissue_support``."""
    support = np.isfinite(arr)
    if v_arr is not None and v_arr.shape == arr.shape:
        support &= v_arr
    fg = (
        (arr > 0) | tissue_support
        if (tissue_support is not None and tissue_support.shape == arr.shape)
        else (arr > 0)
    )
    pos = support & fg
    if np.any(pos):
        support = pos
    vals = arr[support]
    if vals.size == 0:
        return (0.0, 0.0)
    lo = float(np.percentile(vals, float(p_low)))
    hi = float(np.percentile(vals, float(p_high)))
    return (lo, max(lo, hi))


def _compute_plane_fg_limits(
    plane: Any,
    valid_mask: Optional[np.ndarray],
    expected_hw: Tuple[int, int],
    p_low: float = 1.0,
    p_high: float = 99.8,
    *,
    tissue_support: Optional[np.ndarray] = None,
) -> Tuple[float, float]:
    """Compute [p_low, p_high] over tissue support ``(nuc_plane > 0) | (channel > 0)``."""
    arr, v_arr = _sample_plane_2d_for_norm(plane, valid_mask, expected_hw)
    return _plane_percentiles(arr, v_arr, p_low, p_high, tissue_support=tissue_support)


def _compute_max_membrane_fg_limits(
    image: np.ndarray,
    mem_cs: List[int],
    valid_mask: Optional[np.ndarray],
    expected_hw: Tuple[int, int],
    p_low: float = 1.0,
    p_high: float = 99.8,
    *,
    tissue_support: Optional[np.ndarray] = None,
) -> Optional[Tuple[float, float]]:
    """Compute [p_low, p_high] over tissue support of max-projected membrane channels."""
    if not mem_cs or image.ndim < 3:
        return None
    n_c = int(image.shape[0])
    valid_indices = [int(c) for c in mem_cs if 0 <= int(c) < n_c]
    if not valid_indices:
        return None
    sampled_planes: List[np.ndarray] = []
    sampled_valid: Optional[np.ndarray] = None
    for idx in valid_indices:
        arr, v_arr = _sample_plane_2d_for_norm(image[idx, :, :], valid_mask, expected_hw)
        sampled_planes.append(np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0))
        sampled_valid = v_arr
    if len(sampled_planes) == 1:
        proj = sampled_planes[0]
    else:
        scaled = [
            _scale_plane_for_max_proj(
                p, valid_mask=sampled_valid, tissue_support=tissue_support
            )
            for p in sampled_planes
        ]
        proj = np.max(np.stack(scaled, axis=0), axis=0)
    return _plane_percentiles(
        proj, sampled_valid, p_low, p_high, tissue_support=tissue_support
    )


def _get_2d_plane_view(image: np.ndarray, ch_idx: int) -> Any:
    """Return a lazy 2D view of channel *ch_idx* without computing Dask/Zarr graphs."""
    if image.ndim == 2:
        return image
    idx = max(0, min(int(ch_idx), int(image.shape[0]) - 1))
    return image[idx, :, :]


def _precompute_sequence_norm_limits(
    sequence: SegmentationSequence,
    image: np.ndarray,
    excl: Optional[np.ndarray],
    *,
    wsi_tile_threshold_px: int = 4096 * 4096,
    force_slide_limits: bool = False,
) -> Dict[int, Dict[int, Tuple[float, float]]]:
    """Precompute frozen slide-level tissue-support foreground limits per step."""
    if image.ndim < 2 or min(int(image.shape[-2]), int(image.shape[-1])) <= 0:
        return {}
    hw = (int(image.shape[-2]), int(image.shape[-1]))
    wsi_active = (hw[0] * hw[1]) > int(wsi_tile_threshold_px)
    excl_bool = (np.asarray(excl) > 0) if excl is not None else None
    excl_active = excl_bool is not None and bool(np.any(excl_bool))
    valid_mask = (~excl_bool) if excl_active else None
    step_limits: Dict[int, Dict[int, Tuple[float, float]]] = {}
    channel_cache: Dict[Tuple[int, Optional[int], float, float], Tuple[float, float]] = {}
    support_cache: Dict[int, np.ndarray] = {}

    def _nuc_support(nuc_ch: int) -> np.ndarray:
        eff_nuc = 0 if image.ndim == 2 else max(0, min(int(nuc_ch), int(image.shape[0]) - 1))
        if eff_nuc not in support_cache:
            n_arr, _ = _sample_plane_2d_for_norm(
                _get_2d_plane_view(image, eff_nuc), None, hw
            )
            support_cache[eff_nuc] = np.isfinite(n_arr) & (n_arr > 0)
        return support_cache[eff_nuc]

    def _ch_lim(
        ch: int,
        p_low_val: float,
        p_high_val: float,
        ref_nuc_ch: Optional[int] = None,
    ) -> Tuple[float, float]:
        eff_ch = 0 if image.ndim == 2 else max(0, min(int(ch), int(image.shape[0]) - 1))
        eff_ref = (
            None
            if (ref_nuc_ch is None or image.ndim == 2)
            else max(0, min(int(ref_nuc_ch), int(image.shape[0]) - 1))
        )
        if eff_ref == eff_ch:
            eff_ref = None
        cache_key = (eff_ch, eff_ref, p_low_val, p_high_val)
        if cache_key not in channel_cache:
            t_sup = _nuc_support(eff_ref) if eff_ref is not None else None
            channel_cache[cache_key] = _compute_plane_fg_limits(
                _get_2d_plane_view(image, eff_ch),
                valid_mask,
                hw,
                p_low=p_low_val,
                p_high=p_high_val,
                tissue_support=t_sup,
            )
        return channel_cache[cache_key]

    for step_idx, step in enumerate(sequence.steps):
        if step.rule in _DILATION_RULES:
            continue
        params = step.params or {}
        if "norm_limits" in params and params["norm_limits"] is not None:
            continue
        pre_clip = bool(params.get("pre_normalize_clip", False))
        if not (force_slide_limits or wsi_active or excl_active or pre_clip):
            continue
        if params.get("normalise") is False:
            continue
        if not pre_clip:
            if step.method_name == "Cellpose" and params.get("cellpose_normalize") is False:
                continue
            if step.method_name == "CellSAM" and params.get("normalize") is False:
                continue
            if step.method_name == "StarDist" and params.get("normalize_input") is False:
                continue

        def_pmin, def_pmax = METHOD_DEFAULT_NORM_PERCENTILES.get(
            step.method_name, (1.0, 99.8)
        )
        if not pre_clip and step.method_name in ("Cellpose", "CellSAM"):
            p_low, p_high = float(def_pmin), float(def_pmax)
        else:
            raw_pmin = params.get("norm_pmin")
            raw_pmax = params.get("norm_pmax")
            p_low = float(def_pmin if raw_pmin is None else raw_pmin)
            p_high = float(def_pmax if raw_pmax is None else raw_pmax)
        nuc_c = int(params.get("nuclear_channel", 0))

        if step.rule == "Nuclear (Base)":
            step_limits[step_idx] = {0: _ch_lim(nuc_c, p_low, p_high)}
        elif step.rule == "Cytoplasm (Sequential)":
            mem_cs = list(params.get("membrane_channels", []) or [])
            if not mem_cs and params.get("membrane_channel") is not None:
                mem_cs = [int(params["membrane_channel"])]
            t_sup = _nuc_support(nuc_c) if (mem_cs and image.ndim >= 3) else None
            mem_lim = _compute_max_membrane_fg_limits(
                image,
                mem_cs,
                valid_mask,
                hw,
                p_low=p_low,
                p_high=p_high,
                tissue_support=t_sup,
            )
            lims: Dict[int, Tuple[float, float]] = {0: _ch_lim(nuc_c, p_low, p_high)}
            lims[1] = mem_lim if mem_lim is not None else (0.0, 0.0)
            step_limits[step_idx] = lims
        else:
            mem_cs = params.get("membrane_channels", []) or []
            t_sup = _nuc_support(nuc_c) if (mem_cs and image.ndim >= 3) else None
            mem_lim = (
                _compute_max_membrane_fg_limits(
                    image,
                    mem_cs,
                    valid_mask,
                    hw,
                    p_low=p_low,
                    p_high=p_high,
                    tissue_support=t_sup,
                )
                if mem_cs
                else None
            )
            if mem_lim is not None:
                step_limits[step_idx] = {0: _ch_lim(nuc_c, p_low, p_high), 1: mem_lim}
            elif image.ndim == 2:
                step_limits[step_idx] = {0: _ch_lim(nuc_c, p_low, p_high)}
            else:
                n_c = int(image.shape[0])
                eff_nuc = max(0, min(nuc_c, n_c - 1))
                if bool(params.get("use_all_channels", False)):
                    lims = {
                        c: _ch_lim(c, p_low, p_high, ref_nuc_ch=eff_nuc)
                        for c in range(n_c)
                    }
                else:
                    lims = {eff_nuc: _ch_lim(eff_nuc, p_low, p_high)}
                    mc_raw = params.get("membrane_channel")
                    if mc_raw is not None and 0 <= int(mc_raw) < n_c:
                        mc_idx = int(mc_raw)
                        lims[mc_idx] = _ch_lim(mc_idx, p_low, p_high, ref_nuc_ch=eff_nuc)
                    for ck in ("chan1_idx", "chan2_idx", "chan3_idx"):
                        cv = params.get(ck)
                        if cv is not None and 0 <= int(cv) < n_c:
                            c_idx = int(cv)
                            lims[c_idx] = _ch_lim(c_idx, p_low, p_high, ref_nuc_ch=eff_nuc)
                step_limits[step_idx] = lims
    return step_limits


def _prepare_nuclear_inputs(
    image: np.ndarray,
    params: dict,
    exclusion_mask: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, dict]:
    """Materialize only the selected nuclear channel into a (1, H, W) array."""
    kw = params.copy()
    kw.setdefault("diameter", None)
    nuc_c = int(kw.get("nuclear_channel", 0))
    kw.pop("membrane_channels", None)
    kw["membrane_channel"] = None
    if "target" in kw or str(kw.get("model_name", "")).strip() in (
        "fluorescence_nuclei_and_cells",
        "fluorescence_nuclei",
        "fluorescence_cells",
    ):
        kw["target"] = "nuclei"
    nuc_plane = _extract_channel_2d(image, nuc_c, exclusion_mask=exclusion_mask)
    kw["nuclear_channel"] = 0
    return nuc_plane[np.newaxis, ...], kw


def _prepare_independent_inputs(
    image: np.ndarray,
    params: dict,
    exclusion_mask: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, dict]:
    """Build input image and kwargs for an Independent segmentation step."""
    kw = params.copy()
    kw.setdefault("diameter", None)
    nuc_c = int(kw.get("nuclear_channel", 0))
    mem_cs = kw.pop("membrane_channels", None)
    if mem_cs and image.ndim >= 3:
        mem_img = _extract_max_membrane_2d(image, mem_cs, exclusion_mask=exclusion_mask)
        nuc_img = _extract_channel_2d(image, nuc_c, exclusion_mask=exclusion_mask)
        if mem_img is not None:
            seg_img = np.stack([nuc_img, mem_img], axis=0)
            kw["nuclear_channel"] = 0
            kw["membrane_channel"] = 1
        elif hasattr(image, "compute"):
            seg_img = nuc_img[np.newaxis, ...]
            kw["nuclear_channel"] = 0
            kw.setdefault("membrane_channel", None)
        else:
            if exclusion_mask is not None:
                seg_img = np.array(image, copy=True)
                seg_img[..., exclusion_mask] = 0
            else:
                seg_img = image
            kw.setdefault("membrane_channel", None)
    elif hasattr(image, "compute"):
        nuc_img = _extract_channel_2d(image, nuc_c, exclusion_mask=exclusion_mask)
        seg_img = nuc_img[np.newaxis, ...]
        kw["nuclear_channel"] = 0
        kw.setdefault("membrane_channel", None)
    else:
        if exclusion_mask is not None:
            seg_img = np.array(image, copy=True)
            seg_img[..., exclusion_mask] = 0
        else:
            seg_img = image
        kw.setdefault("membrane_channel", None)
    return seg_img, kw


def _prepare_sequential_cytoplasm_inputs(
    image: np.ndarray,
    params: dict,
    exclusion_mask: Optional[np.ndarray] = None,
) -> Tuple[Optional[np.ndarray], dict]:
    """Build 2-channel [nuclear, max-projected membrane] image for sequential cytoplasm."""
    kw = params.copy()
    kw.setdefault("diameter", None)
    nuc_c = int(kw.get("nuclear_channel", 0))
    mem_cs = list(kw.pop("membrane_channels", None) or [])
    if not mem_cs and kw.get("membrane_channel") is not None:
        mem_cs = [int(kw["membrane_channel"])]
    mem_img = _extract_max_membrane_2d(image, mem_cs, exclusion_mask=exclusion_mask)
    if mem_img is None:
        return None, kw
    nuc_plane = _extract_channel_2d(image, nuc_c, exclusion_mask=exclusion_mask)
    synth_img = np.stack([nuc_plane, mem_img], axis=0)
    kw["nuclear_channel"] = 0
    kw["membrane_channel"] = 1
    kw["skip_nuclear"] = True
    return synth_img, kw


def _clamp_roi_bbox(
    roi_bbox: Tuple[int, int, int, int],
    image_hw: Tuple[int, int],
) -> Tuple[int, int, int, int]:
    """Normalize and clamp (y0, x0, y1, x1) bounding box within image height/width."""
    h, w = int(image_hw[0]), int(image_hw[1])
    y0, x0, y1, x1 = (int(roi_bbox[0]), int(roi_bbox[1]), int(roi_bbox[2]), int(roi_bbox[3]))
    if y0 > y1:
        y0, y1 = y1, y0
    if x0 > x1:
        x0, x1 = x1, x0
    y0 = max(0, min(y0, h))
    y1 = max(0, min(y1, h))
    x0 = max(0, min(x0, w))
    x1 = max(0, min(x1, w))
    return (y0, x0, y1, x1)


def _dilate_window_geodesic(
    unseg_crop: np.ndarray,
    pre_claimed_crop: np.ndarray,
    other_nuc_crop: np.ndarray,
    radius_px: int,
    mode_norm: str,
    mem_crop: Optional[np.ndarray],
    out_dtype: np.dtype,
) -> np.ndarray:
    """Run obstacle-bounded geodesic or membrane-guided watershed on one padded crop."""
    from scipy.ndimage import distance_transform_edt
    from skimage.segmentation import watershed

    unseg_pos = unseg_crop > 0
    domain = ((~pre_claimed_crop) & (~other_nuc_crop)) | unseg_pos
    dists = distance_transform_edt(~unseg_pos)
    support = domain & (dists <= radius_px)

    if mode_norm == "watershed" and mem_crop is not None:
        elevation = compute_watershed_elevation(mem_crop, unseg_crop, support)
        if elevation is not None:
            return watershed(elevation, markers=unseg_crop, mask=support).astype(
                out_dtype, copy=False
            )

    return watershed(dists, markers=unseg_crop, mask=support).astype(out_dtype, copy=False)


def _dilate_remaining_cytoplasm(
    global_nuc: np.ndarray,
    global_cyto: Optional[np.ndarray],
    radius: int,
    mode: str = "distance",
    membrane_image: Optional[np.ndarray] = None,
    *,
    membrane_extractor: Optional[Callable[[int, int, int, int], Optional[np.ndarray]]] = None,
    return_step_mask: bool = True,
) -> Tuple[Optional[np.ndarray], np.ndarray]:
    """Dilate unmatched nuclear labels up to *radius* px without tunneling across obstacles."""
    out_dtype = global_nuc.dtype if np.issubdtype(global_nuc.dtype, np.integer) else np.uint32
    if global_cyto is None:
        global_cyto = np.zeros(global_nuc.shape, dtype=out_dtype)
    else:
        out_dtype = global_cyto.dtype
    nuc_pos = global_nuc > 0
    if not np.any(nuc_pos):
        return None, global_cyto

    matched_lut: Optional[np.ndarray] = None
    matched_ids = np.unique(global_cyto[global_cyto > 0])
    matched_ids = matched_ids[matched_ids > 0]
    if matched_ids.size > 0:
        max_id = max(int(global_nuc.max()), int(matched_ids[-1]))
        if max_id <= 1_000_000:
            matched_lut = np.zeros(max_id + 1, dtype=bool)
            matched_lut[matched_ids] = True
            unseg_mask = nuc_pos & (~matched_lut[global_nuc])
        else:
            unseg_mask = nuc_pos & np.isin(global_nuc, matched_ids, invert=True)
    else:
        unseg_mask = nuc_pos
    if not np.any(unseg_mask):
        return None, global_cyto

    mode_norm = (mode or "distance").strip().lower()
    radius_px = max(0, int(radius))
    if radius_px == 0:
        new_cyto = np.where(unseg_mask, global_nuc, 0).astype(out_dtype) if return_step_mask else None
        write_zero = unseg_mask & (global_cyto == 0)
        global_cyto[write_zero] = global_nuc[write_zero].astype(out_dtype, copy=False)
        return new_cyto, global_cyto

    h, w = int(global_nuc.shape[0]), int(global_nuc.shape[1])
    mem_arr = (
        np.asarray(membrane_image)
        if (membrane_image is not None and np.asarray(membrane_image).shape == (h, w))
        else None
    )
    halo = 2 * radius_px + 4

    def _pre_claimed_in_box(g_cyto_box: np.ndarray) -> np.ndarray:
        if matched_ids.size == 0:
            return np.zeros(g_cyto_box.shape, dtype=bool)
        if matched_lut is not None:
            in_bounds = g_cyto_box < matched_lut.size
            out = np.zeros(g_cyto_box.shape, dtype=bool)
            out[in_bounds] = matched_lut[g_cyto_box[in_bounds]]
            return out
        return np.isin(g_cyto_box, matched_ids)

    def _mem_in_box(wy0: int, wx0: int, wy1: int, wx1: int) -> Optional[np.ndarray]:
        if mode_norm != "watershed":
            return None
        if mem_arr is not None:
            return mem_arr[wy0:wy1, wx0:wx1]
        return membrane_extractor(wy0, wx0, wy1, wx1) if membrane_extractor is not None else None

    if (h * w) <= _WSI_HALO_DILATION_THRESHOLD_PX:
        r_idx = np.flatnonzero(np.any(unseg_mask, axis=1))
        c_idx = np.flatnonzero(np.any(unseg_mask, axis=0))
        pad = radius_px + 4
        wy0, wy1 = max(0, int(r_idx[0]) - pad), min(h, int(r_idx[-1]) + 1 + pad)
        wx0, wx1 = max(0, int(c_idx[0]) - pad), min(w, int(c_idx[-1]) + 1 + pad)
        windows = [(wy0, wy1, wx0, wx1, wy0, wy1, wx0, wx1)]
    else:
        cs = 2048
        windows = [
            (
                cy0, min(h, cy0 + cs), cx0, min(w, cx0 + cs),
                max(0, cy0 - halo), min(h, min(h, cy0 + cs) + halo),
                max(0, cx0 - halo), min(w, min(w, cx0 + cs) + halo),
            )
            for cy0 in range(0, h, cs)
            for cx0 in range(0, w, cs)
        ]

    new_cyto = np.zeros((h, w), dtype=out_dtype) if return_step_mask else None
    for cy0, cy1, cx0, cx1, wy0, wy1, wx0, wx1 in windows:
        unseg_bool_win = unseg_mask[wy0:wy1, wx0:wx1]
        if not np.any(unseg_bool_win):
            continue
        nuc_win = global_nuc[wy0:wy1, wx0:wx1]
        unseg_win = np.where(unseg_bool_win, nuc_win, 0)
        other_nuc_win = (nuc_win > 0) & (~unseg_bool_win)
        pre_claimed_win = _pre_claimed_in_box(global_cyto[wy0:wy1, wx0:wx1])
        ws_win = _dilate_window_geodesic(
            unseg_win, pre_claimed_win, other_nuc_win, radius_px,
            mode_norm, _mem_in_box(wy0, wx0, wy1, wx1), out_dtype,
        )
        sy0, sy1, sx0, sx1 = cy0 - wy0, cy1 - wy0, cx0 - wx0, cx1 - wx0
        ws_core = ws_win[sy0:sy1, sx0:sx1]
        pre_core = pre_claimed_win[sy0:sy1, sx0:sx1]
        other_core = other_nuc_win[sy0:sy1, sx0:sx1]
        unseg_core = unseg_bool_win[sy0:sy1, sx0:sx1]
        nuc_core = nuc_win[sy0:sy1, sx0:sx1]
        g_core = global_cyto[cy0:cy1, cx0:cx1]
        write_core = ((~pre_core) & (ws_core > 0) & (~other_core)) | unseg_core
        if np.any(write_core):
            g_core[write_core] = np.where(
                unseg_core[write_core], nuc_core[write_core].astype(out_dtype, copy=False), ws_core[write_core]
            )
        if new_cyto is not None:
            new_cyto[cy0:cy1, cx0:cx1] = ws_core
    return new_cyto, global_cyto


def _assign_sequential_cytoplasm(
    global_nuc: np.ndarray,
    global_cyto: Optional[np.ndarray],
    new_cyto: Optional[np.ndarray],
    membrane_image: Optional[np.ndarray] = None,
) -> Tuple[Optional[np.ndarray], np.ndarray]:
    """Reconcile sequential cytoplasm strictly in unclaimed space and gate nuclear fallbacks."""
    if global_cyto is None:
        out_dtype = (
            global_nuc.dtype if np.issubdtype(global_nuc.dtype, np.integer) else np.uint32
        )
        global_cyto = np.zeros(global_nuc.shape, dtype=out_dtype)
    if new_cyto is None:
        return None, global_cyto

    avail_mask = global_cyto == 0
    if not np.any(avail_mask):
        return np.zeros_like(global_cyto), global_cyto

    avail_cyto = np.where(avail_mask, new_cyto, 0)
    unclaimed_nuc = np.where(avail_mask, global_nuc, 0)

    claimed_ids = np.unique(global_cyto[~avail_mask])
    claimed_ids = claimed_ids[claimed_ids > 0]
    if claimed_ids.size > 0 and np.any(unclaimed_nuc > 0):
        max_id = max(int(unclaimed_nuc.max()), int(claimed_ids[-1]))
        if max_id <= 1_000_000:
            unclaimed_lut = np.ones(max_id + 1, dtype=bool)
            unclaimed_lut[0] = False
            unclaimed_lut[claimed_ids] = False
            unclaimed_nuc = np.where(unclaimed_lut[unclaimed_nuc], unclaimed_nuc, 0)
        else:
            unclaimed_nuc = np.where(np.isin(unclaimed_nuc, claimed_ids), 0, unclaimed_nuc)

    _, reconciled = reconcile_nuclear_and_cytoplasm_masks(unclaimed_nuc, avail_cyto)
    if reconciled is None or int(reconciled.max()) == 0:
        return np.zeros_like(global_cyto), global_cyto

    step_cyto = reconciled.copy()
    step_cyto[~avail_mask] = 0
    other_nuc = (global_nuc > 0) & (global_nuc != step_cyto)
    step_cyto[other_nuc] = 0

    matched_ids = np.unique(step_cyto[step_cyto > 0])
    if matched_ids.size == 0:
        return np.zeros_like(global_cyto), global_cyto

    from scipy.ndimage import find_objects
    from scipy.ndimage import label as cc_label

    max_m = max(int(unclaimed_nuc.max()), int(matched_ids[-1]))
    if max_m <= 1_000_000:
        m_lut = np.zeros(max_m + 1, dtype=bool)
        m_lut[matched_ids] = True
        own_nuc = (unclaimed_nuc > 0) & avail_mask & m_lut[unclaimed_nuc]
        step_cyto[own_nuc] = unclaimed_nuc[own_nuc]
        id_to_k = np.zeros(max_m + 1, dtype=np.int32)
        id_to_k[matched_ids] = np.arange(1, matched_ids.size + 1, dtype=np.int32)
        comp_step = id_to_k[step_cyto]
    else:
        own_nuc = avail_mask & np.isin(unclaimed_nuc, matched_ids)
        step_cyto[own_nuc] = unclaimed_nuc[own_nuc]
        comp_step = np.zeros(step_cyto.shape, dtype=np.int32)
        pos_s = step_cyto > 0
        comp_step[pos_s] = (
            np.searchsorted(matched_ids, step_cyto[pos_s]).astype(np.int32) + 1
        )

    mem_f: Optional[np.ndarray] = None
    min_signal = 0.0
    if membrane_image is not None:
        mem_arr = np.asarray(membrane_image)
        if mem_arr.shape == global_nuc.shape and mem_arr.size > 0:
            mem_f = np.nan_to_num(
                mem_arr.astype(np.float32, copy=False),
                nan=0.0,
                posinf=0.0,
                neginf=0.0,
            )
            mem_ptp = float(np.ptp(mem_f))
            if mem_ptp > 0.0:
                p60 = float(np.percentile(mem_f, 60.0))
                bg_pool = mem_f[mem_f <= p60]
                if bg_pool.size == 0:
                    bg_pool = mem_f.ravel()
                bg_med = float(np.median(bg_pool))
                bg_mad = float(np.median(np.abs(bg_pool - bg_med))) * 1.4826
                min_signal = bg_med + max(2.0 * bg_mad, 1e-4 * mem_ptp)
            else:
                min_signal = float(mem_f.flat[0]) + 1.0

    struct8 = np.ones((3, 3), dtype=np.int32)
    for k, slc in enumerate(find_objects(comp_step), start=1):
        if slc is None:
            continue
        cid = matched_ids[k - 1]
        sub_cyto = step_cyto[slc] == cid
        cc, n_cc = cc_label(sub_cyto, structure=struct8)
        if n_cc > 1:
            seed_cc = np.unique(cc[sub_cyto & (unclaimed_nuc[slc] == cid)])
            seed_cc = seed_cc[seed_cc > 0]
            if seed_cc.size == 0:
                step_cyto[slc][sub_cyto] = 0
            else:
                drop = sub_cyto & (~np.isin(cc, seed_cc))
                step_cyto[slc][drop] = 0
        if mem_f is not None:
            c_mask = step_cyto[slc] == cid
            if np.any(c_mask):
                n_mask = unclaimed_nuc[slc] == cid
                nuc_area = int(np.count_nonzero(n_mask))
                ring_mask = c_mask & (~n_mask)
                ring_area = int(np.count_nonzero(ring_mask))
                min_ring_area = max(8, int(np.floor(0.25 * nuc_area)))
                if (
                    ring_area < min_ring_area
                    or float(np.percentile(mem_f[slc][ring_mask], 75.0)) < min_signal
                ):
                    step_cyto[slc][c_mask] = 0

    write_mask = step_cyto > 0
    global_cyto[write_mask] = step_cyto[write_mask]
    return step_cyto.astype(global_cyto.dtype, copy=False), global_cyto


def _generate_wsi_tiles(
    h: int,
    w: int,
    tile_size: int = 2048,
    tile_overlap: int = 128,
) -> List[Tuple[int, int, int, int]]:
    """Return overlapping ``(ty0, tx0, ty1, tx1)`` tile boxes covering ``(h, w)``."""
    ts = max(32, int(tile_size))
    ov = max(0, min(int(tile_overlap), ts // 2))
    ys = tile_starts_1d(h, ts, ov)
    xs = tile_starts_1d(w, ts, ov)
    tiles: List[Tuple[int, int, int, int]] = []
    for y0 in ys:
        y1 = min(h, y0 + ts)
        for x0 in xs:
            x1 = min(w, x0 + ts)
            tiles.append((y0, x0, y1, x1))
    return tiles


def _stitch_tile_into_canvas(
    global_nuc: np.ndarray,
    global_cyto: Optional[np.ndarray],
    tile_nuc: Optional[np.ndarray],
    tile_cyto: Optional[np.ndarray],
    tile_box: Tuple[int, int, int, int],
    image_hw: Tuple[int, int],
    tile_overlap: int,
    global_areas: Dict[int, int],
    next_global_id: int,
    *,
    seam_iou_threshold: float = 0.40,
) -> Tuple[Optional[np.ndarray], int]:
    """Deduplicate seam overlaps (IoU >= 0.40) and stitch tile labels into uint32 canvas."""
    ty0, tx0, ty1, tx1 = tile_box
    h, w = image_hw
    th, tw = ty1 - ty0, tx1 - tx0
    has_tnuc = _has_positive_labels(tile_nuc)
    has_tcyto = _has_positive_labels(tile_cyto)
    if not has_tnuc and not has_tcyto:
        return global_cyto, next_global_id

    if has_tcyto and global_cyto is None:
        global_cyto = np.zeros((h, w), dtype=np.uint32)

    tnuc_u32 = (
        np.asarray(tile_nuc, dtype=np.uint32)
        if tile_nuc is not None
        else np.zeros((th, tw), dtype=np.uint32)
    )
    tcyto_u32 = (
        np.asarray(tile_cyto, dtype=np.uint32)
        if tile_cyto is not None
        else None
    )

    primary_tile = tnuc_u32 if has_tnuc else np.asarray(tcyto_u32, dtype=np.uint32)
    canvas_view = global_nuc[ty0:ty1, tx0:tx1] if has_tnuc else global_cyto[ty0:ty1, tx0:tx1]
    assert canvas_view is not None

    pos = primary_tile > 0
    if not np.any(pos):
        return global_cyto, next_global_id

    y_nz, x_nz = np.nonzero(pos)
    lbl_nz = np.asarray(primary_tile[y_nz, x_nz], dtype=np.int64)
    uniq_tids, inv = np.unique(lbl_nz, return_inverse=True)
    n_uniq = int(uniq_tids.size)
    t_areas = np.bincount(inv, minlength=n_uniq)
    sum_y = np.bincount(inv, weights=y_nz.astype(np.float64), minlength=n_uniq)
    sum_x = np.bincount(inv, weights=x_nz.astype(np.float64), minlength=n_uniq)
    min_y = np.full(n_uniq, th, dtype=np.int64)
    max_y = np.full(n_uniq, -1, dtype=np.int64)
    min_x = np.full(n_uniq, tw, dtype=np.int64)
    max_x = np.full(n_uniq, -1, dtype=np.int64)
    np.minimum.at(min_y, inv, y_nz)
    np.maximum.at(max_y, inv, y_nz)
    np.minimum.at(min_x, inv, x_nz)
    np.maximum.at(max_x, inv, x_nz)

    ov_by_tid: Dict[int, List[Tuple[int, int]]] = {}
    both = pos & (canvas_view > 0)
    if np.any(both):
        t_ov = np.asarray(primary_tile[both], dtype=np.int64)
        g_ov = np.asarray(canvas_view[both], dtype=np.int64)
        u_gids, g_inv = np.unique(g_ov, return_inverse=True)
        t_inv = np.searchsorted(uniq_tids, t_ov)
        stride = int(u_gids.size) + 1
        pair_codes = t_inv * stride + g_inv
        u_codes, pair_cnts = np.unique(pair_codes, return_counts=True)
        for code, cnt in zip(u_codes.tolist(), pair_cnts.tolist()):
            ti = code // stride
            gi = code % stride
            tid_val = int(uniq_tids[ti])
            gid_val = int(u_gids[gi])
            ov_by_tid.setdefault(tid_val, []).append((gid_val, int(cnt)))

    half_ov = max(1, int(tile_overlap) // 2)
    accepted_tids: List[int] = []
    tid_to_new_gid: Dict[int, int] = {}
    dup_tid_to_gid: Dict[int, int] = {}

    for k in range(n_uniq):
        tid_val = int(uniq_tids[k])
        area_t = int(t_areas[k])
        if area_t <= 0:
            continue

        best_dup_gid: Optional[int] = None
        best_dup_iou = 0.0
        for gid_val, inter_px in ov_by_tid.get(tid_val, ()):
            area_g = int(global_areas.get(gid_val, inter_px))
            union_px = area_t + area_g - inter_px
            iou = float(inter_px) / float(max(1, union_px))
            if iou >= seam_iou_threshold and iou > best_dup_iou:
                best_dup_iou = iou
                best_dup_gid = gid_val
        if best_dup_gid is not None:
            dup_tid_to_gid[tid_val] = best_dup_gid
            continue

        cy = float(sum_y[k] / area_t)
        cx = float(sum_x[k] / area_t)

        if ty0 > 0 and min_y[k] == 0 and cy < float(half_ov):
            continue
        if tx0 > 0 and min_x[k] == 0 and cx < float(half_ov):
            continue
        if ty1 < h and (max_y[k] + 1) >= th and cy >= float(th - half_ov):
            continue
        if tx1 < w and (max_x[k] + 1) >= tw and cx >= float(tw - half_ov):
            continue

        new_gid = next_global_id
        next_global_id += 1
        accepted_tids.append(tid_val)
        tid_to_new_gid[tid_val] = new_gid
        global_areas[new_gid] = area_t

    has_cyto_backfill = bool(dup_tid_to_gid and global_cyto is not None and tcyto_u32 is not None)
    if not accepted_tids and not has_cyto_backfill:
        return global_cyto, next_global_id

    def _map_tile_mask_with_dict(src_u32: np.ndarray, id_map: Dict[int, int]) -> np.ndarray:
        mapped = np.zeros((th, tw), dtype=np.uint32)
        if not id_map:
            return mapped
        src_pos = src_u32 > 0
        if not np.any(src_pos):
            return mapped
        sorted_tids = sorted(id_map.keys())
        key_arr = np.asarray(sorted_tids, dtype=np.int64)
        val_arr = np.asarray([id_map[t] for t in sorted_tids], dtype=np.uint32)
        vals = np.asarray(src_u32[src_pos], dtype=np.int64)
        idx = np.searchsorted(key_arr, vals)
        clipped = np.minimum(idx, key_arr.size - 1)
        valid = (idx < key_arr.size) & (key_arr[clipped] == vals)
        out_vals = np.zeros(vals.size, dtype=np.uint32)
        out_vals[valid] = val_arr[idx[valid]]
        mapped[src_pos] = out_vals
        return mapped

    nuc_canvas_view = global_nuc[ty0:ty1, tx0:tx1]
    written_new_tid_to_gid: Dict[int, int] = {}
    if accepted_tids:
        if has_tnuc:
            mapped_nuc = _map_tile_mask_with_dict(tnuc_u32, tid_to_new_gid)
            write_nuc = (mapped_nuc > 0) & (nuc_canvas_view == 0)
            if global_cyto is not None:
                cyto_canvas_view = global_cyto[ty0:ty1, tx0:tx1]
                write_nuc &= (cyto_canvas_view == 0) | (cyto_canvas_view == mapped_nuc)
            if np.any(write_nuc):
                nuc_canvas_view[write_nuc] = mapped_nuc[write_nuc]
                written_gids = set(np.unique(mapped_nuc[write_nuc]).tolist())
                written_new_tid_to_gid = {
                    tid: gid for tid, gid in tid_to_new_gid.items() if gid in written_gids
                }
            for tid, gid in tid_to_new_gid.items():
                if tid not in written_new_tid_to_gid:
                    global_areas.pop(gid, None)
        else:
            written_new_tid_to_gid = dict(tid_to_new_gid)

    if global_cyto is not None and tcyto_u32 is not None:
        valid_dup_map = (
            {tid: gid for tid, gid in dup_tid_to_gid.items() if gid in global_areas}
            if has_tnuc
            else dict(dup_tid_to_gid)
        )
        cyto_id_map = {**valid_dup_map, **written_new_tid_to_gid}
        if cyto_id_map:
            mapped_cyto = _map_tile_mask_with_dict(tcyto_u32, cyto_id_map)
            cyto_canvas_view = global_cyto[ty0:ty1, tx0:tx1]
            write_cyto = (mapped_cyto > 0) & (cyto_canvas_view == 0) & (
                (nuc_canvas_view == 0) | (nuc_canvas_view == mapped_cyto)
            )
            cyto_canvas_view[write_cyto] = mapped_cyto[write_cyto]

    return global_cyto, next_global_id


def _make_membrane_box_extractor(
    image: np.ndarray,
    mem_cs: Optional[List[int]],
    excl: Optional[np.ndarray],
) -> Tuple[Optional[np.ndarray], Optional[Callable[[int, int, int, int], Optional[np.ndarray]]]]:
    """Return eager 2D membrane plane for FOVs or lazy box extractor for WSIs."""
    if not mem_cs or image.ndim < 3:
        return None, None
    h, w = int(image.shape[-2]), int(image.shape[-1])
    if (h * w) <= _WSI_HALO_DILATION_THRESHOLD_PX:
        return _extract_max_membrane_2d(image, mem_cs, exclusion_mask=excl), None

    def _extract_box(y0: int, x0: int, y1: int, x1: int) -> Optional[np.ndarray]:
        sub_img = image[:, y0:y1, x0:x1]
        sub_excl = excl[y0:y1, x0:x1] if excl is not None else None
        if sub_excl is not None and not np.any(sub_excl):
            sub_excl = None
        return _extract_max_membrane_2d(sub_img, mem_cs, exclusion_mask=sub_excl)

    return None, _extract_box


def _execute_single_step(
    step_idx: int,
    n_steps: int,
    step: SegmentationStep,
    image: np.ndarray,
    excl: Optional[np.ndarray],
    nuc_mask: Optional[np.ndarray],
    cyto_mask: Optional[np.ndarray],
    backends: Dict[str, Any],
    call_segment: Callable[[Any, np.ndarray, dict, int], dict],
    *,
    group_name: str,
    tag: str,
    verbose: bool,
    warned_steps: Optional[set[int]] = None,
    return_dilation_step_mask: bool = True,
    require_nuclear_match: bool = True,
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], Optional[dict], Optional[str]]:
    """Execute one segmentation or dilation step on *image* (full FOV or single WSI tile)."""
    params = step.params or {}

    if step.rule == "Independent":
        backend = backends.get(step.method_name)
        if not backend:
            return nuc_mask, cyto_mask, None, f"Backend {step.method_name} not available"
        if verbose:
            iris_log(
                "IRIS-Viewer",
                "Segmentation",
                f"{tag}[{group_name}] Step {step_idx + 1}/{n_steps}: "
                f"'Independent' ({step.method_name}, Nuc:{params.get('nuclear_channel', 0)}, "
                f"Mem:{params.get('membrane_channels', [])})...",
            )
        seg_img, kw = _prepare_independent_inputs(image, params, exclusion_mask=excl)
        eff_req_match = (
            bool(params["require_nuclear_match"])
            if params.get("require_nuclear_match") is not None
            else bool(require_nuclear_match)
        )
        kw["require_nuclear_match"] = eff_req_match
        res_step = dict(call_segment(backend, seg_img, kw, step_idx))
        is_cells_only = (
            bool(params.get("skip_nuclear", False))
            or str(params.get("target", "")).strip() == "cells"
            or str(params.get("model_name", "")).strip() == "fluorescence_cells"
        )
        had_prior = (nuc_mask is not None) or (cyto_mask is not None)
        if eff_req_match and not is_cells_only:
            if (
                not isinstance(backend, SegmentationBackend)
                and res_step.get("nuclear") is not None
                and res_step.get("cytoplasm") is not None
            ):
                rnuc, rcyto = reconcile_nuclear_and_cytoplasm_masks(
                    res_step["nuclear"], res_step["cytoplasm"]
                )
                res_step["nuclear"] = rnuc
                res_step["cytoplasm"] = rcyto
        nuc_mask = _merge_label_masks(nuc_mask, res_step.get("nuclear"))
        cyto_mask = _merge_label_masks(cyto_mask, res_step.get("cytoplasm"))
        if (
            eff_req_match
            and had_prior
            and not is_cells_only
            and nuc_mask is not None
            and cyto_mask is not None
        ):
            nuc_mask, cyto_mask = reconcile_nuclear_and_cytoplasm_masks(nuc_mask, cyto_mask)
        return nuc_mask, cyto_mask, res_step, None

    if step.rule == "Nuclear (Base)":
        backend = backends.get(step.method_name)
        if not backend:
            return nuc_mask, cyto_mask, None, f"Backend {step.method_name} not available"
        if verbose:
            iris_log(
                "IRIS-Viewer",
                "Segmentation",
                f"{tag}[{group_name}] Step {step_idx + 1}/{n_steps}: "
                f"'Nuclear (Base)' ({step.method_name}, Nuc:{params.get('nuclear_channel', 0)})...",
            )
        seg_img, kw = _prepare_nuclear_inputs(image, params, exclusion_mask=excl)
        res_step = dict(call_segment(backend, seg_img, kw, step_idx))
        nuc_mask = _merge_label_masks(nuc_mask, res_step.get("nuclear"))
        res_step["cytoplasm"] = None
        return nuc_mask, cyto_mask, res_step, None

    if step.rule == "Cytoplasm (Sequential)":
        if step.method_name == "StarDist":
            return (
                nuc_mask,
                cyto_mask,
                None,
                "StarDist is a nuclear-only model and cannot run as Cytoplasm (Sequential)",
            )
        backend = backends.get(step.method_name)
        if not backend:
            return nuc_mask, cyto_mask, None, f"Backend {step.method_name} not available"
        if not _has_positive_labels(nuc_mask):
            if verbose:
                return (
                    nuc_mask,
                    cyto_mask,
                    None,
                    "Cannot run sequential cytoplasm without a base nuclear mask!",
                )
            return nuc_mask, cyto_mask, {"nuclear": None, "cytoplasm": None}, None

        synth_img, kw = _prepare_sequential_cytoplasm_inputs(
            image, params, exclusion_mask=excl
        )
        if synth_img is None:
            if warned_steps is None or step_idx not in warned_steps:
                if warned_steps is not None:
                    warned_steps.add(step_idx)
                log_warn(
                    "IRIS-Viewer",
                    "Segmentation",
                    f"{tag}[{group_name}] Step {step_idx + 1}/{n_steps}: skipping "
                    f"'Cytoplasm (Sequential)' ({step.method_name}): no valid membrane "
                    f"channel selected.",
                )
            return nuc_mask, cyto_mask, {"nuclear": None, "cytoplasm": None}, None

        if verbose:
            iris_log(
                "IRIS-Viewer",
                "Segmentation",
                f"{tag}[{group_name}] Step {step_idx + 1}/{n_steps}: "
                f"'Cytoplasm (Sequential)' ({step.method_name}, "
                f"Nuc:{params.get('nuclear_channel', 0)}, "
                f"Mem:{params.get('membrane_channels', [])})...",
            )
        res = call_segment(backend, synth_img, kw, step_idx)
        assert nuc_mask is not None
        mem_plane = synth_img[1] if (synth_img.ndim == 3 and synth_img.shape[0] > 1) else None
        step_cyto, cyto_mask = _assign_sequential_cytoplasm(
            nuc_mask, cyto_mask, res.get("cytoplasm"), membrane_image=mem_plane
        )
        res_step = dict(res)
        res_step["cytoplasm"] = step_cyto
        res_step["nuclear"] = None
        return nuc_mask, cyto_mask, res_step, None

    if step.rule in _DILATION_RULES:
        if not _has_positive_labels(nuc_mask):
            if verbose:
                return nuc_mask, cyto_mask, None, "No nuclear mask to dilate!"
            return nuc_mask, cyto_mask, {"nuclear": None, "cytoplasm": None}, None

        radius = int(params.get("dilation_radius", 5))
        dilation_mode = str(params.get("dilation_mode", "distance"))
        mem_cs = params.get("membrane_channels", [])
        if verbose:
            iris_log(
                "IRIS-Viewer",
                "Segmentation",
                f"{tag}[{group_name}] Step {step_idx + 1}/{n_steps}: "
                f"'{step.rule}' (radius={radius}px, mode={dilation_mode})...",
            )
        mem_img, mem_ext = (
            _make_membrane_box_extractor(image, mem_cs, excl)
            if dilation_mode.strip().lower() == "watershed" and mem_cs
            else (None, None)
        )
        assert nuc_mask is not None
        new_cyto, cyto_mask = _dilate_remaining_cytoplasm(
            nuc_mask,
            cyto_mask,
            radius,
            mode=dilation_mode,
            membrane_image=mem_img,
            membrane_extractor=mem_ext,
            return_step_mask=return_dilation_step_mask,
        )
        return nuc_mask, cyto_mask, {"nuclear": None, "cytoplasm": new_cyto}, None

    return nuc_mask, cyto_mask, {"nuclear": None, "cytoplasm": None}, None


def _finalize_sequence_masks(
    sequence: SegmentationSequence,
    image: np.ndarray,
    excl: Optional[np.ndarray],
    global_nuc: Optional[np.ndarray],
    global_cyto: Optional[np.ndarray],
    *,
    group_name: str,
    tag: str,
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    """Run end-of-sequence auto-completion dilation and exclusion filtering on full canvas."""
    auto_complete, fb_radius, fb_mode, fb_mem_cs = _resolve_sequence_fallback(sequence)
    req_nuc_match = _resolve_require_nuclear_match(sequence)
    skip_unpaired_ind_dilate = (
        not req_nuc_match
        and _has_positive_labels(global_cyto)
        and bool(sequence.steps)
        and all(st.rule == "Independent" for st in sequence.steps)
    )
    if (
        auto_complete
        and not skip_unpaired_ind_dilate
        and _has_positive_labels(global_nuc)
        and (global_cyto is None or _count_labels(global_cyto) < _count_labels(global_nuc))
    ):
        mem_img: Optional[np.ndarray] = None
        mem_ext: Optional[Callable[[int, int, int, int], Optional[np.ndarray]]] = None
        if fb_mode.strip().lower() == "watershed":
            resolved_mem_cs = list(fb_mem_cs) if fb_mem_cs else []
            if not resolved_mem_cs:
                for st in reversed(sequence.steps):
                    cand_cs = (st.params or {}).get("membrane_channels")
                    if cand_cs:
                        resolved_mem_cs = list(cand_cs)
                        break
            if resolved_mem_cs:
                mem_img, mem_ext = _make_membrane_box_extractor(image, resolved_mem_cs, excl)
        iris_log(
            "IRIS-Viewer",
            "Segmentation",
            f"{tag}[{group_name}] Auto-completing unmatched cytoplasm "
            f"(radius={fb_radius}px, mode={fb_mode})...",
        )
        assert global_nuc is not None
        _, global_cyto = _dilate_remaining_cytoplasm(
            global_nuc,
            global_cyto,
            fb_radius,
            mode=fb_mode,
            membrane_image=mem_img,
            membrane_extractor=mem_ext,
            return_step_mask=False,
        )

    if excl is not None and (global_nuc is not None or global_cyto is not None):
        from iris_viewer.engine.artifact_qc import filter_masks_by_exclusion

        global_nuc, global_cyto = filter_masks_by_exclusion(global_nuc, global_cyto, excl)

    return global_nuc, global_cyto


def _make_segment_caller(
    device: str,
    gpu_lock: Optional[threading.Lock],
    norm_by_step: Dict[int, Dict[int, Tuple[float, float]]],
) -> Callable[[Any, np.ndarray, dict, int], dict]:
    """Wrap ``backend.segment`` with optional frozen ``norm_limits`` and ``gpu_lock``."""

    def _call_segment(backend: Any, seg_img: np.ndarray, kw: dict, step_idx: int) -> dict:
        call_kw = dict(kw)
        if step_idx in norm_by_step and _accepts_kwarg(backend.segment, "norm_limits"):
            call_kw.setdefault("norm_limits", norm_by_step[step_idx])
        if gpu_lock is not None:
            with gpu_lock:
                return backend.segment(image=seg_img, device=device, **call_kw)
        return backend.segment(image=seg_img, device=device, **call_kw)

    return _call_segment


def _iter_canvas_steps(
    steps: List[SegmentationStep],
    start_idx: int,
    n_steps: int,
    image: np.ndarray,
    excl: Optional[np.ndarray],
    nuc_mask: Optional[np.ndarray],
    cyto_mask: Optional[np.ndarray],
    backends: Dict[str, Any],
    call_segment: Callable[[Any, np.ndarray, dict, int], dict],
    *,
    group_name: str,
    tag: str,
    warned_steps: set[int],
    return_dilation_step_mask: bool,
    masks_out: Dict[str, Optional[np.ndarray]],
    require_nuclear_match: bool = True,
) -> Iterator[Any]:
    """Execute *steps* sequentially on canvas masks, yielding ``step_start``, ``step``, or ``error``."""
    for offset, step in enumerate(steps):
        step_idx = start_idx + offset
        step_label = "Dilation" if step.rule in _DILATION_RULES else step.method_name
        yield ("step_start", group_name, step_idx, step_label)
        t0 = time.perf_counter()
        try:
            nuc_mask, cyto_mask, res_step, err = _execute_single_step(
                step_idx, n_steps, step, image, excl, nuc_mask, cyto_mask, backends,
                call_segment, group_name=group_name, tag=tag, verbose=True,
                warned_steps=warned_steps, return_dilation_step_mask=return_dilation_step_mask,
                require_nuclear_match=require_nuclear_match,
            )
            if err is not None:
                log_error("IRIS-Viewer", "Segmentation", f"{tag}[{group_name}] Step {step_idx + 1}/{n_steps} failed: {err}")
                yield ("error", group_name, step_idx, step_label, err)
                continue
            assert res_step is not None
            iris_log(
                "IRIS-Viewer", "Segmentation",
                f"{tag}[{group_name}] Step {step_idx + 1}/{n_steps} '{step_label}' done in "
                f"{time.perf_counter() - t0:.2f}s (nuc={_count_labels(res_step.get('nuclear'))}, "
                f"cyto={_count_labels(res_step.get('cytoplasm'))})",
            )
            yield ("step", group_name, step_idx, step_label, res_step)
        except Exception as exc:
            log_error("IRIS-Viewer", "Segmentation", f"{tag}[{group_name}] Step {step_idx + 1}/{n_steps} ({step_label}) raised: {exc}")
            yield ("error", group_name, step_idx, step_label, str(exc))
    masks_out["nuclear"] = nuc_mask
    masks_out["cytoplasm"] = cyto_mask


def _execute_wsi_tiled_sequence(
    group_name: str,
    sequence: SegmentationSequence,
    image: np.ndarray,
    backends: Dict,
    device: str,
    gpu_lock: Optional[threading.Lock],
    log_prefix: str,
    excl: Optional[np.ndarray],
    precomputed_norm_limits: Dict[int, Dict[int, Tuple[float, float]]],
    tile_size: int,
    tile_overlap: int,
) -> Iterator[Any]:
    """Run model steps over WSI tiles, stitch, and run post-stitch geodesic dilation."""
    h, w = int(image.shape[-2]), int(image.shape[-1])
    n_steps = len(sequence.steps)
    tag = f"{log_prefix} " if log_prefix and log_prefix != "[Pipeline]" else ""
    tiles = _generate_wsi_tiles(h, w, tile_size=tile_size, tile_overlap=tile_overlap)
    n_tiles = len(tiles)
    call_segment = _make_segment_caller(device, gpu_lock, precomputed_norm_limits)
    iris_log(
        "IRIS-Viewer", "Segmentation",
        f"{tag}[{group_name}] WSI tiling enabled ({h}x{w}, {n_tiles} tile(s) of {tile_size}px, overlap={tile_overlap}px)...",
    )

    split_idx = n_steps
    while split_idx > 0 and sequence.steps[split_idx - 1].rule in _DILATION_RULES:
        split_idx -= 1
    tile_steps, post_stitch_steps = sequence.steps[:split_idx], sequence.steps[split_idx:]
    for step_idx, step in enumerate(tile_steps):
        yield ("step_start", group_name, step_idx, "Dilation" if step.rule in _DILATION_RULES else step.method_name)

    global_nuc = np.zeros((h, w), dtype=np.uint32)
    global_cyto: Optional[np.ndarray] = None
    global_areas: Dict[int, int] = {}
    next_global_id = 1
    cyto_areas: Dict[int, int] = {}
    next_cyto_id = 1
    req_nuc_match = _resolve_require_nuclear_match(sequence)
    tile_errors: set[Tuple[int, str, str]] = set()
    warned_steps: set[int] = set()

    for tile_idx, tile_box in enumerate(tiles, start=1):
        ty0, tx0, ty1, tx1 = tile_box
        tile_img = image[ty0:ty1, tx0:tx1] if image.ndim == 2 else image[:, ty0:ty1, tx0:tx1]
        tile_excl = excl[ty0:ty1, tx0:tx1] if excl is not None else None
        if tile_excl is not None and not np.any(tile_excl):
            tile_excl = None
        t_nuc: Optional[np.ndarray] = None
        t_cyto: Optional[np.ndarray] = None
        for step_idx, step in enumerate(tile_steps):
            step_label = "Dilation" if step.rule in _DILATION_RULES else step.method_name
            try:
                t_nuc, t_cyto, _res, err = _execute_single_step(
                    step_idx, n_steps, step, tile_img, tile_excl, t_nuc, t_cyto, backends,
                    call_segment, group_name=group_name, tag=tag, verbose=False,
                    warned_steps=warned_steps, return_dilation_step_mask=False,
                    require_nuclear_match=req_nuc_match,
                )
                if err is not None:
                    tile_errors.add((step_idx, step_label, err))
            except Exception as exc:
                tile_errors.add((step_idx, step_label, str(exc)))

        if not req_nuc_match and _has_positive_labels(t_nuc) and _has_positive_labels(t_cyto):
            _, next_global_id = _stitch_tile_into_canvas(
                global_nuc, None, t_nuc, None, tile_box, (h, w),
                tile_overlap, global_areas, next_global_id, seam_iou_threshold=0.40,
            )
            global_cyto, next_cyto_id = _stitch_tile_into_canvas(
                global_nuc, global_cyto, None, t_cyto, tile_box, (h, w),
                tile_overlap, cyto_areas, next_cyto_id, seam_iou_threshold=0.40,
            )
        else:
            global_cyto, next_global_id = _stitch_tile_into_canvas(
                global_nuc, global_cyto, t_nuc, t_cyto, tile_box, (h, w),
                tile_overlap, global_areas, next_global_id, seam_iou_threshold=0.40,
            )
        pct = int(round(100.0 * tile_idx / max(1, n_tiles)))
        yield _ProgressEvent(
            type="tile_progress", group=group_name, tile=tile_idx, total_tiles=n_tiles,
            current=tile_idx, total=n_tiles, percent=pct,
            message=f"Running {group_name} tile {tile_idx}/{n_tiles} ({pct}%)...",
        )

    errored_step_indices = {idx for idx, _, _ in tile_errors}
    for step_idx, s_label, err in sorted(tile_errors):
        log_error("IRIS-Viewer", "Segmentation", f"{tag}[{group_name}] Step {step_idx + 1}/{n_steps} ({s_label}) failed: {err}")
        yield ("error", group_name, step_idx, s_label, err)
    for step_idx, step in enumerate(tile_steps):
        if step_idx not in errored_step_indices:
            step_label = "Dilation" if step.rule in _DILATION_RULES else step.method_name
            yield ("step", group_name, step_idx, step_label, {"nuclear": None, "cytoplasm": None})

    if post_stitch_steps:
        holder: Dict[str, Optional[np.ndarray]] = {}
        yield from _iter_canvas_steps(
            post_stitch_steps, split_idx, n_steps, image, excl, global_nuc, global_cyto,
            backends, call_segment, group_name=group_name, tag=tag,
            warned_steps=warned_steps, return_dilation_step_mask=False, masks_out=holder,
            require_nuclear_match=req_nuc_match,
        )
        if holder.get("nuclear") is not None:
            global_nuc = holder["nuclear"]  # type: ignore[assignment]
        global_cyto = holder.get("cytoplasm")

    final_nuc, global_cyto = _finalize_sequence_masks(
        sequence, image, excl, global_nuc, global_cyto, group_name=group_name, tag=tag,
    )
    out_nuc = final_nuc if final_nuc is not None else np.zeros((h, w), dtype=np.uint32)
    n_final = len(global_areas) if excl is None else _count_labels(out_nuc)
    iris_log("IRIS-Viewer", "Segmentation", f"{tag}[{group_name}] WSI Group complete: {n_final} cell(s)")
    yield ("group_done", group_name, {"nuclear": out_nuc, "cytoplasm": global_cyto})


def iter_execute_sequence(
    group_name: str,
    sequence: SegmentationSequence,
    image: np.ndarray,
    backends: Dict,
    device: str,
    gpu_lock: Optional[threading.Lock] = None,
    log_prefix: str = "[Pipeline]",
    exclusion_mask: Optional[np.ndarray] = None,
    *,
    precomputed_norm_limits: Optional[Dict[int, Dict[int, Tuple[float, float]]]] = None,
    wsi_tile_threshold_px: int = 4096 * 4096,
    wsi_tile_size: int = 2048,
    wsi_tile_overlap: int = 128,
) -> Iterator[Any]:
    """Execute one segmentation sequence step-by-step, yielding progress events."""
    n_steps = len(sequence.steps)
    h, w = int(image.shape[-2]), int(image.shape[-1])
    excl = _normalize_exclusion_mask(exclusion_mask, (h, w))
    norm_by_step = (
        precomputed_norm_limits
        if precomputed_norm_limits is not None
        else _precompute_sequence_norm_limits(sequence, image, excl, wsi_tile_threshold_px=int(wsi_tile_threshold_px))
    )
    if (h * w) > int(wsi_tile_threshold_px):
        yield from _execute_wsi_tiled_sequence(
            group_name, sequence, image, backends, device, gpu_lock, log_prefix,
            excl, norm_by_step, int(wsi_tile_size), int(wsi_tile_overlap),
        )
        return

    call_segment = _make_segment_caller(device, gpu_lock, norm_by_step)
    tag = f"{log_prefix} " if log_prefix and log_prefix != "[Pipeline]" else ""
    iris_log("IRIS-Viewer", "Segmentation", f"{tag}[{group_name}] Starting group ({n_steps} step(s), device={device})...")
    req_nuc_match = _resolve_require_nuclear_match(sequence)
    holder: Dict[str, Optional[np.ndarray]] = {}
    yield from _iter_canvas_steps(
        sequence.steps, 0, n_steps, image, excl, None, None, backends,
        call_segment, group_name=group_name, tag=tag, warned_steps=set(),
        return_dilation_step_mask=True, masks_out=holder,
        require_nuclear_match=req_nuc_match,
    )
    global_nuc, global_cyto = _finalize_sequence_masks(
        sequence, image, excl, holder.get("nuclear"), holder.get("cytoplasm"), group_name=group_name, tag=tag,
    )
    iris_log(
        "IRIS-Viewer", "Segmentation",
        f"{tag}[{group_name}] Group complete: {_count_labels(global_nuc)} nuclei, {_count_labels(global_cyto)} cytoplasm",
    )
    yield ("group_done", group_name, {"nuclear": global_nuc, "cytoplasm": global_cyto})


class PipelineService:
    """Manage execution of segmentation models off the main UI thread.

    Decouples backend invocation and GPU management from the ViewerController.
    """

    def __init__(self) -> None:
        self.backends = {b.name: b for b in get_available_backends() if b.is_available()}
        self._active_workers: list = []
        self._gpu_lock = threading.Lock()

    @staticmethod
    def _get_device(preferred: Optional[str] = None) -> str:
        """Resolve compute device via ``resolve_segmentation_device`` with fallback."""
        return resolve_device_safe(preferred)

    def get_available_methods(self) -> List[str]:
        return list(self.backends.keys())

    def execute_pipeline_groups(
        self,
        groups: Dict[str, SegmentationSequence],
        image: np.ndarray,
        on_step_complete: Callable[[str, int, str, dict], None],
        on_group_complete: Callable[[str, dict], None],
        on_all_complete: Callable[[], None],
        on_error: Callable[[str, int, str, str], None],
        on_step_start: Optional[Callable[[str, int, str], None]] = None,
        exclusion_mask: Optional[np.ndarray] = None,
        on_progress: Optional[Callable[[dict], None]] = None,
    ) -> None:
        """Execute segmentation pipeline groups asynchronously on a worker thread."""
        from napari.qt import thread_worker

        device = self._get_device()
        h, w = (
            (int(image.shape[-2]), int(image.shape[-1]))
            if getattr(image, "ndim", 0) >= 2
            else (0, 0)
        )
        is_wsi = (h * w) > 4096 * 4096
        n_wsi_tiles = len(_generate_wsi_tiles(h, w)) if is_wsi else 0
        total_units = sum(
            (2 * len(seq.steps) + n_wsi_tiles + 1) if is_wsi else (2 * len(seq.steps) + 1)
            for seq in groups.values()
        )

        @thread_worker(progress={"total": max(1, total_units), "desc": "Segmentation Pipeline"})
        def _run_sequence():
            for group_name, sequence in groups.items():
                yield from iter_execute_sequence(
                    group_name=group_name,
                    sequence=sequence,
                    image=image,
                    backends=self.backends,
                    device=device,
                    gpu_lock=self._gpu_lock,
                    log_prefix="[Pipeline]",
                    exclusion_mask=exclusion_mask,
                )

        self.sequence_worker = _run_sequence()

        def _on_yield(val: Any) -> None:
            if isinstance(val, dict):
                if on_progress is not None:
                    on_progress(val)
                elif on_step_start is not None:
                    owner = getattr(on_step_start, "__self__", None)
                    panel = getattr(owner, "segmentation_panel", None)
                    if panel is not None and hasattr(panel, "set_progress"):
                        panel.set_progress(
                            int(val.get("current", val.get("tile", 0))),
                            int(val.get("total", val.get("total_tiles", 0))),
                            str(val.get("message") or ""),
                        )
                return
            msg_type = val[0]
            if msg_type == "step_start":
                _, grp, idx, name = val
                if on_step_start is not None:
                    on_step_start(grp, idx, name)
            elif msg_type == "step":
                _, grp, idx, name, res = val
                on_step_complete(grp, idx, name, res)
            elif msg_type == "group_done":
                _, grp, res = val
                on_group_complete(grp, res)
            elif msg_type == "error":
                _, grp, idx, name, err = val
                on_error(grp, idx, name, err)

        worker = self.sequence_worker

        def _on_finished():
            if worker in self._active_workers:
                self._active_workers.remove(worker)
            on_all_complete()

        def _on_pipeline_worker_error(exc: Exception):
            if worker in self._active_workers:
                self._active_workers.remove(worker)
            on_error("Pipeline", -1, "General", str(exc))

        worker.yielded.connect(_on_yield)
        worker.finished.connect(_on_finished)
        worker.errored.connect(_on_pipeline_worker_error)

        self._active_workers.append(worker)
        worker.start()

    def cancel_all(self) -> None:
        """Cancel all running workers in the current sequence."""
        for worker in list(self._active_workers):
            try:
                worker.quit()
            except Exception:
                pass
        self._active_workers.clear()

    def execute_roi_preview(
        self,
        group_name: str,
        sequence: SegmentationSequence,
        image: np.ndarray,
        roi_bbox: Tuple[int, int, int, int],
        on_complete: Callable[[str, Tuple[int, int, int, int], dict], None],
        on_error: Callable[[str, str], None],
        exclusion_mask: Optional[np.ndarray] = None,
    ) -> None:
        """Run a single pipeline sequence asynchronously on a cropped ROI bounding box."""
        from napari.qt import thread_worker

        device = self._get_device()
        clamped_bbox = _clamp_roi_bbox(roi_bbox, image.shape[-2:])

        @thread_worker
        def _run_roi() -> Dict[str, Optional[np.ndarray]]:
            step_errors: List[str] = []
            res = crop_roi_and_segment_sync(
                sequence=sequence,
                image=image,
                roi_bbox=clamped_bbox,
                backends=self.backends,
                device=device,
                gpu_lock=self._gpu_lock,
                errors_out=step_errors,
                exclusion_mask=exclusion_mask,
            )
            if (
                step_errors
                and res.get("nuclear") is None
                and res.get("cytoplasm") is None
            ):
                raise RuntimeError("; ".join(step_errors))
            return res

        worker = _run_roi()

        def _on_returned(res: Dict[str, Optional[np.ndarray]]) -> None:
            on_complete(group_name, clamped_bbox, res)

        def _on_finished() -> None:
            if worker in self._active_workers:
                self._active_workers.remove(worker)

        def _on_worker_error(exc: Exception) -> None:
            if worker in self._active_workers:
                self._active_workers.remove(worker)
            on_error(group_name, str(exc))

        worker.returned.connect(_on_returned)
        worker.finished.connect(_on_finished)
        worker.errored.connect(_on_worker_error)

        self._active_workers.append(worker)
        worker.start()


def crop_roi_and_segment_sync(
    sequence: SegmentationSequence,
    image: np.ndarray,
    roi_bbox: Tuple[int, int, int, int],
    backends: Dict,
    device: str,
    gpu_lock: Optional[threading.Lock] = None,
    errors_out: Optional[List[str]] = None,
    exclusion_mask: Optional[np.ndarray] = None,
) -> Dict[str, Optional[np.ndarray]]:
    """Clamp ``roi_bbox`` (y0, x0, y1, x1), crop ``image``, and segment synchronously."""
    if image.ndim < 2:
        raise ValueError(f"Expected 2D or 3D image, got shape {image.shape}.")

    full_hw = (int(image.shape[-2]), int(image.shape[-1]))
    excl_full = _normalize_exclusion_mask(exclusion_mask, full_hw)

    y0, x0, y1, x1 = _clamp_roi_bbox(roi_bbox, full_hw)
    if y1 <= y0 or x1 <= x0:
        return {"nuclear": None, "cytoplasm": None}

    t0 = time.perf_counter()
    cropped = image[y0:y1, x0:x1] if image.ndim == 2 else image[..., y0:y1, x0:x1]
    cropped_excl = excl_full[y0:y1, x0:x1] if excl_full is not None else None
    slide_norm_limits = _precompute_sequence_norm_limits(
        sequence, image, excl_full, force_slide_limits=True
    )
    iris_log(
        "IRIS-Viewer",
        "ROI Preview",
        f"Cropped shape={cropped.shape} (y={y0}:{y1}, x={x0}:{x1}); "
        f"running {len(sequence.steps)} step(s) on {device}...",
    )
    res = execute_group_sync(
        group_name="ROI_Preview",
        sequence=sequence,
        image=cropped,
        backends=backends,
        device=device,
        gpu_lock=gpu_lock,
        log_prefix="[Pipeline]",
        errors_out=errors_out,
        exclusion_mask=cropped_excl,
        precomputed_norm_limits=slide_norm_limits,
    )
    iris_log(
        "IRIS-Viewer",
        "ROI Preview",
        f"Completed in {time.perf_counter() - t0:.2f}s "
        f"(nuclear={_count_labels(res.get('nuclear'))}, "
        f"cytoplasm={_count_labels(res.get('cytoplasm'))})",
    )
    return res


def execute_group_sync(
    group_name: str,
    sequence: SegmentationSequence,
    image: np.ndarray,
    backends: Dict,
    device: str,
    gpu_lock: Optional[threading.Lock] = None,
    log_prefix: str = "[Batch]",
    errors_out: Optional[List[str]] = None,
    exclusion_mask: Optional[np.ndarray] = None,
    *,
    precomputed_norm_limits: Optional[Dict[int, Dict[int, Tuple[float, float]]]] = None,
    wsi_tile_threshold_px: int = 4096 * 4096,
    wsi_tile_size: int = 2048,
    wsi_tile_overlap: int = 128,
) -> Dict[str, Optional[np.ndarray]]:
    """Execute a segmentation sequence synchronously for batch or ROI preview.

    - Runs steps sequentially without nesting worker threads
    - Returns ``{'nuclear': ndarray|None, 'cytoplasm': ndarray|None}``
    """
    final_res: Dict[str, Optional[np.ndarray]] = {"nuclear": None, "cytoplasm": None}
    for event in iter_execute_sequence(
        group_name=group_name,
        sequence=sequence,
        image=image,
        backends=backends,
        device=device,
        gpu_lock=gpu_lock,
        log_prefix=log_prefix,
        exclusion_mask=exclusion_mask,
        precomputed_norm_limits=precomputed_norm_limits,
        wsi_tile_threshold_px=wsi_tile_threshold_px,
        wsi_tile_size=wsi_tile_size,
        wsi_tile_overlap=wsi_tile_overlap,
    ):
        if isinstance(event, dict):
            continue
        if event[0] == "error" and errors_out is not None:
            errors_out.append(f"{event[3]} (step {event[2] + 1}): {event[4]}")
        elif event[0] == "group_done":
            final_res = event[2]
    return final_res
