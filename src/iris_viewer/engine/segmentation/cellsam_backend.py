"""CellSAM foundation-model segmentation backend for multiplexed images.

- Loads DeepCell/CellSAM checkpoints or local weights with MPS-to-CPU fallback
- Supports nuclear, whole-cell, explicit 3-channel, and WSI tiled inference
"""
from __future__ import annotations

import gc
import inspect
import os
import sys
import time
from typing import Any, Dict, Optional

import numpy as np

from iris_common.logging import iris_log, log_warn

from .base import (
    SegmentationBackend,
    has_modules,
    lookup_channel_norm_limits,
    resolve_segmentation_device,
    tile_starts_1d,
)


def _stitch_cellsam_tile(
    canvas: np.ndarray,
    tile_mask: np.ndarray,
    ty0: int,
    tx0: int,
    ty1: int,
    tx1: int,
    full_hw: tuple[int, int],
    overlap: int,
    global_areas: Dict[int, int],
    next_id: int,
    seam_iou_threshold: float = 0.40,
) -> int:
    """Stitch one CellSAM tile mask into *canvas* with seam IoU deduplication."""
    h, w = full_hw
    th, tw = ty1 - ty0, tx1 - tx0
    t_arr = np.asarray(tile_mask, dtype=np.uint32)
    pos = t_arr > 0
    if not np.any(pos):
        return next_id

    y_nz, x_nz = np.nonzero(pos)
    lbl_nz = np.asarray(t_arr[y_nz, x_nz], dtype=np.int64)
    u_tids, inv = np.unique(lbl_nz, return_inverse=True)
    n_u = int(u_tids.size)
    areas = np.bincount(inv, minlength=n_u)
    sum_y = np.bincount(inv, weights=y_nz.astype(np.float64), minlength=n_u)
    sum_x = np.bincount(inv, weights=x_nz.astype(np.float64), minlength=n_u)
    min_y = np.full(n_u, th, dtype=np.int64)
    max_y = np.full(n_u, -1, dtype=np.int64)
    min_x = np.full(n_u, tw, dtype=np.int64)
    max_x = np.full(n_u, -1, dtype=np.int64)
    np.minimum.at(min_y, inv, y_nz)
    np.maximum.at(max_y, inv, y_nz)
    np.minimum.at(min_x, inv, x_nz)
    np.maximum.at(max_x, inv, x_nz)

    canvas_view = canvas[ty0:ty1, tx0:tx1]
    ov_by_tid: Dict[int, list[tuple[int, int]]] = {}
    both = pos & (canvas_view > 0)
    if np.any(both):
        t_ov = np.asarray(t_arr[both], dtype=np.int64)
        g_ov = np.asarray(canvas_view[both], dtype=np.int64)
        u_gids, g_inv = np.unique(g_ov, return_inverse=True)
        t_inv = np.searchsorted(u_tids, t_ov)
        stride = int(u_gids.size) + 1
        codes = t_inv * stride + g_inv
        u_codes, pair_cnts = np.unique(codes, return_counts=True)
        for code, cnt in zip(u_codes.tolist(), pair_cnts.tolist()):
            ov_by_tid.setdefault(int(u_tids[code // stride]), []).append(
                (int(u_gids[code % stride]), int(cnt))
            )

    half_ov = max(1, int(overlap) // 2)
    accepted_tids: list[int] = []
    tid_to_gid: Dict[int, int] = {}
    for k in range(n_u):
        tid = int(u_tids[k])
        area_t = int(areas[k])
        if area_t <= 0:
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

        dup = False
        for gid, inter_px in ov_by_tid.get(tid, ()):
            area_g = int(global_areas.get(gid, inter_px))
            union_px = area_t + area_g - inter_px
            if float(inter_px) / float(max(1, union_px)) >= seam_iou_threshold:
                dup = True
                break
        if dup:
            continue

        gid_new = next_id
        next_id += 1
        accepted_tids.append(tid)
        tid_to_gid[tid] = gid_new
        global_areas[gid_new] = area_t

    if accepted_tids:
        acc_arr = np.asarray(accepted_tids, dtype=np.int64)
        gid_arr = np.asarray([tid_to_gid[t] for t in accepted_tids], dtype=np.uint32)
        vals = np.asarray(t_arr[pos], dtype=np.int64)
        idx = np.searchsorted(acc_arr, vals)
        clipped = np.minimum(idx, acc_arr.size - 1)
        valid = (idx < acc_arr.size) & (acc_arr[clipped] == vals)
        mapped = np.zeros((th, tw), dtype=np.uint32)
        out_v = np.zeros(vals.size, dtype=np.uint32)
        out_v[valid] = gid_arr[idx[valid]]
        mapped[pos] = out_v
        write_mask = (mapped > 0) & (canvas_view == 0)
        canvas_view[write_mask] = mapped[write_mask]
    return next_id


def _resolve_use_wsi(raw_use_wsi: Any, height: int, width: int) -> bool:
    """Resolve CellSAM WSI tiling mode from ``'auto'``, string flag, or bool."""
    if isinstance(raw_use_wsi, bool):
        return raw_use_wsi
    if raw_use_wsi is None:
        return max(height, width) > 1024
    text = str(raw_use_wsi).strip().lower()
    if text in ("true", "1", "yes", "on"):
        return True
    if text in ("false", "0", "no", "off"):
        return False
    return max(height, width) > 1024


class CellSAMBackend(SegmentationBackend):
    """CellSAM foundation-model segmentation backend for multiplexed images.

    - Composes ``(blank, nuclear, whole-cell)`` or explicit 3-channel composites
    - Caches loaded models, reconciles dual passes, and guards blank-ROI crashes
    """

    name = "CellSAM"
    supports_cytoplasm = True

    def __init__(self) -> None:
        self._cached_model = None
        self._cached_model_key: Optional[tuple[str, str]] = None

    def is_available(self) -> bool:
        """Return True when ``cellSAM`` and ``torch`` are importable."""
        return has_modules("cellSAM", "torch")

    def get_default_params(self) -> Dict[str, Any]:
        """Return default CellSAM parameters for UI and pipeline steps."""
        return {
            "model_name": "cellsam_general",
            "token": "",
            "model_path": "",
            "bbox_threshold": 0.4,
            "normalize": True,
            "pre_normalize_clip": False,
            "postprocess": False,
            "remove_boundaries": False,
            "fast": False,
            "low_contrast_enhancement": False,
            "use_wsi": "auto",
            "gauge_cell_size": False,
            "block_size": 400,
            "overlap": 56,
            "iou_depth": 56,
            "iou_threshold": 0.5,
            "use_all_channels": False,
            "gaussian_sigma": 0.0,
            "norm_pmin": 1.0,
            "norm_pmax": 99.8,
            "min_cell_area": 0,
            "max_cell_area": 0,
            "expand_radius": 0,
            "expansion_mode": "distance",
            "extra_kwargs": {},
        }

    def segment(
        self,
        image: np.ndarray,
        nuclear_channel: int,
        membrane_channel: Optional[int],
        diameter: Optional[float] = None,
        device: str = "cpu",
        expand_radius: int = 0,
        **kwargs: Any,
    ) -> Dict[str, Optional[np.ndarray]]:
        """Run CellSAM nuclear and whole-cell segmentation on a 2D or 3D image.

        - Coerces Apple Silicon MPS to CPU for upstream compatibility
        - Runs dual-pass nuclear + whole-cell segmentation or explicit RGB overrides
        """
        if image.ndim < 2 or image.shape[-2] == 0 or image.shape[-1] == 0:
            shape = image.shape[-2:] if image.ndim >= 2 else (0, 0)
            return {"nuclear": np.zeros(shape, dtype=np.uint32), "cytoplasm": None}
        if image.ndim > 3:
            raise ValueError(f"Expected 2D or 3D image, got shape {image.shape}.")

        model_name = str(kwargs.get("model_name") or "cellsam_general").strip()
        token = str(kwargs.get("token", "") or "").strip()
        if token:
            os.environ["DEEPCELL_ACCESS_TOKEN"] = token

        model_path_raw = str(kwargs.get("model_path", "") or "").strip()
        model_path = os.path.expanduser(model_path_raw) if model_path_raw else ""
        bbox_threshold = float(kwargs.get("bbox_threshold", 0.4))
        normalize = bool(kwargs.get("normalize", True))
        pre_normalize_clip = bool(kwargs.get("pre_normalize_clip", False))
        postprocess = bool(kwargs.get("postprocess", False))
        remove_boundaries = bool(kwargs.get("remove_boundaries", False))
        fast = bool(kwargs.get("fast", False))
        low_contrast_enhancement = bool(kwargs.get("low_contrast_enhancement", False))
        raw_use_wsi = kwargs.get("use_wsi", "auto")
        gauge_cell_size = bool(kwargs.get("gauge_cell_size", False))
        block_size = max(64, int(kwargs.get("block_size", 400) or 400))
        overlap = max(8, int(kwargs.get("overlap", 56) or 56))
        iou_depth = max(8, int(kwargs.get("iou_depth", 56) or 56))
        iou_threshold = float(kwargs.get("iou_threshold", 0.5))
        use_all_channels = bool(kwargs.get("use_all_channels", False))
        skip_nuclear = bool(kwargs.get("skip_nuclear", False))
        gaussian_sigma = float(kwargs.get("gaussian_sigma", 0.0))
        norm_pmin = kwargs.get("norm_pmin", 1.0)
        norm_pmax = kwargs.get("norm_pmax", 99.8)
        min_cell_area = int(kwargs.get("min_cell_area", 0) or 0)
        max_cell_area = int(kwargs.get("max_cell_area", 0) or 0)
        expand_radius = int(expand_radius or 0)
        expansion_mode = str(kwargs.get("expansion_mode", "distance"))
        extra_kw = self._parse_extra_kwargs(kwargs.get("extra_kwargs"))

        req_device = str(device or "auto").strip().lower()
        if req_device == "mps":
            log_warn(
                "IRIS-Viewer",
                "Segmentation",
                "CellSAM is incompatible with MPS; falling back to CPU.",
            )
            actual_device = "cpu"
        elif req_device.startswith("cuda"):
            resolved_dev = resolve_segmentation_device(req_device)
            actual_device = req_device if resolved_dev == "cuda" else "cpu"
        elif "cpu" in req_device:
            actual_device = "cpu"
        else:
            resolved_dev = resolve_segmentation_device("auto")
            if resolved_dev == "mps":
                log_warn(
                    "IRIS-Viewer",
                    "Segmentation",
                    "CellSAM is incompatible with MPS; falling back to CPU.",
                )
                actual_device = "cpu"
            else:
                actual_device = resolved_dev

        import cellSAM

        get_model = cellSAM.get_model
        segment_cellular_image = cellSAM.segment_cellular_image
        get_local_model = getattr(cellSAM, "get_local_model", None)

        use_local = bool(model_path and os.path.isfile(model_path) and callable(get_local_model))
        cache_key = ("local", model_path) if use_local else ("pretrained", model_name)
        if self._cached_model is None or self._cached_model_key != cache_key:
            if use_local:
                loaded_model = get_local_model(model_path)
            else:
                try:
                    gm_sig = inspect.signature(get_model)
                    if "model" in gm_sig.parameters or any(
                        p.kind == inspect.Parameter.VAR_KEYWORD
                        for p in gm_sig.parameters.values()
                    ):
                        loaded_model = get_model(model=model_name)
                    else:
                        loaded_model = get_model()
                except ValueError as exc:
                    if not token and not os.environ.get("DEEPCELL_ACCESS_TOKEN"):
                        raise ValueError(
                            "DEEPCELL_ACCESS_TOKEN not found. Enter your DeepCell Token in the "
                            "CellSAM step settings or export DEEPCELL_ACCESS_TOKEN."
                        ) from exc
                    raise
            self._cached_model = loaded_model
            self._cached_model_key = cache_key

        model = self._cached_model.to(actual_device)

        h, w = image.shape[-2], image.shape[-1]
        use_wsi = _resolve_use_wsi(raw_use_wsi, h, w)

        c1_idx = kwargs.get("chan1_idx")
        c2_idx = kwargs.get("chan2_idx")
        c3_idx = kwargs.get("chan3_idx")

        norm_limits_raw = kwargs.get("norm_limits")
        nuc_idx = (
            max(0, min(int(nuclear_channel), image.shape[0] - 1))
            if image.ndim == 3
            else 0
        )
        has_mem_cand = (
            image.ndim == 3
            and membrane_channel is not None
            and 0 <= int(membrane_channel) < image.shape[0]
            and int(membrane_channel) != nuc_idx
        )
        mem_cand_idx = int(membrane_channel) if has_mem_cand and membrane_channel is not None else None

        def _lookup_cs_lim(
            ch_key: Optional[int], fallback_slot: Optional[int] = None
        ) -> Optional[tuple[float, float]]:
            return lookup_channel_norm_limits(
                norm_limits_raw,
                ch_key,
                nuc_idx=nuc_idx,
                mem_idx=mem_cand_idx,
                fallback_slot=fallback_slot,
            )

        def _prep_channel(
            ch_arr: np.ndarray,
            ch_key: Optional[int] = None,
            fallback_slot: Optional[int] = None,
        ) -> np.ndarray:
            ch_lim = _lookup_cs_lim(ch_key, fallback_slot)
            if pre_normalize_clip or ch_lim is not None:
                proc = self._preprocess_channel(
                    ch_arr,
                    gaussian_sigma=gaussian_sigma,
                    norm_pmin=norm_pmin,
                    norm_pmax=norm_pmax,
                    norm_limits=ch_lim,
                    clip=bool(pre_normalize_clip),
                )
                if (
                    ch_lim is None
                    and (
                        norm_pmin is None
                        or norm_pmax is None
                        or float(norm_pmax) <= float(norm_pmin)
                    )
                ):
                    p_min = float(np.min(proc))
                    p_max = float(np.max(proc))
                    if p_max > p_min:
                        proc = (proc - p_min) / (p_max - p_min)
                    else:
                        proc = np.zeros_like(proc, dtype=np.float32)
                if pre_normalize_clip:
                    return np.clip(proc * 255.0, 0, 255).astype(np.uint8)
                return proc

            return self._preprocess_channel(
                ch_arr,
                gaussian_sigma=gaussian_sigma,
                norm_pmin=None,
                norm_pmax=None,
            )

        nuc_ch = _prep_channel(
            np.asarray(image[nuc_idx] if image.ndim == 3 else image), nuc_idx, 0
        )
        blank_ch = np.zeros_like(nuc_ch)

        def get_ch(idx: Optional[int]) -> np.ndarray:
            if idx is not None and image.ndim == 3 and 0 <= int(idx) < image.shape[0]:
                return _prep_channel(np.asarray(image[int(idx)]), int(idx))
            return np.zeros((h, w), dtype=nuc_ch.dtype)

        has_active_norm_limits = (
            _lookup_cs_lim(nuc_idx, 0) is not None
            or (mem_cand_idx is not None and _lookup_cs_lim(mem_cand_idx, 1) is not None)
            or any(
                _lookup_cs_lim(int(cx)) is not None
                for cx in (c1_idx, c2_idx, c3_idx)
                if cx is not None
            )
            or (
                use_all_channels
                and image.ndim == 3
                and any(_lookup_cs_lim(i) is not None for i in range(image.shape[0]))
            )
        )
        eff_cs_normalize = False if has_active_norm_limits else normalize
        seg_kw: Dict[str, Any] = {
            "bbox_threshold": bbox_threshold,
            "normalize": eff_cs_normalize,
            "postprocess": postprocess,
            "remove_boundaries": remove_boundaries,
            "fast": fast,
            "device": actual_device,
        }
        seg_kw.update(extra_kw)

        seg_sig = inspect.signature(segment_cellular_image)
        if not any(
            p.kind == inspect.Parameter.VAR_KEYWORD
            for p in seg_sig.parameters.values()
        ):
            accepted = set(seg_sig.parameters.keys())
            seg_kw = {k: v for k, v in seg_kw.items() if k in accepted}

        def _apply_low_contrast(comp: np.ndarray) -> np.ndarray:
            if not low_contrast_enhancement:
                return comp
            is_u8 = comp.dtype == np.uint8
            if is_u8:
                comp_f = comp.astype(np.float32) / 255.0
            else:
                comp_f = np.asarray(comp, dtype=np.float32).copy()
                for ch_i in range(comp_f.shape[-1]):
                    plane = comp_f[..., ch_i]
                    c_min = float(np.min(plane))
                    c_max = float(np.max(plane))
                    if c_max > c_min:
                        if c_min < 0.0 or c_max > 1.0:
                            comp_f[..., ch_i] = (plane - c_min) / (c_max - c_min)
                    else:
                        comp_f[..., ch_i] = 0.0
            try:
                from cellSAM.utils import enhance_low_contrast

                enh = np.asarray(enhance_low_contrast(comp_f), dtype=np.float32)
            except Exception:
                from skimage.exposure import equalize_adapthist

                enh = np.zeros_like(comp_f, dtype=np.float32)
                for ch_i in range(comp_f.shape[-1]):
                    plane = comp_f[..., ch_i]
                    if float(plane.max()) > float(plane.min()):
                        enh[..., ch_i] = equalize_adapthist(plane, clip_limit=0.01)
            if is_u8:
                return np.clip(enh * 255.0, 0, 255).astype(np.uint8)
            return np.clip(enh, 0.0, 1.0).astype(np.float32)

        def _run_cellsam_pass(comp: np.ndarray) -> np.ndarray:
            comp_in = _apply_low_contrast(comp)
            raw_mask: Optional[np.ndarray] = None
            if use_wsi:
                try:
                    import dask.array as da
                    from cellSAM.wsi import segment_wsi

                    eff_iou_depth = min(iou_depth, overlap)
                    wsi_kw = dict(seg_kw)
                    wsi_kw["model"] = model
                    if gauge_cell_size:
                        pipeline_mod = sys.modules.get("cellSAM.cellsam_pipeline")
                        gaging_fn = (
                            getattr(pipeline_mod, "use_cellsize_gaging", None)
                            if pipeline_mod is not None
                            else None
                        )
                        if callable(gaging_fn):
                            norm_fn = getattr(pipeline_mod, "normalize_image", None)
                            gaging_arr = comp_in.astype(np.float32)
                            if eff_cs_normalize and callable(norm_fn):
                                gaging_arr = norm_fn(gaging_arr)
                            inp_da = da.from_array(gaging_arr, chunks=block_size)
                            raw_mask = gaging_fn(
                                inp_da,
                                model,
                                actual_device,
                                block_size=block_size,
                                overlap=overlap,
                                iou_depth=eff_iou_depth,
                                iou_threshold=iou_threshold,
                                bbox_threshold=bbox_threshold,
                            )
                    if raw_mask is None:
                        wsi_res = segment_wsi(
                            comp_in,
                            block_size,
                            overlap,
                            eff_iou_depth,
                            iou_threshold,
                            **wsi_kw,
                        )
                        raw_mask = wsi_res.compute() if hasattr(wsi_res, "compute") else wsi_res
                except Exception as exc:
                    log_warn(
                        "IRIS-Viewer",
                        "Segmentation",
                        f"CellSAM WSI mode failed ({exc}), falling back to segment_cellular_image.",
                    )
                    raw_mask = None

            if raw_mask is None:
                if max(comp_in.shape[0], comp_in.shape[1]) > 1024:
                    tile_lim = 1024
                    ov_px = max(overlap, 64)
                    ys = tile_starts_1d(h, tile_lim, ov_px)
                    xs = tile_starts_1d(w, tile_lim, ov_px)
                    stitched = np.zeros((h, w), dtype=np.uint32)
                    global_areas: Dict[int, int] = {}
                    next_gid = 1
                    for ty0 in ys:
                        ty1 = min(h, ty0 + tile_lim)
                        for tx0 in xs:
                            tx1 = min(w, tx0 + tile_lim)
                            tile_comp = comp_in[ty0:ty1, tx0:tx1, :]
                            try:
                                tile_lbl, _, _ = segment_cellular_image(tile_comp, model, **seg_kw)
                            except (TypeError, AttributeError, ValueError, IndexError) as exc:
                                msg = str(exc).lower()
                                if any(
                                    tok in msg
                                    for tok in (
                                        "nonetype",
                                        "none",
                                        "no cell",
                                        "no detect",
                                        "empty",
                                        "zero-size",
                                        "0-size",
                                        "need at least one array",
                                    )
                                ):
                                    tile_lbl = None
                                else:
                                    raise
                            if tile_lbl is not None:
                                tile_arr = np.asarray(tile_lbl)
                                if tile_arr.ndim == 3 and tile_arr.shape[-2:] == (ty1 - ty0, tx1 - tx0):
                                    tile_arr = tile_arr[0] if tile_arr.shape[0] <= 3 else np.squeeze(tile_arr)
                                elif tile_arr.ndim > 2:
                                    tile_arr = np.squeeze(tile_arr)
                                if tile_arr.shape == (ty1 - ty0, tx1 - tx0):
                                    next_gid = _stitch_cellsam_tile(
                                        stitched,
                                        tile_arr,
                                        ty0,
                                        tx0,
                                        ty1,
                                        tx1,
                                        (h, w),
                                        ov_px,
                                        global_areas,
                                        next_gid,
                                    )
                    raw_mask = stitched
                else:
                    try:
                        raw_mask, _, _ = segment_cellular_image(comp_in, model, **seg_kw)
                    except (TypeError, AttributeError, ValueError, IndexError) as exc:
                        msg = str(exc).lower()
                        if any(
                            tok in msg
                            for tok in (
                                "nonetype",
                                "none",
                                "no cell",
                                "no detect",
                                "empty",
                                "zero-size",
                                "0-size",
                                "need at least one array",
                            )
                        ):
                            log_warn(
                                "IRIS-Viewer",
                                "Segmentation",
                                f"CellSAM returned no detections ({exc}); returning empty mask.",
                            )
                            return np.zeros((h, w), dtype=np.uint32)
                        raise

            if raw_mask is None:
                return np.zeros((h, w), dtype=np.uint32)
            raw_arr = np.asarray(raw_mask)
            if raw_arr.ndim == 3 and raw_arr.shape[-2:] == (h, w):
                raw_arr = raw_arr[0] if raw_arr.shape[0] <= 3 else np.squeeze(raw_arr)
            elif raw_arr.ndim > 2:
                raw_arr = np.squeeze(raw_arr)
            if raw_arr.shape != (h, w):
                return np.zeros((h, w), dtype=np.uint32)

            filtered = self._filter_mask_by_area(
                raw_arr, min_area=min_cell_area, max_area=max_cell_area
            )
            return filtered.astype(np.uint32)

        t0 = time.perf_counter()
        try:
            if c1_idx is not None or c2_idx is not None or c3_idx is not None:
                explicit_comp = np.stack([get_ch(c1_idx), get_ch(c2_idx), get_ch(c3_idx)], axis=-1)
                iris_log(
                    "IRIS-Viewer",
                    "Segmentation",
                    f"CellSAM running explicit channels (shape={explicit_comp.shape}, "
                    f"device={actual_device}, wsi={use_wsi})...",
                )
                explicit_mask = _run_cellsam_pass(explicit_comp)
                if skip_nuclear:
                    nuc_mask = np.zeros((h, w), dtype=np.uint32)
                    cyto_mask: Optional[np.ndarray] = explicit_mask
                elif c3_idx is not None:
                    nuc_comp = np.stack([blank_ch, nuc_ch, blank_ch], axis=-1)
                    nuc_mask = _run_cellsam_pass(nuc_comp)
                    nuc_mask, cyto_mask = self.reconcile_nuclear_and_cytoplasm_masks(
                        nuc_mask, explicit_mask
                    )
                else:
                    nuc_mask = explicit_mask
                    cyto_mask = (
                        self._expand_nuclear_to_cytoplasm(
                            nuc_mask, expand_radius, mode=expansion_mode, membrane_image=None
                        ).astype(np.uint32)
                        if expand_radius > 0
                        else None
                    )
            else:
                has_membrane = (
                    image.ndim == 3
                    and membrane_channel is not None
                    and 0 <= int(membrane_channel) < image.shape[0]
                    and int(membrane_channel) != nuc_idx
                )
                mem_raw: Optional[np.ndarray] = None
                mem_ch: Optional[np.ndarray] = None
                if has_membrane:
                    assert membrane_channel is not None
                    mem_idx_val = int(membrane_channel)
                    mem_raw = np.asarray(image[mem_idx_val])
                    mem_ch = _prep_channel(mem_raw, mem_idx_val, 1)
                elif use_all_channels and image.ndim == 3 and image.shape[0] >= 2:
                    other_indices = [i for i in range(image.shape[0]) if i != nuc_idx]
                    if other_indices:
                        mem_raw = np.max(
                            np.stack([np.asarray(image[i]) for i in other_indices], axis=0),
                            axis=0,
                        )
                        mem_ch = np.max(
                            np.stack(
                                [_prep_channel(np.asarray(image[i]), i) for i in other_indices], axis=0
                            ),
                            axis=0,
                        )

                has_wc_pass = mem_ch is not None
                if skip_nuclear and has_wc_pass:
                    nuc_mask = np.zeros((h, w), dtype=np.uint32)
                else:
                    # Multiplexed CellSAM channel ordering: (blank, nuclear, whole-cell)
                    nuc_comp = np.stack([blank_ch, nuc_ch, blank_ch], axis=-1)
                    iris_log(
                        "IRIS-Viewer",
                        "Segmentation",
                        f"CellSAM nuclear pass (shape={nuc_comp.shape}, "
                        f"device={actual_device}, wsi={use_wsi})...",
                    )
                    nuc_mask = _run_cellsam_pass(nuc_comp)

                if has_wc_pass:
                    # Multiplexed CellSAM channel ordering: (blank, nuclear, whole-cell)
                    wc_comp = np.stack([blank_ch, nuc_ch, mem_ch], axis=-1)
                    iris_log(
                        "IRIS-Viewer",
                        "Segmentation",
                        f"CellSAM whole-cell pass (shape={wc_comp.shape}, "
                        f"device={actual_device}, wsi={use_wsi})...",
                    )
                    wc_mask = _run_cellsam_pass(wc_comp)
                    if not skip_nuclear:
                        nuc_mask, cyto_mask = self.reconcile_nuclear_and_cytoplasm_masks(
                            nuc_mask, wc_mask
                        )
                    else:
                        cyto_mask = wc_mask
                else:
                    cyto_mask = (
                        self._expand_nuclear_to_cytoplasm(
                            nuc_mask,
                            expand_radius,
                            mode=expansion_mode,
                            membrane_image=mem_raw,
                        ).astype(np.uint32)
                        if expand_radius > 0
                        else None
                    )

            n_nuc = int((np.unique(nuc_mask) > 0).sum())
            n_cyto = int((np.unique(cyto_mask) > 0).sum()) if cyto_mask is not None else 0
            iris_log(
                "IRIS-Viewer",
                "Segmentation",
                f"CellSAM complete in {time.perf_counter() - t0:.2f}s "
                f"(N={n_nuc} nuclear, {n_cyto} cytoplasm)",
            )
            return {
                "nuclear": nuc_mask,
                "cytoplasm": cyto_mask,
            }
        finally:
            if actual_device.startswith("cuda"):
                try:
                    import torch

                    if hasattr(torch, "cuda") and torch.cuda.is_available():
                        torch.cuda.empty_cache()
                except Exception:
                    pass
            gc.collect()
