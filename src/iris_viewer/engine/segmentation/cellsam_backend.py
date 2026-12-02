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

from .base import SegmentationBackend, has_modules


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

        req_device = str(device or "cpu").strip().lower()
        if req_device == "mps":
            log_warn(
                "IRIS-Viewer",
                "Segmentation",
                "CellSAM is incompatible with MPS; falling back to CPU.",
            )
            actual_device = "cpu"
        elif req_device.startswith("cuda"):
            try:
                import torch

                actual_device = req_device if torch.cuda.is_available() else "cpu"
            except Exception:
                actual_device = "cpu"
        else:
            actual_device = "cpu"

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

        def _prep_channel(ch_arr: np.ndarray) -> np.ndarray:
            if pre_normalize_clip:
                proc = self._preprocess_channel(
                    ch_arr,
                    gaussian_sigma=gaussian_sigma,
                    norm_pmin=norm_pmin,
                    norm_pmax=norm_pmax,
                    clip=True,
                )
                if (
                    norm_pmin is None
                    or norm_pmax is None
                    or float(norm_pmax) <= float(norm_pmin)
                ):
                    p_min = float(np.min(proc))
                    p_max = float(np.max(proc))
                    if p_max > p_min:
                        proc = (proc - p_min) / (p_max - p_min)
                    else:
                        proc = np.zeros_like(proc, dtype=np.float32)
                return np.clip(proc * 255.0, 0, 255).astype(np.uint8)

            return self._preprocess_channel(
                ch_arr,
                gaussian_sigma=gaussian_sigma,
                norm_pmin=None,
                norm_pmax=None,
            )

        nuc_idx = (
            max(0, min(int(nuclear_channel), image.shape[0] - 1))
            if image.ndim == 3
            else 0
        )
        nuc_ch = _prep_channel(np.asarray(image[nuc_idx] if image.ndim == 3 else image))
        blank_ch = np.zeros_like(nuc_ch)

        def get_ch(idx: Optional[int]) -> np.ndarray:
            if idx is not None and image.ndim == 3 and 0 <= int(idx) < image.shape[0]:
                return _prep_channel(np.asarray(image[int(idx)]))
            return np.zeros((h, w), dtype=nuc_ch.dtype)

        seg_kw: Dict[str, Any] = {
            "bbox_threshold": bbox_threshold,
            "normalize": normalize,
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
                            if normalize and callable(norm_fn):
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
                try:
                    raw_mask, _, _ = segment_cellular_image(comp_in, model, **seg_kw)
                except (TypeError, AttributeError, ValueError, IndexError) as exc:
                    msg = str(exc).lower()
                    if any(
                        tok in msg
                        for tok in ("nonetype", "none", "no cell", "no detect", "empty", "zero-size", "0-size", "need at least one array")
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
                    mem_raw = np.asarray(image[int(membrane_channel)])
                    mem_ch = _prep_channel(mem_raw)
                elif use_all_channels and image.ndim == 3 and image.shape[0] >= 2:
                    other_indices = [i for i in range(image.shape[0]) if i != nuc_idx]
                    if other_indices:
                        mem_raw = np.max(
                            np.stack([np.asarray(image[i]) for i in other_indices], axis=0),
                            axis=0,
                        )
                        mem_ch = np.max(
                            np.stack(
                                [_prep_channel(np.asarray(image[i])) for i in other_indices], axis=0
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
