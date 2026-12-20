"""Cellpose segmentation backend for nuclear and whole-cell masks.

- Supports Cellpose v4 (cpsam_v2, cpsam, cpdino) and legacy v3 APIs
- Performs optional two-pass nuclear + membrane whole-cell reconciliation
"""
from __future__ import annotations

import gc
import inspect
import os
import sys
import time
import warnings
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np

from iris_common.logging import iris_log, log_warn

from .base import (
    SegmentationBackend,
    _should_fallback_paravirtual_mps,
    configure_segmentation_env,
    has_modules,
    is_transient_network_error,
    lookup_channel_norm_limits,
    resolve_segmentation_device,
)

warnings.filterwarnings("ignore", message=".*Sparse invariant checks.*")
warnings.filterwarnings("ignore", message=".*channels argument is deprecated.*")
warnings.filterwarnings("ignore", message=".*model_type argument is not used.*")

_RETRY_BACKOFFS = (2.0, 4.0)
_LEGACY_V3_MODELS = ("cyto3", "cyto2", "cyto", "nuclei")
_NON_DEVICE_ERRORS = (
    ImportError,
    ModuleNotFoundError,
    NameError,
    FileNotFoundError,
    ValueError,
    TypeError,
)


def _is_mock_object(obj: Any) -> bool:
    """Return True when *obj* appears to be a ``unittest.mock`` test double."""
    return obj is not None and (
        getattr(obj, "_mock_name", None) is not None
        or type(obj).__module__.startswith("unittest.mock")
    )


def _is_real_cellpose_module(models_mod: Any) -> bool:
    """Return True when *models_mod* is the real installed ``cellpose.models`` module."""
    if _is_mock_object(models_mod):
        return False
    cls = getattr(models_mod, "CellposeModel", None)
    if cls is None or _is_mock_object(cls):
        return False
    return getattr(models_mod, "__file__", None) is not None and (
        getattr(cls, "__module__", "") or ""
    ).startswith("cellpose")


def _is_cpdino_model(name: str) -> bool:
    """Return True when *name* refers to a Cellpose DINOv3 model."""
    return str(name or "").strip().lower().startswith("cpdino")


def _select_v4_model(model_names: Any) -> str:
    """Select the default Cellpose v4 model, filtering cpdino unless dinov3 is installed."""
    if model_names is None:
        return "cpsam_v2"
    candidates = [str(m) for m in model_names]
    if not has_modules("dinov3"):
        candidates = [m for m in candidates if not _is_cpdino_model(m)]
    if "cpsam_v2" in candidates:
        return "cpsam_v2"
    if "cpsam" in candidates:
        return "cpsam"
    if candidates:
        return candidates[0]
    return "cpsam_v2"


def _maybe_raise_cpdino_error(exc: Exception, model_type: str) -> None:
    """Raise a clear RuntimeError if *exc* stems from missing dinov3 on a cpdino model."""
    if _is_cpdino_model(model_type) and "dinov3" in str(exc).lower():
        raise RuntimeError(
            f"Cellpose model '{model_type}' requires the optional 'dinov3' package. "
            f"Select 'cpsam_v2' or install dinov3 (see README Segmentation Setup)."
        ) from exc


def _default_cellpose_model_type() -> str:
    """Return the default Cellpose model name for the installed v4 or v3 API."""
    try:
        configure_segmentation_env()
        from cellpose import models

        sig = inspect.signature(models.CellposeModel.eval)
        if "channel_axis" in sig.parameters:
            return _select_v4_model(getattr(models, "MODEL_NAMES", None))
        return "cyto3"
    except Exception:
        return "cpsam_v2"


def _resolve_torch_device(torch_mod: Any, req_device: str) -> tuple[Any, bool, str]:
    """Resolve requested compute device to an available PyTorch device tuple."""
    raw_req = str(req_device or "").strip().lower()
    if not raw_req or raw_req == "auto":
        norm_req = resolve_segmentation_device("auto")
    elif "cpu" in raw_req:
        norm_req = "cpu"
    elif "cuda" in raw_req:
        norm_req = "cuda"
    elif "mps" in raw_req:
        norm_req = "mps"
    else:
        norm_req = resolve_segmentation_device("auto")
    device_fn = getattr(torch_mod, "device", lambda name: name)
    if norm_req == "mps":
        if _should_fallback_paravirtual_mps(torch_mod):
            log_warn(
                "IRIS-Viewer",
                "Segmentation",
                "Detected virtualized macOS Metal GPU (Apple Paravirtual); "
                "falling back to CPU for Cellpose.",
            )
            return device_fn("cpu"), False, "cpu"
        mps_mod = getattr(getattr(torch_mod, "backends", None), "mps", None)
        if mps_mod is None or mps_mod.is_available():
            return device_fn("mps"), True, "mps"
        return device_fn("cpu"), False, "cpu"
    if norm_req == "cuda":
        cuda_mod = getattr(torch_mod, "cuda", None)
        if cuda_mod is None or cuda_mod.is_available():
            return device_fn("cuda"), True, "cuda"
        return device_fn("cpu"), False, "cpu"
    return device_fn("cpu"), False, "cpu"


class CellposeBackend(SegmentationBackend):
    """Cellpose segmentation backend supporting nuclear and whole-cell dual passes.

    - Supports Cellpose v4 (``channel_axis`` + ``pretrained_model``) and v3
    - Reconciles 2-channel whole-cell cytoplasm IDs to nuclei when membrane is given
    """

    name = "Cellpose"
    supports_cytoplasm = True

    def __init__(self) -> None:
        self._cached_model_cyto = None
        self._cached_device = None
        self._cached_cyto_type = None

    def is_available(self) -> bool:
        """Return True when ``cellpose`` and ``torch`` are importable."""
        return has_modules("cellpose", "torch")

    def get_default_params(self) -> Dict[str, Any]:
        """Return default Cellpose parameters for UI and pipeline steps."""
        return {
            "model_type": _default_cellpose_model_type(),
            "diameter": None,
            "flow_threshold": 0.4,
            "cellprob_threshold": 0.0,
            "tile_overlap": 0.1,
            "resample": True,
            "augment": False,
            "niter": None,
            "min_size": 15,
            "max_size_fraction": 0.4,
            "batch_size": 8,
            "bsize": None,
            "stitch_threshold": 0.0,
            "cellpose_normalize": True,
            "pre_normalize_clip": False,
            "gaussian_sigma": 0.0,
            "norm_pmin": 1.0,
            "norm_pmax": 99.8,
            "min_cell_area": 0,
            "max_cell_area": 0,
            "expand_radius": 0,
            "expansion_mode": "distance",
            "extra_kwargs": {},
        }

    def _build_model(
        self,
        models_mod: Any,
        torch_device: Any,
        use_gpu: bool,
        model_type: str,
        is_v4: bool,
    ) -> Any:
        configure_segmentation_env()
        raw_mt = str(model_type or ("cpsam_v2" if is_v4 else "cyto3")).strip()
        expanded_mt = os.path.expanduser(raw_mt)
        try:
            explicit_exists = os.path.exists(expanded_mt)
        except OSError:
            explicit_exists = False
        if explicit_exists:
            return models_mod.CellposeModel(
                gpu=use_gpu, device=torch_device, pretrained_model=expanded_mt
            )

        if _is_cpdino_model(raw_mt) and not has_modules("dinov3"):
            raise RuntimeError(
                f"Cellpose model '{raw_mt}' requires the optional 'dinov3' package. "
                f"Select 'cpsam_v2' or install dinov3 (see README Segmentation Setup)."
            )

        raw_dirs = []
        env_dir = os.environ.get("CELLPOSE_LOCAL_MODELS_PATH") or getattr(
            models_mod, "CELLPOSE_LOCAL_MODELS_PATH", None
        )
        if env_dir:
            raw_dirs.append(Path(os.path.expanduser(str(env_dir))))
        model_dir = getattr(models_mod, "MODEL_DIR", None)
        if model_dir is not None:
            raw_dirs.append(Path(os.path.expanduser(str(model_dir))))
        raw_dirs.append(Path.home() / ".cache" / "iris" / "cellpose")
        raw_dirs.append(Path.home() / ".cellpose" / "models")

        local_dirs = []
        seen_dirs = set()
        for d in raw_dirs:
            key = str(d)
            if key not in seen_dirs:
                seen_dirs.add(key)
                local_dirs.append(d)

        local_weight_path: Optional[Path] = None
        for d in local_dirs:
            cand = d / raw_mt
            try:
                if cand.is_file() and cand.stat().st_size > 0:
                    local_weight_path = cand
                    break
            except OSError:
                continue

        is_real_cp = _is_real_cellpose_module(models_mod)
        pretrained_arg = raw_mt
        model_names = getattr(models_mod, "MODEL_NAMES", None)
        if is_v4:
            if local_weight_path is not None and (
                is_real_cp
                or model_names is None
                or raw_mt not in model_names
                or model_dir is not None
            ):
                pretrained_arg = str(local_weight_path)
            elif model_names is not None and raw_mt in model_names:
                pretrained_arg = raw_mt
            elif raw_mt in _LEGACY_V3_MODELS:
                fallback_mt = _select_v4_model(model_names)
                log_warn(
                    "IRIS-Viewer",
                    "Segmentation",
                    f"Cellpose v4 does not include legacy v3 model '{raw_mt}'; "
                    f"mapping to '{fallback_mt}'.",
                )
                pretrained_arg = fallback_mt
            elif model_names is not None and len(model_names) > 0:
                fallback_mt = _select_v4_model(model_names)
                log_warn(
                    "IRIS-Viewer",
                    "Segmentation",
                    f"Cellpose v4 model '{raw_mt}' was not found; falling back to '{fallback_mt}'.",
                )
                pretrained_arg = fallback_mt

        def _instantiate_model() -> Any:
            if is_v4:
                return models_mod.CellposeModel(
                    gpu=use_gpu, device=torch_device, pretrained_model=pretrained_arg
                )
            if local_weight_path is not None and is_real_cp:
                return models_mod.CellposeModel(
                    gpu=use_gpu,
                    device=torch_device,
                    pretrained_model=str(local_weight_path),
                )
            return models_mod.CellposeModel(
                gpu=use_gpu, device=torch_device, model_type=raw_mt
            )

        if local_weight_path is not None:
            return _instantiate_model()

        max_attempts = len(_RETRY_BACKOFFS) + 1
        for attempt in range(max_attempts):
            try:
                return _instantiate_model()
            except Exception as exc:
                if attempt >= len(_RETRY_BACKOFFS) or not is_transient_network_error(exc):
                    raise
                delay = _RETRY_BACKOFFS[attempt]
                log_warn(
                    "IRIS-Viewer",
                    "Segmentation",
                    f"Cellpose '{raw_mt}' download failed ({exc}); "
                    f"retrying in {delay:.1f}s ({attempt + 1}/{len(_RETRY_BACKOFFS)}).",
                )
                time.sleep(delay)
        return _instantiate_model()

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
        """Segment nuclei and optional whole-cell cytoplasm using Cellpose.

        - Supports v4/v3 APIs, local/custom weights, and MPS-to-CPU fallback
        - Runs dual nuclear + whole-cell passes when a membrane channel is set
        """
        configure_segmentation_env()

        import torch
        from cellpose import models

        if image.ndim < 2 or image.shape[-2] == 0 or image.shape[-1] == 0:
            shape = image.shape[-2:] if image.ndim >= 2 else (0, 0)
            return {"nuclear": np.zeros(shape, dtype=np.uint32), "cytoplasm": None}
        if image.ndim > 3:
            raise ValueError(f"Expected 2D or 3D image, got shape {image.shape}.")

        sig = inspect.signature(models.CellposeModel.eval)
        is_v4 = "channel_axis" in sig.parameters
        model_names = getattr(models, "MODEL_NAMES", None)
        default_mt = _select_v4_model(model_names) if is_v4 else "cyto3"

        model_type = str(kwargs.get("model_type") or default_mt).strip()
        flow_threshold = float(kwargs.get("flow_threshold", 0.4))
        cellprob_threshold = float(kwargs.get("cellprob_threshold", 0.0))
        raw_overlap = kwargs.get("tile_overlap", 0.1)
        tile_overlap = float(
            np.clip(float(0.1 if raw_overlap is None else raw_overlap), 0.05, 0.5)
        )
        resample = bool(kwargs.get("resample", True))
        augment = bool(kwargs.get("augment", False))
        raw_niter = kwargs.get("niter", None)
        niter = int(raw_niter) if (raw_niter is not None and int(raw_niter) > 0) else None
        raw_min_size = kwargs.get("min_size", 15)
        min_size = 15 if raw_min_size is None else max(0, int(raw_min_size))
        max_size_fraction = float(kwargs.get("max_size_fraction", 0.4))
        batch_size = max(1, int(kwargs.get("batch_size", 8) or 8))
        raw_bsize = kwargs.get("bsize", None)
        bsize = int(raw_bsize) if (raw_bsize is not None and int(raw_bsize) > 0) else None
        stitch_threshold = float(kwargs.get("stitch_threshold", 0.0) or 0.0)
        cellpose_normalize = bool(kwargs.get("cellpose_normalize", True))
        pre_normalize_clip = bool(kwargs.get("pre_normalize_clip", False))
        skip_nuclear = bool(kwargs.get("skip_nuclear", False))
        require_nuclear_match = bool(kwargs.get("require_nuclear_match", True))
        gaussian_sigma = float(kwargs.get("gaussian_sigma", 0.0))
        norm_pmin = kwargs.get("norm_pmin", 1.0)
        norm_pmax = kwargs.get("norm_pmax", 99.8)
        min_cell_area = int(kwargs.get("min_cell_area", 0) or 0)
        max_cell_area = int(kwargs.get("max_cell_area", 0) or 0)
        expand_radius = int(expand_radius or 0)
        expansion_mode = str(kwargs.get("expansion_mode", "distance"))
        extra_kw = self._parse_extra_kwargs(kwargs.get("extra_kwargs"))

        if diameter is not None and diameter <= 0:
            diameter = None

        torch_device, use_gpu, actual_device = _resolve_torch_device(torch, device)

        if image.ndim == 3:
            nuc_idx = max(0, min(int(nuclear_channel), image.shape[0] - 1))
            has_membrane = (
                membrane_channel is not None
                and 0 <= int(membrane_channel) < image.shape[0]
                and int(membrane_channel) != nuc_idx
            )
            mem_idx = int(membrane_channel) if has_membrane else None
        else:
            nuc_idx = 0
            has_membrane = False
            mem_idx = None

        if (
            self._cached_model_cyto is None
            or self._cached_cyto_type != model_type
            or self._cached_device != actual_device
        ):
            try:
                self._cached_model_cyto = self._build_model(
                    models, torch_device, use_gpu, model_type, is_v4
                )
            except _NON_DEVICE_ERRORS as exc:
                _maybe_raise_cpdino_error(exc, model_type)
                raise
            except Exception as exc:
                _maybe_raise_cpdino_error(exc, model_type)
                if actual_device == "mps":
                    log_warn(
                        "IRIS-Viewer",
                        "Segmentation",
                        f"Cellpose MPS init failed ({exc}), falling back to CPU.",
                    )
                    torch_device, use_gpu, actual_device = _resolve_torch_device(torch, "cpu")
                    self._cached_model_cyto = self._build_model(
                        models, torch_device, use_gpu, model_type, is_v4
                    )
                else:
                    raise
            self._cached_cyto_type = model_type
            self._cached_device = actual_device

        norm_limits_raw = kwargs.get("norm_limits")
        eff_pmin = norm_pmin if pre_normalize_clip else None
        eff_pmax = norm_pmax if pre_normalize_clip else None
        mem_raw = np.asarray(image[mem_idx]) if (has_membrane and mem_idx is not None) else None
        nuc_raw = np.asarray(image[nuc_idx] if image.ndim == 3 else image)
        nuc_lim = lookup_channel_norm_limits(
            norm_limits_raw, nuc_idx, nuc_idx=nuc_idx, mem_idx=mem_idx, fallback_slot=0
        )
        mem_lim = (
            lookup_channel_norm_limits(
                norm_limits_raw, mem_idx, nuc_idx=nuc_idx, mem_idx=mem_idx, fallback_slot=1
            )
            if mem_idx is not None
            else None
        )
        nuc_proc = self._preprocess_channel(
            nuc_raw,
            gaussian_sigma=gaussian_sigma,
            norm_pmin=eff_pmin,
            norm_pmax=eff_pmax,
            norm_limits=nuc_lim,
            clip=bool(pre_normalize_clip),
        )

        eff_cp_norm = False if (nuc_lim is not None or pre_normalize_clip) else cellpose_normalize
        base_eval_kw: Dict[str, Any] = {
            "diameter": diameter,
            "flow_threshold": flow_threshold,
            "cellprob_threshold": cellprob_threshold,
            "batch_size": batch_size,
            "tile_overlap": tile_overlap,
            "resample": resample,
            "augment": augment,
            "niter": niter,
            "min_size": min_size,
            "max_size_fraction": max_size_fraction,
            "bsize": bsize,
            "stitch_threshold": stitch_threshold,
            "normalize": eff_cp_norm,
        }
        base_eval_kw.update(extra_kw)

        backbone_name = str(getattr(self._cached_model_cyto, "backbone", "") or "").lower()
        mt_lower = model_type.lower()
        is_cpsam_model = (
            mt_lower.startswith("cpsam")
            or backbone_name == "sam_vitl"
            or (is_v4 and mt_lower in _LEGACY_V3_MODELS)
        )
        if is_cpsam_model and base_eval_kw.get("bsize") is not None:
            try:
                eff_bsize = int(base_eval_kw["bsize"])
            except Exception:
                eff_bsize = 256
            if eff_bsize != 256:
                log_warn(
                    "IRIS-Viewer",
                    "Segmentation",
                    f"Cellpose '{model_type}' requires bsize=256 (got {eff_bsize}); "
                    f"clamping to 256.",
                )
                base_eval_kw["bsize"] = 256

        def _filter_eval_kw(model_obj: Any, raw_kw: Dict[str, Any]) -> Dict[str, Any]:
            eval_sig = inspect.signature(model_obj.eval)
            if any(
                p.kind == inspect.Parameter.VAR_KEYWORD
                for p in eval_sig.parameters.values()
            ):
                return dict(raw_kw)
            accepted = set(eval_sig.parameters.keys())
            return {k: v for k, v in raw_kw.items() if k in accepted}

        prev_num_threads: Optional[int] = None
        get_threads_fn = getattr(torch, "get_num_threads", None)
        set_threads_fn = getattr(torch, "set_num_threads", None)

        def _ensure_cpu_threads() -> None:
            nonlocal prev_num_threads
            # macOS and Windows link duplicate OpenMP runtimes (PyTorch + conda), risking crashes above 1 thread.
            if (
                actual_device == "cpu"
                and sys.platform not in ("darwin", "win32")
                and prev_num_threads is None
                and os.environ.get("IRIS_DATA_DIR", "").find("iris_ci") < 0
                and callable(get_threads_fn)
                and callable(set_threads_fn)
            ):
                try:
                    curr_t = get_threads_fn()
                    if isinstance(curr_t, int):
                        target_t = min(4, os.cpu_count() or 1)
                        if target_t != curr_t:
                            prev_num_threads = curr_t
                            set_threads_fn(target_t)
                except Exception:
                    pass

        def _eval_and_filter(eval_img: np.ndarray, eval_kw: Dict[str, Any]) -> np.ndarray:
            nonlocal torch_device, use_gpu, actual_device
            _ensure_cpu_threads()
            call_kw = _filter_eval_kw(self._cached_model_cyto, eval_kw)
            try:
                res = self._cached_model_cyto.eval(eval_img, **call_kw)
            except _NON_DEVICE_ERRORS as exc:
                _maybe_raise_cpdino_error(exc, model_type)
                raise
            except Exception as exc:
                _maybe_raise_cpdino_error(exc, model_type)
                if actual_device == "mps":
                    log_warn(
                        "IRIS-Viewer",
                        "Segmentation",
                        f"Cellpose MPS eval failed ({exc}), retrying on CPU...",
                    )
                    torch_device, use_gpu, actual_device = _resolve_torch_device(torch, "cpu")
                    self._cached_model_cyto = self._build_model(
                        models, torch_device, use_gpu, model_type, is_v4
                    )
                    self._cached_device = actual_device
                    _ensure_cpu_threads()
                    call_kw = _filter_eval_kw(self._cached_model_cyto, eval_kw)
                    res = self._cached_model_cyto.eval(eval_img, **call_kw)
                else:
                    raise

            raw_masks = res[0] if isinstance(res, tuple) else res
            if raw_masks is None:
                raw_masks = np.zeros(nuc_raw.shape, dtype=np.uint32)
            raw_masks = np.asarray(raw_masks)
            if raw_masks.ndim > 2:
                raw_masks = np.squeeze(raw_masks)
            filtered = self._filter_mask_by_area(
                raw_masks, min_area=min_cell_area, max_area=max_cell_area
            )
            return filtered.astype(np.uint32)

        t0 = time.perf_counter()
        try:
            can_run_wc = (model_type != "nuclei") or (is_v4 and skip_nuclear)
            run_wc_pass = has_membrane and can_run_wc and mem_raw is not None
            if (skip_nuclear or not require_nuclear_match) and run_wc_pass:
                nuc_masks_u32 = np.zeros(nuc_raw.shape, dtype=np.uint32)
            else:
                nuc_eval_kw = dict(base_eval_kw)
                if not is_v4:
                    nuc_eval_kw["channels"] = [0, 0]

                iris_log(
                    "IRIS-Viewer",
                    "Segmentation",
                    f"Cellpose '{model_type}' nuclear pass "
                    f"(shape={nuc_proc.shape}, device={actual_device})...",
                )
                nuc_masks_u32 = _eval_and_filter(nuc_proc, nuc_eval_kw)

            if run_wc_pass:
                mem_proc = self._preprocess_channel(
                    mem_raw,
                    gaussian_sigma=gaussian_sigma,
                    norm_pmin=eff_pmin,
                    norm_pmax=eff_pmax,
                    norm_limits=mem_lim,
                    clip=bool(pre_normalize_clip),
                )
                wc_img = np.stack([mem_proc, nuc_proc], axis=0 if is_v4 else -1)
                wc_eval_kw = dict(base_eval_kw)
                wc_eval_kw["normalize"] = (
                    False
                    if ((nuc_lim is not None and mem_lim is not None) or pre_normalize_clip)
                    else cellpose_normalize
                )
                if is_v4:
                    wc_eval_kw["channel_axis"] = 0
                else:
                    wc_eval_kw["channels"] = [1, 2]

                iris_log(
                    "IRIS-Viewer",
                    "Segmentation",
                    f"Cellpose '{model_type}' whole-cell pass "
                    f"(shape={wc_img.shape}, device={actual_device})...",
                )
                cyto_masks_u32 = _eval_and_filter(wc_img, wc_eval_kw)
                if not skip_nuclear and require_nuclear_match:
                    nuc_masks_u32, cyto_masks_u32 = (
                        self.reconcile_nuclear_and_cytoplasm_masks(
                            nuc_masks_u32, cyto_masks_u32
                        )
                    )
                result = {"nuclear": nuc_masks_u32, "cytoplasm": cyto_masks_u32}
            else:
                cyto_masks_u32 = (
                    self._expand_nuclear_to_cytoplasm(
                        nuc_masks_u32,
                        expand_radius,
                        mode=expansion_mode,
                        membrane_image=mem_raw,
                    ).astype(np.uint32)
                    if expand_radius > 0
                    else None
                )
                result = {"nuclear": nuc_masks_u32, "cytoplasm": cyto_masks_u32}

            n_nuc = int((np.unique(nuc_masks_u32) > 0).sum())
            n_cyto = (
                int((np.unique(result["cytoplasm"]) > 0).sum())
                if result["cytoplasm"] is not None
                else 0
            )
            iris_log(
                "IRIS-Viewer",
                "Segmentation",
                f"Cellpose '{model_type}' complete in {time.perf_counter() - t0:.2f}s "
                f"(N={n_nuc} nuclear, {n_cyto} cytoplasm)",
            )

        finally:
            if prev_num_threads is not None and callable(set_threads_fn):
                try:
                    set_threads_fn(prev_num_threads)
                except Exception:
                    pass
            if use_gpu:
                if actual_device == "mps" and hasattr(torch, "mps"):
                    torch.mps.empty_cache()
                elif actual_device == "cuda" and hasattr(torch, "cuda"):
                    torch.cuda.empty_cache()
            gc.collect()

        return result
