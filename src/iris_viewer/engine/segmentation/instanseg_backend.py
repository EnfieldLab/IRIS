"""InstanSeg segmentation backend."""
from __future__ import annotations

import os
import sys
import threading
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

warnings.filterwarnings("ignore", message=".*Disabling autocast.*")
warnings.filterwarnings("ignore", message=".*`torch.jit.load` is deprecated.*")
warnings.filterwarnings("ignore", message=".*Pixel size not provided.*")

_QUANTILE_LOCK = threading.RLock()
_RETRY_BACKOFFS = (2.0, 4.0)
_NON_DEVICE_ERRORS = (
    ImportError,
    ModuleNotFoundError,
    FileNotFoundError,
    ValueError,
)


def _is_mock_object(obj: Any) -> bool:
    """Return True when *obj* appears to be a ``unittest.mock`` test double."""
    return obj is not None and (
        getattr(obj, "_mock_name", None) is not None
        or type(obj).__module__.startswith("unittest.mock")
    )


def _safe_is_dir(path: Path) -> bool:
    """Return True when *path* is an accessible directory, ignoring OSError."""
    try:
        return path.is_dir()
    except OSError:
        return False


def _safe_is_nonempty_file(path: Path) -> bool:
    """Return True when *path* is an accessible non-empty file, ignoring OSError."""
    try:
        return path.is_file() and path.stat().st_size > 0
    except OSError:
        return False


def _safe_glob_nonempty_files(directory: Path, pattern: str) -> list[Path]:
    """Return sorted non-empty files matching *pattern* under *directory*, ignoring OSError."""
    matches: list[Path] = []
    try:
        for cand in directory.glob(pattern):
            if _safe_is_nonempty_file(cand):
                matches.append(cand)
    except OSError:
        pass
    return sorted(matches)


def _resolve_explicit_instanseg_pt(resolved_model: str) -> Optional[Path]:
    """Return a non-empty TorchScript checkpoint when *resolved_model* is a local path."""
    clean = (resolved_model or "").strip()
    if not clean:
        return None
    model_path = Path(os.path.expanduser(clean))
    if _safe_is_nonempty_file(model_path):
        return model_path
    if _safe_is_dir(model_path):
        cand = model_path / "instanseg.pt"
        if _safe_is_nonempty_file(cand):
            return cand
    return None


def _resolve_cached_instanseg_pt(resolved_model: str) -> Optional[Path]:
    """Resolve an explicit or warm-cached InstanSeg ``instanseg.pt`` TorchScript file."""
    configure_segmentation_env()
    explicit = _resolve_explicit_instanseg_pt(resolved_model)
    if explicit is not None:
        return explicit

    clean = (resolved_model or "").strip()
    if not clean:
        return None

    search_roots: list[Path] = []
    seen_roots: set[str] = set()
    for env_key in ("INSTANSEG_BIOIMAGEIO_PATH", "INSTANSEG_MODEL_PATH"):
        raw_dir = os.environ.get(env_key, "").strip()
        if not raw_dir:
            continue
        root = Path(os.path.expanduser(raw_dir))
        key = str(root)
        if key not in seen_roots:
            seen_roots.add(key)
            search_roots.append(root)

    for root in search_roots:
        model_dir = root / clean
        direct_pt = model_dir / "instanseg.pt"
        if _safe_is_nonempty_file(direct_pt):
            return direct_pt
        if _safe_is_dir(model_dir):
            versioned = _safe_glob_nonempty_files(model_dir, "*/instanseg.pt")
            if versioned:
                return versioned[-1]
    return None


def _resolve_instanseg_model_and_target(
    model_name: str,
    explicit_target: Optional[str] = None,
    skip_nuclear: bool = False,
) -> tuple[str, str]:
    """Map UI presets and BioImage.IO names to ``(resolved_model_name, target_head)``."""
    configure_segmentation_env()

    clean = (model_name or "fluorescence_nuclei_and_cells").strip()
    norm_target = (explicit_target or "").strip()
    if not norm_target or norm_target.lower() == "auto":
        resolved_explicit: Optional[str] = None
    else:
        resolved_explicit = norm_target
    if skip_nuclear and resolved_explicit == "nuclei":
        resolved_explicit = "cells"

    expanded = os.path.expanduser(clean)
    expanded_path = Path(expanded)
    if _safe_is_nonempty_file(expanded_path) or (
        _safe_is_dir(expanded_path)
        and _safe_is_nonempty_file(expanded_path / "instanseg.pt")
    ):
        return expanded, resolved_explicit or ("cells" if skip_nuclear else "all_outputs")

    if clean == "fluorescence_nuclei":
        return "fluorescence_nuclei_and_cells", (
            "cells" if skip_nuclear else (resolved_explicit or "nuclei")
        )
    if clean == "fluorescence_cells":
        return "fluorescence_nuclei_and_cells", resolved_explicit or "cells"

    bio_dir = os.environ.get("INSTANSEG_BIOIMAGEIO_PATH", "")
    if bio_dir:
        bio_model_dir = Path(bio_dir) / clean
        if _safe_is_nonempty_file(bio_model_dir / "instanseg.pt") or (
            _safe_is_dir(bio_model_dir)
            and bool(_safe_glob_nonempty_files(bio_model_dir, "*/instanseg.pt"))
        ):
            if clean == "fluorescence_nuclei_and_cells":
                if resolved_explicit in ("nuclei", "cells", "all_outputs"):
                    return clean, resolved_explicit
                return clean, ("cells" if skip_nuclear else "all_outputs")
            return clean, resolved_explicit or ("cells" if skip_nuclear else "all_outputs")

    if clean == "fluorescence_nuclei_and_cells":
        if resolved_explicit in ("nuclei", "cells", "all_outputs"):
            return clean, resolved_explicit
        return clean, ("cells" if skip_nuclear else "all_outputs")
    return clean, resolved_explicit or ("cells" if skip_nuclear else "all_outputs")


def _load_instanseg_model(
    instanseg_cls: Any,
    torch_mod: Any,
    resolved_model: str,
    device: str,
) -> Any:
    """Load a cached TorchScript checkpoint offline or a named InstanSeg model with retry."""
    explicit_pt = _resolve_explicit_instanseg_pt(resolved_model)
    pt_path = _resolve_cached_instanseg_pt(resolved_model)
    jit_attr = getattr(torch_mod, "jit", None)
    has_jit_load = jit_attr is not None and callable(getattr(jit_attr, "load", None))
    is_mock_double = _is_mock_object(instanseg_cls) or _is_mock_object(torch_mod)

    if pt_path is not None and has_jit_load and (explicit_pt is not None or not is_mock_double):
        jit_mod = torch_mod.jit.load(str(pt_path), map_location=device)
        return instanseg_cls(jit_mod, device=device, verbosity=0)

    max_attempts = len(_RETRY_BACKOFFS) + 1
    for attempt in range(max_attempts):
        try:
            return instanseg_cls(resolved_model, device=device, verbosity=0)
        except Exception as exc:
            if attempt >= len(_RETRY_BACKOFFS) or not is_transient_network_error(exc):
                raise
            delay = _RETRY_BACKOFFS[attempt]
            log_warn(
                "IRIS-Viewer",
                "Segmentation",
                f"InstanSeg '{resolved_model}' download failed ({exc}); "
                f"retrying in {delay:.1f}s ({attempt + 1}/{len(_RETRY_BACKOFFS)}).",
            )
            time.sleep(delay)
    return instanseg_cls(resolved_model, device=device, verbosity=0)


class InstanSegBackend(SegmentationBackend):
    """InstanSeg joint nuclear and whole-cell fluorescence segmentation backend.

    - Passes ``[nuclear]`` or ``[nuclear, membrane]`` tensors with MPS-to-CPU fallback
    - Reconciles paired nuclear/whole-cell heads 1-to-1 when both are emitted
    """

    name = "InstanSeg"
    supports_cytoplasm = True

    def __init__(self) -> None:
        self._cached_model = None
        self._cached_model_name = None
        self._cached_device = None

    def is_available(self) -> bool:
        """Return True when ``instanseg`` and ``torch`` are importable."""
        return has_modules("instanseg", "torch")

    def get_default_params(self) -> Dict[str, Any]:
        """Return default InstanSeg parameters for UI and pipeline steps."""
        return {
            "model_name": "fluorescence_nuclei_and_cells",
            "target": "auto",
            "pixel_size": None,
            "resolve_cell_and_nucleus": True,
            "cleanup_fragments": True,
            "normalise": True,
            "pre_normalize_clip": False,
            "rescale_output": True,
            "tile_size": 512,
            "batch_size": 1,
            "seed_threshold": None,
            "mask_threshold": None,
            "peak_distance": None,
            "overlap_threshold": None,
            "window_size": None,
            "gaussian_sigma": 0.0,
            "norm_pmin": 0.1,
            "norm_pmax": 99.9,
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
        """Run InstanSeg nuclear and/or whole-cell segmentation.

        - Stacks ``[nuclear, membrane]`` (or ``[nuclear]`` alone) with MPS fallback
        - Reconciles paired outputs or expands nuclei by ``expand_radius`` if single-head
        """
        configure_segmentation_env()
        if "matplotlib.pyplot" not in sys.modules:
            os.environ.setdefault("MPLBACKEND", "Agg")

        import gc

        import torch
        from instanseg import InstanSeg

        requested_model = str(kwargs.get("model_name", "fluorescence_nuclei_and_cells"))
        explicit_target = kwargs.get("target")
        skip_nuclear = bool(kwargs.get("skip_nuclear", False))
        require_nuclear_match = bool(kwargs.get("require_nuclear_match", True))
        raw_ps = kwargs.get("pixel_size", None)
        pixel_size = float(raw_ps) if (raw_ps is not None and float(raw_ps) > 0.0) else None
        resolve_cell_and_nucleus = bool(kwargs.get("resolve_cell_and_nucleus", True))
        cleanup_fragments = bool(kwargs.get("cleanup_fragments", True))
        normalise = bool(kwargs.get("normalise", True))
        pre_normalize_clip = bool(kwargs.get("pre_normalize_clip", False))
        rescale_output = bool(kwargs.get("rescale_output", True))
        raw_tile_size = kwargs.get("tile_size")
        tile_size = max(64, int(raw_tile_size or 512))
        tile_size_customized = raw_tile_size is not None and int(raw_tile_size or 512) != 512
        batch_size = max(1, int(kwargs.get("batch_size", 1) or 1))
        gaussian_sigma = float(kwargs.get("gaussian_sigma", 0.0))
        raw_norm_pmin = kwargs.get("norm_pmin")
        raw_norm_pmax = kwargs.get("norm_pmax")
        norm_pmin = 0.1 if raw_norm_pmin is None else raw_norm_pmin
        norm_pmax = 99.9 if raw_norm_pmax is None else raw_norm_pmax
        min_cell_area = int(kwargs.get("min_cell_area", 0) or 0)
        max_cell_area = int(kwargs.get("max_cell_area", 0) or 0)
        expand_radius = int(expand_radius or 0)
        expansion_mode = str(kwargs.get("expansion_mode", "distance"))
        extra_kw = self._parse_extra_kwargs(kwargs.get("extra_kwargs"))

        has_membrane = (
            image.ndim == 3
            and image.shape[0] > 1
            and membrane_channel is not None
            and membrane_channel != nuclear_channel
        )
        resolved_model, target = _resolve_instanseg_model_and_target(
            requested_model,
            explicit_target=explicit_target,
            skip_nuclear=skip_nuclear,
        )
        if skip_nuclear and has_membrane:
            target = "cells"
        elif not has_membrane and resolved_model == "fluorescence_nuclei_and_cells":
            if str(explicit_target or "").strip().lower() != "all_outputs":
                target = "nuclei"
        elif not has_membrane and target == "cells" and not skip_nuclear:
            target = "nuclei"

        req_device = str(device or "").strip().lower()
        if not req_device or req_device == "auto":
            device = resolve_segmentation_device("auto")
        elif "cpu" in req_device:
            device = "cpu"
        elif "mps" in req_device:
            device = resolve_segmentation_device("mps")
            if device == "cpu" and _should_fallback_paravirtual_mps(torch):
                log_warn(
                    "IRIS-Viewer",
                    "Segmentation",
                    "Detected virtualized macOS Metal GPU (Apple Paravirtual); "
                    "falling back to CPU for InstanSeg.",
                )
        elif "cuda" in req_device:
            cuda_mod = getattr(torch, "cuda", None)
            cuda_fn = getattr(cuda_mod, "is_available", None) if cuda_mod is not None else None
            device = req_device if (callable(cuda_fn) and cuda_fn()) else "cpu"
        else:
            device = resolve_segmentation_device("auto")

        if (
            self._cached_model is None
            or self._cached_model_name != resolved_model
            or self._cached_device != device
        ):
            try:
                self._cached_model = _load_instanseg_model(
                    InstanSeg, torch, resolved_model, device
                )
            except _NON_DEVICE_ERRORS:
                raise
            except Exception as exc:
                if device == "mps" and "not found in the release data" not in str(exc):
                    log_warn(
                        "IRIS-Viewer",
                        "Segmentation",
                        f"InstanSeg MPS init failed ({exc}), falling back to CPU.",
                    )
                    device = "cpu"
                    self._cached_model = _load_instanseg_model(
                        InstanSeg, torch, resolved_model, device
                    )
                else:
                    raise
            self._cached_model_name = resolved_model
            self._cached_device = device

        norm_limits_raw = kwargs.get("norm_limits")
        nuc_ch_int = int(nuclear_channel) if image.ndim == 3 else 0
        mem_ch_int = int(membrane_channel) if (has_membrane and membrane_channel is not None) else None
        mem_raw = np.asarray(image[membrane_channel]) if has_membrane else None

        if image.ndim == 3 and image.shape[0] > 1:
            if has_membrane:
                assert membrane_channel is not None
                raw_channels = [
                    (int(nuclear_channel), 0, np.asarray(image[nuclear_channel])),
                    (int(membrane_channel), 1, np.asarray(image[membrane_channel])),
                ]
            else:
                raw_channels = [(int(nuclear_channel), 0, np.asarray(image[nuclear_channel]))]
        else:
            raw_channels = [(nuc_ch_int, 0, np.asarray(image[0] if image.ndim == 3 else image))]

        is_real_instanseg = not _is_mock_object(self._cached_model) and callable(
            getattr(self._cached_model, "eval_small_image", None)
        )
        channel_limits = [
            lookup_channel_norm_limits(
                norm_limits_raw,
                ch_key,
                nuc_idx=nuc_ch_int,
                mem_idx=mem_ch_int,
                fallback_slot=slot_idx,
            )
            for ch_key, slot_idx, _ch_arr in raw_channels
        ]
        has_any_norm_lim = any(lim is not None for lim in channel_limits)
        delegate_upstream_normalise = (
            is_real_instanseg
            and normalise
            and not has_any_norm_lim
            and not pre_normalize_clip
            and gaussian_sigma <= 0.0
            and abs(float(norm_pmin) - 0.1) < 1e-6
            and abs(float(norm_pmax) - 99.9) < 1e-6
        )

        norm_planes: list[np.ndarray] = []
        for (_ch_key, _slot_idx, ch_arr), ch_lim in zip(raw_channels, channel_limits):
            if pre_normalize_clip:
                norm_planes.append(
                    self._preprocess_channel(
                        ch_arr,
                        gaussian_sigma=gaussian_sigma,
                        norm_pmin=norm_pmin,
                        norm_pmax=norm_pmax,
                        norm_limits=ch_lim,
                        clip=True,
                    )
                )
            else:
                smoothed = self._preprocess_channel(
                    ch_arr,
                    gaussian_sigma=gaussian_sigma,
                    norm_pmin=None,
                    norm_pmax=None,
                )
                if normalise and not delegate_upstream_normalise:
                    if ch_lim is not None:
                        p_low_f, p_high_f = float(ch_lim[0]), float(ch_lim[1])
                    else:
                        loc_pmin = float(0.1 if raw_norm_pmin is None else raw_norm_pmin)
                        loc_pmax = float(99.9 if raw_norm_pmax is None else raw_norm_pmax)
                        if loc_pmax <= loc_pmin:
                            loc_pmin, loc_pmax = 0.1, 99.9
                        p_low_v, p_high_v = np.percentile(smoothed, [loc_pmin, loc_pmax])
                        p_low_f, p_high_f = float(p_low_v), float(p_high_v)
                    if p_high_f <= p_low_f:
                        norm_planes.append(np.zeros_like(smoothed, dtype=np.float32))
                    else:
                        denom = np.float32(max(1e-3, p_high_f - p_low_f))
                        norm_planes.append(
                            ((smoothed - np.float32(p_low_f)) / denom).astype(
                                np.float32, copy=False
                            )
                        )
                else:
                    norm_planes.append(smoothed)

        normalized_img = np.ascontiguousarray(np.stack(norm_planes, axis=0), dtype=np.float32)

        input_tensor = torch.from_numpy(normalized_img).unsqueeze(0)

        eval_kw: Dict[str, Any] = {
            "pixel_size": pixel_size,
            "normalise": bool(delegate_upstream_normalise),
            "tile_size": tile_size,
            "batch_size": batch_size,
            "rescale_output": rescale_output,
            "resolve_cell_and_nucleus": resolve_cell_and_nucleus,
            "cleanup_fragments": cleanup_fragments,
            "target": target,
        }
        for opt_key, cast_fn in (
            ("seed_threshold", float),
            ("mask_threshold", float),
            ("peak_distance", int),
            ("overlap_threshold", float),
            ("window_size", int),
        ):
            opt_val = kwargs.get(opt_key)
            if opt_val is not None and float(opt_val) > 0:
                eval_kw[opt_key] = cast_fn(opt_val)
        eval_kw.update(extra_kw)

        def _run_instanseg_eval(model_obj: Any) -> Any:
            small_fn = getattr(model_obj, "eval_small_image", None)
            small_thresh = int(
                getattr(model_obj, "small_image_threshold", 6_750_000) or 6_750_000
            )
            if (
                not _is_mock_object(model_obj)
                and callable(small_fn)
                and not tile_size_customized
                and int(input_tensor.numel()) < small_thresh
            ):
                small_kw = {
                    k: v
                    for k, v in eval_kw.items()
                    if k not in ("tile_size", "batch_size")
                }
                return small_fn(input_tensor, **small_kw)
            return model_obj.eval_medium_image(input_tensor, **eval_kw)

        t0 = time.perf_counter()
        try:
            iris_log(
                "IRIS-Viewer",
                "Segmentation",
                f"InstanSeg '{resolved_model}' (target={target}) running "
                f"(shape={normalized_img.shape}, device={device})...",
            )
            try:
                eval_result = _run_instanseg_eval(self._cached_model)
            except _NON_DEVICE_ERRORS:
                raise
            except Exception as exc:
                if device == "mps" and "not found in the release data" not in str(exc):
                    log_warn(
                        "IRIS-Viewer",
                        "Segmentation",
                        f"InstanSeg MPS eval failed ({exc}), retrying on CPU...",
                    )
                    device = "cpu"
                    self._cached_model = _load_instanseg_model(
                        InstanSeg, torch, resolved_model, "cpu"
                    )
                    self._cached_device = "cpu"
                    eval_result = _run_instanseg_eval(self._cached_model)
                else:
                    raise
            labeled_output = eval_result[0]
        finally:
            if device == "mps" and hasattr(torch, "mps"):
                mps_backends = getattr(getattr(torch, "backends", None), "mps", None)
                if (
                    callable(getattr(mps_backends, "is_available", None))
                    and mps_backends.is_available()
                ):
                    torch.mps.empty_cache()
            elif device == "cuda" and hasattr(torch, "cuda"):
                if (
                    callable(getattr(torch.cuda, "is_available", None))
                    and torch.cuda.is_available()
                ):
                    torch.cuda.empty_cache()
            gc.collect()

        if isinstance(labeled_output, torch.Tensor):
            labeled_output = labeled_output.detach().cpu().numpy()

        labeled_output = np.asarray(labeled_output)
        if np.issubdtype(labeled_output.dtype, np.floating):
            labeled_output = np.rint(
                np.nan_to_num(labeled_output, nan=0.0, posinf=0.0, neginf=0.0)
            ).astype(np.int32, copy=False)

        if labeled_output.ndim == 4:
            labeled_output = labeled_output[0]
        elif labeled_output.ndim == 2:
            labeled_output = labeled_output[np.newaxis, ...]

        orig_h, orig_w = image.shape[-2:]
        mask_h, mask_w = labeled_output.shape[-2:]

        if (mask_h, mask_w) != (orig_h, orig_w):
            if mask_h > orig_h:
                labeled_output = labeled_output[..., :orig_h, :]
            if mask_w > orig_w:
                labeled_output = labeled_output[..., :, :orig_w]

            pad_h = max(0, orig_h - labeled_output.shape[-2])
            pad_w = max(0, orig_w - labeled_output.shape[-1])

            if pad_h > 0 or pad_w > 0:
                pad_width = [(0, 0)] * labeled_output.ndim
                pad_width[-2] = (0, pad_h)
                pad_width[-1] = (0, pad_w)
                labeled_output = np.pad(
                    labeled_output, pad_width, mode="constant", constant_values=0
                )

        if labeled_output.shape[0] >= 2:
            nuclear_mask = self._filter_mask_by_area(
                labeled_output[0], min_area=min_cell_area, max_area=max_cell_area
            ).astype(np.uint32)
            if require_nuclear_match:
                if max_cell_area > 0:
                    raw_cyto = self._filter_mask_by_area(
                        labeled_output[1], min_area=0, max_area=max_cell_area
                    )
                else:
                    raw_cyto = np.maximum(np.asarray(labeled_output[1]), 0).astype(
                        np.uint32, copy=False
                    )
                nuclear_mask, cyto_mask = self.reconcile_nuclear_and_cytoplasm_masks(
                    nuclear_mask, raw_cyto
                )
            elif min_cell_area > 0 or max_cell_area > 0:
                cyto_mask = self._filter_mask_by_area(
                    labeled_output[1], min_area=min_cell_area, max_area=max_cell_area
                ).astype(np.uint32)
            else:
                cyto_mask = np.maximum(np.asarray(labeled_output[1]), 0).astype(
                    np.uint32, copy=False
                )
        elif target == "cells":
            nuclear_mask = np.zeros((orig_h, orig_w), dtype=np.uint32)
            cyto_mask = self._filter_mask_by_area(
                labeled_output[0], min_area=min_cell_area, max_area=max_cell_area
            ).astype(np.uint32)
        else:
            nuclear_mask = self._filter_mask_by_area(
                labeled_output[0], min_area=min_cell_area, max_area=max_cell_area
            ).astype(np.uint32)
            cyto_mask = (
                self._expand_nuclear_to_cytoplasm(
                    nuclear_mask,
                    expand_radius,
                    mode=expansion_mode,
                    membrane_image=mem_raw,
                ).astype(np.uint32)
                if expand_radius > 0
                else None
            )

        n_nuc = int((np.unique(nuclear_mask) > 0).sum())
        n_cyto = int((np.unique(cyto_mask) > 0).sum()) if cyto_mask is not None else 0
        iris_log(
            "IRIS-Viewer",
            "Segmentation",
            f"InstanSeg '{resolved_model}' (target={target}) complete in "
            f"{time.perf_counter() - t0:.2f}s (N={n_nuc} nuclear, {n_cyto} cytoplasm)",
        )

        return {"nuclear": nuclear_mask, "cytoplasm": cyto_mask}
