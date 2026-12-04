"""Segmentation backend registry, environment configuration, and headless diagnostics."""
from __future__ import annotations

import os
import sys

if sys.platform in ("darwin", "win32"):
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
    os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("TF_FORCE_GPU_ALLOW_GROWTH", "true")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import gc
import importlib.metadata
import importlib.util
import platform
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from .base import (
    SegmentationBackend,
    configure_segmentation_env,
    has_modules,
    reconcile_nuclear_and_cytoplasm_masks,
    resolve_segmentation_device,
)
from .cellpose_backend import CellposeBackend, _resolve_torch_device
from .cellsam_backend import CellSAMBackend
from .instanseg_backend import InstanSegBackend
from .stardist_backend import (
    StardistBackend,
    _has_stardist_cext,
    _load_stardist_pretrained_safe,
    _prepare_tensorflow_and_keras_env,
)

AVAILABLE_BACKENDS = [
    CellposeBackend,
    StardistBackend,
    CellSAMBackend,
    InstanSegBackend,
]

_VALID_SETUP_MODELS = ("cellpose", "instanseg", "stardist")


__all__ = [
    "SegmentationBackend",
    "reconcile_nuclear_and_cytoplasm_masks",
    "configure_segmentation_env",
    "resolve_segmentation_device",
    "diagnose_segmentation_backends",
    "setup_segmentation_models",
    "CellposeBackend",
    "CellSAMBackend",
    "InstanSegBackend",
    "StardistBackend",
    "AVAILABLE_BACKENDS",
    "get_available_backends",
]


def get_available_backends(only_available: bool = True) -> List[SegmentationBackend]:
    """Return instantiated ``SegmentationBackend`` instances (optionally filtering available)."""
    backends: List[SegmentationBackend] = [cls() for cls in AVAILABLE_BACKENDS]
    if only_available:
        return [b for b in backends if b.is_available()]
    return backends


def _dedup_paths(candidates: Sequence[Optional[Path]]) -> List[Path]:
    """Return existing or candidate ``Path`` objects deduplicated in order."""
    out: List[Path] = []
    seen: set[str] = set()
    for cand in candidates:
        if cand is None:
            continue
        key = str(cand)
        if key not in seen:
            seen.add(key)
            out.append(cand)
    return out


def _get_dist_version(mod_names: Sequence[str], dist_names: Sequence[str]) -> Optional[str]:
    """Return installed package version via metadata without importing heavy packages."""
    if mod_names and all(m in sys.modules and sys.modules[m] is None for m in mod_names):
        return None
    for dist in dist_names:
        try:
            return importlib.metadata.version(dist)
        except importlib.metadata.PackageNotFoundError:
            continue
        except Exception:
            continue
    return None


def _find_package_subdir(pkg_name: str, subdir: str) -> Optional[Path]:
    """Locate a package subdirectory without importing the package."""
    if pkg_name in sys.modules:
        mod = sys.modules[pkg_name]
        if mod is None:
            return None
        mod_file = getattr(mod, "__file__", None)
        if mod_file:
            cand = Path(mod_file).resolve().parent / subdir
            if cand.is_dir():
                return cand
        return None
    try:
        spec = importlib.util.find_spec(pkg_name)
    except (ImportError, ModuleNotFoundError, ValueError):
        return None
    if spec is None or not spec.submodule_search_locations:
        return None
    for loc in spec.submodule_search_locations:
        cand = Path(loc) / subdir
        if cand.is_dir():
            return cand
    return None


def _find_cellpose_cached_weights(default_model: str = "cpsam_v2") -> Optional[str]:
    """Locate cached Cellpose weights file across IRIS and Cellpose directories."""
    env_dir = os.environ.get("CELLPOSE_LOCAL_MODELS_PATH", "").strip()
    dirs = _dedup_paths(
        [
            Path(os.path.expanduser(env_dir)) if env_dir else None,
            Path.home() / ".cache" / "iris" / "cellpose",
            Path.home() / ".cellpose" / "models",
        ]
    )
    for d in dirs:
        cand = d / default_model
        if cand.is_file():
            return str(cand)
    return None


def _find_instanseg_cached_weights(
    default_model: str = "fluorescence_nuclei_and_cells",
) -> Optional[str]:
    """Locate cached or bundled InstanSeg TorchScript checkpoint without importing instanseg."""
    env_dir = os.environ.get("INSTANSEG_BIOIMAGEIO_PATH", "").strip()
    pkg_bio = _find_package_subdir("instanseg", "bioimageio_models")
    dirs = _dedup_paths(
        [
            Path(os.path.expanduser(env_dir)) if env_dir else None,
            pkg_bio,
        ]
    )
    for d in dirs:
        model_root = d / default_model
        direct = model_root / "instanseg.pt"
        if direct.is_file():
            return str(direct)
        if model_root.is_dir():
            nested = sorted(model_root.rglob("instanseg.pt"))
            if nested:
                return str(nested[0])
    return None


def _find_stardist_cached_weights(default_model: str = "2D_versatile_fluo") -> Optional[str]:
    """Locate cached StarDist2D ``config.json`` across ``KERAS_HOME`` and ``~/.keras``."""
    keras_env = os.environ.get("KERAS_HOME", "").strip()
    dirs = _dedup_paths(
        [
            Path(os.path.expanduser(keras_env)) if keras_env else None,
            Path.home() / ".keras",
        ]
    )
    for kh in dirs:
        sd_root = kh / "models" / "StarDist2D" / default_model
        preferred = sd_root / default_model / "config.json"
        if preferred.is_file():
            return str(preferred)
        direct = sd_root / "config.json"
        if direct.is_file():
            return str(direct)
        if sd_root.is_dir():
            nested = sorted(sd_root.rglob("config.json"))
            if nested:
                return str(nested[0])
    return None


def diagnose_segmentation_backends(
    include_cellsam: bool = False,
) -> Dict[str, Dict[str, Any]]:
    """Inspect availability, versions, and cached weights without heavy or GUI imports."""
    configure_segmentation_env()

    cp_avail = CellposeBackend().is_available()
    cp_weights = _find_cellpose_cached_weights("cpsam_v2")
    cp_notes: List[str] = []
    if has_modules("dinov3"):
        cp_notes.append("Optional 'dinov3' detected (cpdino models enabled)")
    else:
        cp_notes.append(
            "Optional 'dinov3' not installed (cpsam_v2/cpsam ready; cpdino models require dinov3)"
        )
    if not cp_avail:
        missing_cp = [m for m in ("cellpose", "torch") if not has_modules(m)]
        if missing_cp:
            cp_notes.append(f"Missing package(s): {', '.join(missing_cp)}")

    ins_avail = InstanSegBackend().is_available()
    ins_weights = _find_instanseg_cached_weights("fluorescence_nuclei_and_cells")
    ins_notes: List[str] = []
    if not ins_avail:
        missing_ins = [m for m in ("instanseg", "torch") if not has_modules(m)]
        if missing_ins:
            ins_notes.append(f"Missing package(s): {', '.join(missing_ins)}")

    sd_avail = StardistBackend().is_available()
    sd_weights = _find_stardist_cached_weights("2D_versatile_fluo")
    sd_notes: List[str] = []
    missing_sd = [m for m in ("stardist", "csbdeep", "tensorflow") if not has_modules(m)]
    if missing_sd:
        sd_notes.append(f"Missing package(s): {', '.join(missing_sd)}")
    elif not _has_stardist_cext():
        sd_notes.append(
            "Missing compiled stardist2d C-extension (reinstall stardist with build tools)"
        )
    if sys.platform == "win32" and (platform.machine() or "").strip().upper() == "ARM64":
        sd_notes.append(
            "Windows ARM64 lacks native TensorFlow wheels; StarDist requires x64 Python."
        )

    report: Dict[str, Dict[str, Any]] = {
        "cellpose": {
            "name": "Cellpose",
            "available": cp_avail,
            "version": _get_dist_version(("cellpose",), ("cellpose",)),
            "default_model": "cpsam_v2",
            "weights_cached": cp_weights is not None,
            "weights_path": cp_weights,
            "install_hint": 'pip install "cellpose>=3.1" "torch>=2.0"',
            "notes": cp_notes,
        },
        "instanseg": {
            "name": "InstanSeg",
            "available": ins_avail,
            "version": _get_dist_version(("instanseg",), ("instanseg-torch", "instanseg")),
            "default_model": "fluorescence_nuclei_and_cells",
            "weights_cached": ins_weights is not None,
            "weights_path": ins_weights,
            "install_hint": 'pip install "instanseg-torch>=0.1.0" "torch>=2.0" torchvision',
            "notes": ins_notes,
        },
        "stardist": {
            "name": "StarDist",
            "available": sd_avail,
            "version": _get_dist_version(("stardist",), ("stardist",)),
            "default_model": "2D_versatile_fluo",
            "weights_cached": sd_weights is not None,
            "weights_path": sd_weights,
            "install_hint": 'pip install "stardist>=0.9.1" "csbdeep>=0.8.1" "keras>=3.0" tensorflow',
            "notes": sd_notes,
        },
    }

    if include_cellsam:
        cs_avail = CellSAMBackend().is_available()
        report["cellsam"] = {
            "name": "CellSAM",
            "available": cs_avail,
            "version": _get_dist_version(("cellSAM", "cellsam"), ("cellSAM", "cellsam")),
            "default_model": "cellsam_general",
            "weights_cached": False,
            "weights_path": None,
            "install_hint": "pip install git+https://github.com/vanvalenlab/cellSAM.git",
            "notes": [
                "Optional non-PyPI backend; requires DEEPCELL_ACCESS_TOKEN for first download."
            ],
        }

    return report


def _make_synthetic_verification_image() -> Any:
    """Create a deterministic (2, 64, 64) uint16 synthetic 2-cell test image."""
    import numpy as np

    h, w = 64, 64
    yy, xx = np.ogrid[:h, :w]
    rng = np.random.default_rng(0)
    img = rng.integers(10, 30, size=(2, h, w), dtype=np.uint16)
    for cy, cx in ((20, 20), (44, 44)):
        d2 = (yy - cy) ** 2 + (xx - cx) ** 2
        nuc_signal = (1800.0 * np.exp(-d2 / (2.0 * 4.5**2))).astype(np.uint16)
        img[0] = np.maximum(img[0], nuc_signal)
        ring = np.exp(-((np.sqrt(d2) - 8.5) ** 2) / (2.0 * 2.0**2))
        mem_signal = (1600.0 * ring).astype(np.uint16)
        img[1] = np.maximum(img[1], mem_signal)
    return img


def _cleanup_inference_memory() -> None:
    """Release cached PyTorch device memory and trigger garbage collection."""
    torch_mod = sys.modules.get("torch")
    if torch_mod is not None:
        mps_mod = getattr(torch_mod, "mps", None)
        if mps_mod is not None and callable(getattr(mps_mod, "empty_cache", None)):
            try:
                mps_mod.empty_cache()
            except Exception:
                pass
        cuda_mod = getattr(torch_mod, "cuda", None)
        if cuda_mod is not None and callable(getattr(cuda_mod, "empty_cache", None)):
            try:
                if callable(getattr(cuda_mod, "is_available", None)) and cuda_mod.is_available():
                    cuda_mod.empty_cache()
            except Exception:
                pass
    gc.collect()


def setup_segmentation_models(
    models: Optional[Sequence[str]] = None,
    download_weights: bool = False,
    verify_inference: bool = False,
    device: str = "auto",
) -> Dict[str, Dict[str, Any]]:
    """Inspect, optionally pre-cache default weights, and optionally verify inference."""
    if models is None:
        selected = list(_VALID_SETUP_MODELS)
    else:
        raw_items = (
            [part.strip() for part in models.split(",")]
            if isinstance(models, str)
            else [str(part).strip() for part in models]
        )
        selected = []
        for item in raw_items:
            key = item.lower()
            if key not in _VALID_SETUP_MODELS:
                raise ValueError(
                    f"Unsupported segmentation model {item!r}; "
                    f"expected a subset of {_VALID_SETUP_MODELS}."
                )
            if key not in selected:
                selected.append(key)

    configure_segmentation_env()
    eff_device = resolve_segmentation_device(device)
    baseline = diagnose_segmentation_backends(include_cellsam=False)

    results: Dict[str, Dict[str, Any]] = {}
    for key in selected:
        entry = dict(baseline[key])
        results[key] = entry

        if download_weights:
            if not entry["available"]:
                entry["downloaded"] = False
            else:
                try:
                    if key == "cellpose":
                        import inspect

                        import torch
                        from cellpose import models as cp_models

                        sig = inspect.signature(cp_models.CellposeModel.eval)
                        is_v4 = "channel_axis" in sig.parameters
                        cp_backend = CellposeBackend()
                        torch_device, use_gpu, _ = _resolve_torch_device(torch, eff_device)
                        default_mt = entry["default_model"] if is_v4 else "cyto3"
                        cp_model = cp_backend._build_model(
                            cp_models, torch_device, use_gpu, default_mt, is_v4
                        )
                        del cp_model
                    elif key == "instanseg":
                        from instanseg import InstanSeg

                        try:
                            ins_model = InstanSeg(
                                "fluorescence_nuclei_and_cells",
                                device=eff_device,
                                verbosity=0,
                            )
                        except Exception:
                            if eff_device == "mps":
                                ins_model = InstanSeg(
                                    "fluorescence_nuclei_and_cells",
                                    device="cpu",
                                    verbosity=0,
                                )
                            else:
                                raise
                        del ins_model
                    elif key == "stardist":
                        _prepare_tensorflow_and_keras_env()
                        from stardist.models import StarDist2D

                        sd_model = _load_stardist_pretrained_safe(
                            StarDist2D, "2D_versatile_fluo"
                        )
                        del sd_model

                    refreshed = diagnose_segmentation_backends(include_cellsam=False)[key]
                    entry["weights_cached"] = refreshed["weights_cached"]
                    entry["weights_path"] = refreshed["weights_path"]
                    entry["downloaded"] = True
                except Exception as exc:
                    entry["downloaded"] = False
                    entry["download_error"] = str(exc)
                    entry["error"] = str(exc)
                finally:
                    _cleanup_inference_memory()

        if verify_inference:
            if not entry["available"]:
                entry["inference_ok"] = False
            else:
                backend: Any = None
                res: Optional[Dict[str, Any]] = None
                try:
                    import numpy as np

                    synth_img = _make_synthetic_verification_image()
                    if key == "cellpose":
                        backend = CellposeBackend()
                        res = backend.segment(
                            synth_img,
                            nuclear_channel=0,
                            membrane_channel=1,
                            diameter=None,
                            device=eff_device,
                        )
                        device_used = str(getattr(backend, "_cached_device", None) or eff_device)
                    elif key == "instanseg":
                        backend = InstanSegBackend()
                        res = backend.segment(
                            synth_img,
                            nuclear_channel=0,
                            membrane_channel=1,
                            diameter=None,
                            device=eff_device,
                        )
                        device_used = str(getattr(backend, "_cached_device", None) or eff_device)
                    else:
                        backend = StardistBackend()
                        res = backend.segment(
                            synth_img,
                            nuclear_channel=0,
                            membrane_channel=None,
                            diameter=None,
                            device=eff_device,
                        )
                        device_used = "cpu"
                        tf_mod = sys.modules.get("tensorflow")
                        tf_cfg = getattr(tf_mod, "config", None) if tf_mod is not None else None
                        list_gpus = getattr(tf_cfg, "list_physical_devices", None)
                        if callable(list_gpus) and eff_device == "cuda":
                            try:
                                if list_gpus("GPU"):
                                    device_used = "cuda"
                            except Exception:
                                pass

                    nuc_mask = res.get("nuclear") if isinstance(res, dict) else None
                    if (
                        not isinstance(nuc_mask, np.ndarray)
                        or nuc_mask.dtype != np.uint32
                        or nuc_mask.shape != (64, 64)
                    ):
                        raise RuntimeError(
                            f"{entry['name']} returned invalid nuclear mask "
                            f"(dtype={getattr(nuc_mask, 'dtype', None)}, "
                            f"shape={getattr(nuc_mask, 'shape', None)})."
                        )
                    detected_nuclei = int((np.unique(nuc_mask) > 0).sum())
                    entry["device_used"] = device_used
                    entry["detected_nuclei"] = detected_nuclei
                    if detected_nuclei <= 0:
                        entry["inference_ok"] = False
                        err_msg = (
                            f"{entry['name']} verification detected 0 nuclei on synthetic input."
                        )
                        entry["inference_error"] = err_msg
                        entry["error"] = err_msg
                    else:
                        entry["inference_ok"] = True
                    refreshed = diagnose_segmentation_backends(include_cellsam=False)[key]
                    entry["weights_cached"] = refreshed["weights_cached"]
                    entry["weights_path"] = refreshed["weights_path"]
                except Exception as exc:
                    entry["inference_ok"] = False
                    entry["device_used"] = eff_device
                    entry["detected_nuclei"] = 0
                    entry["inference_error"] = str(exc)
                    entry["error"] = str(exc)
                finally:
                    del res
                    del backend
                    _cleanup_inference_memory()

    return results


