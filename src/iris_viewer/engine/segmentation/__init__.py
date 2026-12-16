"""Segmentation backend registry, environment configuration, and headless diagnostics."""
from __future__ import annotations

import os
import sys

if sys.platform in ("darwin", "win32"):
    for _env_key, _env_val in (
        ("KMP_DUPLICATE_LIB_OK", "TRUE"),
        ("OMP_NUM_THREADS", "1"),
        ("MKL_NUM_THREADS", "1"),
        ("OPENBLAS_NUM_THREADS", "1"),
        ("VECLIB_MAXIMUM_THREADS", "1"),
        ("NUMEXPR_NUM_THREADS", "1"),
        ("NUMBA_THREADING_LAYER", "workqueue"),
        ("NUMBA_NUM_THREADS", "1"),
    ):
        os.environ.setdefault(_env_key, _env_val)
if "matplotlib.pyplot" not in sys.modules:
    os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("TF_FORCE_GPU_ALLOW_GROWTH", "true")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import gc
import importlib.metadata
import importlib.util
import json
import platform
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from .base import (
    SegmentationBackend,
    configure_segmentation_env,
    has_modules,
    reconcile_nuclear_and_cytoplasm_masks,
    resolve_segmentation_device,
)
from .cellpose_backend import CellposeBackend
from .cellsam_backend import CellSAMBackend
from .instanseg_backend import InstanSegBackend
from .stardist_backend import (
    StardistBackend,
    _has_stardist_cext,
    _is_valid_stardist_dir,
    _safe_is_dir,
    _safe_is_nonempty_file,
    _safe_iter_matching_files,
)

AVAILABLE_BACKENDS = [
    CellposeBackend,
    StardistBackend,
    CellSAMBackend,
    InstanSegBackend,
]

_DEFAULT_SETUP_MODELS = ("cellpose", "instanseg", "stardist")
_VALID_SETUP_MODELS = ("cellpose", "instanseg", "stardist", "cellsam")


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
            try:
                cand = Path(mod_file).resolve().parent / subdir
                if _safe_is_dir(cand):
                    return cand
            except OSError:
                return None
        return None
    try:
        spec = importlib.util.find_spec(pkg_name)
    except (ImportError, ModuleNotFoundError, ValueError, OSError):
        return None
    if spec is None or not spec.submodule_search_locations:
        return None
    for loc in spec.submodule_search_locations:
        try:
            cand = Path(loc) / subdir
            if _safe_is_dir(cand):
                return cand
        except OSError:
            continue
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
        if _safe_is_nonempty_file(cand):
            return str(cand)
    return None


def _find_instanseg_cached_weights(
    default_model: str = "fluorescence_nuclei_and_cells",
) -> Optional[str]:
    """Locate cached or bundled InstanSeg TorchScript checkpoint without importing instanseg."""
    env_dir = os.environ.get("INSTANSEG_BIOIMAGEIO_PATH", "").strip()
    model_dir_env = os.environ.get("INSTANSEG_MODEL_PATH", "").strip()
    pkg_bio = _find_package_subdir("instanseg", "bioimageio_models")
    dirs = _dedup_paths(
        [
            Path(os.path.expanduser(env_dir)) if env_dir else None,
            Path(os.path.expanduser(model_dir_env)) if model_dir_env else None,
            pkg_bio,
        ]
    )
    for d in dirs:
        model_root = d / default_model
        direct = model_root / "instanseg.pt"
        if _safe_is_nonempty_file(direct):
            return str(direct)
        if _safe_is_dir(model_root):
            nested = _safe_iter_matching_files(
                model_root, "instanseg.pt", recursive=True
            )
            if nested:
                return str(nested[-1])
    return None


def _is_valid_stardist_cache_dir(model_dir: Path) -> bool:
    """Return True when *model_dir* contains non-empty ``config.json`` and ``*.h5`` weights."""
    return _is_valid_stardist_dir(model_dir)


def _find_stardist_cached_weights(default_model: str = "2D_versatile_fluo") -> Optional[str]:
    """Locate cached StarDist2D ``config.json`` in ``KERAS_HOME`` or ``~/.keras``."""
    keras_env = os.environ.get("KERAS_HOME", "").strip()
    dirs = [Path(os.path.expanduser(keras_env))] if keras_env else [Path.home() / ".keras"]
    for kh in dirs:
        sd_root = kh / "models" / "StarDist2D" / default_model
        for candidate in (
            sd_root / default_model,
            sd_root,
            sd_root / f"{default_model}_extracted",
        ):
            if _is_valid_stardist_cache_dir(candidate):
                return str(candidate / "config.json")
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
            "install_hint": 'pip install "stardist>=0.9.2" "csbdeep>=0.8.2" "keras>=3.0" tensorflow',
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
        mps_backends = getattr(getattr(torch_mod, "backends", None), "mps", None)
        if mps_mod is not None and callable(getattr(mps_mod, "empty_cache", None)):
            try:
                if (
                    callable(getattr(mps_backends, "is_available", None))
                    and mps_backends.is_available()
                ):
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


_SETUP_CHILD_SCRIPT = """
import json
import os
import sys
import traceback
from pathlib import Path

os.environ["MPLBACKEND"] = "Agg"
for _thread_var, _thread_val in (
    ("OMP_NUM_THREADS", "1"),
    ("MKL_NUM_THREADS", "1"),
    ("OPENBLAS_NUM_THREADS", "1"),
    ("VECLIB_MAXIMUM_THREADS", "1"),
    ("NUMEXPR_NUM_THREADS", "1"),
    ("NUMBA_THREADING_LAYER", "workqueue"),
    ("NUMBA_NUM_THREADS", "1"),
):
    if not os.environ.get(_thread_var, "").strip():
        os.environ[_thread_var] = _thread_val
if sys.platform in ("darwin", "win32") and not os.environ.get("KMP_DUPLICATE_LIB_OK", "").strip():
    os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

try:
    import tqdm.std as _tqdm_std

    _tqdm_std.TqdmDefaultWriteLock.mp_lock = None
except Exception:
    pass


def _default_weights_dir(backend_key: str) -> str | None:
    env_map = {
        "cellpose": ("CELLPOSE_LOCAL_MODELS_PATH",),
        "instanseg": ("INSTANSEG_BIOIMAGEIO_MODEL_DIR", "INSTANSEG_BIOIMAGEIO_PATH"),
        "stardist": ("KERAS_HOME",),
        "cellsam": ("TORCH_HOME", "HF_HOME"),
    }
    for env_key in env_map.get(backend_key, ()):
        val = os.environ.get(env_key, "").strip()
        if val:
            return val
    return None


def _main() -> int:
    cfg = json.loads(sys.argv[1])
    backend_key = str(cfg["backend"])
    download_weights = bool(cfg.get("download_weights"))
    verify_inference = bool(cfg.get("verify_inference"))
    req_device = str(cfg.get("device") or "auto")
    src_root = cfg.get("src_root")
    if src_root and src_root not in sys.path:
        sys.path.insert(0, src_root)

    result = {
        "status": "ok",
        "backend": backend_key,
        "version": None,
        "device": req_device,
        "available": False,
        "downloaded": False if download_weights else None,
        "verified": False if verify_inference else None,
        "weights_dir": _default_weights_dir(backend_key),
        "weights_cached": False,
        "weights_path": None,
        "detected_nuclei": None,
        "download_error": None,
        "inference_error": None,
        "error": None,
        "traceback": None,
    }

    try:
        import iris_common  # noqa: F401

        if backend_key in ("cellpose", "instanseg"):
            try:
                import torch

                torch.set_num_threads(1)
                try:
                    torch.set_num_interop_threads(1)
                except Exception:
                    pass
            except Exception:
                pass

        from iris_viewer.engine.segmentation import (
            CellposeBackend,
            CellSAMBackend,
            InstanSegBackend,
            StardistBackend,
            _cleanup_inference_memory,
            _make_synthetic_verification_image,
            diagnose_segmentation_backends,
        )
        from iris_viewer.engine.segmentation.base import (
            configure_segmentation_env,
            resolve_segmentation_device,
        )
        from iris_viewer.engine.segmentation.instanseg_backend import (
            _load_instanseg_model,
        )

        configure_segmentation_env()
        diag_before = diagnose_segmentation_backends(
            include_cellsam=(backend_key == "cellsam")
        )[backend_key]
        result["version"] = diag_before.get("version")
        result["available"] = bool(diag_before.get("available"))
        result["weights_cached"] = bool(diag_before.get("weights_cached"))
        result["weights_path"] = diag_before.get("weights_path")
        if diag_before.get("weights_path"):
            result["weights_dir"] = str(Path(str(diag_before["weights_path"])).parent)
        elif result["weights_dir"] is None:
            result["weights_dir"] = _default_weights_dir(backend_key)

        if not result["available"]:
            result["status"] = "error"
            result["error"] = f"Backend '{backend_key}' is not available."
            return 0

        if backend_key in ("cellpose", "instanseg"):
            eff_device = resolve_segmentation_device(req_device)
        else:
            norm_req = req_device.strip().lower()
            eff_device = "cpu" if norm_req in ("cpu", "mps") else req_device
        result["device"] = eff_device

        ins_backend = InstanSegBackend() if backend_key == "instanseg" else None

        if download_weights:
            if diag_before.get("weights_cached"):
                result["downloaded"] = True
            else:
                try:
                    if backend_key == "cellpose":
                        import inspect

                        import torch
                        from cellpose import models as cp_models
                        from iris_viewer.engine.segmentation.cellpose_backend import (
                            _resolve_torch_device,
                        )

                        sig = inspect.signature(cp_models.CellposeModel.eval)
                        is_v4 = "channel_axis" in sig.parameters
                        cp_backend = CellposeBackend()
                        torch_device, use_gpu, resolved_cp_dev = _resolve_torch_device(
                            torch, eff_device
                        )
                        result["device"] = resolved_cp_dev
                        default_mt = diag_before["default_model"] if is_v4 else "cyto3"
                        try:
                            cp_model = cp_backend._build_model(
                                cp_models, torch_device, use_gpu, default_mt, is_v4
                            )
                        except Exception:
                            if resolved_cp_dev == "mps":
                                torch_device, use_gpu, resolved_cp_dev = _resolve_torch_device(
                                    torch, "cpu"
                                )
                                result["device"] = resolved_cp_dev
                                cp_model = cp_backend._build_model(
                                    cp_models, torch_device, use_gpu, default_mt, is_v4
                                )
                            else:
                                raise
                        del cp_model
                    elif backend_key == "instanseg":
                        import torch
                        from instanseg import InstanSeg

                        try:
                            ins_model = _load_instanseg_model(
                                InstanSeg,
                                torch,
                                "fluorescence_nuclei_and_cells",
                                eff_device,
                            )
                        except Exception:
                            if eff_device == "mps":
                                eff_device = "cpu"
                                ins_model = _load_instanseg_model(
                                    InstanSeg,
                                    torch,
                                    "fluorescence_nuclei_and_cells",
                                    eff_device,
                                )
                            else:
                                raise
                        ins_backend._cached_model = ins_model
                        ins_backend._cached_model_name = "fluorescence_nuclei_and_cells"
                        ins_backend._cached_device = eff_device
                        result["device"] = eff_device
                        del ins_model
                    elif backend_key == "stardist":
                        from iris_viewer.engine.segmentation.stardist_backend import (
                            _load_stardist_pretrained_safe,
                            _prepare_tensorflow_and_keras_env,
                        )

                        _prepare_tensorflow_and_keras_env()
                        from stardist.models import StarDist2D

                        sd_dev = "cpu"
                        if eff_device.strip().lower() in ("auto", "cuda", "gpu"):
                            tf_mod = sys.modules.get("tensorflow")
                            tf_cfg = (
                                getattr(tf_mod, "config", None)
                                if tf_mod is not None
                                else None
                            )
                            list_gpus = getattr(tf_cfg, "list_physical_devices", None)
                            if callable(list_gpus):
                                try:
                                    if list_gpus("GPU"):
                                        sd_dev = "gpu"
                                except Exception:
                                    pass
                        result["device"] = sd_dev
                        sd_model = _load_stardist_pretrained_safe(
                            StarDist2D, "2D_versatile_fluo"
                        )
                        del sd_model
                    elif backend_key == "cellsam":
                        import cellSAM

                        cs_model = cellSAM.get_model()
                        del cs_model
                    result["downloaded"] = True
                except Exception as exc:
                    result["status"] = "error"
                    result["downloaded"] = False
                    result["download_error"] = str(exc)
                    result["error"] = str(exc)
                    result["traceback"] = traceback.format_exc()
                finally:
                    if backend_key != "instanseg" or not verify_inference:
                        if ins_backend is not None:
                            ins_backend._cached_model = None
                            ins_backend = None
                        _cleanup_inference_memory()

        if verify_inference:
            backend = None
            res = None
            try:
                import numpy as np

                if (
                    backend_key in ("cellpose", "instanseg")
                    and eff_device == "cpu"
                    and sys.platform.startswith(("win32", "linux"))
                ):
                    try:
                        import torch

                        torch.set_num_threads(min(4, max(1, os.cpu_count() or 1)))
                    except Exception:
                        pass

                synth_img = _make_synthetic_verification_image()
                if backend_key == "cellpose":
                    backend = CellposeBackend()
                    res = backend.segment(
                        synth_img,
                        nuclear_channel=0,
                        membrane_channel=1,
                        diameter=None,
                        device=eff_device,
                    )
                    device_used = str(
                        getattr(backend, "_cached_device", None) or eff_device
                    )
                elif backend_key == "instanseg":
                    backend = ins_backend if ins_backend is not None else InstanSegBackend()
                    res = backend.segment(
                        synth_img,
                        nuclear_channel=0,
                        membrane_channel=1,
                        diameter=None,
                        device=eff_device,
                    )
                    device_used = str(
                        getattr(backend, "_cached_device", None) or eff_device
                    )
                elif backend_key == "cellsam":
                    backend = CellSAMBackend()
                    res = backend.segment(
                        synth_img,
                        nuclear_channel=0,
                        membrane_channel=1,
                        diameter=None,
                        device=eff_device,
                    )
                    device_used = "cpu" if eff_device == "mps" else eff_device
                else:
                    backend = StardistBackend()
                    try:
                        res = backend.segment(
                            synth_img,
                            nuclear_channel=0,
                            membrane_channel=None,
                            diameter=None,
                            device=eff_device,
                        )
                        device_used = str(
                            getattr(backend, "_cached_device", None) or "cpu"
                        )
                    finally:
                        StardistBackend.shutdown_worker()

                nuc_mask = res.get("nuclear") if isinstance(res, dict) else None
                if (
                    not isinstance(nuc_mask, np.ndarray)
                    or nuc_mask.dtype != np.uint32
                    or nuc_mask.shape != (64, 64)
                ):
                    raise RuntimeError(
                        f"{diag_before['name']} returned invalid nuclear mask "
                        f"(dtype={getattr(nuc_mask, 'dtype', None)}, "
                        f"shape={getattr(nuc_mask, 'shape', None)})."
                    )
                detected_nuclei = int((np.unique(nuc_mask) > 0).sum())
                result["device"] = device_used
                result["detected_nuclei"] = detected_nuclei
                if detected_nuclei <= 0:
                    err_msg = (
                        f"{diag_before['name']} verification detected 0 nuclei on synthetic input."
                    )
                    result["status"] = "error"
                    result["verified"] = False
                    result["inference_error"] = err_msg
                    result["error"] = err_msg
                else:
                    result["verified"] = True
            except Exception as exc:
                result["status"] = "error"
                result["verified"] = False
                if backend_key == "stardist" and eff_device not in ("cpu", "gpu"):
                    result["device"] = "cpu"
                else:
                    result["device"] = eff_device
                result["detected_nuclei"] = 0
                result["inference_error"] = str(exc)
                result["error"] = str(exc)
                result["traceback"] = traceback.format_exc()
            finally:
                del res
                if ins_backend is not None:
                    ins_backend._cached_model = None
                    ins_backend = None
                del backend
                _cleanup_inference_memory()

        refreshed = diagnose_segmentation_backends(
            include_cellsam=(backend_key == "cellsam")
        )[backend_key]
        result["weights_cached"] = bool(refreshed.get("weights_cached"))
        result["weights_path"] = refreshed.get("weights_path")
        if refreshed.get("weights_path"):
            result["weights_dir"] = str(Path(str(refreshed["weights_path"])).parent)
    except Exception as exc:
        result["status"] = "error"
        if download_weights and result["downloaded"] is None:
            result["downloaded"] = False
        if verify_inference and result["verified"] is None:
            result["verified"] = False
        result["error"] = str(exc)
        result["traceback"] = traceback.format_exc()
    finally:
        Path(sys.argv[2]).write_text(json.dumps(result), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
"""


def _build_setup_subprocess_env() -> Dict[str, str]:
    """Build clean runtime environment variables for isolated setup child processes."""
    child_env = os.environ.copy()
    child_env["KMP_DUPLICATE_LIB_OK"] = (
        os.environ.get("KMP_DUPLICATE_LIB_OK", "").strip() or "TRUE"
    )
    for env_key, env_default in (
        ("OMP_NUM_THREADS", "1"),
        ("MKL_NUM_THREADS", "1"),
        ("OPENBLAS_NUM_THREADS", "1"),
        ("VECLIB_MAXIMUM_THREADS", "1"),
        ("NUMEXPR_NUM_THREADS", "1"),
        ("NUMBA_THREADING_LAYER", "workqueue"),
        ("NUMBA_NUM_THREADS", "1"),
    ):
        child_env[env_key] = os.environ.get(env_key, "").strip() or env_default
    child_env["MPLBACKEND"] = os.environ.get("MPLBACKEND", "").strip() or "Agg"
    child_env["PYTHONFAULTHANDLER"] = "1"
    child_env["TF_CPP_MIN_LOG_LEVEL"] = (
        os.environ.get("TF_CPP_MIN_LOG_LEVEL", "").strip() or "2"
    )
    child_env["TF_FORCE_GPU_ALLOW_GROWTH"] = (
        os.environ.get("TF_FORCE_GPU_ALLOW_GROWTH", "").strip() or "true"
    )
    child_env["PYTHONIOENCODING"] = "utf-8"

    src_root = str(Path(__file__).resolve().parents[3])
    existing_pp = child_env.get("PYTHONPATH", "")
    pp_parts = [p for p in existing_pp.split(os.pathsep) if p] if existing_pp else []
    if src_root not in pp_parts:
        pp_parts.insert(0, src_root)
    child_env["PYTHONPATH"] = os.pathsep.join(pp_parts)
    return child_env


def _apply_setup_error(
    entry: Dict[str, Any],
    err_msg: str,
    *,
    download_weights: bool,
    verify_inference: bool,
    device: str,
    tb_text: Optional[str] = None,
) -> Dict[str, Any]:
    """Populate explicit error fields on a segmentation setup result entry."""
    entry["status"] = "error"
    entry["error"] = err_msg
    if tb_text:
        entry["traceback"] = tb_text
    if download_weights and not entry.get("downloaded"):
        entry["downloaded"] = False
        entry["download_error"] = entry.get("download_error") or err_msg
    if verify_inference and not entry.get("inference_ok"):
        entry["inference_ok"] = False
        entry["verified"] = False
        entry["device_used"] = entry.get("device_used") or device
        entry["detected_nuclei"] = entry.get("detected_nuclei") or 0
        entry["inference_error"] = entry.get("inference_error") or err_msg
    return entry


def _refresh_setup_entry_weights(key: str, entry: Dict[str, Any]) -> Dict[str, Any]:
    """Refresh cached-weights metadata on *entry* from current diagnostics."""
    refreshed = diagnose_segmentation_backends(include_cellsam=(key == "cellsam"))[key]
    entry["weights_cached"] = bool(refreshed["weights_cached"])
    entry["weights_path"] = refreshed["weights_path"]
    return refreshed


def _run_setup_backend_subprocess(
    key: str,
    entry: Dict[str, Any],
    *,
    download_weights: bool,
    verify_inference: bool,
    device: str,
) -> Dict[str, Any]:
    """Run download and/or inference verification for one backend in an isolated process."""
    payload = {
        "backend": key,
        "download_weights": bool(download_weights),
        "verify_inference": bool(verify_inference),
        "device": str(device or "auto"),
        "src_root": str(Path(__file__).resolve().parents[3]),
    }
    child_res: Optional[Dict[str, Any]] = None
    with tempfile.TemporaryDirectory() as tmp_dir:
        out_json = Path(tmp_dir) / f"{key}_setup.json"
        try:
            proc = subprocess.run(
                [
                    sys.executable,
                    "-X",
                    "faulthandler",
                    "-c",
                    _SETUP_CHILD_SCRIPT,
                    json.dumps(payload),
                    str(out_json),
                ],
                env=_build_setup_subprocess_env(),
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                check=False,
                timeout=600,
            )
        except subprocess.TimeoutExpired as exc:
            _refresh_setup_entry_weights(key, entry)
            return _apply_setup_error(
                entry,
                f"{entry['name']} setup subprocess timed out after {exc.timeout}s.",
                download_weights=download_weights,
                verify_inference=verify_inference,
                device=device,
            )
        except OSError as exc:
            _refresh_setup_entry_weights(key, entry)
            return _apply_setup_error(
                entry,
                f"{entry['name']} setup subprocess failed to launch: {exc}",
                download_weights=download_weights,
                verify_inference=verify_inference,
                device=device,
            )

        if _safe_is_nonempty_file(out_json):
            try:
                raw_json = out_json.read_text(encoding="utf-8").strip()
                if raw_json:
                    parsed = json.loads(raw_json)
                    if isinstance(parsed, dict):
                        child_res = parsed
            except (OSError, UnicodeDecodeError, ValueError, TypeError):
                child_res = None

    refreshed = _refresh_setup_entry_weights(key, entry)
    output_text = (proc.stderr or proc.stdout or "").strip()
    output_tail = output_text[-600:] if output_text else ""

    if child_res is None:
        detail = f": {output_tail}" if output_tail else ""
        if proc.returncode != 0:
            err_msg = f"{entry['name']} setup subprocess exited with code {proc.returncode}{detail}"
        else:
            err_msg = f"{entry['name']} setup subprocess emitted invalid JSON{detail}"
        return _apply_setup_error(
            entry,
            err_msg,
            download_weights=download_weights,
            verify_inference=verify_inference,
            device=device,
            tb_text=output_text or None,
        )

    entry["weights_cached"] = bool(
        child_res.get("weights_cached", refreshed["weights_cached"])
    )
    entry["weights_path"] = child_res.get("weights_path") or refreshed["weights_path"]
    if child_res.get("weights_dir") is not None:
        entry["weights_dir"] = child_res["weights_dir"]
    if child_res.get("version") is not None:
        entry["version"] = child_res["version"]
    entry["status"] = str(child_res.get("status") or ("ok" if proc.returncode == 0 else "error"))

    if download_weights:
        entry["downloaded"] = bool(child_res.get("downloaded"))
        if child_res.get("download_error"):
            entry["download_error"] = child_res["download_error"]

    if verify_inference:
        verified = bool(child_res.get("verified"))
        entry["inference_ok"] = verified
        entry["verified"] = verified
        entry["device_used"] = str(child_res.get("device") or device)
        nuclei_val = child_res.get("detected_nuclei")
        entry["detected_nuclei"] = int(nuclei_val) if nuclei_val is not None else 0
        if child_res.get("inference_error"):
            entry["inference_error"] = child_res["inference_error"]

    if child_res.get("error"):
        entry["error"] = child_res["error"]
    if child_res.get("traceback"):
        entry["traceback"] = child_res["traceback"]

    if proc.returncode != 0:
        if entry.get("error"):
            if output_tail and output_tail not in str(entry["error"]):
                fallback_err = f"{entry['error']} (exit {proc.returncode}: {output_tail})"
            else:
                fallback_err = str(entry["error"])
        else:
            detail = f": {output_tail}" if output_tail else ""
            fallback_err = f"{entry['name']} setup subprocess exited with code {proc.returncode}{detail}"
        return _apply_setup_error(
            entry,
            str(fallback_err),
            download_weights=download_weights,
            verify_inference=verify_inference,
            device=device,
            tb_text=entry.get("traceback") or output_text or None,
        )

    return entry


def setup_segmentation_models(
    models: Optional[Sequence[str]] = None,
    download_weights: bool = False,
    verify_inference: bool = False,
    device: str = "auto",
) -> Dict[str, Dict[str, Any]]:
    """Inspect, optionally pre-cache default weights, and optionally verify inference."""
    if models is None:
        selected = list(_DEFAULT_SETUP_MODELS)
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
    baseline = diagnose_segmentation_backends(include_cellsam=("cellsam" in selected))

    if not download_weights and not verify_inference:
        return {key: dict(baseline[key]) for key in selected}

    results: Dict[str, Dict[str, Any]] = {}
    for key in selected:
        entry = dict(baseline[key])
        if not entry["available"]:
            if download_weights:
                entry["downloaded"] = False
            if verify_inference:
                entry["inference_ok"] = False
            results[key] = entry
            continue
        results[key] = _run_setup_backend_subprocess(
            key,
            entry,
            download_weights=download_weights,
            verify_inference=verify_inference,
            device=device,
        )

    return results


