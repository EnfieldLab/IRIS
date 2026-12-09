"""Abstract base class and mask reconciliation for cell segmentation backends.

- Configures cross-platform OpenMP, TensorFlow/Keras, and model cache env defaults
- Resolves compute devices safely and defines the uniform backend contract
- Reconciles 1-to-1 nuclear/cytoplasm IDs and watershed/distance expansion
"""
from __future__ import annotations

import os
import sys


def _apply_headless_segmentation_env_defaults() -> None:
    """Set OpenMP/BLAS/Numba thread caps, Matplotlib Agg, and TensorFlow env defaults."""
    if sys.platform in ("darwin", "win32"):
        for env_key, env_val in (
            ("KMP_DUPLICATE_LIB_OK", "TRUE"),
            ("OMP_NUM_THREADS", "1"),
            ("MKL_NUM_THREADS", "1"),
            ("OPENBLAS_NUM_THREADS", "1"),
            ("VECLIB_MAXIMUM_THREADS", "1"),
            ("NUMEXPR_NUM_THREADS", "1"),
            ("NUMBA_THREADING_LAYER", "workqueue"),
            ("NUMBA_NUM_THREADS", "1"),
        ):
            os.environ.setdefault(env_key, env_val)
    if "matplotlib.pyplot" not in sys.modules:
        os.environ.setdefault("MPLBACKEND", "Agg")
    os.environ.setdefault("TF_FORCE_GPU_ALLOW_GROWTH", "true")
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    if sys.platform == "win32":
        try:
            from iris_common._win32_qt_dll_guard import preload_windows_system32_icu
        except ImportError:
            pass
        else:
            preload_windows_system32_icu()


_apply_headless_segmentation_env_defaults()

import functools
import importlib.util
import json
import subprocess
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np


def configure_segmentation_env() -> Dict[str, str]:
    """Configure OpenMP, TensorFlow/Keras, and model cache environment defaults.

    - Respects ``IRIS_DATA_DIR``, Windows ``LOCALAPPDATA``, or ``~/.cache/iris``
    - Preserves ``KERAS_HOME`` unless ``IRIS_DATA_DIR`` is explicitly set
    """
    _apply_headless_segmentation_env_defaults()

    iris_data_dir = os.environ.get("IRIS_DATA_DIR", "").strip()
    if iris_data_dir:
        user_cache_dir = Path(iris_data_dir).expanduser()
        has_iris_data_dir = True
    elif sys.platform == "win32" and os.environ.get("LOCALAPPDATA"):
        user_cache_dir = Path(os.environ["LOCALAPPDATA"]) / "iris"
        has_iris_data_dir = False
    else:
        user_cache_dir = Path.home() / ".cache" / "iris"
        has_iris_data_dir = False

    pkg_bio_dir = Path(__file__).resolve().parents[2] / "data" / "bioimageio"
    bio_dir = pkg_bio_dir if pkg_bio_dir.exists() else (user_cache_dir / "bioimageio")

    resolved: Dict[str, str] = {}
    for env_key, default_dir in (
        ("CELLPOSE_LOCAL_MODELS_PATH", user_cache_dir / "cellpose"),
        ("INSTANSEG_MODEL_PATH", user_cache_dir / "instanseg_models"),
        ("INSTANSEG_BIOIMAGEIO_PATH", bio_dir),
        ("TORCH_HOME", user_cache_dir / "torch"),
        ("HF_HOME", user_cache_dir / "huggingface"),
    ):
        if env_key not in os.environ or not os.environ[env_key].strip():
            try:
                default_dir.mkdir(parents=True, exist_ok=True)
            except OSError:
                pass
            os.environ[env_key] = str(default_dir)
        resolved[env_key] = os.environ[env_key]

    if has_iris_data_dir and (
        "KERAS_HOME" not in os.environ or not os.environ["KERAS_HOME"].strip()
    ):
        keras_dir = user_cache_dir / "keras"
        try:
            keras_dir.mkdir(parents=True, exist_ok=True)
        except OSError:
            pass
        os.environ["KERAS_HOME"] = str(keras_dir)
    if os.environ.get("KERAS_HOME", "").strip():
        resolved["KERAS_HOME"] = os.environ["KERAS_HOME"]

    return resolved


@functools.lru_cache(maxsize=1)
def _is_paravirtual_mps_gpu() -> bool:
    """Return True when running on a macOS virtualized Apple Paravirtual Metal GPU."""
    if not {"darwin": True, "win32": False}.get(sys.platform, False):
        return False
    for cmd in (
        ["ioreg", "-rd1", "-c", "IOAccelerator"],
        ["system_profiler", "SPDisplaysDataType"],
    ):
        try:
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=2,
                check=False,
            )
        except Exception:
            continue
        out = (proc.stdout or "").lower()
        if "apple paravirtual" in out:
            return True
        if cmd[0] == "ioreg" and proc.returncode == 0 and "agxaccelerator" in out:
            return False
    return False


def _should_fallback_paravirtual_mps(torch_mod: Any) -> bool:
    """Return True when real PyTorch targets a broken Apple Paravirtual MPS GPU."""
    torch_file = getattr(torch_mod, "__file__", None)
    if not isinstance(torch_file, (str, os.PathLike)) or not str(torch_file):
        return False
    allow_raw = os.environ.get("IRIS_ALLOW_PARAVIRTUAL_MPS", "").strip().lower()
    if allow_raw in ("1", "true", "yes", "on"):
        return False
    return _is_paravirtual_mps_gpu()


def resolve_segmentation_device(preferred: Optional[str] = None) -> str:
    """Resolve preferred or ``IRIS_COMPUTE_DEVICE`` compute device safely.

    - Supports ``'auto'``, ``'cuda'``, ``'mps'``, and ``'cpu'`` with CPU fallback
    - Handles uninstalled, ``None``-masked, or minimal mocked ``torch`` modules
    """
    raw = (
        str(
            preferred
            if preferred is not None
            else os.environ.get("IRIS_COMPUTE_DEVICE", "auto") or "auto"
        )
        .strip()
        .lower()
    )
    if "cpu" in raw:
        norm = "cpu"
    elif "cuda" in raw:
        norm = "cuda"
    elif "mps" in raw:
        norm = "mps"
    else:
        norm = "auto"

    if norm == "cpu":
        return "cpu"

    if "torch" in sys.modules and sys.modules["torch"] is None:
        return "cpu"
    try:
        import torch
    except Exception:
        return "cpu"

    if torch is None:
        return "cpu"

    cuda_mod = getattr(torch, "cuda", None)
    cuda_fn = getattr(cuda_mod, "is_available", None) if cuda_mod is not None else None
    try:
        cuda_ok = bool(cuda_mod is not None and callable(cuda_fn) and cuda_fn())
    except Exception:
        cuda_ok = False

    mps_mod = getattr(getattr(torch, "backends", None), "mps", None)
    mps_fn = getattr(mps_mod, "is_available", None) if mps_mod is not None else None
    try:
        mps_ok = bool(mps_mod is not None and callable(mps_fn) and mps_fn())
    except Exception:
        mps_ok = False
    if mps_ok and _should_fallback_paravirtual_mps(torch):
        mps_ok = False

    if norm == "cuda":
        return "cuda" if cuda_ok else "cpu"
    if norm == "mps":
        return "mps" if mps_ok else "cpu"
    return "cuda" if cuda_ok else ("mps" if mps_ok else "cpu")


def has_modules(*module_names: str) -> bool:
    """Return True when every named module is importable without importing it."""
    for mod_name in module_names:
        if mod_name in sys.modules:
            if sys.modules[mod_name] is None:
                return False
            continue
        try:
            if importlib.util.find_spec(mod_name) is None:
                return False
        except (ImportError, ModuleNotFoundError, ValueError):
            return False
    return True


def reconcile_nuclear_and_cytoplasm_masks(
    nuclear_mask: np.ndarray,
    cytoplasm_mask: Optional[np.ndarray],
    min_nuclear_overlap_px: int = 1,
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """Pair cytoplasm blobs 1-to-1 with enclosed nuclei, preserving nuclear IDs.

    - Discards anucleate blobs and splits multi-nucleate blobs via watershed
    - Returns uint32 ``(reconciled_nuclear_mask, reconciled_cytoplasm_mask)``
    """
    nuc_arr = np.asarray(nuclear_mask)
    if np.issubdtype(nuc_arr.dtype, np.floating):
        nuc_arr = np.rint(np.nan_to_num(nuc_arr, nan=0.0, posinf=0.0, neginf=0.0))
    nuc_u32 = np.maximum(nuc_arr, 0).astype(np.uint32, copy=False)

    if cytoplasm_mask is None:
        return nuc_u32, None
    if nuc_u32.size == 0 or int(nuc_u32.max()) == 0:
        return nuc_u32, np.zeros_like(nuc_u32)

    cyto_arr = np.asarray(cytoplasm_mask)
    if cyto_arr.shape != nuc_u32.shape:
        raise ValueError(
            f"Mask shape mismatch: nuclear {nuc_u32.shape} vs cytoplasm {cyto_arr.shape}."
        )
    if np.issubdtype(cyto_arr.dtype, np.floating):
        cyto_arr = np.rint(np.nan_to_num(cyto_arr, nan=0.0, posinf=0.0, neginf=0.0))
    cyto_i64 = np.maximum(cyto_arr, 0).astype(np.int64, copy=False)

    if cyto_i64.size == 0 or int(cyto_i64.max()) == 0:
        return nuc_u32, np.zeros_like(nuc_u32)

    from scipy.ndimage import distance_transform_edt, find_objects
    from skimage.segmentation import watershed

    min_ov = max(1, int(min_nuclear_overlap_px))
    max_nuc = int(nuc_u32.max())
    nuc_areas = np.bincount(nuc_u32.ravel(), minlength=max_nuc + 1)

    blob_records = []
    # For each nucleus ID, track the blob with largest overlap: (overlap_px, -cid, cid)
    best_claim: Dict[int, Tuple[int, int]] = {}

    for cid, slc in enumerate(find_objects(cyto_i64), start=1):
        if slc is None:
            continue
        px = cyto_i64[slc] == cid
        ov = nuc_u32[slc][px]
        ov_pos = ov[ov > 0]
        if ov_pos.size < min_ov:
            continue

        nids, counts = np.unique(ov_pos, return_counts=True)
        valid = counts >= min_ov
        if not np.any(valid):
            continue
        nids = nids[valid]
        counts = counts[valid]

        thresholds = np.maximum(
            min_ov,
            np.floor(0.25 * nuc_areas[nids]).astype(np.int64),
        )
        strong = counts >= thresholds
        if np.any(strong):
            cand_nids = nids[strong]
            cand_counts = counts[strong]
        else:
            top_idx = int(np.argmax(counts))
            cand_nids = nids[top_idx : top_idx + 1]
            cand_counts = counts[top_idx : top_idx + 1]

        blob_records.append((cid, slc, cand_nids))
        for nid_val, cnt_val in zip(cand_nids, cand_counts):
            nid_int = int(nid_val)
            cnt_int = int(cnt_val)
            prev = best_claim.get(nid_int)
            if prev is None or cnt_int > prev[0] or (cnt_int == prev[0] and cid < prev[1]):
                best_claim[nid_int] = (cnt_int, cid)

    reconciled_cyto = np.zeros_like(nuc_u32)
    matched_lut = np.zeros(max_nuc + 1, dtype=bool)

    for cid, slc, cand_nids in blob_records:
        enclosed_nids = [
            int(nid) for nid in cand_nids if best_claim.get(int(nid), (0, -1))[1] == cid
        ]
        if not enclosed_nids:
            continue

        px = cyto_i64[slc] == cid
        if len(enclosed_nids) == 1:
            nid = enclosed_nids[0]
            reconciled_cyto[slc][px] = nid
            matched_lut[nid] = True
        else:
            sub_nuc = nuc_u32[slc]
            seed_markers = np.zeros(sub_nuc.shape, dtype=np.int32)
            for nid in enclosed_nids:
                seed_markers[px & (sub_nuc == nid)] = nid
            # Pad with 1 False border pixel so tight find_objects slices compute true boundary EDT.
            px_pad = np.pad(px, 1, mode="constant", constant_values=False)
            dist = distance_transform_edt(px_pad)[1:-1, 1:-1]
            ws = watershed(-dist, markers=seed_markers, mask=px)
            ws_pos = ws > 0
            reconciled_cyto[slc][ws_pos] = ws[ws_pos].astype(np.uint32, copy=False)
            for nid in enclosed_nids:
                matched_lut[nid] = True

    nuc_pos = nuc_u32 > 0
    reconciled_cyto[nuc_pos] = np.where(
        matched_lut[nuc_u32[nuc_pos]],
        nuc_u32[nuc_pos],
        np.uint32(0),
    )
    return nuc_u32, reconciled_cyto


class SegmentationBackend(ABC):
    """Abstract base class for segmentation backends.

    - Subclasses define ``name``, ``supports_cytoplasm``, ``is_available()``,
      ``get_default_params()``, and ``segment()``
    """

    name: str = "BaseBackend"
    supports_cytoplasm: bool = False

    @abstractmethod
    def is_available(self) -> bool:
        """Returns True if this backend's dependencies are installed and importable."""
        ...

    @abstractmethod
    def segment(
        self,
        image: np.ndarray,
        nuclear_channel: int,
        membrane_channel: Optional[int],
        diameter: Optional[float],
        device: str,
        expand_radius: int = 0,
        **kwargs: Any,
    ) -> Dict[str, Optional[np.ndarray]]:
        """Run segmentation on *image* and return ``{'nuclear': mask, 'cytoplasm': mask|None}``."""
        ...

    @abstractmethod
    def get_default_params(self) -> Dict[str, Any]:
        """Return default parameter dictionary accepted by ``segment()`` for UI population."""
        ...

    def _preprocess_channel(
        self,
        channel: np.ndarray,
        gaussian_sigma: float = 0.0,
        norm_pmin: Optional[float] = 1.0,
        norm_pmax: Optional[float] = 99.8,
        *,
        clip: bool = True,
    ) -> np.ndarray:
        """Convert a 2D channel to float32, optionally smooth and percentile-normalize."""
        arr = np.asarray(channel, dtype=np.float32)
        if arr.size == 0:
            return arr
        if not np.all(np.isfinite(arr)):
            arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0).astype(
                np.float32, copy=False
            )

        if gaussian_sigma is not None and float(gaussian_sigma) > 0.0:
            from scipy.ndimage import gaussian_filter

            arr = gaussian_filter(arr, sigma=float(gaussian_sigma)).astype(np.float32, copy=False)

        if (
            norm_pmin is not None
            and norm_pmax is not None
            and float(norm_pmax) > float(norm_pmin)
        ):
            p_low, p_high = np.percentile(arr, [float(norm_pmin), float(norm_pmax)])
            if clip:
                if p_high <= p_low:
                    arr = np.zeros_like(arr, dtype=np.float32)
                else:
                    arr = np.clip((arr - p_low) / (p_high - p_low), 0.0, 1.0).astype(np.float32)
            else:
                p_low_f = np.float32(p_low)
                p_high_f = np.float32(p_high)
                eps_f = np.float32(1e-20)
                arr = ((arr - p_low_f) / (p_high_f - p_low_f + eps_f)).astype(
                    np.float32, copy=False
                )

        return arr

    def _filter_mask_by_area(
        self,
        mask: Optional[np.ndarray],
        min_area: int = 0,
        max_area: int = 0,
    ) -> Optional[np.ndarray]:
        """Filter labeled objects by pixel area using bincount and relabel sequentially."""
        if mask is None:
            return None

        labels = np.asarray(mask)
        if labels.size == 0:
            return np.zeros(labels.shape, dtype=np.uint32)

        if np.issubdtype(labels.dtype, np.floating):
            labels = np.rint(np.nan_to_num(labels, nan=0.0, posinf=0.0, neginf=0.0))

        min_a = int(min_area or 0)
        max_a = int(max_area or 0)
        if min_a <= 0 and max_a <= 0:
            return np.maximum(labels, 0).astype(np.uint32, copy=False)

        labels_i64 = np.maximum(labels, 0).astype(np.int64, copy=False)
        max_lbl = int(labels_i64.max())
        if max_lbl <= 0:
            return np.zeros(labels.shape, dtype=np.uint32)

        counts = np.bincount(labels_i64.ravel())
        keep = np.ones(counts.shape[0], dtype=bool)
        keep[0] = False
        if min_a > 0:
            keep &= counts >= min_a
        if max_a > 0:
            keep &= counts <= max_a

        remap = np.zeros(counts.shape[0], dtype=np.uint32)
        n_kept = int(np.count_nonzero(keep))
        if n_kept > 0:
            remap[keep] = np.arange(1, n_kept + 1, dtype=np.uint32)
        return remap[labels_i64]

    def _expand_nuclear_to_cytoplasm(
        self,
        nuclear_mask: np.ndarray,
        expand_radius: int,
        mode: str = "distance",
        membrane_image: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Expand nuclei outward by ``expand_radius`` px via distance or membrane watershed."""
        nuc = np.asarray(nuclear_mask)
        if expand_radius <= 0 or nuc.size == 0 or int(nuc.max()) == 0:
            return nuc.copy()

        from skimage.segmentation import expand_labels

        expanded = expand_labels(nuc, distance=int(expand_radius))
        mode_norm = (mode or "distance").strip().lower()
        if mode_norm != "watershed" or membrane_image is None:
            return expanded

        mem = np.nan_to_num(
            np.asarray(membrane_image, dtype=np.float32),
            nan=0.0,
            posinf=0.0,
            neginf=0.0,
        )
        if mem.shape != nuc.shape:
            return expanded

        from scipy.ndimage import gaussian_filter
        from skimage.segmentation import watershed

        smoothed = gaussian_filter(mem, sigma=1.0)
        s_max = float(np.max(smoothed))
        s_min = float(np.min(smoothed))
        if (not np.isfinite(s_max)) or (not np.isfinite(s_min)) or s_max <= s_min:
            return expanded
        elevation = s_max - smoothed
        ws = watershed(elevation, markers=nuc, mask=(expanded > 0))
        out_dtype = nuc.dtype if np.issubdtype(nuc.dtype, np.integer) else np.uint32
        return ws.astype(out_dtype, copy=False)

    @staticmethod
    def _parse_extra_kwargs(extra_kwargs: Any) -> Dict[str, Any]:
        """Safely parse optional native extra kwargs from a dict or JSON string."""
        if extra_kwargs is None:
            return {}
        if isinstance(extra_kwargs, dict):
            return {str(k): v for k, v in extra_kwargs.items()}
        if isinstance(extra_kwargs, str):
            raw = extra_kwargs.strip()
            if not raw:
                return {}
            try:
                parsed = json.loads(raw)
            except (ValueError, TypeError):
                return {}
            if isinstance(parsed, dict):
                return {str(k): v for k, v in parsed.items()}
            return {}
        return {}

    def reconcile_nuclear_and_cytoplasm_masks(
        self,
        nuclear_mask: np.ndarray,
        cytoplasm_mask: Optional[np.ndarray],
        min_nuclear_overlap_px: int = 1,
    ) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        """Reconcile cytoplasm blobs 1-to-1 with nuclear mask IDs."""
        return reconcile_nuclear_and_cytoplasm_masks(
            nuclear_mask,
            cytoplasm_mask,
            min_nuclear_overlap_px=min_nuclear_overlap_px,
        )
