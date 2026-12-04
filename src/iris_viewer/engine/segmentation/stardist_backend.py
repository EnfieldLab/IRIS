"""StarDist 2D star-convex polygon nuclear segmentation backend."""
from __future__ import annotations

import gc
import importlib.util
import inspect
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np

from iris_common.logging import iris_log, log_warn

from .base import SegmentationBackend, configure_segmentation_env, has_modules


def _has_stardist_cext() -> bool:
    """Check whether the compiled ``stardist2d`` C-extension is present without heavy imports."""
    if "stardist.lib.stardist2d" in sys.modules:
        return sys.modules["stardist.lib.stardist2d"] is not None
    if "stardist" in sys.modules:
        mod = sys.modules["stardist"]
        if mod is None:
            return False
        mod_file = getattr(mod, "__file__", None)
        if mod_file is None:
            return True
        return any((Path(mod_file).parent / "lib").glob("stardist2d*"))
    try:
        spec = importlib.util.find_spec("stardist")
    except (ImportError, ModuleNotFoundError, ValueError):
        return False
    if spec is None:
        return False
    if not spec.submodule_search_locations:
        return True
    return any(any((Path(loc) / "lib").glob("stardist2d*")) for loc in spec.submodule_search_locations)


def _prepare_tensorflow_and_keras_env() -> None:
    """Configure TensorFlow/Keras env guards and GPU memory growth before StarDist import."""
    configure_segmentation_env()
    os.environ.setdefault("TF_FORCE_GPU_ALLOW_GROWTH", "true")
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

    keras_backend = os.environ.get("KERAS_BACKEND", "").strip().lower()
    if keras_backend in ("torch", "jax"):
        log_warn(
            "IRIS-Viewer",
            "Segmentation",
            f"Overriding KERAS_BACKEND='{keras_backend}' to 'tensorflow' for StarDist.",
        )
        os.environ["KERAS_BACKEND"] = "tensorflow"

    if os.environ.get("TF_USE_LEGACY_KERAS", "").strip() == "1" and not has_modules("tf_keras"):
        log_warn(
            "IRIS-Viewer",
            "Segmentation",
            "TF_USE_LEGACY_KERAS=1 requested without 'tf_keras' installed; "
            "switching TF_USE_LEGACY_KERAS to '0'.",
        )
        os.environ["TF_USE_LEGACY_KERAS"] = "0"

    try:
        if not ("tensorflow" in sys.modules and sys.modules["tensorflow"] is None):
            import tensorflow as tf

            tf_config = getattr(tf, "config", None)
            list_gpus = getattr(tf_config, "list_physical_devices", None)
            exp_mod = getattr(tf_config, "experimental", None)
            set_growth = getattr(exp_mod, "set_memory_growth", None)
            if callable(list_gpus) and callable(set_growth):
                for gpu in list_gpus("GPU") or ():
                    set_growth(gpu, True)
    except Exception:
        pass


def _load_stardist_pretrained_safe(stardist_cls: Any, model_name_raw: str) -> Any:
    """Load a pretrained StarDist2D model with Windows symlink-privilege fallback."""
    try:
        return stardist_cls.from_pretrained(model_name_raw)
    except OSError:
        keras_home = Path(
            os.path.expanduser(
                os.environ.get("KERAS_HOME", "").strip() or str(Path.home() / ".keras")
            )
        )
        base_dir = keras_home / "models" / "StarDist2D" / model_name_raw
        extracted = base_dir / f"{model_name_raw}_extracted"
        target = base_dir / model_name_raw
        if extracted.is_dir() and (extracted / "config.json").is_file():
            shutil.copytree(extracted, target, dirs_exist_ok=True)
            return stardist_cls(None, name=target.name, basedir=str(target.parent))
        raise


class StardistBackend(SegmentationBackend):
    """StarDist 2D star-convex polygon nuclear segmentation backend.

    - Runs pretrained or local ``StarDist2D`` models on a single nuclear plane
    - Supports optional distance or membrane-guided watershed cytoplasm expansion
    """

    name = "StarDist"
    supports_cytoplasm = False

    def __init__(self) -> None:
        self._cached_model = None
        self._cached_model_name = None

    def is_available(self) -> bool:
        """Return True when ``stardist``, ``csbdeep``, ``tensorflow``, and C-ext are available."""
        return has_modules("stardist", "csbdeep", "tensorflow") and _has_stardist_cext()

    def get_default_params(self) -> Dict[str, Any]:
        """Return default StarDist parameters for UI and pipeline steps."""
        return {
            "model_name": "2D_versatile_fluo",
            "prob_thresh": 0.5,
            "nms_thresh": 0.4,
            "use_model_default_thresholds": True,
            "scale": 1.0,
            "sparse": True,
            "n_tiles_grid": 0,
            "normalize_input": True,
            "pre_normalize_clip": False,
            "norm_pmin": 1.0,
            "norm_pmax": 99.8,
            "gaussian_sigma": 0.0,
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
        """Segment nuclei from ``nuclear_channel`` and optionally expand to cytoplasm.

        - Extracts and normalizes ``nuclear_channel`` for ``StarDist2D.predict_instances``
        - Expands nuclei via distance transform or watershed when ``expand_radius > 0``
        """
        _prepare_tensorflow_and_keras_env()
        from stardist.models import StarDist2D

        model_name_raw = str(kwargs.get("model_name") or "2D_versatile_fluo").strip()
        expanded_dir = os.path.expanduser(model_name_raw)
        is_local_dir = os.path.isdir(expanded_dir)
        cache_key = expanded_dir if is_local_dir else model_name_raw

        if "use_model_default_thresholds" in kwargs:
            use_defaults = bool(kwargs["use_model_default_thresholds"])
        else:
            use_defaults = (
                kwargs.get("prob_thresh") is None and kwargs.get("nms_thresh") is None
            )
        raw_prob = kwargs.get("prob_thresh", 0.5)
        raw_nms = kwargs.get("nms_thresh", 0.4)
        prob_thresh = None if (use_defaults or raw_prob is None) else float(raw_prob)
        nms_thresh = None if (use_defaults or raw_nms is None) else float(raw_nms)
        raw_scale = kwargs.get("scale", None)
        scale_val = float(raw_scale) if raw_scale is not None else 0.0
        scale = scale_val if (scale_val > 0.0 and abs(scale_val - 1.0) >= 1e-6) else None
        sparse = bool(kwargs.get("sparse", True))
        n_tiles_grid = int(kwargs.get("n_tiles_grid", 0) or 0)

        do_normalize = bool(kwargs.get("normalize_input", True))
        pre_normalize_clip = bool(kwargs.get("pre_normalize_clip", False))
        pmin = kwargs.get("norm_pmin", 1.0)
        pmax = kwargs.get("norm_pmax", 99.8)
        gaussian_sigma = float(kwargs.get("gaussian_sigma", 0.0))
        min_cell_area = int(kwargs.get("min_cell_area", 0) or 0)
        max_cell_area = int(kwargs.get("max_cell_area", 0) or 0)
        expand_radius = int(expand_radius or 0)
        expansion_mode = str(kwargs.get("expansion_mode", "distance"))
        extra_kw = self._parse_extra_kwargs(kwargs.get("extra_kwargs"))

        if self._cached_model is None or self._cached_model_name != cache_key:
            if is_local_dir:
                local_path = Path(expanded_dir)
                self._cached_model = StarDist2D(
                    None,
                    name=local_path.name,
                    basedir=str(local_path.parent),
                )
            else:
                self._cached_model = _load_stardist_pretrained_safe(StarDist2D, model_name_raw)
            self._cached_model_name = cache_key

        nuc_raw = np.asarray(image[nuclear_channel] if image.ndim == 3 else image)
        mem_raw = (
            np.asarray(image[membrane_channel])
            if (
                image.ndim == 3
                and membrane_channel is not None
                and membrane_channel != nuclear_channel
            )
            else None
        )

        nuc_img = np.ascontiguousarray(
            self._preprocess_channel(
                nuc_raw,
                gaussian_sigma=gaussian_sigma,
                norm_pmin=pmin if do_normalize else None,
                norm_pmax=pmax if do_normalize else None,
                clip=pre_normalize_clip,
            ),
            dtype=np.float32,
        )

        model_cfg = getattr(self._cached_model, "config", None)
        n_chan_in = (
            int(getattr(model_cfg, "n_channel_in", 1) or 1)
            if model_cfg is not None
            else 1
        )
        if n_chan_in > 1 and nuc_img.ndim == 2:
            raise ValueError(
                f"StarDist model '{model_name_raw}' requires {n_chan_in} input channels "
                f"but received a single 2D nuclear plane. Choose a single-channel "
                f"nuclear model such as '2D_versatile_fluo'."
            )

        h, w = nuc_img.shape
        if n_tiles_grid > 0:
            n_tiles = (n_tiles_grid, n_tiles_grid)
        else:
            n_tiles = (max(1, int(np.ceil(h / 1024))), max(1, int(np.ceil(w / 1024))))

        predict_kw: Dict[str, Any] = {
            "prob_thresh": prob_thresh,
            "nms_thresh": nms_thresh,
            "n_tiles": n_tiles,
            "sparse": sparse,
            "scale": scale,
            "show_tile_progress": False,
        }
        predict_kw.update(extra_kw)

        pred_sig = inspect.signature(self._cached_model.predict_instances)
        if not any(
            p.kind == inspect.Parameter.VAR_KEYWORD
            for p in pred_sig.parameters.values()
        ):
            accepted = set(pred_sig.parameters.keys())
            predict_kw = {k: v for k, v in predict_kw.items() if k in accepted}

        t0 = time.perf_counter()
        iris_log(
            "IRIS-Viewer",
            "Segmentation",
            f"StarDist '{model_name_raw}' running (shape={nuc_img.shape}, tiles={n_tiles})...",
        )

        labels, _ = self._cached_model.predict_instances(nuc_img, **predict_kw)
        gc.collect()

        labels = self._filter_mask_by_area(
            labels, min_area=min_cell_area, max_area=max_cell_area
        ).astype(np.uint32)

        if expand_radius > 0:
            cyto = self._expand_nuclear_to_cytoplasm(
                labels,
                expand_radius,
                mode=expansion_mode,
                membrane_image=mem_raw,
            ).astype(np.uint32)
        else:
            cyto = None

        n_nuc = int((np.unique(labels) > 0).sum())
        n_cyto = int((np.unique(cyto) > 0).sum()) if cyto is not None else 0
        iris_log(
            "IRIS-Viewer",
            "Segmentation",
            f"StarDist '{model_name_raw}' complete in {time.perf_counter() - t0:.2f}s "
            f"(N={n_nuc} nuclear, {n_cyto} cytoplasm)",
        )

        return {"nuclear": labels, "cytoplasm": cyto}
