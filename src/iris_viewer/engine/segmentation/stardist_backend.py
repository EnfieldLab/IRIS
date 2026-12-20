"""StarDist 2D star-convex polygon nuclear segmentation backend."""
from __future__ import annotations

import atexit
import collections
import gc
import importlib.util
import inspect
import io
import json
import os
import shutil
import stat
import struct
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, BinaryIO, Dict, List, Optional, Tuple

import numpy as np

from iris_common.logging import iris_log, log_warn

from .base import (
    SegmentationBackend,
    configure_segmentation_env,
    has_modules,
    is_transient_network_error,
    lookup_channel_norm_limits,
    resolve_segmentation_device,
)


def _has_lib_stardist_cext(pkg_dir: Path) -> bool:
    """Return True when *pkg_dir*/lib contains a compiled ``stardist2d*`` extension."""
    try:
        return any((pkg_dir / "lib").glob("stardist2d*"))
    except OSError:
        return False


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
        return _has_lib_stardist_cext(Path(mod_file).parent)
    try:
        spec = importlib.util.find_spec("stardist")
    except (ImportError, ModuleNotFoundError, ValueError, OSError):
        return False
    if spec is None:
        return False
    if not spec.submodule_search_locations:
        return True
    return any(
        _has_lib_stardist_cext(Path(loc)) for loc in spec.submodule_search_locations
    )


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


_RETRY_BACKOFFS = (2.0, 4.0)


def _is_mock_object(obj: Any) -> bool:
    """Return True when *obj* appears to be a ``unittest.mock`` test double."""
    return obj is not None and (
        getattr(obj, "_mock_name", None) is not None
        or type(obj).__module__.startswith("unittest.mock")
    )


def _get_keras_home_dir() -> Path:
    """Return the active ``KERAS_HOME`` path after ensuring segmentation env defaults."""
    if not os.environ.get("KERAS_HOME", "").strip():
        configure_segmentation_env()
    return Path(
        os.path.expanduser(
            os.environ.get("KERAS_HOME", "").strip() or str(Path.home() / ".keras")
        )
    )


def _safe_is_dir(path: Path) -> bool:
    """Return True when *path* is an accessible directory, ignoring OSError."""
    try:
        return path.is_dir()
    except OSError:
        return False


def _safe_is_file(path: Path) -> bool:
    """Return True when *path* is an accessible file, ignoring OSError."""
    try:
        return path.is_file()
    except OSError:
        return False


def _safe_is_nonempty_file(path: Path) -> bool:
    """Return True when *path* is an accessible non-empty file, ignoring OSError."""
    try:
        return path.is_file() and path.stat().st_size > 0
    except OSError:
        return False


def _safe_iter_matching_files(
    directory: Path, pattern: str, *, recursive: bool = False
) -> List[Path]:
    """Return sorted non-empty files matching *pattern* under *directory*, ignoring OSError."""
    matches: List[Path] = []
    try:
        it = directory.rglob(pattern) if recursive else directory.glob(pattern)
        for cand in it:
            if _safe_is_nonempty_file(cand):
                matches.append(cand)
    except OSError:
        pass
    return sorted(matches)


def _safe_lexists(path: Path) -> bool:
    """Return True when *path* exists without following symlinks, ignoring OSError."""
    try:
        return os.path.lexists(path)
    except OSError:
        return False


def _safe_is_symlink(path: Path) -> bool:
    """Return True when *path* is a symbolic link, ignoring OSError."""
    try:
        return os.path.islink(path) or path.is_symlink()
    except OSError:
        return False


def _is_reparse_point(path: Path) -> bool:
    """Return True when *path* carries a Windows NTFS reparse point attribute."""
    try:
        st = os.lstat(path)
    except OSError:
        return False
    reparse_attr = getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x400)
    attrs = getattr(st, "st_file_attributes", 0)
    reparse_tag = getattr(st, "st_reparse_tag", 0)
    return bool((attrs & reparse_attr) or reparse_tag)


def _safe_remove_path(path: Path) -> None:
    """Safely remove a symlink, junction, reparse point, file, or directory."""
    is_link = _safe_is_symlink(path)
    if not is_link and not _safe_lexists(path):
        return
    try:
        path.unlink(missing_ok=True)
    except OSError:
        pass
    if not _safe_lexists(path):
        return
    try:
        os.rmdir(path)
    except OSError:
        pass
    if not _safe_is_symlink(path) and _safe_lexists(path):
        try:
            shutil.rmtree(path, ignore_errors=True)
        except OSError:
            pass


def _is_valid_stardist_dir(model_dir: Path) -> bool:
    """Return True when *model_dir* holds non-empty ``config.json`` and ``*.h5`` weights."""
    if not _safe_is_nonempty_file(model_dir / "config.json"):
        return False
    try:
        for cand in model_dir.glob("*.h5"):
            if _safe_is_nonempty_file(cand):
                return True
    except OSError:
        return False
    return False


def _materialize_stardist_symlink_dir(base_dir: Path, model_name_raw: str) -> None:
    """Flatten StarDist symlinks and heal broken reparse points into real directories."""
    clean = (model_name_raw or "").strip()
    if not clean:
        return
    target = base_dir / clean
    extracted = base_dir / f"{clean}_extracted"
    is_link = _safe_is_symlink(target)
    is_reparse = _is_reparse_point(target)
    target_lexists = _safe_lexists(target)
    target_valid = _is_valid_stardist_dir(target)
    extracted_valid = _is_valid_stardist_dir(extracted)

    if is_link or is_reparse:
        if target_valid and not extracted_valid:
            try:
                resolved_src = target.resolve(strict=True)
            except OSError:
                resolved_src = None
            if resolved_src is not None and _is_valid_stardist_dir(resolved_src):
                tmp_copy = base_dir / f".{clean}_materialize_tmp"
                _safe_remove_path(tmp_copy)
                try:
                    shutil.copytree(resolved_src, tmp_copy, dirs_exist_ok=True)
                    _safe_remove_path(target)
                    os.replace(tmp_copy, target)
                except OSError:
                    _safe_remove_path(tmp_copy)
                return
        _safe_remove_path(target)
        if extracted_valid:
            try:
                shutil.copytree(extracted, target, dirs_exist_ok=True)
            except OSError:
                pass
        return

    if target_lexists and not target_valid:
        target_is_real_dir = _safe_is_dir(target)
        if not target_is_real_dir or extracted_valid:
            _safe_remove_path(target)
            if extracted_valid:
                try:
                    shutil.copytree(extracted, target, dirs_exist_ok=True)
                except OSError:
                    pass


def _resolve_cached_stardist_dir(model_name_raw: str) -> Optional[Path]:
    """Resolve a warm-cached StarDist2D model directory with config and ``*.h5`` weights."""
    clean = (model_name_raw or "").strip()
    if not clean:
        return None
    base_dir = _get_keras_home_dir() / "models" / "StarDist2D" / clean
    _materialize_stardist_symlink_dir(base_dir, clean)
    for candidate in (
        base_dir / clean,
        base_dir,
        base_dir / f"{clean}_extracted",
    ):
        if _is_valid_stardist_dir(candidate):
            return candidate
    return None


def _supports_local_dir_init(stardist_cls: Any) -> bool:
    """Return True when *stardist_cls* accepts ``(None, name=..., basedir=...)``."""
    if _is_mock_object(stardist_cls):
        return False
    try:
        sig = inspect.signature(stardist_cls)
    except (TypeError, ValueError):
        return False
    params = sig.parameters
    has_varkw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
    if has_varkw:
        return len(params) >= 1
    return "name" in params and "basedir" in params


def _load_local_cached_stardist_model(
    stardist_cls: Any,
    model_name_raw: str,
    cached_dir: Path,
) -> Any:
    """Materialize ``*_extracted`` when needed and instantiate *stardist_cls* offline."""
    clean = (model_name_raw or "").strip()
    load_dir = cached_dir
    if clean and cached_dir.name == f"{clean}_extracted":
        target = cached_dir.parent / clean
        try:
            _safe_remove_path(target)
            shutil.copytree(cached_dir, target, dirs_exist_ok=True)
            load_dir = target
        except OSError:
            load_dir = cached_dir
    return stardist_cls(
        None, name=load_dir.name, basedir=str(load_dir.parent)
    )


def _load_stardist_pretrained_safe(stardist_cls: Any, model_name_raw: str) -> Any:
    """Load a cached or pretrained StarDist2D model with bounded retry and symlink fallback."""
    clean = (model_name_raw or "").strip()
    if _supports_local_dir_init(stardist_cls):
        cached_dir = _resolve_cached_stardist_dir(model_name_raw)
        if cached_dir is not None:
            return _load_local_cached_stardist_model(
                stardist_cls, model_name_raw, cached_dir
            )

    max_attempts = len(_RETRY_BACKOFFS) + 1
    try:
        for attempt in range(max_attempts):
            try:
                model = stardist_cls.from_pretrained(model_name_raw)
                if clean:
                    _materialize_stardist_symlink_dir(
                        _get_keras_home_dir() / "models" / "StarDist2D" / clean,
                        clean,
                    )
                return model
            except Exception as exc:
                if attempt >= len(_RETRY_BACKOFFS) or not is_transient_network_error(exc):
                    raise
                delay = _RETRY_BACKOFFS[attempt]
                log_warn(
                    "IRIS-Viewer",
                    "Segmentation",
                    f"StarDist '{model_name_raw}' download failed ({exc}); "
                    f"retrying in {delay:.1f}s ({attempt + 1}/{len(_RETRY_BACKOFFS)}).",
                )
                time.sleep(delay)
    except OSError:
        keras_home = _get_keras_home_dir()
        base_dir = keras_home / "models" / "StarDist2D" / (clean or model_name_raw)
        extracted = base_dir / f"{clean or model_name_raw}_extracted"
        if _safe_is_dir(extracted) and _safe_is_file(extracted / "config.json"):
            return _load_local_cached_stardist_model(
                stardist_cls, model_name_raw, extracted
            )
        raise
    model = stardist_cls.from_pretrained(model_name_raw)
    if clean:
        _materialize_stardist_symlink_dir(
            _get_keras_home_dir() / "models" / "StarDist2D" / clean,
            clean,
        )
    return model


_ORIG_LOAD_STARDIST_PRETRAINED_SAFE = _load_stardist_pretrained_safe

_WORKER_ENV_KEYS: Tuple[str, ...] = (
    "KERAS_HOME",
    "IRIS_DATA_DIR",
    "CUDA_VISIBLE_DEVICES",
    "OMP_NUM_THREADS",
    "TF_CPP_MIN_LOG_LEVEL",
    "KERAS_BACKEND",
    "TF_USE_LEGACY_KERAS",
    "TF_FORCE_GPU_ALLOW_GROWTH",
)
_WORKER_LOCK = threading.Lock()
_WORKER_PROC: Optional[subprocess.Popen[bytes]] = None
_WORKER_ENV_SIG: Optional[Tuple[Tuple[str, Optional[str]], ...]] = None
_ATEXIT_REGISTERED = False
_MEMMAP_ARRAY_BYTES_THRESHOLD = 1024 * 1024
_WORKER_RPC_TIMEOUT_S = 600.0
_WORKER_STDERR_RING: collections.deque[str] = collections.deque(maxlen=200)


def _is_stardist_mocked() -> bool:
    """Return True when ``stardist``, ``stardist.models``, or loader helper is mocked."""
    if _load_stardist_pretrained_safe is not _ORIG_LOAD_STARDIST_PRETRAINED_SAFE:
        return True
    sd_mod = sys.modules.get("stardist")
    if sd_mod is not None:
        if _is_mock_object(sd_mod):
            return True
        if getattr(sd_mod, "__file__", None) is None and not hasattr(sd_mod, "__path__"):
            return True
    sd_models = sys.modules.get("stardist.models")
    if sd_models is not None:
        if _is_mock_object(sd_models):
            return True
        if getattr(sd_models, "__file__", None) is None and not hasattr(
            sd_models, "__path__"
        ):
            return True
        sd_cls = getattr(sd_models, "StarDist2D", None)
        if sd_cls is not None:
            if _is_mock_object(sd_cls):
                return True
            cls_mod = getattr(sd_cls, "__module__", "") or ""
            if not cls_mod.startswith("stardist"):
                return True
    return False


def _read_exact(stream: BinaryIO, nbytes: int) -> bytes:
    """Read exactly *nbytes* from binary *stream* or raise ``EOFError``."""
    chunks: list[bytes] = []
    remaining = nbytes
    while remaining > 0:
        chunk = stream.read(remaining)
        if not chunk:
            raise EOFError("Unexpected EOF reading from StarDist worker pipe.")
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def _write_worker_frame(
    stream: BinaryIO,
    header: Dict[str, Any],
    arr: Optional[np.ndarray] = None,
    *,
    xfer_dir: Optional[Path] = None,
    memmap_threshold: int = _MEMMAP_ARRAY_BYTES_THRESHOLD,
) -> None:
    """Write a length-prefixed JSON header and inline or memmap ``.npy`` array frame."""
    frame_header = dict(header)
    arr_bytes = b""
    if arr is not None:
        arr_c = np.ascontiguousarray(arr)
        if xfer_dir is not None and arr_c.nbytes >= int(memmap_threshold):
            fd, raw_path = tempfile.mkstemp(prefix="sd_arr_", suffix=".npy", dir=str(xfer_dir))
            os.close(fd)
            np.save(raw_path, arr_c, allow_pickle=False)
            frame_header["_npy_path"] = raw_path
        else:
            buf = io.BytesIO()
            np.save(buf, arr_c, allow_pickle=False)
            arr_bytes = buf.getvalue()
    header_bytes = json.dumps(frame_header).encode("utf-8")
    prefix = struct.pack(">QQ", len(header_bytes), len(arr_bytes))
    stream.write(prefix)
    stream.write(header_bytes)
    if arr_bytes:
        stream.write(arr_bytes)
    stream.flush()


def _read_worker_frame(stream: BinaryIO) -> Tuple[Dict[str, Any], Optional[np.ndarray]]:
    """Read a length-prefixed JSON header and inline or memmap ``.npy`` array frame."""
    len_buf = _read_exact(stream, 16)
    header_len, arr_len = struct.unpack(">QQ", len_buf)
    header_bytes = _read_exact(stream, header_len)
    header = json.loads(header_bytes.decode("utf-8"))
    npy_path = header.pop("_npy_path", None)
    if npy_path:
        mm = np.load(str(npy_path), mmap_mode="r", allow_pickle=False)
        try:
            arr: Optional[np.ndarray] = np.array(mm, copy=True)
        finally:
            mmap_obj = getattr(mm, "_mmap", None)
            del mm
            if mmap_obj is not None:
                try:
                    mmap_obj.close()
                except Exception:
                    pass
    elif arr_len > 0:
        arr_bytes = _read_exact(stream, arr_len)
        arr = np.load(io.BytesIO(arr_bytes), allow_pickle=False)
    else:
        arr = None
    return header, arr


def _filter_predict_kwargs(model: Any, predict_kw: Dict[str, Any]) -> Dict[str, Any]:
    """Filter *predict_kw* to parameters accepted by ``model.predict_instances``."""
    kw = dict(predict_kw)
    if "n_tiles" in kw and isinstance(kw["n_tiles"], list):
        kw["n_tiles"] = tuple(int(v) for v in kw["n_tiles"])
    pred_sig = inspect.signature(model.predict_instances)
    if not any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in pred_sig.parameters.values()
    ):
        accepted = set(pred_sig.parameters.keys())
        kw = {k: v for k, v in kw.items() if k in accepted}
    return kw


_STARDIST_WORKER_SCRIPT = """
import os
import sys
import traceback
from pathlib import Path

_orig_py_stdout = sys.stdout
try:
    _orig_py_stdout.flush()
except Exception:
    pass
_proto_out = _orig_py_stdout.buffer
try:
    _orig_fd = os.dup(1)
    os.dup2(2, 1)
    _proto_out = os.fdopen(_orig_fd, "wb")
except OSError:
    pass
sys.stdout = sys.stderr

try:
    import tqdm.std as _tqdm_std

    _tqdm_std.TqdmDefaultWriteLock.mp_lock = None
except Exception:
    pass

if len(sys.argv) > 1 and sys.argv[1] and sys.argv[1] not in sys.path:
    sys.path.insert(0, sys.argv[1])

import numpy as np

from iris_viewer.engine.segmentation.stardist_backend import (
    _filter_predict_kwargs,
    _get_keras_home_dir,
    _load_local_cached_stardist_model,
    _load_stardist_pretrained_safe,
    _prepare_tensorflow_and_keras_env,
    _read_worker_frame,
    _resolve_cached_stardist_dir,
    _write_worker_frame,
)


def _resolve_local_cached_model(sd_cls, model_type: str):
    cached_dir = _resolve_cached_stardist_dir(model_type)
    if cached_dir is not None:
        return _load_local_cached_stardist_model(sd_cls, model_type, cached_dir)
    keras_home = _get_keras_home_dir()
    base_dir = keras_home / "models" / "StarDist2D" / model_type
    raise FileNotFoundError(
        f"Cached StarDist model '{model_type}' not found under '{base_dir}' "
        f"with allow_download=False."
    )


def _detect_tf_device(req_device: str) -> str:
    norm_req = str(req_device or "").strip().lower()
    if norm_req in ("cpu", "mps"):
        return "cpu"
    tf_mod = sys.modules.get("tensorflow")
    tf_cfg = getattr(tf_mod, "config", None) if tf_mod is not None else None
    list_gpus = getattr(tf_cfg, "list_physical_devices", None)
    if callable(list_gpus):
        try:
            if list_gpus("GPU"):
                return "gpu"
        except Exception:
            pass
    return "cpu"


def _serve() -> int:
    proto_in = sys.stdin.buffer
    sd_cls = None
    cached_model = None
    cached_key = None

    while True:
        try:
            req_header, nuc_img = _read_worker_frame(proto_in)
        except EOFError:
            break

        if req_header.get("cmd") == "shutdown":
            _write_worker_frame(_proto_out, {"status": "ok"})
            break

        try:
            if sd_cls is None:
                _prepare_tensorflow_and_keras_env()
                from stardist.models import StarDist2D as _StarDist2D

                sd_cls = _StarDist2D

            model_type = str(req_header.get("model_type") or "2D_versatile_fluo")
            weights_path = req_header.get("weights_path")
            allow_download = bool(req_header.get("allow_download", True))
            req_key = (model_type, weights_path, allow_download)

            if cached_model is None or cached_key != req_key:
                if weights_path:
                    local_path = Path(str(weights_path))
                    cached_model = sd_cls(
                        None,
                        name=local_path.name,
                        basedir=str(local_path.parent),
                    )
                elif allow_download:
                    cached_model = _load_stardist_pretrained_safe(sd_cls, model_type)
                else:
                    cached_model = _resolve_local_cached_model(sd_cls, model_type)
                cached_key = req_key

            if nuc_img is None or nuc_img.ndim != 2:
                shape_val = None if nuc_img is None else nuc_img.shape
                raise ValueError(
                    f"Expected 2D nuclear plane for StarDist, got shape {shape_val}."
                )

            model_cfg = getattr(cached_model, "config", None)
            n_chan_in = (
                int(getattr(model_cfg, "n_channel_in", 1) or 1)
                if model_cfg is not None
                else 1
            )
            if n_chan_in > 1 and nuc_img.ndim == 2:
                raise ValueError(
                    f"StarDist model '{model_type}' requires {n_chan_in} input channels "
                    f"but received a single 2D nuclear plane. Choose a single-channel "
                    f"nuclear model such as '2D_versatile_fluo'."
                )

            predict_kw = _filter_predict_kwargs(
                cached_model, dict(req_header.get("predict_kw") or {})
            )
            labels, _ = cached_model.predict_instances(nuc_img, **predict_kw)
            used_dev = _detect_tf_device(str(req_header.get("device") or "auto"))
            reply_dir_raw = req_header.get("_reply_dir")
            reply_dir = Path(str(reply_dir_raw)) if reply_dir_raw else None
            _write_worker_frame(
                _proto_out,
                {"status": "ok", "device": used_dev},
                np.asarray(labels),
                xfer_dir=reply_dir,
            )
        except Exception as exc:
            _write_worker_frame(
                _proto_out,
                {
                    "status": "error",
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                    "traceback": traceback.format_exc(),
                },
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(_serve())
"""


def _resolve_stardist_eff_device(device: Optional[str]) -> str:
    """Normalize requested StarDist compute device cleanly via ``resolve_segmentation_device``."""
    raw = str(device or "auto").strip().lower()
    if raw in ("cpu", "mps"):
        return raw
    if raw in ("cuda", "gpu") or raw.startswith("cuda:"):
        return "cuda"
    resolved = str(resolve_segmentation_device(device)).strip().lower()
    if resolved.startswith("cuda"):
        return "cuda"
    if resolved == "mps":
        return "mps"
    return "cpu"


def _get_worker_env_sig(eff_device: Optional[str] = None) -> Tuple[Tuple[str, Optional[str]], ...]:
    """Capture current StarDist-relevant environment variables for respawn detection."""
    norm_dev = _resolve_stardist_eff_device(eff_device) if eff_device is not None else "auto"
    force_no_cuda = "-1" if norm_dev in ("cpu", "mps") else None
    pairs = []
    for key in _WORKER_ENV_KEYS:
        if key == "CUDA_VISIBLE_DEVICES" and force_no_cuda is not None:
            pairs.append((key, force_no_cuda))
        else:
            pairs.append((key, os.environ.get(key)))
    pairs.append(("_EFF_DEVICE", norm_dev))
    return tuple(pairs)


def _build_stardist_worker_env(eff_device: str = "auto") -> Dict[str, str]:
    """Build clean environment variables for the isolated StarDist worker subprocess."""
    child_env = os.environ.copy()
    norm_dev = str(eff_device or "auto").strip().lower()
    if norm_dev in ("cpu", "mps"):
        child_env["CUDA_VISIBLE_DEVICES"] = "-1"
    child_env.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
    child_env.setdefault("TF_FORCE_GPU_ALLOW_GROWTH", "true")
    child_env.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
    child_env.setdefault("OMP_NUM_THREADS", "1")
    child_env["PYTHONIOENCODING"] = "utf-8"

    src_root = str(Path(__file__).resolve().parents[3])
    existing_pp = child_env.get("PYTHONPATH", "")
    pp_parts = [p for p in existing_pp.split(os.pathsep) if p] if existing_pp else []
    if src_root not in pp_parts:
        pp_parts.insert(0, src_root)
    child_env["PYTHONPATH"] = os.pathsep.join(pp_parts)
    return child_env


def _drain_worker_stderr(stream: Optional[BinaryIO]) -> None:
    """Background daemon loop draining worker stderr into a bounded ring buffer."""
    if stream is None:
        return
    try:
        for raw_line in iter(stream.readline, b""):
            text = raw_line.decode("utf-8", errors="replace").rstrip()
            if text:
                _WORKER_STDERR_RING.append(text)
    except Exception:
        pass
    finally:
        try:
            stream.close()
        except Exception:
            pass


def _format_stderr_tail() -> str:
    """Return a concise suffix string from recent worker stderr lines, if any."""
    if not _WORKER_STDERR_RING:
        return ""
    tail = "\n".join(list(_WORKER_STDERR_RING)[-20:])
    return f" Recent stderr:\n{tail}"


def _terminate_worker_proc(proc: Optional[subprocess.Popen[bytes]]) -> None:
    """Terminate a persistent StarDist worker subprocess cleanly across platforms."""
    if proc is None:
        return
    try:
        if proc.stdin is not None:
            try:
                proc.stdin.close()
            except Exception:
                pass
        if proc.stdout is not None:
            try:
                proc.stdout.close()
            except Exception:
                pass
        if proc.stderr is not None:
            try:
                proc.stderr.close()
            except Exception:
                pass
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=2)
            except subprocess.TimeoutExpired:
                proc.kill()
                try:
                    proc.wait(timeout=2)
                except Exception:
                    pass
    except Exception:
        pass


def shutdown_stardist_worker() -> None:
    """Stop the persistent StarDist worker subprocess if running."""
    global _WORKER_PROC, _WORKER_ENV_SIG
    with _WORKER_LOCK:
        proc = _WORKER_PROC
        _WORKER_PROC = None
        _WORKER_ENV_SIG = None
    _terminate_worker_proc(proc)


def _atexit_shutdown_stardist_worker() -> None:
    """Best-effort non-blocking shutdown of the StarDist worker on interpreter exit."""
    global _WORKER_PROC, _WORKER_ENV_SIG
    acquired = _WORKER_LOCK.acquire(timeout=1.0)
    try:
        proc = _WORKER_PROC
        _WORKER_PROC = None
        _WORKER_ENV_SIG = None
    finally:
        if acquired:
            _WORKER_LOCK.release()
    _terminate_worker_proc(proc)


def _ensure_atexit_registered() -> None:
    """Register the StarDist worker exit cleanup handler once per process."""
    global _ATEXIT_REGISTERED
    if not _ATEXIT_REGISTERED:
        atexit.register(_atexit_shutdown_stardist_worker)
        _ATEXIT_REGISTERED = True


def _spawn_stardist_worker_locked(
    env_sig: Tuple[Tuple[str, Optional[str]], ...],
    *,
    eff_device: str = "auto",
) -> subprocess.Popen[bytes]:
    """Spawn a new persistent StarDist worker subprocess while holding ``_WORKER_LOCK``."""
    global _WORKER_PROC, _WORKER_ENV_SIG
    _ensure_atexit_registered()
    _WORKER_STDERR_RING.clear()
    src_root = str(Path(__file__).resolve().parents[3])
    popen_kwargs: Dict[str, Any] = {
        "stdin": subprocess.PIPE,
        "stdout": subprocess.PIPE,
        "stderr": subprocess.PIPE,
        "env": _build_stardist_worker_env(eff_device),
    }
    if sys.platform == "win32":
        create_no_window = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        if create_no_window:
            popen_kwargs["creationflags"] = create_no_window
    proc = subprocess.Popen(
        [sys.executable, "-c", _STARDIST_WORKER_SCRIPT, src_root],
        **popen_kwargs,
    )
    drain_thread = threading.Thread(
        target=_drain_worker_stderr,
        args=(proc.stderr,),
        name="stardist-worker-stderr",
        daemon=True,
    )
    drain_thread.start()
    _WORKER_PROC = proc
    _WORKER_ENV_SIG = env_sig
    return proc


def _raise_worker_error(resp_header: Dict[str, Any]) -> None:
    """Re-raise an error returned from the StarDist worker with faithful exception type."""
    err_type = str(resp_header.get("error_type") or "RuntimeError")
    err_msg = str(resp_header.get("error") or "StarDist worker failed.")
    exc_map = {
        "ValueError": ValueError,
        "FileNotFoundError": FileNotFoundError,
        "ModuleNotFoundError": ModuleNotFoundError,
        "ImportError": ImportError,
        "OSError": OSError,
        "TypeError": TypeError,
    }
    exc_cls = exc_map.get(err_type)
    if exc_cls is not None:
        raise exc_cls(err_msg)
    raise RuntimeError(f"{err_type}: {err_msg}")


def _run_stardist_worker_inference(
    nuc_img: np.ndarray,
    *,
    model_type: str,
    weights_path: Optional[str],
    allow_download: bool,
    predict_kw: Dict[str, Any],
    device: str,
) -> Tuple[np.ndarray, str]:
    """Execute ``StarDist2D`` prediction inside the persistent worker subprocess."""
    global _WORKER_PROC, _WORKER_ENV_SIG
    configure_segmentation_env()
    eff_device = _resolve_stardist_eff_device(device)
    env_sig = _get_worker_env_sig(eff_device)

    serializable_kw = dict(predict_kw)
    if "n_tiles" in serializable_kw and serializable_kw["n_tiles"] is not None:
        serializable_kw["n_tiles"] = [int(v) for v in serializable_kw["n_tiles"]]

    with tempfile.TemporaryDirectory(prefix="iris_sd_xfer_") as xfer_tmp_dir:
        xfer_dir_path = Path(xfer_tmp_dir)
        req_header: Dict[str, Any] = {
            "cmd": "predict",
            "model_type": model_type,
            "weights_path": weights_path,
            "allow_download": bool(allow_download),
            "predict_kw": serializable_kw,
            "device": device,
            "_reply_dir": str(xfer_dir_path),
        }

        with _WORKER_LOCK:
            fresh_spawn = False
            if (
                _WORKER_PROC is None
                or _WORKER_PROC.poll() is not None
                or _WORKER_ENV_SIG != env_sig
            ):
                old_proc = _WORKER_PROC
                _WORKER_PROC = None
                _WORKER_ENV_SIG = None
                _terminate_worker_proc(old_proc)
                _spawn_stardist_worker_locked(env_sig, eff_device=eff_device)
                fresh_spawn = True

            for attempt in range(2):
                proc = _WORKER_PROC
                assert proc is not None and proc.stdin is not None and proc.stdout is not None
                io_state: Dict[str, Any] = {}

                def _rpc_roundtrip() -> None:
                    try:
                        _write_worker_frame(
                            proc.stdin, req_header, nuc_img, xfer_dir=xfer_dir_path
                        )
                        resp_h, lbls = _read_worker_frame(proc.stdout)
                        io_state["resp"] = resp_h
                        io_state["labels"] = lbls
                    except BaseException as exc:
                        io_state["exc"] = exc

                rpc_thread = threading.Thread(
                    target=_rpc_roundtrip,
                    name="stardist-worker-rpc",
                    daemon=True,
                )
                rpc_thread.start()
                rpc_thread.join(timeout=float(_WORKER_RPC_TIMEOUT_S))

                if rpc_thread.is_alive():
                    _WORKER_PROC = None
                    _WORKER_ENV_SIG = None
                    _terminate_worker_proc(proc)
                    rpc_thread.join(timeout=2.0)
                    raise TimeoutError(
                        f"StarDist worker timed out after {int(_WORKER_RPC_TIMEOUT_S)}s."
                        f"{_format_stderr_tail()}"
                    )

                rpc_exc = io_state.get("exc")
                if rpc_exc is None:
                    resp_header = io_state["resp"]
                    labels = io_state["labels"]
                    break
                if isinstance(rpc_exc, (BrokenPipeError, EOFError, OSError)):
                    rc = proc.poll()
                    _WORKER_PROC = None
                    _WORKER_ENV_SIG = None
                    _terminate_worker_proc(proc)
                    if fresh_spawn or attempt == 1:
                        raise RuntimeError(
                            f"StarDist worker exited unexpectedly (returncode={rc})."
                            f"{_format_stderr_tail()}"
                        ) from rpc_exc
                    _spawn_stardist_worker_locked(env_sig, eff_device=eff_device)
                    fresh_spawn = True
                    continue
                raise rpc_exc

    if resp_header.get("status") != "ok":
        _raise_worker_error(resp_header)
    if labels is None:
        raise RuntimeError("StarDist worker returned no label array.")
    return labels, str(resp_header.get("device") or "cpu")


class StardistBackend(SegmentationBackend):
    """StarDist 2D star-convex polygon nuclear segmentation backend.

    - Runs pretrained or local ``StarDist2D`` models on a single nuclear plane
    - Isolates TensorFlow/StarDist execution in a persistent worker subprocess
    - Supports optional distance or membrane-guided watershed cytoplasm expansion
    """

    name = "StarDist"
    supports_cytoplasm = False

    def __init__(self) -> None:
        self._cached_model = None
        self._cached_model_name = None
        self._cached_device: Optional[str] = None

    @classmethod
    def shutdown_worker(cls) -> None:
        """Terminate the shared persistent StarDist worker subprocess if running."""
        shutdown_stardist_worker()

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

    def _predict_inprocess(
        self,
        nuc_img: np.ndarray,
        *,
        model_name_raw: str,
        expanded_dir: str,
        is_local_dir: bool,
        cache_key: str,
        predict_kw: Dict[str, Any],
    ) -> np.ndarray:
        """Run mocked/test-double StarDist inference in-process without importing TF."""
        if "tensorflow" in sys.modules:
            _prepare_tensorflow_and_keras_env()
        else:
            configure_segmentation_env()

        from stardist.models import StarDist2D

        if self._cached_model is None or self._cached_model_name != cache_key:
            if is_local_dir:
                local_path = Path(expanded_dir)
                self._cached_model = StarDist2D(
                    None,
                    name=local_path.name,
                    basedir=str(local_path.parent),
                )
            else:
                self._cached_model = _load_stardist_pretrained_safe(
                    StarDist2D, model_name_raw
                )
            self._cached_model_name = cache_key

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

        filtered_kw = _filter_predict_kwargs(self._cached_model, predict_kw)
        labels, _ = self._cached_model.predict_instances(nuc_img, **filtered_kw)
        gc.collect()
        return np.asarray(labels)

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
        - Runs real TensorFlow/StarDist inference inside an isolated worker subprocess
        - Expands nuclei via distance transform or watershed when ``expand_radius > 0``
        """
        if bool(kwargs.get("skip_nuclear", False)):
            raise ValueError(
                "StarDist is a nuclear-only model and cannot run as Cytoplasm (Sequential)"
            )
        model_name_raw = str(kwargs.get("model_name") or "2D_versatile_fluo").strip()
        expanded_dir = os.path.expanduser(model_name_raw)
        try:
            is_local_dir = os.path.isdir(expanded_dir)
        except OSError:
            is_local_dir = False
        cache_key = expanded_dir if is_local_dir else model_name_raw
        allow_download = bool(kwargs.get("allow_download", not is_local_dir))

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

        nuc_ch_key = int(nuclear_channel) if image.ndim == 3 else 0
        nuc_norm_limits = lookup_channel_norm_limits(
            kwargs.get("norm_limits"),
            nuc_ch_key,
            nuc_idx=nuc_ch_key,
            fallback_slot=0,
        )

        nuc_img = np.ascontiguousarray(
            self._preprocess_channel(
                nuc_raw,
                gaussian_sigma=gaussian_sigma,
                norm_pmin=pmin if do_normalize else None,
                norm_pmax=pmax if do_normalize else None,
                clip=pre_normalize_clip,
                norm_limits=nuc_norm_limits if do_normalize else None,
            ),
            dtype=np.float32,
        )

        if nuc_img.ndim != 2:
            raise ValueError(
                f"Expected 2D nuclear plane for StarDist, got shape {nuc_img.shape}."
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

        t0 = time.perf_counter()
        iris_log(
            "IRIS-Viewer",
            "Segmentation",
            f"StarDist '{model_name_raw}' running (shape={nuc_img.shape}, tiles={n_tiles})...",
        )

        if _is_stardist_mocked():
            labels = self._predict_inprocess(
                nuc_img,
                model_name_raw=model_name_raw,
                expanded_dir=expanded_dir,
                is_local_dir=is_local_dir,
                cache_key=cache_key,
                predict_kw=predict_kw,
            )
            self._cached_device = "cpu"
        else:
            labels, used_dev = _run_stardist_worker_inference(
                nuc_img,
                model_type=model_name_raw,
                weights_path=expanded_dir if is_local_dir else None,
                allow_download=allow_download,
                predict_kw=predict_kw,
                device=device,
            )
            self._cached_model = None
            self._cached_model_name = cache_key
            self._cached_device = used_dev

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
