"""Windows System32 ICU, PyTorch runtime DLL preload, and early pytest-qt binding sync.

On Windows Conda environments:
- Conda-forge packages such as ``libxml2`` and ``pyarrow`` install
  ``<env>\\Library\\bin\\icuuc.dll`` exporting version-suffixed symbols (for example
  ``_75``), shadowing ``C:\\Windows\\System32\\icuuc.dll`` required by PyPI ``PyQt6-Qt6``.
  Preloading the System32 ICU libraries via ``LoadLibraryExW`` with
  ``LOAD_LIBRARY_SEARCH_SYSTEM32`` before any Qt import prevents ``0xc0000139``.
- Scientific packages such as ``napari``, ``lightgbm``, or ``scikit-learn`` load
  ``<env>\\Library\\bin\\libiomp5md.dll`` before PyTorch loads, causing
  ``torch\\lib\\shm.dll`` to fail with ``WinError 127``. Registering ``torch\\lib`` via
  ``os.add_dll_directory`` and preloading PyTorch's bundled runtime DLLs in dependency
  order before those imports avoids ``WinError 127`` without importing ``torch``.
"""
from __future__ import annotations

import ctypes
import importlib.util
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

try:
    import pytest as _pytest
except ImportError:
    _pytest = None

LOAD_LIBRARY_SEARCH_SYSTEM32: int = 0x00000800
_WIN32_SYSTEM_ICU_DLLS: Tuple[str, ...] = ("icu.dll", "icuuc.dll", "icuin.dll")
_WIN32_TORCH_RUNTIME_DLLS: Tuple[str, ...] = (
    "vcruntime140.dll",
    "vcruntime140_1.dll",
    "msvcp140.dll",
    "msvcp140_1.dll",
    "concrt140.dll",
    "libiomp5md.dll",
    "libiompstubs5md.dll",
    "uv.dll",
    "c10.dll",
    "asmjit.dll",
    "fbgemm.dll",
    "torch_cpu.dll",
    "shm.dll",
)
_VALID_PYTEST_QT_APIS = frozenset({"pyqt6", "pyqt5", "pyside6"})
_PRELOADED_WIN32_ICU_HANDLES: Dict[str, int] = {}
_WIN32_TORCH_DLL_DIR_HANDLES: Dict[str, Any] = {}
_PRELOADED_WIN32_TORCH_HANDLES: Dict[str, Any] = {}


def preload_windows_system32_icu(*, win_dll_factory: Any = None) -> List[str]:
    """Preload Windows System32 ICU DLLs via ``LoadLibraryExW`` to avoid DLL shadowing."""
    if sys.platform != "win32":
        return []

    factory = (
        win_dll_factory
        if win_dll_factory is not None
        else getattr(ctypes, "WinDLL", None)
    )
    if not callable(factory):
        return []

    try:
        kernel32 = factory("kernel32", use_last_error=True)
    except OSError:
        return []

    load_lib_ex = getattr(kernel32, "LoadLibraryExW", None)
    if load_lib_ex is None or not callable(load_lib_ex):
        return []

    load_lib_ex.argtypes = [ctypes.c_wchar_p, ctypes.c_void_p, ctypes.c_uint32]
    load_lib_ex.restype = ctypes.c_void_p

    loaded: List[str] = []
    for dll_name in _WIN32_SYSTEM_ICU_DLLS:
        if win_dll_factory is None and dll_name in _PRELOADED_WIN32_ICU_HANDLES:
            loaded.append(dll_name)
            continue
        try:
            handle = load_lib_ex(dll_name, None, LOAD_LIBRARY_SEARCH_SYSTEM32)
        except OSError:
            continue
        if handle:
            loaded.append(dll_name)
            if win_dll_factory is None:
                _PRELOADED_WIN32_ICU_HANDLES[dll_name] = int(handle)
    return loaded


def _resolve_windows_torch_lib_dir() -> Optional[Path]:
    """Locate ``torch/lib`` via ``importlib.util.find_spec`` without importing ``torch``."""
    try:
        spec = importlib.util.find_spec("torch")
    except (ImportError, AttributeError, ValueError, OSError):
        return None
    if spec is None:
        return None

    candidates: List[Path] = []
    origin = getattr(spec, "origin", None)
    if isinstance(origin, (str, os.PathLike)) and str(origin) and str(origin) != "namespace":
        candidates.append(Path(origin).parent / "lib")

    search_locs = getattr(spec, "submodule_search_locations", None)
    if search_locs:
        for loc in search_locs:
            if isinstance(loc, (str, os.PathLike)) and str(loc):
                candidates.append(Path(loc) / "lib")

    seen: set[str] = set()
    for candidate in candidates:
        key = str(candidate)
        if key in seen:
            continue
        seen.add(key)
        try:
            if candidate.is_dir():
                return candidate
        except OSError:
            continue
    return None


def preload_windows_torch_runtime_dlls(*, win_dll_factory: Any = None) -> Tuple[str, ...]:
    """Preload PyTorch bundled runtime DLLs from ``torch/lib`` before conda DLL shadowing."""
    if sys.platform != "win32":
        return ()

    torch_lib_dir = _resolve_windows_torch_lib_dir()
    if torch_lib_dir is None:
        return ()

    factory = (
        win_dll_factory
        if win_dll_factory is not None
        else getattr(ctypes, "WinDLL", None)
    )
    if not callable(factory):
        return ()

    lib_dir_key = str(torch_lib_dir)
    if win_dll_factory is not None or lib_dir_key not in _WIN32_TORCH_DLL_DIR_HANDLES:
        add_dll_dir = getattr(os, "add_dll_directory", None)
        if callable(add_dll_dir):
            try:
                cookie = add_dll_dir(lib_dir_key)
            except OSError:
                cookie = None
            if cookie is not None and win_dll_factory is None:
                _WIN32_TORCH_DLL_DIR_HANDLES[lib_dir_key] = cookie

    loaded: List[str] = []
    for dll_name in _WIN32_TORCH_RUNTIME_DLLS:
        dll_path = torch_lib_dir / dll_name
        dll_key = str(dll_path)
        if win_dll_factory is None and dll_key in _PRELOADED_WIN32_TORCH_HANDLES:
            loaded.append(dll_name)
            continue
        if not dll_path.is_file():
            continue
        try:
            handle = factory(dll_key)
        except OSError:
            continue
        if handle is not None:
            loaded.append(dll_name)
            if win_dll_factory is None:
                _PRELOADED_WIN32_TORCH_HANDLES[dll_key] = handle
    return tuple(loaded)


def sync_pytest_qt_api_env() -> Optional[str]:
    """Synchronize ``QT_API`` into ``PYTEST_QT_API`` before ``pytest-qt`` reads it."""
    pytest_qt_api = os.environ.get("PYTEST_QT_API", "").strip().lower()
    if pytest_qt_api in _VALID_PYTEST_QT_APIS:
        return pytest_qt_api

    qt_api = os.environ.get("QT_API", "").strip().lower()
    if qt_api in _VALID_PYTEST_QT_APIS:
        os.environ["PYTEST_QT_API"] = qt_api
        return qt_api

    return None


preload_windows_system32_icu()
preload_windows_torch_runtime_dlls()
sync_pytest_qt_api_env()

if _pytest is not None:

    @_pytest.hookimpl(tryfirst=True)
    def pytest_configure(config: Any) -> None:
        """Run System32 ICU preload, Torch DLL preload, and ``PYTEST_QT_API`` sync."""
        _ = config
        preload_windows_system32_icu()
        preload_windows_torch_runtime_dlls()
        sync_pytest_qt_api_env()


__all__ = [
    "LOAD_LIBRARY_SEARCH_SYSTEM32",
    "preload_windows_system32_icu",
    "preload_windows_torch_runtime_dlls",
    "sync_pytest_qt_api_env",
]
