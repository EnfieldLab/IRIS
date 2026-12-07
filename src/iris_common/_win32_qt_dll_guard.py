"""Windows System32 ICU DLL preload and early pytest-qt binding synchronization.

On Windows Conda environments, conda-forge packages such as ``libxml2`` and
``pyarrow`` install ``<env>\\Library\\bin\\icuuc.dll`` exporting version-suffixed
symbols (for example ``_75``), shadowing ``C:\\Windows\\System32\\icuuc.dll`` which
provides the unversioned ``ucnv_open`` symbols required by PyPI ``PyQt6-Qt6``.
Preloading the System32 ICU libraries via ``LoadLibraryExW`` with
``LOAD_LIBRARY_SEARCH_SYSTEM32`` before any Qt import prevents ``0xc0000139``.
"""
from __future__ import annotations

import ctypes
import os
import sys
from typing import Any, Dict, List, Optional, Tuple

try:
    import pytest as _pytest
except ImportError:
    _pytest = None

LOAD_LIBRARY_SEARCH_SYSTEM32: int = 0x00000800
_WIN32_SYSTEM_ICU_DLLS: Tuple[str, ...] = ("icu.dll", "icuuc.dll", "icuin.dll")
_VALID_PYTEST_QT_APIS = frozenset({"pyqt6", "pyqt5", "pyside6"})
_PRELOADED_WIN32_ICU_HANDLES: Dict[str, int] = {}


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
sync_pytest_qt_api_env()

if _pytest is not None:

    @_pytest.hookimpl(tryfirst=True)
    def pytest_configure(config: Any) -> None:
        """Run System32 ICU preload and ``PYTEST_QT_API`` sync before ``pytest-qt``."""
        _ = config
        preload_windows_system32_icu()
        sync_pytest_qt_api_env()


__all__ = [
    "LOAD_LIBRARY_SEARCH_SYSTEM32",
    "preload_windows_system32_icu",
    "sync_pytest_qt_api_env",
]
