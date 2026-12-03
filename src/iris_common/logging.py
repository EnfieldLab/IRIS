"""IRIS standardized terminal logging utilities.

- Enforces canonical module prefixes across ``IRIS-Viewer``, ``IRIS-Phenotyper``, and ``IRIS-Analyzer``
- Supports verbosity modes (``detailed``, ``concise``, ``warn``, ``error``, ``silent``) and optional file logging
- ``iris_log`` / ``log_info`` / ``log_warn`` / ``log_error``: stream-safe output with ``errors='replace'`` fallback
"""
from __future__ import annotations

import os
import re
import sys
import threading
from pathlib import Path
from typing import Dict, Optional, TextIO, Tuple, Union

ALLOWED_MODULES: Tuple[str, ...] = (
    "IRIS-Viewer",
    "IRIS-Phenotyper",
    "IRIS-Analyzer",
)

VALID_VERBOSITY_LEVELS: Tuple[str, ...] = (
    "detailed",
    "concise",
    "warn",
    "error",
    "silent",
)

_VERBOSITY_ALIASES: Dict[str, str] = {
    "detailed": "detailed",
    "normal": "detailed",
    "verbose": "detailed",
    "concise": "concise",
    "warn": "warn",
    "warning": "warn",
    "quiet": "warn",
    "error": "error",
    "err": "error",
    "silent": "silent",
}

_CONCISE_MAX_LEN = 140
_CONCISE_NOISE_PREFIXES: Tuple[str, ...] = (
    "running ",
    "probing ",
    "loading channel ",
    "applying ",
    "stage ",
    "computing batch",
    "epoch ",
    "executing ",
    "launching ",
    "standardizing ",
)
_CONCISE_STAGE_KEEP_RE = re.compile(
    r"\b(?:complete|completed|summary|ready|finished)\b",
    re.IGNORECASE,
)

_LOG_FILE_LOCK = threading.Lock()

_MODULE_ALIASES: Dict[str, str] = {
    "iris-viewer": "IRIS-Viewer",
    "iris_viewer": "IRIS-Viewer",
    "viewer": "IRIS-Viewer",
    "iris-phenotyper": "IRIS-Phenotyper",
    "iris_phenotyper": "IRIS-Phenotyper",
    "phenotyper": "IRIS-Phenotyper",
    "iris-analyzer": "IRIS-Analyzer",
    "iris_analyzer": "IRIS-Analyzer",
    "analyzer": "IRIS-Analyzer",
}

_LEVEL_ALIASES: Dict[str, str] = {
    "INFO": "INFO",
    "WARN": "WARN",
    "WARNING": "WARN",
    "ERROR": "ERROR",
    "ERR": "ERROR",
    "DEBUG": "DEBUG",
}


def resolve_iris_module(module: str) -> str:
    """Resolve a module name or short alias to one of ``ALLOWED_MODULES``."""
    if not isinstance(module, str):
        raise ValueError(
            f"Unknown IRIS module {module!r}; expected one of {ALLOWED_MODULES}."
        )
    cleaned = module.strip()
    if cleaned in ALLOWED_MODULES:
        return cleaned

    normalized = _MODULE_ALIASES.get(cleaned.lower().replace(" ", "-"))
    if normalized is not None:
        return normalized

    raise ValueError(
        f"Unknown IRIS module {module!r}; expected one of {ALLOWED_MODULES}."
    )


def _normalize_submodule(submodule: str) -> str:
    """Normalize a submodule label, stripping whitespace and stray brackets."""
    if not isinstance(submodule, str):
        raise ValueError(f"IRIS log submodule must be a string, got {type(submodule).__name__}.")
    cleaned = submodule.strip().strip("[]").strip()
    if not cleaned:
        raise ValueError("IRIS log submodule must be a non-empty string.")
    return cleaned


def _normalize_level(level: Optional[str]) -> Optional[str]:
    """Normalize an optional log level tag."""
    if level is None:
        return None
    if not isinstance(level, str):
        raise ValueError(f"IRIS log level must be a string or None, got {type(level).__name__}.")
    cleaned = level.strip().strip("[]").strip().upper()
    if not cleaned:
        return None
    return _LEVEL_ALIASES.get(cleaned, cleaned)


def format_iris_log(
    module: str,
    submodule: str,
    message: str,
    *,
    level: Optional[str] = None,
) -> str:
    """Format a standardized IRIS terminal log message."""
    mod_prefix = resolve_iris_module(module)
    sub_prefix = _normalize_submodule(submodule)
    lvl_prefix = _normalize_level(level)
    msg_text = str(message)

    if lvl_prefix is not None:
        return f"[{mod_prefix}] [{sub_prefix}] [{lvl_prefix}] {msg_text}"
    return f"[{mod_prefix}] [{sub_prefix}] {msg_text}"


def _normalize_verbosity(verbosity: str) -> str:
    """Normalize and validate a terminal log verbosity mode."""
    if not isinstance(verbosity, str):
        raise ValueError(
            f"Unknown IRIS log verbosity {verbosity!r}; expected one of {VALID_VERBOSITY_LEVELS}."
        )
    cleaned = verbosity.strip().lower()
    canonical = _VERBOSITY_ALIASES.get(cleaned)
    if canonical is None or canonical not in VALID_VERBOSITY_LEVELS:
        raise ValueError(
            f"Unknown IRIS log verbosity {verbosity!r}; expected one of {VALID_VERBOSITY_LEVELS}."
        )
    return canonical


def _init_verbosity_from_env() -> str:
    """Initialize log verbosity from ``IRIS_LOG_VERBOSITY``, defaulting to ``detailed``."""
    raw = os.environ.get("IRIS_LOG_VERBOSITY", "detailed")
    if not isinstance(raw, str) or not raw.strip():
        return "detailed"
    return _VERBOSITY_ALIASES.get(raw.strip().lower(), "detailed")


def _init_log_file_from_env() -> Optional[Path]:
    """Initialize optional log file path from ``IRIS_LOG_FILE``."""
    raw = os.environ.get("IRIS_LOG_FILE")
    if not isinstance(raw, str) or not raw.strip():
        return None
    return Path(raw.strip()).expanduser()


_LOG_VERBOSITY: str = _init_verbosity_from_env()
_LOG_FILE: Optional[Path] = _init_log_file_from_env()


def set_log_verbosity(verbosity: str) -> str:
    """Set active terminal log verbosity, updating module state and environment."""
    global _LOG_VERBOSITY
    canonical = _normalize_verbosity(verbosity)
    _LOG_VERBOSITY = canonical
    os.environ["IRIS_LOG_VERBOSITY"] = canonical
    return canonical


def get_log_verbosity() -> str:
    """Return the active canonical terminal log verbosity level."""
    env_val = os.environ.get("IRIS_LOG_VERBOSITY")
    if isinstance(env_val, str) and env_val.strip():
        mapped = _VERBOSITY_ALIASES.get(env_val.strip().lower())
        if mapped in VALID_VERBOSITY_LEVELS:
            return mapped
    return _LOG_VERBOSITY


def set_log_file(path: Optional[Union[str, Path]]) -> Optional[Path]:
    """Enable or disable UTF-8 file logging and sync ``IRIS_LOG_FILE``."""
    global _LOG_FILE
    if path is None or (isinstance(path, str) and not path.strip()):
        _LOG_FILE = None
        os.environ.pop("IRIS_LOG_FILE", None)
        return None
    resolved = Path(path).expanduser()
    resolved.parent.mkdir(parents=True, exist_ok=True)
    _LOG_FILE = resolved
    os.environ["IRIS_LOG_FILE"] = str(resolved)
    return resolved


def get_log_file() -> Optional[Path]:
    """Return the active log file path, or ``None`` when file logging is disabled."""
    if "IRIS_LOG_FILE" in os.environ:
        raw = os.environ.get("IRIS_LOG_FILE", "").strip()
        return Path(raw).expanduser() if raw else None
    return _LOG_FILE


def _is_concise_chatter(message: str) -> bool:
    """Return True when an INFO/unleveled message is intermediate progress chatter."""
    msg_low = message.strip().lower()
    if not msg_low:
        return False
    if not any(msg_low.startswith(prefix) for prefix in _CONCISE_NOISE_PREFIXES):
        return False
    if msg_low.startswith("stage ") and _CONCISE_STAGE_KEEP_RE.search(msg_low):
        return False
    return True


def _filter_for_verbosity(
    formatted: str,
    *,
    message: str,
    level: Optional[str],
    verbosity: str,
) -> Tuple[bool, str]:
    """Return ``(should_emit, output_text)`` for the given formatted log line."""
    if verbosity == "silent":
        return False, formatted
    if verbosity == "error":
        return (level == "ERROR"), formatted
    if verbosity == "warn":
        return (level in ("WARN", "ERROR")), formatted
    if verbosity == "concise":
        if level in ("WARN", "ERROR"):
            return True, formatted
        if level == "DEBUG":
            return False, formatted
        if _is_concise_chatter(message):
            return False, formatted
        if len(formatted) > _CONCISE_MAX_LEN:
            return True, formatted[: _CONCISE_MAX_LEN - 3] + "..."
        return True, formatted
    return True, formatted


def _write_stream_safe(text: str, *, flush: bool = True, file: Optional[TextIO] = None) -> None:
    """Write *text* to stdout or *file* with encoding-safe ``errors='replace'`` fallback."""
    try:
        if file is None:
            print(text, flush=flush)
        else:
            print(text, flush=flush, file=file)
    except UnicodeEncodeError:
        target = sys.stdout if file is None else file
        enc = getattr(target, "encoding", None) or "ascii"
        try:
            safe_text = text.encode(enc, errors="replace").decode(enc, errors="replace")
        except LookupError:
            safe_text = text.encode("ascii", errors="replace").decode("ascii")
        try:
            if file is None:
                print(safe_text, flush=flush)
            else:
                print(safe_text, flush=flush, file=file)
        except UnicodeEncodeError:
            ascii_text = text.encode("ascii", errors="replace").decode("ascii")
            if file is None:
                print(ascii_text, flush=flush)
            else:
                print(ascii_text, flush=flush, file=file)


def _append_log_file_safe(text: str) -> None:
    """Append *text* to the active UTF-8 log file if configured."""
    log_path = get_log_file()
    if log_path is None:
        return
    try:
        with _LOG_FILE_LOCK:
            log_path.parent.mkdir(parents=True, exist_ok=True)
            with open(log_path, "a", encoding="utf-8", errors="replace") as fh:
                fh.write(text + "\n")
    except OSError:
        pass


def iris_log(
    module: str,
    submodule: str,
    message: str,
    *,
    level: Optional[str] = None,
    flush: bool = True,
    file: Optional[TextIO] = None,
) -> str:
    """Emit a formatted IRIS log line according to verbosity and return the formatted string."""
    formatted = format_iris_log(module, submodule, message, level=level)
    verbosity = get_log_verbosity()
    lvl_prefix = _normalize_level(level)

    should_emit, output_text = _filter_for_verbosity(
        formatted,
        message=str(message),
        level=lvl_prefix,
        verbosity=verbosity,
    )
    if not should_emit:
        return formatted

    _write_stream_safe(output_text, flush=flush, file=file)
    _append_log_file_safe(output_text)
    return formatted


def log_info(
    module: str,
    submodule: str,
    message: str,
    *,
    flush: bool = True,
    file: Optional[TextIO] = None,
) -> str:
    """Print an informational IRIS log line (`[Module] [Submodule] message`)."""
    return iris_log(module, submodule, message, level=None, flush=flush, file=file)


def log_warn(
    module: str,
    submodule: str,
    message: str,
    *,
    flush: bool = True,
    file: Optional[TextIO] = None,
) -> str:
    """Print a warning IRIS log line (`[Module] [Submodule] [WARN] message`)."""
    return iris_log(module, submodule, message, level="WARN", flush=flush, file=file)


def log_error(
    module: str,
    submodule: str,
    message: str,
    *,
    flush: bool = True,
    file: Optional[TextIO] = None,
) -> str:
    """Print an error IRIS log line (`[Module] [Submodule] [ERROR] message`)."""
    return iris_log(module, submodule, message, level="ERROR", flush=flush, file=file)


__all__ = [
    "ALLOWED_MODULES",
    "VALID_VERBOSITY_LEVELS",
    "resolve_iris_module",
    "format_iris_log",
    "set_log_verbosity",
    "get_log_verbosity",
    "set_log_file",
    "get_log_file",
    "iris_log",
    "log_info",
    "log_warn",
    "log_error",
]
