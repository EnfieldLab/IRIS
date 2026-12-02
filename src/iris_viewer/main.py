"""CLI entry point for the IRIS spatial-omics viewer.

- Configures cross-platform OpenMP, UTF-8 streams, Qt binding, and cache paths
- Launches the napari desktop viewer and optionally restores a saved session JSON
"""
from __future__ import annotations

import argparse
import importlib.util
import multiprocessing
import os
import sys
from pathlib import Path
from typing import Optional, Sequence

from iris_viewer import __version__


def _setenv(var: str, default: Path) -> None:
    """Set an environment variable default and create its directory if missing."""
    if var not in os.environ:
        default.mkdir(parents=True, exist_ok=True)
        os.environ[var] = str(default)


def _configure_runtime_env() -> None:
    """Configure Qt, OpenMP, UTF-8 streams, and model-cache paths before launch."""
    for stream in (sys.stdout, sys.stderr):
        reconf = getattr(stream, "reconfigure", None)
        if callable(reconf):
            try:
                reconf(encoding="utf-8", errors="replace")
            except Exception:
                pass

    if sys.platform in ("darwin", "win32"):
        os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
        os.environ.setdefault("OMP_NUM_THREADS", "1")

    if "QT_API" not in os.environ:
        detected_qt = "pyqt5"
        for mod_name, api_name in (
            ("PyQt5", "pyqt5"),
            ("PySide6", "pyside6"),
            ("PyQt6", "pyqt6"),
            ("PySide2", "pyside2"),
        ):
            try:
                if importlib.util.find_spec(mod_name) is not None:
                    detected_qt = api_name
                    break
            except Exception:
                continue
        os.environ["QT_API"] = detected_qt

    if "IRIS_DATA_DIR" in os.environ:
        user_cache_dir = Path(os.environ["IRIS_DATA_DIR"])
    elif sys.platform == "win32" and os.environ.get("LOCALAPPDATA"):
        user_cache_dir = Path(os.environ["LOCALAPPDATA"]) / "iris"
    else:
        user_cache_dir = Path.home() / ".cache" / "iris"

    pkg_data_dir = Path(__file__).parent / "data"
    bioimageio_dir = (
        pkg_data_dir / "bioimageio"
        if (pkg_data_dir / "bioimageio").exists()
        else user_cache_dir / "bioimageio"
    )

    _setenv("CELLPOSE_LOCAL_MODELS_PATH", user_cache_dir / "cellpose")
    _setenv("INSTANSEG_MODEL_PATH", user_cache_dir / "instanseg_models")
    _setenv("INSTANSEG_BIOIMAGEIO_PATH", bioimageio_dir)
    _setenv("TORCH_HOME", user_cache_dir / "torch")
    _setenv("HF_HOME", user_cache_dir / "huggingface")


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Parse CLI arguments and launch the IRIS viewer application."""
    multiprocessing.freeze_support()

    parser = argparse.ArgumentParser(
        prog="iris",
        description=(
            "IRIS (Interactive Research viewer for Integrated Spatial-omics) "
            "desktop application for multiplex imaging segmentation, phenotyping, "
            "and spatial analysis."
        ),
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"IRIS {__version__}",
    )
    parser.add_argument(
        "session",
        nargs="?",
        help="Optional path to a saved IRIS session .json file to load on startup.",
    )
    args = parser.parse_args(argv)

    _configure_runtime_env()

    import napari

    from iris_viewer.app.controller import ViewerController

    controller = ViewerController()

    if args.session:
        session_path = Path(args.session)
        if session_path.is_file() and session_path.suffix.lower() == ".json":
            try:
                controller._load_session(session_path)
            except Exception:
                pass

    napari.run()
    return 0


if __name__ == "__main__":
    multiprocessing.freeze_support()
    raise SystemExit(main())
