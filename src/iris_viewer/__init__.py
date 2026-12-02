"""IRIS-Viewer package metadata and OpenMP runtime safety defaults."""
from __future__ import annotations

import os
import sys

if sys.platform in ("darwin", "win32"):
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
    os.environ.setdefault("OMP_NUM_THREADS", "1")

__version__ = "1.0.0"
__author__ = "IRIS (Interactive Research viewer for Integrated Spatial-omics) - Enfield Lab"
