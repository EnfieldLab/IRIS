"""Multi-channel TIFF / OME-TIFF image and mask loaders.

- Discovers image files while ignoring masks and OS/Excel lock artifacts
- Streams TIFF stacks lazily via Dask and parses OME-XML channel names
"""
from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import dask.array as da
import numpy as np
import tifffile

# Discovery

_IMAGE_SUFFIXES = ("_image.ome.tiff", "_image.ome.tif", "_image.tiff", "_image.tif")
_MASK_SUFFIXES = (
    "_mask.tiff",
    "_mask.tif",
    "_segmentation_mask.tiff",
    "_segmentation_mask.tif",
)
_EXCLUDED_FILENAMES = {
    "exclusion_mask.tiff",
    "exclusion_mask.tif",
    "annotated_regions_mask.tiff",
    "annotated_regions_mask.tif",
}
_IGNORED_FILENAMES = {"thumbs.db", "desktop.ini"}
_OME_TIFF_SUFFIXES = (".ome.tiff", ".ome.tif")


def _is_ignored_artifact(path: Path) -> bool:
    """Return True for hidden files, Office ``~$`` lock files, and OS metadata files."""
    name = path.name
    lower = name.lower()
    return name.startswith(".") or name.startswith("~$") or lower in _IGNORED_FILENAMES


def _strip_image_suffix(filename: str) -> str:
    """Extract sample stem from ``*_image.*``, ``*.ome.tiff``, or ``*.tiff``."""
    lower = filename.lower()
    for suffix in _IMAGE_SUFFIXES + _OME_TIFF_SUFFIXES:
        if lower.endswith(suffix):
            return filename[: -len(suffix)]
    return Path(filename).stem


def discover_image_files(directory: Path) -> Dict[str, Path]:
    """Discover multiplexed image TIFFs in *directory*, prioritizing ``*_image.*``."""
    file_map: Dict[str, Path] = {}
    if not directory.is_dir():
        return file_map

    for f in sorted(directory.iterdir()):
        if not f.is_file() or _is_ignored_artifact(f):
            continue
        lower = f.name.lower()
        if any(lower.endswith(sfx) for sfx in _IMAGE_SUFFIXES):
            file_map[_strip_image_suffix(f.name)] = f

    if not file_map:
        for f in sorted(directory.iterdir()):
            if not f.is_file() or _is_ignored_artifact(f):
                continue
            lower = f.name.lower()
            if lower in _EXCLUDED_FILENAMES or any(
                lower.endswith(sfx) for sfx in _MASK_SUFFIXES
            ):
                continue
            if f.suffix.lower() in (".tiff", ".tif"):
                file_map[_strip_image_suffix(f.name)] = f

    return file_map


# Multi-channel TIFF Loading

def load_multichannel_tiff(filepath: Path) -> Tuple[Any, int]:
    """Load a multi-channel TIFF lazily as a ``(C, H, W)`` Dask array and count."""
    store = tifffile.imread(str(filepath), aszarr=True)
    raw = da.from_zarr(store)

    if raw.ndim == 2:
        return raw[np.newaxis, ...], 1
    elif raw.ndim == 3:
        if raw.shape[-1] in (3, 4) and raw.shape[0] > 4:
            return da.transpose(raw, (2, 0, 1)), raw.shape[-1]
        return raw, raw.shape[0]
    elif raw.ndim == 4:
        return raw[0], raw[0].shape[0]
    else:
        raise ValueError(f"Unexpected TIFF shape: {raw.shape}. "
                         "Expected 2-D, 3-D, or 4-D array.")


def load_existing_mask(filepath: Path) -> Optional[np.ndarray]:
    """Load an existing uint32 segmentation mask TIFF, or None if missing."""
    if not filepath.exists():
        return None
    return tifffile.imread(str(filepath)).astype(np.uint32)


# OME-TIFF Metadata

def probe_channel_count(filepath: Path) -> int:
    """Read TIFF/OME-XML metadata to determine channel count."""
    try:
        with tifffile.TiffFile(str(filepath)) as tif:
            if tif.is_ome:
                try:
                    root = ET.fromstring(tif.ome_metadata)
                    pixels = root.find('.//{*}Pixels')
                    if pixels is not None and 'SizeC' in pixels.attrib:
                        return int(pixels.attrib['SizeC'])
                except Exception:
                    pass

            series = tif.series[0]
            if 'C' in series.axes:
                return series.shape[series.axes.index('C')]

            if len(series.shape) >= 3:
                return series.shape[0]
            return 1
    except Exception:
        return 1


def probe_ome_channel_names(filepath: Path) -> List[str]:
    """Extract ordered non-empty ``Channel Name`` / ``Fluor`` values from OME-XML."""
    try:
        with tifffile.TiffFile(str(filepath)) as tif:
            if not tif.is_ome:
                return []
            root = ET.fromstring(tif.ome_metadata)
            channels = root.findall('.//{*}Channel')
            names = []
            for ch in channels:
                name = ch.attrib.get('Name') or ch.attrib.get('Fluor', '')
                names.append(name.strip())
            return [n for n in names if n]
    except Exception:
        return []


# Zarr / OME-Zarr loader stub


def load_zarr_multichannel(path: Path) -> Tuple[Any, int]:
    """Zarr / OME-Zarr loader placeholder raising ``NotImplementedError``."""
    raise NotImplementedError(
        "OME-Zarr loading is not yet implemented. "
        "Use load_multichannel_tiff() for standard TIFF files."
    )
