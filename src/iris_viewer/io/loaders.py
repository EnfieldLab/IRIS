"""Multi-channel TIFF / OME-TIFF / QPTIFF image and mask loaders.

- Discovers raw and standardized samples including 1-channel-per-TIFF folders
- Streams pyramidal/multipage TIFF stacks lazily via Dask and parses panel metadata
- Exports standardized compressed OME-TIFF stacks without modifying raw files
"""
from __future__ import annotations

import math
import os
import re
import threading
import xml.etree.ElementTree as ET
from collections import Counter, OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import dask.array as da
import numpy as np
import pandas as pd
import tifffile

try:
    import zarr
except ImportError:  # pragma: no cover
    zarr = None  # type: ignore[assignment]

_IMAGE_SUFFIXES = (
    "_image.ome.tiff",
    "_image.ome.tif",
    "_image.qptiff",
    "_image.tiff",
    "_image.tif",
)
_MASK_SUFFIXES = (
    "_mask.tiff",
    "_mask.tif",
    "_segmentation_mask.tiff",
    "_segmentation_mask.tif",
)
_NON_IMAGE_SUFFIXES = _MASK_SUFFIXES + (
    "_whole_cell.tiff",
    "_whole_cell.tif",
    "_cell_mask.tiff",
    "_cell_mask.tif",
)
_EXCLUDED_FILENAMES = {
    "exclusion_mask.tiff",
    "exclusion_mask.tif",
    "annotated_regions_mask.tiff",
    "annotated_regions_mask.tif",
}
_IGNORED_FILENAMES = {"thumbs.db", "desktop.ini"}
_OME_TIFF_SUFFIXES = (".ome.tiff", ".ome.tif")
_RAW_TIFF_EXTS = (".ome.tiff", ".ome.tif", ".qptiff", ".tiff", ".tif")
_IGNORED_SUBDIRS = {
    "iris_masks",
    "masks",
    "segmentation",
    "annotations",
    "features",
    "outputs",
}
_TMA_TOKEN_RE = re.compile(r"(?:^|_)r\d+c\d+", re.IGNORECASE)
_NUCLEAR_PREFIXES = (
    "dapi",
    "hoechst",
    "dsdna",
    "dna1",
    "dna2",
    "histone",
    "histoneh3",
    "sytox",
    "draq5",
    "191ir",
    "193ir",
)
_CHANNEL_SHEET_COL_ALIASES = ("channels", "channel", "index")
_MARKER_SHEET_COL_ALIASES = ("markers", "marker", "name", "label")
_BIGTIFF_THRESHOLD_BYTES = 2 * 1024 * 1024 * 1024
_SUBSET_STEM_RE = re.compile(r"(_subset)+$", re.IGNORECASE)
_SUBSET_FILENAME_RE = re.compile(r"(_subset)+_image\.(?:ome\.|qp)?tiff?$", re.IGNORECASE)


@dataclass(frozen=True)
class SampleImageSource:
    """Discovered sample image descriptor supporting single files and 1-channel folders."""

    sample_name: str
    primary_path: Path
    output_dir: Path
    channel_paths: Optional[Tuple[Path, ...]] = None
    is_standardized: bool = False

    @property
    def standardized_image_path(self) -> Path:
        """Return existing standardized path or target ``<sample_name>_image.tiff``."""
        if self.is_standardized:
            return Path(self.primary_path)
        return Path(self.output_dir) / f"{self.sample_name}_image.tiff"


def is_nuclear_marker_name(name: str) -> bool:
    """Return True when *name* matches standard nuclear counterstain markers."""
    token = re.sub(r"[^a-z0-9]+", "", str(name or "").strip().lower())
    if not token:
        return False
    if token in {"dna", "h3"}:
        return True
    return token.startswith(_NUCLEAR_PREFIXES)


def deduplicate_marker_names(names: Sequence[str]) -> List[str]:
    """Strip blanks with ``Ch_i`` fallback and disambiguate case-insensitive duplicates."""
    used_lower: set[str] = set()
    counts: Dict[str, int] = {}
    out: List[str] = []

    for idx, raw in enumerate(names):
        base = ("" if raw is None else str(raw)).strip() or f"Ch_{idx + 1}"
        key = base.lower()
        if key not in used_lower:
            used_lower.add(key)
            counts[key] = 1
            out.append(base)
            continue

        suffix_num = counts.get(key, 1) + 1
        candidate = f"{base}_{suffix_num}"
        while candidate.lower() in used_lower:
            suffix_num += 1
            candidate = f"{base}_{suffix_num}"
        counts[key] = suffix_num
        used_lower.add(candidate.lower())
        out.append(candidate)

    return out


def _is_ignored_artifact(path: Path) -> bool:
    """Return True for hidden files, Office ``~$`` lock files, and OS metadata files."""
    name = path.name
    lower = name.lower()
    return name.startswith(".") or name.startswith("~$") or lower in _IGNORED_FILENAMES


def _is_non_image_tiff(path: Path) -> bool:
    """Return True for mask, exclusion, annotation, or OS/Office artifact files."""
    if _is_ignored_artifact(path):
        return True
    lower = path.name.lower()
    if lower in _EXCLUDED_FILENAMES:
        return True
    return any(lower.endswith(sfx) for sfx in _NON_IMAGE_SUFFIXES)


def _has_raw_tiff_ext(filename_lower: str) -> bool:
    """Return True if *filename_lower* ends with a supported TIFF/QPTIFF suffix."""
    return any(filename_lower.endswith(ext) for ext in _RAW_TIFF_EXTS)


def _strip_image_suffix(filename: str) -> str:
    """Extract sample stem from ``*_image.*``, ``*.ome.tiff``, or raw TIFF suffixes."""
    lower = filename.lower()
    for suffix in _IMAGE_SUFFIXES + _OME_TIFF_SUFFIXES:
        if lower.endswith(suffix):
            return filename[: -len(suffix)]
    return Path(filename).stem


def _select_primary_tiff_series(tif: tifffile.TiffFile) -> int:
    """Select the primary full-resolution series index, skipping thumbnails/overviews."""
    series_list = getattr(tif, "series", None) or []
    if len(series_list) <= 1:
        return 0

    skip_tokens = ("reduced", "thumbnail", "macro", "label", "overview")
    candidates: List[Tuple[int, int, int]] = []
    for idx, ser in enumerate(series_list):
        name = str(getattr(ser, "name", "") or "").lower()
        kind = str(getattr(ser, "kind", "") or "").lower()
        pages = getattr(ser, "pages", None) or []
        subfile = 0
        if pages and pages[0] is not None:
            try:
                subfile = int(getattr(pages[0], "subfiletype", 0) or 0)
            except Exception:
                subfile = 0
        is_reduced = bool(subfile & int(tifffile.FILETYPE.REDUCEDIMAGE))
        is_macro = bool(subfile & int(tifffile.FILETYPE.MACRO))
        if is_reduced or is_macro or any(tok in name or tok in kind for tok in skip_tokens):
            continue
        shape = tuple(int(v) for v in (getattr(ser, "shape", ()) or ()))
        n_pix = int(np.prod(shape)) if shape else 0
        n_levels = len(getattr(ser, "levels", ()) or ())
        candidates.append((n_levels, n_pix, -idx))

    if candidates:
        candidates.sort(reverse=True)
        return -candidates[0][2]
    return 0


def _resolve_axes_plan(
    shape: Tuple[int, ...],
    axes: Optional[str] = None,
) -> Tuple[Optional[int], int, int, int, Tuple[int, int]]:
    """Resolve ``(c_pos, y_pos, x_pos, n_channels, (H, W))`` from shape and optional axes."""
    ndim = len(shape)
    if ndim < 2:
        raise ValueError(f"Unexpected TIFF shape: {shape}. Expected >= 2-D array.")

    if axes:
        ax = str(axes).strip().upper()
        if len(ax) == ndim and "Y" in ax and "X" in ax:
            y_pos = ax.index("Y")
            x_pos = ax.index("X")
            ch_candidates = [a for a in ("C", "S", "I", "Q") if a in ax]
            ch_ax = ch_candidates[0] if ch_candidates else None
            if ch_ax is None or (
                shape[ax.index(ch_ax)] == 1 and "Z" in ax and shape[ax.index("Z")] > 1
            ):
                c_ax = "Z" if "Z" in ax else ch_ax
            else:
                c_ax = ch_ax
            c_pos = ax.index(c_ax) if c_ax is not None else None
            n_ch = int(shape[c_pos]) if c_pos is not None else 1
            return c_pos, y_pos, x_pos, n_ch, (int(shape[y_pos]), int(shape[x_pos]))

    if ndim == 2:
        return None, 0, 1, 1, (int(shape[0]), int(shape[1]))

    if ndim == 3:
        d0, d1, d2 = int(shape[0]), int(shape[1]), int(shape[2])
        if d0 <= 4 and d1 > 4 and d2 > 4:
            return 0, 1, 2, d0, (d1, d2)
        if d2 < d0 and d2 < d1 and (
            d2 <= 4 or (d0 >= 16 and d1 >= 16 and (d0 == d1 or d2 * 2 <= min(d0, d1)))
        ):
            return 2, 0, 1, d2, (d0, d1)
        if d1 < d0 and d1 < d2 and (
            d1 <= 4 or (d0 >= 16 and d2 >= 16 and d1 * 2 <= min(d0, d2))
        ):
            return 1, 0, 2, d1, (d0, d2)
        return 0, 1, 2, d0, (d1, d2)

    if ndim == 4 and shape[0] > 1 and shape[1] == 1 and shape[2] >= 16 and shape[3] >= 16:
        return 0, 2, 3, int(shape[0]), (int(shape[2]), int(shape[3]))

    sub_c, sub_y, sub_x, n_ch, hw = _resolve_axes_plan(shape[-3:], None)
    offset = ndim - 3
    return (
        None if sub_c is None else sub_c + offset,
        sub_y + offset,
        sub_x + offset,
        n_ch,
        hw,
    )


def normalize_array_to_chw(raw: Any, axes: Optional[str] = None) -> Tuple[Any, int]:
    """Lazily convert a 2-D+ TIFF or mask array into ``(C, H, W)`` layout and count."""
    shape = tuple(int(dim) for dim in raw.shape)
    c_pos, y_pos, x_pos, _n_ch, _hw = _resolve_axes_plan(shape, axes=axes)

    keep = {y_pos, x_pos}
    if c_pos is not None:
        keep.add(c_pos)

    arr = raw
    if len(keep) < raw.ndim:
        slicer = tuple(slice(None) if idx in keep else 0 for idx in range(raw.ndim))
        arr = raw[slicer]

    rem_indices = [idx for idx in range(raw.ndim) if idx in keep]
    if c_pos is None:
        if rem_indices != [y_pos, x_pos]:
            arr = arr.transpose((rem_indices.index(y_pos), rem_indices.index(x_pos)))
        arr = arr[np.newaxis, ...]
        return arr, 1

    perm = (
        rem_indices.index(c_pos),
        rem_indices.index(y_pos),
        rem_indices.index(x_pos),
    )
    if perm != (0, 1, 2):
        arr = arr.transpose(perm)
    return arr, int(arr.shape[0])


_PROBE_CACHE_MAX_ENTRIES = 4096
_PROBE_CACHE_LOCK = threading.RLock()
_CACHE_MISS = object()


@dataclass(frozen=True)
class _TiffHeaderProbeRecord:
    """Cached TIFF/OME/QPI header metadata keyed by path, mtime, and size."""

    series_idx: int
    axes: Optional[str]
    n_channels: int
    hw: Tuple[int, int]
    num_levels: int
    level_axes: Tuple[Optional[str], ...]
    ome_names: Tuple[str, ...]
    qpi_names: Tuple[str, ...]
    imagej_names: Tuple[str, ...]
    pixel_size_um: Optional[float]


_TIFF_HEADER_CACHE: "OrderedDict[Tuple[str, int, int], _TiffHeaderProbeRecord]" = OrderedDict()
_PIXEL_SIZE_UM_CACHE: "OrderedDict[Tuple[str, int, int, int], Optional[float]]" = OrderedDict()
_CHANNEL_SHEET_CACHE: "OrderedDict[Tuple[str, int, int], Dict[int, str]]" = OrderedDict()
_PANEL_METADATA_CACHE: "OrderedDict[Tuple[Any, ...], Dict[str, Any]]" = OrderedDict()


def _file_stat_key(filepath: Union[Path, str]) -> Optional[Tuple[str, int, int]]:
    """Return ``(norm_resolved_path, st_mtime_ns, st_size)`` or None if unavailable."""
    try:
        resolved = Path(filepath).resolve()
        st = resolved.stat()
        return (os.path.normpath(str(resolved)), int(st.st_mtime_ns), int(st.st_size))
    except OSError:
        return None


def _cache_get(cache: OrderedDict, key: Any) -> Any:
    """Thread-safe bounded cache lookup."""
    with _PROBE_CACHE_LOCK:
        if key in cache:
            cache.move_to_end(key)
            return cache[key]
    return _CACHE_MISS


def _cache_set(cache: OrderedDict, key: Any, value: Any) -> None:
    """Thread-safe bounded cache insertion."""
    with _PROBE_CACHE_LOCK:
        cache[key] = value
        cache.move_to_end(key)
        while len(cache) > _PROBE_CACHE_MAX_ENTRIES:
            cache.popitem(last=False)


def _probe_tiff_header_record(filepath: Path) -> Optional[_TiffHeaderProbeRecord]:
    """Parse and cache primary-series shape, pyramid levels, channel names, and pixel size."""
    fkey = _file_stat_key(filepath)
    if fkey is not None:
        cached = _cache_get(_TIFF_HEADER_CACHE, fkey)
        if cached is not _CACHE_MISS:
            return cached

    try:
        with tifffile.TiffFile(str(filepath)) as tif:
            s_idx = _select_primary_tiff_series(tif)
            series = tif.series[s_idx]
            shape = tuple(int(dim) for dim in series.shape)
            axes = getattr(series, "axes", None)
            _c_pos, _y_pos, _x_pos, n_ch, hw = _resolve_axes_plan(shape, axes=axes)
            levels = getattr(series, "levels", None) or ()
            num_levels = max(1, len(levels))
            if levels:
                lvl_axes = tuple(
                    getattr(lvl, "axes", None) or axes for lvl in levels
                )
            else:
                lvl_axes = (axes,)
            ome_names = tuple(_probe_ome_channel_names_from_tif(tif, series_idx=s_idx))
            qpi_names = tuple(_probe_qpi_names_from_tif(tif, series_idx=s_idx))
            imagej_names = tuple(_probe_imagej_labels_from_tif(tif))
            pixel_size_um = _probe_pixel_size_um_from_tif(tif, series_idx=s_idx)
            rec = _TiffHeaderProbeRecord(
                series_idx=int(s_idx),
                axes=axes,
                n_channels=int(n_ch),
                hw=(int(hw[0]), int(hw[1])),
                num_levels=int(num_levels),
                level_axes=lvl_axes,
                ome_names=ome_names,
                qpi_names=qpi_names,
                imagej_names=imagej_names,
                pixel_size_um=pixel_size_um,
            )
    except Exception:
        return None

    if fkey is not None:
        _cache_set(_TIFF_HEADER_CACHE, fkey, rec)
    return rec


def _probe_tiff_shape_and_channels(filepath: Path) -> Optional[Tuple[int, Tuple[int, int]]]:
    """Read cached metadata-only ``(n_channels, (H, W))`` from primary series of *filepath*."""
    rec = _probe_tiff_header_record(Path(filepath))
    if rec is None:
        return None
    return rec.n_channels, rec.hw


def _detect_channel_folder_paths(folder: Path) -> Optional[Tuple[Path, ...]]:
    """Return nuclear-first sorted 2-D channel paths if *folder* holds 1-channel TIFFs."""
    if not folder.is_dir():
        return None

    raw_candidates: List[Path] = []
    std_stems: set[str] = set()
    for f in sorted(folder.iterdir()):
        if not f.is_file() or _is_non_image_tiff(f):
            continue
        lower = f.name.lower()
        if not _has_raw_tiff_ext(lower):
            continue
        if any(lower.endswith(sfx) for sfx in _IMAGE_SUFFIXES):
            std_stems.add(_strip_image_suffix(f.name))
        else:
            raw_candidates.append(f)

    if any(stem != folder.name for stem in std_stems):
        return None
    if len(raw_candidates) < 2:
        return None
    if any(_TMA_TOKEN_RE.search(_strip_image_suffix(p.name)) for p in raw_candidates):
        return None

    ref_hw: Optional[Tuple[int, int]] = None
    for cand in raw_candidates:
        probed = _probe_tiff_shape_and_channels(cand)
        if probed is None:
            return None
        n_ch, hw = probed
        if n_ch != 1:
            return None
        if ref_hw is None:
            ref_hw = hw
        elif hw != ref_hw:
            return None

    sorted_paths = sorted(
        raw_candidates,
        key=lambda p: (
            0 if is_nuclear_marker_name(_strip_image_suffix(p.name)) else 1,
            p.name.lower(),
        ),
    )
    return tuple(sorted_paths)


def _suffix_priority(filename: str, suffixes: Sequence[str]) -> int:
    """Return lower-is-better rank for *filename* matching *suffixes*."""
    lower = filename.lower()
    for idx, sfx in enumerate(suffixes):
        if lower.endswith(sfx):
            return idx
    return len(suffixes)


def discover_sample_sources(directory: Path) -> Dict[str, SampleImageSource]:
    """Discover raw, standardized, and 1-channel-per-TIFF sample sources in *directory*."""
    root = Path(directory)
    if not root.is_dir():
        return {}

    std_files: Dict[str, Path] = {}
    raw_files: Dict[str, Path] = {}

    for f in sorted(root.iterdir()):
        if not f.is_file() or _is_non_image_tiff(f):
            continue
        lower = f.name.lower()
        if not _has_raw_tiff_ext(lower):
            continue
        stem = _strip_image_suffix(f.name)
        if not stem:
            continue
        if any(lower.endswith(sfx) for sfx in _IMAGE_SUFFIXES):
            prev = std_files.get(stem)
            if prev is None or _suffix_priority(f.name, _IMAGE_SUFFIXES) < _suffix_priority(
                prev.name, _IMAGE_SUFFIXES
            ):
                std_files[stem] = f
        else:
            prev = raw_files.get(stem)
            if prev is None or _suffix_priority(f.name, _RAW_TIFF_EXTS) < _suffix_priority(
                prev.name, _RAW_TIFF_EXTS
            ):
                raw_files[stem] = f

    if all(stem == root.name for stem in std_files):
        direct_channels = _detect_channel_folder_paths(root)
        if direct_channels is not None:
            sn = root.name
            if sn in std_files:
                return {
                    sn: SampleImageSource(
                        sample_name=sn,
                        primary_path=std_files[sn],
                        output_dir=root,
                        channel_paths=direct_channels,
                        is_standardized=True,
                    )
                }
            return {
                sn: SampleImageSource(
                    sample_name=sn,
                    primary_path=direct_channels[0],
                    output_dir=root,
                    channel_paths=direct_channels,
                    is_standardized=False,
                )
            }

    sources: Dict[str, SampleImageSource] = {}
    for stem, path in std_files.items():
        sources[stem] = SampleImageSource(
            sample_name=stem,
            primary_path=path,
            output_dir=root,
            channel_paths=None,
            is_standardized=True,
        )
    for stem, path in raw_files.items():
        if stem not in sources:
            sources[stem] = SampleImageSource(
                sample_name=stem,
                primary_path=path,
                output_dir=root,
                channel_paths=None,
                is_standardized=False,
            )

    for sub in sorted(root.iterdir()):
        if not sub.is_dir():
            continue
        if sub.name.startswith(".") or sub.name.lower() in _IGNORED_SUBDIRS:
            continue
        ch_paths = _detect_channel_folder_paths(sub)
        if ch_paths is None:
            continue
        sn = sub.name
        if sn in std_files:
            sources[sn] = SampleImageSource(
                sample_name=sn,
                primary_path=std_files[sn],
                output_dir=root,
                channel_paths=ch_paths,
                is_standardized=True,
            )
        elif sn not in sources:
            sources[sn] = SampleImageSource(
                sample_name=sn,
                primary_path=ch_paths[0],
                output_dir=root,
                channel_paths=ch_paths,
                is_standardized=False,
            )

    return {k: sources[k] for k in sorted(sources.keys())}


def discover_image_files(directory: Path) -> Dict[str, Path]:
    """Discover multiplexed image TIFFs in *directory*, prioritizing ``*_image.*``."""
    return {k: v.primary_path for k, v in discover_sample_sources(directory).items()}


def strip_subset_suffix(sample_name: str) -> str:
    """Strip any trailing ``_subset`` tokens (case-insensitive) from *sample_name*."""
    return _SUBSET_STEM_RE.sub("", str(sample_name or "").strip())


def is_standardized_image_path(filepath: Union[Path, str]) -> bool:
    """Return True when *filepath* ends with a standardized ``*_image.*`` suffix."""
    lower = Path(filepath).name.lower()
    return any(lower.endswith(sfx) for sfx in _IMAGE_SUFFIXES)


def is_subset_sample_source(
    sample_name: str,
    src: Optional[SampleImageSource] = None,
) -> bool:
    """Return True when *sample_name* or its primary file represents a ``*_subset`` artifact."""
    if _SUBSET_STEM_RE.search(str(sample_name or "")):
        return True
    if src is not None and getattr(src, "primary_path", None) is not None:
        return bool(_SUBSET_FILENAME_RE.search(Path(src.primary_path).name))
    return False


def select_reference_sample_name(
    sources: Dict[str, SampleImageSource],
) -> Optional[str]:
    """Return the first non-subset sample key in *sources*, or first key if none exist."""
    if not sources:
        return None
    ordered = sorted(sources.keys())
    for name in ordered:
        if not is_subset_sample_source(name, sources[name]):
            return name
    return ordered[0]


def _source_display_name(sample_name: str, src: SampleImageSource) -> str:
    """Return researcher-readable filename (or folder name) for *src*."""
    if not getattr(src, "is_standardized", False) and getattr(src, "channel_paths", None):
        return str(sample_name)
    primary = getattr(src, "primary_path", None)
    return Path(primary).name if primary is not None else str(sample_name)


def validate_directory_sample_sources(
    sources: Dict[str, SampleImageSource],
    selected_indices: Optional[Sequence[int]] = None,
) -> Optional[Dict[str, Any]]:
    """Validate that discovered directory sources share a consistent panel without subset conflicts."""
    if not sources:
        return None

    ordered_names = sorted(sources.keys())
    counts: Dict[str, int] = {
        name: int(probe_channel_count(sources[name])) for name in ordered_names
    }
    subset_names = [
        name for name in ordered_names if is_subset_sample_source(name, sources[name])
    ]
    subset_set = set(subset_names)
    non_subset_names = [name for name in ordered_names if name not in subset_set]
    non_subset_set = set(non_subset_names)
    non_subset_lower = {name.lower() for name in non_subset_names}

    ref_pool = non_subset_names if non_subset_names else ordered_names
    freq = Counter(counts[name] for name in ref_pool)
    reference_channels = int(max(freq.keys(), key=lambda ch: (freq[ch], ch)))

    sel_ints: Optional[List[int]] = None
    if selected_indices is not None:
        sel_ints = [int(i) for i in selected_indices]
        if not sel_ints:
            return {
                "kind": "channel_mismatch",
                "reference_channels": reference_channels,
                "conflicting_files": [],
                "message": "At least one channel index must be selected before loading.",
            }

    subset_conflicts: List[Tuple[str, int]] = []
    channel_conflicts: List[Tuple[str, int]] = []

    for name in ordered_names:
        src = sources[name]
        ch_count = counts[name]
        is_sub = name in subset_set
        disp = _source_display_name(name, src)
        out_of_range = bool(
            sel_ints is not None and any(idx < 0 or idx >= ch_count for idx in sel_ints)
        )

        if is_sub:
            base_name = strip_subset_suffix(name)
            has_base = bool(base_name) and (
                base_name in non_subset_set or base_name.lower() in non_subset_lower
            )
            differs_from_non_subset = (
                bool(non_subset_names) and ch_count != reference_channels
            )
            if has_base or differs_from_non_subset or out_of_range:
                subset_conflicts.append((disp, ch_count))
                continue

        if ch_count != reference_channels or out_of_range:
            channel_conflicts.append((disp, ch_count))

    if not subset_conflicts and not channel_conflicts:
        return None

    kind = "subset_conflict" if subset_conflicts else "channel_mismatch"
    conflicting_files = subset_conflicts + channel_conflicts
    file_lines = "\n".join(
        f"  - {fname} ({n_ch} channel{'s' if n_ch != 1 else ''})"
        for fname, n_ch in conflicting_files
    )

    if kind == "subset_conflict":
        bad_indices = (
            [
                idx
                for idx in sel_ints
                if idx < 0 or any(idx >= n for _, n in conflicting_files)
            ]
            if sel_ints is not None
            else []
        )
        if bad_indices:
            bad_desc = ", ".join(str(idx) for idx in bad_indices)
            message = (
                f"Selected channel index ({bad_desc}) is incompatible with the listed "
                f"subset image file(s) (reference panel: {reference_channels} channels):\n"
                f"{file_lines}\n\n"
                "Please remove the listed *_subset_image.tiff file(s) or move them into a "
                "separate subset folder so all tissues in this folder share a consistent marker panel."
            )
        else:
            message = (
                f"Detected subset image file(s) conflicting with the {reference_channels}-channel "
                f"folder panel:\n{file_lines}\n\n"
                "Please remove the listed *_subset_image.tiff file(s) or move them into a "
                "separate subset folder so all tissues in this folder share a consistent marker panel."
            )
    else:
        has_oob = bool(
            sel_ints is not None
            and any(idx < 0 or idx >= n for _, n in conflicting_files for idx in sel_ints)
        )
        if has_oob and len(set(counts.values())) == 1:
            bad_indices = [idx for idx in sel_ints if idx < 0 or idx >= reference_channels]
            bad_desc = ", ".join(str(idx) for idx in bad_indices)
            message = (
                f"Selected channel index ({bad_desc}) is out of range for the "
                f"{reference_channels}-channel images in this folder:\n{file_lines}\n\n"
                "Please choose channel indices within the available channel count so all "
                "tissues share a consistent marker panel."
            )
        else:
            message = (
                f"Detected inconsistent channel counts across tissues in this folder "
                f"(reference panel: {reference_channels} channels):\n{file_lines}\n\n"
                "Please remove or move the mismatched file(s) into a separate folder so all "
                "tissues in this folder share a consistent marker panel."
            )

    return {
        "kind": kind,
        "reference_channels": reference_channels,
        "conflicting_files": conflicting_files,
        "message": message,
    }


def _open_tiff_zarr_array(
    filepath_or_store: Any,
    series_idx: int = 0,
    level: int = 0,
) -> Any:
    """Open *filepath_or_store* at *series_idx* and *level* lazily as a Dask array."""
    if isinstance(filepath_or_store, (str, Path, os.PathLike)):
        store = tifffile.imread(
            str(filepath_or_store),
            series=series_idx,
            level=level,
            aszarr=True,
        )
    else:
        store = filepath_or_store

    if zarr is not None:
        zg = zarr.open(store, mode="r")
        if hasattr(zg, "keys"):
            keys = list(zg.keys())
            if keys:
                lvl_key = str(level)
                comp = lvl_key if lvl_key in keys else ("0" if "0" in keys else keys[0])
                return da.from_zarr(store, component=comp)
    return da.from_zarr(store)


def _normalize_chw_chunked(raw: Any, axes: Optional[str] = None) -> Tuple[da.Array, int]:
    """Normalize *raw* to lazy ``(C, H, W)`` Dask array with ``(1, min(512, H), min(512, W))`` chunks."""
    chw, n_ch = normalize_array_to_chw(raw, axes=axes)
    if not isinstance(chw, da.Array):
        chw = da.asarray(chw)
    h_l, w_l = int(chw.shape[1]), int(chw.shape[2])
    target_chunks = (1, min(512, max(1, h_l)), min(512, max(1, w_l)))
    if getattr(chw, "chunksize", None) != target_chunks:
        chw = chw.rechunk(target_chunks)
    return chw, int(n_ch)


def _append_virtual_chw_levels(
    pyramid: List[da.Array],
    max_virtual_levels: int,
) -> List[da.Array]:
    """Append 2x strided virtual Dask levels when single-level ``max(H, W) > 4096``."""
    if len(pyramid) != 1 or int(max_virtual_levels) <= 0:
        return pyramid
    lvl0 = pyramid[0]
    h0, w0 = int(lvl0.shape[1]), int(lvl0.shape[2])
    if max(h0, w0) <= 4096:
        return pyramid

    cur = lvl0
    for _ in range(int(max_virtual_levels)):
        h_cur, w_cur = int(cur.shape[1]), int(cur.shape[2])
        if max(h_cur, w_cur) <= 1024 or h_cur < 2 or w_cur < 2:
            break
        cur = cur[:, ::2, ::2]
        pyramid.append(cur)
    return pyramid


def _load_single_tiff_pyramid(
    filepath: Path,
    *,
    max_virtual_levels: int = 5,
    level0_only: bool = False,
) -> List[da.Array]:
    """Load one TIFF/OME-TIFF/QPTIFF file as a list of lazy ``(C, H_l, W_l)`` Dask levels."""
    rec = _probe_tiff_header_record(filepath)
    if rec is not None:
        s_idx = rec.series_idx
        num_levels = rec.num_levels
        level_axes = rec.level_axes
    else:
        s_idx = 0
        num_levels = 1
        level_axes = (None,)
        try:
            with tifffile.TiffFile(str(filepath)) as tif:
                s_idx = _select_primary_tiff_series(tif)
                if s_idx < len(tif.series):
                    series = tif.series[s_idx]
                    s_axes = getattr(series, "axes", None)
                    lvls = getattr(series, "levels", None) or ()
                    num_levels = max(1, len(lvls))
                    level_axes = (
                        tuple(getattr(l, "axes", None) or s_axes for l in lvls)
                        if lvls
                        else (s_axes,)
                    )
        except Exception:
            pass

    read_levels = 1 if level0_only else max(1, num_levels)
    pyramid: List[da.Array] = []
    for lvl_idx in range(read_levels):
        axes_l = level_axes[lvl_idx] if lvl_idx < len(level_axes) else level_axes[0]
        try:
            raw_l = _open_tiff_zarr_array(filepath, series_idx=s_idx, level=lvl_idx)
            chw_l, _ = _normalize_chw_chunked(raw_l, axes=axes_l)
        except Exception:
            if lvl_idx == 0:
                raise
            break
        if lvl_idx > 0 and int(chw_l.shape[0]) != int(pyramid[0].shape[0]):
            break
        pyramid.append(chw_l)

    if not level0_only:
        _append_virtual_chw_levels(pyramid, max_virtual_levels)
    return pyramid


def _load_pyramid_levels_internal(
    source: Union[Path, str, SampleImageSource, Sequence[Union[Path, str]]],
    *,
    max_virtual_levels: int = 5,
    level0_only: bool = False,
) -> List[da.Array]:
    """Load lazy ``(C, H_l, W_l)`` Dask pyramid levels for any supported source."""
    if isinstance(source, SampleImageSource):
        if not source.is_standardized and source.channel_paths:
            return _load_pyramid_levels_internal(
                source.channel_paths,
                max_virtual_levels=max_virtual_levels,
                level0_only=level0_only,
            )
        return _load_single_tiff_pyramid(
            Path(source.primary_path),
            max_virtual_levels=max_virtual_levels,
            level0_only=level0_only,
        )

    if isinstance(source, (list, tuple)) or (
        isinstance(source, Sequence) and not isinstance(source, (str, bytes, Path))
    ):
        paths = [Path(p) for p in source]
        if not paths:
            raise ValueError("Cannot load empty channel path sequence.")
        planes: List[da.Array] = []
        for plane_path in paths:
            lvls = _load_single_tiff_pyramid(
                plane_path,
                max_virtual_levels=0,
                level0_only=True,
            )
            planes.append(lvls[0][0])
        stacked = da.stack(planes, axis=0)
        h0, w0 = int(stacked.shape[1]), int(stacked.shape[2])
        target_chunks = (1, min(512, max(1, h0)), min(512, max(1, w0)))
        if getattr(stacked, "chunksize", None) != target_chunks:
            stacked = stacked.rechunk(target_chunks)
        pyramid = [stacked]
        if not level0_only:
            _append_virtual_chw_levels(pyramid, max_virtual_levels)
        return pyramid

    return _load_single_tiff_pyramid(
        Path(source),
        max_virtual_levels=max_virtual_levels,
        level0_only=level0_only,
    )


def load_multichannel_tiff_pyramid(
    path: Union[Path, str, SampleImageSource, Sequence[Union[Path, str]]],
    max_virtual_levels: int = 5,
) -> Tuple[List[da.Array], List[str]]:
    """Load a TIFF/OME-TIFF/QPTIFF as lazy ``(C, H_l, W_l)`` Dask pyramid levels and channel names."""
    pyramid = _load_pyramid_levels_internal(
        path,
        max_virtual_levels=max_virtual_levels,
        level0_only=False,
    )
    n_ch = int(pyramid[0].shape[0])
    meta = probe_panel_metadata(path)
    raw_names = list(meta.get("channel_names") or [])
    if raw_names:
        channel_names = _align_channel_names(raw_names, n_ch)
    else:
        channel_names = [f"Ch_{idx + 1}" for idx in range(n_ch)]
    return pyramid, channel_names


def load_multichannel_tiff(
    source: Union[Path, str, SampleImageSource, Sequence[Union[Path, str]]],
) -> Tuple[Any, int]:
    """Load a TIFF, ``SampleImageSource``, or 2-D channel sequence lazily as ``(C, H, W)``."""
    pyramid = _load_pyramid_levels_internal(
        source,
        max_virtual_levels=0,
        level0_only=True,
    )
    lvl0 = pyramid[0]
    return lvl0, int(lvl0.shape[0])


def build_multiscale_labels_pyramid(
    mask: Union[np.ndarray, da.Array],
    max_levels: int = 5,
) -> List[da.Array]:
    """Build a compact lazy Dask multiscale labels pyramid preserving ``uint16`` when possible."""
    arr: Any = mask
    if getattr(arr, "ndim", 0) > 2 and int(arr.shape[0]) == 1:
        arr = arr[0]
    if getattr(arr, "ndim", 0) != 2:
        raise ValueError(f"Expected 2-D mask array, got shape {getattr(arr, 'shape', None)}.")

    if isinstance(arr, da.Array):
        if arr.dtype not in (np.uint8, np.uint16, np.uint32):
            if np.issubdtype(arr.dtype, np.floating):
                arr = da.clip(da.rint(da.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)), 0, np.iinfo(np.uint32).max).astype(np.uint32)
            elif np.issubdtype(arr.dtype, np.signedinteger):
                arr = da.clip(arr, 0, None).astype(np.uint32)
            else:
                arr = arr.astype(np.uint32)
    else:
        arr_np = np.asarray(arr)
        if arr_np.dtype in (np.uint8, np.uint16):
            arr = arr_np
        elif np.issubdtype(arr_np.dtype, np.integer):
            if arr_np.size == 0:
                arr = np.asarray(arr_np, dtype=np.uint16)
            else:
                m_min = int(arr_np.min())
                m_max = int(arr_np.max())
                if m_min < 0:
                    arr_np = np.clip(arr_np, 0, None)
                if m_max <= 65535:
                    arr = np.asarray(arr_np, dtype=np.uint16)
                else:
                    arr = np.asarray(arr_np, dtype=np.uint32)
        elif np.issubdtype(arr_np.dtype, np.floating):
            clean = np.nan_to_num(arr_np, nan=0.0, posinf=0.0, neginf=0.0)
            clean = np.clip(np.rint(clean), 0, np.iinfo(np.uint32).max)
            m_max = float(clean.max()) if clean.size > 0 else 0.0
            arr = np.asarray(clean, dtype=np.uint16 if m_max <= 65535.0 else np.uint32)
        else:
            arr = np.asarray(arr_np, dtype=np.uint32)

    h, w = int(arr.shape[0]), int(arr.shape[1])
    chunk_hw = (min(1024, max(1, h)), min(1024, max(1, w)))
    if isinstance(arr, da.Array):
        lvl0 = arr if getattr(arr, "chunksize", None) == chunk_hw else arr.rechunk(chunk_hw)
    else:
        lvl0 = da.from_array(arr, chunks=chunk_hw)

    pyramid: List[da.Array] = [lvl0]
    limit = max(1, int(max_levels))
    while len(pyramid) < limit:
        prev = pyramid[-1]
        ph, pw = int(prev.shape[0]), int(prev.shape[1])
        if max(ph, pw) <= 2048 or ph < 2 or pw < 2:
            break
        pyramid.append(prev[::2, ::2])
    return pyramid


def load_existing_mask(filepath: Path) -> Optional[np.ndarray]:
    """Load an existing uint32 segmentation mask from primary ``level=0``, or None."""
    path = Path(filepath)
    if not path.exists():
        return None
    with tifffile.TiffFile(str(path)) as tif:
        s_idx = _select_primary_tiff_series(tif)
        series = tif.series[s_idx]
        axes = getattr(series, "axes", None)
        if getattr(series, "levels", None):
            raw = series.levels[0].asarray()
        else:
            raw = tif.asarray(series=s_idx)

    arr, _ = normalize_array_to_chw(raw, axes=axes)
    if arr.ndim > 2 and arr.shape[0] == 1:
        arr = arr[0]

    arr_np = np.asarray(arr)
    if np.issubdtype(arr_np.dtype, np.floating):
        arr_np = np.nan_to_num(arr_np, nan=0.0, posinf=0.0, neginf=0.0)
        arr_np = np.clip(np.rint(arr_np), 0, np.iinfo(np.uint32).max)
    elif np.issubdtype(arr_np.dtype, np.signedinteger):
        arr_np = np.clip(arr_np, 0, None)
    return np.asarray(arr_np, dtype=np.uint32)


def probe_channel_count(
    source: Union[Path, str, SampleImageSource, Sequence[Union[Path, str]]],
) -> int:
    """Read TIFF/OME-XML/folder metadata to determine channel count without pixel reads."""
    if isinstance(source, SampleImageSource):
        if not source.is_standardized and source.channel_paths:
            return len(source.channel_paths)
        return probe_channel_count(source.primary_path)

    if isinstance(source, (list, tuple)) or (
        isinstance(source, Sequence) and not isinstance(source, (str, bytes, Path))
    ):
        return len(source)

    probed = _probe_tiff_shape_and_channels(Path(source))
    return probed[0] if probed is not None else 1


def _probe_ome_channel_names_from_tif(
    tif: tifffile.TiffFile,
    series_idx: int = 0,
) -> List[str]:
    """Extract ordered non-empty ``Channel`` names from an open OME-TIFF handle."""
    if not getattr(tif, "is_ome", False) or not getattr(tif, "ome_metadata", None):
        return []
    try:
        root = ET.fromstring(tif.ome_metadata)
        images = root.findall(".//{*}Image")
        target = images[series_idx] if 0 <= series_idx < len(images) else root
        channels = target.findall(".//{*}Channel")
        names = []
        for ch in channels:
            name = ch.attrib.get("Name") or ch.attrib.get("Fluor", "")
            names.append(name.strip())
        return [n for n in names if n]
    except Exception:
        return []


def probe_ome_channel_names(filepath: Path) -> List[str]:
    """Extract ordered non-empty ``Channel Name`` / ``Fluor`` values from OME-XML."""
    rec = _probe_tiff_header_record(Path(filepath))
    return list(rec.ome_names) if rec is not None else []


def _xml_child_text(root: ET.Element, tag_name: str) -> str:
    """Return stripped text of direct child *tag_name* (namespace-agnostic), or empty str."""
    for child in root:
        local = child.tag.split("}", 1)[-1]
        if local == tag_name and child.text and child.text.strip():
            return child.text.strip()
    return ""


def _probe_qpi_names_from_tif(tif: tifffile.TiffFile, series_idx: int = 0) -> List[str]:
    """Extract QPI ``<Biomarker>`` / ``<Name>`` labels from primary series pages."""
    series_list = getattr(tif, "series", None) or []
    if not (0 <= series_idx < len(series_list)):
        return []
    series = series_list[series_idx]
    levels = getattr(series, "levels", None) or []
    pages = levels[0].pages if levels else getattr(series, "pages", ())

    raw_names: List[str] = []
    found_any = False
    for page in pages:
        desc = getattr(page, "description", "") or ""
        if not desc or (
            "PerkinElmer-QPI" not in desc
            and "<Biomarker>" not in desc
            and not getattr(tif, "is_qpi", False)
        ):
            raw_names.append("")
            continue
        try:
            root = ET.fromstring(desc)
        except Exception:
            raw_names.append("")
            continue
        bio = _xml_child_text(root, "Biomarker")
        if not bio:
            bio_elem = root.find(".//{*}Biomarker")
            if bio_elem is not None and bio_elem.text:
                bio = bio_elem.text.strip()
        if not bio:
            bio = _xml_child_text(root, "Name")
        if bio:
            found_any = True
        raw_names.append(bio)

    if not found_any:
        return []
    return [name or f"Ch_{idx + 1}" for idx, name in enumerate(raw_names)]


def probe_qpi_channel_names(filepath: Path) -> List[str]:
    """Extract ordered biomarker/channel names from PerkinElmer QPI XML descriptions."""
    rec = _probe_tiff_header_record(Path(filepath))
    return list(rec.qpi_names) if rec is not None else []


def _probe_imagej_labels_from_tif(tif: tifffile.TiffFile) -> List[str]:
    """Extract ImageJ slice labels if present in *tif* metadata."""
    ij = getattr(tif, "imagej_metadata", None)
    if not isinstance(ij, dict):
        return []
    labels = ij.get("Labels")
    if isinstance(labels, str):
        parsed = [line.strip() for line in labels.splitlines() if line.strip()]
        return parsed
    if isinstance(labels, (list, tuple)):
        parsed = [str(item).strip() for item in labels]
        return parsed if any(parsed) else []
    return []


def _rational_to_float(val: Any) -> Optional[float]:
    """Convert a TIFF rational ``(num, den)`` or numeric tag value to float."""
    try:
        if isinstance(val, (tuple, list)) and len(val) == 2:
            num, den = float(val[0]), float(val[1])
            return num / den if den != 0.0 else None
        out = float(val)
        return out if math.isfinite(out) else None
    except (TypeError, ValueError, ZeroDivisionError):
        return None


def _unit_to_um_scale(unit: str) -> Optional[float]:
    """Return multiplier converting *unit* to micrometers."""
    u = unit.strip().lower()
    if u in {
        "µm",
        "\u00b5m",
        "\u03bcm",
        r"\u00b5m",
        r"\u03bcm",
        "um",
        "micron",
        "microns",
        "micrometer",
        "micrometre",
    }:
        return 1.0
    if u in {"nm", "nanometer", "nanometre"}:
        return 1e-3
    if u in {"mm", "millimeter", "millimetre"}:
        return 1e3
    if u in {"cm", "centimeter", "centimetre"}:
        return 1e4
    if u in {"m", "meter", "metre"}:
        return 1e6
    return None


def _compute_pixel_size_um_from_tif(
    tif: tifffile.TiffFile,
    series_idx: int = 0,
) -> Optional[float]:
    """Compute physical pixel size in micrometers from OME-XML, ImageJ, or TIFF tags."""
    if getattr(tif, "is_ome", False) and getattr(tif, "ome_metadata", None):
        try:
            root = ET.fromstring(tif.ome_metadata)
            images = root.findall(".//{*}Image")
            target = images[series_idx] if 0 <= series_idx < len(images) else root
            pixels = target.find(".//{*}Pixels")
            if pixels is not None and "PhysicalSizeX" in pixels.attrib:
                val = float(pixels.attrib["PhysicalSizeX"])
                unit = pixels.attrib.get("PhysicalSizeXUnit", "µm")
                scale = _unit_to_um_scale(unit) or 1.0
                um = val * scale
                if math.isfinite(um) and um > 0.0:
                    return um
        except Exception:
            pass

    series_list = getattr(tif, "series", None) or []
    if not (0 <= series_idx < len(series_list)):
        return None
    series = series_list[series_idx]
    levels = getattr(series, "levels", None) or []
    pages = levels[0].pages if levels else getattr(series, "pages", ())
    if not pages or pages[0] is None:
        return None
    page0 = pages[0]

    xr_tag = page0.tags.get("XResolution")
    px_per_unit = _rational_to_float(xr_tag.value) if xr_tag is not None else None
    if px_per_unit is None or px_per_unit <= 0.0:
        return None

    ij = getattr(tif, "imagej_metadata", None)
    if isinstance(ij, dict):
        ij_unit = str(ij.get("unit") or "").strip()
        ij_scale = _unit_to_um_scale(ij_unit)
        if ij_scale is not None:
            um = ij_scale / px_per_unit
            return um if math.isfinite(um) and um > 0.0 else None

    ru_tag = page0.tags.get("ResolutionUnit")
    ru_val = ru_tag.value if ru_tag is not None else None
    try:
        ru_int = int(ru_val) if ru_val is not None else 0
    except (TypeError, ValueError):
        ru_int = 0

    if ru_int == 3:
        um = 10000.0 / px_per_unit
        return um if math.isfinite(um) and um > 0.0 else None
    if ru_int == 2:
        um = 25400.0 / px_per_unit
        return um if math.isfinite(um) and um > 0.0 else None
    return None


def _probe_pixel_size_um_from_tif(tif: tifffile.TiffFile, series_idx: int = 0) -> Optional[float]:
    """Infer cached physical pixel size in micrometers from OME-XML, ImageJ, or TIFF tags."""
    fpath = getattr(getattr(tif, "filehandle", None), "path", None)
    fkey = _file_stat_key(fpath) if fpath else None
    cache_key = (*fkey, int(series_idx)) if fkey is not None else None
    if cache_key is not None:
        cached = _cache_get(_PIXEL_SIZE_UM_CACHE, cache_key)
        if cached is not _CACHE_MISS:
            return cached

    um = _compute_pixel_size_um_from_tif(tif, series_idx=series_idx)
    if cache_key is not None:
        _cache_set(_PIXEL_SIZE_UM_CACHE, cache_key, um)
    return um


def _read_mapping_dataframe(filepath: Path) -> pd.DataFrame:
    """Load a CSV or Excel channel-mapping sheet into a DataFrame."""
    path = Path(filepath)
    if not path.is_file():
        raise FileNotFoundError(f"Channel mapping sheet not found: '{path}'.")
    lower = path.name.lower()
    if lower.endswith(".csv"):
        return pd.read_csv(path)
    return pd.read_excel(path)


def parse_channel_mapping_dict(filepath: Union[str, Path]) -> Dict[int, str]:
    """Parse ``.xlsx``/``.xls``/``.csv`` channel sheet into a 0-based ``{idx: marker}`` dict."""
    path = Path(filepath)
    fkey = _file_stat_key(path)
    if fkey is not None:
        cached = _cache_get(_CHANNEL_SHEET_CACHE, fkey)
        if cached is not _CACHE_MISS:
            return dict(cached)

    df = _read_mapping_dataframe(path)
    col_map = {str(col).strip().lower(): col for col in df.columns}

    chan_col = next(
        (col_map[alias] for alias in _CHANNEL_SHEET_COL_ALIASES if alias in col_map),
        None,
    )
    marker_col = next(
        (col_map[alias] for alias in _MARKER_SHEET_COL_ALIASES if alias in col_map),
        None,
    )
    if chan_col is None or marker_col is None:
        raise KeyError(
            "Channel mapping sheet must have columns matching "
            "'channels'/'channel'/'index' and 'markers'/'marker'/'name'/'label'."
        )

    pairs: List[Tuple[int, str]] = []
    for _, row in df.iterrows():
        raw_idx = row[chan_col]
        raw_marker = row[marker_col]
        if pd.isna(raw_idx) or pd.isna(raw_marker):
            continue
        marker = str(raw_marker).strip()
        if not marker:
            continue
        try:
            idx_float = float(raw_idx)
            if not math.isfinite(idx_float):
                continue
            idx_int = int(round(idx_float))
            if abs(idx_float - idx_int) > 1e-6:
                continue
        except (TypeError, ValueError):
            continue
        pairs.append((idx_int, marker))

    if not pairs:
        if fkey is not None:
            _cache_set(_CHANNEL_SHEET_CACHE, fkey, {})
        return {}

    min_idx = min(idx for idx, _ in pairs)
    offset = 0 if min_idx == 0 else (1 if min_idx >= 1 else 0)
    mapping: Dict[int, str] = {}
    for raw_idx, marker in pairs:
        zero_idx = raw_idx - offset
        if zero_idx >= 0:
            mapping[zero_idx] = marker
    if fkey is not None:
        _cache_set(_CHANNEL_SHEET_CACHE, fkey, dict(mapping))
    return mapping


def parse_channel_mapping_sheet(filepath: Union[str, Path]) -> List[str]:
    """Parse a channel-to-marker spreadsheet into an ordered list of marker names."""
    mapping = parse_channel_mapping_dict(filepath)
    if not mapping:
        return []
    max_idx = max(mapping.keys())
    return [mapping.get(idx, f"Ch_{idx + 1}") for idx in range(max_idx + 1)]


def _sheet_candidates_signature(directory: Optional[Path]) -> Tuple[Any, ...]:
    """Return stat signature of candidate spreadsheet files in *directory*."""
    if directory is None:
        return ()
    root = Path(directory)
    if not root.is_dir():
        return ()
    sheet_exts = (".xlsx", ".xls", ".csv")
    items: List[Tuple[str, int, int]] = []
    try:
        with os.scandir(root) as it:
            for entry in it:
                name = entry.name
                if name.startswith(".") or name.startswith("~$") or name.lower() in _IGNORED_FILENAMES:
                    continue
                if not any(name.lower().endswith(ext) for ext in sheet_exts):
                    continue
                try:
                    if not entry.is_file():
                        continue
                    st = entry.stat()
                    items.append((name, int(st.st_mtime_ns), int(st.st_size)))
                except OSError:
                    continue
    except OSError:
        return ()
    items.sort()
    return (os.path.normpath(str(root)), tuple(items))


def discover_companion_channel_sheet(directory: Path) -> Optional[Path]:
    """Find a valid channel-mapping spreadsheet in *directory*, prioritizing ChannelList files."""
    root = Path(directory)
    if not root.is_dir():
        return None

    sheet_exts = (".xlsx", ".xls", ".csv")
    keywords = ("channellist", "channel_list", "channel", "marker", "panel", "mapping")
    candidates: List[Tuple[int, int, str, Path]] = []

    for item in sorted(root.iterdir()):
        if not item.is_file() or _is_ignored_artifact(item):
            continue
        ext = item.suffix.lower()
        if ext not in sheet_exts:
            continue
        stem_lower = item.stem.lower()
        kw_rank = 0 if any(kw in stem_lower for kw in keywords) else 1
        ext_rank = sheet_exts.index(ext)
        candidates.append((kw_rank, ext_rank, item.name.lower(), item))

    candidates.sort()
    for _, _, _, cand in candidates:
        try:
            mapping = parse_channel_mapping_dict(cand)
            if mapping:
                return cand
        except Exception:
            continue
    return None


def _align_channel_names(names: Sequence[str], num_channels: int) -> List[str]:
    """Pad/truncate *names* to *num_channels* and deduplicate case-insensitively."""
    clipped = list(names[:num_channels])
    if len(clipped) < num_channels:
        clipped.extend(f"Ch_{idx + 1}" for idx in range(len(clipped), num_channels))
    return deduplicate_marker_names(clipped)


def probe_panel_metadata(
    source: Union[SampleImageSource, Path, str, Sequence[Union[Path, str]]],
    directory: Optional[Path] = None,
) -> Dict[str, Any]:
    """Probe cached ``num_channels``, ``channel_names``, and ``pixel_size_um`` by source priority."""
    channel_paths: Optional[Tuple[Path, ...]] = None
    is_standardized = False
    primary_path: Optional[Path] = None
    search_dir: Optional[Path] = Path(directory) if directory is not None else None

    if isinstance(source, SampleImageSource):
        primary_path = Path(source.primary_path)
        channel_paths = source.channel_paths
        is_standardized = bool(source.is_standardized)
        if search_dir is None:
            search_dir = Path(source.output_dir)
    elif isinstance(source, (list, tuple)) or (
        isinstance(source, Sequence) and not isinstance(source, (str, bytes, Path))
    ):
        channel_paths = tuple(Path(p) for p in source)
        primary_path = channel_paths[0] if channel_paths else None
        if search_dir is None and primary_path is not None:
            search_dir = primary_path.parent
    else:
        primary_path = Path(source)
        is_standardized = any(primary_path.name.lower().endswith(sfx) for sfx in _IMAGE_SUFFIXES)
        if search_dir is None:
            search_dir = primary_path.parent

    primary_key = _file_stat_key(primary_path) if primary_path is not None else None
    channel_keys = (
        tuple(_file_stat_key(p) for p in channel_paths)
        if channel_paths is not None
        else None
    )
    can_cache = (primary_path is None or primary_key is not None) and (
        channel_keys is None or all(k is not None for k in channel_keys)
    )
    sheet_sig = _sheet_candidates_signature(search_dir) if can_cache else ()
    panel_cache_key = (
        (is_standardized, primary_key, channel_keys, sheet_sig) if can_cache else None
    )
    if panel_cache_key is not None:
        cached_meta = _cache_get(_PANEL_METADATA_CACHE, panel_cache_key)
        if cached_meta is not _CACHE_MISS:
            return {
                "num_channels": int(cached_meta["num_channels"]),
                "channel_names": list(cached_meta["channel_names"]),
                "pixel_size_um": cached_meta["pixel_size_um"],
            }

    num_channels = probe_channel_count(source)
    ome_names: List[str] = []
    qpi_names: List[str] = []
    imagej_names: List[str] = []
    pixel_size_um: Optional[float] = None

    inspect_path = (
        channel_paths[0]
        if (channel_paths and not is_standardized)
        else primary_path
    )
    if inspect_path is not None and inspect_path.is_file():
        rec = _probe_tiff_header_record(inspect_path)
        if rec is not None:
            pixel_size_um = rec.pixel_size_um
            if not (channel_paths and not is_standardized):
                ome_names = list(rec.ome_names)
                qpi_names = list(rec.qpi_names)
                imagej_names = list(rec.imagej_names)

    selected_names: List[str] = []
    if is_standardized and ome_names:
        selected_names = _align_channel_names(ome_names, num_channels)
    elif channel_paths and (not is_standardized or len(channel_paths) == num_channels):
        raw_ch = [_strip_image_suffix(p.name) for p in channel_paths]
        selected_names = _align_channel_names(raw_ch, num_channels)
    else:
        sheet_path = (
            discover_companion_channel_sheet(search_dir) if search_dir is not None else None
        )
        if sheet_path is not None:
            try:
                mapping = parse_channel_mapping_dict(sheet_path)
            except Exception:
                mapping = {}
            if mapping and any(0 <= idx < num_channels for idx in mapping):
                sheet_names = [mapping.get(idx, f"Ch_{idx + 1}") for idx in range(num_channels)]
                selected_names = deduplicate_marker_names(sheet_names)

        if not selected_names and ome_names:
            selected_names = _align_channel_names(ome_names, num_channels)
        elif not selected_names and qpi_names:
            selected_names = _align_channel_names(qpi_names, num_channels)
        elif not selected_names and imagej_names:
            selected_names = _align_channel_names(imagej_names, num_channels)

    result = {
        "num_channels": int(num_channels),
        "channel_names": selected_names,
        "pixel_size_um": pixel_size_um,
    }
    if panel_cache_key is not None:
        _cache_set(
            _PANEL_METADATA_CACHE,
            panel_cache_key,
            {
                "num_channels": int(num_channels),
                "channel_names": tuple(selected_names),
                "pixel_size_um": pixel_size_um,
            },
        )
    return result


def _collect_source_input_paths(
    source: Union[SampleImageSource, Path, str, Sequence[Union[Path, str]]],
) -> set[Path]:
    """Collect resolved input file paths for *source* so raw files are never overwritten."""
    inputs: set[Path] = set()
    if isinstance(source, SampleImageSource):
        if source.primary_path is not None:
            inputs.add(Path(source.primary_path).resolve())
        if source.channel_paths:
            for p in source.channel_paths:
                inputs.add(Path(p).resolve())
    elif isinstance(source, (list, tuple)) or (
        isinstance(source, Sequence) and not isinstance(source, (str, bytes, Path))
    ):
        for p in source:
            inputs.add(Path(p).resolve())
    else:
        inputs.add(Path(source).resolve())
    return inputs


def _evict_probe_caches_for_path(target: Path) -> None:
    """Remove any cached probe entries matching *target*'s resolved path."""
    try:
        norm_p = os.path.normpath(str(target.resolve()))
    except OSError:
        return
    with _PROBE_CACHE_LOCK:
        for k in [k for k in _TIFF_HEADER_CACHE if k[0] == norm_p]:
            _TIFF_HEADER_CACHE.pop(k, None)
        for k in [k for k in _PIXEL_SIZE_UM_CACHE if k[0] == norm_p]:
            _PIXEL_SIZE_UM_CACHE.pop(k, None)
        for k in [k for k in _CHANNEL_SHEET_CACHE if k[0] == norm_p]:
            _CHANNEL_SHEET_CACHE.pop(k, None)
        _PANEL_METADATA_CACHE.clear()


def _iter_tiled_level_chunks(
    lazy_arr: Any,
    indices: Sequence[int],
    step: int,
    dtype: np.dtype,
    tile_h: int = 256,
    tile_w: int = 256,
):
    """Yield contiguous ``(<=tile_h, <=tile_w)`` tiles per channel at *step* stride."""
    band_rows = tile_h * 2
    for ch_idx in indices:
        plane_lazy = lazy_arr[ch_idx, ::step, ::step]
        h_l, w_l = int(plane_lazy.shape[0]), int(plane_lazy.shape[1])
        if h_l * w_l <= 4096 * 4096:
            plane_val = plane_lazy.compute() if hasattr(plane_lazy, "compute") else plane_lazy
            arr2d = np.ascontiguousarray(np.asarray(plane_val, dtype=dtype))
            for y in range(0, h_l, tile_h):
                y_end = min(y + tile_h, h_l)
                for x in range(0, w_l, tile_w):
                    x_end = min(x + tile_w, w_l)
                    yield np.ascontiguousarray(arr2d[y:y_end, x:x_end])
            del plane_val, arr2d
        else:
            for y0 in range(0, h_l, band_rows):
                y1 = min(y0 + band_rows, h_l)
                band_lazy = plane_lazy[y0:y1, :]
                band_val = band_lazy.compute() if hasattr(band_lazy, "compute") else band_lazy
                band_arr = np.ascontiguousarray(np.asarray(band_val, dtype=dtype))
                bh = int(band_arr.shape[0])
                for y in range(0, bh, tile_h):
                    y_end = min(y + tile_h, bh)
                    for x in range(0, w_l, tile_w):
                        x_end = min(x + tile_w, w_l)
                        yield np.ascontiguousarray(band_arr[y:y_end, x:x_end])
                del band_val, band_arr


def write_standardized_image_tiff(
    source: Union[
        SampleImageSource,
        Path,
        str,
        Sequence[Union[Path, str]],
        np.ndarray,
        da.Array,
    ],
    out_path: Union[Path, str],
    selected_indices: Optional[Sequence[int]] = None,
    channel_names: Optional[Sequence[str]] = None,
) -> Path:
    """Stream *source* into a compressed ``(C, H, W)`` OME-TIFF without overwriting raw files."""
    target = Path(out_path)
    is_in_memory = isinstance(source, (np.ndarray, da.Array))
    if is_in_memory:
        protected_inputs: set[Path] = set()
        if source.ndim == 2:
            lazy_arr = da.asarray(source[np.newaxis, ...])
        elif source.ndim == 3:
            lazy_arr = da.asarray(source)
        else:
            raise ValueError(
                f"Expected 2-D (H, W) or 3-D (C, H, W) array, got shape {source.shape}."
            )
        total_ch = int(lazy_arr.shape[0])
        if total_ch <= 0:
            raise ValueError("Cannot write OME-TIFF from empty channel dimension.")
    else:
        protected_inputs = _collect_source_input_paths(source)
        if target.resolve() in protected_inputs:
            raw_stem = (
                source.sample_name
                if isinstance(source, SampleImageSource)
                else _strip_image_suffix(target.name)
            )
            base_stem = strip_subset_suffix(raw_stem) or raw_stem
            target = target.with_name(f"{base_stem}_subset_image.tiff")
            copy_idx = 2
            while target.resolve() in protected_inputs:
                target = target.with_name(f"{base_stem}_subset_{copy_idx}_image.tiff")
                copy_idx += 1

        lazy_arr, total_ch = load_multichannel_tiff(source)

    if selected_indices is None:
        indices = list(range(total_ch))
    else:
        indices = [int(i) for i in selected_indices]
        if not indices:
            raise ValueError("selected_indices must contain at least one channel index.")
        for ch_idx in indices:
            if ch_idx < 0 or ch_idx >= total_ch:
                raise IndexError(
                    f"Channel index {ch_idx} out of range for {total_ch} channels."
                )

    if is_in_memory:
        meta_probe: Dict[str, Any] = {
            "num_channels": total_ch,
            "channel_names": [],
            "pixel_size_um": None,
        }
    else:
        meta_probe = probe_panel_metadata(source)
    if channel_names is not None:
        provided = list(channel_names)
        if len(provided) == total_ch and len(indices) != total_ch:
            chosen_names = [provided[i] for i in indices]
        else:
            chosen_names = provided
        final_names = _align_channel_names(chosen_names, len(indices))
    else:
        probed_names = meta_probe.get("channel_names") or []
        if len(probed_names) == total_ch:
            final_names = deduplicate_marker_names([probed_names[i] for i in indices])
        else:
            final_names = [f"Ch_{i + 1}" for i in range(len(indices))]

    n_out = len(indices)
    height, width = int(lazy_arr.shape[1]), int(lazy_arr.shape[2])
    dtype = np.dtype(lazy_arr.dtype)
    use_tiled = height >= 256 and width >= 256
    sub_steps: List[int] = []
    if use_tiled and max(height, width) >= 1024:
        step = 2
        while len(sub_steps) < 7:
            sh = (height + step - 1) // step
            sw = (width + step - 1) // step
            if min(sh, sw) < 64:
                break
            sub_steps.append(step)
            if max(sh, sw) <= 256:
                break
            step *= 2

    estimated_bytes = n_out * height * width * dtype.itemsize
    if sub_steps:
        estimated_bytes = int(estimated_bytes * 1.4)
    use_bigtiff = estimated_bytes >= _BIGTIFF_THRESHOLD_BYTES

    ome_meta: Dict[str, Any] = {
        "axes": "CYX",
        "Channel": {"Name": final_names},
    }
    pixel_size_um = meta_probe.get("pixel_size_um")
    if pixel_size_um is not None and pixel_size_um > 0.0:
        ome_meta["PhysicalSizeX"] = float(pixel_size_um)
        ome_meta["PhysicalSizeXUnit"] = "µm"
        ome_meta["PhysicalSizeY"] = float(pixel_size_um)
        ome_meta["PhysicalSizeYUnit"] = "µm"

    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target.with_name(
        f".{target.name}.{os.getpid()}.{threading.get_ident()}.tmp"
    )

    def _iter_planes():
        for ch_idx in indices:
            plane = lazy_arr[ch_idx]
            if hasattr(plane, "compute"):
                plane = plane.compute()
            arr2d = np.ascontiguousarray(np.asarray(plane, dtype=dtype))
            yield arr2d
            del plane, arr2d

    try:
        with tifffile.TiffWriter(str(tmp_path), bigtiff=use_bigtiff, ome=True) as tif:
            if not use_tiled:
                tif.write(
                    _iter_planes(),
                    shape=(n_out, height, width),
                    dtype=dtype,
                    photometric="minisblack",
                    compression="zlib",
                    metadata=ome_meta,
                )
            else:
                write_kwargs: Dict[str, Any] = {
                    "shape": (n_out, height, width),
                    "dtype": dtype,
                    "photometric": "minisblack",
                    "compression": "zlib",
                    "tile": (256, 256),
                    "metadata": ome_meta,
                }
                if sub_steps:
                    write_kwargs["subifds"] = len(sub_steps)
                tif.write(
                    _iter_tiled_level_chunks(lazy_arr, indices, 1, dtype, 256, 256),
                    **write_kwargs,
                )
                for step in sub_steps:
                    sh = (height + step - 1) // step
                    sw = (width + step - 1) // step
                    tif.write(
                        _iter_tiled_level_chunks(lazy_arr, indices, step, dtype, 256, 256),
                        shape=(n_out, sh, sw),
                        dtype=dtype,
                        photometric="minisblack",
                        compression="zlib",
                        tile=(256, 256),
                        subfiletype=1,
                    )
        os.replace(tmp_path, target)
        _evict_probe_caches_for_path(target)
    except Exception:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
        raise

    return target


def load_zarr_multichannel(path: Path) -> Tuple[Any, int]:
    """Zarr / OME-Zarr loader placeholder raising ``NotImplementedError``."""
    raise NotImplementedError(
        "OME-Zarr loading is not yet implemented. "
        "Use load_multichannel_tiff() for standard TIFF files."
    )
