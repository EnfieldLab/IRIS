"""Artifact QC and tissue-compartment classification engine.

- Extracts multi-scale cross-channel QC features lazily from Dask/Zarr stacks
- Rasterizes region/exclusion annotations, filters masks, and persists QC models
"""
from __future__ import annotations

import json
import os
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import joblib
import numpy as np
from scipy.ndimage import (
    binary_dilation,
    distance_transform_edt,
    find_objects,
    gaussian_filter,
    gaussian_gradient_magnitude,
    gaussian_laplace,
)
from scipy.ndimage import label as ndimage_label
from scipy.spatial import cKDTree
from skimage.draw import polygon as draw_polygon
from skimage.draw import polygon_perimeter
from skimage.transform import resize as skimage_resize
from sklearn.ensemble import (
    ExtraTreesClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.model_selection import (
    GroupKFold,
    StratifiedGroupKFold,
    StratifiedKFold,
    cross_val_score,
)

from iris_common.logging import iris_log, log_warn

QC_CLASS_VALID = "Valid Tissue"
QC_CLASS_ARTIFACT = "Artifact/Fold/Bubble"
QC_CLASS_NECROSIS = "Necrosis"

QC_CLASSES: Tuple[str, ...] = (
    QC_CLASS_VALID,
    QC_CLASS_ARTIFACT,
    QC_CLASS_NECROSIS,
)
QC_EXCLUDED_CLASSES: Tuple[str, ...] = (
    QC_CLASS_ARTIFACT,
    QC_CLASS_NECROSIS,
)
QC_CLASS_IDS: Dict[str, int] = {
    QC_CLASS_VALID: 1,
    QC_CLASS_ARTIFACT: 2,
    QC_CLASS_NECROSIS: 3,
}
QC_ID_TO_CLASS: Dict[int, str] = {
    1: QC_CLASS_VALID,
    2: QC_CLASS_ARTIFACT,
    3: QC_CLASS_NECROSIS,
}
QC_CLASS_COLORS: Dict[str, str] = {
    QC_CLASS_VALID: "#34C759",
    QC_CLASS_ARTIFACT: "#FF3B30",
    QC_CLASS_NECROSIS: "#FF9F0A",
}
CUSTOM_COMPARTMENT_PALETTE: Tuple[str, ...] = (
    "#AF52DE",
    "#00E5FF",
    "#FFD60A",
    "#FF2D55",
    "#5E5CE6",
    "#64D2FF",
    "#30D158",
    "#AC8E68",
)
LEGACY_QC_CLASS_ALIASES: Dict[str, str] = {
    "Artifact / Fold": QC_CLASS_ARTIFACT,
    "Artifact / Fold / Bubble": QC_CLASS_ARTIFACT,
    "Bubble": QC_CLASS_ARTIFACT,
    "Bubble / Detachment": QC_CLASS_ARTIFACT,
    "Necrosis / Debris": QC_CLASS_NECROSIS,
}
_LEGACY_ALIASES_LOWER: Dict[str, str] = {
    k.lower(): v for k, v in LEGACY_QC_CLASS_ALIASES.items()
}
_BUILTIN_NAMES_LOWER: Dict[str, str] = {name.lower(): name for name in QC_CLASSES}

SUPPORTED_CLASSIFIERS: Tuple[str, ...] = (
    "Random Forest",
    "Extra Trees",
    "HistGradientBoosting",
)

_MULTISCALE_SIGMAS: Tuple[float, ...] = (0.7, 1.6, 3.5, 5.0)
_STRUCTURE_TENSOR_SIGMAS: Tuple[float, ...] = (1.0, 2.5)
_QC_TILE_SIZE_DS: int = 512
_QC_TILE_HALO_DS: int = 32
_NORM_MAX_SAMPLE_PX: int = 2_000_000


@dataclass
class RegionClassSpec:
    """Definition of one built-in or custom tissue/artifact region class."""

    class_id: int
    name: str
    color: str
    is_excluded: bool = False
    builtin: bool = False

    def __post_init__(self) -> None:
        self.class_id = int(self.class_id)
        self.name = str(self.name).strip()
        self.color = str(self.color or "").strip() or CUSTOM_COMPARTMENT_PALETTE[0]
        self.is_excluded = bool(self.is_excluded)
        self.builtin = bool(self.builtin)

    def to_dict(self) -> Dict[str, Any]:
        """Serialize class spec to a plain JSON-safe dictionary."""
        return {
            "class_id": int(self.class_id),
            "name": str(self.name),
            "color": str(self.color),
            "is_excluded": bool(self.is_excluded),
            "builtin": bool(self.builtin),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "RegionClassSpec":
        """Deserialize a ``RegionClassSpec`` from a dictionary."""
        raw_id = data.get("class_id", 0)
        try:
            cid = int(raw_id) if raw_id is not None else 0
        except (TypeError, ValueError):
            cid = 0
        is_excl = data.get("is_excluded", data.get("isExcluded", False))
        return cls(
            class_id=cid,
            name=str(data.get("name", "")),
            color=str(data.get("color") or CUSTOM_COMPARTMENT_PALETTE[0]),
            is_excluded=bool(is_excl),
            builtin=bool(data.get("builtin", False)),
        )


def default_region_classes() -> List[RegionClassSpec]:
    """Return the three built-in region class specifications."""
    return [
        RegionClassSpec(
            class_id=QC_CLASS_IDS[QC_CLASS_VALID],
            name=QC_CLASS_VALID,
            color=QC_CLASS_COLORS[QC_CLASS_VALID],
            is_excluded=False,
            builtin=True,
        ),
        RegionClassSpec(
            class_id=QC_CLASS_IDS[QC_CLASS_ARTIFACT],
            name=QC_CLASS_ARTIFACT,
            color=QC_CLASS_COLORS[QC_CLASS_ARTIFACT],
            is_excluded=True,
            builtin=True,
        ),
        RegionClassSpec(
            class_id=QC_CLASS_IDS[QC_CLASS_NECROSIS],
            name=QC_CLASS_NECROSIS,
            color=QC_CLASS_COLORS[QC_CLASS_NECROSIS],
            is_excluded=True,
            builtin=True,
        ),
    ]


def normalize_qc_class_name(
    name: Any,
    region_classes: Optional[Sequence[Union[RegionClassSpec, Dict[str, Any]]]] = None,
) -> str:
    """Normalize legacy aliases and match known region class names cleanly."""
    raw = str(name or "").strip()
    if not raw:
        return ""
    if raw in LEGACY_QC_CLASS_ALIASES:
        return LEGACY_QC_CLASS_ALIASES[raw]
    lower = raw.lower()
    if lower in _LEGACY_ALIASES_LOWER:
        return _LEGACY_ALIASES_LOWER[lower]
    if lower in _BUILTIN_NAMES_LOWER:
        return _BUILTIN_NAMES_LOWER[lower]

    if region_classes:
        parsed: List[RegionClassSpec] = []
        for entry in region_classes:
            if isinstance(entry, RegionClassSpec):
                parsed.append(entry)
            elif isinstance(entry, dict):
                parsed.append(RegionClassSpec.from_dict(entry))
        for spec in parsed:
            if spec.name == raw:
                return spec.name
        for spec in parsed:
            if spec.name.lower() == lower:
                return spec.name
    return raw


def _next_available_class_id(used_ids: set[int]) -> int:
    cid = 4
    while cid in used_ids:
        cid += 1
    return cid


def coerce_region_classes(
    region_classes: Optional[Sequence[Union[RegionClassSpec, Dict[str, Any]]]] = None,
) -> List[RegionClassSpec]:
    """Ensure the 3 built-in classes exist and assign unique IDs >= 4 to customs."""
    builtins = default_region_classes()
    builtin_by_name = {spec.name: spec for spec in builtins}
    if not region_classes:
        return builtins

    parsed: List[RegionClassSpec] = []
    for entry in region_classes:
        if isinstance(entry, RegionClassSpec):
            parsed.append(
                RegionClassSpec(
                    class_id=entry.class_id,
                    name=entry.name,
                    color=entry.color,
                    is_excluded=entry.is_excluded,
                    builtin=entry.builtin,
                )
            )
        elif isinstance(entry, dict):
            parsed.append(RegionClassSpec.from_dict(entry))

    custom_candidates: List[RegionClassSpec] = []
    seen_custom_lower: set[str] = set()
    builtin_color_set: set[str] = set()

    for spec in parsed:
        raw_name = spec.name.strip()
        if not raw_name:
            continue
        norm_name = normalize_qc_class_name(raw_name)
        if norm_name in builtin_by_name:
            # Prefer explicit canonical name color over legacy alias color if both exist.
            is_exact_builtin = raw_name.lower() == norm_name.lower()
            if spec.color and (is_exact_builtin or norm_name not in builtin_color_set):
                builtin_by_name[norm_name].color = spec.color
                if is_exact_builtin:
                    builtin_color_set.add(norm_name)
            continue

        key = norm_name.lower()
        if key in seen_custom_lower:
            continue
        seen_custom_lower.add(key)
        custom_candidates.append(
            RegionClassSpec(
                class_id=spec.class_id,
                name=norm_name,
                color=spec.color,
                is_excluded=spec.is_excluded,
                builtin=False,
            )
        )

    used_ids: set[int] = {spec.class_id for spec in builtins}
    # First pass: reserve valid non-colliding explicit class_ids >= 4.
    assigned_ids: List[Optional[int]] = [None] * len(custom_candidates)
    for idx, spec in enumerate(custom_candidates):
        if spec.class_id >= 4 and spec.class_id not in used_ids:
            assigned_ids[idx] = spec.class_id
            used_ids.add(spec.class_id)

    # Second pass: assign smallest unused ID >= 4 to any remaining custom classes.
    final_customs: List[RegionClassSpec] = []
    for idx, spec in enumerate(custom_candidates):
        cid = assigned_ids[idx]
        if cid is None:
            cid = _next_available_class_id(used_ids)
            used_ids.add(cid)
        palette_color = CUSTOM_COMPARTMENT_PALETTE[idx % len(CUSTOM_COMPARTMENT_PALETTE)]
        color = spec.color if spec.color.startswith("#") and len(spec.color) in (4, 7, 9) else palette_color
        final_customs.append(
            RegionClassSpec(
                class_id=cid,
                name=spec.name,
                color=color,
                is_excluded=spec.is_excluded,
                builtin=False,
            )
        )

    return builtins + final_customs


def _ensure_class_in_specs(
    specs: List[RegionClassSpec],
    raw_name: str,
    *,
    color: Optional[str] = None,
    is_excluded: bool = False,
) -> Tuple[List[RegionClassSpec], Optional[RegionClassSpec]]:
    """Normalize *raw_name* and append a custom ``RegionClassSpec`` if unknown."""
    cls_name = normalize_qc_class_name(raw_name, specs)
    if not cls_name:
        return specs, None
    for spec in specs:
        if spec.name == cls_name:
            return specs, spec
    used_ids = {s.class_id for s in specs}
    next_id = _next_available_class_id(used_ids)
    custom_count = sum(1 for s in specs if not s.builtin)
    chosen_color = (
        str(color).strip()
        if color and str(color).strip()
        else CUSTOM_COMPARTMENT_PALETTE[custom_count % len(CUSTOM_COMPARTMENT_PALETTE)]
    )
    new_spec = RegionClassSpec(
        class_id=next_id,
        name=cls_name,
        color=chosen_color,
        is_excluded=bool(is_excluded),
        builtin=False,
    )
    specs.append(new_spec)
    return specs, new_spec


@dataclass
class ArtifactAnnotation:
    """Single polygon QC or tissue region annotation on a sample image."""

    sample_name: str
    class_name: str
    polygon_yx: np.ndarray

    def __post_init__(self) -> None:
        self.sample_name = str(self.sample_name)
        self.class_name = str(self.class_name)
        self.polygon_yx = np.asarray(self.polygon_yx, dtype=np.float64)


@dataclass
class ArtifactClassifierModel:
    """Trained multi-scale pixel classifier for region and artifact QC."""

    estimator: Any
    classifier_type: str
    channel_indices: List[int]
    channel_names: List[str]
    downsample: int
    feature_names: List[str]
    classes_: np.ndarray
    validation_score: Optional[float] = None
    validation_metric: str = ""
    class_pixel_counts: Dict[str, int] = field(default_factory=dict)
    region_classes: List[Dict[str, Any]] = field(default_factory=list)
    channel_norm_limits: Dict[int, Tuple[float, float]] = field(default_factory=dict)
    channel_norm_limits_by_name: Dict[str, Tuple[float, float]] = field(default_factory=dict)
    channel_fg_medians: Dict[int, float] = field(default_factory=dict)
    channel_fg_medians_by_name: Dict[str, float] = field(default_factory=dict)
    tile_size: int = 32

    @property
    def classifier(self) -> Any:
        """Return the underlying fitted pixel classifier estimator."""
        return self.estimator


@dataclass
class ArtifactPredictionResult:
    """Predicted or rasterized region and artifact exclusion outputs at full resolution."""

    exclusion_mask: np.ndarray
    class_map: np.ndarray
    probability_map: np.ndarray
    excluded_fraction: float
    class_fractions: Dict[str, float] = field(default_factory=dict)
    annotated_mask: np.ndarray = field(
        default_factory=lambda: np.empty((0, 0), dtype=np.uint8)
    )
    annotated_fractions: Dict[str, float] = field(default_factory=dict)
    region_classes: List[Dict[str, Any]] = field(default_factory=list)


def _unpack_annotation(
    ann: Union[ArtifactAnnotation, Dict[str, Any]],
) -> Tuple[str, str, np.ndarray]:
    """Normalize an ArtifactAnnotation instance or dict into (sample, class, (N,2) poly)."""
    if isinstance(ann, dict):
        sample = str(ann.get("sample_name", ""))
        cls_name = str(ann.get("class_name") or ann.get("qc_class") or "")
        poly_raw = ann.get("polygon_yx")
    else:
        sample = str(getattr(ann, "sample_name", ""))
        cls_name = str(getattr(ann, "class_name", ""))
        poly_raw = getattr(ann, "polygon_yx", None)

    if poly_raw is None:
        return sample, cls_name, np.empty((0, 2), dtype=np.float64)
    arr = np.asarray(poly_raw, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] < 1 or arr.shape[1] < 2:
        return sample, cls_name, np.empty((0, 2), dtype=np.float64)
    return sample, cls_name, arr[:, -2:]


def _rasterize_polygon_onto_grid(
    grid: np.ndarray,
    poly_yx: np.ndarray,
    value: int,
    scale_div: float = 1.0,
) -> None:
    """Rasterize one (N, 2) polygon onto *grid* with thin-polygon perimeter fallback."""
    h, w = grid.shape[:2]
    if h <= 0 or w <= 0 or poly_yx.shape[0] == 0:
        return

    scaled = poly_yx / float(scale_div) if scale_div != 1.0 else poly_yx
    r_coords = scaled[:, 0]
    c_coords = scaled[:, 1]

    if scaled.shape[0] >= 3:
        rr, cc = draw_polygon(r_coords, c_coords, shape=(h, w))
        if rr.size > 0:
            grid[rr, cc] = value
        if rr.size < max(4, scaled.shape[0]):
            pr, pc = polygon_perimeter(
                np.round(r_coords).astype(int),
                np.round(c_coords).astype(int),
                shape=(h, w),
                clip=True,
            )
            if pr.size > 0:
                grid[pr, pc] = value
                return
            cy = int(np.round(float(np.mean(r_coords))))
            cx = int(np.round(float(np.mean(c_coords))))
            if 0 <= cy < h and 0 <= cx < w:
                grid[cy, cx] = value
        return

    # Degenerate 1- or 2-vertex fallback so sub-resolution marks remain visible
    for r_val, c_val in zip(r_coords, c_coords):
        ry = int(np.round(float(r_val)))
        rx = int(np.round(float(c_val)))
        if 0 <= ry < h and 0 <= rx < w:
            grid[ry, rx] = value


def _compute_class_fractions(
    class_map: np.ndarray,
    specs: Optional[Sequence[RegionClassSpec]] = None,
) -> Tuple[float, Dict[str, float]]:
    """Compute overall excluded fraction and per-excluded-class fractions."""
    resolved_specs = list(specs) if specs is not None else default_region_classes()
    excl_specs = [s for s in resolved_specs if s.is_excluded]
    total_px = int(class_map.size)
    if total_px <= 0:
        return 0.0, {s.name: 0.0 for s in excl_specs}
    excluded_fraction = float(np.count_nonzero(class_map > 0) / total_px)
    class_fractions = {
        s.name: float(np.count_nonzero(class_map == s.class_id) / total_px)
        for s in excl_specs
    }
    return excluded_fraction, class_fractions


def _compute_annotated_fractions(
    annotated_mask: np.ndarray,
    specs: Sequence[RegionClassSpec],
) -> Dict[str, float]:
    """Compute fraction of pixels assigned to each region class in *annotated_mask*."""
    total_px = int(annotated_mask.size)
    if total_px <= 0:
        return {s.name: 0.0 for s in specs}
    return {
        s.name: float(np.count_nonzero(annotated_mask == s.class_id) / total_px)
        for s in specs
    }


def _resolve_channel_indices(
    image: Any,
    channel_indices: Optional[Sequence[int]],
) -> Tuple[Tuple[int, int], List[int]]:
    """Validate *image* shape and resolve ordered unique channel indices."""
    shape = getattr(image, "shape", None)
    ndim = getattr(image, "ndim", None)
    if shape is None or ndim is None or int(ndim) not in (2, 3):
        raise ValueError(f"Expected 2D or 3D image (H, W) or (C, H, W), got shape {shape}.")

    full_hw = (int(shape[-2]), int(shape[-1]))
    if full_hw[0] <= 0 or full_hw[1] <= 0:
        raise ValueError(f"Image spatial dimensions must be positive, got {full_hw}.")

    if int(ndim) == 2:
        if channel_indices is None:
            return full_hw, [0]
        resolved = [0 for ch in channel_indices if int(ch) == 0]
        if not resolved:
            raise ValueError("No valid channels selected for 2D image.")
        return full_hw, [0]

    n_channels = int(shape[0])
    if channel_indices is None:
        return full_hw, list(range(n_channels))

    resolved: List[int] = []
    seen = set()
    for ch in channel_indices:
        ch_int = int(ch)
        if 0 <= ch_int < n_channels and ch_int not in seen:
            seen.add(ch_int)
            resolved.append(ch_int)
    if not resolved:
        raise ValueError(
            f"No valid channel indices found in {list(channel_indices)} for {n_channels} channels."
        )
    return full_hw, resolved


def _resolve_channel_names(
    resolved_channels: Sequence[int],
    channel_names: Optional[Sequence[str]],
) -> List[str]:
    """Resolve explicit marker names matching *resolved_channels*, or ``[]`` when omitted."""
    if not channel_names:
        return []
    names = [str(n).strip() for n in channel_names]
    if not any(names):
        return []
    if len(names) == len(resolved_channels):
        return [n if n else f"Ch {ch}" for n, ch in zip(names, resolved_channels)]
    max_idx = max(resolved_channels, default=-1)
    if max_idx < len(names):
        return [names[idx] if names[idx] else f"Ch {idx}" for idx in resolved_channels]
    return [
        names[pos] if (pos < len(names) and names[pos]) else f"Ch {ch_idx}"
        for pos, ch_idx in enumerate(resolved_channels)
    ]


def _match_target_channels_by_name(
    image: Any,
    required_names: Sequence[str],
    target_names: Sequence[str],
) -> Tuple[Tuple[int, int], List[int]]:
    """Resolve target channel indices in the exact order of *required_names*."""
    shape = getattr(image, "shape", None)
    ndim = getattr(image, "ndim", None)
    if shape is None or ndim is None or int(ndim) not in (2, 3):
        raise ValueError(f"Expected 2D or 3D image (H, W) or (C, H, W), got shape {shape}.")
    full_hw = (int(shape[-2]), int(shape[-1]))
    if full_hw[0] <= 0 or full_hw[1] <= 0:
        raise ValueError(f"Image spatial dimensions must be positive, got {full_hw}.")

    n_channels = 1 if int(ndim) == 2 else int(shape[0])
    avail = [str(c) for c in target_names[:n_channels]]
    exact_map: Dict[str, int] = {}
    lower_map: Dict[str, int] = {}
    for idx, raw_name in enumerate(avail):
        if raw_name not in exact_map:
            exact_map[raw_name] = idx
        stripped = raw_name.strip()
        if stripped and stripped not in exact_map:
            exact_map.setdefault(stripped, idx)
        low = stripped.lower()
        if low and low not in lower_map:
            lower_map[low] = idx

    matched: List[int] = []
    missing: List[str] = []
    for req in required_names:
        req_str = str(req)
        req_strip = req_str.strip()
        idx_hit = exact_map.get(req_str)
        if idx_hit is None and req_strip:
            idx_hit = exact_map.get(req_strip)
        if idx_hit is None and req_strip:
            idx_hit = lower_map.get(req_strip.lower())
        if idx_hit is None:
            missing.append(req_str)
        else:
            matched.append(int(idx_hit))

    if missing:
        raise ValueError(
            f"Target image is missing required classifier channel(s): {', '.join(missing)}."
        )
    return full_hw, matched


def _compute_fg_percentiles(
    vals: np.ndarray,
    p_low: float = 1.0,
    p_high: float = 99.5,
) -> Tuple[float, float]:
    """Compute [p_low, p_high] over finite nonzero foreground ``np.isfinite(arr) & (arr > 0)``."""
    arr = np.asarray(vals, dtype=np.float32)
    if arr.size == 0:
        return (0.0, 0.0)
    fg = arr[np.isfinite(arr) & (arr > 0)]
    if fg.size > 0:
        lo_v, hi_v = np.percentile(fg, [float(p_low), float(p_high)])
        lo = float(lo_v)
        hi = float(hi_v)
        if hi <= lo:
            hi = float(np.max(fg))
        return (lo, hi)
    fin = arr[np.isfinite(arr)]
    if fin.size == 0:
        return (0.0, 0.0)
    lo_v, hi_v = np.percentile(fin, [float(p_low), float(p_high)])
    lo = float(lo_v)
    hi = float(hi_v)
    if hi <= lo:
        hi = float(np.max(fin))
    return (lo, hi)


def _pool_channel_window_hybrid(
    plane: Any,
    full_hw: Tuple[int, int],
    ds: int,
    dy0: int,
    dy1: int,
    dx0: int,
    dx1: int,
) -> np.ndarray:
    """Block-reduce downsampled window ``[dy0:dy1, dx0:dx1]`` via ``0.5 * (mean + max)`` pooling."""
    h, w = full_hw
    ds_int = max(1, int(ds))
    win_h = max(0, int(dy1) - int(dy0))
    win_w = max(0, int(dx1) - int(dx0))
    out = np.empty((win_h, win_w), dtype=np.float32)
    if win_h == 0 or win_w == 0:
        return out

    ry0 = int(dy0) * ds_int
    ry1 = min(h, int(dy1) * ds_int)
    rx0 = int(dx0) * ds_int
    rx1 = min(w, int(dx1) * ds_int)

    if ds_int == 1:
        strip_h = max(1, min(512, max(1, win_h // 2))) if win_h > 1 else 1
        for y_off in range(0, win_h, strip_h):
            y0 = ry0 + y_off
            y1 = min(ry1, y0 + strip_h)
            chunk = plane[y0:y1, rx0:rx1]
            if hasattr(chunk, "compute"):
                chunk = chunk.compute()
            arr = np.asarray(chunk, dtype=np.float32)
            out[y_off : y_off + (y1 - y0), :] = np.nan_to_num(
                arr, nan=0.0, posinf=0.0, neginf=0.0
            )
        return out

    raw_h = ry1 - ry0
    raw_w = rx1 - rx0
    half_aligned = ((raw_h // 2) // ds_int) * ds_int
    strip_raw_h = max(ds_int, min(512, half_aligned)) if half_aligned >= ds_int else ds_int
    pad_w = (-raw_w) % ds_int

    for y0 in range(ry0, ry1, strip_raw_h):
        y1 = min(ry1, y0 + strip_raw_h)
        chunk = plane[y0:y1, rx0:rx1]
        if hasattr(chunk, "compute"):
            chunk = chunk.compute()
        arr = np.asarray(chunk, dtype=np.float32)
        arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
        sh = int(arr.shape[0])
        pad_h = (-sh) % ds_int
        if pad_h > 0 or pad_w > 0:
            arr = np.pad(arr, ((0, pad_h), (0, pad_w)), mode="edge")
        n_by = int(arr.shape[0]) // ds_int
        blocks = arr.reshape(n_by, ds_int, win_w, ds_int)
        blk_mean = np.mean(blocks, axis=(1, 3), dtype=np.float32)
        blk_max = np.max(blocks, axis=(1, 3))
        out_y0 = (y0 - ry0) // ds_int
        out[out_y0 : out_y0 + n_by, :] = np.float32(0.5) * (blk_mean + blk_max)

    return out


def _pool_channel_plane_hybrid(
    plane: Any,
    full_hw: Tuple[int, int],
    ds: int,
) -> np.ndarray:
    """Block-reduce one 2D channel plane via strip-streamed ``(mean + max) * 0.5`` pooling."""
    h, w = full_hw
    ds_int = max(1, int(ds))
    out_h = (h + ds_int - 1) // ds_int
    out_w = (w + ds_int - 1) // ds_int
    return _pool_channel_window_hybrid(plane, full_hw, ds_int, 0, out_h, 0, out_w)


def _sample_pooled_fg_for_norm(
    plane: Any,
    full_hw: Tuple[int, int],
    ds: int,
    *,
    max_pixels: int = _NORM_MAX_SAMPLE_PX,
) -> np.ndarray:
    """Sample up to *max_pixels* finite nonzero foreground pooled values without WSI OOM."""
    h, w = full_hw
    ds_int = max(1, int(ds))
    out_h = (h + ds_int - 1) // ds_int
    out_w = (w + ds_int - 1) // ds_int

    if out_h * out_w <= max_pixels:
        pooled = _pool_channel_plane_hybrid(plane, full_hw, ds_int)
        return pooled[np.isfinite(pooled) & (pooled > 0)]

    block_ds = 64
    n_by = (out_h + block_ds - 1) // block_ds
    n_bx = (out_w + block_ds - 1) // block_ds
    max_blocks = max(1, max_pixels // (block_ds * block_ds))
    stride_b = max(1, int(np.ceil(np.sqrt(float(n_by * n_bx) / float(max_blocks)))))

    fg_chunks: List[np.ndarray] = []
    collected = 0
    for by in range(0, n_by, stride_b):
        dy0 = by * block_ds
        dy1 = min(out_h, dy0 + block_ds)
        for bx in range(0, n_bx, stride_b):
            dx0 = bx * block_ds
            dx1 = min(out_w, dx0 + block_ds)
            blk = _pool_channel_window_hybrid(plane, full_hw, ds_int, dy0, dy1, dx0, dx1)
            fg = blk[np.isfinite(blk) & (blk > 0)]
            if fg.size > 0:
                fg_chunks.append(fg)
                collected += int(fg.size)

    if not fg_chunks:
        return np.empty(0, dtype=np.float32)
    concat = fg_chunks[0] if len(fg_chunks) == 1 else np.concatenate(fg_chunks)
    if concat.size > max_pixels:
        step = max(2, int(np.ceil(float(concat.size) / float(max_pixels))))
        concat = concat[::step]
    return concat


def _qc_feature_names_for_channels(resolved_channels: Sequence[int]) -> List[str]:
    """Return canonical ordered multi-scale feature names for *resolved_channels*."""
    names: List[str] = []
    for ch_idx in resolved_channels:
        names.append(f"ch{ch_idx}_norm")
        for sigma in _MULTISCALE_SIGMAS:
            names.extend(
                [
                    f"ch{ch_idx}_gauss_s{sigma}",
                    f"ch{ch_idx}_grad_s{sigma}",
                    f"ch{ch_idx}_log_s{sigma}",
                ]
            )
        for sigma in _STRUCTURE_TENSOR_SIGMAS:
            names.extend(
                [
                    f"ch{ch_idx}_st_lam1_s{sigma}",
                    f"ch{ch_idx}_st_lam2_s{sigma}",
                ]
            )
    if len(resolved_channels) >= 2:
        names.extend(["cross_mean", "cross_max", "cross_std", "pan_coactivation"])
    return names


def _fill_multiscale_features_for_crop(
    padded_planes: Sequence[np.ndarray],
    resolved_channels: Sequence[int],
    channel_norm_limits: Dict[int, Tuple[float, float]],
    iy0: int,
    iy1: int,
    ix0: int,
    ix1: int,
    *,
    slot_norm_limits: Optional[Sequence[Tuple[float, float]]] = None,
    slot_gains: Optional[Sequence[float]] = None,
) -> np.ndarray:
    """Compute multi-scale filter features on halo-padded planes and slice interior ``[iy0:iy1, ix0:ix1]``."""
    th = iy1 - iy0
    tw = ix1 - ix0
    n_ch = len(resolved_channels)
    n_feats = 17 * n_ch + (4 if n_ch >= 2 else 0)
    out_feats = np.empty((th, tw, n_feats), dtype=np.float32)
    norm_inners: List[np.ndarray] = []
    col = 0

    for slot_idx, (ch_idx, arr) in enumerate(zip(resolved_channels, padded_planes)):
        if slot_gains is not None and slot_gains[slot_idx] != 1.0:
            arr = arr * np.float32(slot_gains[slot_idx])
        if slot_norm_limits is not None:
            lo, hi = float(slot_norm_limits[slot_idx][0]), float(slot_norm_limits[slot_idx][1])
        else:
            limits = channel_norm_limits.get(ch_idx)
            if limits is not None:
                lo, hi = float(limits[0]), float(limits[1])
            else:
                lo, hi = _compute_fg_percentiles(arr, 1.0, 99.5)

        if hi > lo:
            norm = np.clip((arr - lo) / (hi - lo), 0.0, 1.0).astype(np.float32)
        else:
            norm = np.zeros_like(arr, dtype=np.float32)

        norm_in = norm[iy0:iy1, ix0:ix1]
        out_feats[:, :, col] = norm_in
        col += 1
        if n_ch >= 2:
            norm_inners.append(norm_in.copy())

        for sigma in _MULTISCALE_SIGMAS:
            out_feats[:, :, col] = gaussian_filter(norm, sigma=sigma)[iy0:iy1, ix0:ix1]
            out_feats[:, :, col + 1] = gaussian_gradient_magnitude(norm, sigma=sigma)[
                iy0:iy1, ix0:ix1
            ]
            out_feats[:, :, col + 2] = gaussian_laplace(norm, sigma=sigma)[iy0:iy1, ix0:ix1]
            col += 3

        for sigma in _STRUCTURE_TENSOR_SIGMAS:
            iy = gaussian_filter(norm, sigma=sigma, order=(1, 0)).astype(np.float32)
            ix = gaussian_filter(norm, sigma=sigma, order=(0, 1)).astype(np.float32)
            win = 2.0 * sigma
            j_yy = gaussian_filter(iy * iy, sigma=win)[iy0:iy1, ix0:ix1]
            j_xx = gaussian_filter(ix * ix, sigma=win)[iy0:iy1, ix0:ix1]
            j_yx = gaussian_filter(iy * ix, sigma=win)[iy0:iy1, ix0:ix1]
            trace = j_yy + j_xx
            diff = j_yy - j_xx
            disc = np.sqrt(np.maximum(diff * diff + 4.0 * j_yx * j_yx, 0.0))
            out_feats[:, :, col] = np.maximum(0.5 * (trace + disc), 0.0)
            out_feats[:, :, col + 1] = np.maximum(0.5 * (trace - disc), 0.0)
            col += 2

    if n_ch >= 2:
        stack = np.stack(norm_inners, axis=0)
        out_feats[:, :, col] = np.mean(stack, axis=0)
        out_feats[:, :, col + 1] = np.max(stack, axis=0)
        out_feats[:, :, col + 2] = np.std(stack, axis=0)
        out_feats[:, :, col + 3] = np.mean(stack > 0.65, axis=0)

    return out_feats


def _extract_image_window_qc_features(
    image: Any,
    resolved_channels: Sequence[int],
    full_hw: Tuple[int, int],
    ds_hw: Tuple[int, int],
    ds: int,
    ty0: int,
    tx0: int,
    ty1: int,
    tx1: int,
    channel_norm_limits: Dict[int, Tuple[float, float]],
    *,
    halo: int = _QC_TILE_HALO_DS,
    slot_norm_limits: Optional[Sequence[Tuple[float, float]]] = None,
    slot_gains: Optional[Sequence[float]] = None,
) -> np.ndarray:
    """Pool halo-padded window ``[ty0:ty1, tx0:tx1]`` lazily and compute multi-scale QC features."""
    ds_h, ds_w = ds_hw
    py0 = max(0, int(ty0) - int(halo))
    px0 = max(0, int(tx0) - int(halo))
    py1 = min(ds_h, int(ty1) + int(halo))
    px1 = min(ds_w, int(tx1) + int(halo))
    is_2d = int(image.ndim) == 2

    padded_planes = [
        _pool_channel_window_hybrid(
            image if is_2d else image[ch_idx], full_hw, ds, py0, py1, px0, px1
        )
        for ch_idx in resolved_channels
    ]
    iy0 = int(ty0) - py0
    iy1 = iy0 + (int(ty1) - int(ty0))
    ix0 = int(tx0) - px0
    ix1 = ix0 + (int(tx1) - int(tx0))
    return _fill_multiscale_features_for_crop(
        padded_planes,
        resolved_channels,
        channel_norm_limits,
        iy0,
        iy1,
        ix0,
        ix1,
        slot_norm_limits=slot_norm_limits,
        slot_gains=slot_gains,
    )


def _resolve_image_norm_limits(
    image: Any,
    resolved_channels: Sequence[int],
    full_hw: Tuple[int, int],
    ds: int,
    channel_norm_limits: Optional[Dict[int, Tuple[float, float]]],
) -> Dict[int, Tuple[float, float]]:
    """Resolve per-channel foreground [1.0, 99.5] normalization limits, filling missing keys."""
    resolved: Dict[int, Tuple[float, float]] = {}
    is_2d = int(image.ndim) == 2
    for ch_idx in resolved_channels:
        if channel_norm_limits and ch_idx in channel_norm_limits:
            lim = channel_norm_limits[ch_idx]
            resolved[ch_idx] = (float(lim[0]), float(lim[1]))
        else:
            plane_view = image if is_2d else image[ch_idx]
            fg = _sample_pooled_fg_for_norm(plane_view, full_hw, ds)
            resolved[ch_idx] = _compute_fg_percentiles(fg, 1.0, 99.5)
    return resolved


def _adaptive_tile_dims(n_features: int, base_tile: int = _QC_TILE_SIZE_DS) -> Tuple[int, int]:
    """Keep single-tile feature buffer strictly bounded so 40-channel WSIs stay < 500 MB."""
    tw = int(base_tile)
    max_tile_bytes = 256 * 1024 * 1024
    bytes_per_row = max(1, tw * max(1, int(n_features)) * 4)
    th = min(int(base_tile), max(64, max_tile_bytes // bytes_per_row))
    return (th, tw)


def _pool_image_channels(
    image: Any,
    channel_indices: Optional[Sequence[int]],
    downsample: int,
) -> Tuple[List[np.ndarray], Tuple[int, int], Tuple[int, int], List[int]]:
    """Pool selected image channels lazily into float32 ``ds_hw`` arrays."""
    ds = max(1, int(downsample))
    full_hw, resolved_channels = _resolve_channel_indices(image, channel_indices)
    is_2d = int(image.ndim) == 2

    pooled: List[np.ndarray] = []
    ds_hw: Optional[Tuple[int, int]] = None
    for ch_idx in resolved_channels:
        plane_view = image if is_2d else image[ch_idx]
        arr = _pool_channel_plane_hybrid(plane_view, full_hw, ds)
        if ds_hw is None:
            ds_hw = (int(arr.shape[0]), int(arr.shape[1]))
        pooled.append(arr)
    assert ds_hw is not None
    return pooled, full_hw, ds_hw, resolved_channels


def _build_features_from_pooled_planes(
    pooled_planes: List[np.ndarray],
    resolved_channels: List[int],
    channel_norm_limits: Optional[Dict[int, Tuple[float, float]]] = None,
) -> Tuple[np.ndarray, List[str]]:
    """Compute normalized multi-scale features from pre-pooled channel planes via halo tiles."""
    feature_names = _qc_feature_names_for_channels(resolved_channels)
    if not pooled_planes:
        return np.empty((0, 0, 0), dtype=np.float32), feature_names

    ds_h, ds_w = int(pooled_planes[0].shape[0]), int(pooled_planes[0].shape[1])
    eff_limits: Dict[int, Tuple[float, float]] = {}
    for ch_idx, arr in zip(resolved_channels, pooled_planes):
        if channel_norm_limits and ch_idx in channel_norm_limits:
            lim = channel_norm_limits[ch_idx]
            eff_limits[ch_idx] = (float(lim[0]), float(lim[1]))
        else:
            eff_limits[ch_idx] = _compute_fg_percentiles(arr, 1.0, 99.5)

    n_feats = len(feature_names)
    features_hwf = np.empty((ds_h, ds_w, n_feats), dtype=np.float32)
    step_h, step_w = _adaptive_tile_dims(n_feats, _QC_TILE_SIZE_DS)
    halo = _QC_TILE_HALO_DS

    for ty0 in range(0, ds_h, step_h):
        ty1 = min(ds_h, ty0 + step_h)
        py0 = max(0, ty0 - halo)
        py1 = min(ds_h, ty1 + halo)
        iy0 = ty0 - py0
        iy1 = iy0 + (ty1 - ty0)
        for tx0 in range(0, ds_w, step_w):
            tx1 = min(ds_w, tx0 + step_w)
            px0 = max(0, tx0 - halo)
            px1 = min(ds_w, tx1 + halo)
            ix0 = tx0 - px0
            ix1 = ix0 + (tx1 - tx0)
            padded = [p[py0:py1, px0:px1] for p in pooled_planes]
            features_hwf[ty0:ty1, tx0:tx1, :] = _fill_multiscale_features_for_crop(
                padded, resolved_channels, eff_limits, iy0, iy1, ix0, ix1
            )

    return features_hwf, feature_names


def extract_multiscale_qc_features(
    image: Any,
    channel_indices: Optional[Sequence[int]] = None,
    downsample: int = 4,
    *,
    channel_norm_limits: Optional[Dict[int, Tuple[float, float]]] = None,
) -> Tuple[np.ndarray, Tuple[int, int], Tuple[int, int], List[str], List[int]]:
    """Extract multi-scale spatial and cross-channel QC features via halo-padded tiles."""
    ds = max(1, int(downsample))
    full_hw, resolved_channels = _resolve_channel_indices(image, channel_indices)
    ds_hw = ((full_hw[0] + ds - 1) // ds, (full_hw[1] + ds - 1) // ds)
    eff_limits = _resolve_image_norm_limits(
        image, resolved_channels, full_hw, ds, channel_norm_limits
    )
    feature_names = _qc_feature_names_for_channels(resolved_channels)
    n_feats = len(feature_names)
    features_hwf = np.empty((ds_hw[0], ds_hw[1], n_feats), dtype=np.float32)
    step_h, step_w = _adaptive_tile_dims(n_feats, _QC_TILE_SIZE_DS)

    for ty0 in range(0, ds_hw[0], step_h):
        ty1 = min(ds_hw[0], ty0 + step_h)
        for tx0 in range(0, ds_hw[1], step_w):
            tx1 = min(ds_hw[1], tx0 + step_w)
            features_hwf[ty0:ty1, tx0:tx1, :] = _extract_image_window_qc_features(
                image,
                resolved_channels,
                full_hw,
                ds_hw,
                ds,
                ty0,
                tx0,
                ty1,
                tx1,
                eff_limits,
                halo=_QC_TILE_HALO_DS,
            )

    return features_hwf, full_hw, ds_hw, feature_names, resolved_channels


def _build_estimator(
    classifier_type: str,
    random_state: int,
    min_class_count: int,
    *,
    enable_oob: bool = True,
) -> Any:
    """Instantiate the requested scikit-learn pixel classifier."""
    if classifier_type == "Random Forest":
        return RandomForestClassifier(
            n_estimators=120,
            max_depth=14,
            min_samples_leaf=3,
            class_weight="balanced_subsample",
            oob_score=enable_oob,
            n_jobs=-1,
            random_state=random_state,
        )
    if classifier_type == "Extra Trees":
        return ExtraTreesClassifier(
            n_estimators=120,
            max_depth=14,
            min_samples_leaf=3,
            class_weight="balanced_subsample",
            bootstrap=True,
            oob_score=enable_oob,
            n_jobs=-1,
            random_state=random_state,
        )
    if classifier_type == "HistGradientBoosting":
        min_leaf = 10 if min_class_count >= 25 else max(1, min(3, min_class_count))
        return HistGradientBoostingClassifier(
            max_iter=150,
            max_depth=8,
            min_samples_leaf=min_leaf,
            class_weight="balanced",
            random_state=random_state,
        )
    raise ValueError(
        f"Unsupported classifier_type {classifier_type!r}; "
        f"expected one of {SUPPORTED_CLASSIFIERS}."
    )


def _apply_spatial_guard_to_splits(
    cv_splits: List[Tuple[np.ndarray, np.ndarray]],
    coords_train: Optional[np.ndarray],
    y_train: np.ndarray,
    guard_radius: float,
) -> List[Tuple[np.ndarray, np.ndarray]]:
    """Filter fold training indices within *guard_radius* of validation coordinates."""
    if coords_train is None or len(coords_train) != len(y_train) or guard_radius <= 0.0:
        return cv_splits

    guarded_splits: List[Tuple[np.ndarray, np.ndarray]] = []
    for tr_idx, val_idx in cv_splits:
        tr_arr = np.asarray(tr_idx, dtype=np.int64)
        val_arr = np.asarray(val_idx, dtype=np.int64)
        keep_mask = np.ones(tr_arr.size, dtype=bool)
        val_samples = coords_train[val_arr, 0]
        tr_samples = coords_train[tr_arr, 0]

        for sample_id in np.unique(val_samples):
            v_sel = val_arr[val_samples == sample_id]
            t_mask = tr_samples == sample_id
            if not np.any(t_mask) or v_sel.size == 0:
                continue
            val_pts = coords_train[v_sel, 1:3].astype(np.float64, copy=False)
            tr_pts = coords_train[tr_arr[t_mask], 1:3].astype(np.float64, copy=False)
            dists, _ = cKDTree(val_pts).query(tr_pts, k=1, distance_upper_bound=guard_radius)
            too_close = np.isfinite(dists)
            keep_mask[t_mask] = ~too_close

        filtered_tr = tr_arr[keep_mask]
        val_classes = np.unique(y_train[val_arr])
        if filtered_tr.size > 0 and np.all(np.isin(val_classes, np.unique(y_train[filtered_tr]))):
            guarded_splits.append((filtered_tr, val_arr))
        else:
            guarded_splits.append((tr_arr, val_arr))
    return guarded_splits


def _score_fitted_classifier(
    estimator: Any,
    classifier_type: str,
    X_train: np.ndarray,
    y_train: np.ndarray,
    random_state: int,
    groups_train: Optional[np.ndarray] = None,
    coords_train: Optional[np.ndarray] = None,
    tile_size: Optional[int] = None,
) -> Tuple[Optional[float], str]:
    """Compute spatially guarded grouped CV accuracy when possible, else OOB or stratified CV."""
    uniq_classes, counts = np.unique(y_train, return_counts=True)
    min_count = int(counts.min()) if counts.size > 0 else 0

    if groups_train is not None and len(groups_train) == len(y_train) and uniq_classes.size >= 2:
        min_polys_per_class = min(
            int(np.unique(groups_train[y_train == cls]).size) for cls in uniq_classes
        )
        if min_polys_per_class >= 2:
            n_splits = min(3, min_polys_per_class)
            cv_splits: Optional[List[Tuple[np.ndarray, np.ndarray]]] = None
            try:
                sgkf = StratifiedGroupKFold(
                    n_splits=n_splits, shuffle=True, random_state=random_state
                )
                candidate = list(sgkf.split(X_train, y_train, groups_train))
                if len(candidate) >= 2 and all(
                    np.unique(y_train[tr]).size == uniq_classes.size for tr, _ in candidate
                ):
                    cv_splits = candidate
            except Exception:
                cv_splits = None

            if cv_splits is None:
                gkf = GroupKFold(n_splits=n_splits)
                candidate = list(gkf.split(X_train, y_train, groups_train))
                if len(candidate) >= 2 and all(
                    np.unique(y_train[tr]).size == uniq_classes.size for tr, _ in candidate
                ):
                    cv_splits = candidate

            if cv_splits is not None:
                eff_tile = int(tile_size) if (tile_size is not None and int(tile_size) > 0) else 32
                cv_splits = _apply_spatial_guard_to_splits(
                    cv_splits, coords_train, y_train, guard_radius=2.0 * float(eff_tile)
                )
                cv_est = _build_estimator(
                    classifier_type, random_state, min_count, enable_oob=False
                )
                scores = cross_val_score(
                    cv_est, X_train, y_train, cv=cv_splits, scoring="accuracy"
                )
                return float(np.mean(scores)), f"{len(cv_splits)}-Fold Grouped CV Accuracy"

    if classifier_type in ("Random Forest", "Extra Trees"):
        oob = getattr(estimator, "oob_score_", None)
        if oob is not None and np.isfinite(oob):
            return float(oob), "OOB Accuracy"

    if min_count >= 2:
        n_splits = min(3, min_count)
        cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
        cv_est = _build_estimator(classifier_type, random_state, min_count, enable_oob=False)
        scores = cross_val_score(cv_est, X_train, y_train, cv=cv, scoring="accuracy")
        return float(np.mean(scores)), f"{n_splits}-Fold CV Accuracy"

    return float(estimator.score(X_train, y_train)), "Training Accuracy"


def train_artifact_classifier(
    sample_images: Dict[str, Any],
    annotations: Sequence[Union[ArtifactAnnotation, Dict[str, Any]]],
    *,
    classifier_type: str = "Random Forest",
    channel_indices: Optional[Sequence[int]] = None,
    channel_names: Optional[Sequence[str]] = None,
    downsample: int = 4,
    max_samples_per_class: int = 25000,
    random_state: int = 42,
    region_classes: Optional[Sequence[Union[RegionClassSpec, Dict[str, Any]]]] = None,
    tile_size: Optional[int] = None,
) -> ArtifactClassifierModel:
    """Train a multi-scale pixel classifier from region/artifact polygon annotations."""
    if classifier_type not in SUPPORTED_CLASSIFIERS:
        raise ValueError(
            f"Unsupported classifier_type {classifier_type!r}; "
            f"expected one of {SUPPORTED_CLASSIFIERS}."
        )
    if not sample_images:
        raise ValueError("At least one sample image is required to train the classifier.")

    specs = coerce_region_classes(region_classes)
    ds = max(1, int(downsample))
    grouped: Dict[str, List[Tuple[str, np.ndarray]]] = {}
    present_class_names: set[str] = set()

    for raw_ann in annotations:
        sample_name, raw_cls_name, poly = _unpack_annotation(raw_ann)
        if sample_name not in sample_images or poly.shape[0] == 0:
            continue
        specs, spec = _ensure_class_in_specs(specs, raw_cls_name, is_excluded=False)
        if spec is None:
            continue
        grouped.setdefault(sample_name, []).append((spec.name, poly))
        present_class_names.add(spec.name)

    if len(present_class_names) < 2:
        raise ValueError(
            "Training requires annotations for at least 2 distinct region classes "
            "on loaded sample images."
        )

    spec_by_name = {s.name: s for s in specs}
    id_to_spec = {s.class_id: s for s in specs}
    present_specs = [spec_by_name[n] for n in present_class_names if n in spec_by_name]
    if any(s.is_excluded for s in present_specs) and not any(
        not s.is_excluded for s in present_specs
    ):
        raise ValueError(
            "Training with excluded region classes requires at least one non-excluded "
            "tissue class (for example, 'Valid Tissue')."
        )

    sample_meta: Dict[str, Tuple[Tuple[int, int], Tuple[int, int]]] = {}
    resolved_channels: Optional[List[int]] = None
    for sample_name in grouped:
        img = sample_images[sample_name]
        full_hw_s, res_ch = _resolve_channel_indices(img, channel_indices)
        if resolved_channels is None:
            resolved_channels = list(res_ch)
        elif res_ch != resolved_channels:
            raise ValueError(
                f"Sample '{sample_name}' channel/feature count mismatch against cohort."
            )
        ds_hw_s = ((full_hw_s[0] + ds - 1) // ds, (full_hw_s[1] + ds - 1) // ds)
        sample_meta[sample_name] = (full_hw_s, ds_hw_s)

    assert resolved_channels is not None
    trained_norm_limits: Dict[int, Tuple[float, float]] = {}
    trained_fg_medians: Dict[int, float] = {}
    for ch_idx in resolved_channels:
        fg_parts: List[np.ndarray] = []
        for s in grouped:
            img_s = sample_images[s]
            full_hw_s, _ = sample_meta[s]
            plane_s = img_s if int(img_s.ndim) == 2 else img_s[ch_idx]
            fg_s = _sample_pooled_fg_for_norm(
                plane_s, full_hw_s, ds, max_pixels=_NORM_MAX_SAMPLE_PX
            )
            if fg_s.size > 0:
                fg_parts.append(fg_s)
        if fg_parts:
            fg_concat = fg_parts[0] if len(fg_parts) == 1 else np.concatenate(fg_parts)
            trained_norm_limits[ch_idx] = _compute_fg_percentiles(fg_concat, 1.0, 99.5)
            trained_fg_medians[ch_idx] = float(np.median(fg_concat))
        else:
            trained_norm_limits[ch_idx] = (0.0, 0.0)
            trained_fg_medians[ch_idx] = 0.0

    feature_names = _qc_feature_names_for_channels(resolved_channels)
    n_feats = len(feature_names)
    step_h, step_w = _adaptive_tile_dims(n_feats, _QC_TILE_SIZE_DS)

    X_parts: List[np.ndarray] = []
    y_parts: List[np.ndarray] = []
    g_parts: List[np.ndarray] = []
    c_parts: List[np.ndarray] = []
    poly_counter = 0

    for sample_idx, (sample_name, sample_anns) in enumerate(grouped.items()):
        img_s = sample_images[sample_name]
        full_hw_s, ds_hw = sample_meta[sample_name]
        ds_h, ds_w = ds_hw

        ann_records: List[Tuple[int, int, np.ndarray, Tuple[int, int, int, int]]] = []
        raw_boxes: List[List[int]] = []
        for cls_name, poly in sample_anns:
            poly_counter += 1
            scaled = (poly / float(ds)) if ds != 1 else poly.copy()
            by0 = max(0, min(ds_h, int(np.floor(np.min(scaled[:, 0]))) - 1))
            bx0 = max(0, min(ds_w, int(np.floor(np.min(scaled[:, 1]))) - 1))
            by1 = max(0, min(ds_h, int(np.ceil(np.max(scaled[:, 0]))) + 2))
            bx1 = max(0, min(ds_w, int(np.ceil(np.max(scaled[:, 1]))) + 2))
            if by1 <= by0 or bx1 <= bx0:
                continue
            ann_records.append((poly_counter, spec_by_name[cls_name].class_id, scaled, (by0, bx0, by1, bx1)))
            raw_boxes.append([by0, bx0, by1, bx1])

        merged_boxes: List[List[int]] = [list(b) for b in raw_boxes]
        merge_gap = 16
        changed = True
        while changed and len(merged_boxes) > 1:
            changed = False
            i = 0
            while i < len(merged_boxes):
                bi = merged_boxes[i]
                j = i + 1
                while j < len(merged_boxes):
                    bj = merged_boxes[j]
                    if (
                        bi[0] - merge_gap <= bj[2]
                        and bj[0] - merge_gap <= bi[2]
                        and bi[1] - merge_gap <= bj[3]
                        and bj[1] - merge_gap <= bi[3]
                    ):
                        bi[0] = min(bi[0], bj[0])
                        bi[1] = min(bi[1], bj[1])
                        bi[2] = max(bi[2], bj[2])
                        bi[3] = max(bi[3], bj[3])
                        merged_boxes.pop(j)
                        changed = True
                    else:
                        j += 1
                i += 1
        merged_boxes.sort(key=lambda b: (b[0], b[1]))

        for cy0, cx0, cy1, cx1 in merged_boxes:
            ch = cy1 - cy0
            cw = cx1 - cx0
            if ch <= 0 or cw <= 0:
                continue
            label_crop = np.zeros((ch, cw), dtype=np.uint8)
            poly_crop = np.zeros((ch, cw), dtype=np.int32)
            offset_yx = np.array([[float(cy0), float(cx0)]], dtype=np.float64)
            for pid, cid_val, scaled_poly, (by0, bx0, by1, bx1) in ann_records:
                if by0 >= cy1 or by1 <= cy0 or bx0 >= cx1 or bx1 <= cx0:
                    continue
                shifted_poly = scaled_poly - offset_yx
                _rasterize_polygon_onto_grid(label_crop, shifted_poly, cid_val, scale_div=1.0)
                _rasterize_polygon_onto_grid(poly_crop, shifted_poly, pid, scale_div=1.0)

            if not np.any(label_crop > 0):
                continue

            for ty0 in range(cy0, cy1, step_h):
                ty1 = min(cy1, ty0 + step_h)
                for tx0 in range(cx0, cx1, step_w):
                    tx1 = min(cx1, tx0 + step_w)
                    sub_lbl = label_crop[ty0 - cy0 : ty1 - cy0, tx0 - cx0 : tx1 - cx0]
                    fg_mask = sub_lbl > 0
                    if not np.any(fg_mask):
                        continue
                    sub_poly = poly_crop[ty0 - cy0 : ty1 - cy0, tx0 - cx0 : tx1 - cx0]
                    tile_feats = _extract_image_window_qc_features(
                        img_s,
                        resolved_channels,
                        full_hw_s,
                        ds_hw,
                        ds,
                        ty0,
                        tx0,
                        ty1,
                        tx1,
                        trained_norm_limits,
                        halo=_QC_TILE_HALO_DS,
                    )
                    fg_y, fg_x = np.nonzero(fg_mask)
                    X_parts.append(tile_feats[fg_mask])
                    y_parts.append(sub_lbl[fg_mask])
                    g_parts.append(sub_poly[fg_mask])
                    c_parts.append(
                        np.column_stack(
                            [
                                np.full(fg_y.size, sample_idx, dtype=np.float32),
                                (fg_y.astype(np.float32) + float(ty0)) * float(ds),
                                (fg_x.astype(np.float32) + float(tx0)) * float(ds),
                            ]
                        )
                    )

    if not X_parts:
        raise ValueError("No labeled pixels were produced after rasterizing annotations.")

    X_all = np.concatenate(X_parts, axis=0)
    y_all = np.concatenate(y_parts, axis=0)
    g_all = np.concatenate(g_parts, axis=0)
    c_all = np.concatenate(c_parts, axis=0)

    uniq_ids, raw_counts = np.unique(y_all, return_counts=True)
    if len(uniq_ids) < 2:
        raise ValueError(
            "Rasterized annotations must contain pixels from at least 2 distinct region classes."
        )
    raster_specs = [id_to_spec[int(cid)] for cid in uniq_ids if int(cid) in id_to_spec]
    if any(s.is_excluded for s in raster_specs) and not any(
        not s.is_excluded for s in raster_specs
    ):
        raise ValueError(
            "Training with excluded region classes requires rasterized pixels from at least "
            "one non-excluded tissue class (for example, 'Valid Tissue')."
        )

    class_pixel_counts: Dict[str, int] = {s.name: 0 for s in specs}
    for cid, cnt in zip(uniq_ids, raw_counts):
        spec = id_to_spec.get(int(cid))
        if spec is not None:
            class_pixel_counts[spec.name] = int(cnt)

    rng = np.random.default_rng(random_state)
    selected_indices: List[np.ndarray] = []
    cap = int(max_samples_per_class) if max_samples_per_class else 0
    for cid in uniq_ids:
        idx_c = np.flatnonzero(y_all == cid)
        if cap > 0 and idx_c.size > cap:
            idx_c = rng.choice(idx_c, size=cap, replace=False)
        selected_indices.append(idx_c)

    chosen = np.concatenate(selected_indices)
    chosen = rng.permutation(chosen)
    X_train = np.ascontiguousarray(X_all[chosen], dtype=np.float32)
    y_train = np.ascontiguousarray(y_all[chosen], dtype=np.uint8)
    groups_train = np.ascontiguousarray(g_all[chosen], dtype=np.int32)
    coords_train = np.ascontiguousarray(c_all[chosen], dtype=np.float32)

    _, train_counts = np.unique(y_train, return_counts=True)
    min_train_count = int(train_counts.min()) if train_counts.size > 0 else 1

    eff_tile = int(tile_size) if (tile_size is not None and int(tile_size) > 0) else max(8, 8 * ds)
    estimator = _build_estimator(classifier_type, random_state, min_train_count)
    estimator.fit(X_train, y_train)
    val_score, val_metric = _score_fitted_classifier(
        estimator,
        classifier_type,
        X_train,
        y_train,
        random_state,
        groups_train=groups_train,
        coords_train=coords_train,
        tile_size=eff_tile,
    )

    assert resolved_channels is not None and feature_names is not None
    resolved_names = _resolve_channel_names(resolved_channels, channel_names)
    serialized_specs = [s.to_dict() for s in specs]
    norm_limits_by_name = (
        {name: trained_norm_limits[ch] for ch, name in zip(resolved_channels, resolved_names)}
        if len(resolved_names) == len(resolved_channels)
        else {}
    )
    fg_medians_by_name = (
        {name: trained_fg_medians[ch] for ch, name in zip(resolved_channels, resolved_names)}
        if len(resolved_names) == len(resolved_channels)
        else {}
    )

    iris_log(
        "IRIS-Viewer",
        "Artifact QC",
        f"Trained {classifier_type} classifier on {len(y_train):,} pixels "
        f"({val_metric}={val_score:.3f})."
        if val_score is not None
        else f"Trained {classifier_type} classifier on {len(y_train):,} pixels.",
    )

    return ArtifactClassifierModel(
        estimator=estimator,
        classifier_type=classifier_type,
        channel_indices=resolved_channels,
        channel_names=resolved_names,
        downsample=ds,
        feature_names=feature_names,
        classes_=np.asarray(estimator.classes_, dtype=np.uint8),
        validation_score=val_score,
        validation_metric=val_metric,
        class_pixel_counts=class_pixel_counts,
        region_classes=serialized_specs,
        channel_norm_limits=trained_norm_limits,
        channel_norm_limits_by_name=norm_limits_by_name,
        channel_fg_medians=trained_fg_medians,
        channel_fg_medians_by_name=fg_medians_by_name,
        tile_size=eff_tile,
    )


def _resolve_prediction_specs(
    model: ArtifactClassifierModel,
    region_classes: Optional[Sequence[Union[RegionClassSpec, Dict[str, Any]]]],
) -> List[RegionClassSpec]:
    """Merge caller-supplied *region_classes* with any classes stored on *model*."""
    model_raw = getattr(model, "region_classes", None) or []
    if region_classes is None:
        return coerce_region_classes(model_raw or None)

    specs = coerce_region_classes(region_classes)
    if not model_raw:
        return specs

    model_specs = coerce_region_classes(model_raw)
    known_ids = {s.class_id for s in specs}
    known_names = {s.name.lower() for s in specs}
    trained_ids = {int(c) for c in getattr(model, "classes_", [])}

    merged = list(specs)
    for ms in model_specs:
        if ms.class_id in trained_ids and ms.class_id not in known_ids and ms.name.lower() not in known_names:
            merged.append(ms)
            known_ids.add(ms.class_id)
            known_names.add(ms.name.lower())
    return coerce_region_classes(merged)


def _is_background_or_glass_class(name: str) -> bool:
    """Return True when *name* denotes slide background or empty glass."""
    low = str(name or "").strip().lower()
    return low == "bg" or "background" in low or "glass" in low


def _fill_bounded_interior_holes(
    class_map_ds: np.ndarray,
    annotated_mask_ds: np.ndarray,
    *,
    eff_min_area: int,
    specs: Sequence[RegionClassSpec],
) -> None:
    """Fill bounded non-border interior holes not enclosed predominantly by background/glass."""
    fg = class_map_ds > 0
    if not np.any(fg):
        return
    hole_labels, n_zero = ndimage_label(~fg)
    if n_zero <= 0:
        return

    ds_h, ds_w = class_map_ds.shape
    border_ids: set[int] = set(np.unique(hole_labels[0, :]).tolist())
    border_ids.update(np.unique(hole_labels[-1, :]).tolist())
    border_ids.update(np.unique(hole_labels[:, 0]).tolist())
    border_ids.update(np.unique(hole_labels[:, -1]).tolist())
    border_ids.discard(0)

    max_hole_area_px = max(16 * max(0, int(eff_min_area)), 16_384)
    comp_areas = np.bincount(hole_labels.ravel())
    bg_glass_ids = {
        int(s.class_id)
        for s in specs
        if s.is_excluded and _is_background_or_glass_class(s.name)
    }
    bg_glass_list = sorted(bg_glass_ids)
    slices = find_objects(hole_labels) if bg_glass_list else []

    fill_hids: List[int] = []
    for hid in range(1, n_zero + 1):
        if hid in border_ids:
            continue
        area = int(comp_areas[hid])
        if area <= 0 or area > max_hole_area_px:
            continue
        if bg_glass_list and (hid - 1) < len(slices) and slices[hid - 1] is not None:
            sy, sx = slices[hid - 1]
            y0 = max(0, sy.start - 1)
            y1 = min(ds_h, sy.stop + 1)
            x0 = max(0, sx.start - 1)
            x1 = min(ds_w, sx.stop + 1)
            sub_hole = hole_labels[y0:y1, x0:x1] == hid
            ring = binary_dilation(sub_hole) & (~sub_hole)
            ring_vals = class_map_ds[y0:y1, x0:x1][ring]
            ring_nz = ring_vals[ring_vals > 0]
            if ring_nz.size > 0:
                bg_cnt = int(np.count_nonzero(np.isin(ring_nz, bg_glass_list)))
                modal_cid = int(np.bincount(ring_nz).argmax())
                if bg_cnt * 2 >= int(ring_nz.size) or modal_cid in bg_glass_ids:
                    continue
        fill_hids.append(hid)

    if not fill_hids:
        return
    holes = np.isin(hole_labels, fill_hids)
    if np.any(holes):
        _, (nearest_y, nearest_x) = distance_transform_edt(~fg, return_indices=True)
        class_map_ds[holes] = class_map_ds[nearest_y[holes], nearest_x[holes]]
        annotated_mask_ds[holes] = class_map_ds[holes]


def _lookup_by_name_ci(mapping: Dict[str, Any], name: str) -> Any:
    """Look up *name* in *mapping* by exact match first, then stripped case-insensitive match."""
    if not mapping:
        return None
    if name in mapping:
        return mapping[name]
    target = name.strip().lower()
    for k, v in mapping.items():
        if str(k).strip().lower() == target:
            return v
    return None


def predict_artifact_regions(
    image: Any,
    model: ArtifactClassifierModel,
    *,
    prob_threshold: float = 0.55,
    min_area_px: int = 250,
    fill_holes: bool = True,
    region_classes: Optional[Sequence[Union[RegionClassSpec, Dict[str, Any]]]] = None,
    channel_names: Optional[Sequence[str]] = None,
) -> ArtifactPredictionResult:
    """Predict annotated region mask, exclusion class map, and exclusion probability map."""
    ds = max(1, int(model.downsample))
    model_names = [
        str(n) for n in (getattr(model, "channel_names", None) or []) if str(n).strip()
    ]
    raw_target_names = [str(n) for n in channel_names] if channel_names is not None else []
    has_target_names = any(s.strip() for s in raw_target_names)

    if model_names and has_target_names:
        full_hw, resolved_channels = _match_target_channels_by_name(
            image, model_names, raw_target_names
        )
        matched_by_name = True
    else:
        full_hw, resolved_channels = _resolve_channel_indices(image, model.channel_indices)
        matched_by_name = False

    ds_hw = ((full_hw[0] + ds - 1) // ds, (full_hw[1] + ds - 1) // ds)
    n_ch = len(resolved_channels)
    n_feats = 17 * n_ch + (4 if n_ch >= 2 else 0)

    expected_f = int(getattr(model.estimator, "n_features_in_", len(model.feature_names)))
    if n_feats != expected_f:
        raise ValueError(
            f"Feature count mismatch: extracted {n_feats} features, "
            f"model expects {expected_f}."
        )

    raw_lims_idx = getattr(model, "channel_norm_limits", None) or {}
    raw_lims_name = getattr(model, "channel_norm_limits_by_name", None) or {}
    raw_meds_idx = getattr(model, "channel_fg_medians", None) or {}
    raw_meds_name = getattr(model, "channel_fg_medians_by_name", None) or {}
    model_ch_indices = list(getattr(model, "channel_indices", None) or [])

    is_2d = int(image.ndim) == 2
    slot_norm_limits: List[Tuple[float, float]] = []
    slot_gains: List[float] = []
    for slot_idx, target_ch in enumerate(resolved_channels):
        train_lim: Optional[Tuple[float, float]] = None
        train_fg_med = 0.0
        if matched_by_name and slot_idx < len(model_names):
            req_name = model_names[slot_idx]
            hit_lim = _lookup_by_name_ci(raw_lims_name, req_name)
            if hit_lim is not None:
                train_lim = (float(hit_lim[0]), float(hit_lim[1]))
            elif slot_idx < len(model_ch_indices) and int(model_ch_indices[slot_idx]) in raw_lims_idx:
                lim_i = raw_lims_idx[int(model_ch_indices[slot_idx])]
                train_lim = (float(lim_i[0]), float(lim_i[1]))

            hit_med = _lookup_by_name_ci(raw_meds_name, req_name)
            if hit_med is not None:
                train_fg_med = float(hit_med)
            elif slot_idx < len(model_ch_indices) and int(model_ch_indices[slot_idx]) in raw_meds_idx:
                train_fg_med = float(raw_meds_idx[int(model_ch_indices[slot_idx])])
        else:
            if int(target_ch) in raw_lims_idx:
                lim_i = raw_lims_idx[int(target_ch)]
                train_lim = (float(lim_i[0]), float(lim_i[1]))
            elif slot_idx < len(model_names):
                hit_lim = _lookup_by_name_ci(raw_lims_name, model_names[slot_idx])
                if hit_lim is not None:
                    train_lim = (float(hit_lim[0]), float(hit_lim[1]))

            if int(target_ch) in raw_meds_idx:
                train_fg_med = float(raw_meds_idx[int(target_ch)])
            elif slot_idx < len(model_names):
                hit_med = _lookup_by_name_ci(raw_meds_name, model_names[slot_idx])
                if hit_med is not None:
                    train_fg_med = float(hit_med)

        plane_view = image if is_2d else image[target_ch]
        need_fg_sample = train_lim is None or train_fg_med > 1e-6
        fg_sample = (
            _sample_pooled_fg_for_norm(plane_view, full_hw, ds)
            if need_fg_sample
            else np.empty(0, dtype=np.float32)
        )
        if train_lim is None:
            train_lim = _compute_fg_percentiles(fg_sample, 1.0, 99.5)

        target_fg_med = float(np.median(fg_sample)) if fg_sample.size > 0 else 0.0
        if train_fg_med > 1e-6 and target_fg_med > 1e-6:
            if abs(train_fg_med - target_fg_med) <= 1e-12:
                gain = 1.0
            else:
                gain = float(np.clip(train_fg_med / target_fg_med, 1e-4, 1e4))
        else:
            gain = 1.0

        slot_norm_limits.append(train_lim)
        slot_gains.append(gain)

    specs = _resolve_prediction_specs(model, region_classes)
    excluded_ids = {s.class_id for s in specs if s.is_excluded}

    classes = np.asarray(getattr(model.estimator, "classes_", model.classes_), dtype=np.int64)
    n_classes = int(classes.size)
    probs_smooth = np.empty((ds_hw[0], ds_hw[1], n_classes), dtype=np.float32)
    step_h, step_w = _adaptive_tile_dims(n_feats, _QC_TILE_SIZE_DS)
    empty_norm_dict: Dict[int, Tuple[float, float]] = {}

    for ty0 in range(0, ds_hw[0], step_h):
        ty1 = min(ds_hw[0], ty0 + step_h)
        for tx0 in range(0, ds_hw[1], step_w):
            tx1 = min(ds_hw[1], tx0 + step_w)
            tile_feats = _extract_image_window_qc_features(
                image,
                resolved_channels,
                full_hw,
                ds_hw,
                ds,
                ty0,
                tx0,
                ty1,
                tx1,
                empty_norm_dict,
                halo=_QC_TILE_HALO_DS,
                slot_norm_limits=slot_norm_limits,
                slot_gains=slot_gains,
            )
            flat_tile = tile_feats.reshape(-1, n_feats)
            tile_probs = np.asarray(model.estimator.predict_proba(flat_tile), dtype=np.float32)
            probs_smooth[ty0:ty1, tx0:tx1, :] = tile_probs.reshape(
                ty1 - ty0, tx1 - tx0, n_classes
            )
            del tile_feats, flat_tile, tile_probs

    for k in range(n_classes):
        probs_smooth[:, :, k] = gaussian_filter(probs_smooth[:, :, k], sigma=1.0).astype(
            np.float32, copy=False
        )
    excl_cols = [idx for idx, cid in enumerate(classes) if int(cid) in excluded_ids]
    non_excl_cols = [idx for idx, cid in enumerate(classes) if int(cid) not in excluded_ids]

    if excl_cols:
        exclude_prob_ds = np.clip(np.sum(probs_smooth[:, :, excl_cols], axis=-1), 0.0, 1.0)
    else:
        exclude_prob_ds = np.zeros(ds_hw, dtype=np.float32)

    non_excl_mask_ds = np.zeros(ds_hw, dtype=np.uint8)
    if non_excl_cols:
        non_excl_probs = probs_smooth[:, :, non_excl_cols]
        best_non_idx = np.argmax(non_excl_probs, axis=-1)
        non_excl_cids = np.array([int(classes[c]) for c in non_excl_cols], dtype=np.uint8)
        non_excl_mask_ds = non_excl_cids[best_non_idx]

    class_map_ds = np.zeros(ds_hw, dtype=np.uint8)
    thresh = float(np.clip(prob_threshold, 0.0, 1.0))
    if excl_cols:
        excl_probs = probs_smooth[:, :, excl_cols]
        best_sub_idx = np.argmax(excl_probs, axis=-1)
        excl_cids = np.array([int(classes[c]) for c in excl_cols], dtype=np.uint8)
        best_cid_ds = excl_cids[best_sub_idx]
        is_excl_ds = exclude_prob_ds >= thresh
        class_map_ds[is_excl_ds] = best_cid_ds[is_excl_ds]
        annotated_mask_ds = np.where(is_excl_ds, class_map_ds, non_excl_mask_ds).astype(np.uint8)
    else:
        best_all_idx = np.argmax(probs_smooth, axis=-1)
        annotated_mask_ds = classes[best_all_idx].astype(np.uint8)

    min_area = max(0, int(min_area_px))
    eff_min_area = (
        max(1, int(round(float(min_area) / float(ds * ds)))) if min_area > 0 else 0
    )
    if fill_holes and np.any(class_map_ds > 0):
        _fill_bounded_interior_holes(
            class_map_ds,
            annotated_mask_ds,
            eff_min_area=eff_min_area,
            specs=specs,
        )

    if ds_hw == full_hw:
        prob_full = np.clip(exclude_prob_ds, 0.0, 1.0).astype(np.float32, copy=True)
        class_map = class_map_ds.copy()
        annotated_mask = annotated_mask_ds.copy()
        non_excl_mask_full = non_excl_mask_ds.copy()
    else:
        prob_full = skimage_resize(
            exclude_prob_ds,
            full_hw,
            order=1,
            mode="edge",
            preserve_range=True,
            anti_aliasing=False,
        )
        prob_full = np.clip(prob_full, 0.0, 1.0).astype(np.float32)
        yi = np.clip(
            np.floor(
                (np.arange(full_hw[0], dtype=np.float64) + 0.5)
                * float(ds_hw[0])
                / float(full_hw[0])
            ).astype(np.intp),
            0,
            ds_hw[0] - 1,
        )
        xi = np.clip(
            np.floor(
                (np.arange(full_hw[1], dtype=np.float64) + 0.5)
                * float(ds_hw[1])
                / float(full_hw[1])
            ).astype(np.intp),
            0,
            ds_hw[1] - 1,
        )
        class_map = class_map_ds[yi[:, None], xi[None, :]]
        annotated_mask = annotated_mask_ds[yi[:, None], xi[None, :]]
        non_excl_mask_full = non_excl_mask_ds[yi[:, None], xi[None, :]]

    if min_area > 0 and np.any(class_map > 0):
        labeled, n_comp = ndimage_label(class_map > 0)
        if n_comp > 0:
            comp_sizes = np.bincount(labeled.ravel())
            keep_comp = comp_sizes >= min_area
            keep_comp[0] = False
            kept_fg = keep_comp[labeled]
            removed_fg = (class_map > 0) & (~kept_fg)
            class_map = np.where(kept_fg, class_map, np.uint8(0))
            if np.any(removed_fg):
                annotated_mask = np.where(removed_fg, non_excl_mask_full, annotated_mask)

    exclusion_mask = (class_map > 0).astype(bool)
    excluded_fraction, class_fractions = _compute_class_fractions(class_map, specs)
    annotated_fractions = _compute_annotated_fractions(annotated_mask, specs)
    return ArtifactPredictionResult(
        exclusion_mask=exclusion_mask,
        class_map=class_map,
        probability_map=prob_full,
        excluded_fraction=excluded_fraction,
        class_fractions=class_fractions,
        annotated_mask=annotated_mask,
        annotated_fractions=annotated_fractions,
        region_classes=[s.to_dict() for s in specs],
    )


def rasterize_manual_exclusion_annotations(
    annotations: Sequence[Union[ArtifactAnnotation, Dict[str, Any]]],
    image_hw: Tuple[int, int],
    *,
    sample_name: Optional[str] = None,
    region_classes: Optional[Sequence[Union[RegionClassSpec, Dict[str, Any]]]] = None,
) -> ArtifactPredictionResult:
    """Rasterize region and exclusion polygons into ``annotated_mask``, ``class_map``, and ``exclusion_mask``."""
    h, w = int(image_hw[0]), int(image_hw[1])
    if h <= 0 or w <= 0:
        raise ValueError(f"Expected positive image dimensions, got {(h, w)}.")

    specs = coerce_region_classes(region_classes)
    annotated_mask = np.zeros((h, w), dtype=np.uint8)
    class_map = np.zeros((h, w), dtype=np.uint8)

    for raw_ann in annotations:
        ann_sample, raw_cls_name, poly = _unpack_annotation(raw_ann)
        if sample_name is not None and ann_sample != str(sample_name):
            continue
        if poly.shape[0] == 0:
            continue
        specs, spec = _ensure_class_in_specs(specs, raw_cls_name, is_excluded=False)
        if spec is None:
            continue
        _rasterize_polygon_onto_grid(annotated_mask, poly, spec.class_id, scale_div=1.0)
        excl_val = spec.class_id if spec.is_excluded else 0
        _rasterize_polygon_onto_grid(class_map, poly, excl_val, scale_div=1.0)

    exclusion_mask = (class_map > 0).astype(bool)
    probability_map = exclusion_mask.astype(np.float32)
    excluded_fraction, class_fractions = _compute_class_fractions(class_map, specs)
    annotated_fractions = _compute_annotated_fractions(annotated_mask, specs)
    return ArtifactPredictionResult(
        exclusion_mask=exclusion_mask,
        class_map=class_map,
        probability_map=probability_map,
        excluded_fraction=excluded_fraction,
        class_fractions=class_fractions,
        annotated_mask=annotated_mask,
        annotated_fractions=annotated_fractions,
        region_classes=[s.to_dict() for s in specs],
    )


def _compute_drop_ids_for_mask(
    mask: np.ndarray,
    excl: np.ndarray,
    max_overlap_fraction: float,
) -> set[int]:
    """Return instance IDs whose overlap fraction against *excl* meets/exceeds *max_overlap_fraction*."""
    pos = mask > 0
    if not np.any(pos):
        return set()
    lbl_nz = np.asarray(mask[pos], dtype=np.int64)
    excl_hits = np.asarray(excl[pos], dtype=bool)
    if not np.any(excl_hits):
        return set()

    thresh = float(max_overlap_fraction)
    uniq_ids, inv = np.unique(lbl_nz, return_inverse=True)
    n_uniq = int(uniq_ids.size)
    areas = np.bincount(inv, minlength=n_uniq).astype(np.float64)
    overlap_counts = np.bincount(inv[excl_hits], minlength=n_uniq).astype(np.float64)
    fracs = overlap_counts / np.maximum(areas, 1.0)
    dropped = (overlap_counts > 0.0) & (fracs >= thresh)
    return {int(cid) for cid in uniq_ids[dropped].tolist()}


def _filter_single_label_mask(
    mask: np.ndarray,
    excl: np.ndarray,
    max_overlap_fraction: float,
) -> np.ndarray:
    """Zero out cells overlapping *excl* by >= *max_overlap_fraction* and mask *excl* pixels."""
    arr = np.asarray(mask)
    if arr.shape != excl.shape:
        raise ValueError(
            f"Mask shape {arr.shape} does not match exclusion_mask shape {excl.shape}."
        )
    if arr.size == 0:
        return np.zeros(arr.shape, dtype=np.uint32)

    pos = arr > 0
    if not np.any(pos):
        return np.zeros(arr.shape, dtype=np.uint32)

    lbl_nz = np.asarray(arr[pos], dtype=np.int64)
    excl_hits = np.asarray(excl[pos], dtype=bool)
    thresh = float(max_overlap_fraction)

    uniq_ids, inv = np.unique(lbl_nz, return_inverse=True)
    n_uniq = len(uniq_ids)
    areas = np.bincount(inv, minlength=n_uniq).astype(np.float64)
    overlap_counts = np.bincount(inv[excl_hits], minlength=n_uniq).astype(np.float64)
    fracs = overlap_counts / np.maximum(areas, 1.0)
    keep_uniq = (overlap_counts == 0.0) | (fracs < thresh)
    keep_px = keep_uniq[inv] & (~excl_hits)

    out = np.zeros(arr.shape, dtype=np.uint32)
    out[pos] = np.where(keep_px, lbl_nz, 0).astype(np.uint32)
    return out


def filter_masks_by_exclusion(
    nuclear: Optional[np.ndarray],
    cytoplasm: Optional[np.ndarray],
    exclusion_mask: Optional[np.ndarray],
    *,
    max_overlap_fraction: float = 0.25,
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    """Remove cells whose whole-cell mask overlaps *exclusion_mask* by >= 25% and pair 1..N."""
    if nuclear is None and cytoplasm is None:
        return None, None
    if exclusion_mask is None:
        return nuclear, cytoplasm

    excl = np.asarray(exclusion_mask) > 0
    if excl.ndim != 2:
        raise ValueError(f"Expected 2D exclusion_mask, got shape {excl.shape}.")
    if not np.any(excl):
        return nuclear, cytoplasm

    from iris_viewer.engine.curation import _ensure_paired_masks

    if nuclear is not None:
        nuc_arr = np.asarray(nuclear)
        if nuc_arr.shape != excl.shape:
            raise ValueError(
                f"Mask shape {nuc_arr.shape} does not match exclusion_mask shape {excl.shape}."
            )
        cyto_arr = np.asarray(cytoplasm) if cytoplasm is not None else None
        if cyto_arr is not None:
            if cyto_arr.shape != excl.shape:
                raise ValueError(
                    f"Cytoplasm mask shape {cyto_arr.shape} does not match exclusion_mask "
                    f"shape {excl.shape}."
                )
            whole_arr = np.where(cyto_arr > 0, cyto_arr, nuc_arr)
            drop_ids = _compute_drop_ids_for_mask(whole_arr, excl, max_overlap_fraction)
            filtered_nuc = nuc_arr.copy()
            filtered_cyto = cyto_arr.copy()
            if drop_ids:
                drop_arr = np.asarray(sorted(drop_ids), dtype=np.int64)
                filtered_nuc[np.isin(filtered_nuc, drop_arr)] = 0
                filtered_cyto[np.isin(filtered_cyto, drop_arr)] = 0
            filtered_nuc[excl] = 0
            filtered_cyto[excl] = 0
        else:
            filtered_nuc = _filter_single_label_mask(nuc_arr, excl, max_overlap_fraction)
            filtered_cyto = None
        return _ensure_paired_masks(filtered_nuc, filtered_cyto)

    assert cytoplasm is not None
    filtered_cyto = _filter_single_label_mask(cytoplasm, excl, max_overlap_fraction)
    relabeled_cyto, _ = _ensure_paired_masks(filtered_cyto, None)
    return None, relabeled_cyto


_NPZ_CLASSIFIER_FORMAT = "iris_qc_classifier_v2"


class _PortableForestEstimator:
    """Pickle-free vectorized NumPy decision-forest classifier reconstructed from `.npz` arrays."""

    def __init__(
        self,
        *,
        tree_offsets: np.ndarray,
        children_left: np.ndarray,
        children_right: np.ndarray,
        feature: np.ndarray,
        threshold: np.ndarray,
        value: np.ndarray,
        classes: np.ndarray,
        n_features_in: int,
    ) -> None:
        self.tree_offsets = np.asarray(tree_offsets, dtype=np.int32)
        self.raw_children_left = np.asarray(children_left, dtype=np.int32)
        self.raw_children_right = np.asarray(children_right, dtype=np.int32)
        self.raw_feature = np.asarray(feature, dtype=np.int32)
        self.threshold = np.asarray(threshold, dtype=np.float64)
        self.raw_value = np.asarray(value, dtype=np.float64)
        self.classes_ = np.asarray(classes, dtype=np.uint8)
        self.n_classes_ = int(self.classes_.size)
        self.n_features_in_ = int(n_features_in)
        self.n_estimators = max(0, int(self.tree_offsets.size) - 1)

        total_nodes = int(self.raw_children_left.size)
        self._cl_global = np.empty(total_nodes, dtype=np.int32)
        self._cr_global = np.empty(total_nodes, dtype=np.int32)
        self._feat_safe = np.maximum(self.raw_feature, 0).astype(np.int32)
        self._roots = self.tree_offsets[:-1].copy()
        self._depths: List[int] = []

        for ti in range(self.n_estimators):
            off = int(self.tree_offsets[ti])
            end = int(self.tree_offsets[ti + 1])
            n_nodes = end - off
            local_cl = self.raw_children_left[off:end]
            local_cr = self.raw_children_right[off:end]
            self_ids = np.arange(off, end, dtype=np.int32)
            self._cl_global[off:end] = np.where(local_cl >= 0, local_cl + off, self_ids)
            self._cr_global[off:end] = np.where(local_cr >= 0, local_cr + off, self_ids)

            depth = 0
            if n_nodes > 1:
                level = np.array([0], dtype=np.int32)
                while level.size > 0:
                    lc = local_cl[level]
                    rc = local_cr[level]
                    nxt = np.concatenate([lc[lc >= 0], rc[rc >= 0]])
                    if nxt.size == 0:
                        break
                    depth += 1
                    level = nxt
            self._depths.append(depth)

        v2d = (
            self.raw_value[:, 0, :]
            if self.raw_value.ndim == 3
            else self.raw_value
        )
        row_sums = v2d.sum(axis=1, keepdims=True)
        self._leaf_probs = np.divide(v2d, np.where(row_sums > 0.0, row_sums, 1.0))

    def predict_proba(self, X: Any) -> np.ndarray:
        arr = np.ascontiguousarray(np.asarray(X, dtype=np.float32))
        if arr.ndim != 2 or arr.shape[1] != self.n_features_in_:
            raise ValueError(
                f"Expected 2D array with {self.n_features_in_} features, got shape {arr.shape}."
            )
        n_rows = int(arr.shape[0])
        if n_rows == 0 or self.n_estimators == 0:
            return np.zeros((n_rows, self.n_classes_), dtype=np.float64)

        x_flat = arr.ravel()
        row_base = np.arange(n_rows, dtype=np.int32) * self.n_features_in_
        acc = np.zeros((n_rows, self.n_classes_), dtype=np.float64)
        cl = self._cl_global
        cr = self._cr_global
        fs = self._feat_safe
        th = self.threshold
        lp = self._leaf_probs

        for root, depth in zip(self._roots, self._depths):
            idx = np.full(n_rows, int(root), dtype=np.int32)
            for _ in range(depth):
                x_vals = x_flat[row_base + fs[idx]]
                idx = np.where(x_vals <= th[idx], cl[idx], cr[idx])
            acc += lp[idx]

        return acc / float(self.n_estimators)

    def predict(self, X: Any) -> np.ndarray:
        probs = self.predict_proba(X)
        if probs.shape[0] == 0:
            return np.empty(0, dtype=self.classes_.dtype)
        return self.classes_[np.argmax(probs, axis=1)]


class _PortableHGBEstimator:
    """Pickle-free NumPy histogram gradient-boosted tree classifier reconstructed from `.npz`."""

    def __init__(
        self,
        *,
        tree_offsets: np.ndarray,
        children_left: np.ndarray,
        children_right: np.ndarray,
        feature: np.ndarray,
        threshold: np.ndarray,
        value: np.ndarray,
        missing_go_to_left: np.ndarray,
        baseline_prediction: np.ndarray,
        trees_per_iter: int,
        classes: np.ndarray,
        n_features_in: int,
    ) -> None:
        self.tree_offsets = np.asarray(tree_offsets, dtype=np.int32)
        self.raw_children_left = np.asarray(children_left, dtype=np.int32)
        self.raw_children_right = np.asarray(children_right, dtype=np.int32)
        self.raw_feature = np.asarray(feature, dtype=np.int32)
        self.threshold = np.asarray(threshold, dtype=np.float64)
        self.raw_value = np.asarray(value, dtype=np.float64)
        self.missing_go_to_left = np.asarray(missing_go_to_left, dtype=np.uint8)
        self.baseline_prediction = np.asarray(baseline_prediction, dtype=np.float64)
        self.trees_per_iter = max(1, int(trees_per_iter))
        self.classes_ = np.asarray(classes, dtype=np.uint8)
        self.n_classes_ = int(self.classes_.size)
        self.n_features_in_ = int(n_features_in)

    def predict_proba(self, X: Any) -> np.ndarray:
        arr = np.asarray(X, dtype=np.float32)
        if arr.ndim != 2 or arr.shape[1] != self.n_features_in_:
            raise ValueError(
                f"Expected 2D array with {self.n_features_in_} features, got shape {arr.shape}."
            )
        n_rows = int(arr.shape[0])
        base = self.baseline_prediction.reshape(1, -1)
        raw = np.broadcast_to(base, (n_rows, base.shape[1])).copy()
        n_trees = max(0, int(self.tree_offsets.size) - 1)
        for ti in range(n_trees):
            k = ti % self.trees_per_iter
            off = int(self.tree_offsets[ti])
            end = int(self.tree_offsets[ti + 1])
            cl = self.raw_children_left[off:end]
            cr = self.raw_children_right[off:end]
            ft = self.raw_feature[off:end]
            th = self.threshold[off:end]
            vl = self.raw_value[off:end]
            ml = self.missing_go_to_left[off:end]
            idx = np.zeros(n_rows, dtype=np.int32)
            while True:
                active = cl[idx] >= 0
                if not np.any(active):
                    break
                a_idx = idx[active]
                vals = arr[active, ft[a_idx]]
                go_l = np.where(np.isnan(vals), ml[a_idx] != 0, vals <= th[a_idx])
                idx[active] = np.where(go_l, cl[a_idx], cr[a_idx])
            raw[:, k] += vl[idx]

        if raw.shape[1] == 1:
            p1 = 1.0 / (1.0 + np.exp(-raw[:, 0]))
            return np.column_stack([1.0 - p1, p1])
        shifted = raw - np.max(raw, axis=1, keepdims=True)
        exps = np.exp(shifted)
        return exps / np.sum(exps, axis=1, keepdims=True)

    def predict(self, X: Any) -> np.ndarray:
        probs = self.predict_proba(X)
        if probs.shape[0] == 0:
            return np.empty(0, dtype=self.classes_.dtype)
        return self.classes_[np.argmax(probs, axis=1)]


def _serialize_model_to_npz(model: ArtifactClassifierModel, out_path: Path) -> None:
    """Serialize *model* into a 100% pickle-free compressed `.npz` archive."""
    est = model.estimator
    n_features_in = int(getattr(est, "n_features_in_", len(model.feature_names)))
    classes_arr = np.asarray(getattr(est, "classes_", model.classes_), dtype=np.uint8)
    extra_arrays: Dict[str, np.ndarray] = {}
    tree_kind = "forest"
    trees_per_iter = 1

    if isinstance(est, _PortableForestEstimator):
        tree_offsets = est.tree_offsets
        children_left = est.raw_children_left
        children_right = est.raw_children_right
        feature = est.raw_feature
        threshold = est.threshold
        value = est.raw_value
    elif isinstance(est, _PortableHGBEstimator):
        tree_kind = "hgb"
        trees_per_iter = est.trees_per_iter
        tree_offsets = est.tree_offsets
        children_left = est.raw_children_left
        children_right = est.raw_children_right
        feature = est.raw_feature
        threshold = est.threshold
        value = est.raw_value
        extra_arrays["missing_go_to_left"] = est.missing_go_to_left
        extra_arrays["baseline_prediction"] = est.baseline_prediction
    elif hasattr(est, "estimators_"):
        offsets: List[int] = [0]
        cl_parts: List[np.ndarray] = []
        cr_parts: List[np.ndarray] = []
        feat_parts: List[np.ndarray] = []
        thresh_parts: List[np.ndarray] = []
        val_parts: List[np.ndarray] = []
        for sub_est in est.estimators_:
            t = sub_est.tree_
            cl_parts.append(np.asarray(t.children_left, dtype=np.int32))
            cr_parts.append(np.asarray(t.children_right, dtype=np.int32))
            feat_parts.append(np.asarray(t.feature, dtype=np.int32))
            thresh_parts.append(np.asarray(t.threshold, dtype=np.float64))
            v = np.asarray(t.value, dtype=np.float64)
            if v.ndim == 3 and v.shape[1] == 1:
                v = v[:, 0, :]
            val_parts.append(v)
            offsets.append(offsets[-1] + int(t.node_count))
        tree_offsets = np.asarray(offsets, dtype=np.int32)
        children_left = np.concatenate(cl_parts) if cl_parts else np.empty(0, dtype=np.int32)
        children_right = np.concatenate(cr_parts) if cr_parts else np.empty(0, dtype=np.int32)
        feature = np.concatenate(feat_parts) if feat_parts else np.empty(0, dtype=np.int32)
        threshold = np.concatenate(thresh_parts) if thresh_parts else np.empty(0, dtype=np.float64)
        value = (
            np.concatenate(val_parts, axis=0)
            if val_parts
            else np.empty((0, int(classes_arr.size)), dtype=np.float64)
        )
    elif hasattr(est, "_predictors") and hasattr(est, "_baseline_prediction"):
        tree_kind = "hgb"
        predictors = list(est._predictors)
        trees_per_iter = len(predictors[0]) if predictors else 1
        offsets = [0]
        cl_parts = []
        cr_parts = []
        feat_parts = []
        thresh_parts = []
        val_parts = []
        miss_parts: List[np.ndarray] = []
        for iter_preds in predictors:
            for tp in iter_preds:
                nd = tp.nodes
                is_leaf = np.asarray(nd["is_leaf"], dtype=np.uint8) != 0
                cl_parts.append(np.where(is_leaf, -1, np.asarray(nd["left"], dtype=np.int32)))
                cr_parts.append(np.where(is_leaf, -1, np.asarray(nd["right"], dtype=np.int32)))
                feat_parts.append(np.asarray(nd["feature_idx"], dtype=np.int32))
                thresh_parts.append(np.asarray(nd["num_threshold"], dtype=np.float64))
                val_parts.append(np.asarray(nd["value"], dtype=np.float64))
                miss_parts.append(np.asarray(nd["missing_go_to_left"], dtype=np.uint8))
                offsets.append(offsets[-1] + int(len(nd)))
        tree_offsets = np.asarray(offsets, dtype=np.int32)
        children_left = np.concatenate(cl_parts) if cl_parts else np.empty(0, dtype=np.int32)
        children_right = np.concatenate(cr_parts) if cr_parts else np.empty(0, dtype=np.int32)
        feature = np.concatenate(feat_parts) if feat_parts else np.empty(0, dtype=np.int32)
        threshold = np.concatenate(thresh_parts) if thresh_parts else np.empty(0, dtype=np.float64)
        value = np.concatenate(val_parts) if val_parts else np.empty(0, dtype=np.float64)
        extra_arrays["missing_go_to_left"] = (
            np.concatenate(miss_parts) if miss_parts else np.empty(0, dtype=np.uint8)
        )
        extra_arrays["baseline_prediction"] = np.asarray(est._baseline_prediction, dtype=np.float64)
    else:
        raise TypeError(
            f"Estimator type {type(est).__name__} does not expose tree arrays for '.npz' export."
        )

    norm_limits_raw = getattr(model, "channel_norm_limits", None) or {}
    norm_by_name_raw = getattr(model, "channel_norm_limits_by_name", None) or {}
    meds_raw = getattr(model, "channel_fg_medians", None) or {}
    meds_by_name_raw = getattr(model, "channel_fg_medians_by_name", None) or {}

    header = {
        "format": _NPZ_CLASSIFIER_FORMAT,
        "tree_kind": tree_kind,
        "trees_per_iter": int(trees_per_iter),
        "classifier_type": str(model.classifier_type),
        "channel_names": [str(n) for n in (model.channel_names or [])],
        "channel_indices": [int(c) for c in (model.channel_indices or [])],
        "downsample": int(model.downsample),
        "tile_size": int(getattr(model, "tile_size", 32) or 32),
        "feature_names": [str(f) for f in (model.feature_names or [])],
        "n_features_in": n_features_in,
        "region_classes": list(model.region_classes or []),
        "channel_norm_limits": {
            str(int(k)): [float(v[0]), float(v[1])] for k, v in norm_limits_raw.items()
        },
        "channel_norm_limits_by_name": {
            str(k): [float(v[0]), float(v[1])] for k, v in norm_by_name_raw.items()
        },
        "channel_fg_medians": {str(int(k)): float(v) for k, v in meds_raw.items()},
        "channel_fg_medians_by_name": {str(k): float(v) for k, v in meds_by_name_raw.items()},
        "cv_metrics": {
            "validation_score": (
                float(model.validation_score) if model.validation_score is not None else None
            ),
            "validation_metric": str(model.validation_metric or ""),
            "class_pixel_counts": {
                str(k): int(v) for k, v in (model.class_pixel_counts or {}).items()
            },
        },
        "n_classes": int(classes_arr.size),
        "classes": [int(c) for c in classes_arr.tolist()],
    }
    header_str = json.dumps(header, separators=(",", ":"))

    tmp_path = out_path.with_name(
        f".{out_path.name}.{os.getpid()}.{threading.get_ident()}.tmp"
    )
    try:
        with open(tmp_path, "wb") as fh:
            np.savez_compressed(
                fh,
                header_json=np.array(header_str),
                tree_offsets=tree_offsets,
                children_left=children_left,
                children_right=children_right,
                feature=feature,
                threshold=threshold,
                value=value,
                **extra_arrays,
            )
        os.replace(tmp_path, out_path)
    except Exception:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
        raise


def _deserialize_model_from_npz(in_path: Path) -> ArtifactClassifierModel:
    """Load an ``ArtifactClassifierModel`` from a pickle-free `.npz` archive (`allow_pickle=False`)."""
    with np.load(str(in_path), allow_pickle=False) as archive:
        hdr_key = next(
            (k for k in ("header_json", "schema_json", "metadata_json", "header") if k in archive),
            None,
        )
        if hdr_key is None:
            raise ValueError(f"Missing 'header_json' schema entry in '{in_path}'.")
        raw_hdr = archive[hdr_key]
        hdr_text = (
            bytes(raw_hdr).decode("utf-8")
            if raw_hdr.dtype == np.uint8
            else str(raw_hdr.item())
        )
        header = json.loads(hdr_text)
        if not isinstance(header, dict) or header.get("format") != _NPZ_CLASSIFIER_FORMAT:
            raise ValueError(
                f"Unsupported classifier archive format {header.get('format')!r} in '{in_path}'."
            )

        classes_arr = np.asarray(header.get("classes") or [], dtype=np.uint8)
        feature_names = [str(f) for f in (header.get("feature_names") or [])]
        n_features_in = int(header.get("n_features_in") or len(feature_names))
        tree_kind = str(header.get("tree_kind") or "forest")

        estimator: Any
        if tree_kind == "hgb":
            estimator = _PortableHGBEstimator(
                tree_offsets=archive["tree_offsets"],
                children_left=archive["children_left"],
                children_right=archive["children_right"],
                feature=archive["feature"],
                threshold=archive["threshold"],
                value=archive["value"],
                missing_go_to_left=archive["missing_go_to_left"],
                baseline_prediction=archive["baseline_prediction"],
                trees_per_iter=int(header.get("trees_per_iter") or 1),
                classes=classes_arr,
                n_features_in=n_features_in,
            )
        else:
            estimator = _PortableForestEstimator(
                tree_offsets=archive["tree_offsets"],
                children_left=archive["children_left"],
                children_right=archive["children_right"],
                feature=archive["feature"],
                threshold=archive["threshold"],
                value=archive["value"],
                classes=classes_arr,
                n_features_in=n_features_in,
            )

    cv_metrics = header.get("cv_metrics") or {}
    val_score_raw = cv_metrics.get("validation_score")
    val_score = float(val_score_raw) if val_score_raw is not None else None
    val_metric = str(cv_metrics.get("validation_metric") or "")
    class_pixel_counts = {
        str(k): int(v) for k, v in (cv_metrics.get("class_pixel_counts") or {}).items()
    }
    region_classes = list(header.get("region_classes") or []) or [
        c.to_dict() for c in default_region_classes()
    ]
    norm_limits = {
        int(k): (float(v[0]), float(v[1]))
        for k, v in (header.get("channel_norm_limits") or {}).items()
    }
    norm_limits_by_name = {
        str(k): (float(v[0]), float(v[1]))
        for k, v in (header.get("channel_norm_limits_by_name") or {}).items()
    }
    fg_medians = {
        int(k): float(v) for k, v in (header.get("channel_fg_medians") or {}).items()
    }
    fg_medians_by_name = {
        str(k): float(v) for k, v in (header.get("channel_fg_medians_by_name") or {}).items()
    }

    return ArtifactClassifierModel(
        estimator=estimator,
        classifier_type=str(header.get("classifier_type") or "Random Forest"),
        channel_indices=[int(c) for c in (header.get("channel_indices") or [])],
        channel_names=[str(n) for n in (header.get("channel_names") or [])],
        downsample=max(1, int(header.get("downsample") or 4)),
        feature_names=feature_names,
        classes_=classes_arr,
        validation_score=val_score,
        validation_metric=val_metric,
        class_pixel_counts=class_pixel_counts,
        region_classes=region_classes,
        channel_norm_limits=norm_limits,
        channel_norm_limits_by_name=norm_limits_by_name,
        channel_fg_medians=fg_medians,
        channel_fg_medians_by_name=fg_medians_by_name,
        tile_size=max(1, int(header.get("tile_size") or 32)),
    )


def save_artifact_classifier(model: ArtifactClassifierModel, path: Union[str, Path]) -> Path:
    """Persist a trained ``ArtifactClassifierModel`` to `.iris_qc.npz` (pickle-free) or `.joblib`."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if str(out_path).lower().endswith(".npz"):
        _serialize_model_to_npz(model, out_path)
    else:
        joblib.dump(model, str(out_path))
    iris_log("IRIS-Viewer", "Artifact QC", f"Saved artifact classifier to '{out_path}'.")
    return out_path


def load_artifact_classifier(path: Union[str, Path]) -> ArtifactClassifierModel:
    """Load a persisted ``ArtifactClassifierModel`` from `.iris_qc.npz` or legacy `.joblib`."""
    in_path = Path(path)
    if not in_path.is_file():
        raise FileNotFoundError(f"Artifact classifier file not found: '{in_path}'.")

    if str(in_path).lower().endswith(".npz"):
        loaded = _deserialize_model_from_npz(in_path)
    else:
        loaded = joblib.load(str(in_path))
        if not isinstance(loaded, ArtifactClassifierModel):
            raise TypeError(
                f"Expected ArtifactClassifierModel in '{in_path}', got {type(loaded).__name__}."
            )
        if not getattr(loaded, "region_classes", None):
            loaded.region_classes = [c.to_dict() for c in default_region_classes()]
        if getattr(loaded, "channel_norm_limits", None) is None:
            loaded.channel_norm_limits = {}
        if getattr(loaded, "channel_norm_limits_by_name", None) is None:
            loaded.channel_norm_limits_by_name = {}
        if getattr(loaded, "channel_fg_medians", None) is None:
            loaded.channel_fg_medians = {}
        if getattr(loaded, "channel_fg_medians_by_name", None) is None:
            loaded.channel_fg_medians_by_name = {}
        if not getattr(loaded, "tile_size", None):
            loaded.tile_size = 32

    if getattr(loaded, "classifier_type", "") not in SUPPORTED_CLASSIFIERS:
        log_warn(
            "IRIS-Viewer",
            "Artifact QC",
            f"Loaded classifier uses unrecognized type {loaded.classifier_type!r}.",
        )
    iris_log("IRIS-Viewer", "Artifact QC", f"Loaded artifact classifier from '{in_path}'.")
    return loaded


__all__ = [
    "QC_CLASS_VALID",
    "QC_CLASS_ARTIFACT",
    "QC_CLASS_NECROSIS",
    "QC_CLASSES",
    "QC_EXCLUDED_CLASSES",
    "QC_CLASS_IDS",
    "QC_ID_TO_CLASS",
    "QC_CLASS_COLORS",
    "CUSTOM_COMPARTMENT_PALETTE",
    "LEGACY_QC_CLASS_ALIASES",
    "SUPPORTED_CLASSIFIERS",
    "RegionClassSpec",
    "ArtifactAnnotation",
    "ArtifactClassifierModel",
    "ArtifactPredictionResult",
    "default_region_classes",
    "normalize_qc_class_name",
    "coerce_region_classes",
    "extract_multiscale_qc_features",
    "train_artifact_classifier",
    "predict_artifact_regions",
    "rasterize_manual_exclusion_annotations",
    "filter_masks_by_exclusion",
    "save_artifact_classifier",
    "load_artifact_classifier",
]
