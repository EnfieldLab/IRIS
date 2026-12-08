"""Artifact QC and tissue-compartment classification engine.

- Extracts multi-scale cross-channel QC features lazily from Dask/Zarr stacks
- Rasterizes region/exclusion annotations, filters masks, and persists QC models
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import joblib
import numpy as np
from scipy.ndimage import (
    binary_fill_holes,
    distance_transform_edt,
    gaussian_filter,
    gaussian_gradient_magnitude,
    gaussian_laplace,
)
from scipy.ndimage import label as ndimage_label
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
    """Resolve human-readable names matching *resolved_channels*."""
    if not channel_names:
        return [f"Ch {idx}" for idx in resolved_channels]
    names = [str(n) for n in channel_names]
    if len(names) == len(resolved_channels):
        return names
    max_idx = max(resolved_channels, default=-1)
    if max_idx < len(names):
        return [names[idx] for idx in resolved_channels]
    return [
        names[pos] if pos < len(names) else f"Ch {ch_idx}"
        for pos, ch_idx in enumerate(resolved_channels)
    ]


def extract_multiscale_qc_features(
    image: Any,
    channel_indices: Optional[Sequence[int]] = None,
    downsample: int = 4,
) -> Tuple[np.ndarray, Tuple[int, int], Tuple[int, int], List[str], List[int]]:
    """Extract multi-scale spatial and cross-channel QC features lazily via stride slicing."""
    ds = max(1, int(downsample))
    full_hw, resolved_channels = _resolve_channel_indices(image, channel_indices)
    is_2d = int(image.ndim) == 2

    feature_planes: List[np.ndarray] = []
    feature_names: List[str] = []
    norm_planes: List[np.ndarray] = []
    ds_hw: Optional[Tuple[int, int]] = None

    for ch_idx in resolved_channels:
        plane = image[::ds, ::ds] if is_2d else image[ch_idx, ::ds, ::ds]
        if hasattr(plane, "compute"):
            plane = plane.compute()
        arr = np.asarray(plane, dtype=np.float32)
        arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
        if ds_hw is None:
            ds_hw = (int(arr.shape[0]), int(arr.shape[1]))

        lo = float(np.percentile(arr, 1.0))
        hi = float(np.percentile(arr, 99.5))
        if hi <= lo:
            hi = float(np.max(arr))
        if hi > lo:
            norm = np.clip((arr - lo) / (hi - lo), 0.0, 1.0).astype(np.float32)
        else:
            norm = np.zeros_like(arr, dtype=np.float32)
        norm_planes.append(norm)

        feature_planes.append(norm)
        feature_names.append(f"ch{ch_idx}_norm")

        for sigma in _MULTISCALE_SIGMAS:
            g_plane = gaussian_filter(norm, sigma=sigma).astype(np.float32)
            grad_plane = gaussian_gradient_magnitude(norm, sigma=sigma).astype(np.float32)
            log_plane = gaussian_laplace(norm, sigma=sigma).astype(np.float32)
            feature_planes.extend([g_plane, grad_plane, log_plane])
            feature_names.extend(
                [
                    f"ch{ch_idx}_gauss_s{sigma}",
                    f"ch{ch_idx}_grad_s{sigma}",
                    f"ch{ch_idx}_log_s{sigma}",
                ]
            )

        for sigma in _STRUCTURE_TENSOR_SIGMAS:
            iy = gaussian_filter(norm, sigma=sigma, order=(1, 0)).astype(np.float32)
            ix = gaussian_filter(norm, sigma=sigma, order=(0, 1)).astype(np.float32)
            win = 2.0 * sigma
            j_yy = gaussian_filter(iy * iy, sigma=win)
            j_xx = gaussian_filter(ix * ix, sigma=win)
            j_yx = gaussian_filter(iy * ix, sigma=win)
            trace = j_yy + j_xx
            diff = j_yy - j_xx
            disc = np.sqrt(np.maximum(diff * diff + 4.0 * j_yx * j_yx, 0.0))
            st_lam1 = np.maximum(0.5 * (trace + disc), 0.0).astype(np.float32)
            st_lam2 = np.maximum(0.5 * (trace - disc), 0.0).astype(np.float32)
            feature_planes.extend([st_lam1, st_lam2])
            feature_names.extend(
                [
                    f"ch{ch_idx}_st_lam1_s{sigma}",
                    f"ch{ch_idx}_st_lam2_s{sigma}",
                ]
            )

    if len(norm_planes) >= 2:
        stack = np.stack(norm_planes, axis=0)
        cross_mean = np.mean(stack, axis=0).astype(np.float32)
        cross_max = np.max(stack, axis=0).astype(np.float32)
        cross_std = np.std(stack, axis=0).astype(np.float32)
        pan_coact = np.mean(stack > 0.65, axis=0).astype(np.float32)

        feature_planes.extend([cross_mean, cross_max, cross_std, pan_coact])
        feature_names.extend([
            "cross_mean",
            "cross_max",
            "cross_std",
            "pan_coactivation",
        ])

    assert ds_hw is not None
    features_hwf = np.stack(feature_planes, axis=-1).astype(np.float32, copy=False)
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


def _score_fitted_classifier(
    estimator: Any,
    classifier_type: str,
    X_train: np.ndarray,
    y_train: np.ndarray,
    random_state: int,
    groups_train: Optional[np.ndarray] = None,
) -> Tuple[Optional[float], str]:
    """Compute polygon-grouped CV accuracy when possible, else OOB or stratified CV."""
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

    X_parts: List[np.ndarray] = []
    y_parts: List[np.ndarray] = []
    g_parts: List[np.ndarray] = []
    poly_counter = 0
    resolved_channels: Optional[List[int]] = None
    feature_names: Optional[List[str]] = None

    for sample_name, sample_anns in grouped.items():
        img = sample_images[sample_name]
        feats_hwf, _, ds_hw, f_names, res_ch = extract_multiscale_qc_features(
            img, channel_indices=channel_indices, downsample=ds
        )
        if resolved_channels is None:
            resolved_channels = list(res_ch)
            feature_names = list(f_names)
        elif res_ch != resolved_channels or len(f_names) != len(feature_names or []):
            raise ValueError(
                f"Sample '{sample_name}' channel/feature count mismatch against cohort."
            )

        label_grid = np.zeros(ds_hw, dtype=np.uint8)
        poly_grid = np.zeros(ds_hw, dtype=np.int32)
        for cls_name, poly in sample_anns:
            poly_counter += 1
            _rasterize_polygon_onto_grid(
                label_grid, poly, spec_by_name[cls_name].class_id, scale_div=float(ds)
            )
            _rasterize_polygon_onto_grid(
                poly_grid, poly, poly_counter, scale_div=float(ds)
            )

        fg_mask = label_grid > 0
        if np.any(fg_mask):
            X_parts.append(feats_hwf[fg_mask])
            y_parts.append(label_grid[fg_mask])
            g_parts.append(poly_grid[fg_mask])

    if not X_parts:
        raise ValueError("No labeled pixels were produced after rasterizing annotations.")

    X_all = np.concatenate(X_parts, axis=0)
    y_all = np.concatenate(y_parts, axis=0)
    g_all = np.concatenate(g_parts, axis=0)

    uniq_ids, raw_counts = np.unique(y_all, return_counts=True)
    if len(uniq_ids) < 2:
        raise ValueError(
            "Rasterized annotations must contain pixels from at least 2 distinct region classes."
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

    _, train_counts = np.unique(y_train, return_counts=True)
    min_train_count = int(train_counts.min()) if train_counts.size > 0 else 1

    estimator = _build_estimator(classifier_type, random_state, min_train_count)
    estimator.fit(X_train, y_train)
    val_score, val_metric = _score_fitted_classifier(
        estimator,
        classifier_type,
        X_train,
        y_train,
        random_state,
        groups_train=groups_train,
    )

    assert resolved_channels is not None and feature_names is not None
    resolved_names = _resolve_channel_names(resolved_channels, channel_names)
    serialized_specs = [s.to_dict() for s in specs]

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


def predict_artifact_regions(
    image: Any,
    model: ArtifactClassifierModel,
    *,
    prob_threshold: float = 0.55,
    min_area_px: int = 250,
    fill_holes: bool = True,
    region_classes: Optional[Sequence[Union[RegionClassSpec, Dict[str, Any]]]] = None,
) -> ArtifactPredictionResult:
    """Predict annotated region mask, exclusion class map, and exclusion probability map."""
    features_hwf, full_hw, ds_hw, _, _ = extract_multiscale_qc_features(
        image,
        channel_indices=model.channel_indices,
        downsample=model.downsample,
    )
    expected_f = int(getattr(model.estimator, "n_features_in_", len(model.feature_names)))
    if features_hwf.shape[2] != expected_f:
        raise ValueError(
            f"Feature count mismatch: extracted {features_hwf.shape[2]} features, "
            f"model expects {expected_f}."
        )

    specs = _resolve_prediction_specs(model, region_classes)
    excluded_ids = {s.class_id for s in specs if s.is_excluded}

    flat_feats = features_hwf.reshape(-1, features_hwf.shape[2])
    probs_flat = np.asarray(model.estimator.predict_proba(flat_feats), dtype=np.float32)
    probs = probs_flat.reshape(ds_hw[0], ds_hw[1], -1)
    probs_smooth = np.stack(
        [gaussian_filter(probs[:, :, k], sigma=1.0).astype(np.float32) for k in range(probs.shape[2])],
        axis=-1,
    )

    classes = np.asarray(getattr(model.estimator, "classes_", model.classes_), dtype=np.int64)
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
        class_map = skimage_resize(
            class_map_ds,
            full_hw,
            order=0,
            mode="edge",
            preserve_range=True,
            anti_aliasing=False,
        ).astype(np.uint8)
        annotated_mask = skimage_resize(
            annotated_mask_ds,
            full_hw,
            order=0,
            mode="edge",
            preserve_range=True,
            anti_aliasing=False,
        ).astype(np.uint8)
        non_excl_mask_full = skimage_resize(
            non_excl_mask_ds,
            full_hw,
            order=0,
            mode="edge",
            preserve_range=True,
            anti_aliasing=False,
        ).astype(np.uint8)

    if fill_holes and np.any(class_map > 0):
        fg = class_map > 0
        filled = binary_fill_holes(fg)
        holes = filled & (~fg)
        if np.any(holes):
            _, (nearest_y, nearest_x) = distance_transform_edt(~fg, return_indices=True)
            class_map[holes] = class_map[nearest_y[holes], nearest_x[holes]]
            annotated_mask[holes] = class_map[holes]

    min_area = max(0, int(min_area_px))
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


def _filter_single_label_mask(
    mask: np.ndarray,
    excl: np.ndarray,
    max_overlap_fraction: float,
) -> np.ndarray:
    """Zero out cells whose overlap fraction exceeds *max_overlap_fraction* and mask *excl* pixels."""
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
    max_lbl = int(lbl_nz.max())
    thresh = float(max_overlap_fraction)

    if max_lbl <= 1_000_000:
        areas = np.bincount(lbl_nz, minlength=max_lbl + 1)
        overlap_counts = np.bincount(lbl_nz[excl_hits], minlength=max_lbl + 1)
        keep_lut = np.zeros(max_lbl + 1, dtype=bool)
        valid_ids = areas > 0
        keep_lut[valid_ids] = (
            overlap_counts[valid_ids].astype(np.float64)
            / areas[valid_ids].astype(np.float64)
        ) <= thresh
        keep_lut[0] = False
        keep_px = keep_lut[lbl_nz] & (~excl_hits)
    else:
        uniq_ids, inv = np.unique(lbl_nz, return_inverse=True)
        n_uniq = len(uniq_ids)
        areas = np.bincount(inv, minlength=n_uniq)
        overlap_counts = np.bincount(inv[excl_hits], minlength=n_uniq)
        keep_uniq = (
            overlap_counts.astype(np.float64) / np.maximum(areas.astype(np.float64), 1.0)
        ) <= thresh
        keep_px = keep_uniq[inv] & (~excl_hits)

    out = np.zeros(arr.shape, dtype=np.uint32)
    out[pos] = np.where(keep_px, lbl_nz, 0).astype(np.uint32)
    return out


def filter_masks_by_exclusion(
    nuclear: Optional[np.ndarray],
    cytoplasm: Optional[np.ndarray],
    exclusion_mask: Optional[np.ndarray],
    *,
    max_overlap_fraction: float = 0.50,
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    """Remove segmented cells overlapping *exclusion_mask* and relabel 1..N paired."""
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
        filtered_nuc = _filter_single_label_mask(nuclear, excl, max_overlap_fraction)
        cyto_arr = np.asarray(cytoplasm) if cytoplasm is not None else None
        if cyto_arr is not None:
            if cyto_arr.shape != excl.shape:
                raise ValueError(
                    f"Cytoplasm mask shape {cyto_arr.shape} does not match exclusion_mask "
                    f"shape {excl.shape}."
                )
            filtered_cyto = cyto_arr.copy()
            filtered_cyto[excl] = 0
        else:
            filtered_cyto = None
        return _ensure_paired_masks(filtered_nuc, filtered_cyto)

    assert cytoplasm is not None
    filtered_cyto = _filter_single_label_mask(cytoplasm, excl, max_overlap_fraction)
    relabeled_cyto, _ = _ensure_paired_masks(filtered_cyto, None)
    return None, relabeled_cyto


def save_artifact_classifier(model: ArtifactClassifierModel, path: Union[str, Path]) -> Path:
    """Persist a trained ``ArtifactClassifierModel`` to disk via joblib."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, str(out_path))
    iris_log("IRIS-Viewer", "Artifact QC", f"Saved artifact classifier to '{out_path}'.")
    return out_path


def load_artifact_classifier(path: Union[str, Path]) -> ArtifactClassifierModel:
    """Load a persisted ``ArtifactClassifierModel`` from *path* via joblib."""
    in_path = Path(path)
    if not in_path.is_file():
        raise FileNotFoundError(f"Artifact classifier file not found: '{in_path}'.")
    loaded = joblib.load(str(in_path))
    if not isinstance(loaded, ArtifactClassifierModel):
        raise TypeError(
            f"Expected ArtifactClassifierModel in '{in_path}', got {type(loaded).__name__}."
        )
    if not getattr(loaded, "region_classes", None):
        loaded.region_classes = [c.to_dict() for c in default_region_classes()]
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
