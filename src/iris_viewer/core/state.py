"""Runtime application state container and JSON session serializer.

- Holds shared in-place collections for images, masks, QC, and features
- Serializes lightweight scalars to session JSON without storing large arrays
"""
from __future__ import annotations

import copy
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from iris_common.schema import COL_CELL_ID, find_sample_column, normalize_sample_id
from iris_viewer.engine.artifact_qc import coerce_region_classes, default_region_classes

_SECRET_PARAM_KEYS = frozenset({"token", "api_key", "hf_token", "password"})
SESSION_SCHEMA_VERSION: int = 3
_SUPPORTED_SESSION_VERSIONS = frozenset({1, 2, 3})


def sanitize_attrs_value(val: Any) -> Any:
    """Recursively convert ``np.ndarray`` and ``np.generic`` entries to native Python types."""
    if isinstance(val, np.ndarray):
        return val.tolist()
    if isinstance(val, np.generic):
        return val.item()
    if isinstance(val, dict):
        return {str(k): sanitize_attrs_value(v) for k, v in val.items()}
    if isinstance(val, (list, tuple)):
        return [sanitize_attrs_value(v) for v in val]
    return val


def sanitize_df_attrs_inplace(df: Optional[pd.DataFrame]) -> None:
    """Convert any ``np.ndarray`` or ``np.generic`` entries inside ``df.attrs`` in-place."""
    if not isinstance(df, pd.DataFrame) or not getattr(df, "attrs", None):
        return
    df.attrs = sanitize_attrs_value(dict(df.attrs))


def _sanitize_value(val: Any) -> Any:
    """Recursively deep-copy *val* while stripping credential/secret keys."""
    if isinstance(val, dict):
        return {
            k: _sanitize_value(v)
            for k, v in val.items()
            if str(k).strip().lower() not in _SECRET_PARAM_KEYS
        }
    if isinstance(val, list):
        return [_sanitize_value(item) for item in val]
    if isinstance(val, tuple):
        return [_sanitize_value(item) for item in val]
    return copy.deepcopy(val)


def _join_relative_path(base_dir: Path, rel_str: str) -> Path:
    """Join a stored POSIX/native *rel_str* onto *base_dir* cleanly."""
    parts = [p for p in str(rel_str).replace("\\", "/").split("/") if p]
    return Path(os.path.normpath(os.path.join(str(base_dir), *parts)))


def _compute_relative_path_str(target: Any, session_dir: Optional[Path]) -> Optional[str]:
    """Return POSIX relative path from *session_dir* to *target*, or None when unavailable."""
    if session_dir is None or not isinstance(target, Path) or not isinstance(session_dir, Path):
        return None
    try:
        target_res = Path(os.path.abspath(str(target.expanduser()))).resolve()
        sess_res = Path(os.path.abspath(str(session_dir.expanduser()))).resolve()
        rel = os.path.relpath(str(target_res), str(sess_res))
        return rel.replace(os.sep, "/")
    except (ValueError, OSError):
        return None


def _resolve_workspace_dir_for_session(
    image_dir: Any,
    explicit_workspace: Any = None,
) -> Optional[Path]:
    """Return writable workspace path for *image_dir*, guarding foreign PurePaths."""
    if explicit_workspace is not None:
        return (
            explicit_workspace
            if isinstance(explicit_workspace, Path)
            else Path(str(explicit_workspace))
        )
    if not isinstance(image_dir, Path):
        return None
    try:
        from iris_viewer.io.mask_store import resolve_writable_workspace_dir

        return resolve_writable_workspace_dir(image_dir, create=False)
    except Exception:
        return None


def _resolve_session_path(
    data: dict,
    key: str,
    session_dir: Optional[Path] = None,
) -> Optional[Path]:
    """Resolve a portable path field preferring existing relative paths when folders moved."""
    paths_meta = data.get("paths")
    entry = paths_meta.get(key) if isinstance(paths_meta, dict) else None
    abs_raw = entry.get("absolute_path") if isinstance(entry, dict) else None
    if not abs_raw:
        abs_raw = data.get(key)
    rel_raw = entry.get("relative_path") if isinstance(entry, dict) else None

    rel_candidate: Optional[Path] = None
    if rel_raw and session_dir is not None:
        try:
            rel_candidate = _join_relative_path(session_dir, str(rel_raw))
            if rel_candidate.exists():
                return rel_candidate
        except OSError:
            rel_candidate = None

    if abs_raw:
        raw_str = str(abs_raw)
        try:
            abs_candidate = Path(raw_str)
            if not abs_candidate.is_absolute() and session_dir is not None:
                sess_rel = _join_relative_path(session_dir, raw_str)
                if sess_rel.exists():
                    return sess_rel
            if abs_candidate.exists():
                return abs_candidate
            if not abs_candidate.is_absolute() and session_dir is not None:
                return _join_relative_path(session_dir, raw_str)
        except OSError:
            abs_candidate = Path(raw_str)
        return abs_candidate

    return rel_candidate


def _resolve_session_file_map(
    data: dict,
    *,
    session_dir: Optional[Path],
    image_dir: Optional[Path],
    bundle_dir: Optional[Path],
) -> Dict[str, Path]:
    """Resolve portable per-sample ``file_map`` entries across moved folders or bundles."""
    raw_fmap = data.get("file_map")
    if not isinstance(raw_fmap, dict) or not raw_fmap:
        return {}
    raw_rel_meta = data.get("file_map_rel")
    rel_meta = raw_rel_meta if isinstance(raw_rel_meta, dict) else {}
    resolved: Dict[str, Path] = {}
    for sn_raw, p_raw in raw_fmap.items():
        if p_raw is None:
            continue
        sn = str(sn_raw)
        entry = rel_meta.get(sn) if isinstance(rel_meta.get(sn), dict) else {}
        rel_sess = entry.get("rel_to_session")
        rel_img = entry.get("rel_to_image_dir")
        bname = str(entry.get("basename") or Path(str(p_raw).replace("\\", "/")).name)

        candidates: List[Path] = []
        if bundle_dir is not None and bname:
            candidates.append(bundle_dir / "subsets" / bname)
        if rel_sess and session_dir is not None:
            candidates.append(_join_relative_path(session_dir, str(rel_sess)))
        if rel_img and image_dir is not None:
            candidates.append(_join_relative_path(image_dir, str(rel_img)))
        if image_dir is not None and bname:
            candidates.append(Path(image_dir) / bname)

        chosen: Optional[Path] = None
        for cand in candidates:
            try:
                if cand.is_file():
                    chosen = cand
                    break
            except OSError:
                continue
        if chosen is None:
            abs_cand = Path(str(p_raw))
            try:
                if abs_cand.is_file():
                    chosen = abs_cand
            except OSError:
                pass
            if chosen is None:
                chosen = candidates[1] if len(candidates) > 1 and rel_sess else abs_cand
        resolved[sn] = chosen
    return resolved


def _coerce_channel_indices(raw: Any) -> Optional[List[int]]:
    """Return a list of non-negative ints from session JSON, or None when invalid."""
    if not isinstance(raw, (list, tuple)):
        return None
    try:
        out = [int(v) for v in raw]
    except (TypeError, ValueError):
        return None
    return out if all(v >= 0 for v in out) else None


def _cell_id_float_array(df: pd.DataFrame) -> np.ndarray:
    """Return ``df[COL_CELL_ID]`` as a ``float64`` numpy array."""
    s = df[COL_CELL_ID]
    if np.issubdtype(s.dtype, np.number):
        return s.to_numpy(dtype=np.float64)
    return pd.to_numeric(s, errors="coerce").to_numpy(dtype=np.float64)


def _cell_row_keys(df: pd.DataFrame, default_sample: Optional[str]) -> Optional[pd.MultiIndex]:
    """Return ``(normalized_sample, ObjectNumber)`` row keys, or None when unavailable."""
    if COL_CELL_ID not in df.columns:
        return None
    s_col = find_sample_column(df)
    if s_col is not None:
        codes, uniques = pd.factorize(df[s_col], sort=False)
        lut = np.array([normalize_sample_id(u) for u in uniques] + [""], dtype=object)
        samples = lut[codes]
    elif default_sample:
        samples = np.full(len(df), normalize_sample_id(default_sample), dtype=object)
    else:
        return None
    return pd.MultiIndex.from_arrays([samples, _cell_id_float_array(df)])


def normalize_coordinate_units(units: Optional[str]) -> str:
    """Normalize a coordinate-unit specifier to 'auto', 'px', or 'um'."""
    if units is None:
        return "auto"
    norm = str(units).strip().lower()
    if norm in ("auto", "auto (px / µm)", "auto (px / um)", ""):
        return "auto"
    if norm in ("px", "pixel", "pixels", "pixels (px)"):
        return "px"
    if norm in (
        "um",
        "µm",
        "μm",
        "micron",
        "microns",
        "micrometer",
        "micrometers",
        "micrometres",
        "micrometers (µm)",
        "micrometers (um)",
    ):
        return "um"
    return "auto"


class ViewerAppState:
    """Complete runtime state for IRIS-Viewer."""

    def __init__(self) -> None:
        # Image & File Management
        self.image_dir: Optional[Path] = None
        self.file_map: Dict[str, Path] = {}        # sample_name -> Path
        self.markers: List[str] = []
        self.current_sample_name: Optional[str] = None
        self.raw_image: Optional[np.ndarray] = None        # (C, H, W)
        self.raw_image_pyramid: List[Any] = []
        self._open_pyramids: List[Any] = []
        self.channel_contrast_limits: Dict[str, list] = {} # marker -> [lo, hi]
        # Persistent Marker & Cell-Type Color Maps
        self.channel_colors: Dict[str, str] = {}            # marker_name -> hex_color
        self.celltype_colors: Dict[str, str] = {}           # celltype_name -> hex_color

        # Segmentation Results
        # method_name -> {'nuclear': ndarray, 'cytoplasm': ndarray|None}
        self.segmentation_results: Dict[str, Dict[str, Optional[np.ndarray]]] = {}
        self.segmentation_status: Dict[str, str] = {}     # step_key -> status

        # Active Method & Multi-Model Disagreement Analysis
        self.active_segmentation_method: Optional[str] = None
        self.disagreement_report: Any = None
        self.disagreement_heatmap: Optional[np.ndarray] = None
        self.preview_roi_bbox: Optional[Tuple[int, int, int, int]] = None

        # Feature Extraction
        self.features_df: Optional[pd.DataFrame] = None
        self.features_adata: Any = None

        # Active Mask References
        self.current_mask: Optional[np.ndarray] = None     # active nuclear mask
        self.cytoplasm_mask: Optional[np.ndarray] = None   # active/last loaded cytoplasm mask

        # Multi-Sample Canvas
        # sample_name -> raw multi-channel image array (C, H, W)
        self.multi_sample_images: Dict[str, np.ndarray] = {}
        # sample_name -> list of napari layers for that sample
        self.sample_layers_map: Dict[str, List[Any]] = {}
        # sample_name -> nuclear mask (uint32)
        self.masks_map: Dict[str, np.ndarray] = {}
        # sample_name -> resolved annotation DataFrame
        self.resolved_dfs: Dict[str, pd.DataFrame] = {}
        # sample_name -> tissue area (px² or µm²)
        self.areas_map: Dict[str, float] = {}
        # concat of all currently displayed sample DataFrames
        self.current_mapped_df: Optional[pd.DataFrame] = None
        # IrisDataAdapter instance (set by MultiSampleService)
        self._data_adapter = None
        self.tma_canvas_mode: str = "auto"
        self.virtual_mosaic_threshold: int = 16
        # Virtual (not rewritten) channel subsets applied after loading full-channel WSIs
        self.selected_channel_indices: Optional[List[int]] = None
        self.selected_channel_indices_map: Dict[str, List[int]] = {}
        self.mosaic_core_slots: Dict[str, Dict[str, Any]] = {}
        self.mosaic_id_ranges: List[Tuple[int, int, str]] = []

        # Annotation Master File
        self.master_df: Optional[pd.DataFrame] = None
        self.master_adata: Any = None

        # Batch Processing
        self.batch_queue: List[str] = []
        self.batch_results: Dict[str, Dict] = {}      # sample -> result dict

        # Persistent UI Settings
        self.persistent_settings: Dict[str, Any] = {}

        # User-Defined Channel Groups, Pipeline Presets & Saved Mask Index
        self.channel_groups: Dict[str, List[str]] = {}
        self.pipeline_configs: List[Dict[str, Any]] = []
        self.saved_mask_index: Dict[str, Dict[str, Path]] = {}
        self.saved_masks_dir: Optional[Path] = None
        self.user_mask_save_dir: Optional[Path] = None

        # Workspace Session & Centroid Representation Settings
        self.writable_workspace_dir: Optional[Path] = None
        self.annotation_path: Optional[Path] = None
        self.session_table_path: Optional[Path] = None
        self.session_table_source: Optional[str] = None
        self.session_table_coord_unit: str = "px"
        self.session_features_table_path: Optional[Path] = None
        self.session_features_coord_unit: str = "px"
        self.session_bundle_dir: Optional[Path] = None
        self.single_image_mode: bool = False
        self.active_canvas_samples: List[str] = []
        self.canvas_grid_cols: int = 4
        self.canvas_grid_gap: int = 10
        self.selected_phenotype_col: str = "cell_type"
        self.centroid_point_size: int = 6
        self.compute_device: str = "auto"

        # Artifact QC & Region Exclusion
        self.exclusion_masks: Dict[str, np.ndarray] = {}
        self.annotated_region_masks: Dict[str, np.ndarray] = {}
        self.artifact_class_maps: Dict[str, np.ndarray] = {}
        self.artifact_annotations: Dict[str, List[Dict[str, Any]]] = {}
        self.region_classes: List[Dict[str, Any]] = [
            c.to_dict() for c in default_region_classes()
        ]
        self.artifact_classifier: Any = None
        self.apply_artifact_exclusion: bool = True

        # Spatial Scale Calibration
        self.scale_factor: float = 1.0
        self.scale_calibrated: bool = False
        self.scale_user_overridden: bool = False
        self.scale_placeholder_from_table: bool = False
        self._applying_table_scale_placeholder: bool = False
        self.coordinate_units: str = "auto"

        # Phenotype Curation Provenance & Visibility
        self.verified_celltype_source_col: Optional[str] = None
        self._replaced_phenotype_cols: set[str] = set()
        self.phenotype_visible: Dict[str, bool] = {}

        # Restorable UI Panel State
        self.ui_state: Dict[str, Any] = {}

        # Independent Outer Segmentation Contour
        self.outer_contour_enabled: bool = False
        self.outer_contour_color: str = "#111111"
        self.outer_contour_width: int = 1

    @property
    def loaded_canvas_samples(self) -> List[str]:
        """Return sample names currently rendered on the active canvas."""
        if self.sample_layers_map:
            return list(self.sample_layers_map.keys())
        if self.mosaic_core_slots:
            return list(self.mosaic_core_slots.keys())
        return list(self.active_canvas_samples)

    # Spatial Scale Calibration

    def set_coordinate_units(self, units: Optional[str]) -> str:
        """Update preferred input coordinate units ('auto', 'px', or 'um')."""
        self.coordinate_units = normalize_coordinate_units(units)
        return self.coordinate_units

    def set_scale_calibration(self, scale_factor: float, calibrated: bool) -> None:
        """Update physical pixel calibration factor (um/px) and unit mode."""
        is_cal = bool(calibrated)
        if not is_cal:
            val = 1.0
        else:
            try:
                val = float(scale_factor)
            except (TypeError, ValueError):
                val = 1.0
            if not np.isfinite(val) or val <= 0.0:
                val = 1.0
        self.scale_factor = val
        self.scale_calibrated = is_cal
        if not is_cal or (
            not getattr(self, "_applying_table_scale_placeholder", False)
            and abs(val - 1.0) > 1e-9
        ):
            self.scale_placeholder_from_table = False

    def length_unit(self) -> str:
        """Return active linear spatial unit ('µm' if calibrated, else 'px')."""
        return "µm" if self.scale_calibrated else "px"

    def area_unit(self) -> str:
        """Return active areal spatial unit ('µm²' if calibrated, else 'px²')."""
        return "µm²" if self.scale_calibrated else "px²"

    def get_active_df(self) -> Optional[pd.DataFrame]:
        """Return active cohort DataFrame in priority order: master_df -> features_df -> current_mapped_df."""
        for attr in ("master_df", "features_df", "current_mapped_df"):
            cand = getattr(self, attr, None)
            if isinstance(cand, pd.DataFrame) and not cand.empty:
                return cand
        return None

    def slice_selected_channels(self, sample_name: Optional[str], img: Any) -> Any:
        """Apply the user's virtual channel subset to a full-channel ``(C, H, W)`` image."""
        sel_map = self.selected_channel_indices_map or {}
        if sample_name in sel_map:
            indices = sel_map[sample_name]
        else:
            norm = normalize_sample_id(sample_name)
            indices = next(
                (v for k, v in sel_map.items() if norm and normalize_sample_id(k) == norm),
                self.selected_channel_indices,
            )
        shape = getattr(img, "shape", None)
        if (
            not indices
            or shape is None
            or len(shape) != 3
            or len(indices) == int(shape[0])  # file already written as the subset
            or max(indices) >= int(shape[0])
        ):
            return img
        return img[list(indices)]

    def drop_stale_master_table(self, new_df: Optional[pd.DataFrame]) -> bool:
        """Clear ``master_df``/``master_adata`` when it no longer describes the cells in *new_df*."""
        m_df = self.master_df
        if not isinstance(m_df, pd.DataFrame) or not isinstance(new_df, pd.DataFrame):
            return False
        if len(m_df) == len(new_df):
            m_keys = _cell_row_keys(m_df, self.current_sample_name)
            n_keys = _cell_row_keys(new_df, self.current_sample_name)
            if m_keys is None or n_keys is None or m_keys.sort_values().equals(n_keys.sort_values()):
                return False
        self.master_df = None
        self.master_adata = None
        self.resolved_dfs.clear()
        self.current_mapped_df = None
        return True

    def sync_phenotype_column(
        self, col_name: str, source_df: Optional[pd.DataFrame] = None
    ) -> None:
        """Mirror phenotype column *col_name* from *source_df* into every cohort table and AnnData."""
        col = str(col_name or "").strip()
        if not col:
            return
        self.selected_phenotype_col = col
        src = source_df if source_df is not None else self.get_active_df()
        if not isinstance(src, pd.DataFrame) or col not in src.columns:
            return

        code_map: Dict[str, int] = {}

        def _code(raw: Any) -> int:
            ns = normalize_sample_id(raw)
            c = code_map.get(ns)
            if c is None:
                c = len(code_map)
                code_map[ns] = c
            return c

        def _sample_codes(
            df: pd.DataFrame, default_sample: Optional[str]
        ) -> Tuple[Optional[np.ndarray], bool]:
            s_col = find_sample_column(df)
            if s_col is not None:
                codes, uniques = pd.factorize(df[s_col], sort=False)
                lut = np.array([_code(u) for u in uniques] + [_code("")], dtype=np.int64)
                return lut[codes], True
            if default_sample:
                return np.full(len(df), _code(default_sample), dtype=np.int64), False
            return None, False

        src_vals = src[col].to_numpy(dtype=object)
        src_scodes, src_has_scol = _sample_codes(src, self.current_sample_name)
        src_oids = (
            _cell_id_float_array(src)
            if (COL_CELL_ID in src.columns and src_scodes is not None)
            else None
        )
        src_groups = (
            pd.Series(np.arange(len(src))).groupby(src_scodes, sort=False).indices
            if src_scodes is not None
            else {}
        )
        lookup: Optional[pd.Series] = None
        no_dups = False
        if src_oids is not None and src_scodes is not None:
            lookup = pd.Series(src_vals, index=pd.MultiIndex.from_arrays([src_scodes, src_oids]))
            no_dups = not lookup.index.has_duplicates
            if not no_dups:
                lookup = lookup[~lookup.index.duplicated(keep="last")]

        exact_ids = {id(src)}

        def _write_pos(dst: pd.DataFrame, pos: np.ndarray, lut_vals: np.ndarray) -> None:
            hit = pos >= 0
            if not hit.any():
                return
            if hit.all():
                dst[col] = lut_vals[pos]
                return
            vals = (
                dst[col].to_numpy(dtype=object, copy=True)
                if col in dst.columns
                else np.full(len(dst), np.nan, dtype=object)
            )
            vals[hit] = lut_vals[pos[hit]]
            dst[col] = vals

        def _mirror(
            dst: Any, default_sample: Optional[str], part_idx: Optional[np.ndarray] = None
        ) -> None:
            if not isinstance(dst, pd.DataFrame) or dst is src or dst.empty:
                return
            if lookup is not None and src_oids is not None and src_scodes is not None and COL_CELL_ID in dst.columns:
                d_scodes, _ = _sample_codes(dst, default_sample)
                if d_scodes is not None:
                    d_oids = _cell_id_float_array(dst)
                    if (
                        part_idx is not None
                        and d_scodes[0] == d_scodes[-1]
                        and bool((d_scodes == d_scodes[0]).all())
                    ):
                        g_idx = src_groups.get(int(d_scodes[0]))
                        if g_idx is None or len(g_idx) == 0:
                            return
                        if no_dups and len(d_oids) == len(g_idx) and np.array_equal(d_oids, src_oids[g_idx]):
                            dst[col] = src_vals[g_idx].copy()
                            return
                        s_idx, s_vals = pd.Index(src_oids[g_idx]), src_vals[g_idx]
                        if s_idx.has_duplicates:
                            keep = ~s_idx.duplicated(keep="last")
                            s_idx, s_vals = s_idx[keep], s_vals[keep]
                        _write_pos(dst, s_idx.get_indexer(d_oids), s_vals)
                        return
                    if (
                        no_dups
                        and len(dst) == len(src)
                        and np.array_equal(d_oids, src_oids)
                        and np.array_equal(d_scodes, src_scodes)
                    ):
                        dst[col] = src_vals.copy()
                        exact_ids.add(id(dst))
                        return
                    _write_pos(
                        dst,
                        lookup.index.get_indexer(pd.MultiIndex.from_arrays([d_scodes, d_oids])),
                        lookup.to_numpy(),
                    )
                    return
            cand = src_vals if part_idx is None else src_vals[part_idx]
            if len(dst) == len(cand):
                dst[col] = cand.copy()
                if part_idx is None:
                    exact_ids.add(id(dst))

        for attr in ("master_df", "features_df", "current_mapped_df"):
            _mirror(getattr(self, attr, None), self.current_sample_name)
        empty_idx = np.empty(0, dtype=int)
        for sname, rdf in list(self.resolved_dfs.items()):
            if src_has_scol:
                _mirror(rdf, sname, src_groups.get(_code(sname), empty_idx))
            elif len(self.resolved_dfs) <= 1:
                _mirror(rdf, sname)

        src_cat: Optional[pd.Categorical] = None
        for adata_attr, df_attr in (("master_adata", "master_df"), ("features_adata", "features_df")):
            obs = getattr(getattr(self, adata_attr, None), "obs", None)
            if not isinstance(obs, pd.DataFrame):
                continue
            for cand in (getattr(self, df_attr, None), src):
                if isinstance(cand, pd.DataFrame) and col in cand.columns and len(cand) == len(obs):
                    if id(cand) in exact_ids:
                        if src_cat is None:
                            src_cat = pd.Categorical(src_vals)
                        obs[col] = src_cat.copy()
                    else:
                        obs[col] = pd.Categorical(cand[col].to_numpy(dtype=object))
                    break

    def get_active_adata(self) -> Any:
        """Return active AnnData object in priority order: master_adata -> features_adata."""
        for attr in ("master_adata", "features_adata"):
            cand = getattr(self, attr, None)
            if cand is not None:
                return cand
        return None

    # Active Mask Selection

    def get_active_masks(self) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        """Return ``(nuclear_mask, cytoplasm_mask)`` for the active segmentation method.

        Falls back to ``(self.current_mask, self.cytoplasm_mask)`` when no active
        method is selected or not yet populated in ``segmentation_results``.
        """
        method = self.active_segmentation_method
        if method and method in self.segmentation_results:
            entry = self.segmentation_results[method]
            return entry.get("nuclear"), entry.get("cytoplasm")
        return self.current_mask, self.cytoplasm_mask

    def set_active_segmentation_method(
        self, method_name: Optional[str]
    ) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        """Select *method_name* from ``segmentation_results`` and sync mask pointers.

        Returns ``(nuclear_mask, cytoplasm_mask)`` for the selected method, or
        ``(None, None)`` if *method_name* is ``None`` or absent.
        """
        if not method_name or method_name not in self.segmentation_results:
            self.active_segmentation_method = None
            self.current_mask = None
            self.cytoplasm_mask = None
            return None, None

        entry = self.segmentation_results[method_name]
        nuc = entry.get("nuclear")
        cyto = entry.get("cytoplasm")
        self.active_segmentation_method = method_name
        self.current_mask = nuc
        self.cytoplasm_mask = cyto
        return nuc, cyto

    # Lifecycle

    def register_open_pyramid(self, pyramid_or_store: Any) -> Any:
        """Register an active pyramid or Zarr store so its file descriptors close on reset."""
        if pyramid_or_store is None:
            return pyramid_or_store
        if all(existing is not pyramid_or_store for existing in self._open_pyramids):
            self._open_pyramids.append(pyramid_or_store)
        return pyramid_or_store

    def close_open_pyramids(self) -> None:
        """Close all tracked pyramid/Zarr stores and release underlying file descriptors."""
        candidates: List[Any] = list(getattr(self, "_open_pyramids", ()) or ())
        if hasattr(self, "_open_pyramids"):
            self._open_pyramids.clear()
        if getattr(self, "raw_image_pyramid", None) is not None:
            candidates.append(self.raw_image_pyramid)
        if getattr(self, "raw_image", None) is not None:
            candidates.append(self.raw_image)
        ms_imgs = getattr(self, "multi_sample_images", None)
        if isinstance(ms_imgs, dict):
            candidates.extend(ms_imgs.values())

        seen: set[int] = set()
        for item in candidates:
            if item is None or id(item) in seen:
                continue
            seen.add(id(item))
            close_stores_fn = getattr(item, "close_stores", None)
            if callable(close_stores_fn):
                try:
                    close_stores_fn()
                except Exception:
                    pass
            else:
                close_fn = getattr(item, "close", None)
                if callable(close_fn) and not isinstance(item, (np.ndarray, pd.DataFrame)):
                    try:
                        close_fn()
                    except Exception:
                        pass
            for st in getattr(item, "_zarr_stores", ()) or ():
                if st is None or id(st) in seen:
                    continue
                seen.add(id(st))
                st_close = getattr(st, "close", None)
                if callable(st_close):
                    try:
                        st_close()
                    except Exception:
                        pass

    def clear_cohort_memory_caches(self, *, drop_batch_arrays: bool = True) -> None:
        """Clear in-memory full-res QC masks and optionally drop array payloads in ``batch_results``."""
        self.exclusion_masks.clear()
        self.artifact_class_maps.clear()
        self.annotated_region_masks.clear()
        if not drop_batch_arrays or not isinstance(self.batch_results, dict):
            return

        saved_idx = getattr(self, "saved_mask_index", None)
        for sample_name, sample_entry in list(self.batch_results.items()):
            if not isinstance(sample_entry, dict):
                continue
            sample_saved = (
                saved_idx.get(sample_name)
                if isinstance(saved_idx, dict)
                else None
            )
            for key, val in list(sample_entry.items()):
                if isinstance(val, dict):
                    if (
                        not val.get("saved_path")
                        and isinstance(sample_saved, dict)
                        and sample_saved.get(key) is not None
                    ):
                        val["saved_path"] = sample_saved[key]
                    for sub_k, sub_v in list(val.items()):
                        if hasattr(sub_v, "shape") and hasattr(sub_v, "dtype"):
                            val[sub_k] = None
                elif hasattr(val, "shape") and hasattr(val, "dtype"):
                    if isinstance(sample_saved, dict) and sample_saved.get(key) is not None:
                        sample_entry[key] = {
                            "nuclear": None,
                            "cytoplasm": None,
                            "saved_path": sample_saved[key],
                        }
                    else:
                        sample_entry[key] = None

    def reset_sample_state(
        self,
        *,
        drop_batch_arrays: bool = False,
        preserve_cohort_tables: bool = False,
    ) -> None:
        """Reset per-sample volatile data, close open pyramids, and clear QC mask caches."""
        self.close_open_pyramids()
        self.raw_image = None
        self.raw_image_pyramid.clear()
        self.mosaic_core_slots.clear()
        self.mosaic_id_ranges.clear()
        self.channel_contrast_limits.clear()
        self.segmentation_results.clear()
        self.segmentation_status.clear()
        self.active_segmentation_method = None
        self.disagreement_report = None
        self.disagreement_heatmap = None
        self.preview_roi_bbox = None
        if not preserve_cohort_tables:
            self.features_df = None
            self.features_adata = None
        self.current_mask = None
        self.cytoplasm_mask = None
        self.multi_sample_images.clear()
        self.sample_layers_map.clear()
        self.active_canvas_samples.clear()
        self.masks_map.clear()
        self.resolved_dfs.clear()
        if not preserve_cohort_tables:
            self.areas_map.clear()
        self.current_mapped_df = None
        self.clear_cohort_memory_caches(drop_batch_arrays=drop_batch_arrays)

    def reset_all(self) -> None:
        """Full state reset — closes open pyramids and clears everything including directory and markers."""
        self.close_open_pyramids()
        self.__init__()

    # AnnData Synchronization

    def _sync_df_to_anndata(
        self, current_adata: Any, df: Optional[pd.DataFrame]
    ) -> Any:
        """Synchronize *df* into *current_adata* via lazy ``iris_common.anndata_io``."""
        if df is None or not isinstance(df, pd.DataFrame) or df.empty:
            return current_adata
        try:
            from iris_common.anndata_io import (
                dataframe_to_anndata,
                sync_dataframe_to_anndata,
            )
        except ImportError:
            return current_adata

        markers = list(self.markers) if getattr(self, "markers", None) else None
        try:
            if current_adata is None:
                adata = dataframe_to_anndata(df, markers=markers)
            else:
                adata = sync_dataframe_to_anndata(current_adata, df, markers=markers)
        except Exception:
            try:
                adata = dataframe_to_anndata(df, markers=markers)
            except Exception:
                return current_adata

        if adata is not None and isinstance(getattr(adata, "uns", None), dict):
            iris_uns = adata.uns.setdefault("iris", {})
            if isinstance(iris_uns, dict):
                iris_uns["scale_factor"] = (
                    float(self.scale_factor) if self.scale_calibrated else 1.0
                )
                iris_uns["scale_calibrated"] = bool(self.scale_calibrated)
        return adata

    def sync_master_anndata(self, df: Optional[pd.DataFrame] = None) -> Any:
        """Synchronize ``master_df`` (or *df*) into ``self.master_adata``."""
        target_df = df if df is not None else self.master_df
        if target_df is None:
            return self.master_adata
        self.master_adata = self._sync_df_to_anndata(self.master_adata, target_df)
        return self.master_adata

    def sync_features_anndata(self, df: Optional[pd.DataFrame] = None) -> Any:
        """Synchronize ``features_df`` (or *df*) into ``self.features_adata``."""
        target_df = df if df is not None else self.features_df
        if target_df is None:
            return self.features_adata
        self.features_adata = self._sync_df_to_anndata(self.features_adata, target_df)
        return self.features_adata

    # Session Persistence

    def to_session_dict(
        self,
        disagreement_threshold: float = 0.65,
        session_dir: Optional[Path] = None,
    ) -> dict:
        """Serialize recoverable session scalar/config fields to a JSON-safe dict."""
        resolved_workspace = _resolve_workspace_dir_for_session(
            self.image_dir, self.writable_workspace_dir
        )
        saved_masks_val = self.saved_masks_dir
        if isinstance(saved_masks_val, Path) and not saved_masks_val.exists():
            saved_masks_val = None
        path_values = {
            "image_dir": self.image_dir,
            "saved_masks_dir": saved_masks_val,
            "user_mask_save_dir": getattr(self, "user_mask_save_dir", None),
            "annotation_path": self.annotation_path,
            "session_table_path": self.session_table_path,
            "session_features_table_path": getattr(self, "session_features_table_path", None),
            "session_bundle_dir": getattr(self, "session_bundle_dir", None),
            "writable_workspace_dir": resolved_workspace,
        }
        portable_paths = {
            key: {
                "absolute_path": str(val) if val else None,
                "relative_path": _compute_relative_path_str(val, session_dir),
            }
            for key, val in path_values.items()
        }
        serialized_file_map: Dict[str, str] = {}
        serialized_file_map_rel: Dict[str, Dict[str, Optional[str]]] = {}
        for sn, fpath in (getattr(self, "file_map", None) or {}).items():
            if fpath is None:
                continue
            p_obj = fpath if isinstance(fpath, Path) else Path(str(fpath))
            sn_str = str(sn)
            serialized_file_map[sn_str] = str(fpath)
            serialized_file_map_rel[sn_str] = {
                "rel_to_session": _compute_relative_path_str(p_obj, session_dir),
                "rel_to_image_dir": (
                    _compute_relative_path_str(p_obj, self.image_dir)
                    if isinstance(self.image_dir, Path)
                    else None
                ),
                "basename": Path(str(fpath).replace("\\", "/")).name,
            }
        sanitized_pipelines = [
            _sanitize_value(cfg)
            for cfg in (self.pipeline_configs or [])
            if isinstance(cfg, dict)
        ]
        serialized_areas: Dict[str, float] = {}
        for s_key, a_val in (self.areas_map or {}).items():
            try:
                fv = float(a_val)
                if np.isfinite(fv):
                    serialized_areas[str(s_key)] = fv
            except (TypeError, ValueError):
                pass
        is_calibrated = bool(self.scale_calibrated)
        return {
            "version": SESSION_SCHEMA_VERSION,
            "image_dir": str(self.image_dir) if self.image_dir else None,
            "saved_masks_dir": str(saved_masks_val) if saved_masks_val else None,
            "user_mask_save_dir": (
                str(self.user_mask_save_dir)
                if getattr(self, "user_mask_save_dir", None)
                else None
            ),
            "annotation_path": str(self.annotation_path) if self.annotation_path else None,
            "session_table_path": (
                str(self.session_table_path) if self.session_table_path else None
            ),
            "session_table_source": self.session_table_source,
            "session_table_coord_unit": str(self.session_table_coord_unit or "px"),
            "session_features_table_path": (
                str(self.session_features_table_path)
                if getattr(self, "session_features_table_path", None)
                else None
            ),
            "session_features_coord_unit": str(
                getattr(self, "session_features_coord_unit", "px") or "px"
            ),
            "session_bundle_dir": (
                str(self.session_bundle_dir)
                if getattr(self, "session_bundle_dir", None)
                else None
            ),
            "writable_workspace_dir": str(resolved_workspace) if resolved_workspace else None,
            "paths": portable_paths,
            "file_map": serialized_file_map,
            "file_map_rel": serialized_file_map_rel,
            "single_image_mode": bool(getattr(self, "single_image_mode", False)),
            "areas_map": serialized_areas,
            "markers": list(self.markers),
            "current_sample_name": self.current_sample_name,
            "active_canvas_samples": [str(s) for s in (self.active_canvas_samples or [])],
            "canvas_grid_cols": int(self.canvas_grid_cols),
            "canvas_grid_gap": int(self.canvas_grid_gap),
            "selected_phenotype_col": str(self.selected_phenotype_col or "cell_type"),
            "centroid_point_size": (
                int(round(self.centroid_point_size))
                if abs(
                    float(self.centroid_point_size)
                    - round(float(self.centroid_point_size))
                )
                < 1e-6
                else round(float(self.centroid_point_size), 3)
            ),
            "compute_device": str(self.compute_device or "auto"),
            "active_segmentation_method": self.active_segmentation_method,
            "disagreement_threshold": float(disagreement_threshold),
            "persistent_settings": self.persistent_settings,
            "channel_colors": self.channel_colors,
            "celltype_colors": self.celltype_colors,
            "channel_groups": {
                str(group): [str(marker) for marker in members]
                for group, members in self.channel_groups.items()
            },
            "pipeline_configs": sanitized_pipelines,
            "region_classes": [
                c.to_dict() for c in coerce_region_classes(self.region_classes)
            ],
            "apply_artifact_exclusion": bool(self.apply_artifact_exclusion),
            "scale_factor": (
                float(self.scale_factor) if is_calibrated else 1.0
            ),
            "scale_calibrated": is_calibrated,
            "scale_is_calibrated": is_calibrated,
            "scale_user_overridden": bool(getattr(self, "scale_user_overridden", False)),
            "coordinate_units": normalize_coordinate_units(
                getattr(self, "coordinate_units", "auto")
            ),
            "verified_celltype_source_col": getattr(
                self, "verified_celltype_source_col", None
            ),
            "replaced_phenotype_cols": sorted(
                str(c) for c in (getattr(self, "_replaced_phenotype_cols", None) or set())
            ),
            "phenotype_visible": {
                str(k): bool(v)
                for k, v in (getattr(self, "phenotype_visible", None) or {}).items()
            },
            "outer_contour_enabled": bool(self.outer_contour_enabled),
            "outer_contour_color": str(self.outer_contour_color or "#111111"),
            "outer_contour_width": max(1, min(5, int(self.outer_contour_width))),
            "selected_channel_indices": (
                [int(i) for i in self.selected_channel_indices]
                if self.selected_channel_indices is not None
                else None
            ),
            "selected_channel_indices_map": {
                str(sn): [int(i) for i in idx]
                for sn, idx in (self.selected_channel_indices_map or {}).items()
            },
            "ui_state": _sanitize_value(getattr(self, "ui_state", None) or {}),
        }

    @classmethod
    def from_session_dict(
        cls,
        data: dict,
        session_dir: Optional[Path] = None,
    ) -> "ViewerAppState":
        """Restore a ``ViewerAppState`` from a plain dict (loaded from JSON)."""
        raw_ver = data.get("version", 2)
        if raw_ver is not None:
            try:
                ver_int = int(raw_ver)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"Invalid session schema version: {raw_ver!r}") from exc
            if ver_int not in _SUPPORTED_SESSION_VERSIONS:
                raise ValueError(
                    f"Unsupported session schema version {ver_int}; supported: {sorted(_SUPPORTED_SESSION_VERSIONS)}."
                )
        state = cls()
        state.image_dir = _resolve_session_path(data, "image_dir", session_dir=session_dir)
        state.saved_masks_dir = _resolve_session_path(
            data, "saved_masks_dir", session_dir=session_dir
        )
        state.user_mask_save_dir = _resolve_session_path(
            data, "user_mask_save_dir", session_dir=session_dir
        )
        state.annotation_path = _resolve_session_path(
            data, "annotation_path", session_dir=session_dir
        )
        state.session_table_path = _resolve_session_path(
            data, "session_table_path", session_dir=session_dir
        )
        state.session_features_table_path = _resolve_session_path(
            data, "session_features_table_path", session_dir=session_dir
        )
        raw_feat_cu = str(data.get("session_features_coord_unit") or "px").strip().lower()
        state.session_features_coord_unit = "um" if raw_feat_cu == "um" else "px"
        state.session_bundle_dir = _resolve_session_path(
            data, "session_bundle_dir", session_dir=session_dir
        )
        raw_table_src = data.get("session_table_source")
        state.session_table_source = (
            str(raw_table_src).strip() if raw_table_src else None
        )
        raw_table_cu = str(data.get("session_table_coord_unit") or "px").strip().lower()
        state.session_table_coord_unit = "um" if raw_table_cu == "um" else "px"
        state.writable_workspace_dir = _resolve_session_path(
            data, "writable_workspace_dir", session_dir=session_dir
        )
        state.file_map = _resolve_session_file_map(
            data,
            session_dir=session_dir,
            image_dir=state.image_dir,
            bundle_dir=state.session_bundle_dir,
        )
        state.single_image_mode = bool(data.get("single_image_mode", False))
        raw_areas = data.get("areas_map")
        if isinstance(raw_areas, dict):
            for s_key, a_val in raw_areas.items():
                try:
                    fv = float(a_val)
                    if np.isfinite(fv):
                        state.areas_map[str(s_key)] = fv
                except (TypeError, ValueError):
                    pass
        state.markers = list(data.get("markers", []))
        state.current_sample_name = data.get("current_sample_name")
        raw_active = data.get("active_canvas_samples") or []
        if isinstance(raw_active, (list, tuple)):
            state.active_canvas_samples = [str(s) for s in raw_active if str(s).strip()]
        try:
            state.canvas_grid_cols = max(1, int(data.get("canvas_grid_cols", 4)))
        except (TypeError, ValueError):
            state.canvas_grid_cols = 4
        try:
            state.canvas_grid_gap = max(0, int(data.get("canvas_grid_gap", 10)))
        except (TypeError, ValueError):
            state.canvas_grid_gap = 10
        sel_col = data.get("selected_phenotype_col")
        state.selected_phenotype_col = str(sel_col).strip() if sel_col else "cell_type"
        try:
            pt_sz = max(1.0, min(200.0, float(data.get("centroid_point_size", 6))))
            state.centroid_point_size = (
                int(round(pt_sz)) if abs(pt_sz - round(pt_sz)) < 1e-6 else round(pt_sz, 3)
            )
        except (TypeError, ValueError):
            state.centroid_point_size = 6
        dev = data.get("compute_device")
        state.compute_device = str(dev).strip() if dev else "auto"
        active_method = data.get("active_segmentation_method")
        state.active_segmentation_method = str(active_method) if active_method else None
        state.persistent_settings = dict(data.get("persistent_settings", {}))
        state.channel_colors = dict(data.get("channel_colors", {}))
        state.celltype_colors = dict(data.get("celltype_colors", {}))
        raw_channel_groups = data.get("channel_groups") or {}
        if isinstance(raw_channel_groups, dict):
            state.channel_groups = {
                str(group): [str(marker) for marker in members]
                for group, members in raw_channel_groups.items()
                if isinstance(members, (list, tuple))
            }
        raw_pipeline_configs = data.get("pipeline_configs") or []
        if isinstance(raw_pipeline_configs, list):
            state.pipeline_configs = [
                _sanitize_value(cfg)
                for cfg in raw_pipeline_configs
                if isinstance(cfg, dict)
            ]
        raw_region_classes = data.get("region_classes")
        if isinstance(raw_region_classes, list) and raw_region_classes:
            state.region_classes = [
                c.to_dict() for c in coerce_region_classes(raw_region_classes)
            ]
        else:
            state.region_classes = [c.to_dict() for c in default_region_classes()]
        state.apply_artifact_exclusion = bool(data.get("apply_artifact_exclusion", True))
        raw_calibrated = data.get("scale_is_calibrated")
        if raw_calibrated is None:
            raw_calibrated = data.get("scale_calibrated", False)
        state.set_scale_calibration(
            data.get("scale_factor", 1.0),
            bool(raw_calibrated),
        )
        if "scale_user_overridden" in data:
            state.scale_user_overridden = bool(data.get("scale_user_overridden", False))
        elif ("scale_calibrated" in data or "scale_is_calibrated" in data) and not bool(
            raw_calibrated
        ):
            state.scale_user_overridden = False
        state.set_coordinate_units(data.get("coordinate_units", "auto"))
        raw_ver_src = data.get("verified_celltype_source_col")
        state.verified_celltype_source_col = (
            str(raw_ver_src).strip() if raw_ver_src else None
        )
        raw_repl = data.get("replaced_phenotype_cols")
        if isinstance(raw_repl, (list, tuple, set)):
            state._replaced_phenotype_cols = {
                str(c).strip() for c in raw_repl if str(c).strip()
            }
        raw_pvis = data.get("phenotype_visible")
        if isinstance(raw_pvis, dict):
            state.phenotype_visible = {
                str(k): bool(v) for k, v in raw_pvis.items() if str(k).strip()
            }
        state.outer_contour_enabled = bool(data.get("outer_contour_enabled", False))
        raw_oc_color = data.get("outer_contour_color")
        state.outer_contour_color = (
            str(raw_oc_color).strip() if raw_oc_color else "#111111"
        )
        try:
            oc_w = int(data.get("outer_contour_width", 1))
            state.outer_contour_width = max(1, min(5, oc_w))
        except (TypeError, ValueError):
            state.outer_contour_width = 1
        state.selected_channel_indices = _coerce_channel_indices(
            data.get("selected_channel_indices")
        )
        raw_sel_map = data.get("selected_channel_indices_map")
        if isinstance(raw_sel_map, dict):
            for sn, raw_idx in raw_sel_map.items():
                idx = _coerce_channel_indices(raw_idx)
                if idx:
                    state.selected_channel_indices_map[str(sn)] = idx
        raw_ui = data.get("ui_state")
        if isinstance(raw_ui, dict):
            state.ui_state = _sanitize_value(raw_ui)
        return state

    def save_session(self, path: Path, disagreement_threshold: float = 0.65) -> None:
        """Write session JSON to *path*."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(
                self.to_session_dict(
                    disagreement_threshold,
                    session_dir=path.parent,
                ),
                fh,
                indent=2,
            )

    @classmethod
    def load_session(cls, path: Path) -> tuple:
        """Load saved session JSON from *path* and return ``(ViewerAppState, raw_data)``."""
        session_path = Path(path)
        with open(session_path, "r", encoding="utf-8") as fh:
            data = json.load(fh)
        return cls.from_session_dict(data, session_dir=session_path.parent), data
