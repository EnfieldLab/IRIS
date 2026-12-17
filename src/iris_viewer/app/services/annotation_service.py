"""Handles loading and normalizing annotation CSV/XLSX files into state.

- Parses CSV/XLSX files via ``IrisDataAdapter`` and cleans sample identifiers
- Populates phenotype dropdowns and syncs downstream expression, gating, and analyzer panels
"""
from __future__ import annotations

import types
from pathlib import Path
from typing import Any, Callable, List, Optional

import numpy as np
import pandas as pd
from qtpy.QtWidgets import QApplication, QMessageBox

import iris_common.schema as schema_mod
from iris_common.anndata_io import _clean_sample_series as _clean_categorical_sample_series
from iris_common.anndata_io import (
    _has_multiblock_pixel_metadata,
    _transform_string_series_fast,
)
from iris_common.logging import iris_log, log_warn
from iris_common.schema import resolve_data_scale_calibration
from iris_viewer.io.data_adapter import (
    _CELLTYPE_ALIASES,
    _COORD_X_ALIASES,
    _COORD_Y_ALIASES,
    _ID_ALIASES,
    _MORPH_COLS,
    _NULL_STRINGS,
    _SAMPLE_ALIASES,
    IrisDataAdapter,
)

NO_PHENOTYPE_COLUMN_PLACEHOLDER = "(No Phenotype Column)"

_PRIORITY_PHENOTYPE_COLS = (
    "cell_type",
    "Verified_CellType",
    "CellType",
    "GROUP",
    "Phenotype",
    "Label",
    "HITLEnsemble",
    "HITLEnsemble_OpenWorld",
    "HITLEnsemble_PriorOnly",
    "HITL_Ensemble_CellType",
    "HITL_CellType",
    "Cluster_Phenotype",
    "MAPS",
    "STELLAR",
    "ASTIR",
    "Nimbus",
    "CellSighter",
    "Manual_Gate",
    "Cellular_Neighborhood",
    "Cluster",
    "leiden",
    "louvain",
    "cluster",
)

_DONOR_ID_ALIASES = frozenset(
    {
        "donor",
        "donor_id",
        "donorid",
        "patient",
        "patient_id",
        "patientid",
        "subject",
        "subject_id",
        "subjectid",
        "case",
        "case_id",
        "caseid",
        "individual",
        "individual_id",
        "replicate",
        "replicate_id",
        "biopsy",
        "biopsy_id",
        "specimen",
        "specimen_id",
        "slide_id",
        "block",
        "block_id",
        "tma_block",
        "batch",
        "batch_id",
    }
)

_EXCLUDED_PHENOTYPE_EXACT = (
    _COORD_X_ALIASES
    | _COORD_Y_ALIASES
    | _ID_ALIASES
    | _SAMPLE_ALIASES
    | _MORPH_COLS
    | _DONOR_ID_ALIASES
    | {
        "dna_amount",
        "integrated_dna",
        "unnamed: 0",
        "index",
        "annotated_region",
        "cell_uid",
        "hitl_top2_candidates",
        "hitl_review_status",
        "hitl_triage_category",
        "hitl_confidence",
        "hitl_model_agreement",
        "hitl_margin",
        "hitl_entropy",
        "qc_artifact_reason",
        "review_notes",
        "reviewed_round",
        "is_control_core",
        "cluster_size",
    }
)

_EXCLUDED_PHENOTYPE_TOKENS = (
    "_confidence",
    "_prob",
    "_probability",
    "_nimbus_positivity",
    "nimbus_pos_",
    "_mean",
    "_median",
    "_min",
    "_max",
    "_sum",
    "_std",
    "_nuc_",
    "_cyto_",
    "_mem_",
    "_nc_ratio",
    "_nuclear_fraction",
    "qc_artifact_",
)

_PRIORITY_PHENOTYPE_LOWER = frozenset(p.lower() for p in _PRIORITY_PHENOTYPE_COLS) | {
    "clusters",
}


def _is_priority_phenotype_col(cl: str) -> bool:
    """Return True when lowercase column *cl* matches an explicit phenotype/cluster schema name."""
    if cl in _EXCLUDED_PHENOTYPE_EXACT or any(
        tok in cl for tok in _EXCLUDED_PHENOTYPE_TOKENS
    ):
        return False
    if cl in _PRIORITY_PHENOTYPE_LOWER or cl in _CELLTYPE_ALIASES:
        return True
    if cl.startswith(("hitlensemble", "hitl_ensemble")):
        return True
    if any(
        cl.startswith(p)
        for p in ("maps_", "stellar_", "astir_", "nimbus_", "cellsighter_")
    ):
        return True
    return "celltype" in cl or "cell_type" in cl or "phenotype" in cl


def _is_phenotype_candidate_column(
    df: pd.DataFrame, col: str, marker_set_lower: set[str]
) -> bool:
    """Return True when *col* holds categorical phenotype/clustering labels."""
    col_clean = str(col).strip()
    cl = col_clean.lower()
    if cl == "group" and col_clean != "GROUP":
        return False
    if (
        not cl
        or cl in _EXCLUDED_PHENOTYPE_EXACT
        or cl in marker_set_lower
        or cl.startswith("unnamed")
    ):
        return False
    if any(tok in cl for tok in _EXCLUDED_PHENOTYPE_TOKENS):
        return False
    if cl.endswith(("_donor_id", "_patient_id", "_subject_id", "_case_id", "_sample_id")):
        return False
    series = df[col]
    if pd.api.types.is_bool_dtype(series) or pd.api.types.is_float_dtype(series):
        return False
    is_prio = _is_priority_phenotype_col(cl)
    if pd.api.types.is_integer_dtype(series):
        return (
            is_prio
            or cl in {"leiden", "louvain", "cluster", "clusters"}
            or "cluster" in cl
            or "niche" in cl
        )
    if is_prio:
        return True
    n_unique = int(series.dropna().nunique())
    max_unique = max(200, int(0.05 * max(len(df), 1)))
    return 1 <= n_unique <= max_unique


def _discover_phenotype_columns(
    df: pd.DataFrame, adapter: Optional[IrisDataAdapter] = None
) -> List[str]:
    """Select and prioritize categorical phenotype columns for ``combo_ref`` without raw-column fallback."""
    if df is None or not isinstance(df, pd.DataFrame) or len(df.columns) == 0:
        return []
    markers = list(getattr(adapter, "markers", []) or [])
    marker_set_lower = {str(m).strip().lower() for m in markers if str(m).strip()}
    schema_fn = getattr(schema_mod, "list_phenotype_columns", None)
    if callable(schema_fn):
        try:
            discovered = list(schema_fn(df, markers=markers))
        except TypeError:
            discovered = list(schema_fn(df))
        eligible = [
            str(c)
            for c in discovered
            if c in df.columns
            and _is_phenotype_candidate_column(df, str(c), marker_set_lower)
        ]
    else:
        eligible = [
            str(c)
            for c in df.columns
            if _is_phenotype_candidate_column(df, str(c), marker_set_lower)
        ]
    if not eligible:
        return []

    rank: dict[str, tuple[int, int]] = {}
    for idx, col in enumerate(eligible):
        cl = col.lower()
        prio_idx = next(
            (i for i, p in enumerate(_PRIORITY_PHENOTYPE_COLS) if cl == p.lower()),
            None,
        )
        if prio_idx is not None:
            rank[col] = (0, prio_idx)
        elif cl.startswith("hitlensemble") or cl.startswith("hitl_ensemble"):
            rank[col] = (1, idx)
        elif any(
            cl.startswith(p)
            for p in ("maps", "stellar", "astir", "nimbus", "cellsighter")
        ):
            rank[col] = (2, idx)
        elif cl in _CELLTYPE_ALIASES or "celltype" in cl or "phenotype" in cl:
            rank[col] = (3, idx)
        else:
            rank[col] = (4, idx)
    return sorted(eligible, key=lambda c: rank[c])


_select_phenotype_columns = _discover_phenotype_columns


class AnnotationService:
    """Loads annotation spreadsheets and populates ``ctx.state.master_df``."""

    def __init__(self, ctx: types.SimpleNamespace) -> None:
        self.ctx = ctx
        self._active_annotation_worker: Optional[Any] = None

    def _resolve_load_params(self) -> tuple[str, Optional[float]]:
        """Read coordinate units and calibrated micron-per-pixel factor from UI/state."""
        ctx = self.ctx
        cw = getattr(ctx, "control_widget", None)
        comp = getattr(ctx, "comparison_widget", None)
        if cw is not None and hasattr(cw, "get_coordinate_units"):
            coord_units = cw.get_coordinate_units()
        elif comp is not None and hasattr(comp, "get_coordinate_units"):
            coord_units = comp.get_coordinate_units()
        else:
            coord_units = str(getattr(ctx.state, "coordinate_units", "auto") or "auto")
        if hasattr(ctx.state, "set_coordinate_units"):
            coord_units = ctx.state.set_coordinate_units(coord_units)

        is_cal = bool(getattr(ctx.state, "scale_calibrated", False)) and not bool(
            getattr(ctx.state, "scale_placeholder_from_table", False)
        )
        cal_mpp: Optional[float] = None
        if is_cal:
            raw_mpp = (
                float(cw.spin_scale.value())
                if cw is not None and hasattr(cw, "spin_scale")
                else float(getattr(ctx.state, "scale_factor", 1.0) or 1.0)
            )
            if np.isfinite(raw_mpp) and raw_mpp > 0.0:
                cal_mpp = raw_mpp
        return coord_units, cal_mpp

    def _handle_load_error(self, exc: BaseException, file_path: str, show_dialog: bool) -> None:
        """Report an annotation parsing error to UI dialog or warning log."""
        if show_dialog:
            QMessageBox.critical(
                getattr(self.ctx, "control_widget", None),
                "Annotation Load Error",
                f"Failed to parse annotation file:\n{exc}",
            )
        else:
            log_warn(
                "IRIS-Viewer",
                "Annotation",
                f"Failed to parse annotation file '{file_path}': {exc}",
            )

    def _normalize_master_categoricals(self, df: pd.DataFrame) -> None:
        """Keep low-cardinality Image and cell_type columns categorical in-place."""
        if "Image" in df.columns:
            df["Image"] = _clean_categorical_sample_series(
                df["Image"], clean_suffixes=True, preserve_categorical=True
            )
        if "cell_type" in df.columns:
            ct_ser = df["cell_type"]
            if (
                isinstance(ct_ser.dtype, (pd.CategoricalDtype, pd.StringDtype))
                or ct_ser.dtype == object
            ):
                df["cell_type"] = _transform_string_series_fast(
                    ct_ser,
                    col_name="cell_type",
                    strip=True,
                    empty_or_na_word_to_nan=False,
                    clean_sample_suffixes=False,
                    na_to_empty_if_object=False,
                    force_preserve_categorical=True,
                )

    def _apply_scale_calibration_to_state(self, scale_factor: float) -> None:
        """Apply calibrated physical scale factor to ``ctx.state`` and image control widgets."""
        ctx = self.ctx
        cw = getattr(ctx, "control_widget", None)
        comp = getattr(ctx, "comparison_widget", None)
        if not np.isfinite(scale_factor) or scale_factor <= 0.0:
            return
        if hasattr(ctx.state, "set_scale_calibration"):
            ctx.state.set_scale_calibration(scale_factor, True)
        else:
            ctx.state.scale_factor = scale_factor
            ctx.state.scale_calibrated = True
        if cw is not None and hasattr(cw, "set_scale_calibration"):
            cw.set_scale_calibration(scale_factor, True, emit=True)
        elif hasattr(ctx, "image_svc") and hasattr(ctx.image_svc, "update_scale"):
            ctx.image_svc.update_scale(scale_factor)
        if comp is not None and hasattr(comp, "set_scale_calibration"):
            comp.set_scale_calibration(scale_factor, True)

    def _apply_scale_metadata_from_adata(self, master_adata: Any) -> None:
        """Sync calibrated pixel scale from AnnData ``uns['iris']`` if not set yet."""
        is_real_cal = bool(getattr(self.ctx.state, "scale_calibrated", False)) and not bool(
            getattr(self.ctx.state, "scale_placeholder_from_table", False)
        )
        if is_real_cal or master_adata is None:
            return
        uns_sf, uns_cal, uns_unit = resolve_data_scale_calibration(master_adata)
        if uns_cal and not (uns_unit == "um" and abs(float(uns_sf) - 1.0) <= 1e-9):
            if hasattr(self.ctx.state, "scale_placeholder_from_table"):
                self.ctx.state.scale_placeholder_from_table = False
            self._apply_scale_calibration_to_state(uns_sf)

    def _sync_single_master_anndata(self, adapter: IrisDataAdapter) -> None:
        """Populate ``ctx.state.master_adata`` at most once without redundant resyncs."""
        ctx = self.ctx
        master_adata = getattr(adapter, "_adata", None)
        if master_adata is not None:
            if hasattr(ctx.state, "master_adata"):
                ctx.state.master_adata = master_adata
            if (
                hasattr(master_adata, "obs")
                and len(master_adata.obs) == len(ctx.state.master_df)
            ):
                if (
                    "Image" in ctx.state.master_df.columns
                    and "Image" in master_adata.obs.columns
                ):
                    img_ser = ctx.state.master_df["Image"]
                    master_adata.obs["Image"] = (
                        img_ser.array
                        if isinstance(img_ser.dtype, pd.CategoricalDtype)
                        else img_ser.to_numpy()
                    )
                if {"Pos_X", "Pos_Y"}.issubset(ctx.state.master_df.columns):
                    px = pd.to_numeric(
                        ctx.state.master_df["Pos_X"], errors="coerce"
                    ).to_numpy(dtype=np.float64)
                    py = pd.to_numeric(
                        ctx.state.master_df["Pos_Y"], errors="coerce"
                    ).to_numpy(dtype=np.float64)
                    master_adata.obs["Pos_X"] = px
                    master_adata.obs["Pos_Y"] = py
                    if hasattr(master_adata, "obsm") and master_adata.obsm is not None:
                        master_adata.obsm["spatial"] = np.column_stack([px, py]).astype(
                            np.float64
                        )
            uns_dict = getattr(master_adata, "uns", None)
            if isinstance(uns_dict, dict):
                iris_uns = uns_dict.setdefault("iris", {})
                if isinstance(iris_uns, dict):
                    is_cal = bool(getattr(ctx.state, "scale_calibrated", False))
                    sf = float(getattr(ctx.state, "scale_factor", 1.0) or 1.0)
                    iris_uns["scale_factor"] = sf if is_cal else 1.0
                    iris_uns["scale_calibrated"] = is_cal
                    df_attrs = getattr(ctx.state.master_df, "attrs", {}) or {}
                    for k in ("coordinate_units", "coordinates_converted_from_um"):
                        if k in df_attrs:
                            iris_uns[k] = df_attrs[k]
            return

        if hasattr(ctx.state, "sync_master_anndata"):
            if hasattr(ctx.state, "master_adata"):
                ctx.state.master_adata = None
            try:
                ctx.state.sync_master_anndata()
            except Exception:
                pass
            return

        if hasattr(adapter, "to_anndata") and hasattr(ctx.state, "master_adata"):
            try:
                ctx.state.master_adata = adapter.to_anndata()
            except Exception:
                ctx.state.master_adata = None

    def _apply_loaded_adapter(
        self, adapter: IrisDataAdapter, file_path: str, show_dialog: bool = True
    ) -> None:
        """Populate viewer state and downstream panels from a parsed *adapter*."""
        ctx = self.ctx
        has_raster_on_canvas = bool(
            getattr(ctx.state, "file_map", None)
            or getattr(ctx.state, "raw_image", None) is not None
            or getattr(ctx.state, "multi_sample_images", None)
            or getattr(ctx.state, "current_mask", None) is not None
            or getattr(ctx.state, "masks_map", None)
        )
        is_um_coords = (
            getattr(adapter, "effective_coordinate_unit", "px") == "um"
            and not getattr(adapter, "coordinates_converted_from_um", False)
        )
        if (
            is_um_coords
            and has_raster_on_canvas
            and hasattr(adapter, "reconcile_coordinates")
            and _has_multiblock_pixel_metadata(
                adapter.raw, getattr(adapter.raw, "attrs", None)
            )
        ):
            coord_u, cal_mpp = self._resolve_load_params()
            adapter.reconcile_coordinates(
                coordinate_units=coord_u,
                microns_per_pixel=cal_mpp,
                allow_row_mpp_without_scalar=True,
            )
            is_um_coords = (
                getattr(adapter, "effective_coordinate_unit", "px") == "um"
                and not getattr(adapter, "coordinates_converted_from_um", False)
            )
        if is_um_coords:
            adapter.normalised.attrs["coordinate_units"] = "um"
            is_real_cal_now = bool(
                getattr(ctx.state, "scale_calibrated", False)
            ) and not bool(getattr(ctx.state, "scale_placeholder_from_table", False))
            if has_raster_on_canvas and not is_real_cal_now:
                log_warn(
                    "IRIS-Viewer",
                    "Annotation",
                    f"Loaded micrometer (µm) coordinates from {Path(file_path).name} while pixel scale is uncalibrated (1.0). "
                    "Set physical scale (µm/px) to align cell coordinates.",
                )

        if hasattr(ctx.state, "annotation_path"):
            try:
                ctx.state.annotation_path = Path(file_path).resolve()
            except Exception:
                ctx.state.annotation_path = Path(file_path)

        if hasattr(ctx.state, "verified_celltype_source_col"):
            ctx.state.verified_celltype_source_col = None
        if hasattr(ctx.state, "_replaced_phenotype_cols") and isinstance(
            ctx.state._replaced_phenotype_cols, set
        ):
            ctx.state._replaced_phenotype_cols.clear()

        ctx.state.master_df = adapter.normalised
        self._normalize_master_categoricals(ctx.state.master_df)
        ctx.state._data_adapter = adapter

        is_real_cal = bool(getattr(ctx.state, "scale_calibrated", False)) and not bool(
            getattr(ctx.state, "scale_placeholder_from_table", False)
        )
        if not has_raster_on_canvas and not is_real_cal:
            data_src = (
                getattr(adapter, "_adata", None)
                if getattr(adapter, "_adata", None) is not None
                else adapter.normalised
            )
            data_sf, data_cal, _ = resolve_data_scale_calibration(data_src)
            has_real_data_mpp = bool(
                data_cal
                and np.isfinite(data_sf)
                and data_sf > 0.0
                and (not is_um_coords or abs(float(data_sf) - 1.0) > 1e-9)
            )
            if has_real_data_mpp:
                if hasattr(ctx.state, "scale_placeholder_from_table"):
                    ctx.state.scale_placeholder_from_table = False
                self._apply_scale_calibration_to_state(data_sf)
            elif is_um_coords:
                adapter.normalised.attrs["scale_factor"] = 1.0
                adapter.normalised.attrs["scale_calibrated"] = True
                if hasattr(ctx.state, "scale_placeholder_from_table"):
                    ctx.state.scale_placeholder_from_table = True
                setattr(ctx.state, "_applying_table_scale_placeholder", True)
                try:
                    self._apply_scale_calibration_to_state(1.0)
                finally:
                    setattr(ctx.state, "_applying_table_scale_placeholder", False)
                if hasattr(ctx.state, "scale_placeholder_from_table"):
                    ctx.state.scale_placeholder_from_table = True
            elif data_cal:
                if hasattr(ctx.state, "scale_placeholder_from_table"):
                    ctx.state.scale_placeholder_from_table = False
                self._apply_scale_calibration_to_state(data_sf)
        else:
            self._apply_scale_metadata_from_adata(getattr(adapter, "_adata", None))
        self._sync_single_master_anndata(adapter)

        if not ctx.state.markers and adapter.markers:
            ctx.state.markers = adapter.markers
            # Table markers are a placeholder: image loads must still probe the real channel panel.
            ctx.state._markers_from_annotation_only = True
            if hasattr(ctx, "segmentation_panel") and ctx.segmentation_panel is not None:
                ctx.segmentation_panel.update_channel_dropdowns(ctx.state.markers)

        self._populate_celltype_combos(adapter)

        if not getattr(ctx.state, "file_map", None):
            anno_samples: List[str] = []
            if "Image" in ctx.state.master_df.columns:
                seen_samples: set[str] = set()
                for raw_s in ctx.state.master_df["Image"].dropna():
                    s_clean = str(raw_s).strip()
                    if s_clean and s_clean.lower() not in _NULL_STRINGS and s_clean not in seen_samples:
                        seen_samples.add(s_clean)
                        anno_samples.append(s_clean)
            elif not ctx.state.master_df.empty:
                stem = Path(file_path).stem.strip()
                if stem:
                    anno_samples.append(stem)

            if anno_samples:
                cw_list = getattr(ctx, "control_widget", None)
                if cw_list is not None and hasattr(cw_list, "update_sample_list"):
                    cw_list.update_sample_list(anno_samples)
                comp_list = getattr(ctx, "comparison_widget", None)
                if comp_list is not None and hasattr(comp_list, "update_sample_list"):
                    comp_list.update_sample_list(anno_samples)
                sp_list = getattr(ctx, "segmentation_panel", None)
                if sp_list is not None and hasattr(sp_list, "sync_sample_scope"):
                    sp_list.sync_sample_scope(anno_samples)
                if not getattr(ctx.state, "current_sample_name", None):
                    ctx.state.current_sample_name = anno_samples[0]

        if hasattr(ctx, "control_widget") and hasattr(ctx.control_widget, "lbl_annotation"):
            ctx.control_widget.lbl_annotation.setText(Path(file_path).name)
        if hasattr(ctx, "comparison_widget") and hasattr(ctx.comparison_widget, "lbl_annotation"):
            ctx.comparison_widget.lbl_annotation.setText(Path(file_path).name)

        has_canvas_samples = bool(
            getattr(ctx.state, "sample_layers_map", None)
            or getattr(ctx.state, "mosaic_core_slots", None)
        )
        cw = getattr(ctx, "control_widget", None)
        raw_ref = (
            cw.combo_ref.currentText().strip()
            if cw is not None and hasattr(cw, "combo_ref")
            else ""
        )
        has_pheno_col = bool(
            raw_ref
            and raw_ref != NO_PHENOTYPE_COLUMN_PLACEHOLDER
            and raw_ref in adapter.normalised.columns
        )
        if (
            has_pheno_col
            and has_canvas_samples
            and hasattr(ctx, "multi_sample_svc")
            and ctx.multi_sample_svc is not None
        ):
            ctx.multi_sample_svc.update_phenotypes_on_canvas()

        ref_col = raw_ref if has_pheno_col else "cell_type"
        if hasattr(ctx.state, "selected_phenotype_col"):
            ctx.state.selected_phenotype_col = ref_col
        markers = list(getattr(ctx.state, "markers", None) or adapter.markers or [])
        sample_layers_map = getattr(ctx.state, "sample_layers_map", {}) or {}
        cur_sample = getattr(ctx.state, "current_sample_name", None)
        selected_s = list(sample_layers_map.keys()) or ([cur_sample] if cur_sample else [])
        is_state_cal = bool(getattr(ctx.state, "scale_calibrated", False))
        if is_state_cal:
            scale_val = (
                float(cw.spin_scale.value())
                if cw is not None and hasattr(cw, "spin_scale")
                else float(getattr(ctx.state, "scale_factor", 1.0) or 1.0)
            )
            if not np.isfinite(scale_val) or scale_val <= 0.0:
                scale_val = 1.0
        else:
            scale_val = 1.0

        expr_w = getattr(ctx, "expression_widget", None) or getattr(ctx, "marker_widget", None)
        if expr_w is not None and hasattr(expr_w, "set_data"):
            expr_w.set_data(
                df=adapter.normalised,
                markers=markers,
                celltype_col=ref_col,
                selected_samples=selected_s,
            )
        pp = getattr(ctx, "phenotyper_panel", None)
        if pp is not None and hasattr(pp, "set_data"):
            pp.set_data(
                df=adapter.normalised,
                markers=markers,
            )
        ap = getattr(ctx, "analyzer_panel", None)
        if ap is not None and hasattr(ap, "set_data"):
            ap.set_data(
                df=adapter.normalised,
                markers=markers,
                celltype_col=ref_col,
                scale_factor=scale_val if is_state_cal else None,
                scale_calibrated=True if is_state_cal else None,
                ctx=ctx,
            )

        n_samples = (
            int(adapter.normalised["Image"].nunique())
            if "Image" in adapter.normalised.columns
            else 1
        )
        iris_log(
            "IRIS-Viewer",
            "Annotation",
            f"Loaded {len(adapter.normalised):,} cells across {n_samples} sample(s) "
            f"from {Path(file_path).name}.",
        )

        if show_dialog:
            QMessageBox.information(
                ctx.control_widget, "Annotation Loaded",
                f"Loaded {len(adapter.normalised):,} cells from {Path(file_path).name}.\n"
                f"Markers detected: {', '.join(adapter.markers[:8])}"
                f"{'…' if len(adapter.markers) > 8 else ''}\n"
                f"Samples: {adapter.normalised['Image'].nunique():,}"
                if "Image" in adapter.normalised.columns else "",
            )

    def load_annotation_file(
        self,
        file_path: str,
        show_dialog: bool = True,
        *,
        async_load: bool = False,
        on_finished: Optional[Callable[[Any], None]] = None,
    ) -> Optional[Any]:
        """Parse *file_path* via ``IrisDataAdapter`` and populate downstream panels."""
        if async_load:
            return self.load_annotation_file_async(
                file_path, show_dialog=show_dialog, on_finished=on_finished
            )
        coord_units, cal_mpp = self._resolve_load_params()
        try:
            adapter = IrisDataAdapter.from_file(
                file_path,
                coordinate_units=coord_units,
                microns_per_pixel=cal_mpp,
            )
        except Exception as exc:
            self._handle_load_error(exc, file_path, show_dialog)
            return None
        self._apply_loaded_adapter(adapter, file_path, show_dialog=show_dialog)
        if on_finished is not None:
            on_finished(adapter)
        return adapter

    def load_annotation_file_async(
        self,
        file_path: str,
        show_dialog: bool = True,
        on_finished: Optional[Callable[[Any], None]] = None,
    ) -> Optional[Any]:
        """Load *file_path* on a Napari background ``@thread_worker`` when a Qt loop is active."""
        coord_units, cal_mpp = self._resolve_load_params()
        try:
            has_qt_app = QApplication.instance() is not None
        except Exception:
            has_qt_app = False

        if not has_qt_app:
            return self.load_annotation_file(
                file_path,
                show_dialog=show_dialog,
                async_load=False,
                on_finished=on_finished,
            )

        try:
            from napari.qt.threading import thread_worker
        except Exception:
            return self.load_annotation_file(
                file_path,
                show_dialog=show_dialog,
                async_load=False,
                on_finished=on_finished,
            )

        @thread_worker
        def _parse_worker() -> IrisDataAdapter:
            return IrisDataAdapter.from_file(
                file_path,
                coordinate_units=coord_units,
                microns_per_pixel=cal_mpp,
            )

        worker = _parse_worker()
        self._active_annotation_worker = worker

        def _on_done(adapter: IrisDataAdapter) -> None:
            self._active_annotation_worker = None
            self._apply_loaded_adapter(adapter, file_path, show_dialog=show_dialog)
            if on_finished is not None:
                on_finished(adapter)

        def _on_err(exc: BaseException) -> None:
            self._active_annotation_worker = None
            self._handle_load_error(exc, file_path, show_dialog)

        worker.returned.connect(_on_done)
        worker.errored.connect(_on_err)
        worker.start()
        return worker

    def _discover_phenotype_columns(
        self,
        df: pd.DataFrame,
        adapter: Optional[IrisDataAdapter] = None,
    ) -> List[str]:
        """Discover eligible phenotype columns on *df* without falling back to raw columns."""
        return _discover_phenotype_columns(df, adapter)

    def _populate_celltype_combos(self, adapter: Any) -> None:
        """Fill the Cell Phenotype and Quick Curation dropdowns from *adapter* or DataFrame."""
        df = (
            adapter
            if isinstance(adapter, pd.DataFrame)
            else getattr(adapter, "normalised", None)
        )
        if not isinstance(df, pd.DataFrame):
            return
        adapter_obj = None if isinstance(adapter, pd.DataFrame) else adapter
        cols = self._discover_phenotype_columns(df, adapter_obj)
        default_col = cols[0] if cols else ""

        widgets = []
        if hasattr(self.ctx, "control_widget") and self.ctx.control_widget:
            widgets.append(self.ctx.control_widget)
        if hasattr(self.ctx, "comparison_widget") and self.ctx.comparison_widget:
            widgets.append(self.ctx.comparison_widget)

        for w in widgets:
            if hasattr(w, "combo_ref"):
                w.combo_ref.blockSignals(True)
                w.combo_ref.clear()
                if cols:
                    w.combo_ref.addItems(cols)
                    if default_col:
                        w.combo_ref.setCurrentText(default_col)
                    if hasattr(w.combo_ref, "setEnabled"):
                        w.combo_ref.setEnabled(True)
                else:
                    w.combo_ref.addItem(NO_PHENOTYPE_COLUMN_PLACEHOLDER)
                    w.combo_ref.setCurrentText(NO_PHENOTYPE_COLUMN_PLACEHOLDER)
                    if hasattr(w.combo_ref, "setEnabled"):
                        w.combo_ref.setEnabled(False)
                w.combo_ref.blockSignals(False)

        if not cols:
            for w in widgets:
                if hasattr(w, "combo_quick_type"):
                    w.combo_quick_type.blockSignals(True)
                    w.combo_quick_type.clear()
                    w.combo_quick_type.blockSignals(False)
            return

        ref_col = default_col
        if widgets and hasattr(widgets[0], "combo_ref"):
            cur_txt = str(widgets[0].combo_ref.currentText() or "").strip()
            if cur_txt and cur_txt != NO_PHENOTYPE_COLUMN_PLACEHOLDER:
                ref_col = cur_txt

        if ref_col in df.columns:
            unique_types = sorted(
                s
                for s in (
                    str(t).strip() for t in df[ref_col].dropna().unique()
                )
                if s and s.lower() not in _NULL_STRINGS
            )
            for w in widgets:
                if hasattr(w, "combo_quick_type"):
                    w.combo_quick_type.blockSignals(True)
                    w.combo_quick_type.clear()
                    w.combo_quick_type.addItems(unique_types)
                    w.combo_quick_type.blockSignals(False)
