"""Handles loading and normalizing annotation CSV/XLSX files into state.

- Parses CSV/XLSX files via ``IrisDataAdapter`` and cleans sample identifiers
- Populates phenotype dropdowns and syncs downstream expression, gating, and analyzer panels
"""
from __future__ import annotations

import types
from pathlib import Path
from typing import List, Optional

import numpy as np
import pandas as pd
from qtpy.QtWidgets import QMessageBox

from iris_common.logging import iris_log, log_warn
from iris_viewer.io.data_adapter import (
    _CELLTYPE_ALIASES,
    _COORD_X_ALIASES,
    _COORD_Y_ALIASES,
    _ID_ALIASES,
    _MORPH_COLS,
    _NULL_STRINGS,
    _SAMPLE_ALIASES,
    IrisDataAdapter,
    _clean_sample_series,
)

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
    "MAPS",
    "STELLAR",
    "ASTIR",
    "Nimbus",
    "Manual_Gate",
    "Cellular_Neighborhood",
    "leiden",
    "louvain",
    "cluster",
)

_EXCLUDED_PHENOTYPE_EXACT = (
    _COORD_X_ALIASES
    | _COORD_Y_ALIASES
    | _ID_ALIASES
    | _SAMPLE_ALIASES
    | _MORPH_COLS
    | {"dna_amount", "integrated_dna", "unnamed: 0", "index", "annotated_region"}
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
    "_nuc_",
    "_cyto_",
    "_mem_",
    "_nc_ratio",
)


def _is_phenotype_candidate_column(
    df: pd.DataFrame, col: str, marker_set_lower: set[str]
) -> bool:
    """Return True when *col* holds categorical phenotype/clustering labels."""
    cl = str(col).strip().lower()
    if cl in _EXCLUDED_PHENOTYPE_EXACT or cl in marker_set_lower or cl.startswith("unnamed"):
        return False
    if cl in {
        "cellular_neighborhood",
        "manual_gate",
        "verified_celltype",
        "cell_type",
        "group",
        "leiden",
        "louvain",
        "cluster",
        "clusters",
    }:
        return True
    if any(tok in cl for tok in _EXCLUDED_PHENOTYPE_TOKENS):
        return False
    series = df[col]
    if pd.api.types.is_bool_dtype(series) or pd.api.types.is_float_dtype(series):
        return False
    if pd.api.types.is_integer_dtype(series):
        return (
            cl in _CELLTYPE_ALIASES
            or cl in {"leiden", "louvain", "cluster", "clusters"}
            or "celltype" in cl
            or "cluster" in cl
            or "niche" in cl
        )
    return True


def _select_phenotype_columns(df: pd.DataFrame, adapter: IrisDataAdapter) -> List[str]:
    """Select and prioritize categorical phenotype columns for ``combo_ref``."""
    marker_set_lower = {str(m).strip().lower() for m in getattr(adapter, "markers", []) or []}
    eligible = [
        str(c) for c in df.columns if _is_phenotype_candidate_column(df, c, marker_set_lower)
    ]
    if not eligible:
        return [str(c) for c in df.columns]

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
        elif any(cl.startswith(p) for p in ("maps", "stellar", "astir", "nimbus")):
            rank[col] = (2, idx)
        elif cl in _CELLTYPE_ALIASES or "celltype" in cl or "phenotype" in cl:
            rank[col] = (3, idx)
        else:
            rank[col] = (4, idx)
    return sorted(eligible, key=lambda c: rank[c])


class AnnotationService:
    """Loads annotation spreadsheets and populates ``ctx.state.master_df``."""

    def __init__(self, ctx: types.SimpleNamespace) -> None:
        self.ctx = ctx

    def load_annotation_file(self, file_path: str, show_dialog: bool = True) -> None:
        """Parse *file_path* via ``IrisDataAdapter`` and populate downstream panels."""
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

        is_cal = bool(getattr(ctx.state, "scale_calibrated", False))
        cal_mpp: Optional[float] = None
        if is_cal:
            raw_mpp = (
                float(cw.spin_scale.value())
                if cw is not None and hasattr(cw, "spin_scale")
                else float(getattr(ctx.state, "scale_factor", 1.0) or 1.0)
            )
            if np.isfinite(raw_mpp) and raw_mpp > 0.0:
                cal_mpp = raw_mpp

        try:
            adapter = IrisDataAdapter.from_file(
                file_path,
                coordinate_units=coord_units,
                microns_per_pixel=cal_mpp,
            )
        except Exception as exc:
            if show_dialog:
                QMessageBox.critical(
                    ctx.control_widget,
                    "Annotation Load Error",
                    f"Failed to parse annotation file:\n{exc}",
                )
            else:
                log_warn(
                    "IRIS-Viewer",
                    "Annotation",
                    f"Failed to parse annotation file '{file_path}': {exc}",
                )
            return

        if (
            getattr(adapter, "effective_coordinate_unit", "px") == "um"
            and not getattr(adapter, "coordinates_converted_from_um", False)
        ):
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

        ctx.state.master_df = adapter.normalised
        if "Image" in ctx.state.master_df.columns:
            ctx.state.master_df["Image"] = _clean_sample_series(
                ctx.state.master_df["Image"]
            )

        ctx.state._data_adapter = adapter

        master_adata = getattr(adapter, "_adata", None)
        if not bool(getattr(ctx.state, "scale_calibrated", False)) and master_adata is not None:
            iris_uns = (getattr(master_adata, "uns", None) or {}).get("iris")
            if isinstance(iris_uns, dict) and bool(iris_uns.get("scale_calibrated", False)):
                try:
                    uns_sf = float(iris_uns.get("scale_factor", 1.0))
                except (TypeError, ValueError):
                    uns_sf = 1.0
                if np.isfinite(uns_sf) and uns_sf > 0.0:
                    if hasattr(ctx.state, "set_scale_calibration"):
                        ctx.state.set_scale_calibration(uns_sf, True)
                    else:
                        ctx.state.scale_factor = uns_sf
                        ctx.state.scale_calibrated = True
                    if cw is not None and hasattr(cw, "set_scale_calibration"):
                        cw.set_scale_calibration(uns_sf, True, emit=True)
                    elif hasattr(ctx, "image_svc") and hasattr(ctx.image_svc, "update_scale"):
                        ctx.image_svc.update_scale(uns_sf)
                    if comp is not None and hasattr(comp, "set_scale_calibration"):
                        comp.set_scale_calibration(uns_sf, True)

        if master_adata is None and hasattr(adapter, "to_anndata"):
            try:
                master_adata = adapter.to_anndata()
            except Exception:
                master_adata = None
        if hasattr(ctx.state, "master_adata"):
            ctx.state.master_adata = master_adata
        if hasattr(ctx.state, "sync_master_anndata"):
            try:
                ctx.state.sync_master_anndata()
            except Exception:
                pass

        if not ctx.state.markers and adapter.markers:
            ctx.state.markers = adapter.markers
            if hasattr(ctx, "segmentation_panel") and ctx.segmentation_panel is not None:
                ctx.segmentation_panel.update_channel_dropdowns(ctx.state.markers)

        self._populate_celltype_combos(adapter)

        if hasattr(ctx, "control_widget") and hasattr(ctx.control_widget, "lbl_annotation"):
            ctx.control_widget.lbl_annotation.setText(Path(file_path).name)
        if hasattr(ctx, "comparison_widget") and hasattr(ctx.comparison_widget, "lbl_annotation"):
            ctx.comparison_widget.lbl_annotation.setText(Path(file_path).name)

        if hasattr(ctx, "multi_sample_svc") and ctx.multi_sample_svc is not None:
            ctx.multi_sample_svc.update_phenotypes_on_canvas()

        cw = getattr(ctx, "control_widget", None)
        ref_col = (
            cw.combo_ref.currentText().strip()
            if cw is not None and hasattr(cw, "combo_ref")
            else "cell_type"
        ) or "cell_type"
        if hasattr(ctx.state, "selected_phenotype_col"):
            ctx.state.selected_phenotype_col = ref_col
        markers = list(getattr(ctx.state, "markers", None) or adapter.markers or [])
        sample_layers_map = getattr(ctx.state, "sample_layers_map", {}) or {}
        cur_sample = getattr(ctx.state, "current_sample_name", None)
        selected_s = list(sample_layers_map.keys()) or ([cur_sample] if cur_sample else [])
        if bool(getattr(ctx.state, "scale_calibrated", False)):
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
                scale_factor=scale_val,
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

    def _populate_celltype_combos(self, adapter: IrisDataAdapter) -> None:
        """Fill the Cell Phenotype and Quick Curation dropdowns from *adapter*."""
        cols = _select_phenotype_columns(adapter.normalised, adapter)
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
                w.combo_ref.addItems(cols)
                if default_col:
                    w.combo_ref.setCurrentText(default_col)
                w.combo_ref.blockSignals(False)

        ref_col = default_col
        if widgets and hasattr(widgets[0], "combo_ref"):
            ref_col = widgets[0].combo_ref.currentText() or default_col

        if ref_col in adapter.normalised.columns:
            unique_types = sorted(
                s
                for s in (
                    str(t).strip() for t in adapter.normalised[ref_col].dropna().unique()
                )
                if s and s.lower() not in _NULL_STRINGS
            )
            for w in widgets:
                if hasattr(w, "combo_quick_type"):
                    w.combo_quick_type.blockSignals(True)
                    w.combo_quick_type.clear()
                    w.combo_quick_type.addItems(unique_types)
                    w.combo_quick_type.blockSignals(False)
