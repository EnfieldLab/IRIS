"""IRIS Analyzer Unified Dockable Panel Widget.

- Combines Spatial Cell Density, Compositional Proportions and Diversity,
  Pairwise Spatial Interactions, and Cellular Neighborhoods behind a segmented
  navigation bar, shared sample scope selector, and dataset summary header.
- Coordinates sample scoping, active phenotype column selection, and scale
  calibration across all four analytics sub-panels.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import pandas as pd
from qtpy.QtCore import Signal
from qtpy.QtWidgets import (
    QComboBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSizePolicy,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

import iris_common.schema as _schema_mod
from iris_analyzer.widgets.batch_export_dialog import SpatialBatchExportDialog
from iris_analyzer.widgets.density_widget import (
    CellDensityWidget,
    _coerce_df_input,
    _resolve_state_active_adata,
    _resolve_state_active_data,
    _resolve_state_active_df,
    compute_dataset_fingerprint,
    configure_dark_comboboxes,
    resolve_spatial_canvas_context,
)
from iris_analyzer.widgets.interactions_widget import PairwiseInteractionsWidget
from iris_analyzer.widgets.neighborhoods_widget import CellularNeighborhoodsWidget
from iris_analyzer.widgets.proportion_widget import (
    CellProportionWidget,
    denominator_mode_code_from_label,
)
from iris_common.engine.statistics import infer_sample_group_map
from iris_common.logging import iris_log
from iris_common.schema import (
    CELL_ID_ALIASES,
    CELL_TYPE_ALIASES,
    SAMPLE_COL_ALIASES,
    X_COORD_ALIASES,
    Y_COORD_ALIASES,
    find_sample_column,
    resolve_data_scale_calibration,
)
from iris_common.widgets import SCOPE_ACTIVE, SCOPE_ALL, SCOPE_SELECTED, SampleScopeBar
from iris_common.widgets.theme import (
    BUTTON_SECONDARY,
    SECTION_SUBTITLE_STYLE,
    SHARED_DARK_THEME,
    apply_dark_tooltip_theme,
    create_section_card,
    segmented_nav_button_style,
)


class IrisAnalyzerPanelWidget(QWidget):
    """Unified dockable Spatial Analyzer combining 4 downstream analytics tabs."""

    subPanelChanged = Signal(int)

    def __init__(self, parent: Optional[QWidget] = None, ctx: Any = None) -> None:
        super().__init__(parent)
        self.setStyleSheet(SHARED_DARK_THEME)
        self._ctx: Any = ctx
        self._full_df: Optional[pd.DataFrame] = None
        self._source_anndata: Any = None
        self._scoped_df: Optional[pd.DataFrame] = None
        self.df: Optional[pd.DataFrame] = None
        self.batch_export_dialog: Optional[SpatialBatchExportDialog] = None
        self._all_samples: List[str] = []
        self.markers: List[str] = []
        self.celltype_col: str = "cell_type"
        self.scale_factor: float = 1.0
        self.scale_calibrated: bool = False
        self._sample_col: Optional[str] = None
        self.donor_col: Optional[str] = None
        self._donor_col_user_selected: bool = False
        self._data_fingerprint: Optional[Tuple[Any, ...]] = None
        self._image_shapes: Optional[Dict[str, Tuple[int, int]]] = None
        self.group_map: Optional[Dict[str, str]] = None

        self._build_ui()
        state = getattr(self._ctx, "state", None) if self._ctx is not None else None
        if state is not None and hasattr(state, "scale_calibrated"):
            self.set_scale_calibration(
                getattr(state, "scale_factor", 1.0),
                bool(getattr(state, "scale_calibrated", False)),
            )
        self.sync_sample_scope(emit=False)
        self._update_summary_header()

    @property
    def ctx(self) -> Any:
        return self._ctx

    @ctx.setter
    def ctx(self, value: Any) -> None:
        self._ctx = value
        for child in self._child_widgets():
            child.ctx = value
        self.sync_sample_scope(emit=False)
        if self._full_df is not None:
            self._apply_current_scope(log_change=False)
        else:
            self._update_summary_header()

    def _child_widgets(self) -> tuple:
        return (
            self.density_widget,
            self.proportion_widget,
            self.interactions_widget,
            self.neighborhoods_widget,
        )

    def _build_ui(self) -> None:
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        main_layout = QVBoxLayout(self)
        main_layout.setContentsMargins(0, 0, 0, 0)
        main_layout.setSpacing(0)

        # Top Navigation, Sample Scope & Dataset Summary Header (Control-aligned outer margins)
        top_wrap = QWidget(self)
        top_layout = QVBoxLayout(top_wrap)
        top_layout.setContentsMargins(10, 10, 10, 2)
        top_layout.setSpacing(0)

        header_box, hb = create_section_card(
            "Spatial Analyzer",
            margins=(10, 6, 10, 10),
            spacing=8,
        )

        nav_row = QHBoxLayout()
        nav_row.setSpacing(6)
        self.btn_nav_density = QPushButton("Density")
        self.btn_nav_proportions = QPushButton("Proportions")
        self.btn_nav_interactions = QPushButton("Interactions")
        self.btn_nav_neighborhoods = QPushButton("Neighborhoods")

        self.nav_buttons = [
            self.btn_nav_density,
            self.btn_nav_proportions,
            self.btn_nav_interactions,
            self.btn_nav_neighborhoods,
        ]
        for idx, btn in enumerate(self.nav_buttons):
            btn.setCheckable(True)
            btn.setMinimumHeight(28)
            btn.clicked.connect(lambda _checked, i=idx: self._switch_sub_panel(i))
            nav_row.addWidget(btn)
        self.btn_nav_density.setChecked(True)
        hb.addLayout(nav_row)

        scope_row = QHBoxLayout()
        scope_row.setSpacing(8)
        self.sample_scope_bar = SampleScopeBar(
            self,
            default_mode=SCOPE_ALL,
            label="Sample Scope:",
            compact=True,
        )
        self.sample_scope_bar.scopeChanged.connect(self._on_scope_changed)
        scope_row.addWidget(self.sample_scope_bar, 1)

        self.btn_batch_export = QPushButton("Batch Export")
        self.btn_batch_export.setStyleSheet(BUTTON_SECONDARY)
        self.btn_batch_export.setMinimumHeight(28)
        self.btn_batch_export.setToolTip(
            "Batch export spatial analysis tables, AnnData (.h5ad), and figures"
        )
        self.btn_batch_export.clicked.connect(self.open_batch_export_dialog)
        scope_row.addWidget(self.btn_batch_export)
        hb.addLayout(scope_row)

        donor_row = QHBoxLayout()
        donor_row.setSpacing(8)
        donor_row.addWidget(QLabel("Replicate:"))
        self.combo_donor_col = QComboBox()
        self.combo_donor_col.setToolTip(
            "Optional biological replicate (patient / donor) column for two-stage TMA (core -> replicate) cohort testing"
        )
        self.combo_donor_col.addItem("(Per Sample / Image)", userData=None)
        self.combo_donor_col.currentIndexChanged.connect(self._on_donor_col_changed)
        donor_row.addWidget(self.combo_donor_col, 1)
        hb.addLayout(donor_row)

        self.lbl_summary = QLabel(
            "Scope: All (0/0 samples) | No cells loaded | Type: cell_type | Scale: Uncalibrated (px)"
        )
        self.lbl_summary.setStyleSheet(SECTION_SUBTITLE_STYLE)
        self.lbl_summary.setWordWrap(True)
        hb.addWidget(self.lbl_summary)
        top_layout.addWidget(header_box)
        main_layout.addWidget(top_wrap)

        # Stacked Analytics Sub-panels
        self.stack = QStackedWidget()
        self.stack.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)

        # Index 0: Density
        self.density_widget = CellDensityWidget(self)
        self.density_widget.ctx = self._ctx
        self.density_widget.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.stack.addWidget(self.density_widget)

        # Index 1: Proportions
        self.proportion_widget = CellProportionWidget(self)
        self.proportion_widget.ctx = self._ctx
        self.proportion_widget.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.stack.addWidget(self.proportion_widget)

        # Index 2: Interactions
        self.interactions_widget = PairwiseInteractionsWidget(self, ctx=self._ctx)
        self.interactions_widget.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.stack.addWidget(self.interactions_widget)

        # Index 3: Neighborhoods
        self.neighborhoods_widget = CellularNeighborhoodsWidget(self, ctx=self._ctx)
        self.neighborhoods_widget.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.stack.addWidget(self.neighborhoods_widget)

        self.density_widget.roisChanged.connect(self._on_density_rois_changed)
        self.neighborhoods_widget.analysisCompleted.connect(self._on_neighborhoods_completed)
        if hasattr(self.neighborhoods_widget, "neighborhoodsUpdated"):
            self.neighborhoods_widget.neighborhoodsUpdated.connect(self._on_neighborhoods_updated)

        main_layout.addWidget(self.stack, 1)
        self._update_nav_styles(0)
        configure_dark_comboboxes(self)
        apply_dark_tooltip_theme()

    def _switch_sub_panel(self, idx: int) -> None:
        if idx < 0 or idx >= self.stack.count():
            return
        self.stack.setCurrentIndex(idx)
        self._update_nav_styles(idx)
        if idx == 0:
            if hasattr(self.density_widget, "_populate_canvas_celltype_combo"):
                self.density_widget._populate_canvas_celltype_combo()
            if hasattr(self.density_widget, "_update_roi_status_label"):
                self.density_widget._update_roi_status_label()
            if hasattr(self.density_widget, "_sync_mode_stack_height"):
                self.density_widget._sync_mode_stack_height()
            if hasattr(self.density_widget, "_auto_select_render_geometry") and not getattr(
                self.density_widget, "_user_selected_geometry", False
            ):
                self.density_widget._auto_select_render_geometry()
        elif idx == 1:
            if hasattr(self.proportion_widget, "sync_rois_from_context"):
                self.proportion_widget.sync_rois_from_context()
            if hasattr(self.proportion_widget, "_sync_canvas_overlay_visibility"):
                self.proportion_widget._sync_canvas_overlay_visibility()
            if hasattr(self.proportion_widget, "_auto_select_render_geometry") and not getattr(
                self.proportion_widget, "_user_selected_geometry", False
            ):
                self.proportion_widget._auto_select_render_geometry()
        elif idx == 2:
            if hasattr(self.interactions_widget, "_sync_overlay_controls"):
                self.interactions_widget._sync_overlay_controls()
            if hasattr(self.interactions_widget, "_auto_select_shell_geometry") and not getattr(
                self.interactions_widget, "_user_selected_geometry", False
            ):
                self.interactions_widget._auto_select_shell_geometry()
        elif idx == 3:
            if hasattr(self.neighborhoods_widget, "_refresh_phenotype_colors"):
                self.neighborhoods_widget._refresh_phenotype_colors()
            if hasattr(self.neighborhoods_widget, "_auto_select_render_geometry") and not getattr(
                self.neighborhoods_widget, "_user_selected_geometry", False
            ):
                self.neighborhoods_widget._auto_select_render_geometry()
        self.subPanelChanged.emit(idx)

    def switch_tab(self, idx: int) -> None:
        """Programmatically switch to sub-panel *idx* (0..3)."""
        self._switch_sub_panel(idx)

    def _update_nav_styles(self, active_idx: int) -> None:
        for i, btn in enumerate(self.nav_buttons):
            btn.blockSignals(True)
            btn.setChecked(i == active_idx)
            btn.blockSignals(False)
            btn.setStyleSheet(segmented_nav_button_style(i == active_idx))

    def _collect_samples_from_data_and_ctx(self) -> Tuple[List[str], List[str]]:
        """Collect total available sample IDs and active canvas sample IDs."""
        all_candidates: List[str] = []
        if self._full_df is not None and not self._full_df.empty:
            s_col = (
                self._sample_col
                if (self._sample_col and self._sample_col in self._full_df.columns)
                else find_sample_column(self._full_df)
            )
            if s_col and s_col in self._full_df.columns:
                all_candidates.extend(
                    str(v).strip()
                    for v in self._full_df[s_col].dropna().unique()
                    if str(v).strip()
                )

        state = getattr(self._ctx, "state", None) if self._ctx is not None else None
        active_samples: List[str] = []
        if state is not None:
            file_map = getattr(state, "file_map", None)
            if isinstance(file_map, dict):
                all_candidates.extend(
                    str(k).strip() for k in file_map.keys() if str(k).strip()
                )

            layers_map = getattr(state, "sample_layers_map", None)
            if isinstance(layers_map, dict):
                layer_keys = [str(k).strip() for k in layers_map.keys() if str(k).strip()]
                all_candidates.extend(layer_keys)
                if len(layer_keys) > 1:
                    active_samples = layer_keys

            if not active_samples:
                cur_name = getattr(state, "current_sample_name", None)
                if cur_name and str(cur_name).strip():
                    active_samples = [str(cur_name).strip()]
                elif isinstance(layers_map, dict) and len(layers_map) == 1:
                    active_samples = [
                        str(k).strip() for k in layers_map.keys() if str(k).strip()
                    ]
                else:
                    multi = getattr(state, "multi_sample_images", None)
                    if isinstance(multi, dict) and multi:
                        active_samples = [
                            str(k).strip() for k in multi.keys() if str(k).strip()
                        ]

        all_samples = list(dict.fromkeys(all_candidates))
        return all_samples, active_samples

    def sync_sample_scope(self, *, emit: bool = False) -> None:
        """Refresh sample scope options from ``self._full_df`` and ``self._ctx``."""
        all_samples, active_samples = self._collect_samples_from_data_and_ctx()
        self._all_samples = all_samples
        self.sample_scope_bar.set_samples(all_samples, active_samples, emit=emit)

    def _sync_donor_col_options(
        self,
        df: Optional[pd.DataFrame],
        explicit_donor_col: Optional[str] = None,
    ) -> None:
        """Populate Replicate selector and auto-detect Replicate/Patient/Donor/Study_ID."""
        if not hasattr(self, "combo_donor_col"):
            return
        priority_aliases = (
            "replicate",
            "replicate_id",
            "biological_replicate",
            "study_id",
            "path_case_no",
            "donor",
            "donor_id",
            "patient",
            "patient_id",
            "subject_id",
            "subject",
        )
        all_donor_aliases = priority_aliases + (
            "case",
            "case_id",
        )
        priority_cols: List[str] = []
        extra_cols: List[str] = []
        if df is not None and isinstance(df, pd.DataFrame) and not df.empty:
            cols = [str(c) for c in df.columns]
            s_col = (
                self._sample_col
                if (self._sample_col and self._sample_col in cols)
                else find_sample_column(df)
            )
            sample_aliases = getattr(_schema_mod, "SAMPLE_ALIASES", SAMPLE_COL_ALIASES)
            pheno_list_fn = getattr(_schema_mod, "list_phenotype_columns", None)
            detected_pheno_low = set()
            if callable(pheno_list_fn):
                try:
                    detected_pheno_low = {
                        str(p).strip().lower()
                        for p in pheno_list_fn(df)
                        if str(p).strip().lower() not in all_donor_aliases
                    }
                except Exception:
                    detected_pheno_low = set()
            markers_low = {str(m).strip().lower() for m in self.markers}
            known_pheno_low = {
                a.lower() for a in CELL_TYPE_ALIASES if a.lower() != "group"
            } | {
                "manual_gate",
                "gating_phenotype",
                "predicted_celltype",
                "curated_celltype",
                "cluster",
                "clusters",
                "leiden",
                "louvain",
                "seurat_clusters",
                "cellular_neighborhood",
                "cellular_neighborhood_id",
            }
            skip_low = (
                {
                    str(s_col or "").strip().lower(),
                    str(self.celltype_col or "").strip().lower(),
                    "global_id",
                    "source_row_idx",
                    "cell_uid",
                    "annotated_region",
                    "review_notes",
                    "reviewed_round",
                    "round_num",
                    "event_idx",
                    "is_control_core",
                    "pixel_size_um",
                    "voron_x",
                    "voron_y",
                    "voron_x_px",
                    "voron_y_px",
                    "pos_x_px",
                    "pos_y_px",
                    "area",
                    "area_px2",
                    "area_um2",
                    "perimeter",
                    "nuclear_area",
                    "cyto_area",
                    "nc_area_ratio",
                    "eccentricity",
                    "solidity",
                    "circularity",
                    "elongation",
                    "compactness",
                    "extent",
                    "orientation",
                    "major_axis_length",
                    "minor_axis_length",
                    "equivalent_diameter_area",
                    "cellsize",
                    "cell_size",
                    "dilated_area",
                    "annular_area",
                }
                | {str(a).strip().lower() for a in sample_aliases}
                | {str(a).strip().lower() for a in SAMPLE_COL_ALIASES}
                | {a.lower() for a in X_COORD_ALIASES}
                | {a.lower() for a in Y_COORD_ALIASES}
                | {a.lower() for a in CELL_ID_ALIASES}
                | known_pheno_low
                | markers_low
            )

            list_meta_fn = getattr(_schema_mod, "list_sample_level_metadata_columns", None)
            if callable(list_meta_fn):
                pool_cols = [str(c) for c in list_meta_fn(df, sample_col=s_col) if str(c) in df.columns]
            else:
                pool_cols = cols

            has_sample_col = bool(s_col and s_col in df.columns)
            sample_groups = (
                df.groupby(s_col, observed=True, sort=False) if has_sample_col else None
            )
            n_samples = int(df[s_col].dropna().nunique()) if has_sample_col else 1

            valid_cols: List[str] = []
            for c in pool_cols:
                c_clean = c.strip()
                c_low = c_clean.lower()
                if (
                    not c_clean
                    or c_clean.startswith("_")
                    or c_clean == "GROUP"
                    or c_low in skip_low
                    or c in self.markers
                    or c_low.startswith(("hitl_", "qc_artifact_", "spatiallda_"))
                    or (c_low.startswith("topic_") and c_low.endswith("_prob"))
                ):
                    continue
                ser = df[c]
                if pd.api.types.is_bool_dtype(ser) or not bool(ser.notna().any()):
                    continue
                if not callable(list_meta_fn):
                    if c_low in detected_pheno_low and not has_sample_col:
                        continue
                    is_valid_int = (
                        pd.api.types.is_integer_dtype(ser)
                        and int(ser.dropna().nunique()) >= (2 if n_samples > 1 else 1)
                    )
                    if not (
                        c_low in all_donor_aliases
                        or not pd.api.types.is_numeric_dtype(ser)
                        or is_valid_int
                    ):
                        continue
                if sample_groups is not None:
                    max_per_sample = int(sample_groups[c].nunique(dropna=True).max() or 0)
                    if max_per_sample > 1:
                        continue
                elif int(ser.dropna().nunique()) > 1:
                    continue
                valid_cols.append(c)

            valid_lower = {c.strip().lower(): c for c in valid_cols}
            for alias in priority_aliases:
                matched = valid_lower.get(alias)
                if matched and matched not in priority_cols:
                    priority_cols.append(matched)
            for c in valid_cols:
                if c not in priority_cols:
                    extra_cols.append(c)

        candidates = priority_cols + extra_cols
        target_col: Optional[str] = None
        if explicit_donor_col and explicit_donor_col in candidates:
            target_col = explicit_donor_col
            self._donor_col_user_selected = False
        elif explicit_donor_col is not None and str(explicit_donor_col).strip() in (
            str(c) for c in (df.columns if df is not None else [])
        ):
            target_col = str(explicit_donor_col).strip()
            candidates.insert(0, target_col)
            self._donor_col_user_selected = False
        elif self._donor_col_user_selected and self.donor_col in candidates:
            target_col = self.donor_col
        elif not self._donor_col_user_selected and priority_cols:
            target_col = priority_cols[0]

        prev_blk = self.combo_donor_col.blockSignals(True)
        try:
            self.combo_donor_col.clear()
            self.combo_donor_col.addItem("(Per Sample / Image)", userData=None)
            for col in candidates:
                self.combo_donor_col.addItem(col, userData=col)
            if target_col is not None:
                idx = self.combo_donor_col.findData(target_col)
                self.combo_donor_col.setCurrentIndex(idx if idx >= 0 else 0)
            else:
                self.combo_donor_col.setCurrentIndex(0)
            self.donor_col = self.combo_donor_col.currentData()
        finally:
            self.combo_donor_col.blockSignals(prev_blk)

    def _on_donor_col_changed(self, _index: int = 0) -> None:
        self.donor_col = self.combo_donor_col.currentData()
        self._donor_col_user_selected = True
        self._apply_current_scope(log_change=False, markers_updated=False)

    def _on_scope_changed(self, _mode: str, _resolved: list) -> None:
        self._apply_current_scope(log_change=True, markers_updated=False)

    def _apply_current_scope(
        self,
        *,
        log_change: bool = True,
        markers_updated: bool = False,
    ) -> None:
        """Filter ``_full_df`` by current scope and propagate to all 4 sub-panels."""
        self._scoped_df = self.sample_scope_bar.filter_dataframe(self._full_df)
        self.df = self._scoped_df
        self._data_fingerprint = compute_dataset_fingerprint(
            self._scoped_df,
            self.celltype_col,
            sample_col=self._sample_col,
            donor_col=self.donor_col,
            scale_factor=self.scale_factor,
            scale_calibrated=self.scale_calibrated,
            group_map=self.group_map,
        )

        mode = self.sample_scope_bar.get_scope_mode()
        resolved = self.sample_scope_bar.resolve_samples()

        for child in self._child_widgets():
            if hasattr(child, "set_sample_scope"):
                child.set_sample_scope(mode, resolved, self._all_samples)
            if hasattr(child, "set_scale_calibration"):
                child.set_data(
                    self._scoped_df,
                    markers=self.markers if markers_updated else None,
                    celltype_col=self.celltype_col,
                    scale_factor=self.scale_factor,
                    ctx=self._ctx,
                    scale_calibrated=self.scale_calibrated,
                    sample_col=self._sample_col,
                    donor_col=self.donor_col,
                    image_shapes=self._image_shapes,
                    group_map=self.group_map,
                )
            else:
                child.set_data(
                    self._scoped_df,
                    markers=self.markers if markers_updated else None,
                    celltype_col=self.celltype_col,
                    scale_factor=self.scale_factor,
                    ctx=self._ctx,
                    sample_col=self._sample_col,
                    donor_col=self.donor_col,
                    image_shapes=self._image_shapes,
                    group_map=self.group_map,
                )

        self._update_summary_header()

        if log_change and (self._full_df is not None or self._all_samples):
            n_cells = len(self._scoped_df) if self._scoped_df is not None else 0
            n_total = len(self._all_samples)
            iris_log(
                "IRIS-Analyzer",
                "Scope",
                f"{mode}: {len(resolved)}/{n_total} sample(s), {n_cells:,} cells.",
                flush=True,
            )

    def set_scale_calibration(self, scale_factor: float, calibrated: bool) -> None:
        """Update physical scale calibration (µm/px) across the panel and spatial sub-tabs."""
        sf = float(scale_factor) if (scale_factor is not None and float(scale_factor) > 0) else 1.0
        is_cal = bool(calibrated and sf > 0)
        self.scale_factor = sf
        self.scale_calibrated = is_cal

        for child in self._child_widgets():
            if child is not None and hasattr(child, "set_scale_calibration"):
                child.set_scale_calibration(sf, is_cal)

        self._update_summary_header()

    def _on_density_rois_changed(self, _rois: list) -> None:
        if hasattr(self.proportion_widget, "sync_rois_from_context"):
            self.proportion_widget.sync_rois_from_context()

    @staticmethod
    def _merge_neighborhood_columns(
        target_df: Optional[pd.DataFrame],
        updated_df: Optional[pd.DataFrame],
        new_cols: Sequence[str],
    ) -> Optional[pd.DataFrame]:
        if target_df is None or updated_df is None or target_df.empty or updated_df.empty or not new_cols:
            return target_df
        out = target_df.copy()
        if len(out) == len(updated_df) and out.index.equals(updated_df.index):
            for col in new_cols:
                out[col] = updated_df[col].to_numpy()
            return out
        if len(updated_df) <= len(out) and updated_df.index.isin(out.index).all():
            for col in new_cols:
                if col not in out.columns:
                    out[col] = pd.NA
                out.loc[updated_df.index, col] = updated_df[col].to_numpy()
            return out
        s_col = find_sample_column(updated_df)
        if s_col and s_col in out.columns and s_col in updated_df.columns:
            for sname in updated_df[s_col].astype(str).unique():
                sub_new = updated_df[updated_df[s_col].astype(str) == str(sname)]
                mask = out[s_col].astype(str) == str(sname)
                if int(mask.sum()) == len(sub_new) and len(sub_new) > 0:
                    for col in new_cols:
                        if col not in out.columns:
                            out[col] = pd.NA
                        out.loc[mask, col] = sub_new[col].to_numpy()
        return out

    def _on_neighborhoods_updated(
        self,
        updated_df: Any,
        niche_metadata: Optional[dict] = None,
    ) -> None:
        """Merge CN / Spatial-LDA columns live into state, AnnData, combo_ref, and Expression."""
        coerced = _coerce_df_input(updated_df)
        if coerced is None or coerced.empty:
            return
        new_cols = [
            c
            for c in coerced.columns
            if c in ("Cellular_Neighborhood", "Cellular_Neighborhood_ID")
            or c.startswith("SpatialLDA_")
            or (c.startswith("Topic_") and c.endswith("_Prob"))
        ]
        if not new_cols:
            return

        self._full_df = self._merge_neighborhood_columns(self._full_df, coerced, new_cols)
        self._scoped_df = self._merge_neighborhood_columns(self._scoped_df, coerced, new_cols)
        self.df = self._scoped_df
        for child in (self.density_widget, self.proportion_widget, self.interactions_widget):
            child_df = getattr(child, "df", None)
            if child_df is not None and not child_df.empty:
                child.df = self._merge_neighborhood_columns(child_df, coerced, new_cols)

        ctx = self._ctx
        state = getattr(ctx, "state", None) if ctx is not None else None
        s_col = find_sample_column(coerced)
        if state is not None:
            if getattr(state, "master_df", None) is not None:
                state.master_df = self._merge_neighborhood_columns(
                    state.master_df, coerced, new_cols
                )
                if callable(getattr(state, "sync_master_anndata", None)):
                    state.sync_master_anndata()
            if getattr(state, "current_mapped_df", None) is not None:
                state.current_mapped_df = self._merge_neighborhood_columns(
                    state.current_mapped_df, coerced, new_cols
                )
            if getattr(state, "features_df", None) is not None:
                state.features_df = self._merge_neighborhood_columns(
                    state.features_df, coerced, new_cols
                )
                if callable(getattr(state, "sync_features_anndata", None)):
                    state.sync_features_anndata()
            resolved_dfs = getattr(state, "resolved_dfs", None)
            if isinstance(resolved_dfs, dict) and s_col and s_col in coerced.columns:
                for sname, sdf in list(resolved_dfs.items()):
                    if isinstance(sdf, pd.DataFrame) and not sdf.empty:
                        sub_new = coerced[coerced[s_col].astype(str) == str(sname)]
                        if len(sub_new) == len(sdf):
                            for col in new_cols:
                                sdf[col] = sub_new[col].to_numpy()

        last_cn_res = getattr(self.neighborhoods_widget, "last_result", None)
        seen_adatas: set[int] = set()
        for ad_cand in (
            self._source_anndata,
            _resolve_state_active_adata(state),
            getattr(state, "master_adata", None) if state is not None else None,
            getattr(state, "features_adata", None) if state is not None else None,
        ):
            if ad_cand is None or id(ad_cand) in seen_adatas or not hasattr(ad_cand, "obs"):
                continue
            seen_adatas.add(id(ad_cand))
            if len(ad_cand) == len(coerced):
                for col in new_cols:
                    ad_cand.obs[col] = coerced[col].to_numpy()
                if last_cn_res is not None and callable(getattr(last_cn_res, "write_to_anndata", None)):
                    try:
                        last_cn_res.write_to_anndata(ad_cand)
                    except Exception:
                        pass
            elif isinstance(ad_cand.obs, pd.DataFrame) and not ad_cand.obs.empty:
                merged_obs = self._merge_neighborhood_columns(ad_cand.obs, coerced, new_cols)
                if merged_obs is not None:
                    for col in new_cols:
                        if col in merged_obs.columns:
                            ad_cand.obs[col] = merged_obs[col].to_numpy()

        meta_map = niche_metadata
        if meta_map is None and hasattr(self.neighborhoods_widget, "niche_metadata"):
            meta_map = self.neighborhoods_widget.niche_metadata
        cn_colors: dict[str, str] = {}
        if isinstance(meta_map, dict):
            for info in meta_map.values():
                if isinstance(info, dict):
                    cname = str(info.get("name", "")).strip()
                    chex = str(info.get("color", "")).strip()
                    if cname and chex:
                        cn_colors[cname] = chex
                        cn_colors[cname.lower()] = chex

        if cn_colors:
            if state is not None and isinstance(getattr(state, "celltype_colors", None), dict):
                state.celltype_colors.update(cn_colors)
            color_svc = getattr(ctx, "color_svc", None) if ctx is not None else None
            if color_svc is not None and isinstance(getattr(color_svc, "celltype_colors", None), dict):
                color_svc.celltype_colors.update(cn_colors)
            ms_svc = getattr(ctx, "multi_sample_svc", None) if ctx is not None else None
            if ms_svc is not None and isinstance(getattr(ms_svc, "CELLTYPE_COLORS", None), dict):
                ms_svc.CELLTYPE_COLORS.update(cn_colors)

        if ctx is not None and "Cellular_Neighborhood" in coerced.columns:
            for widget in (
                getattr(ctx, "control_widget", None),
                getattr(ctx, "comparison_widget", None),
            ):
                combo = getattr(widget, "combo_ref", None) if widget is not None else None
                if combo is not None and combo.findText("Cellular_Neighborhood") == -1:
                    prev_idx = combo.currentIndex()
                    prev_blk = combo.blockSignals(True)
                    try:
                        p_idx = combo.findText("(No Phenotype Column)")
                        if isinstance(p_idx, int) and p_idx >= 0 and hasattr(combo, "removeItem"):
                            combo.removeItem(p_idx)
                            prev_idx = -1
                        combo.addItem("Cellular_Neighborhood")
                        if prev_idx >= 0:
                            combo.setCurrentIndex(prev_idx)
                        if hasattr(combo, "setEnabled"):
                            combo.setEnabled(True)
                    finally:
                        combo.blockSignals(prev_blk)

            expr_w = getattr(ctx, "expression_widget", None)
            if expr_w is not None and hasattr(expr_w, "set_data"):
                expr_df = None
                active_state_df = _resolve_state_active_df(state)
                if isinstance(active_state_df, pd.DataFrame) and not active_state_df.empty:
                    expr_df = active_state_df
                if expr_df is None:
                    expr_df = (
                        self._full_df
                        if self._full_df is not None and not self._full_df.empty
                        else coerced
                    )
                expr_w.set_data(df=expr_df)

        self._update_summary_header()

    def _on_neighborhoods_completed(self, result: Any) -> None:
        updated_df = getattr(result, "updated_df", None)
        niche_meta = getattr(self.neighborhoods_widget, "niche_metadata", None)
        self._on_neighborhoods_updated(updated_df, niche_meta)

    def set_data(
        self,
        df: Optional[Any],
        markers: Optional[Sequence[str]] = None,
        celltype_col: str = "cell_type",
        scale_factor: Optional[float] = None,
        ctx: Any = None,
        scale_calibrated: Optional[bool] = None,
        sample_col: Optional[str] = None,
        donor_col: Optional[str] = None,
        image_shapes: Optional[Dict[str, Tuple[int, int]]] = None,
        group_map: Optional[Dict[str, str]] = None,
    ) -> None:
        """Propagate dataset or AnnData, markers, phenotype column, scale, and context to all 4 sub-panels."""
        if ctx is not None:
            self._ctx = ctx
        self._sample_col = (
            str(sample_col).strip()
            if (sample_col is not None and str(sample_col).strip())
            else None
        )
        self._image_shapes = dict(image_shapes) if image_shapes is not None else None
        self.group_map = dict(group_map) if group_map is not None else None
        if df is None and self._ctx is not None and getattr(self._ctx, "state", None) is not None:
            df = _resolve_state_active_data(self._ctx.state)

        self._source_anndata = (
            df
            if (df is not None and not isinstance(df, pd.DataFrame) and hasattr(df, "obs") and hasattr(df, "X"))
            else None
        )
        self._full_df = _coerce_df_input(df)
        if markers is not None:
            self.markers = list(markers)
        self.celltype_col = celltype_col or "cell_type"

        eff_ctx = ctx if ctx is not None else self._ctx
        ctx_state = getattr(eff_ctx, "state", None) if eff_ctx is not None else None
        sf, is_cal, _ = resolve_data_scale_calibration(
            df,
            scale_factor=scale_factor,
            scale_calibrated=scale_calibrated,
        )
        if not is_cal and scale_calibrated is None:
            if scale_factor is None:
                if ctx_state is not None and hasattr(ctx_state, "scale_calibrated"):
                    sf = float(getattr(ctx_state, "scale_factor", 1.0) or 1.0)
                    is_cal = bool(ctx_state.scale_calibrated)
                else:
                    sf, is_cal = float(self.scale_factor), bool(self.scale_calibrated)
            elif ctx_state is not None and bool(getattr(ctx_state, "scale_calibrated", False)):
                if abs(sf - float(getattr(ctx_state, "scale_factor", 1.0) or 1.0)) <= 1e-12:
                    is_cal = True

        self.set_scale_calibration(sf, is_cal)

        self._sync_donor_col_options(self._full_df, explicit_donor_col=donor_col)
        self.sync_sample_scope(emit=False)
        is_scoped = self.sample_scope_bar.get_scope_mode() != SCOPE_ALL
        self._apply_current_scope(
            log_change=bool(is_scoped and self._full_df is not None and not self._full_df.empty),
            markers_updated=(markers is not None),
        )

    def open_batch_export_dialog(self) -> SpatialBatchExportDialog:
        """Open or focus the spatial batch export dialog configured for active cohort scope."""
        data_for_export: Any = (
            self._scoped_df
            if (self._scoped_df is not None and not self._scoped_df.empty)
            else self._full_df
        )
        state = getattr(self._ctx, "state", None) if self._ctx is not None else None
        is_all_scope = self.sample_scope_bar.get_scope_mode() == SCOPE_ALL
        if is_all_scope and self._scoped_df is not None:
            active_adata = _resolve_state_active_adata(state)
            if (
                self._source_anndata is not None
                and len(self._source_anndata) == len(self._scoped_df)
            ):
                data_for_export = self._source_anndata
            elif active_adata is not None and len(active_adata) == len(self._scoped_df):
                data_for_export = active_adata

        if hasattr(self.density_widget, "combo_area_mode"):
            cur_area_mode = self.density_widget.combo_area_mode.currentText()
            if cur_area_mode == "Viewer Boundary & QC Mask" and hasattr(
                self.density_widget, "sync_viewer_boundary_rois"
            ):
                self.density_widget.sync_viewer_boundary_rois()
            elif cur_area_mode == "Tissue QC Compartments (Annotated Regions)" and hasattr(
                self.density_widget, "sync_tissue_qc_compartment_rois"
            ):
                self.density_widget.sync_tissue_qc_compartment_rois()

        raw_rois = (
            self.density_widget.current_rois()
            if hasattr(self.density_widget, "current_rois")
            else None
        )
        rois: Optional[List[Any]] = raw_rois
        if raw_rois and hasattr(self.density_widget, "_filter_rois_for_scope"):
            scoped_rois = self.density_widget._filter_rois_for_scope(raw_rois)
            rois = scoped_rois if scoped_rois else None
        elif raw_rois is not None and len(raw_rois) == 0:
            rois = None
        if rois and not self.scale_calibrated:
            from iris_analyzer.density import ROISpec

            rois = [
                ROISpec(
                    name=r.name,
                    sample=r.sample,
                    inclusion_polygons=r.inclusion_polygons,
                    exclusion_polygons=r.exclusion_polygons,
                    microns_per_pixel=1.0,
                    coordinate_unit=getattr(r, "coordinate_unit", "px"),
                )
                for r in rois
            ]
        canvas_ctx = resolve_spatial_canvas_context(
            self._ctx,
            "density",
            df=self._scoped_df if self._scoped_df is not None else self._full_df,
            scoped_samples=self.sample_scope_bar.resolve_samples(),
            default_scale=self.scale_factor,
            default_calibrated=self.scale_calibrated,
        )
        density_unit = (
            self.density_widget._current_unit_code(calibrated=self.scale_calibrated)
            if hasattr(self.density_widget, "_current_unit_code")
            else ("mm2" if self.scale_calibrated else "1e6_px2")
        )
        alpha_ratio = (
            float(self.density_widget.spin_alpha.value())
            if hasattr(self.density_widget, "spin_alpha")
            else 0.3
        )
        area_mode_txt = (
            self.density_widget.combo_area_mode.currentText().strip().lower()
            if hasattr(self.density_widget, "combo_area_mode")
            else "auto concave hull"
        )
        area_mode = (
            "image_bounds"
            if ("image_bounds" in area_mode_txt or ("bounds" in area_mode_txt and "boundary" not in area_mode_txt))
            else "auto_concave_hull"
        )

        prop_lbl = (
            self.proportion_widget.combo_denominator.currentText()
            if hasattr(self.proportion_widget, "combo_denominator")
            else "Total Cells"
        )
        proportion_mode = denominator_mode_code_from_label(prop_lbl)
        parent_subset = (
            self.proportion_widget.get_parent_subset()
            if proportion_mode == "parent_lineage"
            and hasattr(self.proportion_widget, "get_parent_subset")
            else None
        )
        include_unassigned = (
            bool(self.proportion_widget.chk_include_unassigned.isChecked())
            if hasattr(self.proportion_widget, "chk_include_unassigned")
            else False
        )
        pseudocount = (
            float(self.proportion_widget.spin_pseudocount.value())
            if hasattr(self.proportion_widget, "spin_pseudocount")
            else 1e-4
        )

        g_kwargs = (
            self.interactions_widget._current_graph_kwargs()
            if hasattr(self.interactions_widget, "_current_graph_kwargs")
            else {}
        )
        graph_mode = str(g_kwargs.get("mode", "delaunay"))
        graph_hop = int(g_kwargs.get("hop", 1))
        graph_exact_ring = bool(g_kwargs.get("exact_ring", True))
        k_neighbors = int(g_kwargs.get("k", 10))
        radius_um = float(g_kwargs.get("radius_um", 50.0))
        max_edge_um = g_kwargs.get("max_edge_um", None)
        n_permutations = (
            int(self.interactions_widget.spin_permutations.value())
            if hasattr(self.interactions_widget, "spin_permutations")
            else 200
        )
        fdr_threshold = (
            float(self.interactions_widget.spin_fdr.value())
            if hasattr(self.interactions_widget, "spin_fdr")
            else 0.05
        )
        inter_txt = ""
        if hasattr(self.interactions_widget, "combo_interaction_method"):
            inter_txt = self.interactions_widget.combo_interaction_method.currentText()
        inter_method = "classical" if "Classical" in inter_txt else "cozi"

        cn_txt = ""
        if hasattr(self.neighborhoods_widget, "combo_method"):
            cn_txt = self.neighborhoods_widget.combo_method.currentText().strip().lower()
        if "spatial" in cn_txt:
            cn_method = "spatial_lda"
            cn_window_mode = (
                "knn"
                if hasattr(self.neighborhoods_widget, "combo_lda_window")
                and self.neighborhoods_widget.combo_lda_window.currentText() == "k-NN"
                else "radius"
            )
            cn_k = (
                int(self.neighborhoods_widget.spin_lda_k.value())
                if hasattr(self.neighborhoods_widget, "spin_lda_k")
                else 10
            )
            cn_radius_um = (
                float(self.neighborhoods_widget.spin_lda_radius.value())
                if hasattr(self.neighborhoods_widget, "spin_lda_radius")
                else 50.0
            )
            cn_n_niches = (
                int(self.neighborhoods_widget.spin_mw_niches.value())
                if hasattr(self.neighborhoods_widget, "spin_mw_niches")
                else 8
            )
            cn_cluster_method = "kmeans"
            cn_leiden_resolution = 1.0
        elif "cozi" in cn_txt:
            cn_method = "cozi"
            win_t = (
                self.neighborhoods_widget.combo_cozi_window.currentText()
                if hasattr(self.neighborhoods_widget, "combo_cozi_window")
                else "k-NN"
            )
            if win_t.startswith("Delaunay"):
                cn_window_mode = "delaunay"
            elif "Radius" in win_t:
                cn_window_mode = "radius"
            else:
                cn_window_mode = "knn"
            cn_k = (
                int(self.neighborhoods_widget.spin_cozi_k.value())
                if hasattr(self.neighborhoods_widget, "spin_cozi_k")
                else 15
            )
            cn_radius_um = (
                float(self.neighborhoods_widget.spin_cozi_radius.value())
                if hasattr(self.neighborhoods_widget, "spin_cozi_radius")
                else 50.0
            )
            cn_n_niches = (
                int(self.neighborhoods_widget.spin_cozi_niches.value())
                if hasattr(self.neighborhoods_widget, "spin_cozi_niches")
                else 10
            )
            cozi_cl_txt = (
                self.neighborhoods_widget.combo_cozi_cluster.currentText().lower()
                if hasattr(self.neighborhoods_widget, "combo_cozi_cluster")
                else "kmeans"
            )
            cn_cluster_method = "leiden" if "leiden" in cozi_cl_txt else "kmeans"
            cn_leiden_resolution = (
                float(self.neighborhoods_widget.spin_cozi_resolution.value())
                if hasattr(self.neighborhoods_widget, "spin_cozi_resolution")
                else 1.0
            )
        else:
            cn_method = "moving_window"
            cn_window_mode = (
                "radius"
                if hasattr(self.neighborhoods_widget, "combo_mw_mode")
                and "Radius" in self.neighborhoods_widget.combo_mw_mode.currentText()
                else "knn"
            )
            cn_k = (
                int(self.neighborhoods_widget.spin_mw_k.value())
                if hasattr(self.neighborhoods_widget, "spin_mw_k")
                else 10
            )
            cn_radius_um = (
                float(self.neighborhoods_widget.spin_mw_radius.value())
                if hasattr(self.neighborhoods_widget, "spin_mw_radius")
                else 50.0
            )
            cn_n_niches = (
                int(self.neighborhoods_widget.spin_mw_niches.value())
                if hasattr(self.neighborhoods_widget, "spin_mw_niches")
                else 10
            )
            mw_cl_txt = (
                self.neighborhoods_widget.combo_mw_cluster.currentText().lower()
                if hasattr(self.neighborhoods_widget, "combo_mw_cluster")
                else "kmeans"
            )
            cn_cluster_method = "leiden" if "leiden" in mw_cl_txt else "kmeans"
            cn_leiden_resolution = (
                float(self.neighborhoods_widget.spin_mw_resolution.value())
                if hasattr(self.neighborhoods_widget, "spin_mw_resolution")
                else 0.5
            )

        cn_coordination_method = (
            self.neighborhoods_widget._current_coord_method()
            if hasattr(self.neighborhoods_widget, "_current_coord_method")
            else "cozi"
        )
        cn_include_self = (
            bool(self.neighborhoods_widget.chk_mw_include_self.isChecked())
            if hasattr(self.neighborhoods_widget, "chk_mw_include_self")
            else True
        )
        lda_n_topics = (
            int(self.neighborhoods_widget.spin_lda_topics.value())
            if hasattr(self.neighborhoods_widget, "spin_lda_topics")
            else 6
        )
        lda_difference_penalty = (
            float(self.neighborhoods_widget.spin_lda_penalty.value())
            if hasattr(self.neighborhoods_widget, "spin_lda_penalty")
            else 0.25
        )
        lda_max_iters = (
            int(self.neighborhoods_widget.spin_lda_iters.value())
            if hasattr(self.neighborhoods_widget, "spin_lda_iters")
            else 35
        )
        eff_image_shapes = dict(canvas_ctx.image_shapes_by_sample or {})
        if self._image_shapes:
            eff_image_shapes.update(self._image_shapes)
        eff_group_map = (
            dict(self.group_map)
            if self.group_map is not None
            else infer_sample_group_map(
                data_for_export,
                sample_col=self._sample_col,
                cell_type_col=self.celltype_col,
            )
        )

        if self.batch_export_dialog is not None:
            self.batch_export_dialog.close()
        self.batch_export_dialog = SpatialBatchExportDialog(
            data_for_export,
            ctx=self._ctx,
            cell_type_col=self.celltype_col,
            sample_col=self._sample_col,
            scale_factor=self.scale_factor,
            scale_calibrated=self.scale_calibrated,
            rois=rois,
            image_shapes=eff_image_shapes or None,
            interaction_method=inter_method,
            cn_method=cn_method,
            density_unit=density_unit,
            alpha_ratio=alpha_ratio,
            area_mode=area_mode,
            proportion_mode=proportion_mode,
            parent_subset=parent_subset,
            pseudocount=pseudocount,
            include_unassigned=include_unassigned,
            graph_mode=graph_mode,
            graph_hop=graph_hop,
            graph_exact_ring=graph_exact_ring,
            k_neighbors=k_neighbors,
            radius_um=radius_um,
            max_edge_um=max_edge_um,
            n_permutations=n_permutations,
            fdr_threshold=fdr_threshold,
            cn_window_mode=cn_window_mode,
            cn_n_niches=cn_n_niches,
            cn_k=cn_k,
            cn_radius_um=cn_radius_um,
            cn_cluster_method=cn_cluster_method,
            cn_leiden_resolution=cn_leiden_resolution,
            cn_coordination_method=cn_coordination_method,
            cn_include_self=cn_include_self,
            lda_n_topics=lda_n_topics,
            lda_difference_penalty=lda_difference_penalty,
            lda_n_iters=None,
            lda_max_iters=lda_max_iters,
            group_map=eff_group_map,
            donor_col=self.donor_col,
            random_state=int(getattr(self.neighborhoods_widget, "random_state", 42)),
            parent=self.window(),
        )
        self.batch_export_dialog.show()
        self.batch_export_dialog.raise_()
        self.batch_export_dialog.activateWindow()
        return self.batch_export_dialog

    def open_popup_window(self) -> Any:
        """Open the Figure Studio pop-up dialog for the active analytics sub-panel."""
        cur = self.stack.currentWidget()
        if cur is not None and hasattr(cur, "open_popup_window"):
            return cur.open_popup_window()
        return None

    def _update_summary_header(self) -> None:
        mode = self.sample_scope_bar.get_scope_mode()
        mode_short = {
            SCOPE_ALL: "All",
            SCOPE_ACTIVE: "Active",
            SCOPE_SELECTED: "Selected",
        }.get(mode, mode)
        resolved = self.sample_scope_bar.resolve_samples()
        n_total = len(self._all_samples)
        n_cells = len(self._scoped_df) if self._scoped_df is not None else 0

        if self._scoped_df is not None and not self._scoped_df.empty:
            s_col = (
                self._sample_col
                if (self._sample_col and self._sample_col in self._scoped_df.columns)
                else find_sample_column(self._scoped_df)
            )
            n_df_samples = (
                int(self._scoped_df[s_col].nunique())
                if s_col and s_col in self._scoped_df.columns
                else 1
            )
            n_scoped = len(resolved) if resolved else n_df_samples
            n_denom = max(n_total, n_scoped)
            scope_txt = f"Scope: {mode_short} ({n_scoped}/{n_denom} samples) | {n_cells:,} cells"
        else:
            n_scoped = len(resolved)
            scope_txt = (
                f"Scope: {mode_short} ({n_scoped}/{n_total} samples) | No cells loaded"
                if n_total > 0
                else f"Scope: {mode_short} (0/0 samples) | No cells loaded"
            )

        scale_txt = (
            f"{self.scale_factor:.4f} \u00b5m/px"
            if self.scale_calibrated
            else "Uncalibrated (px)"
        )
        donor_txt = f" | Replicate: {self.donor_col}" if self.donor_col else ""
        self.lbl_summary.setText(
            f"{scope_txt} | Type: {self.celltype_col}{donor_txt} | Scale: {scale_txt}"
        )

    def closeEvent(self, event: Any) -> None:
        """Ensure any open Figure Studio popups and child figures close cleanly."""
        if self.batch_export_dialog is not None:
            try:
                self.batch_export_dialog.close()
            except Exception:
                pass
        for child in self._child_widgets():
            popup = getattr(child, "popup_dialog", None)
            if popup is not None:
                try:
                    popup.close()
                except Exception:
                    pass
            try:
                child.close()
            except Exception:
                pass
        super().closeEvent(event)
        return None


__all__ = ["IrisAnalyzerPanelWidget"]
