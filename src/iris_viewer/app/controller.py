"""Thin MVC coordinator for the IRIS-Viewer desktop workspace.

- Owns the napari viewer, dock widgets, shared ``AppContext``, and Qt signals
- Delegates domain work to ``app/services/`` (image, batch, review, curation, multi-sample)
"""
from __future__ import annotations

import copy
import gc
import json
import os
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import matplotlib.colors as mcolors
import napari
import numpy as np
import pandas as pd
from napari.qt import thread_worker
from napari.utils.colormaps import Colormap
from qtpy.QtCore import QObject, Qt, QTimer
from qtpy.QtGui import QMovie
from qtpy.QtWidgets import (
    QApplication,
    QDockWidget,
    QFileDialog,
    QLabel,
    QMessageBox,
    QWidget,
)

from iris_analyzer.widgets import IrisAnalyzerPanelWidget
from iris_common.logging import iris_log, log_error, log_warn
from iris_common.schema import merge_scoped_columns
from iris_common.widgets import theme as theme_mod
from iris_common.widgets.sample_scope import SCOPE_ACTIVE, SCOPE_ALL, SCOPE_SELECTED
from iris_viewer.app.services import (
    AnnotationService,
    BatchService,
    BoundaryService,
    ColorService,
    CurationService,
    ImageService,
    MultiSampleService,
    ReviewService,
)
from iris_viewer.app.services.annotation_service import NO_PHENOTYPE_COLUMN_PLACEHOLDER
from iris_viewer.app.services.image_service import (
    _discover_masks_safe,
    _labels_layer_args,
    resolve_napari_scale_bar,
    standardize_directory_samples,
)
from iris_viewer.core import (
    AppContext,
    ViewerAppState,
    get_layer_base_name,
    get_layer_sample_name,
    get_layer_type,
)
from iris_viewer.core.layers import (
    bind_napari_layer_property_sync,
    get_viewer_layer_index,
    hex_to_rgba_tuple,
    is_consolidated_centroid_layer,
    is_phenotype_labels_layer,
    layer_prop_differs,
    refresh_consolidated_centroid_layer,
    update_phenotype_labels_colormap,
)
from iris_viewer.core.state import (
    normalize_coordinate_units,
    sanitize_df_attrs_inplace,
)
from iris_viewer.engine.artifact_qc import (
    CUSTOM_COMPARTMENT_PALETTE,
    QC_CLASS_COLORS,
    QC_CLASS_VALID,
    QC_CLASSES,
    ArtifactAnnotation,
    ArtifactClassifierModel,
    RegionClassSpec,
    coerce_region_classes,
    load_artifact_classifier,
    normalize_qc_class_name,
    predict_artifact_regions,
    rasterize_manual_exclusion_annotations,
    save_artifact_classifier,
    train_artifact_classifier,
)
from iris_viewer.engine.curation import FINAL_CURATED_MASK_NAME
from iris_viewer.engine.disagreement import compute_model_disagreement
from iris_viewer.engine.feature_extraction import (
    build_extract_ring_kwargs,
    extract_cell_features,
)
from iris_viewer.engine.pipeline import (
    _DILATION_RULES,
    PipelineService,
    SegmentationSequence,
    _clamp_roi_bbox,
    _count_labels,
    _has_positive_labels,
    iter_execute_sequence,
)
from iris_viewer.io.exporters import (
    export_disagreement_map,
    export_features_csv,
    export_segmentation_mask,
)
from iris_viewer.io.loaders import (
    build_multiscale_labels_pyramid,
    deduplicate_marker_names,
    discover_sample_sources,
    discover_single_file_sample_source,
    is_subset_sample_source,
    load_existing_mask,
    load_multichannel_tiff,
    load_multichannel_tiff_pyramid,
    probe_panel_metadata,
    strip_subset_suffix,
)
from iris_viewer.io.mask_store import (
    DEFAULT_MASK_SUBDIR,
    EXCLUSION_MASK_FILENAME,
    REGION_ANNOTATIONS_FILENAME,
    discover_saved_masks_in_directory,
    export_region_annotations_file,
    get_default_mask_root,
    import_region_annotations_file,
    load_annotated_regions_mask_for_sample,
    load_exclusion_mask_for_sample,
    load_region_annotations_for_sample,
    load_saved_pipeline_mask,
    load_saved_sample_masks,
    resolve_sidecar_read_path,
    resolve_writable_mask_root,
    save_annotated_regions_mask_for_sample,
    save_exclusion_mask_for_sample,
    save_pipeline_mask_for_sample,
    save_region_annotations_for_sample,
    write_batch_segmentation_summary,
)
from iris_viewer.io.session_bundle import (
    adata_requires_h5ad,
    merge_bundle_masks_into_index,
    restore_session_bundle_post_canvas,
    restore_session_bundle_pre_canvas,
    save_session_bundle,
)
from iris_viewer.widgets import (
    ImageControlWidget,
    IrisCanvasLogoOverlay,
    IrisMarkerExpressionWidget,
    PhenotyperPanelWidget,
    SegmentationPanelWidget,
    ViewerLegendWidget,
)
from iris_viewer.widgets.legend import (
    _is_protected_legend_target,
    _is_roi_preview_target,
    _parse_pipeline_and_compartment,
)

try:
    from napari.utils.colormaps import DirectLabelColormap
except ImportError:  # pragma: no cover - fallback for older napari
    DirectLabelColormap = None


def _unpack_mask_entry(entry: Any) -> Tuple[Optional[Any], Optional[Any]]:
    """Return ``(nuclear, cytoplasm)`` masks from a pipeline dict or raw mask array."""
    if isinstance(entry, dict):
        return entry.get("nuclear"), entry.get("cytoplasm")
    return entry, None


def _resolve_state_active_df(state: Any) -> Optional[pd.DataFrame]:
    """Resolve active cohort DataFrame via ``state.get_active_df()`` or canonical fallback."""
    if state is None:
        return None
    getter = getattr(state, "get_active_df", None)
    if callable(getter):
        return getter()
    for attr in ("master_df", "features_df", "current_mapped_df"):
        cand = getattr(state, attr, None)
        if isinstance(cand, pd.DataFrame) and not cand.empty:
            return cand
    return None


def _resolve_state_active_adata(state: Any) -> Any:
    """Resolve active AnnData via ``state.get_active_adata()`` or canonical fallback."""
    if state is None:
        return None
    getter = getattr(state, "get_active_adata", None)
    if callable(getter):
        return getter()
    for attr in ("master_adata", "features_adata"):
        cand = getattr(state, attr, None)
        if cand is not None:
            return cand
    return None


def _is_mask_pipeline_entry(val: Any) -> bool:
    """Return True when *val* is a batch/segmentation pipeline mask entry rather than scalar stats."""
    if isinstance(val, dict):
        return any(k in val for k in ("nuclear", "cytoplasm", "saved_path"))
    return hasattr(val, "shape") and hasattr(val, "dtype")


def _same_mask(a: Any, b: Any) -> bool:
    """Return True when two optional label masks hold identical pixels."""
    if a is None or b is None or a is b:
        return a is b
    return getattr(a, "shape", None) == getattr(b, "shape", None) and bool(
        np.array_equal(np.asarray(a), np.asarray(b))
    )


def _update_feature_panel_cytoplasm_awareness(
    ctrl: Any, active_method: Optional[str] = None
) -> None:
    """Notify ``feature_panel.set_has_cytoplasm_mask`` whenever mask source or sample changes."""
    fp = getattr(ctrl, "feature_panel", None)
    set_fn = getattr(fp, "set_has_cytoplasm_mask", None) if fp is not None else None
    if not callable(set_fn):
        return
    state = getattr(ctrl, "state", None)
    if state is None:
        set_fn(False)
        return
    method = (
        str(active_method or "").strip()
        or (
            str(fp.get_selected_mask_source() or "").strip()
            if hasattr(fp, "get_selected_mask_source")
            else ""
        )
        or str(getattr(state, "active_segmentation_method", "") or "").strip()
    )
    has_cyto = False
    seg_res = getattr(state, "segmentation_results", None) or {}
    if method and method in seg_res:
        _n, c_arr = _unpack_mask_entry(seg_res[method])
        has_cyto = _has_positive_labels(c_arr)
    elif method:
        for b_entry in (getattr(state, "batch_results", None) or {}).values():
            if isinstance(b_entry, dict) and method and method in b_entry:
                _bn, bc = _unpack_mask_entry(b_entry[method])
                if _has_positive_labels(bc):
                    has_cyto = True
                    break
        if not has_cyto and method:
            m_root = getattr(state, "saved_masks_dir", None)
            if m_root is not None and Path(m_root).is_dir():
                cur_s = getattr(state, "current_sample_name", None)
                saved_idx = getattr(state, "saved_mask_index", None) or {}
                cand_samples = [cur_s] if cur_s else []
                cand_samples.extend(s for s in saved_idx.keys() if s != cur_s)
                for s_name in cand_samples:
                    if not s_name:
                        continue
                    mf_path = Path(m_root) / str(s_name) / "manifest.json"
                    if mf_path.is_file():
                        try:
                            with open(mf_path, "r", encoding="utf-8") as fh:
                                mf = json.load(fh)
                            p_meta = (mf.get("pipelines") or {}).get(method)
                            if isinstance(p_meta, dict) and "has_cytoplasm" in p_meta:
                                has_cyto = bool(p_meta["has_cytoplasm"])
                                break
                        except Exception:
                            pass
    # 2-channel "<sample>_mask.tiff" loads populate only state.cytoplasm_mask
    if not has_cyto and (
        not method
        or method in ("Saved Mask", "Loaded")
        or method == getattr(state, "active_segmentation_method", None)
    ):
        has_cyto = _has_positive_labels(getattr(state, "cytoplasm_mask", None))
    set_fn(bool(has_cyto))


def _restore_secondary_features_table(
    ctrl: Any,
    restored: Any,
    raw_data: dict,
    missing_paths: List[str],
) -> None:
    """Restore companion ``session_features_table_path`` when ``master_df`` is also loaded."""
    state = getattr(ctrl, "state", None)
    if state is None:
        return
    feat_p_raw = getattr(restored, "session_features_table_path", None)
    if feat_p_raw is None:
        return
    feat_p = Path(feat_p_raw)
    if not feat_p.is_file():
        missing_paths.append(str(feat_p))
        return
    feat_cu = str(
        getattr(restored, "session_features_coord_unit", None)
        or raw_data.get("session_features_coord_unit")
        or "px"
    )
    state.session_features_table_path = feat_p
    state.session_features_coord_unit = feat_cu
    if feat_p.suffix.lower() == ".h5ad":
        from iris_common.anndata_io import anndata_to_dataframe, read_spatial_anndata

        ad = read_spatial_anndata(feat_p)
        df_feat = anndata_to_dataframe(ad)
        state.features_df = df_feat
        state.features_adata = ad
    else:
        df_feat = pd.read_parquet(feat_p)
        state.features_df = df_feat
        state.features_adata = None
        if hasattr(state, "sync_features_anndata"):
            state.sync_features_anndata()
    is_cal = bool(getattr(state, "scale_calibrated", False))
    sf = float(getattr(state, "scale_factor", 1.0) or 1.0) if is_cal else 1.0
    df_feat.attrs["scale_factor"] = sf
    df_feat.attrs["scale_calibrated"] = is_cal
    df_feat.attrs["coordinate_units"] = feat_cu
    sanitize_df_attrs_inplace(df_feat)
    fp = getattr(ctrl, "feature_panel", None)
    if fp is not None and hasattr(fp, "populate_preview"):
        fp.populate_preview(df_feat)


def _restore_session_cohort_table(
    ctrl: Any,
    restored: Any,
    raw_data: dict,
    restored_pheno_col: str,
    restored_units: str,
    missing_paths: List[str],
    *,
    refresh_canvas: bool,
) -> None:
    """Restore companion ``session_table_path`` (or legacy ``annotation_path``) into state."""
    state = getattr(ctrl, "state", None)
    if state is None:
        return
    sess_tbl_path = getattr(restored, "session_table_path", None)
    sess_tbl_src = (
        getattr(restored, "session_table_source", None)
        or raw_data.get("session_table_source")
    )
    sess_tbl_cu = str(
        getattr(restored, "session_table_coord_unit", None)
        or raw_data.get("session_table_coord_unit")
        or "px"
    )
    restored_ann_path = getattr(restored, "annotation_path", None)
    has_sess_tbl = sess_tbl_path is not None and Path(sess_tbl_path).is_file()

    if sess_tbl_path is not None and not has_sess_tbl:
        missing_paths.append(str(sess_tbl_path))

    if has_sess_tbl:
        tbl_p = Path(sess_tbl_path)
        if hasattr(state, "session_table_path"):
            state.session_table_path = tbl_p
        if hasattr(state, "session_table_source"):
            state.session_table_source = sess_tbl_src
        if hasattr(state, "session_table_coord_unit"):
            state.session_table_coord_unit = sess_tbl_cu

        is_features_source = sess_tbl_src == "features_df" or (
            sess_tbl_src != "master_df" and restored_ann_path is None
        )
        if is_features_source:
            if tbl_p.suffix.lower() == ".h5ad":
                from iris_common.anndata_io import (
                    anndata_to_dataframe,
                    read_spatial_anndata,
                )

                ad = read_spatial_anndata(tbl_p)
                df_feat = anndata_to_dataframe(ad)
                state.features_df = df_feat
                if hasattr(state, "features_adata"):
                    state.features_adata = ad
            else:
                df_feat = pd.read_parquet(tbl_p)
                state.features_df = df_feat
                if hasattr(state, "features_adata"):
                    state.features_adata = None
                if hasattr(state, "sync_features_anndata"):
                    state.sync_features_anndata()
            is_cal = bool(getattr(state, "scale_calibrated", False))
            sf = float(getattr(state, "scale_factor", 1.0) or 1.0) if is_cal else 1.0
            df_feat.attrs["scale_factor"] = sf
            df_feat.attrs["scale_calibrated"] = is_cal
            df_feat.attrs["coordinate_units"] = sess_tbl_cu
            sanitize_df_attrs_inplace(df_feat)

            fp = getattr(ctrl, "feature_panel", None)
            if fp is not None and hasattr(fp, "populate_preview"):
                fp.populate_preview(df_feat)
            ann_svc = getattr(ctrl, "annotation_svc", None)
            if ann_svc is not None and hasattr(ann_svc, "_populate_celltype_combos"):
                ann_svc._populate_celltype_combos(df_feat)
            ViewerController._apply_restored_phenotype_col(
                ctrl, restored_pheno_col, refresh_canvas=refresh_canvas
            )
            ViewerController._sync_downstream_panels(ctrl, df=df_feat)
            return

        ann_svc = getattr(ctrl, "annotation_svc", None)
        if ann_svc is not None and hasattr(ann_svc, "load_annotation_file"):
            cw = getattr(ctrl, "control_widget", None)
            comp = getattr(ctrl, "comparison_widget", None)
            for w in (cw, comp):
                if w is not None and hasattr(w, "set_coordinate_units"):
                    w.set_coordinate_units(sess_tbl_cu, emit=False)
            if hasattr(state, "set_coordinate_units"):
                state.set_coordinate_units(sess_tbl_cu)
            try:
                ann_svc.load_annotation_file(str(tbl_p), show_dialog=False)
            finally:
                if hasattr(state, "set_coordinate_units"):
                    state.set_coordinate_units(restored_units)
                for w in (cw, comp):
                    if w is not None and hasattr(w, "set_coordinate_units"):
                        w.set_coordinate_units(restored_units, emit=False)
            sanitize_df_attrs_inplace(getattr(state, "master_df", None))
            for sub_r in (getattr(state, "resolved_dfs", None) or {}).values():
                sanitize_df_attrs_inplace(sub_r)
            if restored_ann_path is not None:
                state.annotation_path = restored_ann_path
                ann_label = Path(restored_ann_path).name
                if cw is not None and hasattr(cw, "lbl_annotation"):
                    cw.lbl_annotation.setText(ann_label)
                if comp is not None and hasattr(comp, "lbl_annotation"):
                    comp.lbl_annotation.setText(ann_label)
            _restore_secondary_features_table(ctrl, restored, raw_data, missing_paths)
            ViewerController._apply_restored_phenotype_col(
                ctrl, restored_pheno_col, refresh_canvas=refresh_canvas
            )
            return

    has_ann_file = (
        restored_ann_path is not None
        and Path(restored_ann_path).is_file()
        and hasattr(ctrl, "annotation_svc")
    )
    if has_ann_file:
        ctrl.annotation_svc.load_annotation_file(
            str(restored_ann_path), show_dialog=False
        )
        _restore_secondary_features_table(ctrl, restored, raw_data, missing_paths)
        ViewerController._apply_restored_phenotype_col(
            ctrl, restored_pheno_col, refresh_canvas=refresh_canvas
        )
    elif restored_pheno_col:
        _restore_secondary_features_table(ctrl, restored, raw_data, missing_paths)
        has_df = _resolve_state_active_df(state) is not None
        ViewerController._apply_restored_phenotype_col(
            ctrl,
            restored_pheno_col,
            refresh_canvas=bool(refresh_canvas and has_df),
        )


class ViewerController:
    """Thin MVC coordinator wiring viewer docks, context, and domain services.

    - Docks control, canvas, segmentation, phenotyper, expression, analyzer, and legend panels
    - Drives pipelines, ROI preview, disagreement QC, feature extraction, and sessions
    """

    def __init__(self, *, show: bool = True) -> None:
        self._show_window: bool = bool(show)
        self.state = ViewerAppState()
        self.pipeline_service = PipelineService()
        self.added_legend_entries: set = set()
        self._active_workers: list = []
        self._preview_roi_bound: set = set()
        self._seg_errors: list[str] = []
        self._seg_total_steps: int = 0
        self._seg_completed_steps: int = 0
        self._roi_sample_offset: Tuple[float, float] = (0.0, 0.0)
        self._save_masks_to_disk: bool = False
        self._hotspot_marker_sync_timer: Optional[QTimer] = None
        self._artifact_qc_dir: Optional[Path] = None
        self._syncing_artifact_shapes: bool = False
        self._bound_artifact_shapes_layers: set[int] = set()
        self._last_propagated_scale_cal: Optional[Tuple[float, bool]] = None
        self._syncing_napari_style: bool = False
        self._welcome_hidden: bool = False
        self._syncing_sample_switch: bool = False
        self._feature_worker: Any = None
        self._feature_task_seq: int = 0
        self._disagreement_worker: Any = None
        self._disagreement_task_seq: int = 0
        self._artifact_qc_worker: Any = None
        self._artifact_qc_task_seq: int = 0
        self._bulk_removing_layers: bool = False
        self._clearing_layers: bool = False
        self._refreshing_outer_contours: bool = False

        # napari Viewer
        self.viewer = napari.Viewer(title="IRIS", show=show)
        orig_layers_clear = getattr(getattr(self.viewer, "layers", None), "clear", None)
        if callable(orig_layers_clear):

            def _wrapped_layers_clear() -> None:
                prev_clr = self._clearing_layers
                self._clearing_layers = True
                try:
                    orig_layers_clear()
                finally:
                    self._clearing_layers = prev_clr

            self.viewer.layers.clear = _wrapped_layers_clear
        fn = getattr(theme_mod, "apply_dark_tooltip_theme", None)
        if callable(fn):
            fn()
        sb = resolve_napari_scale_bar(self.viewer)
        if sb is not None:
            try:
                if hasattr(sb, "unit"):
                    sb.unit = None
                for attr, val in (
                    ("visible", False),
                    ("ticks", False),
                    ("box", False),
                    ("font_size", 26.0),
                    ("position", "bottom_left"),
                ):
                    if hasattr(sb, attr):
                        setattr(sb, attr, val)
            except AttributeError:
                pass

        # Widgets
        self.control_widget = ImageControlWidget(viewer=self.viewer)
        self.segmentation_panel = SegmentationPanelWidget()
        self.artifact_qc_panel = self.segmentation_panel.artifact_qc_panel
        self.disagreement_panel = self.segmentation_panel.disagreement_panel
        self.feature_panel = self.segmentation_panel.feature_panel
        self.phenotyper_panel = PhenotyperPanelWidget()
        self.legend_widget = ViewerLegendWidget(self.viewer)
        self.comparison_widget = self.control_widget.comparison_widget
        self.multi_sample_widget = self.comparison_widget
        self.marker_widget = IrisMarkerExpressionWidget()
        self.analyzer_panel = IrisAnalyzerPanelWidget()

        docks = {}
        for widget, name in [
            (self.control_widget, "Control"),
            (self.comparison_widget, "Canvas"),
            (self.segmentation_panel, "Segmentation"),
            (self.phenotyper_panel, "Phenotyper"),
            (self.marker_widget, "Expression"),
            (self.analyzer_panel, "Analyzer"),
        ]:
            docks[name] = self.viewer.window.add_dock_widget(widget, name=name, area="right")

        legend_dock = self.viewer.window.add_dock_widget(
            self.legend_widget, name="Legend", area="left"
        )

        self.comparison_widget.show()

        qt = self.viewer.window._qt_window

        def _get_dock_wrapper(d):
            if isinstance(d, QDockWidget):
                return d
            if hasattr(d, "parent") and isinstance(d.parent(), QDockWidget):
                return d.parent()
            return d

        control_dock = _get_dock_wrapper(docks["Control"])
        canvas_dock = _get_dock_wrapper(docks["Canvas"])
        seg_dock = _get_dock_wrapper(docks["Segmentation"])
        pheno_dock = _get_dock_wrapper(docks["Phenotyper"])
        expr_dock = _get_dock_wrapper(docks["Expression"])
        analyzer_dock = _get_dock_wrapper(docks["Analyzer"])

        qt.tabifyDockWidget(control_dock, canvas_dock)
        qt.tabifyDockWidget(canvas_dock, seg_dock)
        qt.tabifyDockWidget(seg_dock, pheno_dock)
        qt.tabifyDockWidget(pheno_dock, expr_dock)
        qt.tabifyDockWidget(expr_dock, analyzer_dock)
        control_dock.raise_()

        # Tabify Legend with napari's layer list and raise Legend active
        leg_wrapper = _get_dock_wrapper(legend_dock)
        self._legend_dock_wrapper = leg_wrapper
        self._iris_docks = {
            "Legend": leg_wrapper,
            "Control": control_dock,
            "Canvas": canvas_dock,
            "Segmentation": seg_dock,
            "Phenotyper": pheno_dock,
            "Expression": expr_dock,
            "Analyzer": analyzer_dock,
        }
        for d in qt.findChildren(QDockWidget):
            if d.windowTitle().lower() == "layer list":
                qt.tabifyDockWidget(d, leg_wrapper)
                if hasattr(leg_wrapper, "raise_"):
                    leg_wrapper.raise_()
                break

        if leg_wrapper is not None:
            try:
                if hasattr(leg_wrapper, "setMinimumWidth"):
                    leg_wrapper.setMinimumWidth(185)
                qt.resizeDocks([leg_wrapper], [260], Qt.Horizontal)
            except Exception:
                pass

        # Adjust Main Window Size
        def enforce_window_size():
            try:
                screen = qt.screen()
                if screen:
                    geom = screen.availableGeometry()
                    target_w = min(
                        geom.width(),
                        max(
                            int(geom.width() * 0.85),
                            min(qt.minimumSizeHint().width(), geom.width()),
                        ),
                    )
                    target_h = min(
                        geom.height(),
                        max(
                            int(geom.height() * 0.85),
                            min(qt.minimumSizeHint().height(), geom.height()),
                        ),
                    )
                    qt.resize(target_w, target_h)
                    qt.move(geom.center() - qt.rect().center())
                qt.showMaximized()
            except RuntimeError:
                return
            if leg_wrapper is not None:
                try:
                    if hasattr(leg_wrapper, "raise_"):
                        leg_wrapper.raise_()
                    if hasattr(leg_wrapper, "setMinimumWidth"):
                        leg_wrapper.setMinimumWidth(185)
                    qt.resizeDocks([leg_wrapper], [260], Qt.Horizontal)
                except Exception:
                    pass
            self._sync_iris_welcome_overlay()

        # Delay the resize slightly so it overrides napari's internal settings restoration
        if show:
            try:
                self._window_size_timer = QTimer(qt)
                self._window_size_timer.setSingleShot(True)
                self._window_size_timer.timeout.connect(enforce_window_size)
                self._window_size_timer.start(200)
            except TypeError:
                QTimer.singleShot(200, enforce_window_size)
        else:
            self._sync_iris_welcome_overlay()

        # Shared Context namespace
        self._ctx = AppContext(
            viewer=self.viewer,
            state=self.state,
            pipeline_service=self.pipeline_service,
            control_widget=self.control_widget,
            segmentation_panel=self.segmentation_panel,
            disagreement_panel=self.disagreement_panel,
            feature_panel=self.feature_panel,
            phenotyper_panel=self.phenotyper_panel,
            analyzer_panel=self.analyzer_panel,
            legend_widget=self.legend_widget,
            comparison_widget=self.comparison_widget,
            marker_widget=self.marker_widget,
            expression_widget=self.marker_widget,
            added_legend_entries=self.added_legend_entries,
            active_workers=self._active_workers,
            flagged_cells=[],
            current_issue_idx=-1,
        )

        # Services
        self.color_svc = ColorService(self._ctx)
        self.annotation_svc = AnnotationService(self._ctx)
        self.image_svc = ImageService(self._ctx)
        self.batch_svc = BatchService(self._ctx)
        self.review_svc = ReviewService(self._ctx)
        self.multi_sample_svc = MultiSampleService(self._ctx)
        self.curation_svc = CurationService(self._ctx)
        self.boundary_svc = BoundaryService(self._ctx)
        self._ctx.color_svc = self.color_svc
        self._ctx.annotation_svc = self.annotation_svc
        self._ctx.review_svc = self.review_svc
        self._ctx.multi_sample_svc = self.multi_sample_svc
        self._ctx.image_svc = self.image_svc
        self._ctx.curation_svc = self.curation_svc
        self._ctx.boundary_svc = self.boundary_svc
        self._ctx.batch_svc = self.batch_svc
        self._ctx.track_worker = self.track_worker
        self._ctx.sync_segmentation_sources = self._sync_segmentation_sources
        self._ctx.sync_welcome_overlay = self._sync_iris_welcome_overlay
        self._ctx.sync_downstream_panels = self._sync_downstream_panels
        self._ctx.reconcile_annotation_coordinates = (
            self._reconcile_annotation_coordinates_and_refresh
        )
        self._ctx.refresh_outer_contours = self._refresh_outer_contour_layers
        self._ctx.on_napari_layer_style_changed = self._on_napari_layer_style_changed
        self._ctx.on_directory_loaded_artifact_qc = self._on_directory_loaded_artifact_qc
        self._ctx.artifact_qc_panel = self.artifact_qc_panel
        self._ctx._has_controller_artifact_qc_sync = True
        self.legend_widget.ctx = self._ctx
        self.segmentation_panel.ctx = self._ctx
        self.artifact_qc_panel.ctx = self._ctx
        self.disagreement_panel.ctx = self._ctx
        self.feature_panel.ctx = self._ctx
        self.phenotyper_panel.ctx = self._ctx
        self.analyzer_panel.ctx = self._ctx

        orig_on_image_loaded = getattr(self.image_svc, "_on_image_loaded", None)
        if callable(orig_on_image_loaded):

            def _wrapped_on_image_loaded(
                result: tuple, sample_name: str, *args: Any, **kwargs: Any
            ) -> None:
                orig_on_image_loaded(result, sample_name, *args, **kwargs)
                if getattr(self.state, "current_sample_name", None) == sample_name:
                    self._sync_artifact_qc_canvas_for_sample(sample_name)
                    _update_feature_panel_cytoplasm_awareness(self)

            self.image_svc._on_image_loaded = _wrapped_on_image_loaded

        orig_finalize_canvas = getattr(self.multi_sample_svc, "_finalize_canvas", None)
        if callable(orig_finalize_canvas):

            def _wrapped_finalize_canvas(
                sample_names: List[str], *args: Any, **kwargs: Any
            ) -> None:
                orig_finalize_canvas(sample_names, *args, **kwargs)
                self._sync_artifact_qc_canvas_multi()

            self.multi_sample_svc._finalize_canvas = _wrapped_finalize_canvas

        orig_clear_canvas = getattr(self.multi_sample_svc, "clear_canvas", None)
        if callable(orig_clear_canvas):

            def _wrapped_clear_canvas(*args: Any, **kwargs: Any) -> None:
                saved_fdf = getattr(self.state, "features_df", None)
                saved_fad = getattr(self.state, "features_adata", None)
                saved_areas = dict(getattr(self.state, "areas_map", {}) or {})
                orig_clear_canvas(*args, **kwargs)
                self.state.features_df = saved_fdf
                if hasattr(self.state, "features_adata"):
                    self.state.features_adata = saved_fad
                if isinstance(getattr(self.state, "areas_map", None), dict):
                    self.state.areas_map.update(saved_areas)

            self.multi_sample_svc.clear_canvas = _wrapped_clear_canvas

        # Suppress default napari welcome widgets
        try:
            for top_widget in QApplication.instance().topLevelWidgets():
                for child in top_widget.findChildren(QWidget):
                    cls_name = type(child).__name__
                    if "Welcome" in cls_name or cls_name == "QtWelcomeWidget":
                        child.hide()
                        child.setVisible = lambda x: None
                    elif isinstance(child, QLabel):
                        text = child.text().lower()
                        if "napari" in text or "drag" in text or "shortcuts" in text:
                            child.hide()
                            child.setVisible = lambda x: None
        except Exception:
            pass

        # Suppress Vispy TextVisual elements for legacy napari backends
        try:
            if hasattr(self.viewer.window._qt_viewer, "canvas"):
                scene = self.viewer.window._qt_viewer.canvas.scene

                def hide_vispy_text(node):
                    if type(node).__name__ == "TextVisual":
                        text = getattr(node, "text", "").lower()
                        if "napari" in text or "drag" in text:
                            node.visible = False
                    if hasattr(node, "children"):
                        for c in node.children:
                            hide_vispy_text(c)

                hide_vispy_text(scene)
        except Exception:
            pass

        # Initialize borderless centered IRIS eye animation overlay
        canvas_native = self.viewer.window._qt_viewer.canvas.native
        canvas_parent = (
            canvas_native.parentWidget()
            if callable(getattr(canvas_native, "parentWidget", None))
            else None
        )
        self.iris_welcome = IrisCanvasLogoOverlay(
            parent=canvas_parent or canvas_native,
            target_canvas=canvas_native,
        )
        self.iris_welcome.sync_geometry_to_canvas()

        self.viewer.layers.events.removed.connect(self._on_napari_layer_removed)
        self.viewer.layers.events.inserted.connect(self._sync_iris_welcome_overlay)
        self.viewer.layers.events.removed.connect(self._sync_iris_welcome_overlay)
        sel_events = getattr(getattr(self.viewer.layers, "selection", None), "events", None)
        active_ev = getattr(sel_events, "active", None)
        if active_ev is not None and hasattr(active_ev, "connect"):
            active_ev.connect(self._on_active_layer_changed)
        for existing_lyr in getattr(self.viewer, "layers", []):
            self._bind_napari_layer_property_sync(existing_lyr)
        self.viewer.layers.events.inserted.connect(self._bind_napari_layer_property_sync)

        # Init
        self._ensure_hotspot_marker_sync_timer()
        self._configure_backend_availability()
        self._bind_control_signals()
        self._bind_segmentation_signals()
        self._bind_artifact_qc_signals()
        self._bind_disagreement_signals()
        self._bind_feature_signals()
        self._bind_multi_sample_signals()
        self._bind_curation_signals()
        self._sync_iris_welcome_overlay()
        self._propagate_scale_calibration(
            float(getattr(self.state, "scale_factor", 1.0)),
            bool(getattr(self.state, "scale_calibrated", False)),
        )
        self.iris_menubar = None
        try:
            from iris_viewer.app.menubar import install_iris_menubar_and_docks

            self.iris_menubar = install_iris_menubar_and_docks(self)
        except ImportError:
            pass

    # Configuration

    def _sync_iris_welcome_overlay(self, *_args: Any) -> None:
        """Keep Napari's welcome screen hidden and show IRIS welcome when canvas is empty."""
        viewer = getattr(self, "viewer", None)
        if viewer is None:
            return
        try:
            n_layers = len(viewer.layers)
        except Exception:
            return
        if n_layers == 0:
            self._welcome_hidden = False
        elif getattr(self, "_welcome_hidden", False):
            return

        try:
            qt_viewer = getattr(getattr(viewer, "window", None), "_qt_viewer", None)
        except RuntimeError:
            return
        canvas_native = None
        if qt_viewer is not None:
            if getattr(qt_viewer, "show_welcome_screen", False):
                try:
                    qt_viewer.show_welcome_screen = False
                except Exception:
                    pass
            welcome_widgets: list[QWidget] = []
            ww = getattr(qt_viewer, "_welcome_widget", None)
            if ww is not None:
                welcome_widgets.append(ww)
            canvas_native = getattr(getattr(qt_viewer, "canvas", None), "native", None)
            if canvas_native is not None and hasattr(canvas_native, "findChildren"):
                try:
                    for child in canvas_native.findChildren(QWidget):
                        if (
                            "Welcome" in type(child).__name__
                            and child is not getattr(self, "iris_welcome", None)
                            and child not in welcome_widgets
                        ):
                            welcome_widgets.append(child)
                except Exception:
                    pass
            for w in welcome_widgets:
                try:
                    w.hide()
                    w.lower()
                except Exception:
                    pass

        iris_welcome = getattr(self, "iris_welcome", None)
        if iris_welcome is None:
            return

        try:
            if n_layers == 0:
                if hasattr(iris_welcome, "sync_geometry_to_canvas"):
                    iris_welcome.sync_geometry_to_canvas()
                if hasattr(iris_welcome, "resume_animation"):
                    iris_welcome.resume_animation()
                else:
                    movie = getattr(iris_welcome, "_movie", None)
                    if (
                        movie is not None
                        and callable(getattr(movie, "isValid", None))
                        and movie.isValid()
                    ):
                        paused_state = getattr(
                            getattr(QMovie, "MovieState", QMovie), "Paused", QMovie.Paused
                        )
                        running_state = getattr(
                            getattr(QMovie, "MovieState", QMovie), "Running", QMovie.Running
                        )
                        if movie.state() == paused_state:
                            movie.setPaused(False)
                        elif movie.state() != running_state:
                            movie.start()
                iris_welcome.show()
                iris_welcome.raise_()
                self._welcome_hidden = False
            else:
                iris_welcome.hide()
                if hasattr(iris_welcome, "pause_animation"):
                    iris_welcome.pause_animation()
                else:
                    movie = getattr(iris_welcome, "_movie", None)
                    if (
                        movie is not None
                        and callable(getattr(movie, "isValid", None))
                        and movie.isValid()
                    ):
                        movie.setPaused(True)
                if canvas_native is not None and hasattr(canvas_native, "update"):
                    canvas_native.update()
                parent = (
                    iris_welcome.parentWidget()
                    if callable(getattr(iris_welcome, "parentWidget", None))
                    else None
                )
                if parent is not None and hasattr(parent, "update"):
                    parent.update()
                self._welcome_hidden = True
        except Exception:
            pass

    def _configure_backend_availability(self) -> None:
        self.segmentation_panel.update_available_methods(
            self.pipeline_service.get_available_methods()
        )

    # Signal Binding

    def _bind_control_signals(self) -> None:
        cw = self.control_widget
        cw.loadDirectoryTriggered.connect(self.image_svc.on_load_directory)
        if hasattr(self, "_sync_sample_scope_bars"):
            cw.loadDirectoryTriggered.connect(lambda _d: self._sync_sample_scope_bars())
        if hasattr(cw, "fileSelected") and hasattr(self.image_svc, "on_load_file"):
            cw.fileSelected.connect(self.image_svc.on_load_file)
            if hasattr(self, "_sync_sample_scope_bars"):
                cw.fileSelected.connect(lambda _f: self._sync_sample_scope_bars())
        cw.sampleSelected.connect(self._on_control_sample_selected)
        cw.loadExistingMaskTriggered.connect(self.image_svc.on_load_existing_mask)
        cw.loadExistingMaskTriggered.connect(lambda _p: self._sync_segmentation_sources())
        if hasattr(cw, "loadMaskDirectoryTriggered"):
            cw.loadMaskDirectoryTriggered.connect(self._on_load_saved_masks_requested)
        cw.loadChannelColorTriggered.connect(self._load_colors_smart)
        cw.loadCellTypeColorTriggered.connect(self.color_svc.load_celltype_colors)
        cw.scaleFactorChanged.connect(self.image_svc.update_scale)
        if hasattr(self, "_on_scale_factor_changed"):
            cw.scaleFactorChanged.connect(self._on_scale_factor_changed)
        else:
            cw.scaleFactorChanged.connect(lambda _val: self._sync_downstream_panels())
        if hasattr(cw, "scaleCalibrationChanged") and hasattr(
            self, "_on_scale_calibration_changed"
        ):
            cw.scaleCalibrationChanged.connect(self._on_scale_calibration_changed)
        if hasattr(cw, "coordinateUnitsChanged"):
            cw.coordinateUnitsChanged.connect(self._on_coordinate_units_changed)
        comp = getattr(self, "comparison_widget", None)
        if comp is not None and hasattr(comp, "coordinateUnitsChanged"):
            comp.coordinateUnitsChanged.connect(self._on_coordinate_units_changed)
        cw.viewLockToggled.connect(self._toggle_view_lock)
        cw.loadAnnotationDataTriggered.connect(self.annotation_svc.load_annotation_file)
        cw.loadAnnotationDataTriggered.connect(lambda _p: self._sync_downstream_panels())
        cw.autoSegmentTriggered.connect(self.boundary_svc.auto_segment_boundary)
        cw.saveBoundsTriggered.connect(self.boundary_svc.save_sample_boundaries)
        cw.exportMaskTriggered.connect(self._export_mask)
        cw.exportFeaturesTriggered.connect(self._export_features)
        cw.exportConfidenceTriggered.connect(self._export_confidence)
        cw.exportUpdatedPhenotypesTriggered.connect(self._export_updated_phenotypes)
        cw.batchProcessTriggered.connect(self.batch_svc.run_batch_processing)
        cw.colChanged.connect(self.multi_sample_svc.update_phenotypes_on_canvas)
        cw.colChanged.connect(self._on_phenotype_column_changed)

        if hasattr(cw, "saveSessionTriggered"):
            cw.saveSessionTriggered.connect(self._save_session)
        if hasattr(cw, "loadSessionTriggered"):
            cw.loadSessionTriggered.connect(self._load_session)
        if hasattr(cw, "computeDeviceChanged") and hasattr(
            self, "_on_compute_device_changed"
        ):
            cw.computeDeviceChanged.connect(self._on_compute_device_changed)

        lw = getattr(self, "legend_widget", None)
        if lw is not None:
            if hasattr(lw, "celltypeColorChanged"):
                lw.celltypeColorChanged.connect(self._on_legend_celltype_color_changed)
            if hasattr(lw, "chk_lock_camera") and hasattr(lw, "viewLockToggled"):
                cw.chk_lock_camera = lw.chk_lock_camera
                lw.viewLockToggled.connect(cw._on_lock_camera_toggled)
            if hasattr(lw, "resetViewRequested"):
                lw._reset_view_handled_externally = True
                lw.resetViewRequested.connect(self._on_reset_view_requested)

        ap = getattr(self, "analyzer_panel", None)
        nw = getattr(ap, "neighborhoods_widget", None) if ap is not None else None
        if nw is not None and hasattr(nw, "analysisCompleted"):
            nw.analysisCompleted.connect(self._on_neighborhoods_updated)

        pp = getattr(self, "phenotyper_panel", None)
        if pp is not None:
            for sig_name in ("phenotypesUpdated", "clustersUpdated", "gatingApplied"):
                sig = getattr(pp, sig_name, None)
                if sig is not None and hasattr(sig, "connect"):
                    sig.connect(lambda *_a: self._on_phenotyper_output_updated())
            mg = getattr(pp, "manual_gating", None)
            if mg is not None:
                for sig_name in ("phenotypesUpdated", "gateApplied"):
                    sig = getattr(mg, sig_name, None)
                    if sig is not None and hasattr(sig, "connect"):
                        sig.connect(lambda *_a: self._on_phenotyper_output_updated())

    def _on_phenotyper_output_updated(self) -> None:
        """Record newly computed phenotyping/clustering/gating column and sync panels."""
        state = getattr(self, "state", None)
        for widget in (
            getattr(self, "control_widget", None),
            getattr(self, "comparison_widget", None),
        ):
            combo = getattr(widget, "combo_ref", None) if widget is not None else None
            if combo is not None and hasattr(combo, "findText"):
                if combo.count() > 1:
                    p_idx = combo.findText(NO_PHENOTYPE_COLUMN_PLACEHOLDER)
                    if isinstance(p_idx, int) and p_idx >= 0:
                        combo.blockSignals(True)
                        combo.removeItem(p_idx)
                        combo.blockSignals(False)
                cur_txt = str(combo.currentText() or "").strip()
                if cur_txt and cur_txt != NO_PHENOTYPE_COLUMN_PLACEHOLDER and hasattr(combo, "setEnabled"):
                    combo.setEnabled(True)
        if state is not None and hasattr(state, "_replaced_phenotype_cols"):
            active_col = self._resolve_active_phenotype_col()
            if active_col:
                has_verified = any(
                    isinstance(getattr(state, attr, None), pd.DataFrame)
                    and "Verified_CellType" in getattr(state, attr).columns
                    for attr in ("master_df", "features_df", "current_mapped_df")
                )
                if has_verified or getattr(state, "verified_celltype_source_col", None):
                    state._replaced_phenotype_cols.add(active_col)
        self._sync_downstream_panels()

    def _on_legend_celltype_color_changed(self, cell_type: str, hex_color: str) -> None:
        """Sync ``Legend -> Phenotypes`` swatch edits to state and linked canvas layers."""
        ct = str(cell_type or "").strip()
        if not ct:
            return
        ct_low = ct.lower()
        if hasattr(self, "state") and hasattr(self.state, "celltype_colors"):
            self.state.celltype_colors[ct] = hex_color
            self.state.celltype_colors[ct_low] = hex_color
        if hasattr(self, "color_svc") and self.color_svc is not None:
            self.color_svc.celltype_colors[ct] = hex_color
            self.color_svc.celltype_colors[ct_low] = hex_color
            if hasattr(self.color_svc, "refresh_phenotype_linked_layers"):
                self.color_svc.refresh_phenotype_linked_layers()
        if hasattr(self, "multi_sample_svc") and self.multi_sample_svc is not None:
            self.multi_sample_svc.CELLTYPE_COLORS[ct] = hex_color
            self.multi_sample_svc.CELLTYPE_COLORS[ct_low] = hex_color
        viewer = getattr(self, "viewer", None)
        if viewer is not None:
            layer_idx = get_viewer_layer_index(viewer)
            p_cands = (
                layer_idx.get_by_base_name("Phenotypes")
                if layer_idx is not None
                else list(getattr(viewer, "layers", []))
            )
            rgba = hex_to_rgba_tuple(hex_color)
            for p_lyr in p_cands:
                if not is_phenotype_labels_layer(p_lyr):
                    continue
                p_meta = getattr(p_lyr, "metadata", None)
                if isinstance(p_meta, dict) and ct in (p_meta.get("type_to_rgba") or {}):
                    if p_meta["type_to_rgba"].get(ct) != rgba:
                        p_meta["type_to_rgba"][ct] = rgba
                        update_phenotype_labels_colormap(p_lyr, sync_visibility=True)
        self._refresh_canvas_legend()

    def _on_neighborhoods_updated(self, result: Any) -> None:
        """Persist CN / Spatial-LDA columns into state DataFrames and AnnData."""
        updated_df = getattr(result, "updated_df", None)
        if not isinstance(updated_df, pd.DataFrame) or updated_df.empty:
            return
        new_cols = [
            c
            for c in updated_df.columns
            if c in ("Cellular_Neighborhood", "Cellular_Neighborhood_ID")
            or c.startswith("SpatialLDA_")
            or (c.startswith("Topic_") and c.endswith("_Prob"))
        ]
        if not new_cols:
            return

        if getattr(self.state, "master_df", None) is not None:
            self.state.master_df = merge_scoped_columns(
                self.state.master_df, updated_df, new_cols
            )
            if hasattr(self.state, "sync_master_anndata"):
                self.state.sync_master_anndata()
        if getattr(self.state, "features_df", None) is not None:
            self.state.features_df = merge_scoped_columns(
                self.state.features_df, updated_df, new_cols
            )
            if hasattr(self.state, "sync_features_anndata"):
                self.state.sync_features_anndata()
        if getattr(self.state, "current_mapped_df", None) is not None:
            self.state.current_mapped_df = merge_scoped_columns(
                self.state.current_mapped_df, updated_df, new_cols
            )
        resolved_map = getattr(self.state, "resolved_dfs", None)
        if isinstance(resolved_map, dict):
            for r_sn, r_df in list(resolved_map.items()):
                if isinstance(r_df, pd.DataFrame) and not r_df.empty:
                    resolved_map[r_sn] = merge_scoped_columns(
                        r_df, updated_df, new_cols, target_sample=str(r_sn)
                    )

        active_df = _resolve_state_active_df(self.state)
        if (
            active_df is not None
            and "Cellular_Neighborhood" in active_df.columns
        ):
            for widget in (
                getattr(self, "control_widget", None),
                getattr(self, "comparison_widget", None),
            ):
                combo = getattr(widget, "combo_ref", None) if widget is not None else None
                if combo is not None:
                    combo.blockSignals(True)
                    p_idx = combo.findText(NO_PHENOTYPE_COLUMN_PLACEHOLDER)
                    if isinstance(p_idx, int) and p_idx >= 0:
                        combo.removeItem(p_idx)
                    if combo.findText("Cellular_Neighborhood") == -1:
                        combo.addItem("Cellular_Neighborhood")
                    if hasattr(combo, "setEnabled"):
                        combo.setEnabled(True)
                    combo.blockSignals(False)

    def _on_compute_device_changed(self, device: str) -> None:
        """Persist compute device selection into state and environment."""
        raw = str(device or "auto").strip().lower()
        if "cpu" in raw:
            norm = "cpu"
        elif "cuda" in raw:
            norm = "cuda"
        elif "mps" in raw:
            norm = "mps"
        elif "auto" in raw:
            norm = "auto"
        else:
            norm = raw or "auto"
        if hasattr(self, "state") and hasattr(self.state, "compute_device"):
            self.state.compute_device = norm
        os.environ["IRIS_COMPUTE_DEVICE"] = norm

    def _resolve_active_phenotype_col(self, col: Optional[str] = None) -> str:
        if col and isinstance(col, str) and col.strip() != NO_PHENOTYPE_COLUMN_PLACEHOLDER:
            return col
        resolved = ""
        if hasattr(self, "control_widget") and hasattr(self.control_widget, "combo_ref"):
            resolved = self.control_widget.combo_ref.currentText().strip()
            if resolved == NO_PHENOTYPE_COLUMN_PLACEHOLDER:
                resolved = ""
        if (
            not resolved
            and hasattr(self, "comparison_widget")
            and hasattr(self.comparison_widget, "combo_ref")
        ):
            resolved = self.comparison_widget.combo_ref.currentText().strip()
            if resolved == NO_PHENOTYPE_COLUMN_PLACEHOLDER:
                resolved = ""
        return resolved or "cell_type"

    def _sync_downstream_panels(
        self,
        df: Optional[Any] = None,
        col: Optional[str] = None,
    ) -> None:
        """Propagate active DataFrame, markers, phenotype col, and scale to downstream tabs."""
        resolved_col = ViewerController._resolve_active_phenotype_col(self, col)
        active_df = df
        if active_df is None and hasattr(self, "state"):
            active_df = _resolve_state_active_df(self.state)

        if hasattr(self, "state") and self.state is not None:
            if (
                getattr(self.state, "master_adata", None) is not None
                and getattr(self.state, "master_df", None) is not None
                and hasattr(self.state, "sync_master_anndata")
            ):
                self.state.sync_master_anndata()
            if (
                getattr(self.state, "features_adata", None) is not None
                and getattr(self.state, "features_df", None) is not None
                and hasattr(self.state, "sync_features_anndata")
            ):
                self.state.sync_features_anndata()

        markers = list(self.state.markers) if hasattr(self, "state") else []
        if callable(getattr(self, "_get_scale_val", None)):
            scale_val = float(self._get_scale_val())
        elif hasattr(self, "control_widget") and hasattr(
            self.control_widget, "spin_scale"
        ):
            raw_sv = float(self.control_widget.spin_scale.value())
            scale_val = raw_sv if (np.isfinite(raw_sv) and raw_sv > 0.0) else 1.0
        else:
            raw_sv = float(
                getattr(getattr(self, "state", None), "scale_factor", 1.0) or 1.0
            )
            scale_val = raw_sv if (np.isfinite(raw_sv) and raw_sv > 0.0) else 1.0

        if (
            hasattr(self, "phenotyper_panel")
            and self.phenotyper_panel is not None
            and active_df is not None
            and not active_df.empty
        ):
            self.phenotyper_panel.set_data(df=active_df, markers=markers)

        if hasattr(self, "marker_widget") and self.marker_widget is not None:
            selected_s = (
                list(self.state.sample_layers_map.keys())
                or (
                    [self.state.current_sample_name]
                    if getattr(self.state, "current_sample_name", None)
                    else []
                )
            )
            self.marker_widget.set_data(
                df=active_df,
                markers=markers,
                celltype_col=resolved_col,
                selected_samples=selected_s,
            )

        if hasattr(self, "analyzer_panel") and self.analyzer_panel is not None:
            self.analyzer_panel.set_data(
                df=active_df,
                markers=markers,
                celltype_col=resolved_col,
                scale_factor=scale_val,
                ctx=getattr(self, "_ctx", None),
            )

    def _on_phenotype_column_changed(self, col: Optional[str] = None) -> None:
        resolved_col = ViewerController._resolve_active_phenotype_col(self, col)
        if hasattr(self, "state") and hasattr(self.state, "selected_phenotype_col"):
            self.state.selected_phenotype_col = resolved_col
        active_df = _resolve_state_active_df(getattr(self, "state", None))

        if (
            active_df is not None
            and not active_df.empty
            and resolved_col in active_df.columns
        ):
            unique_types = sorted(
                str(t) for t in active_df[resolved_col].dropna().unique() if str(t).strip()
            )
            for w in (
                getattr(self, "control_widget", None),
                getattr(self, "comparison_widget", None),
            ):
                if w and hasattr(w, "combo_quick_type"):
                    w.combo_quick_type.blockSignals(True)
                    w.combo_quick_type.clear()
                    w.combo_quick_type.addItems(unique_types)
                    w.combo_quick_type.blockSignals(False)

        ViewerController._sync_downstream_panels(self, df=active_df, col=resolved_col)
        if hasattr(self.state, "sync_master_anndata") and getattr(
            self.state, "master_adata", None
        ) is not None:
            self.state.sync_master_anndata()
        if hasattr(self.state, "sync_features_anndata") and getattr(
            self.state, "features_adata", None
        ) is not None:
            self.state.sync_features_anndata()

    def _reconcile_annotation_coordinates_and_refresh(self) -> bool:
        """Re-normalize ``master_df`` coordinates from ``_data_adapter`` and refresh canvas/panels."""
        state = getattr(self, "state", None)
        if state is None:
            return False
        m_df = getattr(state, "master_df", None)
        adapter = getattr(state, "_data_adapter", None)
        if (
            m_df is None
            or not isinstance(m_df, pd.DataFrame)
            or m_df.empty
            or adapter is None
            or not hasattr(adapter, "reconcile_coordinates")
            or len(m_df) != len(getattr(adapter, "raw", m_df))
        ):
            self._sync_downstream_panels()
            return False

        coord_units = normalize_coordinate_units(
            getattr(state, "coordinate_units", "auto")
        )
        has_raster = bool(
            getattr(state, "file_map", None)
            or getattr(state, "raw_image", None) is not None
            or getattr(state, "multi_sample_images", None)
            or getattr(state, "current_mask", None) is not None
            or getattr(state, "masks_map", None)
        )
        is_real_cal = bool(getattr(state, "scale_calibrated", False)) and not bool(
            getattr(state, "scale_placeholder_from_table", False)
        )
        real_mpp: Optional[float] = None
        if is_real_cal:
            cw = getattr(self, "control_widget", None)
            raw_sf = (
                float(cw.spin_scale.value())
                if cw is not None and hasattr(cw, "spin_scale")
                else float(getattr(state, "scale_factor", 1.0) or 1.0)
            )
            if np.isfinite(raw_sf) and raw_sf > 0.0:
                real_mpp = raw_sf

        _updated_df, coords_changed = adapter.reconcile_coordinates(
            m_df,
            coordinate_units=coord_units,
            microns_per_pixel=real_mpp,
            allow_row_mpp_without_scalar=has_raster,
        )

        if (
            not has_raster
            and bool(getattr(state, "scale_placeholder_from_table", False))
            and getattr(adapter, "effective_coordinate_unit", "px") == "px"
        ):
            state.scale_placeholder_from_table = False
            cw = getattr(self, "control_widget", None)
            if cw is not None and hasattr(cw, "set_scale_calibration"):
                cw.set_scale_calibration(1.0, False, emit=False)
            if hasattr(self, "image_svc") and hasattr(self.image_svc, "update_scale"):
                self.image_svc.update_scale(1.0)
            self._propagate_scale_calibration(1.0, False)

        if (
            getattr(state, "master_adata", None) is not None
            and hasattr(state, "sync_master_anndata")
        ):
            state.sync_master_anndata()

        has_canvas = bool(
            getattr(state, "sample_layers_map", None)
            or getattr(state, "mosaic_core_slots", None)
        )
        msvc = getattr(self, "multi_sample_svc", None)
        if coords_changed and has_canvas and msvc is not None:
            refresh_layout_fn = getattr(
                msvc, "refresh_canvas_after_coordinate_reconcile", None
            )
            if callable(refresh_layout_fn):
                refresh_layout_fn(has_raster=has_raster)
            else:
                msvc.update_phenotypes_on_canvas()

        self._sync_downstream_panels(df=_resolve_state_active_df(state))
        return bool(coords_changed)

    def _on_coordinate_units_changed(self, units: str) -> None:
        """Keep state and both coordinate-unit dropdowns synchronized and reconcile coordinates."""
        if getattr(self, "_syncing_coord_units", False):
            return
        self._syncing_coord_units = True
        try:
            state = getattr(self, "state", None)
            if state is not None and hasattr(state, "set_coordinate_units"):
                norm = state.set_coordinate_units(units)
            else:
                norm = str(units or "auto").strip().lower() or "auto"
                if state is not None:
                    state.coordinate_units = norm
            for w in (
                getattr(self, "control_widget", None),
                getattr(self, "comparison_widget", None),
            ):
                if w is not None and hasattr(w, "set_coordinate_units"):
                    w.set_coordinate_units(norm, emit=False)
        finally:
            self._syncing_coord_units = False
        self._reconcile_annotation_coordinates_and_refresh()

    def _on_scale_factor_changed(self, scale_val: float) -> None:
        cw = getattr(self, "control_widget", None)
        calibrated: Optional[bool] = None
        if (
            cw is not None
            and hasattr(cw, "is_scale_calibrated")
            and callable(cw.is_scale_calibrated)
        ):
            try:
                res = cw.is_scale_calibrated()
                if isinstance(res, bool):
                    calibrated = res
            except Exception:
                calibrated = None
        if calibrated is None:
            calibrated = float(scale_val) != 1.0
        self._on_scale_calibration_changed(float(scale_val), calibrated)

    def _on_scale_calibration_changed(self, scale_val: float, calibrated: bool) -> None:
        is_cal = bool(calibrated)
        cw = getattr(self, "control_widget", None)
        if cw is not None and bool(getattr(cw, "_user_scale_action", False)):
            if hasattr(self.state, "scale_user_overridden"):
                self.state.scale_user_overridden = not is_cal
        elif is_cal and hasattr(self.state, "scale_user_overridden"):
            self.state.scale_user_overridden = False
        eff_val = float(scale_val) if is_cal else 1.0
        if not np.isfinite(eff_val) or eff_val <= 0.0:
            eff_val = 1.0
        applying_placeholder = bool(
            getattr(self.state, "_applying_table_scale_placeholder", False)
        )
        was_placeholder = bool(
            getattr(self.state, "scale_placeholder_from_table", False)
        )
        if not applying_placeholder and hasattr(
            self.state, "scale_placeholder_from_table"
        ):
            self.state.scale_placeholder_from_table = False
        key = (eff_val, is_cal)
        if (
            getattr(self, "_last_propagated_scale_cal", None) == key
            and not was_placeholder
        ):
            return
        if hasattr(self, "image_svc") and hasattr(self.image_svc, "update_scale"):
            self.image_svc.update_scale(key[0])
        self._propagate_scale_calibration(key[0], key[1])
        if applying_placeholder:
            self._sync_downstream_panels()
        else:
            self._reconcile_annotation_coordinates_and_refresh()

    def _propagate_scale_calibration(self, scale_val: float, calibrated: bool) -> None:
        """Broadcast active scale factor and calibration mode to state, panels, and boundaries."""
        is_cal = bool(calibrated)
        if not is_cal:
            s_val = 1.0
        else:
            try:
                s_val = float(scale_val)
            except (TypeError, ValueError):
                s_val = 1.0
            if not np.isfinite(s_val) or s_val <= 0.0:
                s_val = 1.0
        self._last_propagated_scale_cal = (s_val, is_cal)

        state = getattr(self, "state", None)
        if state is not None:
            if hasattr(state, "set_scale_calibration"):
                state.set_scale_calibration(s_val, is_cal)
            else:
                state.scale_factor = s_val
                state.scale_calibrated = is_cal

        sp = getattr(self, "segmentation_panel", None)
        targets = [
            sp,
            getattr(self, "feature_panel", None),
            getattr(sp, "popup_dialog", None) if sp is not None else None,
            getattr(self, "_seg_studio_dialog", None),
            getattr(self, "phenotyper_panel", None),
            getattr(self, "phenotyper_widget", None),
            getattr(self, "analyzer_panel", None),
            getattr(self, "analyzer_widget", None),
            getattr(self, "comparison_widget", None),
            getattr(self, "legend_widget", None),
        ]
        seen_ids: set[int] = set()
        for target in targets:
            if target is None or id(target) in seen_ids:
                continue
            seen_ids.add(id(target))
            if hasattr(target, "set_scale_calibration") and callable(
                target.set_scale_calibration
            ):
                target.set_scale_calibration(s_val, is_cal)

        bsvc = getattr(self, "boundary_svc", None)
        if bsvc is not None and hasattr(bsvc, "recompute_sample_viable_areas"):
            bsvc.recompute_sample_viable_areas()

    def _get_channel_groups_for_picker(self) -> Dict[str, List[str]]:
        raw_groups = getattr(getattr(self, "state", None), "channel_groups", None) or {}
        return {
            str(group): list(members)
            for group, members in raw_groups.items()
            if isinstance(members, (list, tuple, set))
        }

    def _get_active_channels_for_picker(self) -> List[str]:
        viewer = getattr(self, "viewer", None)
        if viewer is None:
            return []
        known_markers = set(getattr(getattr(self, "state", None), "markers", []) or [])
        visible_markers: List[str] = []
        seen: set[str] = set()
        for lyr in getattr(viewer, "layers", []):
            if not bool(getattr(lyr, "visible", False)):
                continue
            ltype = get_layer_type(lyr)
            if ltype == "channel":
                meta = getattr(lyr, "metadata", None)
                m_name = (
                    str(meta["marker"]).strip()
                    if isinstance(meta, dict) and meta.get("marker")
                    else get_layer_base_name(lyr)
                )
            elif ltype is None and (
                isinstance(lyr, napari.layers.Image) or type(lyr).__name__ == "Image"
            ):
                cand = get_layer_base_name(lyr)
                if known_markers and cand not in known_markers:
                    continue
                m_name = cand
            else:
                continue
            if m_name and m_name not in seen:
                seen.add(m_name)
                visible_markers.append(m_name)
        return visible_markers

    def _bind_segmentation_signals(self) -> None:
        self.segmentation_panel.runSequence.connect(self._run_segmentation_pipeline)
        self.segmentation_panel.cancelSequence.connect(self._cancel_segmentation)
        self.segmentation_panel.drawPreviewRoiRequested.connect(self._create_or_focus_preview_roi)
        if hasattr(self.segmentation_panel, "clearPreviewRoiRequested") and hasattr(
            self, "_clear_preview_roi"
        ):
            self.segmentation_panel.clearPreviewRoiRequested.connect(self._clear_preview_roi)
        self.segmentation_panel.previewRoiRequested.connect(self._run_roi_preview)
        pb = getattr(self.segmentation_panel, "pipeline_builder", None)
        if pb is not None and hasattr(pb, "loadSavedMasksRequested"):
            pb.loadSavedMasksRequested.connect(self._on_load_saved_masks_requested)
        sp = getattr(self, "segmentation_panel", None)
        if (
            sp is not None
            and hasattr(sp, "set_channel_providers")
            and hasattr(self, "_get_channel_groups_for_picker")
            and hasattr(self, "_get_active_channels_for_picker")
        ):
            sp.set_channel_providers(
                self._get_channel_groups_for_picker,
                self._get_active_channels_for_picker,
            )

    def _bind_disagreement_signals(self) -> None:
        dp = self.disagreement_panel
        dp.computeDisagreementRequested.connect(self._compute_disagreement)
        if hasattr(dp, "cancelComputeRequested") and hasattr(
            self, "_cancel_disagreement_compute"
        ):
            dp.cancelComputeRequested.connect(self._cancel_disagreement_compute)
        dp.thresholdChanged.connect(self.review_svc.update_disagreement_overlay)
        dp.activeMethodChanged.connect(self._on_active_segmentation_method_changed)
        dp.hotspotSelected.connect(self.review_svc.jump_to_issue)
        dp.flickerPairRequested.connect(self.review_svc.flicker_models)
        dp.categoryFilterChanged.connect(self.review_svc.set_category_filter)
        dp.overlayVisibilityChanged.connect(self.review_svc.toggle_overlay_visibility)
        dp.btn_next_issue.clicked.connect(self.review_svc.next_issue)
        dp.btn_prev_issue.clicked.connect(self.review_svc.prev_issue)
        dp.chk_enable_review.toggled.connect(self._toggle_interactive_review)
        if hasattr(dp, "overlayColorModeChanged") and hasattr(
            self, "_on_overlay_color_or_palette_changed"
        ):
            dp.overlayColorModeChanged.connect(self._on_overlay_color_or_palette_changed)
        if hasattr(dp, "methodColorsChanged") and hasattr(
            self, "_on_overlay_color_or_palette_changed"
        ):
            dp.methodColorsChanged.connect(self._on_overlay_color_or_palette_changed)
        if hasattr(dp, "selectedMethodsChanged") and hasattr(
            self, "_on_selected_qc_methods_changed"
        ):
            dp.selectedMethodsChanged.connect(self._on_selected_qc_methods_changed)
        if hasattr(dp, "contourStyleChanged") and hasattr(
            self.review_svc, "refresh_contour_style"
        ):
            dp.contourStyleChanged.connect(self.review_svc.refresh_contour_style)
        if hasattr(dp, "qcSampleChanged") and hasattr(self, "_on_qc_sample_changed"):
            dp.qcSampleChanged.connect(self._on_qc_sample_changed)
        if hasattr(dp, "useSingleModelRequested") and hasattr(
            self.review_svc, "use_pipeline_as_final_mask"
        ):
            dp.useSingleModelRequested.connect(self.review_svc.use_pipeline_as_final_mask)
        if hasattr(dp, "autoConsensusRequested") and hasattr(
            self.review_svc, "auto_adjudicate_final_mask"
        ):
            dp.autoConsensusRequested.connect(self.review_svc.auto_adjudicate_final_mask)
        if hasattr(dp, "overrideHotspotsRequested") and hasattr(
            self.review_svc, "apply_hotspot_curation"
        ):

            def _dispatch_override(method_name: str, target: Any) -> None:
                if target is None or target == "filtered_category":
                    self.review_svc.apply_hotspot_curation(
                        method_name, items=None, use_filtered_category=True
                    )
                else:
                    items_list = (
                        list(target) if isinstance(target, (list, tuple)) else [target]
                    )
                    if not items_list and hasattr(self, "_ctx"):
                        flagged = getattr(self._ctx, "flagged_cells", []) or []
                        idx = getattr(self._ctx, "current_issue_idx", -1)
                        if 0 <= idx < len(flagged):
                            items_list = [flagged[idx]]
                    self.review_svc.apply_hotspot_curation(
                        method_name, items=items_list, use_filtered_category=False
                    )

            dp.overrideHotspotsRequested.connect(_dispatch_override)
        if hasattr(dp, "drawCurationRoiRequested") and hasattr(
            self.review_svc, "draw_curation_roi"
        ):
            dp.drawCurationRoiRequested.connect(self.review_svc.draw_curation_roi)
        if hasattr(dp, "applyCurationRoiRequested") and hasattr(
            self.review_svc, "apply_roi_curation"
        ):
            dp.applyCurationRoiRequested.connect(self.review_svc.apply_roi_curation)
        if hasattr(dp, "hotspotKeepRequested") and hasattr(
            self.review_svc, "curate_hotspot_and_advance"
        ):
            dp.hotspotKeepRequested.connect(
                lambda choice, auto_adv: self.review_svc.curate_hotspot_and_advance(
                    choice, auto_advance=bool(auto_adv)
                )
            )
        if hasattr(dp, "hotspotManualPolygonsRequested") and hasattr(
            self.review_svc, "curate_hotspot_with_manual_polygons"
        ):
            dp.hotspotManualPolygonsRequested.connect(
                lambda polys, radius, auto_adv: (
                    self.review_svc.curate_hotspot_with_manual_polygons(
                        polys, dilation_radius=radius, auto_advance=auto_adv
                    )
                )
            )
        if hasattr(dp, "resetCurationRequested") and hasattr(
            self.review_svc, "reset_curated_mask_to_reference"
        ):
            dp.resetCurationRequested.connect(
                self.review_svc.reset_curated_mask_to_reference
            )
        if hasattr(dp, "skipHotspotRequested") and hasattr(
            self.review_svc, "next_issue"
        ):
            dp.skipHotspotRequested.connect(self.review_svc.next_issue)
        if hasattr(dp, "curationStateChanged") and hasattr(
            self, "_on_curation_state_changed"
        ):
            dp.curationStateChanged.connect(self._on_curation_state_changed)
        lw = getattr(self, "legend_widget", None)
        if lw is not None:
            if hasattr(lw, "layerSelected") and hasattr(self, "_select_layer"):
                lw.layerSelected.connect(self._select_layer)
            if hasattr(lw, "layerControlsRequested") and hasattr(
                self, "_open_layer_controls_for_legend_payload"
            ):
                lw.layerControlsRequested.connect(
                    self._open_layer_controls_for_legend_payload
                )
            if hasattr(lw, "sampleZoomRequested") and hasattr(self, "_on_zoom_to_sample"):
                lw.sampleZoomRequested.connect(self._on_zoom_to_sample)
            if hasattr(lw, "channelGroupsChanged") and hasattr(
                self, "_on_channel_groups_changed"
            ):
                lw.channelGroupsChanged.connect(self._on_channel_groups_changed)
            if hasattr(lw, "channelColorChanged") and hasattr(
                self, "_flush_hotspot_marker_visuals"
            ):
                lw.channelColorChanged.connect(
                    lambda _m, _c: self._flush_hotspot_marker_visuals()
                )
            if hasattr(lw, "channelGroupsChanged") and hasattr(
                self, "_schedule_hotspot_marker_visuals"
            ):
                lw.channelGroupsChanged.connect(
                    lambda _g: self._schedule_hotspot_marker_visuals()
                )
            if hasattr(lw, "centroidSizeChanged") and hasattr(
                self, "_on_centroid_size_changed"
            ):
                lw.centroidSizeChanged.connect(self._on_centroid_size_changed)
            if hasattr(lw, "outerContourChanged") and hasattr(
                self, "_on_outer_contour_changed"
            ):
                lw.outerContourChanged.connect(self._on_outer_contour_changed)
            if hasattr(lw, "layersRemoveRequested") and hasattr(
                self, "_remove_layers_and_sync_state"
            ):
                lw.layersRemoveRequested.connect(self._remove_layers_and_sync_state)

        viewer = getattr(self, "viewer", None)
        if viewer is not None and hasattr(self, "_bind_layer_hotspot_marker_sync"):
            for existing_lyr in getattr(viewer, "layers", []):
                self._bind_layer_hotspot_marker_sync(existing_lyr)
            layers_events = getattr(getattr(viewer, "layers", None), "events", None)
            inserted_ev = getattr(layers_events, "inserted", None)
            if inserted_ev is not None and hasattr(inserted_ev, "connect"):
                inserted_ev.connect(self._bind_layer_hotspot_marker_sync)

    def _on_centroid_size_changed(self, size: float) -> None:
        """Resize all active maskless centroid phenotype Points layers."""
        state = getattr(self, "state", None)
        is_cal = bool(getattr(state, "scale_calibrated", False))
        try:
            sf = float(getattr(state, "scale_factor", 1.0) or 1.0)
        except (TypeError, ValueError):
            sf = 1.0
        eff = sf if (is_cal and np.isfinite(sf) and sf > 0.0) else 1.0
        try:
            px_val = float(size) / eff
        except (TypeError, ValueError):
            px_val = 6.0
        if not np.isfinite(px_val):
            px_val = 6.0
        clamped = max(1.0, min(200.0, px_val))
        pt_size: Union[int, float] = (
            int(round(clamped))
            if abs(clamped - round(clamped)) < 1e-6
            else round(clamped, 3)
        )
        if state is not None and hasattr(state, "centroid_point_size"):
            state.centroid_point_size = pt_size
            setattr(state, "_centroid_size_user_set", True)
        viewer = getattr(self, "viewer", None)
        if viewer is None:
            return
        for lyr in getattr(viewer, "layers", []):
            meta = getattr(lyr, "metadata", None)
            is_centroid_pheno = (
                get_layer_type(lyr) == "phenotype"
                and isinstance(meta, dict)
                and meta.get("representation") == "centroid"
            )
            if is_consolidated_centroid_layer(lyr):
                refresh_consolidated_centroid_layer(
                    lyr, sync_visibility=False, size_px=float(clamped)
                )
            elif is_centroid_pheno and hasattr(lyr, "size"):
                prev_sync = getattr(lyr, "_iris_prop_syncing", False)
                lyr._iris_prop_syncing = True
                try:
                    if hasattr(lyr, "current_size"):
                        lyr.current_size = float(clamped)
                    data = getattr(lyr, "data", None)
                    if data is None or len(data) > 0:
                        lyr.size = float(clamped)
                    if hasattr(lyr, "refresh"):
                        lyr.refresh()
                except Exception:
                    pass
                finally:
                    lyr._iris_prop_syncing = prev_sync

    def _bind_napari_layer_property_sync(self, event: Any) -> None:
        """Bind two-way native Napari property sync on inserted layers."""
        lyr = getattr(event, "value", event)
        if lyr is not None:
            lyr._iris_last_base_name = get_layer_base_name(lyr)
            bind_napari_layer_property_sync(
                lyr, on_style_changed=self._on_napari_layer_style_changed
            )

    def _on_active_layer_changed(self, event: Any = None) -> None:
        """Highlight active legend row(s) matching Napari's selected active layer."""
        lw = getattr(self, "legend_widget", None)
        if lw is None or not hasattr(lw, "set_active_layer"):
            return
        viewer = getattr(self, "viewer", None)
        sel = getattr(getattr(viewer, "layers", None), "selection", None)
        active = getattr(event, "value", getattr(sel, "active", None))
        lw.set_active_layer(active)

    def _on_napari_layer_removed(self, event: Any) -> None:
        """Prune state maps, legend tracking sets, and legend rows when a layer is removed."""
        layer = getattr(event, "value", None)
        if layer is None:
            return
        state = getattr(self, "state", None)
        if state is not None and isinstance(getattr(state, "sample_layers_map", None), dict):
            sl_map = state.sample_layers_map
            multi_imgs = getattr(state, "multi_sample_images", None) or {}
            mosaic_slots = getattr(state, "mosaic_core_slots", None) or {}
            for sn in list(sl_map.keys()):
                sl_map[sn] = [x for x in sl_map[sn] if x is not layer]
                if not sl_map[sn] and sn not in multi_imgs and sn not in mosaic_slots:
                    sl_map.pop(sn, None)

        viewer = getattr(self, "viewer", None)
        live_bases = {
            get_layer_base_name(lyr)
            for lyr in getattr(viewer, "layers", [])
            if lyr is not layer
        }
        old_base = str(getattr(layer, "_iris_last_base_name", "") or "").strip()
        cur_base = get_layer_base_name(layer)
        raw_name = str(getattr(layer, "name", "") or "").strip()
        for key in {k for k in (old_base, cur_base, raw_name) if k}:
            if key not in live_bases:
                if isinstance(getattr(self, "added_legend_entries", None), set):
                    self.added_legend_entries.discard(key)
                msvc = getattr(self, "multi_sample_svc", None)
                if msvc is not None and isinstance(
                    getattr(msvc, "_added_master_legends", None), set
                ):
                    msvc._added_master_legends.discard(key)

        lw = getattr(self, "legend_widget", None)
        if lw is not None and hasattr(lw, "on_viewer_layer_removed"):
            lw.on_viewer_layer_removed(layer)

        if (
            not getattr(self, "_bulk_removing_layers", False)
            and not getattr(self, "_clearing_layers", False)
            and not getattr(getattr(self, "_ctx", None), "_clearing_layers", False)
            and get_layer_type(layer) != "outer_mask_contour"
            and hasattr(self, "_reconcile_state_after_layer_removal")
        ):
            self._reconcile_state_after_layer_removal([layer])

    @staticmethod
    def _apply_standalone_cn_category_removal(
        shared_layers: Sequence[Any],
        removed_cids: set[int],
        removed_cnames: set[str],
    ) -> None:
        """Set transparent RGBA on *removed_cids* across shared discrete CN layers."""
        transparent = (0.0, 0.0, 0.0, 0.0)
        for lyr in shared_layers:
            if lyr is None:
                continue
            meta = getattr(lyr, "metadata", None)
            prev_sync = getattr(lyr, "_iris_prop_syncing", False)
            lyr._iris_prop_syncing = True
            try:
                if isinstance(meta, dict) and isinstance(meta.get("niche_colors"), dict):
                    for cname in removed_cnames:
                        meta["niche_colors"].pop(cname, None)
                if (
                    isinstance(meta, dict)
                    and "cell_cn_ids" in meta
                    and hasattr(lyr, "face_color")
                ):
                    try:
                        fc = np.asarray(lyr.face_color, dtype=np.float32).copy()
                        cell_cids = np.asarray(meta["cell_cn_ids"], dtype=int)
                        if fc.ndim == 2 and fc.shape[0] == cell_cids.shape[0] and fc.shape[1] >= 4:
                            fc[np.isin(cell_cids, list(removed_cids)), 3] = 0.0
                            lyr.face_color = fc
                    except Exception:
                        pass
                elif (
                    isinstance(meta, dict)
                    and meta.get("iris_neighborhood_voronoi_raster")
                    and "seed_cn_ids" in meta
                    and DirectLabelColormap is not None
                    and hasattr(lyr, "colormap")
                ):
                    seed_cids = np.asarray(meta["seed_cn_ids"], dtype=int)
                    cur_cd = getattr(getattr(lyr, "colormap", None), "color_dict", None)
                    cd = (
                        dict(cur_cd)
                        if isinstance(cur_cd, dict)
                        else {0: transparent, None: transparent}
                    )
                    for idx, scid in enumerate(seed_cids):
                        if int(scid) in removed_cids:
                            cd[idx + 1] = transparent
                    lyr.colormap = DirectLabelColormap(color_dict=cd)
                elif (
                    hasattr(lyr, "colormap")
                    and DirectLabelColormap is not None
                    and not hasattr(lyr, "contrast_limits")
                ):
                    cur_cd = getattr(getattr(lyr, "colormap", None), "color_dict", None)
                    if isinstance(cur_cd, dict):
                        cd = dict(cur_cd)
                    else:
                        cd = {0: transparent, None: transparent}
                        data = getattr(lyr, "data", None)
                        if data is not None and hasattr(lyr, "get_color"):
                            arr = data[0] if isinstance(data, (list, tuple)) and data else data
                            for lbl in np.unique(np.asarray(arr)):
                                lbl_i = int(lbl)
                                if lbl_i > 0:
                                    rgba = lyr.get_color(lbl_i)
                                    if rgba is not None:
                                        cd[lbl_i] = tuple(float(x) for x in rgba)
                    for cid in removed_cids:
                        cd[int(cid) + 1] = transparent
                    if len(cd) <= 2:
                        cd[1] = transparent
                    lyr.colormap = DirectLabelColormap(color_dict=cd)
            finally:
                lyr._iris_prop_syncing = prev_sync

    def _remove_layers_and_sync_state(self, payload: Any) -> None:
        """Remove requested non-protected layers from Napari and reconcile IRIS state."""
        if isinstance(payload, dict):
            req_layers = list(payload.get("layers") or ())
            explicit_pipelines = [
                str(p).strip()
                for p in (payload.get("pipelines") or ())
                if str(p).strip()
            ]
            pending_specs = list(payload.get("pending_specs") or ())
            phenotype_categories = list(payload.get("phenotype_categories") or ())
            cn_categories = list(payload.get("cn_categories") or ())
            qc_methods = [
                str(m).strip()
                for m in (payload.get("qc_methods") or ())
                if str(m).strip()
            ]
            mode = str(payload.get("mode") or "single")
        elif isinstance(payload, (list, tuple, set)):
            req_layers = list(payload)
            explicit_pipelines = []
            pending_specs = []
            phenotype_categories = []
            cn_categories = []
            qc_methods = []
            mode = "single"
        else:
            return

        viewer = getattr(self, "viewer", None)
        explicit_set = set(explicit_pipelines)
        target_layers: List[Any] = [
            lyr for lyr in req_layers if not _is_protected_legend_target(lyr)
        ]
        if explicit_set and viewer is not None and hasattr(viewer, "layers"):
            for lyr in list(viewer.layers):
                if _is_protected_legend_target(lyr):
                    continue
                p_name, _ = _parse_pipeline_and_compartment(
                    getattr(lyr, "name", ""), lyr
                )
                if p_name in explicit_set:
                    target_layers.append(lyr)

        prev_bulk = getattr(self, "_bulk_removing_layers", False)
        self._bulk_removing_layers = True
        removed_layers: List[Any] = []
        try:
            lw = getattr(self, "legend_widget", None)
            ctx_mgr = (
                lw.suspend_refresh()
                if (lw is not None and hasattr(lw, "suspend_refresh"))
                else nullcontext()
            )
            with ctx_mgr:
                seen_ids: set[int] = set()
                for lyr in target_layers:
                    if lyr is None or id(lyr) in seen_ids or _is_protected_legend_target(lyr):
                        continue
                    seen_ids.add(id(lyr))
                    if viewer is not None and hasattr(viewer, "layers") and lyr in viewer.layers:
                        try:
                            viewer.layers.remove(lyr)
                            removed_layers.append(lyr)
                        except Exception:
                            pass
                    else:
                        if lw is not None and hasattr(lw, "on_viewer_layer_removed"):
                            lw.on_viewer_layer_removed(lyr)
                        removed_layers.append(lyr)

                if lw is not None and pending_specs and hasattr(lw, "remove_pending_specs"):
                    lw.remove_pending_specs(pending_specs)

                if phenotype_categories:
                    dirty_pheno_labels: List[Any] = []
                    dirty_centroid_layers: List[Any] = []
                    for cat_name, shared_layers in phenotype_categories:
                        for s_lyr in shared_layers or ():
                            if (
                                viewer is not None
                                and hasattr(viewer, "layers")
                                and s_lyr not in viewer.layers
                            ):
                                continue
                            meta = getattr(s_lyr, "metadata", None)
                            if is_phenotype_labels_layer(s_lyr) and isinstance(meta, dict):
                                if isinstance(meta.get("type_to_rgba"), dict):
                                    meta["type_to_rgba"].pop(cat_name, None)
                                meta.setdefault("phenotype_visible", {})[cat_name] = False
                                if all(x is not s_lyr for x in dirty_pheno_labels):
                                    dirty_pheno_labels.append(s_lyr)
                            elif is_consolidated_centroid_layer(s_lyr) and isinstance(
                                meta, dict
                            ):
                                leg = meta.get("_iris_phenotype_legend")
                                if isinstance(leg, dict):
                                    leg.pop(cat_name, None)
                                elif isinstance(leg, list):
                                    meta["_iris_phenotype_legend"] = [
                                        it
                                        for it in leg
                                        if not (
                                            (
                                                isinstance(it, dict)
                                                and (
                                                    it.get("label") == cat_name
                                                    or it.get("name") == cat_name
                                                )
                                            )
                                            or (
                                                isinstance(it, (list, tuple))
                                                and len(it) >= 1
                                                and it[0] == cat_name
                                            )
                                        )
                                    ]
                                meta.setdefault("phenotype_visible", {})[cat_name] = False
                                if all(x is not s_lyr for x in dirty_centroid_layers):
                                    dirty_centroid_layers.append(s_lyr)
                        if lw is not None and hasattr(lw, "remove_category_row"):
                            lw.remove_category_row("ref_ct", cat_name)
                    for p_lyr in dirty_pheno_labels:
                        update_phenotype_labels_colormap(p_lyr, sync_visibility=True)
                    for c_lyr in dirty_centroid_layers:
                        refresh_consolidated_centroid_layer(c_lyr, sync_visibility=True)
                if (
                    mode == "clear_all_phenotypes"
                    and lw is not None
                    and hasattr(lw, "remove_category_row")
                ):
                    lw.remove_category_row("ref_ct")

                if cn_categories:
                    nw = getattr(
                        getattr(self, "analyzer_panel", None),
                        "neighborhoods_widget",
                        None,
                    )
                    removed_cids: set[int] = set()
                    removed_cnames: set[str] = set()
                    cn_shared_layers: List[Any] = []
                    for cid, cname, shared_layers in cn_categories:
                        removed_cids.add(int(cid))
                        removed_cnames.add(str(cname))
                        for s_lyr in shared_layers or ():
                            if s_lyr is None:
                                continue
                            if (
                                viewer is not None
                                and hasattr(viewer, "layers")
                                and s_lyr not in viewer.layers
                            ):
                                continue
                            if all(x is not s_lyr for x in cn_shared_layers):
                                cn_shared_layers.append(s_lyr)
                        if lw is not None and hasattr(lw, "remove_category_row"):
                            lw.remove_category_row("cn", cname, cn_id=int(cid))
                        if nw is not None and isinstance(
                            getattr(nw, "_hidden_cn_ids", None), set
                        ):
                            nw._hidden_cn_ids.add(int(cid))
                    if removed_cids:
                        if (
                            nw is not None
                            and hasattr(nw, "_refresh_discrete_label_colormaps")
                            and getattr(nw, "niche_metadata", None)
                        ):
                            nw._refresh_discrete_label_colormaps()
                        else:
                            self._apply_standalone_cn_category_removal(
                                cn_shared_layers, removed_cids, removed_cnames
                            )
                if (
                    mode == "clear_all_cn"
                    and lw is not None
                    and hasattr(lw, "remove_category_row")
                ):
                    lw.remove_category_row("cn")

                if qc_methods:
                    rsvc = getattr(self, "review_svc", None)
                    dp = getattr(self, "disagreement_panel", None)
                    for m_name in qc_methods:
                        if lw is not None and hasattr(lw, "remove_category_row"):
                            lw.remove_category_row("qc_method", m_name)
                        if rsvc is not None:
                            if not isinstance(
                                getattr(rsvc, "_dismissed_qc_methods", None), set
                            ):
                                rsvc._dismissed_qc_methods = set()
                            rsvc._dismissed_qc_methods.add(m_name)
                        if dp is not None and hasattr(dp, "set_method_checked"):
                            dp.set_method_checked(m_name, False, emit=False)
                    if (
                        rsvc is not None
                        and hasattr(rsvc, "refresh_contour_style")
                        and viewer is not None
                        and hasattr(viewer, "layers")
                        and "Method Comparison Overlay" in viewer.layers
                    ):
                        rsvc.refresh_contour_style()
                if (
                    mode == "clear_all_qc"
                    and lw is not None
                    and hasattr(lw, "remove_category_row")
                ):
                    lw.remove_category_row("qc_method")

                self._reconcile_state_after_layer_removal(
                    removed_layers,
                    explicit_pipelines=explicit_pipelines,
                    pending_specs=pending_specs,
                    clear_all_cn=(mode == "clear_all_cn"),
                )
        finally:
            self._bulk_removing_layers = prev_bulk

    def _reconcile_state_after_layer_removal(
        self,
        removed_layers: Sequence[Any],
        explicit_pipelines: Sequence[str] = (),
        *,
        pending_specs: Sequence[Any] = (),
        clear_all_cn: bool = False,
    ) -> None:
        """Synchronize app state, panels, outer contours, and overlays after layer deletion."""
        state = getattr(self, "state", None)
        viewer = getattr(self, "viewer", None)
        lw = getattr(self, "legend_widget", None)
        if state is None:
            return

        explicit_set = {str(p).strip() for p in (explicit_pipelines or ()) if str(p).strip()}
        removed_pipe_events: List[Tuple[Optional[str], str, Optional[str]]] = []
        removed_roi_preview = False
        removed_boundary_samples: set[Optional[str]] = set()
        removed_method_comparison = False
        removed_heatmap = False
        removed_contours = False
        removed_discrete_cn = False
        removed_density_roi = False
        removed_artifact_annotations = False
        removed_annotated_samples: set[Optional[str]] = set()
        removed_exclusion_samples: set[Optional[str]] = set()

        dw = getattr(getattr(self, "analyzer_panel", None), "density_widget", None)
        sample_layers_map = getattr(state, "sample_layers_map", None)
        removed_ids = {id(lyr) for lyr in (removed_layers or ()) if lyr is not None}
        if removed_ids and isinstance(sample_layers_map, dict):
            for sn_k in list(sample_layers_map.keys()):
                cur_list = sample_layers_map.get(sn_k)
                if isinstance(cur_list, list):
                    sample_layers_map[sn_k] = [
                        x for x in cur_list if id(x) not in removed_ids
                    ]

        def _extract_boundary_sample(
            lsample: Optional[str], lname: str, lbase: str, ltype: Optional[str]
        ) -> Tuple[bool, Optional[str]]:
            is_bnd = (
                ltype == "tissue_boundary"
                or lname == "Tissue Boundary"
                or lbase == "Tissue Boundaries"
                or lname.startswith("Boundary - ")
            )
            if not is_bnd:
                return False, None
            b_sn = lsample
            if not b_sn and lname.startswith("Boundary - "):
                b_sn = lname[len("Boundary - ") :].strip() or None
            return True, b_sn

        ann_prefix = f"{self._ANNOTATED_REGIONS_LAYER} - "
        excl_prefix = f"{self._ARTIFACT_EXCLUSION_LAYER} - "

        def _classify_artifact_qc_layer(
            lsample: Optional[str], lname: str, lbase: str, ltype: Optional[str]
        ) -> Tuple[Optional[str], Optional[str]]:
            if (
                ltype == "artifact_annotations"
                or lname == self._ARTIFACT_ANNOTATIONS_LAYER
                or lbase == self._ARTIFACT_ANNOTATIONS_LAYER
            ):
                return "artifact_annotations", None
            if (
                ltype == "annotated_regions"
                or lbase == self._ANNOTATED_REGIONS_LAYER
                or lname == self._ANNOTATED_REGIONS_LAYER
                or lname.startswith(ann_prefix)
            ):
                sn_val = lsample or (
                    lname[len(ann_prefix) :].strip() if lname.startswith(ann_prefix) else None
                )
                return "annotated_regions", (sn_val or None)
            if (
                ltype == "artifact_exclusion"
                or lbase == self._ARTIFACT_EXCLUSION_LAYER
                or lname == self._ARTIFACT_EXCLUSION_LAYER
                or lname.startswith(excl_prefix)
            ):
                sn_val = lsample or (
                    lname[len(excl_prefix) :].strip() if lname.startswith(excl_prefix) else None
                )
                return "artifact_exclusion", (sn_val or None)
            return None, None

        for lyr in removed_layers or ():
            if lyr is None:
                continue
            lname = str(getattr(lyr, "name", "") or "").strip()
            lbase = get_layer_base_name(lyr)
            ltype = get_layer_type(lyr)
            lsample = get_layer_sample_name(lyr)

            self._bound_artifact_shapes_layers.discard(id(lyr))
            if dw is not None and isinstance(getattr(dw, "_bound_layers", None), set):
                if id(lyr) in dw._bound_layers:
                    dw._bound_layers.discard(id(lyr))
                    removed_density_roi = True
            if lname in (
                "Density Inclusion ROIs",
                "Density Exclusion Holes",
            ) or lbase in (
                "Density Inclusion ROIs",
                "Density Exclusion Holes",
            ):
                removed_density_roi = True

            qc_kind, qc_sn = _classify_artifact_qc_layer(lsample, lname, lbase, ltype)
            if qc_kind == "artifact_annotations":
                removed_artifact_annotations = True
            elif qc_kind == "annotated_regions":
                removed_annotated_samples.add(qc_sn)
            elif qc_kind == "artifact_exclusion":
                removed_exclusion_samples.add(qc_sn)

            if lname == "Disagreement Heatmap" or lbase == "Disagreement Heatmap":
                removed_heatmap = True
            if lname == "Disagreement Contours" or lbase == "Disagreement Contours":
                removed_contours = True
            if (
                ltype == "disagreement_method_overlay"
                or lbase == "Method Comparison Overlay"
                or lname == "Method Comparison Overlay"
            ):
                removed_method_comparison = True
            if ViewerLegendWidget._is_discrete_cn_layer(lyr):
                removed_discrete_cn = True
            if _is_roi_preview_target(lyr, lname, ltype):
                removed_roi_preview = True
            is_bnd, b_sn = _extract_boundary_sample(lsample, lname, lbase, ltype)
            if is_bnd:
                removed_boundary_samples.add(b_sn)

            p_name, comp = _parse_pipeline_and_compartment(lname, lyr)
            if p_name:
                removed_pipe_events.append((lsample, p_name, comp))

        for spec_ref in pending_specs or ():
            if isinstance(spec_ref, dict):
                sn = spec_ref.get("sample_name")
                disp = str(spec_ref.get("display_name") or "")
            elif isinstance(spec_ref, (tuple, list)) and len(spec_ref) >= 2:
                sn = spec_ref[0]
                disp = str(spec_ref[1] or "")
            else:
                continue
            if _is_roi_preview_target(None, disp):
                removed_roi_preview = True
            p_name, comp = _parse_pipeline_and_compartment(disp, None)
            if p_name:
                removed_pipe_events.append((str(sn).strip() if sn else None, p_name, comp))

        live_global_comps: Dict[str, set[str]] = {}
        live_by_sample_comps: Dict[str, Dict[str, set[str]]] = {}
        live_boundary_samples: set[str] = set()
        live_roi_preview = False
        live_mask_samples: set[str] = set()
        live_has_art_ann = False
        live_annotated_samples: set[str] = set()
        live_exclusion_samples: set[str] = set()
        live_has_discrete_cn = False

        if viewer is not None and hasattr(viewer, "layers"):
            for lyr in viewer.layers:
                lname = str(getattr(lyr, "name", "") or "").strip()
                lbase = get_layer_base_name(lyr)
                ltype = get_layer_type(lyr)
                lsample = get_layer_sample_name(lyr)
                if _is_roi_preview_target(lyr, lname, ltype):
                    live_roi_preview = True
                qc_kind, qc_sn = _classify_artifact_qc_layer(lsample, lname, lbase, ltype)
                if qc_kind == "artifact_annotations":
                    live_has_art_ann = True
                elif qc_kind == "annotated_regions" and qc_sn:
                    live_annotated_samples.add(qc_sn)
                elif qc_kind == "artifact_exclusion" and qc_sn:
                    live_exclusion_samples.add(qc_sn)
                if ViewerLegendWidget._is_discrete_cn_layer(lyr):
                    live_has_discrete_cn = True
                is_bnd, b_sn = _extract_boundary_sample(lsample, lname, lbase, ltype)
                if is_bnd and b_sn:
                    live_boundary_samples.add(b_sn)
                p_name, comp = _parse_pipeline_and_compartment(lname, lyr)
                if p_name:
                    comp_key = comp or "nuclear"
                    live_global_comps.setdefault(p_name, set()).add(comp_key)
                    if lsample:
                        live_by_sample_comps.setdefault(lsample, {}).setdefault(
                            p_name, set()
                        ).add(comp_key)
                        live_mask_samples.add(lsample)

        sample_groups = (
            getattr(lw, "sample_group_widgets", None) if lw is not None else None
        )
        if isinstance(sample_groups, dict):
            for sg_sn, sg in sample_groups.items():
                pending_map = getattr(sg, "_pending_specs", None)
                if not isinstance(pending_map, dict):
                    continue
                for disp, spec in pending_map.items():
                    if not isinstance(spec, dict):
                        continue
                    spec_lyr = spec.get("layer")
                    if spec_lyr is not None:
                        continue
                    disp_str = str(disp or "").strip()
                    spec_type = spec.get("layer_type")
                    if _is_roi_preview_target(None, disp_str, spec_type):
                        live_roi_preview = True
                    p_name, comp = _parse_pipeline_and_compartment(disp_str, None)
                    if p_name:
                        comp_key = comp or "nuclear"
                        live_global_comps.setdefault(p_name, set()).add(comp_key)
                        if sg_sn:
                            live_by_sample_comps.setdefault(sg_sn, {}).setdefault(
                                p_name, set()
                            ).add(comp_key)
                            live_mask_samples.add(sg_sn)

        cur_sample = getattr(state, "current_sample_name", None)
        is_multi = bool(getattr(state, "multi_sample_images", None))
        seg_res = getattr(state, "segmentation_results", None)
        batch_res = getattr(state, "batch_results", None)
        saved_idx = getattr(state, "saved_mask_index", None)
        sample_seg_res = getattr(state, "_sample_seg_results", None)

        affected_pipelines: set[str] = set(explicit_set)
        affected_compartments: Dict[str, set[str]] = {}
        curated_removed = FINAL_CURATED_MASK_NAME in explicit_set
        removed_curated_samples: set[str] = set()

        def _pop_pipeline_from_sample_maps(sn_key: str, pipe_key: str) -> None:
            keys_to_drop = {pipe_key}
            if pipe_key == "Loaded":
                keys_to_drop.add("Saved Mask")
            if isinstance(batch_res, dict) and isinstance(batch_res.get(sn_key), dict):
                for dk in keys_to_drop:
                    batch_res[sn_key].pop(dk, None)
                if not batch_res[sn_key]:
                    batch_res.pop(sn_key, None)
            if isinstance(saved_idx, dict) and isinstance(saved_idx.get(sn_key), dict):
                for dk in keys_to_drop:
                    saved_idx[sn_key].pop(dk, None)
                if not saved_idx[sn_key]:
                    saved_idx.pop(sn_key, None)
            if isinstance(sample_seg_res, dict) and isinstance(
                sample_seg_res.get(sn_key), dict
            ):
                for dk in keys_to_drop:
                    sample_seg_res[sn_key].pop(dk, None)

        for p_name in explicit_set:
            if isinstance(seg_res, dict):
                seg_res.pop(p_name, None)
            if isinstance(batch_res, dict):
                for sn_k in list(batch_res.keys()):
                    if not live_by_sample_comps.get(sn_k, {}).get(p_name):
                        _pop_pipeline_from_sample_maps(sn_k, p_name)
            if isinstance(saved_idx, dict):
                for sn_k in list(saved_idx.keys()):
                    if not live_by_sample_comps.get(sn_k, {}).get(p_name):
                        _pop_pipeline_from_sample_maps(sn_k, p_name)

        for sn, p_name, comp in removed_pipe_events:
            affected_pipelines.add(p_name)
            if comp:
                affected_compartments.setdefault(p_name, set()).add(comp)

            if p_name == FINAL_CURATED_MASK_NAME:
                if comp in (None, "nuclear"):
                    curated_removed = True
                if sn:
                    removed_curated_samples.add(sn)

            rem_global = live_global_comps.get(p_name, set())

            should_update_seg = (
                not is_multi
                or sn is None
                or sn == cur_sample
                or not rem_global
            )
            if should_update_seg and isinstance(seg_res, dict) and p_name in seg_res:
                rem_for_seg = (
                    live_by_sample_comps.get(sn, {}).get(p_name, set())
                    if (is_multi and sn and sn == cur_sample)
                    else rem_global
                )
                entry = seg_res[p_name]
                if not rem_for_seg:
                    seg_res.pop(p_name, None)
                elif isinstance(entry, dict):
                    for c_key in ("nuclear", "cytoplasm"):
                        if c_key not in rem_for_seg:
                            entry[c_key] = None
                    if entry.get("nuclear") is None and entry.get("cytoplasm") is None:
                        seg_res.pop(p_name, None)

            target_sns = [sn] if sn else ([cur_sample] if cur_sample else [])
            for tsn in target_sns:
                rem_here = (
                    live_by_sample_comps.get(tsn, {}).get(p_name, set())
                    if (is_multi or sn)
                    else rem_global
                )
                if not rem_here:
                    _pop_pipeline_from_sample_maps(tsn, p_name)
                elif isinstance(batch_res, dict) and isinstance(batch_res.get(tsn), dict):
                    b_entry = batch_res[tsn].get(p_name)
                    if isinstance(b_entry, dict):
                        for c_key in ("nuclear", "cytoplasm"):
                            if c_key not in rem_here:
                                b_entry[c_key] = None
                        if (
                            b_entry.get("nuclear") is None
                            and b_entry.get("cytoplasm") is None
                        ):
                            _pop_pipeline_from_sample_maps(tsn, p_name)

        if (
            isinstance(seg_res, dict)
            and FINAL_CURATED_MASK_NAME not in seg_res
            and FINAL_CURATED_MASK_NAME in affected_pipelines
        ):
            curated_removed = True
        elif (
            isinstance(seg_res, dict)
            and FINAL_CURATED_MASK_NAME in seg_res
            and "cytoplasm" in affected_compartments.get(FINAL_CURATED_MASK_NAME, set())
            and seg_res[FINAL_CURATED_MASK_NAME].get("cytoplasm") is None
            and getattr(state, "curated_mask_state", None) is not None
        ):
            try:
                state.curated_mask_state.cytoplasm = None
            except Exception:
                pass

        if curated_removed:
            state.curated_mask_state = None
            rsvc = getattr(self, "review_svc", None)
            cur_states = getattr(rsvc, "_curated_states", None) if rsvc is not None else None
            if isinstance(cur_states, dict):
                if FINAL_CURATED_MASK_NAME in explicit_set:
                    cur_states.clear()
                else:
                    for key in list(removed_curated_samples) + [cur_sample, "__default__"]:
                        if key:
                            cur_states.pop(key, None)
            dp = getattr(self, "disagreement_panel", None)
            if dp is not None and hasattr(dp, "set_final_mask_status"):
                dp.set_final_mask_status("Final Mask: None", active=False)
            sp = getattr(self, "segmentation_panel", None)
            popup = getattr(sp, "popup_dialog", None) if sp is not None else None
            if popup is not None and hasattr(popup, "lbl_final_mask_status"):
                popup.lbl_final_mask_status.setText("Final Mask: None")

        if removed_roi_preview and not live_roi_preview:
            if hasattr(state, "preview_roi_bbox"):
                state.preview_roi_bbox = None
            pb = getattr(getattr(self, "segmentation_panel", None), "pipeline_builder", None)
            if pb is not None and hasattr(pb, "btn_preview_roi"):
                pb.btn_preview_roi.setEnabled(True)

        if removed_boundary_samples and isinstance(getattr(state, "areas_map", None), dict):
            for b_sn in removed_boundary_samples:
                target_bsn = b_sn or cur_sample
                if target_bsn and target_bsn not in live_boundary_samples:
                    state.areas_map.pop(target_bsn, None)

        if removed_method_comparison:
            if lw is not None and hasattr(lw, "sync_disagreement_method_rows"):
                lw.sync_disagreement_method_rows(None, {})
            rsvc = getattr(self, "review_svc", None)
            if rsvc is not None and isinstance(
                getattr(rsvc, "_dismissed_qc_methods", None), set
            ):
                rsvc._dismissed_qc_methods.clear()

        if (removed_discrete_cn or clear_all_cn) and not live_has_discrete_cn:
            nw = getattr(
                getattr(self, "analyzer_panel", None), "neighborhoods_widget", None
            )
            if nw is not None and isinstance(getattr(nw, "_hidden_cn_ids", None), set):
                nw._hidden_cn_ids.clear()

        if (
            removed_artifact_annotations
            or removed_annotated_samples
            or removed_exclusion_samples
        ):
            if (
                removed_artifact_annotations
                and not live_has_art_ann
                and isinstance(getattr(state, "artifact_annotations", None), dict)
            ):
                active_qc_sns = self._resolve_active_qc_samples()
                if active_qc_sns:
                    for q_sn in active_qc_sns:
                        state.artifact_annotations.pop(q_sn, None)
                else:
                    state.artifact_annotations.clear()

            if removed_annotated_samples and isinstance(
                getattr(state, "annotated_region_masks", None), dict
            ):
                for a_sn in removed_annotated_samples:
                    target_asn = a_sn or cur_sample
                    if target_asn:
                        if target_asn not in live_annotated_samples:
                            state.annotated_region_masks.pop(target_asn, None)
                    elif not live_annotated_samples:
                        state.annotated_region_masks.clear()

            if removed_exclusion_samples:
                recompute_sns: List[str] = []
                excl_map = getattr(state, "exclusion_masks", None)
                cls_map = getattr(state, "artifact_class_maps", None)
                for e_sn in removed_exclusion_samples:
                    target_esn = e_sn or cur_sample
                    if target_esn:
                        if target_esn not in live_exclusion_samples:
                            if isinstance(excl_map, dict):
                                excl_map.pop(target_esn, None)
                            if isinstance(cls_map, dict):
                                cls_map.pop(target_esn, None)
                            recompute_sns.append(target_esn)
                    elif not live_exclusion_samples:
                        if isinstance(excl_map, dict):
                            excl_map.clear()
                        if isinstance(cls_map, dict):
                            cls_map.clear()
                if hasattr(self, "boundary_svc") and hasattr(
                    self.boundary_svc, "recompute_sample_viable_areas"
                ):
                    self.boundary_svc.recompute_sample_viable_areas(
                        recompute_sns or None
                    )

            if hasattr(self, "_refresh_artifact_qc_summaries"):
                self._refresh_artifact_qc_summaries()

        if removed_density_roi and dw is not None and hasattr(dw, "_sync_rois_from_viewer"):
            dw._sync_rois_from_viewer()

        report = getattr(state, "disagreement_report", None)
        if report is not None and affected_pipelines:
            report_methods = set(getattr(report, "methods", ()) or ())
            compare_mode = str(getattr(report, "compare_mode", "Nuclear Masks"))
            report_invalid = False
            for p_name in affected_pipelines:
                if p_name not in report_methods:
                    continue
                if not isinstance(seg_res, dict) or p_name not in seg_res:
                    report_invalid = True
                    break
                p_entry = seg_res.get(p_name) or {}
                if compare_mode == "Nuclear Masks" and p_entry.get("nuclear") is None:
                    report_invalid = True
                    break
                if compare_mode == "Cytoplasm Masks" and p_entry.get("cytoplasm") is None:
                    report_invalid = True
                    break
                if compare_mode == "Both" and affected_compartments.get(p_name):
                    report_invalid = True
                    break

            if report_invalid:
                state.disagreement_report = None
                state.disagreement_heatmap = None
                if hasattr(self, "_ctx") and self._ctx is not None:
                    self._ctx.flagged_cells = []
                    self._ctx.current_issue_idx = -1

                overlay_names = (
                    "Disagreement Heatmap",
                    "Disagreement Contours",
                    "Method Comparison Overlay",
                    "Active Disagreement Isolation",
                    "Review BBox",
                )
                if viewer is not None and hasattr(viewer, "layers"):
                    prev_bulk_inner = getattr(self, "_bulk_removing_layers", False)
                    self._bulk_removing_layers = True
                    try:
                        for ov_name in overlay_names:
                            if ov_name in viewer.layers:
                                try:
                                    viewer.layers.remove(viewer.layers[ov_name])
                                except Exception:
                                    pass
                    finally:
                        self._bulk_removing_layers = prev_bulk_inner

                if lw is not None and hasattr(lw, "sync_disagreement_method_rows"):
                    lw.sync_disagreement_method_rows(None, {})
                rsvc = getattr(self, "review_svc", None)
                if rsvc is not None and isinstance(
                    getattr(rsvc, "_dismissed_qc_methods", None), set
                ):
                    rsvc._dismissed_qc_methods.clear()

                dp = getattr(self, "disagreement_panel", None)
                if dp is not None:
                    preserved_final = (
                        FINAL_CURATED_MASK_NAME in seg_res
                        if isinstance(seg_res, dict)
                        else False
                    )
                    prev_status_txt = (
                        dp.lbl_final_mask_status.text()
                        if (preserved_final and hasattr(dp, "lbl_final_mask_status"))
                        else ""
                    )
                    if hasattr(dp, "clear_sample_state"):
                        dp.clear_sample_state()
                    if (
                        preserved_final
                        and prev_status_txt
                        and hasattr(dp, "set_final_mask_status")
                    ):
                        dp.set_final_mask_status(prev_status_txt, active=True)

        masks_map = getattr(state, "masks_map", None)
        if isinstance(masks_map, dict):
            for sn, _p, _c in removed_pipe_events:
                tsn = sn or cur_sample
                if not tsn or tsn in live_mask_samples:
                    continue
                has_batch = isinstance(batch_res, dict) and bool(batch_res.get(tsn))
                has_saved = isinstance(saved_idx, dict) and bool(saved_idx.get(tsn))
                has_single = (
                    not is_multi
                    and tsn == cur_sample
                    and isinstance(seg_res, dict)
                    and bool(seg_res)
                )
                if not has_batch and not has_saved and not has_single:
                    masks_map.pop(tsn, None)

        if hasattr(self, "_sync_segmentation_sources"):
            self._sync_segmentation_sources()

        sp = getattr(self, "segmentation_panel", None)
        if sp is not None and (not isinstance(seg_res, dict) or not seg_res):
            if hasattr(sp, "lbl_disagreement_status"):
                sp.lbl_disagreement_status.setText("Pending Masks")
            if hasattr(sp, "lbl_studio_summary"):
                sp.lbl_studio_summary.setText(
                    "Pipelines: 0 applied | Disagreements: Ready | Features: Idle"
                )
        if sp is not None and getattr(sp, "popup_dialog", None) is not None:
            popup = sp.popup_dialog
            if hasattr(popup, "isVisible") and popup.isVisible() and hasattr(
                popup, "refresh_data"
            ):
                popup.refresh_data()

        if removed_heatmap or removed_contours or removed_method_comparison:
            dp = getattr(self, "disagreement_panel", None)
            has_hm = (
                viewer is not None
                and hasattr(viewer, "layers")
                and "Disagreement Heatmap" in viewer.layers
            )
            has_cnt = (
                viewer is not None
                and hasattr(viewer, "layers")
                and "Disagreement Contours" in viewer.layers
            )
            has_mc = (
                viewer is not None
                and hasattr(viewer, "layers")
                and "Method Comparison Overlay" in viewer.layers
            )
            if (
                removed_heatmap
                and not has_hm
                and dp is not None
                and hasattr(dp, "chk_show_heatmap")
                and dp.chk_show_heatmap.isChecked()
            ):
                dp.chk_show_heatmap.blockSignals(True)
                dp.chk_show_heatmap.setChecked(False)
                dp.chk_show_heatmap.blockSignals(False)

            by_method = (
                dp.get_overlay_color_mode() == "Color by Method"
                if (dp is not None and hasattr(dp, "get_overlay_color_mode"))
                else True
            )
            should_uncheck_contours = (
                removed_contours and not has_cnt and (not by_method or not has_mc)
            ) or (
                removed_method_comparison and not has_mc and (by_method or not has_cnt)
            )
            if (
                should_uncheck_contours
                and dp is not None
                and hasattr(dp, "chk_show_contours")
                and dp.chk_show_contours.isChecked()
            ):
                dp.chk_show_contours.blockSignals(True)
                dp.chk_show_contours.setChecked(False)
                dp.chk_show_contours.blockSignals(False)

            any_qc_active = (
                viewer is not None
                and hasattr(viewer, "layers")
                and any(
                    ov_n in viewer.layers
                    and bool(getattr(viewer.layers[ov_n], "visible", False))
                    for ov_n in (
                        "Disagreement Heatmap",
                        "Disagreement Contours",
                        "Method Comparison Overlay",
                    )
                )
            )
            if not any_qc_active:
                rsvc = getattr(self, "review_svc", None)
                if rsvc is not None and hasattr(
                    rsvc, "_sync_filled_mask_visibility_for_qc"
                ):
                    rsvc._sync_filled_mask_visibility_for_qc(False)

        ms_svc = getattr(self, "multi_sample_svc", None)
        if ms_svc is not None and hasattr(ms_svc, "_sync_centroid_legend_mode"):
            ms_svc._sync_centroid_legend_mode()

        if hasattr(self, "_refresh_outer_contour_layers"):
            self._refresh_outer_contour_layers()
        if hasattr(self, "_refresh_canvas_legend"):
            self._refresh_canvas_legend()

    @staticmethod
    def _extract_layer_style_hex(layer: Any, prop_name: str) -> Optional[str]:
        """Extract representative hex color for a layer after a face or edge update."""
        meta = getattr(layer, "metadata", None)
        shape_types = {
            str(st).lower() for st in (getattr(layer, "shape_type", None) or [])
        }
        shapes_style = meta.get("shapes_style") if isinstance(meta, dict) else None
        is_line = (shapes_style == "line") or (
            bool(shape_types) and shape_types <= {"line", "path"}
        )

        raw_color: Any = None
        if prop_name == "face_color":
            raw_color = getattr(layer, "face_color", None)
            if raw_color is None or (
                isinstance(raw_color, np.ndarray) and raw_color.size == 0
            ):
                raw_color = getattr(layer, "current_face_color", None)
        elif prop_name == "edge_color":
            if hasattr(layer, "shape_type") and not is_line:
                face_arr = getattr(layer, "face_color", None)
                try:
                    fa = np.asarray(face_arr, dtype=float)
                    sample_a = (
                        float(fa[0, 3])
                        if (fa.ndim >= 2 and fa.shape[0] > 0 and fa.shape[1] >= 4)
                        else (float(fa[3]) if (fa.ndim == 1 and fa.shape[0] >= 4) else 0.0)
                    )
                except Exception:
                    sample_a = 0.0
                if shapes_style == "filled_polygon" or sample_a >= 0.15:
                    return None
            raw_color = getattr(layer, "edge_color", None)
            if raw_color is None or (
                isinstance(raw_color, np.ndarray) and raw_color.size == 0
            ):
                raw_color = getattr(layer, "current_edge_color", None)

        if raw_color is not None:
            try:
                if isinstance(raw_color, np.ndarray):
                    if raw_color.size == 0:
                        return None
                    sample = raw_color[0] if raw_color.ndim >= 2 else raw_color
                    rgba = mcolors.to_rgba(sample)
                elif isinstance(raw_color, (list, tuple)) and raw_color and isinstance(
                    raw_color[0], (list, tuple, np.ndarray)
                ):
                    rgba = mcolors.to_rgba(raw_color[0])
                else:
                    rgba = mcolors.to_rgba(raw_color)
                if rgba[3] > 0.0:
                    return mcolors.to_hex(rgba, keep_alpha=False)
            except (ValueError, TypeError, IndexError):
                pass
        if isinstance(meta, dict) and meta.get("legend_color"):
            try:
                return mcolors.to_hex(meta["legend_color"], keep_alpha=False)
            except (ValueError, TypeError):
                pass
        return None

    def _refresh_canvas_legend(self) -> None:
        """Refresh the on-canvas floating legend overlay when attached."""
        cw = getattr(self, "control_widget", None)
        if cw is None:
            return
        seen: set[int] = set()
        for attr in ("canvas_legend", "custom_legend", "legend_overlay"):
            overlay = getattr(cw, attr, None)
            if overlay is None or id(overlay) in seen:
                continue
            seen.add(id(overlay))
            if hasattr(overlay, "refresh") and callable(overlay.refresh):
                overlay.refresh()
            elif hasattr(overlay, "_update_legend") and callable(overlay._update_legend):
                overlay._update_legend()
            if hasattr(overlay, "flush_pending_refresh") and callable(
                overlay.flush_pending_refresh
            ):
                overlay.flush_pending_refresh()

    def _schedule_canvas_legend_refresh(self) -> None:
        """Schedule a coalesced single-shot redraw on the on-canvas legend overlay."""
        cw = getattr(self, "control_widget", None)
        if cw is None:
            return
        seen: set[int] = set()
        for attr in ("canvas_legend", "custom_legend", "legend_overlay"):
            overlay = getattr(cw, attr, None)
            if overlay is None or id(overlay) in seen:
                continue
            seen.add(id(overlay))
            if hasattr(overlay, "_schedule_refresh") and callable(overlay._schedule_refresh):
                overlay._schedule_refresh()
            elif hasattr(overlay, "refresh") and callable(overlay.refresh):
                overlay.refresh()

    def _sync_legend_swatch_for_layer(self, layer: Any, hex_c: str) -> None:
        """Propagate layer color updates back to Legend rows, color_svc, and sibling layers."""
        lw = getattr(self, "legend_widget", None)
        lbase = get_layer_base_name(layer)
        lname = str(getattr(layer, "name", "") or "")
        ltype = get_layer_type(layer)
        meta = getattr(layer, "metadata", None)
        meta_base = (
            str(meta.get("base_name", "")).strip()
            if isinstance(meta, dict) and meta.get("base_name")
            else ""
        )
        cand_names = {n for n in (lbase, lname, meta_base) if n}
        seg_names = set(cand_names)
        if ltype == "bounds" or lname.startswith("Bounds - "):
            seg_names.add("Sample Bounds")
        elif ltype == "tissue_boundary" or lname.startswith("Boundary - "):
            seg_names.add("Tissue Boundaries")

        is_channel_match = ltype == "channel"
        if lw is not None:
            chan_reg = getattr(lw, "_channel_registry", None)
            if isinstance(chan_reg, dict):
                for c_key in cand_names:
                    if c_key in chan_reg and isinstance(chan_reg[c_key], dict):
                        chan_reg[c_key]["color"] = hex_c
                        is_channel_match = True
            mirrors_map = getattr(lw, "_channel_row_mirrors", None)
            if isinstance(mirrors_map, dict):
                for c_key in cand_names:
                    for m_row in mirrors_map.get(c_key, ()):
                        if hasattr(m_row, "update_swatch_display"):
                            m_row.update_swatch_display(hex_c)

            for row_list, target_names in (
                (getattr(lw, "channel_rows", []), cand_names),
                (getattr(lw, "ref_ct_rows", []), cand_names),
                (getattr(lw, "cn_rows", []), cand_names),
                (getattr(lw, "seg_rows", []), seg_names),
                (getattr(lw, "spatial_overlay_rows", []), seg_names),
                (getattr(lw, "disagreement_rows", []), cand_names),
                (getattr(lw, "disagreement_method_rows", []), cand_names),
            ):
                for row in row_list:
                    if getattr(row, "name", None) in target_names and hasattr(
                        row, "update_swatch_display"
                    ):
                        row.update_swatch_display(hex_c)
            sample_name = get_layer_sample_name(layer)
            s_groups = getattr(lw, "sample_group_widgets", {}) or {}
            if sample_name and sample_name in s_groups:
                sg = s_groups[sample_name]
                for disp_name in (
                    sg.iter_child_keys()
                    if hasattr(sg, "iter_child_keys")
                    else list(getattr(sg, "child_rows", {}).keys())
                ):
                    s_lyrs = (getattr(sg, "child_layers", {}) or {}).get(disp_name, ())
                    if disp_name in cand_names or any(x is layer for x in s_lyrs):
                        if hasattr(sg, "set_child_color_display"):
                            sg.set_child_color_display(disp_name, hex_c)
                        elif disp_name in getattr(sg, "child_rows", {}):
                            sg.child_rows[disp_name].update_swatch_display(hex_c)

        if is_channel_match and lbase:
            state = getattr(self, "state", None)
            if state is not None and hasattr(state, "channel_colors"):
                state.channel_colors[lbase] = hex_c
                state.channel_colors[lbase.lower()] = hex_c
                state.channel_colors[lbase.upper()] = hex_c
            csvc = getattr(self, "color_svc", None)
            if csvc is not None and hasattr(csvc, "default_colors"):
                csvc.default_colors[lbase] = hex_c
                csvc.default_colors[lbase.lower()] = hex_c
                csvc.default_colors[lbase.upper()] = hex_c
            msvc = getattr(self, "multi_sample_svc", None)
            if msvc is not None and hasattr(msvc, "DEFAULT_COLORS"):
                msvc.DEFAULT_COLORS[lbase] = hex_c
                msvc.DEFAULT_COLORS[lbase.lower()] = hex_c
                msvc.DEFAULT_COLORS[lbase.upper()] = hex_c
            if hasattr(self, "_schedule_hotspot_marker_visuals"):
                self._schedule_hotspot_marker_visuals()

        if ltype == "phenotype" and lbase:
            state = getattr(self, "state", None)
            if state is not None and hasattr(state, "celltype_colors"):
                state.celltype_colors[lbase] = hex_c
                state.celltype_colors[lbase.lower()] = hex_c
            csvc = getattr(self, "color_svc", None)
            if csvc is not None and hasattr(csvc, "celltype_colors"):
                csvc.celltype_colors[lbase] = hex_c
                csvc.celltype_colors[lbase.lower()] = hex_c
            msvc = getattr(self, "multi_sample_svc", None)
            if msvc is not None and hasattr(msvc, "CELLTYPE_COLORS"):
                msvc.CELLTYPE_COLORS[lbase] = hex_c
                msvc.CELLTYPE_COLORS[lbase.lower()] = hex_c

            viewer = getattr(self, "viewer", None)
            if viewer is not None:
                for sib in getattr(viewer, "layers", []):
                    if (
                        sib is layer
                        or get_layer_type(sib) != "phenotype"
                        or get_layer_base_name(sib) != lbase
                    ):
                        continue
                    prev_sync = getattr(sib, "_iris_prop_syncing", False)
                    sib._iris_prop_syncing = True
                    try:
                        if hasattr(sib, "face_color") and not hasattr(sib, "shape_type"):
                            smeta = getattr(sib, "metadata", None)
                            sdata = getattr(sib, "data", None)
                            if isinstance(smeta, dict) and (
                                "phenotype_alpha" in smeta or "cell_phenotypes" in smeta
                            ):
                                try:
                                    p_alpha = float(smeta.get("phenotype_alpha", 0.5))
                                except (TypeError, ValueError):
                                    p_alpha = 0.5
                                rgb = mcolors.to_rgb(hex_c)
                                rgba = [float(rgb[0]), float(rgb[1]), float(rgb[2]), p_alpha]
                                if hasattr(sib, "current_face_color"):
                                    sib.current_face_color = rgba
                                if sdata is None or len(sdata) > 0:
                                    n_pts = len(sdata) if sdata is not None else 0
                                    sib.face_color = (
                                        np.tile(
                                            np.array(rgba, dtype=np.float32),
                                            (n_pts, 1),
                                        )
                                        if n_pts > 0
                                        else rgba
                                    )
                            else:
                                if hasattr(sib, "current_face_color"):
                                    sib.current_face_color = hex_c
                                if sdata is None or len(sdata) > 0:
                                    sib.face_color = hex_c
                            if isinstance(smeta, dict):
                                smeta["legend_color"] = hex_c
                    except Exception:
                        pass
                    finally:
                        sib._iris_prop_syncing = prev_sync

            if csvc is not None and hasattr(csvc, "refresh_phenotype_linked_layers"):
                csvc.refresh_phenotype_linked_layers()

    def _on_napari_layer_style_changed(
        self, layer: Any, prop_name: str, _value: Any = None
    ) -> None:
        """Handle two-way style updates triggered from native Napari layer controls."""
        if layer is None or getattr(self, "_syncing_napari_style", False):
            return
        self._syncing_napari_style = True
        try:
            meta = getattr(layer, "metadata", None)
            ltype = get_layer_type(layer)
            lbase = get_layer_base_name(layer)

            if prop_name == "name":
                old_base = str(getattr(layer, "_iris_last_base_name", "") or "").strip()
                new_base = lbase
                layer._iris_last_base_name = new_base
                lw = getattr(self, "legend_widget", None)
                if lw is not None and hasattr(lw, "rename_row"):
                    lw.rename_row(old_base, new_base, layer=layer)

                if old_base and new_base and old_base != new_base:
                    state = getattr(self, "state", None)
                    if state is not None:
                        if ltype == "channel":
                            cc = getattr(state, "channel_colors", None)
                            if isinstance(cc, dict):
                                old_col = (
                                    cc.pop(old_base, None)
                                    or cc.pop(old_base.lower(), None)
                                    or cc.pop(old_base.upper(), None)
                                )
                                if old_col:
                                    cc[new_base] = old_col
                                    cc[new_base.lower()] = old_col
                                    cc[new_base.upper()] = old_col
                            if isinstance(getattr(state, "markers", None), list):
                                state.markers = [
                                    new_base if m == old_base else m
                                    for m in state.markers
                                ]
                        ps = getattr(state, "persistent_settings", None)
                        if isinstance(ps, dict) and old_base in ps:
                            moved_cfg = ps.pop(old_base)
                            ps.setdefault(new_base, {}).update(moved_cfg)
                            if ltype == "channel":
                                for k_old, k_new in (
                                    (old_base.lower(), new_base.lower()),
                                    (old_base.upper(), new_base.upper()),
                                ):
                                    if k_old in ps:
                                        ps.setdefault(k_new, {}).update(ps.pop(k_old))

                    if isinstance(getattr(self, "added_legend_entries", None), set):
                        if old_base in self.added_legend_entries:
                            self.added_legend_entries.discard(old_base)
                            self.added_legend_entries.add(new_base)
                    msvc = getattr(self, "multi_sample_svc", None)
                    if msvc is not None and isinstance(
                        getattr(msvc, "_added_master_legends", None), set
                    ):
                        if old_base in msvc._added_master_legends:
                            msvc._added_master_legends.discard(old_base)
                            msvc._added_master_legends.add(new_base)

                    viewer = getattr(self, "viewer", None)
                    layer_idx = get_viewer_layer_index(viewer) if viewer is not None else None
                    if viewer is not None:
                        for sib in list(getattr(viewer, "layers", [])):
                            if sib is layer or get_layer_base_name(sib) != old_base:
                                continue
                            if type(sib).__name__ != type(layer).__name__:
                                continue
                            prev_sync = getattr(sib, "_iris_prop_syncing", False)
                            sib._iris_prop_syncing = True
                            try:
                                smeta = getattr(sib, "metadata", None)
                                if isinstance(smeta, dict):
                                    smeta["base_name"] = new_base
                                    if smeta.get("marker") == old_base:
                                        smeta["marker"] = new_base
                                    if smeta.get("segmentation_name") == old_base:
                                        smeta["segmentation_name"] = new_base
                                sib._iris_last_base_name = new_base
                                sib_sn = get_layer_sample_name(sib)
                                sib_raw = str(getattr(sib, "name", "") or "")
                                if sib_sn and sib_raw.endswith(f" - {sib_sn}"):
                                    sib.name = f"{new_base} - {sib_sn}"
                                else:
                                    sib.name = new_base
                                if layer_idx is not None:
                                    layer_idx.refresh_layer(sib)
                            except Exception:
                                pass
                            finally:
                                sib._iris_prop_syncing = prev_sync

                self._schedule_canvas_legend_refresh()
                return

            is_centroid_pheno = (
                ltype == "phenotype"
                and isinstance(meta, dict)
                and meta.get("representation") == "centroid"
            )
            is_consolidated_cent = is_consolidated_centroid_layer(layer)

            if prop_name == "size" and (is_centroid_pheno or is_consolidated_cent):
                try:
                    raw_sz = float(np.mean(getattr(layer, "size", 6.0)))
                except (TypeError, ValueError):
                    raw_sz = 6.0
                if not np.isfinite(raw_sz) or raw_sz <= 0.0:
                    return
                clamped = max(1.0, min(200.0, raw_sz))
                pt_val: Union[int, float] = (
                    int(round(clamped))
                    if abs(clamped - round(clamped)) < 1e-6
                    else round(clamped, 3)
                )
                if hasattr(self, "state") and hasattr(self.state, "centroid_point_size"):
                    self.state.centroid_point_size = pt_val
                    setattr(self.state, "_centroid_size_user_set", True)

                viewer = getattr(self, "viewer", None)
                if viewer is not None and lbase:
                    for sib in getattr(viewer, "layers", []):
                        if sib is layer:
                            continue
                        if is_consolidated_centroid_layer(sib):
                            refresh_consolidated_centroid_layer(
                                sib, sync_visibility=False, size_px=clamped
                            )
                            continue
                        sib_meta = getattr(sib, "metadata", None)
                        if (
                            get_layer_type(sib) != "phenotype"
                            or get_layer_base_name(sib) != lbase
                            or not isinstance(sib_meta, dict)
                            or sib_meta.get("representation") != "centroid"
                        ):
                            continue
                        prev_sync = getattr(sib, "_iris_prop_syncing", False)
                        sib._iris_prop_syncing = True
                        try:
                            if hasattr(sib, "current_size"):
                                sib.current_size = clamped
                            sdata = getattr(sib, "data", None)
                            if (sdata is None or len(sdata) > 0) and hasattr(sib, "size"):
                                sib.size = clamped
                        except Exception:
                            pass
                        finally:
                            sib._iris_prop_syncing = prev_sync

                lw = getattr(self, "legend_widget", None)
                if lw is not None:
                    if hasattr(lw, "set_centroid_size_px") and callable(
                        lw.set_centroid_size_px
                    ):
                        lw.set_centroid_size_px(clamped, emit=False)
                    elif hasattr(lw, "spin_centroid_size"):
                        lw.spin_centroid_size.blockSignals(True)
                        try:
                            lw.spin_centroid_size.setValue(clamped)
                        finally:
                            lw.spin_centroid_size.blockSignals(False)
                return

            if prop_name in ("face_color", "edge_color"):
                hex_c = self._extract_layer_style_hex(layer, prop_name)
                if hex_c:
                    self._sync_legend_swatch_for_layer(layer, hex_c)
                self._schedule_canvas_legend_refresh()
                return

            if prop_name in ("border_color", "symbol") and (
                is_centroid_pheno or is_consolidated_cent
            ) and lbase:
                viewer = getattr(self, "viewer", None)
                if viewer is None:
                    return
                for sib in getattr(viewer, "layers", []):
                    sib_meta = getattr(sib, "metadata", None)
                    sib_is_cent = is_consolidated_centroid_layer(sib) or (
                        get_layer_type(sib) == "phenotype"
                        and get_layer_base_name(sib) == lbase
                        and isinstance(sib_meta, dict)
                        and sib_meta.get("representation") == "centroid"
                    )
                    if sib is layer or not sib_is_cent:
                        continue
                    prev_sync = getattr(sib, "_iris_prop_syncing", False)
                    sib._iris_prop_syncing = True
                    try:
                        sdata = getattr(sib, "data", None)
                        has_pts = sdata is None or len(sdata) > 0
                        if prop_name == "border_color" and hasattr(sib, "border_color"):
                            if hasattr(sib, "border_width"):
                                sib.border_width = getattr(layer, "border_width", 0.05)
                            cur_bc = getattr(layer, "current_border_color", None)
                            if cur_bc is not None and hasattr(sib, "current_border_color"):
                                sib.current_border_color = cur_bc
                            if has_pts:
                                sib.border_color = getattr(layer, "border_color", cur_bc)
                        elif prop_name == "symbol" and hasattr(sib, "symbol"):
                            cur_sym = getattr(layer, "current_symbol", None)
                            if cur_sym is not None and hasattr(sib, "current_symbol"):
                                sib.current_symbol = cur_sym
                            if has_pts and cur_sym is not None:
                                sib.symbol = cur_sym
                    except Exception:
                        pass
                    finally:
                        sib._iris_prop_syncing = prev_sync
                return

            if prop_name in (
                "opacity",
                "contour",
                "blending",
                "colormap",
                "color",
                "contrast_limits",
            ):
                state = getattr(self, "state", None)
                is_analyzer_overlay = isinstance(meta, dict) and bool(
                    meta.get("iris_neighborhood_overlay") or meta.get("analyzer_tab")
                )
                skip_persist_types = {
                    "bounds",
                    "tissue_boundary",
                    "artifact_annotations",
                    "roi_preview",
                    "review_bbox",
                    "disagreement_isolation",
                    "outer_mask_contour",
                }
                if (
                    state is not None
                    and isinstance(getattr(state, "persistent_settings", None), dict)
                    and lbase
                    and ltype not in skip_persist_types
                    and hasattr(layer, prop_name)
                ):
                    p_val = getattr(layer, prop_name)
                    state.persistent_settings.setdefault(lbase, {})[prop_name] = p_val
                    if ltype == "channel":
                        state.persistent_settings.setdefault(lbase.lower(), {})[
                            prop_name
                        ] = p_val
                        state.persistent_settings.setdefault(lbase.upper(), {})[
                            prop_name
                        ] = p_val

                if prop_name in ("opacity", "contour"):
                    lw = getattr(self, "legend_widget", None)
                    if lw is not None and hasattr(
                        lw, "sync_seg_quick_controls_from_layer"
                    ):
                        lw.sync_seg_quick_controls_from_layer(layer, prop_name)

                viewer = getattr(self, "viewer", None)
                if viewer is not None and lbase:
                    val = getattr(layer, prop_name, None)
                    for sib in getattr(viewer, "layers", []):
                        if sib is layer or not hasattr(sib, prop_name):
                            continue
                        if (
                            get_layer_base_name(sib) != lbase
                            and getattr(sib, "name", "") != lbase
                        ):
                            continue
                        if type(sib).__name__ != type(layer).__name__:
                            continue
                        if not layer_prop_differs(sib, prop_name, val):
                            continue
                        prev_sync = getattr(sib, "_iris_prop_syncing", False)
                        sib._iris_prop_syncing = True
                        sib._iris_ms_syncing = True
                        try:
                            setattr(sib, prop_name, val)
                        except Exception:
                            pass
                        finally:
                            sib._iris_ms_syncing = False
                            sib._iris_prop_syncing = prev_sync

                if (
                    prop_name == "colormap"
                    and not is_analyzer_overlay
                    and lbase
                    and not (
                        isinstance(meta, dict)
                        and isinstance(meta.get("niche_colors"), dict)
                    )
                ):
                    cmap = getattr(layer, "colormap", None)
                    cols = getattr(cmap, "colors", None)
                    if cols is not None and len(cols) > 0:
                        try:
                            hex_c = mcolors.to_hex(cols[-1][:3], keep_alpha=False)
                            self._sync_legend_swatch_for_layer(layer, hex_c)
                        except Exception:
                            pass

                if prop_name != "opacity":
                    self._schedule_canvas_legend_refresh()
        finally:
            self._syncing_napari_style = False

    def _on_outer_contour_changed(
        self, enabled: bool, color: str, width: int
    ) -> None:
        """Update outer segmentation contour settings in state and refresh canvas."""
        state = getattr(self, "state", None)
        if state is not None:
            state.outer_contour_enabled = bool(enabled)
            state.outer_contour_color = str(color or "#111111").strip() or "#111111"
            try:
                state.outer_contour_width = max(1, min(5, int(width)))
            except (TypeError, ValueError):
                state.outer_contour_width = 1
        self._refresh_outer_contour_layers()

    def _resolve_outer_contour_mask_2d(
        self, sample_name: str, active_count: int
    ) -> Optional[np.ndarray]:
        """Resolve the active 2D nuclear/primary segmentation mask for *sample_name*."""
        state = getattr(self, "state", None)
        viewer = getattr(self, "viewer", None)
        cand: Any = None
        if state is not None:
            cand = getattr(state, "masks_map", {}).get(sample_name)
            if cand is None and (
                sample_name == getattr(state, "current_sample_name", None)
                or active_count == 1
            ):
                nuc, cyto = state.get_active_masks()
                if _has_positive_labels(nuc):
                    cand = nuc
                elif _has_positive_labels(cyto):
                    cand = cyto
                else:
                    cand = getattr(state, "current_mask", None)

        if cand is None and viewer is not None:
            fallback_lyr: Any = None
            for lyr in getattr(viewer, "layers", []):
                if type(lyr).__name__ != "Labels" and get_layer_type(lyr) != "segmentation":
                    continue
                if get_layer_type(lyr) in ("annotated_regions", "artifact_exclusion"):
                    continue
                lsample = get_layer_sample_name(lyr)
                if lsample != sample_name and not (active_count == 1 and lsample is None):
                    continue
                lname = str(getattr(lyr, "name", "") or "").lower()
                if "cyto" not in lname and getattr(lyr, "visible", False):
                    fallback_lyr = lyr
                    break
                if fallback_lyr is None:
                    fallback_lyr = lyr
            if fallback_lyr is not None:
                cand = getattr(fallback_lyr, "data", None)

        if cand is None:
            return None
        arr = np.asarray(cand)
        if arr.ndim == 3:
            arr = arr[0]
        if arr.ndim != 2 or not _has_positive_labels(arr):
            return None
        return arr

    def _refresh_outer_contour_layers(self) -> None:
        """Rebuild or remove independent outer cell contour overlay layers."""
        if getattr(self, "_refreshing_outer_contours", False):
            return
        viewer = getattr(self, "viewer", None)
        state = getattr(self, "state", None)
        if viewer is None or state is None:
            return

        self._refreshing_outer_contours = True
        try:
            self._refresh_outer_contour_layers_impl(viewer, state)
        finally:
            self._refreshing_outer_contours = False

    def _refresh_outer_contour_layers_impl(self, viewer: Any, state: Any) -> None:
        to_remove = [
            lyr
            for lyr in list(getattr(viewer, "layers", []))
            if get_layer_type(lyr) == "outer_mask_contour"
            or str(getattr(lyr, "name", "")).startswith("Cell Outer Contour")
        ]
        sample_layers_map = getattr(state, "sample_layers_map", None) or {}
        prev_clr = getattr(self, "_clearing_layers", False)
        self._clearing_layers = True
        try:
            for lyr in to_remove:
                try:
                    viewer.layers.remove(lyr)
                except Exception:
                    pass
                for s_list in sample_layers_map.values():
                    if lyr in s_list:
                        s_list.remove(lyr)
        finally:
            self._clearing_layers = prev_clr

        if not getattr(state, "outer_contour_enabled", False):
            return

        if sample_layers_map:
            active_samples = list(sample_layers_map.keys())
        elif getattr(state, "current_sample_name", None):
            active_samples = [str(state.current_sample_name)]
        else:
            nuc, cyto = state.get_active_masks()
            if _has_positive_labels(nuc) or _has_positive_labels(cyto):
                active_samples = ["Sample"]
            else:
                active_samples = []

        if not active_samples:
            return

        from skimage.segmentation import find_boundaries

        try:
            rgb = list(mcolors.to_rgb(getattr(state, "outer_contour_color", "#111111")))
        except Exception:
            rgb = list(mcolors.to_rgb("#111111"))
        cmap = Colormap(
            np.array([[0.0, 0.0, 0.0, 0.0], rgb + [1.0]], dtype=np.float32),
            name="iris_outer_contour",
        )
        width = max(1, min(5, int(getattr(state, "outer_contour_width", 1) or 1)))
        is_multi = len(active_samples) > 1 or bool(
            getattr(state, "multi_sample_images", None)
        )
        default_scale = self._get_scale_val()

        mosaic_slots = getattr(state, "mosaic_core_slots", None) or {}
        if mosaic_slots:
            nuc_mosaic = next(
                (
                    l
                    for l in getattr(viewer, "layers", [])
                    if (getattr(l, "metadata", None) or {}).get("mosaic")
                    and get_layer_type(l) == "segmentation"
                ),
                None,
            )
            if nuc_mosaic is not None:
                import dask.array as da

                raw_data = getattr(nuc_mosaic, "data", None)
                lvl0 = raw_data[0] if isinstance(raw_data, (list, tuple)) else raw_data
                if lvl0 is not None:
                    d_mask = (
                        lvl0
                        if hasattr(lvl0, "compute") and hasattr(lvl0, "chunks")
                        else da.from_array(np.asarray(lvl0), chunks=(1024, 1024))
                    )

                    def _contour_block(block: np.ndarray) -> np.ndarray:
                        arr = np.asarray(block)
                        if not np.any(arr > 0):
                            return np.zeros(arr.shape, dtype=np.uint8)
                        b_mask = find_boundaries(arr, connectivity=1, mode="outer")
                        if width > 1:
                            from skimage.morphology import binary_dilation

                            b_mask = binary_dilation(
                                b_mask, footprint=np.ones((width, width), dtype=bool)
                            )
                        return b_mask.astype(np.uint8)

                    c_da = d_mask.map_overlap(
                        _contour_block,
                        depth=width,
                        boundary=0,
                        dtype=np.uint8,
                        meta=np.empty((0, 0), dtype=np.uint8),
                    )
                    m_scale = tuple(getattr(nuc_mosaic, "scale", (default_scale, default_scale)))
                    viewer.add_image(
                        c_da,
                        name="Cell Outer Contour",
                        blending="translucent",
                        colormap=cmap,
                        contrast_limits=[0, 1],
                        opacity=1.0,
                        visible=True,
                        scale=m_scale,
                        metadata={
                            "base_name": "Cell Outer Contour",
                            "layer_type": "outer_mask_contour",
                            "mosaic": True,
                        },
                    )
            return

        for sample_name in active_samples:
            mask_2d = self._resolve_outer_contour_mask_2d(
                sample_name, len(active_samples)
            )
            if mask_2d is None:
                continue

            borders = find_boundaries(mask_2d, connectivity=1, mode="outer")
            if width > 1:
                from skimage.morphology import binary_dilation

                borders = binary_dilation(
                    borders, footprint=np.ones((width, width), dtype=bool)
                )
            border_u8 = borders.astype(np.uint8)

            s_layers = sample_layers_map.get(sample_name, [])
            ref_lyr = next(
                (
                    l
                    for l in s_layers
                    if getattr(l, "name", "") == f"Bounds - {sample_name}"
                ),
                None,
            ) or (s_layers[0] if s_layers else None)
            if ref_lyr is None:
                ref_lyr = next(
                    (
                        l
                        for l in getattr(viewer, "layers", [])
                        if get_layer_sample_name(l) == sample_name
                    ),
                    None,
                )

            layer_scale = (
                tuple(getattr(ref_lyr, "scale", (default_scale, default_scale)))
                if ref_lyr is not None
                else (default_scale, default_scale)
            )
            layer_translate = (
                tuple(getattr(ref_lyr, "translate", (0.0, 0.0)))
                if ref_lyr is not None
                else (0.0, 0.0)
            )
            layer_name = (
                f"Cell Outer Contour - {sample_name}"
                if is_multi
                else "Cell Outer Contour"
            )
            contour_lyr = viewer.add_image(
                border_u8,
                name=layer_name,
                blending="translucent",
                colormap=cmap,
                contrast_limits=[0, 1],
                opacity=1.0,
                visible=True,
                scale=layer_scale,
                translate=layer_translate,
                metadata={
                    "sample_name": sample_name,
                    "base_name": "Cell Outer Contour",
                    "layer_type": "outer_mask_contour",
                },
            )
            try:
                contour_lyr.translate = layer_translate
            except Exception:
                pass
            if sample_name in sample_layers_map:
                sample_layers_map[sample_name].append(contour_lyr)

    def _ensure_hotspot_marker_sync_timer(self) -> QTimer:
        timer = getattr(self, "_hotspot_marker_sync_timer", None)
        if timer is None:
            dp = getattr(self, "disagreement_panel", None)
            parent = dp if isinstance(dp, QObject) else None
            timer = QTimer(parent)
            timer.setSingleShot(True)
            timer.setInterval(40)
            timer.timeout.connect(self._flush_hotspot_marker_visuals)
            self._hotspot_marker_sync_timer = timer
        return timer

    def _flush_hotspot_marker_visuals(self) -> None:
        """Refresh docked and Studio hotspot previews after legend color/channel updates."""
        timer = getattr(self, "_hotspot_marker_sync_timer", None)
        if timer is not None:
            try:
                if timer.isActive():
                    timer.stop()
            except RuntimeError:
                pass

        dp = getattr(self, "disagreement_panel", None)
        if dp is not None and hasattr(dp, "refresh_marker_channels_and_colors"):
            try:
                dp.refresh_marker_channels_and_colors()
            except Exception:
                pass

        sp = getattr(self, "segmentation_panel", None)
        popup = getattr(sp, "popup_dialog", None) if sp is not None else None
        if popup is not None and hasattr(popup, "refresh_marker_channels_and_colors"):
            try:
                popup.refresh_marker_channels_and_colors()
            except Exception:
                pass

    def _schedule_hotspot_marker_visuals(self, *_args: Any) -> None:
        """Debounce rapid channel visibility or group updates before refreshing hotspots."""
        try:
            timer = self._ensure_hotspot_marker_sync_timer()
            timer.start()
        except RuntimeError:
            pass

    def _bind_layer_hotspot_marker_sync(self, event: Any) -> None:
        """Connect channel Image layer visibility events to hotspot marker sync."""
        layer = getattr(event, "value", event)
        if layer is None or getattr(layer, "_hotspot_vis_bound", False):
            return
        if isinstance(layer, (napari.layers.Labels, napari.layers.Shapes, napari.layers.Points)):
            return
        if type(layer).__name__ in {"Labels", "Shapes", "Points", "Vectors"}:
            return
        ltype = get_layer_type(layer)
        is_image_layer = (
            isinstance(layer, napari.layers.Image)
            or type(layer).__name__ == "Image"
            or ltype == "channel"
        )
        if not is_image_layer:
            return
        if ltype in {
            "phenotype",
            "segmentation",
            "bounds",
            "tissue_boundary",
            "centroids",
            "niches",
            "disagreement_method_overlay",
            "disagreement_isolation",
            "artifact_annotations",
            "annotated_regions",
            "artifact_exclusion",
            "outer_mask_contour",
        }:
            return
        if get_layer_base_name(layer) in {
            "Disagreement Heatmap",
            "Disagreement Contours",
            "Method Comparison Overlay",
            "Active Disagreement Isolation",
            "Segmentation Preview ROI",
            "Review BBox",
            "Curation Selection ROI",
            "Artifact QC Annotations",
            "Annotated Regions Mask",
            "Artifact Exclusion Mask",
            "Cell Outer Contour",
        }:
            return
        events = getattr(layer, "events", None)
        vis_event = getattr(events, "visible", None) if events is not None else None
        if vis_event is not None and hasattr(vis_event, "connect"):
            vis_event.connect(self._schedule_hotspot_marker_visuals)
            layer._hotspot_vis_bound = True

    def _bind_feature_signals(self) -> None:
        self.feature_panel.extractTriggered.connect(self._run_feature_extraction)
        if hasattr(self.feature_panel, "cancelTriggered") and hasattr(
            self, "_cancel_feature_extraction"
        ):
            self.feature_panel.cancelTriggered.connect(self._cancel_feature_extraction)
        self.feature_panel.exportTriggered.connect(self._export_features)
        self.feature_panel.maskSourceChanged.connect(self._on_active_segmentation_method_changed)

    def _bind_artifact_qc_signals(self) -> None:
        ap = getattr(self, "artifact_qc_panel", None)
        if ap is None:
            sp = getattr(self, "segmentation_panel", None)
            ap = getattr(sp, "artifact_qc_panel", None) if sp is not None else None
        if ap is None:
            return
        if hasattr(ap, "annotationToolRequested") and hasattr(
            self, "_on_artifact_annotation_tool_requested"
        ):
            ap.annotationToolRequested.connect(self._on_artifact_annotation_tool_requested)
        if hasattr(ap, "deleteSelectedAnnotationsRequested") and hasattr(
            self, "_on_delete_selected_artifact_annotations"
        ):
            ap.deleteSelectedAnnotationsRequested.connect(
                self._on_delete_selected_artifact_annotations
            )
        if hasattr(ap, "clearAnnotationsRequested") and hasattr(
            self, "_on_clear_artifact_annotations"
        ):
            ap.clearAnnotationsRequested.connect(self._on_clear_artifact_annotations)
        if hasattr(ap, "applyManualExclusionsRequested") and hasattr(
            self, "_on_apply_manual_exclusions"
        ):
            ap.applyManualExclusionsRequested.connect(self._on_apply_manual_exclusions)
        if hasattr(ap, "trainClassifierRequested") and hasattr(
            self, "_on_train_artifact_classifier"
        ):
            ap.trainClassifierRequested.connect(self._on_train_artifact_classifier)
        if hasattr(ap, "saveClassifierRequested") and hasattr(
            self, "_on_save_artifact_classifier"
        ):
            ap.saveClassifierRequested.connect(self._on_save_artifact_classifier)
        if hasattr(ap, "loadClassifierRequested") and hasattr(
            self, "_on_load_artifact_classifier"
        ):
            ap.loadClassifierRequested.connect(self._on_load_artifact_classifier)
        if hasattr(ap, "predictExclusionsRequested") and hasattr(
            self, "_on_predict_artifact_exclusions"
        ):
            ap.predictExclusionsRequested.connect(self._on_predict_artifact_exclusions)
        if hasattr(ap, "clearExclusionMaskRequested") and hasattr(
            self, "_on_clear_artifact_exclusion"
        ):
            ap.clearExclusionMaskRequested.connect(self._on_clear_artifact_exclusion)
        if hasattr(ap, "applyExclusionToggled") and hasattr(
            self, "_on_apply_artifact_exclusion_toggled"
        ):
            ap.applyExclusionToggled.connect(self._on_apply_artifact_exclusion_toggled)
        if hasattr(ap, "regionClassesChanged") and hasattr(
            self, "_on_region_classes_changed"
        ):
            ap.regionClassesChanged.connect(self._on_region_classes_changed)
        if hasattr(ap, "saveAnnotationsRequested") and hasattr(
            self, "_on_save_region_annotations"
        ):
            ap.saveAnnotationsRequested.connect(self._on_save_region_annotations)
        if hasattr(ap, "loadAnnotationsRequested") and hasattr(
            self, "_on_load_region_annotations"
        ):
            ap.loadAnnotationsRequested.connect(self._on_load_region_annotations)
        if hasattr(ap, "cancelRequested") and hasattr(
            self, "_cancel_artifact_qc_task"
        ):
            ap.cancelRequested.connect(self._cancel_artifact_qc_task)

    def _bind_multi_sample_signals(self) -> None:
        """Wire the MultiSampleComparisonWidget signals to MultiSampleService and state."""
        cw = self.comparison_widget
        cw.addSamplesTriggered.connect(self.multi_sample_svc.add_samples_to_canvas)
        cw.clearCanvasTriggered.connect(self.multi_sample_svc.clear_canvas)
        cw.clearCanvasTriggered.connect(self._sync_segmentation_sources)
        if hasattr(self, "_sync_sample_scope_bars"):
            cw.clearCanvasTriggered.connect(lambda: self._sync_sample_scope_bars())
        if hasattr(self, "_refresh_artifact_qc_summaries"):
            cw.clearCanvasTriggered.connect(lambda: self._refresh_artifact_qc_summaries())
        msw = getattr(self, "multi_sample_widget", None) or cw
        grid_sig = getattr(msw, "gridSpacingChanged", None)
        if grid_sig is not None and hasattr(grid_sig, "connect"):
            grid_sig.connect(self._on_grid_spacing_changed)

    def _on_grid_spacing_changed(self, *_args: Any) -> None:
        """Re-align active multi-sample TMA cores when grid spacing changes."""
        msw = getattr(self, "multi_sample_widget", None) or getattr(
            self, "comparison_widget", None
        )
        if msw is not None and hasattr(msw, "get_grid_gap"):
            self.state.canvas_grid_gap = int(msw.get_grid_gap())
        if len(self.state.loaded_canvas_samples) > 1:
            self.multi_sample_svc.align_samples_on_canvas()

    def _bind_curation_signals(self) -> None:
        """Bind mouse drag callbacks for curation interactions."""
        self.viewer.mouse_drag_callbacks.append(self.curation_svc.on_right_click)
        self.viewer.mouse_drag_callbacks.append(self.curation_svc.on_quick_curate_click)

    def _load_colors_smart(self, filepath: str) -> None:
        """Parse and apply color map definitions for markers or cell phenotypes."""
        import re

        import pandas as pd

        path_obj = Path(filepath)
        try:
            df = (
                pd.read_excel(filepath)
                if path_obj.suffix.lower() in (".xlsx", ".xls")
                else pd.read_csv(filepath)
            )
            cols = [re.sub(r"[^a-z0-9]", "", str(c).lower()) for c in df.columns]
        except Exception as e:
            QMessageBox.critical(self.control_widget, "Error", f"Failed to read file:\n{e}")
            return

        has_color = any(k in cols for k in ["colors", "color", "colours", "colour", "hex", "code"])
        has_markers = has_color and any(
            k in cols for k in ["markers", "marker", "channel", "channels", "target", "targets"]
        )
        has_celltypes = has_color and any(
            k in cols
            for k in [
                "celltypes",
                "celltype",
                "phenotype",
                "phenotypes",
                "label",
                "labels",
                "cluster",
                "clusters",
            ]
        )

        if not has_markers and not has_celltypes:
            QMessageBox.warning(
                self.control_widget,
                "Invalid Format",
                "File must contain a color column and either marker or cell type names.",
            )
            return

        if has_markers and has_celltypes:
            self.color_svc.load_channel_colors(filepath, show_dialog=False)
            self.color_svc.load_celltype_colors(filepath, show_dialog=False)
            QMessageBox.information(
                self.control_widget,
                "Success",
                "Updated channel marker and cell type colors from file.",
            )
        elif has_markers:
            self.color_svc.load_channel_colors(filepath, show_dialog=True)
        elif has_celltypes:
            self.color_svc.load_celltype_colors(filepath, show_dialog=True)

    # Interactive Review & Canvas Controls

    def _toggle_interactive_review(self, enabled: bool) -> None:
        """Toggle mouse click callbacks for interactive disagreement region inspection."""
        cb = self.review_svc.on_mouse_click
        if enabled and cb not in self.viewer.mouse_drag_callbacks:
            self.viewer.mouse_drag_callbacks.append(cb)
        elif not enabled and cb in self.viewer.mouse_drag_callbacks:
            self.viewer.mouse_drag_callbacks.remove(cb)

    def _resolve_legend_row_targets(self, layer_name: str) -> Tuple[List[Any], Optional[int]]:
        """Resolve bound viewer layers and optional ``cn_id`` from ``legend_widget`` rows."""
        lw = getattr(self, "legend_widget", None)
        viewer = getattr(self, "viewer", None)
        if lw is None or viewer is None or not hasattr(viewer, "layers"):
            return [], None

        rows_pool: List[Any] = []
        for attr in (
            "cn_rows",
            "seg_rows",
            "ref_ct_rows",
            "disagreement_rows",
            "disagreement_method_rows",
            "spatial_overlay_rows",
            "channel_rows",
        ):
            rows_pool.extend(getattr(lw, attr, ()) or ())
        for grp in (getattr(lw, "_channel_group_widgets", None) or {}).values():
            rows_pool.extend(getattr(grp, "rows", ()) or ())
        if getattr(lw, "_ungrouped_section", None) is not None:
            rows_pool.extend(getattr(lw._ungrouped_section, "rows", ()) or ())
        for sg in (getattr(lw, "sample_group_widgets", None) or {}).values():
            rows_pool.extend((getattr(sg, "child_rows", None) or {}).values())

        for row in rows_pool:
            if getattr(row, "name", None) != layer_name:
                continue
            cn_id = getattr(row, "_cn_id", None)
            resolve_fn = getattr(lw, "_resolve_row_target_layers", None)
            if callable(resolve_fn):
                resolved = [l for l in resolve_fn(row) if l in viewer.layers]
            else:
                resolved = []
                for lyr in [
                    getattr(row, "_bound_layer", None),
                    *(getattr(row, "_bound_layers", ()) or ()),
                ]:
                    if lyr is not None and lyr in viewer.layers and lyr not in resolved:
                        resolved.append(lyr)
            if resolved:
                return resolved, cn_id
        return [], None

    def _activate_selection_for_layers(
        self,
        layers: Sequence[Any],
        active_layer: Optional[Any] = None,
        layer_name: str = "",
    ) -> Optional[Any]:
        """Select *layers* in Napari's layer selection and configure ROI edit tools."""
        viewer = getattr(self, "viewer", None)
        if viewer is None or not hasattr(viewer, "layers"):
            return None
        live = [lyr for lyr in layers if lyr is not None and lyr in viewer.layers]
        if not live:
            return None

        cur_sample = getattr(getattr(self, "state", None), "current_sample_name", None)
        chosen = (
            active_layer
            if (active_layer is not None and active_layer in live)
            else next(
                (
                    lyr
                    for lyr in live
                    if cur_sample and get_layer_sample_name(lyr) == cur_sample
                ),
                live[0],
            )
        )
        sel = getattr(viewer.layers, "selection", None)
        if sel is not None:
            try:
                sel.active = chosen
            except Exception:
                pass
        lw = getattr(self, "legend_widget", None)
        if lw is not None and hasattr(lw, "set_active_layer"):
            lw.set_active_layer(chosen)

        if layer_name in (
            "Segmentation Preview ROI",
            "Curation Selection ROI",
            "Density Inclusion ROIs",
            "Density Exclusion Holes",
        ):
            try:
                chosen.visible = True
                if hasattr(chosen, "mode"):
                    chosen.mode = "select"
            except Exception:
                pass
        return chosen

    def _select_layer(self, layer_name: str) -> None:
        """Set active layer selection in napari's layer list by name or legend row."""
        matched: List[Any] = []
        layer_idx = get_viewer_layer_index(self.viewer)
        if layer_idx is not None:
            matched.extend(layer_idx.get_by_base_name(layer_name))
            if not matched:
                for p_lyr in layer_idx.get_by_base_name("Phenotypes"):
                    if is_phenotype_labels_layer(p_lyr):
                        p_meta = getattr(p_lyr, "metadata", None) or {}
                        if layer_name in (p_meta.get("type_to_rgba") or {}):
                            matched.append(p_lyr)
        if not matched:
            for layer in self.viewer.layers:
                base = get_layer_base_name(layer)
                if base == layer_name or getattr(layer, "name", "") == layer_name:
                    matched.append(layer)

        if not matched:
            matched, _ = self._resolve_legend_row_targets(layer_name)

        if matched:
            self._activate_selection_for_layers(matched, layer_name=layer_name)
        else:
            self.viewer.layers.selection.clear()
            lw = getattr(self, "legend_widget", None)
            if lw is not None and hasattr(lw, "set_active_layer"):
                lw.set_active_layer(None)

    def _open_layer_controls_for_legend_payload(self, payload: Any) -> None:
        """Select double-clicked legend target(s), focus active label, and show Napari controls."""
        viewer = getattr(self, "viewer", None)
        if viewer is None or not hasattr(viewer, "layers"):
            return

        if isinstance(payload, dict):
            row = payload.get("row")
            layer_name = str(payload.get("name") or getattr(row, "name", "") or "")
            primary_layer = payload.get("layer")
            target_layers = list(payload.get("layers") or [])
            cn_id = payload.get("cn_id")
            if cn_id is None and row is not None:
                cn_id = getattr(row, "_cn_id", None)
        else:
            layer_name = str(payload or "")
            primary_layer = None
            target_layers = []
            cn_id = None

        live_targets = [
            lyr for lyr in target_layers if lyr is not None and lyr in viewer.layers
        ]
        if primary_layer is not None and primary_layer in viewer.layers:
            if primary_layer not in live_targets:
                live_targets.insert(0, primary_layer)

        if not live_targets and layer_name:
            for lyr in viewer.layers:
                if (
                    get_layer_base_name(lyr) == layer_name
                    or getattr(lyr, "name", "") == layer_name
                ):
                    live_targets.append(lyr)
        if not live_targets and layer_name:
            row_targets, row_cn_id = self._resolve_legend_row_targets(layer_name)
            live_targets = row_targets
            if cn_id is None:
                cn_id = row_cn_id

        active_layer = self._activate_selection_for_layers(
            live_targets, active_layer=primary_layer, layer_name=layer_name
        )
        if cn_id is not None and active_layer is not None:
            if hasattr(active_layer, "selected_label"):
                try:
                    active_layer.selected_label = int(cn_id) + 1
                except Exception:
                    pass

        qt_viewer = getattr(getattr(viewer, "window", None), "_qt_viewer", None)
        dock = getattr(qt_viewer, "dockLayerControls", None)
        if dock is not None:
            try:
                dock.setVisible(True)
                dock.show()
                dock.raise_()
            except Exception:
                pass

    def _on_reset_view_requested(self) -> None:
        """Reset Napari camera pan/zoom to fit active canvas bounds."""
        try:
            self.viewer.reset_view()
        except Exception:
            pass

    def _toggle_view_lock(self, is_locked: bool) -> None:
        """Lock or unlock canvas pan and zoom interactions."""
        self.viewer.camera.mouse_pan = not is_locked
        self.viewer.camera.mouse_zoom = not is_locked
        if is_locked:
            self._old_double_clicks = list(self.viewer.mouse_double_click_callbacks)
            self.viewer.mouse_double_click_callbacks.clear()
        elif hasattr(self, "_old_double_clicks"):
            self.viewer.mouse_double_click_callbacks.extend(self._old_double_clicks)
            del self._old_double_clicks

    # ROI Preview Controls

    def _get_scale_val(self) -> float:
        state = getattr(self, "state", None)
        if state is not None and not bool(getattr(state, "scale_calibrated", False)):
            return 1.0
        scale_val = (
            float(self.control_widget.spin_scale.value())
            if hasattr(self, "control_widget") and hasattr(self.control_widget, "spin_scale")
            else float(getattr(state, "scale_factor", 1.0) or 1.0)
        )
        return scale_val if (np.isfinite(scale_val) and scale_val > 0.0) else 1.0

    def _get_bounds_layer_for_sample(self, sample_name: str) -> Any:
        for lyr in self.viewer.layers:
            if (
                get_layer_type(lyr) == "bounds"
                and get_layer_sample_name(lyr) == sample_name
            ) or getattr(lyr, "name", "") == f"Bounds - {sample_name}":
                return lyr
        return None

    def _get_sample_world_translate(self, sample_name: Optional[str]) -> Tuple[float, float]:
        """Return world ``(ty, tx)`` placing *sample_name*'s full-resolution masks on canvas."""
        if not sample_name:
            return (0.0, 0.0)
        slot = (getattr(self.state, "mosaic_core_slots", None) or {}).get(sample_name)
        if isinstance(slot, dict):
            sv = ViewerController._get_scale_val(self)
            return (
                (float(slot.get("ty", 0.0)) - float(slot.get("origin_y", 0.0))) * sv,
                (float(slot.get("tx", 0.0)) - float(slot.get("origin_x", 0.0))) * sv,
            )
        bbox_lyr = ViewerController._get_bounds_layer_for_sample(self, sample_name)
        if bbox_lyr is None:
            return (0.0, 0.0)
        t = tuple(getattr(bbox_lyr, "translate", (0.0, 0.0)))
        return (float(t[-2]), float(t[-1])) if len(t) >= 2 else (0.0, 0.0)

    def _resolve_multi_sample_image_for_roi(self, sample_name: str) -> Optional[Any]:
        """Resolve native ``(C, H, W)`` image array for *sample_name* across multi-sample modes."""
        if not sample_name:
            return None
        ms_imgs = getattr(self.state, "multi_sample_images", None)
        if isinstance(ms_imgs, dict) and ms_imgs.get(sample_name) is not None:
            return ms_imgs[sample_name]
        msvc = getattr(self, "multi_sample_svc", None)
        cached_cores = getattr(msvc, "_mosaic_cached_cores", None)
        if isinstance(cached_cores, dict) and sample_name in cached_cores:
            pyr = (cached_cores[sample_name] or {}).get("img_pyr")
            if pyr:
                return pyr[0]
        file_map = getattr(self.state, "file_map", None) or {}
        img_p = file_map.get(sample_name)
        if img_p is not None and Path(img_p).is_file():
            try:
                raw_arr, _ = load_multichannel_tiff(Path(img_p))
                slice_fn = getattr(self.state, "slice_selected_channels", None)
                if callable(slice_fn):
                    raw_arr = slice_fn(sample_name, raw_arr)
                if isinstance(ms_imgs, dict):
                    ms_imgs[sample_name] = raw_arr
                return raw_arr
            except Exception:
                return None
        return None

    def _collect_multi_sample_roi_targets(self) -> List[Dict[str, Any]]:
        """Return active multi-sample ROI targets with pixel offsets and world/visible bounds."""
        scale_val = ViewerController._get_scale_val(self)
        targets: List[Dict[str, Any]] = []
        mosaic_slots = getattr(self.state, "mosaic_core_slots", None) or {}
        if isinstance(mosaic_slots, dict) and mosaic_slots:
            for sn, slot in mosaic_slots.items():
                if not isinstance(slot, dict):
                    continue
                img = ViewerController._resolve_multi_sample_image_for_roi(self, sn)
                if img is None or len(getattr(img, "shape", ())) < 2:
                    continue
                full_h, full_w = int(img.shape[-2]), int(img.shape[-1])
                slot_ty = float(slot.get("ty", 0.0))
                slot_tx = float(slot.get("tx", 0.0))
                orig_y = float(slot.get("origin_y", 0.0))
                orig_x = float(slot.get("origin_x", 0.0))
                slot_h = float(slot.get("h", full_h))
                slot_w = float(slot.get("w", full_w))
                ty_px = slot_ty - orig_y
                tx_px = slot_tx - orig_x
                wy0 = slot_ty * scale_val
                wx0 = slot_tx * scale_val
                wy1 = (slot_ty + slot_h) * scale_val
                wx1 = (slot_tx + slot_w) * scale_val
                vy0 = max(0, min(max(0, full_h - 1), int(np.floor(orig_y + 1e-6))))
                vx0 = max(0, min(max(0, full_w - 1), int(np.floor(orig_x + 1e-6))))
                vy1 = max(vy0 + 1, min(full_h, int(np.ceil(orig_y + slot_h - 1e-6))))
                vx1 = max(vx0 + 1, min(full_w, int(np.ceil(orig_x + slot_w - 1e-6))))
                targets.append(
                    {
                        "sample_name": str(sn),
                        "image": img,
                        "offset_px": (ty_px, tx_px),
                        "world_box": (wy0, wx0, wy1, wx1),
                        "vis_px_box": (vy0, vx0, vy1, vx1),
                    }
                )
            return targets

        ms_imgs = getattr(self.state, "multi_sample_images", None) or {}
        if isinstance(ms_imgs, dict) and ms_imgs:
            sl_map = getattr(self.state, "sample_layers_map", None) or {}
            for sn, img in ms_imgs.items():
                if img is None or len(getattr(img, "shape", ())) < 2:
                    continue
                full_h, full_w = int(img.shape[-2]), int(img.shape[-1])
                bbox_lyr = ViewerController._get_bounds_layer_for_sample(self, sn)
                ref_lyr = bbox_lyr
                if ref_lyr is None and isinstance(sl_map, dict):
                    s_lyrs = sl_map.get(sn) or ()
                    ref_lyr = s_lyrs[0] if s_lyrs else None
                t = (
                    tuple(getattr(ref_lyr, "translate", (0.0, 0.0)))
                    if ref_lyr is not None
                    else (0.0, 0.0)
                )
                ty_w = float(t[-2]) if len(t) >= 2 else 0.0
                tx_w = float(t[-1]) if len(t) >= 2 else 0.0
                ty_px = ty_w / scale_val
                tx_px = tx_w / scale_val
                wy0, wx0 = ty_w, tx_w
                wy1, wx1 = ty_w + full_h * scale_val, tx_w + full_w * scale_val
                data = getattr(bbox_lyr, "data", None) if bbox_lyr is not None else None
                if data:
                    pts = np.asarray(data[0], dtype=float)
                    if pts.ndim == 2 and pts.shape[0] >= 2 and pts.shape[1] >= 2:
                        sc = tuple(getattr(bbox_lyr, "scale", (scale_val, scale_val)))
                        sy = float(sc[-2]) if len(sc) >= 2 and float(sc[-2]) > 0 else scale_val
                        sx = float(sc[-1]) if len(sc) >= 2 and float(sc[-1]) > 0 else scale_val
                        wy0 = float(np.min(pts[:, -2])) * sy + ty_w
                        wy1 = float(np.max(pts[:, -2])) * sy + ty_w
                        wx0 = float(np.min(pts[:, -1])) * sx + tx_w
                        wx1 = float(np.max(pts[:, -1])) * sx + tx_w
                targets.append(
                    {
                        "sample_name": str(sn),
                        "image": img,
                        "offset_px": (ty_px, tx_px),
                        "world_box": (wy0, wx0, wy1, wx1),
                        "vis_px_box": (0, 0, full_h, full_w),
                    }
                )
        return targets

    def _world_bbox_from_preview_layer(self) -> Optional[Tuple[float, float, float, float]]:
        """Return ``(wy0, wx0, wy1, wx1)`` world bounding box of ``Segmentation Preview ROI``."""
        roi_name = "Segmentation Preview ROI"
        viewer = getattr(self, "viewer", None)
        if viewer is None or roi_name not in viewer.layers:
            return None
        lyr = viewer.layers[roi_name]
        data = getattr(lyr, "data", None)
        if not data:
            return None
        pts = np.asarray(data[-1], dtype=float)
        if pts.ndim != 2 or pts.shape[0] < 2 or pts.shape[1] < 2:
            return None
        scale_val = ViewerController._get_scale_val(self)
        sc = tuple(getattr(lyr, "scale", (scale_val, scale_val)))
        tr = tuple(getattr(lyr, "translate", (0.0, 0.0)))
        sy = float(sc[-2]) if len(sc) >= 2 and float(sc[-2]) > 0 else scale_val
        sx = float(sc[-1]) if len(sc) >= 2 and float(sc[-1]) > 0 else scale_val
        ty = float(tr[-2]) if len(tr) >= 2 else 0.0
        tx = float(tr[-1]) if len(tr) >= 2 else 0.0
        wy0 = float(np.min(pts[:, -2])) * sy + ty
        wy1 = float(np.max(pts[:, -2])) * sy + ty
        wx0 = float(np.min(pts[:, -1])) * sx + tx
        wx1 = float(np.max(pts[:, -1])) * sx + tx
        if not all(np.isfinite(v) for v in (wy0, wx0, wy1, wx1)):
            return None
        return (wy0, wx0, wy1, wx1)

    def _is_world_box_in_viewport(
        self, world_box: Tuple[float, float, float, float]
    ) -> Optional[bool]:
        """Return True/False if *world_box* intersects the live visible viewport, else None."""
        viewer = getattr(self, "viewer", None)
        cam = getattr(viewer, "camera", None)
        center = getattr(cam, "center", None)
        zoom = float(getattr(cam, "zoom", 0.0) or 0.0)
        if center is None or len(center) < 2 or not np.isfinite(zoom) or zoom <= 0.0:
            return None
        cy, cx = float(center[-2]), float(center[-1])
        if not (np.isfinite(cy) and np.isfinite(cx)):
            return None
        try:
            qt_viewer = getattr(getattr(viewer, "window", None), "_qt_viewer", None)
            cnv = getattr(getattr(qt_viewer, "canvas", None), "native", None)
            if cnv is None or not callable(getattr(cnv, "isVisible", None)) or not cnv.isVisible():
                return None
            cw, ch = float(cnv.width()), float(cnv.height())
            if cw <= 32.0 or ch <= 32.0:
                return None
        except Exception:
            return None
        half_h = 0.5 * ch / zoom
        half_w = 0.5 * cw / zoom
        vy0, vx0, vy1, vx1 = cy - half_h, cx - half_w, cy + half_h, cx + half_w
        wy0, wx0, wy1, wx1 = world_box
        return not (wy1 < vy0 or wy0 > vy1 or wx1 < vx0 or wx0 > vx1)

    @staticmethod
    def _match_target_for_world_rect(
        targets: Sequence[Dict[str, Any]],
        r_box: Tuple[float, float, float, float],
    ) -> Dict[str, Any]:
        """Return the multi-sample target overlapping *r_box* most strongly (or nearest)."""
        ry0, rx0, ry1, rx1 = r_box
        best_area = 0.0
        best_target: Optional[Dict[str, Any]] = None
        for entry in targets:
            wy0, wx0, wy1, wx1 = entry["world_box"]
            ih = max(0.0, min(ry1, wy1) - max(ry0, wy0))
            iw = max(0.0, min(rx1, wx1) - max(rx0, wx0))
            area = ih * iw
            if area > best_area:
                best_area = area
                best_target = entry
        if best_target is not None:
            return best_target
        rcy, rcx = 0.5 * (ry0 + ry1), 0.5 * (rx0 + rx1)
        return min(
            targets,
            key=lambda e: (
                0.5 * (e["world_box"][0] + e["world_box"][2]) - rcy
            )
            ** 2
            + (0.5 * (e["world_box"][1] + e["world_box"][3]) - rcx) ** 2,
        )

    def _current_camera_center_2d(self) -> Optional[Tuple[float, float]]:
        """Return ``(cy, cx)`` world coordinates of the camera center when finite."""
        viewer = getattr(self, "viewer", None)
        cam = getattr(viewer, "camera", None)
        center = getattr(cam, "center", None)
        if center is not None and len(center) >= 2:
            cy, cx = float(center[-2]), float(center[-1])
            if np.isfinite(cy) and np.isfinite(cx):
                return (cy, cx)
        return None

    def _preview_layer_matches_sample(self, sample_name: Optional[str]) -> bool:
        """Return True when ``Segmentation Preview ROI`` targets *sample_name*."""
        roi_name = "Segmentation Preview ROI"
        viewer = getattr(self, "viewer", None)
        if viewer is None or roi_name not in viewer.layers:
            return False
        targets = ViewerController._collect_multi_sample_roi_targets(self)
        if not targets:
            return True
        r_wbox = ViewerController._world_bbox_from_preview_layer(self)
        if r_wbox is None or r_wbox[2] <= r_wbox[0] or r_wbox[3] <= r_wbox[1]:
            return False
        matched = ViewerController._match_target_for_world_rect(targets, r_wbox)
        return matched.get("sample_name") == sample_name

    def _resolve_roi_target_entry(
        self,
        *,
        prefer_existing_roi: bool = False,
    ) -> Optional[Dict[str, Any]]:
        """Resolve active ROI target sample descriptor across single-sample and multi-sample modes."""
        targets = ViewerController._collect_multi_sample_roi_targets(self)
        if not targets:
            raw_img = getattr(self.state, "raw_image", None)
            if raw_img is None or len(getattr(raw_img, "shape", ())) < 2:
                return None
            h, w = int(raw_img.shape[-2]), int(raw_img.shape[-1])
            sv = ViewerController._get_scale_val(self)
            return {
                "sample_name": getattr(self.state, "current_sample_name", None),
                "image": raw_img,
                "offset_px": (0.0, 0.0),
                "world_box": (0.0, 0.0, h * sv, w * sv),
                "vis_px_box": (0, 0, h, w),
            }

        viewer = getattr(self, "viewer", None)
        cam_pt = ViewerController._current_camera_center_2d(self)
        cam_y, cam_x = cam_pt if cam_pt is not None else (None, None)

        cam_entry: Optional[Dict[str, Any]] = None
        if cam_y is not None and cam_x is not None:
            for entry in targets:
                wy0, wx0, wy1, wx1 = entry["world_box"]
                if wy0 <= cam_y <= wy1 and wx0 <= cam_x <= wx1:
                    cam_entry = entry
                    break

        roi_name = "Segmentation Preview ROI"
        if (
            prefer_existing_roi
            and viewer is not None
            and roi_name in viewer.layers
            and bool(getattr(viewer.layers[roi_name], "visible", True))
        ):
            r_wbox = ViewerController._world_bbox_from_preview_layer(self)
            if r_wbox is not None and r_wbox[2] > r_wbox[0] and r_wbox[3] > r_wbox[1]:
                roi_entry = ViewerController._match_target_for_world_rect(targets, r_wbox)
                in_vp = ViewerController._is_world_box_in_viewport(self, r_wbox)
                roi_meta = getattr(viewer.layers[roi_name], "metadata", None)
                prev_cam = (
                    roi_meta.get("camera_center_at_roi")
                    if isinstance(roi_meta, dict)
                    else None
                )
                cam_moved_since_roi = (
                    prev_cam is not None
                    and cam_y is not None
                    and cam_x is not None
                    and (
                        abs(float(prev_cam[0]) - cam_y) > 1e-3
                        or abs(float(prev_cam[1]) - cam_x) > 1e-3
                    )
                )
                camera_switched_sample = (
                    cam_entry is not None
                    and cam_entry["sample_name"] != roi_entry["sample_name"]
                    and (in_vp is False or (in_vp is None and cam_moved_since_roi))
                )
                if not camera_switched_sample:
                    return roi_entry

        if cam_entry is not None:
            return cam_entry

        by_name = {e["sample_name"]: e for e in targets}
        lw = getattr(self, "legend_widget", None)
        combo_ms = getattr(lw, "combo_mosaic_sample", None) if lw is not None else None
        nav_name = (
            str(combo_ms.currentText() or "").strip()
            if (
                combo_ms is not None
                and hasattr(lw, "mosaic_samples_group")
                and not lw.mosaic_samples_group.isHidden()
            )
            else ""
        )
        for cand_name in (getattr(self.state, "current_sample_name", None), nav_name):
            if cand_name and cand_name in by_name:
                cand_entry = by_name[str(cand_name)]
                if ViewerController._is_world_box_in_viewport(self, cand_entry["world_box"]) is not False:
                    return cand_entry

        if cam_y is not None and cam_x is not None:
            return min(
                targets,
                key=lambda e: (
                    max(e["world_box"][0] - cam_y, 0.0, cam_y - e["world_box"][2]) ** 2
                    + max(e["world_box"][1] - cam_x, 0.0, cam_x - e["world_box"][3]) ** 2
                ),
            )
        return targets[0]

    def _get_active_sample_and_offset_for_roi(
        self,
        *,
        prefer_existing_roi: bool = False,
    ) -> Tuple[Optional[np.ndarray], Optional[str], Tuple[float, float]]:
        """Return ``(image, sample_name, (ty_px, tx_px))`` for the active ROI sample."""
        entry = ViewerController._resolve_roi_target_entry(
            self, prefer_existing_roi=prefer_existing_roi
        )
        if entry is None:
            return None, None, (0.0, 0.0)
        return entry["image"], entry["sample_name"], entry["offset_px"]

    def _get_active_image_for_roi(self) -> Optional[np.ndarray]:
        img, _sample_name, _offset = ViewerController._get_active_sample_and_offset_for_roi(
            self
        )
        return img

    def _compute_default_preview_bbox(
        self,
        image_hw: Optional[Tuple[int, int]],
        sample_offset_px: Tuple[float, float] = (0.0, 0.0),
        vis_px_box: Optional[Tuple[int, int, int, int]] = None,
    ) -> Tuple[int, int, int, int]:
        scale_val = ViewerController._get_scale_val(self)

        h, w = image_hw if image_hw is not None else (1024, 1024)
        vy0, vx0, vy1, vx1 = (
            vis_px_box if vis_px_box is not None else (0, 0, max(1, int(h)), max(1, int(w)))
        )
        vy0 = max(0, min(vy0, max(0, int(h) - 1)))
        vx0 = max(0, min(vx0, max(0, int(w) - 1)))
        vy1 = max(vy0 + 1, min(int(h), vy1))
        vx1 = max(vx0 + 1, min(int(w), vx1))
        vis_h = max(1, vy1 - vy0)
        vis_w = max(1, vx1 - vx0)
        box_h = min(512, vis_h)
        box_w = min(512, vis_w)

        cy_px = 0.5 * float(vy0 + vy1)
        cx_px = 0.5 * float(vx0 + vx1)
        ty_px, tx_px = float(sample_offset_px[0]), float(sample_offset_px[1])
        cam = getattr(self.viewer, "camera", None)
        center = getattr(cam, "center", None)
        if center is not None and len(center) >= 2:
            cand_y = float(center[-2]) / scale_val - ty_px
            cand_x = float(center[-1]) / scale_val - tx_px
            if (
                np.isfinite(cand_y)
                and np.isfinite(cand_x)
                and (float(center[-2]) != 0.0 or float(center[-1]) != 0.0)
                and float(vy0) <= cand_y < float(vy1)
                and float(vx0) <= cand_x < float(vx1)
            ):
                cy_px, cx_px = cand_y, cand_x

        y0 = int(round(cy_px - box_h / 2.0))
        x0 = int(round(cx_px - box_w / 2.0))
        y0 = max(vy0, min(y0, max(vy0, vy1 - box_h)))
        x0 = max(vx0, min(x0, max(vx0, vx1 - box_w)))
        y1 = min(vy1, y0 + box_h)
        x1 = min(vx1, x0 + box_w)
        return (y0, x0, y1, x1)

    def _bbox_from_preview_layer(
        self,
        image_hw: Optional[Tuple[int, int]],
        sample_offset_px: Optional[Tuple[float, float]] = None,
    ) -> Optional[Tuple[int, int, int, int]]:
        roi_name = "Segmentation Preview ROI"
        if roi_name not in self.viewer.layers:
            return None
        lyr = self.viewer.layers[roi_name]
        if sample_offset_px is None:
            w_box = None
        else:
            w_box = ViewerController._world_bbox_from_preview_layer(self)
        if w_box is not None:
            scale_val = ViewerController._get_scale_val(self)
            ty_px, tx_px = float(sample_offset_px[0]), float(sample_offset_px[1])
            wy0, wx0, wy1, wx1 = w_box
            y0 = int(np.floor(wy0 / scale_val - ty_px + 1e-6))
            y1 = int(np.ceil(wy1 / scale_val - ty_px - 1e-6))
            x0 = int(np.floor(wx0 / scale_val - tx_px + 1e-6))
            x1 = int(np.ceil(wx1 / scale_val - tx_px - 1e-6))
        else:
            data = getattr(lyr, "data", None)
            if not data:
                return None
            pts = np.asarray(data[-1], dtype=float)
            if pts.ndim != 2 or pts.shape[0] < 2 or pts.shape[1] < 2:
                return None
            y0 = int(np.floor(np.min(pts[:, -2]) + 1e-6))
            y1 = int(np.ceil(np.max(pts[:, -2]) - 1e-6))
            x0 = int(np.floor(np.min(pts[:, -1]) + 1e-6))
            x1 = int(np.ceil(np.max(pts[:, -1]) - 1e-6))
        bbox = (y0, x0, y1, x1)
        if image_hw is not None:
            bbox = _clamp_roi_bbox(bbox, image_hw)
        return bbox

    def _compute_preview_roi_bbox(
        self,
        image_hw: Tuple[int, int],
        sample_offset_px: Tuple[float, float] = (0.0, 0.0),
        vis_px_box: Optional[Tuple[int, int, int, int]] = None,
    ) -> Tuple[int, int, int, int]:
        from_layer = ViewerController._bbox_from_preview_layer(
            self, image_hw, sample_offset_px=sample_offset_px
        )
        if (
            from_layer is not None
            and from_layer[2] > from_layer[0]
            and from_layer[3] > from_layer[1]
        ):
            return from_layer
        if self.state.preview_roi_bbox is not None:
            clamped = _clamp_roi_bbox(self.state.preview_roi_bbox, image_hw)
            if clamped[2] > clamped[0] and clamped[3] > clamped[1]:
                return clamped
        return ViewerController._compute_default_preview_bbox(
            self, image_hw, sample_offset_px, vis_px_box=vis_px_box
        )

    def _upsert_preview_roi_shape_layer(
        self,
        bbox: Tuple[int, int, int, int],
        *,
        sample_name: Optional[str],
        scale_val: float,
        translate: Tuple[float, float],
        focus_layer: bool,
    ) -> Any:
        """Create or update ``Segmentation Preview ROI`` rectangle on *sample_name*."""
        roi_name = "Segmentation Preview ROI"
        y0, x0, y1, x1 = bbox
        rect = np.array([[y0, x0], [y0, x1], [y1, x1], [y1, x0]], dtype=float)
        meta = {
            "layer_type": "roi_preview",
            "base_name": roi_name,
            "sample_name": sample_name,
            "camera_center_at_roi": ViewerController._current_camera_center_2d(self),
        }
        if roi_name in self.viewer.layers:
            lyr = self.viewer.layers[roi_name]
            cur_data = getattr(lyr, "data", None)
            old_t = tuple(getattr(lyr, "translate", (0.0, 0.0)))
            moved = len(old_t) >= 2 and (
                abs(float(old_t[-2]) - translate[0]) > 1e-3
                or abs(float(old_t[-1]) - translate[1]) > 1e-3
            )
            need_rect = moved or not cur_data
            if not need_rect:
                try:
                    pts = np.asarray(cur_data[-1], dtype=float)
                    need_rect = not (
                        pts.ndim == 2
                        and pts.shape[0] >= 2
                        and abs(float(np.min(pts[:, -2])) - y0) <= 1.0
                        and abs(float(np.max(pts[:, -2])) - y1) <= 1.0
                        and abs(float(np.min(pts[:, -1])) - x0) <= 1.0
                        and abs(float(np.max(pts[:, -1])) - x1) <= 1.0
                    )
                except Exception:
                    need_rect = True
            lyr.scale = (scale_val, scale_val)
            lyr.translate = translate
            if need_rect:
                self._updating_roi_shape = True
                try:
                    lyr.data = [rect]
                finally:
                    self._updating_roi_shape = False
            lyr.visible = True
            if isinstance(getattr(lyr, "metadata", None), dict):
                lyr.metadata.update(meta)
        else:
            lyr = self.viewer.add_shapes(
                [rect],
                shape_type="rectangle",
                name=roi_name,
                edge_color="#00E5FF",
                face_color=[0.0, 0.9, 1.0, 0.08],
                edge_width=2,
                scale=(scale_val, scale_val),
                translate=translate,
                metadata=meta,
            )

        if id(lyr) not in self._preview_roi_bound:
            events = getattr(lyr, "events", None)
            data_ev = getattr(events, "data", None)
            if data_ev is not None and hasattr(data_ev, "connect"):

                def _on_roi_changed(_event=None):
                    if getattr(self, "_updating_roi_shape", False):
                        return
                    if isinstance(getattr(lyr, "metadata", None), dict):
                        lyr.metadata["camera_center_at_roi"] = (
                            ViewerController._current_camera_center_2d(self)
                        )
                    entry_now = ViewerController._resolve_roi_target_entry(
                        self, prefer_existing_roi=True
                    )
                    if entry_now is not None:
                        cur_img = entry_now["image"]
                        hw = (int(cur_img.shape[-2]), int(cur_img.shape[-1]))
                        updated = ViewerController._bbox_from_preview_layer(
                            self, hw, sample_offset_px=entry_now["offset_px"]
                        )
                        if isinstance(getattr(lyr, "metadata", None), dict):
                            lyr.metadata["sample_name"] = entry_now["sample_name"]
                    else:
                        cur_img = ViewerController._get_active_image_for_roi(self)
                        hw = (
                            (int(cur_img.shape[-2]), int(cur_img.shape[-1]))
                            if cur_img is not None
                            else None
                        )
                        updated = ViewerController._bbox_from_preview_layer(self, hw)
                    if updated is not None and updated[2] > updated[0] and updated[3] > updated[1]:
                        self.state.preview_roi_bbox = updated

                data_ev.connect(_on_roi_changed)
                self._preview_roi_bound.add(id(lyr))

        if focus_layer:
            try:
                lyr.mode = "select"
            except Exception:
                pass
            try:
                self.viewer.layers.selection.clear()
                self.viewer.layers.selection.add(lyr)
            except Exception:
                pass

        legend = getattr(self, "legend_widget", None)
        entries = getattr(self, "added_legend_entries", None)
        if legend is not None and hasattr(legend, "add_segmentation_row"):
            try:
                legend.add_segmentation_row(lyr, roi_name, "#00E5FF", layer_type="shapes")
            except TypeError:
                legend.add_segmentation_row(lyr, roi_name, "#00E5FF")
            if isinstance(entries, set):
                entries.add(roi_name)
        return lyr

    def _create_or_focus_preview_roi(self) -> Tuple[int, int, int, int]:
        """Create or focus editable 512x512 'Segmentation Preview ROI' on Napari Shapes."""
        entry = ViewerController._resolve_roi_target_entry(self, prefer_existing_roi=False)
        if entry is not None:
            img = entry["image"]
            sample_name = entry["sample_name"]
            ty_px, tx_px = entry["offset_px"]
            vis_px_box = entry["vis_px_box"]
        else:
            img = None
            sample_name = getattr(self.state, "current_sample_name", None)
            ty_px, tx_px = 0.0, 0.0
            vis_px_box = None
        image_hw = (int(img.shape[-2]), int(img.shape[-1])) if img is not None else None
        scale_val = ViewerController._get_scale_val(self)
        translate = (float(ty_px) * scale_val, float(tx_px) * scale_val)

        existing = (
            ViewerController._bbox_from_preview_layer(
                self, image_hw, sample_offset_px=(ty_px, tx_px)
            )
            if ViewerController._preview_layer_matches_sample(self, sample_name)
            else None
        )
        if existing is not None and existing[2] > existing[0] and existing[3] > existing[1]:
            bbox = existing
        else:
            try:
                bbox = ViewerController._compute_default_preview_bbox(
                    self, image_hw, (ty_px, tx_px), vis_px_box=vis_px_box
                )
            except TypeError:
                bbox = ViewerController._compute_default_preview_bbox(self, image_hw)

        ViewerController._upsert_preview_roi_shape_layer(
            self,
            bbox,
            sample_name=sample_name,
            scale_val=scale_val,
            translate=translate,
            focus_layer=True,
        )
        self.state.preview_roi_bbox = bbox
        return bbox

    def _clear_preview_roi(self) -> None:
        """Remove ROI preview rectangle and preview segmentation layers from canvas."""
        self.state.preview_roi_bbox = None
        preview_names = (
            "Segmentation Preview ROI",
            "ROI Preview - Nuclear",
            "ROI Preview - Cytoplasm",
        )
        viewer = getattr(self, "viewer", None)
        lw = getattr(self, "legend_widget", None)
        entries = getattr(self, "added_legend_entries", None)
        for lname in preview_names:
            if viewer is not None and lname in viewer.layers:
                try:
                    viewer.layers.remove(viewer.layers[lname])
                except Exception:
                    pass
            if lw is not None and hasattr(lw, "remove_row"):
                lw.remove_row(lname)
            if isinstance(entries, set):
                entries.discard(lname)
        pb = getattr(getattr(self, "segmentation_panel", None), "pipeline_builder", None)
        if pb is not None and hasattr(pb, "btn_preview_roi"):
            pb.btn_preview_roi.setEnabled(True)
        sp = getattr(self, "segmentation_panel", None)
        if sp is not None and hasattr(sp, "stop_progress"):
            sp.stop_progress("ROI preview cleared")

    @staticmethod
    def _assign_labels_layer_data(layer: Any, data: Any) -> None:
        """Assign 2-D or multiscale label data safely respecting layer.multiscale."""
        if getattr(layer, "multiscale", False) and not isinstance(data, (list, tuple)):
            layer.data = build_multiscale_labels_pyramid(data)
        else:
            layer.data = data

    def _bring_layer_to_top(self, layer: Any) -> None:
        """Move *layer* to the top of napari's layer stack when supported."""
        if not hasattr(self.viewer.layers, "move"):
            return
        try:
            idx = list(self.viewer.layers).index(layer)
            top = len(self.viewer.layers) - 1
            if 0 <= idx < top:
                self.viewer.layers.move(idx, top)
        except Exception:
            pass

    def _upsert_labels_layer(
        self,
        data: np.ndarray,
        layer_name: str,
        scale_val: float,
        translate: Tuple[float, float] = (0.0, 0.0),
        visible: bool = True,
        metadata: Optional[dict] = None,
        opacity: Optional[float] = None,
    ) -> Any:
        """Add or update a filled Labels segmentation mask layer."""
        resolved_opacity = (
            float(opacity)
            if opacity is not None
            else (0.5 if "cyto" in layer_name.lower() else 0.8)
        )
        if layer_name in self.viewer.layers:
            cand = self.viewer.layers[layer_name]
            cand_sample = get_layer_sample_name(cand)
            target_sample = metadata.get("sample_name") if isinstance(metadata, dict) else None
            if metadata is None or cand_sample in (target_sample, None):
                ViewerController._assign_labels_layer_data(cand, data)
                cand.scale = (scale_val, scale_val)
                cand.translate = translate
                cand.opacity = resolved_opacity
                cand.visible = visible
                if isinstance(metadata, dict) and isinstance(getattr(cand, "metadata", None), dict):
                    cand.metadata.update(metadata)
                try:
                    cand.contour = 0
                except Exception:
                    pass
                ViewerController._bring_layer_to_top(self, cand)
                return cand

        kwargs: Dict[str, Any] = {
            "name": layer_name,
            "opacity": resolved_opacity,
            "visible": visible,
            "scale": (scale_val, scale_val),
            "translate": translate,
        }
        if metadata is not None:
            kwargs["metadata"] = metadata

        lbl_data, lbl_kwargs = _labels_layer_args(data, kwargs, multiscale_threshold=16384)
        lyr = self.viewer.add_labels(lbl_data, **lbl_kwargs)
        try:
            lyr.contour = 0
        except Exception:
            pass
        ViewerController._bring_layer_to_top(self, lyr)
        return lyr

    def _ensure_segmentation_backends_ready(
        self,
        sequences: Sequence[SegmentationSequence],
    ) -> bool:
        """Warn and abort before launching workers when model steps lack backends."""
        backends = getattr(getattr(self, "pipeline_service", None), "backends", None)
        if backends:
            return True
        requires_backend = any(
            getattr(step, "rule", "") not in _DILATION_RULES
            for seq in sequences
            for step in getattr(seq, "steps", ())
        )
        if not requires_backend:
            return True
        sp = getattr(self, "segmentation_panel", None)
        pb = getattr(sp, "pipeline_builder", None) if sp is not None else None
        if pb is not None and hasattr(pb, "btn_preview_roi"):
            pb.btn_preview_roi.setEnabled(True)
        QMessageBox.warning(
            self.control_widget,
            "No Segmentation Backends Installed",
            "No segmentation backends are installed.\n\n"
            "Install the segmentation suite and download default weights:\n"
            '  pip install -e ".[segmentation]"\n'
            "  iris setup-segmentation --download-weights",
        )
        return False

    def _run_roi_preview(self, group_name: str, steps: list) -> None:
        entry = ViewerController._resolve_roi_target_entry(self, prefer_existing_roi=True)
        if entry is not None:
            img = entry["image"]
            sample_name = entry["sample_name"]
            ty_px, tx_px = entry["offset_px"]
            vis_px_box = entry["vis_px_box"]
        else:
            img, sample_name, (ty_px, tx_px) = (
                self._get_active_sample_and_offset_for_roi()
            )
            vis_px_box = None
        if img is None:
            QMessageBox.warning(
                self.control_widget,
                "No Image",
                "Load an image before running ROI segmentation preview.",
            )
            return

        resolved_seq = self._resolve_pipeline_sequences({group_name: steps}).get(
            group_name,
            SegmentationSequence(steps=steps),
        )
        if not self._ensure_segmentation_backends_ready([resolved_seq]):
            return

        scale_val = self._get_scale_val()
        self._roi_sample_offset = (float(ty_px), float(tx_px))
        image_hw = (int(img.shape[-2]), int(img.shape[-1]))
        translate = (float(ty_px) * scale_val, float(tx_px) * scale_val)

        roi_name = "Segmentation Preview ROI"
        has_roi_lyr = (
            roi_name in self.viewer.layers
            and bool(getattr(self.viewer.layers[roi_name], "visible", True))
            and ViewerController._preview_layer_matches_sample(self, sample_name)
        )
        if has_roi_lyr:
            from_layer = ViewerController._bbox_from_preview_layer(
                self, image_hw, sample_offset_px=(ty_px, tx_px)
            )
            if (
                from_layer is not None
                and from_layer[2] > from_layer[0]
                and from_layer[3] > from_layer[1]
            ):
                bbox = from_layer
            else:
                bbox = ViewerController._compute_default_preview_bbox(
                    self, image_hw, (ty_px, tx_px), vis_px_box=vis_px_box
                )
        else:
            # Multi-sample canvases ignore stale preview_roi_bbox from another sample when no ROI layer exists
            if len(getattr(self.state, "multi_sample_images", None) or {}) > 1 or bool(
                getattr(self.state, "mosaic_core_slots", None)
            ):
                bbox = ViewerController._compute_default_preview_bbox(
                    self, image_hw, (ty_px, tx_px), vis_px_box=vis_px_box
                )
            else:
                bbox = ViewerController._compute_preview_roi_bbox(
                    self, image_hw, (ty_px, tx_px), vis_px_box=vis_px_box
                )

        ViewerController._upsert_preview_roi_shape_layer(
            self,
            bbox,
            sample_name=sample_name,
            scale_val=scale_val,
            translate=translate,
            focus_layer=False,
        )
        self.state.preview_roi_bbox = bbox

        pb = getattr(self.segmentation_panel, "pipeline_builder", None)
        if pb is not None and hasattr(pb, "btn_preview_roi"):
            pb.btn_preview_roi.setEnabled(False)

        sample_tag = f" [{sample_name}]" if sample_name else ""
        status_msg = (
            f"Previewing ROI{sample_tag} ({group_name}): "
            f"y={bbox[0]}:{bbox[2]}, x={bbox[1]}:{bbox[3]}..."
        )
        self.segmentation_panel.set_progress(0, 0, status_msg)
        iris_log(
            "IRIS-Viewer",
            "ROI Preview",
            f"Executing '{group_name}'{sample_tag} on ROI "
            f"y={bbox[0]}:{bbox[2]}, x={bbox[1]}:{bbox[3]}...",
        )
        self.pipeline_service.execute_roi_preview(
            group_name=group_name,
            sequence=resolved_seq,
            image=img,
            roi_bbox=bbox,
            on_complete=self._on_roi_preview_complete,
            on_error=self._on_roi_preview_error,
            exclusion_mask=self._resolve_sample_exclusion_mask(sample_name),
        )

    def _on_roi_preview_complete(
        self,
        group_name: str,
        clamped_bbox: Tuple[int, int, int, int],
        res: dict,
    ) -> None:
        self.state.preview_roi_bbox = clamped_bbox
        y0, x0, y1, x1 = clamped_bbox
        scale_val = self._get_scale_val()
        ty, tx = getattr(self, "_roi_sample_offset", (0.0, 0.0))
        translate = (ty * scale_val + y0 * scale_val, tx * scale_val + x0 * scale_val)

        pb = getattr(self.segmentation_panel, "pipeline_builder", None)
        if pb is not None and hasattr(pb, "btn_preview_roi"):
            pb.btn_preview_roi.setEnabled(True)

        for key, layer_name, opac, legend_color in (
            ("nuclear", "ROI Preview - Nuclear", 0.8, "#888888"),
            ("cytoplasm", "ROI Preview - Cytoplasm", 0.5, "#888888"),
        ):
            mask_arr = res.get(key)
            if mask_arr is None:
                if layer_name in self.viewer.layers:
                    self.viewer.layers[layer_name].visible = False
                continue
            lyr = self._upsert_labels_layer(
                mask_arr,
                layer_name=layer_name,
                scale_val=scale_val,
                translate=translate,
                visible=True,
                opacity=opac,
            )
            legend = getattr(self, "legend_widget", None)
            entries = getattr(self, "added_legend_entries", None)
            if legend is not None and hasattr(legend, "add_segmentation_row"):
                legend.add_segmentation_row(lyr, layer_name, legend_color)
                if isinstance(entries, set):
                    entries.add(layer_name)

        n_nuc = _count_labels(res.get("nuclear"))
        n_cyto = _count_labels(res.get("cytoplasm"))
        summary = (
            f"ROI Preview ({group_name}): {n_nuc} nuclei, {n_cyto} cytoplasm | "
            f"y={y0}:{y1}, x={x0}:{x1}"
        )
        self.segmentation_panel.stop_progress(summary)

    def _on_roi_preview_error(self, group_name: str, error_msg: str) -> None:
        pb = getattr(self.segmentation_panel, "pipeline_builder", None)
        if pb is not None and hasattr(pb, "btn_preview_roi"):
            pb.btn_preview_roi.setEnabled(True)
        log_error("IRIS-Viewer", "ROI Preview", f"{group_name}: {error_msg}")
        self.segmentation_panel.stop_progress(
            f"ROI Preview Error ({group_name}): {error_msg}"
        )

    # Segmentation Pipeline

    def _sync_masks_map_for_method(
        self, method: Optional[str], nuc: Optional[np.ndarray]
    ) -> None:
        """Keep ``state.masks_map`` aligned for single-sample or multi-sample TMA."""
        if not method:
            return
        if getattr(self.state, "multi_sample_images", None):
            for sn in self.state.multi_sample_images:
                entry = self.state.batch_results.get(sn)
                if isinstance(entry, dict) and isinstance(entry.get(method), dict):
                    sn_nuc = entry[method].get("nuclear")
                    sn_cyto = entry[method].get("cytoplasm")
                    primary = (
                        sn_nuc
                        if _has_positive_labels(sn_nuc)
                        else (sn_cyto if _has_positive_labels(sn_cyto) else sn_nuc)
                    )
                    if primary is not None:
                        self.state.masks_map[sn] = primary
        elif self.state.current_sample_name:
            primary = nuc
            if not _has_positive_labels(primary):
                entry = self.state.segmentation_results.get(method)
                cyto_cand = (
                    entry.get("cytoplasm")
                    if isinstance(entry, dict)
                    else self.state.cytoplasm_mask
                )
                if _has_positive_labels(cyto_cand):
                    primary = cyto_cand
            if primary is not None:
                self.state.masks_map[self.state.current_sample_name] = primary
        if hasattr(self, "_refresh_outer_contour_layers"):
            self._refresh_outer_contour_layers()

    def _resolve_sample_scope_lists(self) -> Tuple[List[str], List[str]]:
        """Return ``(all_samples, active_samples)`` from ViewerAppState."""
        all_samples: List[str] = []
        seen: set[str] = set()
        candidates = (
            sorted(getattr(self.state, "file_map", {}).keys()),
            list(getattr(self.state, "multi_sample_images", {}).keys()),
            list(getattr(self.state, "sample_layers_map", {}).keys()),
            list(getattr(self.state, "masks_map", {}).keys()),
            (
                [self.state.current_sample_name]
                if getattr(self.state, "current_sample_name", None)
                else []
            ),
        )
        for group in candidates:
            for sn in group:
                if sn and sn not in seen:
                    seen.add(sn)
                    all_samples.append(sn)

        if getattr(self.state, "multi_sample_images", None):
            active_samples = list(self.state.multi_sample_images.keys())
        elif getattr(self.state, "sample_layers_map", None):
            active_samples = list(self.state.sample_layers_map.keys())
        elif getattr(self.state, "current_sample_name", None):
            active_samples = [self.state.current_sample_name]
        else:
            active_samples = []

        return all_samples, active_samples

    def _sync_sample_scope_bars(self) -> Tuple[List[str], List[str]]:
        """Sync SampleScopeBar widgets in Artifact QC, PipelineBuilder, and FeaturePanel."""
        all_samples, active_samples = ViewerController._resolve_sample_scope_lists(self)
        sp = getattr(self, "segmentation_panel", None)
        if sp is not None and hasattr(sp, "sync_sample_scope"):
            sp.sync_sample_scope(all_samples, active_samples)
        return all_samples, active_samples

    def _on_zoom_to_sample(self, sample_name: str) -> None:
        """Zoom the viewer camera to *sample_name*, falling back to reset_view()."""
        if hasattr(self, "multi_sample_svc") and hasattr(
            self.multi_sample_svc, "zoom_to_sample"
        ):
            if self.multi_sample_svc.zoom_to_sample(sample_name):
                return
        try:
            self.viewer.reset_view()
        except Exception:
            pass

    def _on_channel_groups_changed(self, groups: dict) -> None:
        """Persist user-defined channel groups from ViewerLegendWidget into state."""
        self.state.channel_groups.clear()
        if isinstance(groups, dict):
            for g_name, members in groups.items():
                clean = str(g_name).strip()
                if clean:
                    self.state.channel_groups[clean] = list(members)

    def _user_mask_save_dir(self) -> Optional[Path]:
        """Return the Segmentation tab's chosen mask save folder (created on demand), if any."""
        sp = getattr(self, "segmentation_panel", None)
        pb = getattr(sp, "pipeline_builder", None) if sp is not None else None
        getter = getattr(pb, "get_mask_save_dir", None)
        folder = getter() if callable(getter) else None
        if folder is None:
            return None
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        return folder

    def _resolve_mask_root(self, sample_name: Optional[str] = None) -> Optional[Path]:
        if getattr(self.state, "saved_masks_dir", None) is not None:
            return Path(self.state.saved_masks_dir)
        if getattr(self.state, "image_dir", None) is not None:
            return resolve_writable_mask_root(Path(self.state.image_dir), create=False)
        if sample_name and sample_name in getattr(self.state, "file_map", {}):
            return resolve_writable_mask_root(
                Path(self.state.file_map[sample_name]).parent, create=False
            )
        return None

    def _should_persist_masks_to_disk(self, sample_name: Optional[str] = None) -> bool:
        sp = getattr(self, "segmentation_panel", None)
        pb = getattr(sp, "pipeline_builder", None) if sp is not None else None
        if pb is not None and hasattr(pb, "should_save_masks_to_disk"):
            try:
                if bool(pb.should_save_masks_to_disk()):
                    return True
            except Exception:
                pass
        if getattr(self, "_save_masks_to_disk", False):
            return True
        saved_dir = getattr(self.state, "saved_masks_dir", None)
        if saved_dir is not None and Path(saved_dir).is_dir():
            return True
        if sample_name and sample_name in getattr(self.state, "saved_mask_index", {}):
            return True
        return False

    def _persist_pipeline_mask_to_disk(
        self,
        sample_name: Optional[str],
        group_name: str,
        nuc: Optional[np.ndarray],
        cyto: Optional[np.ndarray],
    ) -> Optional[Path]:
        if not sample_name or (nuc is None and cyto is None):
            return None
        mask_root = self._user_mask_save_dir() or self._resolve_mask_root(sample_name)
        if mask_root is None:
            return None
        saved_p = save_pipeline_mask_for_sample(mask_root, sample_name, group_name, nuc, cyto)
        if saved_p is not None:
            if getattr(self.state, "saved_masks_dir", None) is None:
                self.state.saved_masks_dir = mask_root
            self.state.saved_mask_index.setdefault(sample_name, {})[group_name] = saved_p
        return saved_p

    def _on_curation_state_changed(self) -> None:
        """Persist Final Curated Mask to disk when mask persistence is enabled."""
        cur_sample = getattr(self.state, "current_sample_name", None)
        if not cur_sample or FINAL_CURATED_MASK_NAME not in self.state.segmentation_results:
            return
        entry = self.state.segmentation_results[FINAL_CURATED_MASK_NAME]
        nuc = entry.get("nuclear")
        cyto = entry.get("cytoplasm")
        if ViewerController._should_persist_masks_to_disk(self, cur_sample):
            self._persist_pipeline_mask_to_disk(
                cur_sample,
                FINAL_CURATED_MASK_NAME,
                nuc,
                cyto,
            )
        primary = (
            nuc
            if _has_positive_labels(nuc)
            else (cyto if _has_positive_labels(cyto) else nuc)
        )
        if primary is not None:
            self.state.masks_map[cur_sample] = primary
        if hasattr(self, "_refresh_outer_contour_layers"):
            self._refresh_outer_contour_layers()

    def _load_saved_masks_into_sample(
        self,
        sample_name: str,
        *,
        add_layers: bool = True,
        preserve_existing: bool = True,
        target_dict: Optional[Dict[str, Dict[str, Optional[np.ndarray]]]] = None,
    ) -> Dict[str, Dict[str, Optional[np.ndarray]]]:
        """Lazy-load saved pipeline masks for *sample_name* from disk."""
        img_dir = getattr(self.state, "image_dir", None)
        if img_dir is None and sample_name in getattr(self.state, "file_map", {}):
            img_dir = Path(self.state.file_map[sample_name]).parent
        mask_root = getattr(self.state, "saved_masks_dir", None)
        sample_entries = getattr(self.state, "saved_mask_index", {}).get(sample_name, {})
        loaded = load_saved_sample_masks(
            img_dir,
            sample_name,
            mask_root=mask_root,
            discovered_entries=sample_entries if isinstance(sample_entries, dict) else None,
        )
        if isinstance(sample_entries, dict):
            for p_name, p_path in sample_entries.items():
                if p_name not in loaded and p_path is not None and Path(p_path).is_file():
                    res = load_saved_pipeline_mask(Path(p_path))
                    if res.get("nuclear") is not None or res.get("cytoplasm") is not None:
                        loaded[p_name] = res

        out = target_dict if target_dict is not None else self.state.segmentation_results
        scale_val = ViewerController._get_scale_val(self)
        translate: Tuple[float, float] = ViewerController._get_sample_world_translate(
            self, sample_name
        )
        for p_name, p_masks in loaded.items():
            if preserve_existing and p_name in out:
                existing = out[p_name]
                if isinstance(existing, dict) and (
                    existing.get("nuclear") is not None or existing.get("cytoplasm") is not None
                ):
                    continue
            nuc = p_masks.get("nuclear")
            cyto = p_masks.get("cytoplasm")
            if nuc is None and cyto is None:
                continue
            loaded_entry = out.get("Loaded")
            if (
                p_name == "Saved Mask"
                and isinstance(loaded_entry, dict)
                and _same_mask(loaded_entry.get("nuclear"), nuc)
                and _same_mask(loaded_entry.get("cytoplasm"), cyto)
            ):
                continue
            out[p_name] = {"nuclear": nuc, "cytoplasm": cyto}
            if add_layers and getattr(self, "viewer", None) is not None:
                for arr, suffix, opac in (
                    (nuc, "Nuclear Mask", 0.8),
                    (cyto, "Cyto Mask", 0.5),
                ):
                    if arr is None:
                        continue
                    lname = f"{p_name} {suffix}"
                    meta = {
                        "sample_name": sample_name,
                        "layer_type": "segmentation",
                        "base_name": lname,
                        "segmentation_name": lname,
                    }
                    lyr = ViewerController._upsert_labels_layer(
                        self,
                        arr,
                        layer_name=lname,
                        scale_val=scale_val,
                        translate=translate,
                        visible=False,
                        metadata=meta,
                        opacity=opac,
                    )
                    sl = self.state.sample_layers_map.setdefault(sample_name, [])
                    if lyr not in sl:
                        sl.append(lyr)
                    lw = getattr(self, "legend_widget", None)
                    if lw is not None:
                        entries = getattr(self, "added_legend_entries", None)
                        if not isinstance(entries, set) or lname not in entries:
                            if hasattr(lw, "add_segmentation_row"):
                                lw.add_segmentation_row(lyr, lname, "#888888")
                            if isinstance(entries, set):
                                entries.add(lname)
                        elif hasattr(lw, "register_sample_mask_layer"):
                            lw.register_sample_mask_layer(
                                sample_name, lyr, lname, "#888888", layer_type="labels"
                            )
        return out

    def _on_load_saved_masks_requested(
        self,
        folder_path: Optional[Union[str, Path]] = None,
    ) -> None:
        """Discover saved masks in a folder and sync Viewer, Disagreement QC, and Features."""
        if not folder_path or isinstance(folder_path, bool):
            start_dir = (
                str(self.state.image_dir)
                if getattr(self.state, "image_dir", None) is not None
                else ""
            )
            chosen = QFileDialog.getExistingDirectory(
                self.control_widget,
                "Select Saved Masks Directory",
                start_dir,
            )
            if not chosen:
                return
            folder = Path(chosen)
        else:
            folder = Path(folder_path)

        if not folder.is_dir():
            return

        state_img_dir = getattr(self.state, "image_dir", None)
        if state_img_dir is None:
            file_map = getattr(self.state, "file_map", None) or {}
            if file_map:
                first_img = next(iter(file_map.values()))
                state_img_dir = Path(
                    first_img.primary_path if hasattr(first_img, "primary_path") else first_img
                ).parent

        if (folder / DEFAULT_MASK_SUBDIR).is_dir():
            mask_root = get_default_mask_root(folder)
            scan_img_dir = folder
        else:
            has_sub_masks = any(
                p.is_dir()
                and (
                    (p / "manifest.json").is_file()
                    or any(p.glob("*_mask.tiff"))
                    or any(p.glob("*_mask.tif"))
                )
                for p in folder.iterdir()
            )
            mask_root = folder
            if has_sub_masks or folder.name == DEFAULT_MASK_SUBDIR:
                scan_img_dir = state_img_dir or folder.parent
            else:
                scan_img_dir = state_img_dir or folder

        known_samples = sorted(getattr(self.state, "file_map", {}).keys())
        discovered = discover_saved_masks_in_directory(
            scan_img_dir,
            mask_root=mask_root,
            sample_names=known_samples or None,
        )
        self.state.saved_masks_dir = mask_root
        self.state.saved_mask_index.clear()
        self.state.saved_mask_index.update(discovered)

        n_pipes = sum(len(v) for v in discovered.values())
        iris_log(
            "IRIS-Viewer",
            "Segmentation",
            f"Discovered saved masks for {len(discovered)} sample(s) "
            f"({n_pipes} pipeline entry/entries) in {mask_root}.",
        )

        cur_sample = getattr(self.state, "current_sample_name", None)
        mosaic_slots = getattr(self.state, "mosaic_core_slots", None) or {}
        msvc = getattr(self, "multi_sample_svc", None)
        cached_cores = getattr(msvc, "_mosaic_cached_cores", None) if msvc is not None else None
        if mosaic_slots and isinstance(cached_cores, dict) and cached_cores:
            active_method = getattr(self.state, "active_segmentation_method", None)
            updated_mosaic = False
            for sn, c_entry in cached_cores.items():
                if sn not in discovered:
                    continue
                s_loaded = self._load_saved_masks_into_sample(
                    sn,
                    add_layers=False,
                    preserve_existing=False,
                    target_dict={},
                )
                if not s_loaded:
                    continue
                self.state.batch_results[sn] = dict(s_loaded)
                if sn == cur_sample:
                    self.state.segmentation_results.clear()
                    self.state.segmentation_results.update(s_loaded)
                chosen_p = msvc._select_active_pipeline_name(s_loaded, active_method)
                if chosen_p is not None:
                    raw_n, raw_c = _unpack_mask_entry(s_loaded[chosen_p])
                    has_n = _has_positive_labels(raw_n)
                    has_c = _has_positive_labels(raw_c)
                    c_entry["nuc_mask"] = raw_n if has_n else (raw_c if has_c else raw_n)
                    c_entry["cyto_mask"] = raw_c if has_n else None
                    updated_mosaic = True
            if updated_mosaic:
                msvc._on_samples_loaded_virtual_mosaic(
                    [],
                    list(cached_cores.keys()),
                    ViewerController._get_scale_val(self),
                )
        elif len(getattr(self.state, "multi_sample_images", None) or {}) > 1:
            for sn in list(getattr(self.state, "sample_layers_map", {}).keys()):
                if sn not in discovered:
                    continue
                if sn == cur_sample:
                    self._load_saved_masks_into_sample(
                        sn, add_layers=True, preserve_existing=True
                    )
                else:
                    s_dict = self.state.batch_results.setdefault(sn, {})
                    self._load_saved_masks_into_sample(
                        sn,
                        add_layers=True,
                        preserve_existing=True,
                        target_dict=s_dict,
                    )
        elif cur_sample and cur_sample in discovered:
            self._load_saved_masks_into_sample(
                cur_sample, add_layers=True, preserve_existing=True
            )

        qc_samples = sorted(
            set(discovered.keys())
            | {
                sn
                for sn, entry in getattr(self.state, "batch_results", {}).items()
                if isinstance(entry, dict)
                and any(
                    isinstance(v, dict)
                    and (
                        v.get("nuclear") is not None
                        or v.get("cytoplasm") is not None
                        or v.get("saved_path") is not None
                    )
                    for v in entry.values()
                )
            }
        )
        if (
            cur_sample
            and cur_sample in self.state.segmentation_results
            and cur_sample not in qc_samples
        ):
            qc_samples.append(cur_sample)

        dp = getattr(self, "disagreement_panel", None)
        if dp is not None and hasattr(dp, "update_available_samples"):
            active_qc = (
                cur_sample
                if cur_sample in qc_samples
                else (qc_samples[0] if qc_samples else None)
            )
            dp.update_available_samples(qc_samples, active_sample=active_qc)

        self._sync_segmentation_sources()
        if cur_sample and cur_sample in discovered:
            nuc_act, cyto_act = self.state.get_active_masks()
            primary_act = (
                nuc_act
                if _has_positive_labels(nuc_act)
                else (cyto_act if _has_positive_labels(cyto_act) else nuc_act)
            )
            if primary_act is not None:
                self.state.masks_map[cur_sample] = primary_act
                self.state.current_mask = primary_act
            if cyto_act is not None:
                self.state.cytoplasm_mask = cyto_act
        if hasattr(self, "_refresh_outer_contour_layers"):
            self._refresh_outer_contour_layers()

    def _resolve_pipeline_sequences(self, groups: dict) -> Dict[str, SegmentationSequence]:
        """Convert group dict to SegmentationSequence objects, keeping UI sequence options."""
        sp = getattr(self, "segmentation_panel", None)
        pb = getattr(sp, "pipeline_builder", None) if sp is not None else None
        ui_seqs = (
            pb.get_all_sequences()
            if pb is not None and hasattr(pb, "get_all_sequences")
            else {}
        )
        if not isinstance(ui_seqs, dict):
            ui_seqs = {}
        resolved: Dict[str, SegmentationSequence] = {}
        for g_name, val in groups.items():
            if isinstance(val, SegmentationSequence):
                resolved[g_name] = val
                continue
            steps_list = list(val)
            ui_seq = ui_seqs.get(g_name)
            if isinstance(ui_seq, SegmentationSequence) and len(ui_seq.steps) == len(steps_list):
                fb_mem = getattr(ui_seq, "fallback_membrane_channels", None)
                seq_obj = SegmentationSequence(
                    steps=steps_list,
                    auto_complete_cytoplasm=getattr(ui_seq, "auto_complete_cytoplasm", None),
                    fallback_dilation_radius=int(getattr(ui_seq, "fallback_dilation_radius", 5)),
                    fallback_dilation_mode=str(
                        getattr(ui_seq, "fallback_dilation_mode", "distance")
                    ),
                    fallback_membrane_channels=list(fb_mem) if fb_mem is not None else None,
                )
                if hasattr(ui_seq, "require_nuclear_match"):
                    seq_obj.require_nuclear_match = getattr(ui_seq, "require_nuclear_match", None)
                resolved[g_name] = seq_obj
            else:
                resolved[g_name] = SegmentationSequence(steps=steps_list)
        return resolved

    def _sync_segmentation_sources(self) -> None:
        """Auto-select active method and sync Disagreement & Feature panels."""
        cur_sample = getattr(self.state, "current_sample_name", None)
        if (
            cur_sample
            and FINAL_CURATED_MASK_NAME in self.state.segmentation_results
            and hasattr(self, "_should_persist_masks_to_disk")
            and self._should_persist_masks_to_disk(cur_sample)
            and FINAL_CURATED_MASK_NAME
            not in getattr(self.state, "saved_mask_index", {}).get(cur_sample, {})
        ):
            c_nuc, c_cyto = _unpack_mask_entry(
                self.state.segmentation_results[FINAL_CURATED_MASK_NAME]
            )
            self._persist_pipeline_mask_to_disk(
                cur_sample,
                FINAL_CURATED_MASK_NAME,
                c_nuc,
                c_cyto,
            )

        methods = [
            m
            for m, r in self.state.segmentation_results.items()
            if any(arr is not None for arr in _unpack_mask_entry(r))
        ]
        saved_methods: List[str] = []
        saved_seen = set(methods)
        for p_map in getattr(self.state, "saved_mask_index", {}).values():
            if isinstance(p_map, dict):
                for p_name in p_map.keys():
                    if p_name and p_name not in saved_seen:
                        saved_seen.add(p_name)
                        saved_methods.append(p_name)
        feature_methods = list(methods) + saved_methods

        if not methods:
            if hasattr(self, "review_svc") and hasattr(self.review_svc, "set_active_mask_layers"):
                self.review_svc.set_active_mask_layers("")
            else:
                self.state.set_active_segmentation_method(None)
            self.segmentation_panel.sync_available_results([], active_method=None)
            fp = getattr(self, "feature_panel", None)
            cur_active: Optional[str] = None
            if feature_methods:
                cur_active = self.state.active_segmentation_method
                if not cur_active or cur_active not in feature_methods:
                    cur_active = feature_methods[0]
            if fp is not None and hasattr(fp, "update_mask_sources"):
                fp.update_mask_sources(feature_methods, active=cur_active)
            _update_feature_panel_cytoplasm_awareness(self, cur_active)
            if hasattr(self, "_refresh_outer_contour_layers"):
                self._refresh_outer_contour_layers()
            return

        cell_counts = {}
        for m in methods:
            m_nuc, m_cyto = _unpack_mask_entry(self.state.segmentation_results[m])
            cand_m = m_nuc if m_nuc is not None else m_cyto
            if (
                cand_m is not None
                and hasattr(cand_m, "compute")
                and hasattr(cand_m, "chunks")
                and len(getattr(cand_m, "shape", ())) >= 2
                and max(int(cand_m.shape[-2]), int(cand_m.shape[-1])) > 8192
            ):
                slot_max = int(
                    (getattr(self.state, "mosaic_core_slots", {}) or {})
                    .get(str(cur_sample or ""), {})
                    .get("max_local_id", 0)
                )
                sub_res = (getattr(self.state, "resolved_dfs", {}) or {}).get(
                    str(cur_sample or "")
                )
                cell_counts[m] = (
                    len(sub_res) if sub_res is not None else max(0, slot_max)
                )
            else:
                cell_counts[m] = _count_labels(
                    m_nuc if _has_positive_labels(m_nuc) else m_cyto
                )

        active = self.state.active_segmentation_method
        if not active or active not in methods:
            active = methods[0]
        if hasattr(self, "review_svc") and hasattr(self.review_svc, "set_active_mask_layers"):
            nuc, _cyto = self.review_svc.set_active_mask_layers(active)
        else:
            nuc, _cyto = self.state.set_active_segmentation_method(active)
        ViewerController._sync_masks_map_for_method(self, active, nuc)
        try:
            self.segmentation_panel.sync_available_results(
                methods, active_method=active, cell_counts=cell_counts
            )
        except TypeError:
            self.segmentation_panel.sync_available_results(methods, active_method=active)
        fp = getattr(self, "feature_panel", None)
        if fp is not None and hasattr(fp, "update_mask_sources"):
            fp.update_mask_sources(feature_methods, active=active)
        _update_feature_panel_cytoplasm_awareness(self, active)

    def _run_segmentation_pipeline(self, groups: dict) -> None:
        pb = getattr(self.segmentation_panel, "pipeline_builder", None)
        scope_mode = SCOPE_ACTIVE
        target_samples: List[str] = []
        if pb is not None and hasattr(pb, "sample_scope_bar"):
            all_samples, active_samples = ViewerController._sync_sample_scope_bars(self)
            scope_mode = pb.sample_scope_bar.get_scope_mode()
            target_samples = pb.get_target_samples(all_samples, active_samples)

        is_multi_canvas = len(self.state.multi_sample_images) > 0
        use_scoped_batch = False

        if scope_mode in (SCOPE_SELECTED, SCOPE_ALL):
            if not target_samples:
                QMessageBox.warning(
                    self.control_widget,
                    "No Samples Selected",
                    "Select at least one sample in Target Scope before running segmentation.",
                )
                return
            is_single_active_only = (
                len(target_samples) == 1
                and target_samples[0] == self.state.current_sample_name
                and self.state.raw_image is not None
                and not is_multi_canvas
            )
            if not is_single_active_only:
                valid_targets = [
                    sn
                    for sn in target_samples
                    if (
                        sn in self.state.multi_sample_images
                        or (
                            sn == self.state.current_sample_name
                            and self.state.raw_image is not None
                        )
                        or sn in self.state.file_map
                    )
                ]
                if not valid_targets:
                    QMessageBox.warning(
                        self.control_widget,
                        "No Image",
                        "No image files found for the selected target samples.",
                    )
                    return
                target_samples = valid_targets
                use_scoped_batch = True
        else:
            if self.state.raw_image is None and not is_multi_canvas:
                QMessageBox.warning(
                    self.control_widget,
                    "No Image",
                    "Load an image or multiple samples before running segmentation.",
                )
                return
            if is_multi_canvas:
                target_samples = list(self.state.multi_sample_images.keys())
                use_scoped_batch = True

        save_to_disk = (
            bool(pb.should_save_masks_to_disk())
            if pb is not None and hasattr(pb, "should_save_masks_to_disk")
            else False
        )
        self._save_masks_to_disk = save_to_disk
        resolved_sequences = self._resolve_pipeline_sequences(groups)
        if not self._ensure_segmentation_backends_ready(list(resolved_sequences.values())):
            return

        for group_name, seq in resolved_sequences.items():
            self.state.segmentation_results.pop(group_name, None)
            prefix = f"{group_name}_"
            for old_key in [k for k in self.state.segmentation_status if k.startswith(prefix)]:
                self.state.segmentation_status.pop(old_key, None)
            for idx in range(len(seq.steps)):
                step_key = f"{group_name}_{idx}"
                self.state.segmentation_status[step_key] = "Queued"
                self.segmentation_panel.update_step_status(group_name, idx, "Queued")

        if len(resolved_sequences) == 1:
            self.state.active_segmentation_method = next(iter(resolved_sequences))

        self.state.disagreement_report = None
        self.state.disagreement_heatmap = None
        self._seg_errors = []
        steps_per_sample = max(1, sum(len(seq.steps) for seq in resolved_sequences.values()))
        n_target = len(target_samples) if use_scoped_batch else 1
        self._seg_total_steps = n_target * steps_per_sample
        self._seg_completed_steps = 0

        iris_log(
            "IRIS-Viewer",
            "Segmentation",
            f"Launching {len(resolved_sequences)} pipeline group(s) across {n_target} sample(s) "
            f"(scope='{scope_mode}')...",
        )

        self.segmentation_panel.set_running_state(True)
        self.segmentation_panel.set_progress(
            0,
            self._seg_total_steps,
            f"Starting segmentation (0/{self._seg_total_steps})...",
        )

        if use_scoped_batch:
            self._run_multi_segmentation_pipeline(
                resolved_sequences,
                target_samples=target_samples,
                save_to_disk=save_to_disk,
            )
        else:
            excl_mask = self._resolve_sample_exclusion_mask(
                getattr(self.state, "current_sample_name", None)
            )
            self.pipeline_service.execute_pipeline_groups(
                groups=resolved_sequences,
                image=self.state.raw_image,
                on_step_start=self._on_segmentation_step_start,
                on_step_complete=self._on_single_segmentation_done,
                on_group_complete=self._on_group_complete,
                on_all_complete=self._on_all_segmentations_complete,
                on_error=self._on_segmentation_error,
                exclusion_mask=excl_mask,
            )

    def track_worker(
        self,
        worker: Any,
        on_error: Optional[Callable[[Exception], None]] = None,
        error_title: str = "Worker Error",
        error_prefix: str = "An error occurred during background processing",
    ) -> Any:
        """Register a worker in active_workers, connect automatic cleanup on finished,
        and connect an errored handler to notify the user and reset UI states.
        """
        def _cleanup():
            if worker in self._active_workers:
                self._active_workers.remove(worker)

        worker.finished.connect(_cleanup)

        def _handle_error(exc: Exception):
            _cleanup()
            log_error("IRIS-Viewer", "Segmentation", f"{error_title}: {exc}")
            if on_error:
                try:
                    on_error(exc)
                except Exception as inner_e:
                    log_error(
                        "IRIS-Viewer",
                        "Segmentation",
                        f"{error_title} callback raised: {inner_e}",
                    )
            else:
                QMessageBox.critical(
                    self.control_widget, error_title, f"{error_prefix}:\n{exc}"
                )

        worker.errored.connect(_handle_error)
        self._active_workers.append(worker)
        return worker

    def _run_multi_segmentation_pipeline(
        self,
        groups: dict,
        target_samples: Optional[List[str]] = None,
        save_to_disk: Optional[bool] = None,
    ) -> None:
        backends = self.pipeline_service.backends
        device = "cpu"
        try:
            device = self.pipeline_service._get_device()
        except Exception:
            pass
        gpu_lock = self.pipeline_service._gpu_lock
        scale_val = self._get_scale_val()

        if save_to_disk is None:
            sp = getattr(self, "segmentation_panel", None)
            pb = getattr(sp, "pipeline_builder", None) if sp is not None else None
            save_to_disk = (
                bool(pb.should_save_masks_to_disk())
                if pb is not None and hasattr(pb, "should_save_masks_to_disk")
                else False
            )

        target_list = (
            list(target_samples)
            if target_samples is not None
            else list(self.state.multi_sample_images.keys())
        )
        sample_sources: List[Tuple[str, Optional[np.ndarray], Optional[Path]]] = []
        for sn in target_list:
            img = self.state.multi_sample_images.get(sn)
            if img is None and sn == self.state.current_sample_name:
                img = self.state.raw_image
            img_path = self.state.file_map.get(sn)
            if img is not None or img_path is not None:
                sample_sources.append((sn, img, img_path))

        displayed_samples = set(self.state.multi_sample_images.keys()) | set(
            self.state.sample_layers_map.keys()
        )
        if self.state.raw_image is not None and self.state.current_sample_name:
            displayed_samples.add(self.state.current_sample_name)

        groups_snapshot = self._resolve_pipeline_sequences(groups)
        n_samples = len(sample_sources)
        n_groups = len(groups_snapshot)
        total_steps = max(1, n_samples * sum(len(seq.steps) for seq in groups_snapshot.values()))
        active_group = (
            self.state.active_segmentation_method
            if self.state.active_segmentation_method in groups_snapshot
            else next(iter(groups_snapshot))
        )
        rep_sample = (
            self.state.current_sample_name
            if self.state.current_sample_name in {s[0] for s in sample_sources}
            else (sample_sources[0][0] if sample_sources else None)
        )
        default_mask_root = self._user_mask_save_dir() or (
            Path(self.state.saved_masks_dir)
            if getattr(self.state, "saved_masks_dir", None) is not None
            else (
                resolve_writable_mask_root(Path(self.state.image_dir), create=True)
                if getattr(self.state, "image_dir", None) is not None
                else None
            )
        )

        self._multi_done_steps = 0
        self._multi_any_masks = False
        fatal_error = [False]
        batch_summary_rows: List[Dict[str, Any]] = []
        saved_samples_set: set[str] = set()
        resolved_mask_roots: List[Path] = []
        apply_excl = bool(getattr(self.state, "apply_artifact_exclusion", True))
        excl_snapshot: Dict[str, Optional[np.ndarray]] = (
            {sn: self._resolve_sample_exclusion_mask(sn) for sn, _img, _p in sample_sources}
            if apply_excl
            else {}
        )

        @thread_worker
        def _process_all():
            for s_idx, (sample_name, image, img_path) in enumerate(sample_sources, start=1):
                loaded_from_disk = image is None and img_path is not None
                if loaded_from_disk:
                    image, _ = load_multichannel_tiff(img_path)
                    image = self.state.slice_selected_channels(sample_name, image)
                if image is None:
                    continue

                sample_mask_root = default_mask_root
                if sample_mask_root is None and img_path is not None:
                    sample_mask_root = resolve_writable_mask_root(
                        Path(img_path).parent, create=True
                    )
                sample_excl = excl_snapshot.get(sample_name) if apply_excl else None

                for group_name, seq in groups_snapshot.items():
                    group_res: Optional[dict] = {"nuclear": None, "cytoplasm": None}
                    for ev in iter_execute_sequence(
                        group_name=group_name,
                        sequence=seq,
                        image=image,
                        backends=backends,
                        device=device,
                        gpu_lock=gpu_lock,
                        log_prefix=f"[{s_idx}/{n_samples}] {sample_name}",
                        exclusion_mask=sample_excl,
                    ):
                        etype = ev[0]
                        if etype == "step_start":
                            _, gname, step_idx, label = ev
                            yield (
                                "step_start",
                                s_idx,
                                n_samples,
                                sample_name,
                                gname,
                                step_idx,
                                label,
                            )
                        elif etype == "step":
                            _, gname, step_idx, label, _res = ev
                            yield (
                                "step_done",
                                s_idx,
                                n_samples,
                                sample_name,
                                gname,
                                step_idx,
                                label,
                            )
                        elif etype == "error":
                            _, gname, step_idx, label, err_msg = ev
                            yield (
                                "step_error",
                                s_idx,
                                n_samples,
                                sample_name,
                                gname,
                                step_idx,
                                label,
                                err_msg,
                            )
                        elif etype == "group_done":
                            _, gname, group_res = ev

                    nuc = group_res.get("nuclear") if group_res is not None else None
                    cyto = group_res.get("cytoplasm") if group_res is not None else None
                    n_nuc = _count_labels(nuc)
                    n_cyto = _count_labels(cyto)
                    iris_log(
                        "IRIS-Viewer",
                        "Segmentation",
                        f"[{s_idx}/{n_samples}] {sample_name} | "
                        f"{group_name} -> {n_nuc} nuclei, {n_cyto} cytoplasm",
                    )

                    saved_path: Optional[Path] = None
                    if (
                        save_to_disk
                        and sample_mask_root is not None
                        and (nuc is not None or cyto is not None)
                    ):
                        saved_path = save_pipeline_mask_for_sample(
                            sample_mask_root, sample_name, group_name, nuc, cyto
                        )

                    keep_in_ram = (
                        not save_to_disk
                        or sample_name in displayed_samples
                        or sample_name == rep_sample
                        or saved_path is None
                    )
                    if not keep_in_ram:
                        yield (
                            "group_saved",
                            s_idx,
                            n_samples,
                            sample_name,
                            group_name,
                            str(saved_path),
                            n_nuc,
                            n_cyto,
                        )
                        group_res = None
                        nuc = None
                        cyto = None
                        gc.collect()
                    else:
                        yield (
                            "group_done",
                            s_idx,
                            n_samples,
                            sample_name,
                            group_name,
                            group_res,
                            str(saved_path) if saved_path is not None else "",
                        )

                if loaded_from_disk:
                    image = None
                    gc.collect()

        def _upsert_sample_mask_layer(
            sample_name: str,
            group_name: str,
            mask_arr: np.ndarray,
            lname: str,
            translate: Tuple[float, float],
            is_vis: bool,
            layer_opacity: float,
        ) -> None:
            sample_layers = self.state.sample_layers_map.setdefault(sample_name, [])
            existing_lyr = None
            for lyr in list(sample_layers):
                if lyr not in self.viewer.layers:
                    sample_layers.remove(lyr)
                    continue
                if get_layer_base_name(lyr) == lname and (
                    get_layer_sample_name(lyr) in (sample_name, None)
                ):
                    existing_lyr = lyr
                    break

            if existing_lyr is not None:
                ViewerController._assign_labels_layer_data(existing_lyr, mask_arr)
                existing_lyr.translate = translate
                existing_lyr.scale = (scale_val, scale_val)
                existing_lyr.opacity = layer_opacity
                existing_lyr.visible = is_vis
                try:
                    existing_lyr.contour = 0
                except Exception:
                    pass
                self._bring_layer_to_top(existing_lyr)
                lyr = existing_lyr
            else:
                meta = {
                    "sample_name": sample_name,
                    "layer_type": "segmentation",
                    "base_name": lname,
                    "segmentation_name": lname,
                }
                lyr = self._upsert_labels_layer(
                    mask_arr,
                    layer_name=lname,
                    scale_val=scale_val,
                    translate=translate,
                    visible=is_vis,
                    metadata=meta,
                    opacity=layer_opacity,
                )
                sample_layers.append(lyr)
                self.multi_sample_svc._register_layer(lyr, lname)
                lyr.opacity = layer_opacity
                lyr.visible = is_vis
                try:
                    lyr.contour = 0
                except Exception:
                    pass
                self.state.persistent_settings.setdefault(lname, {})["visible"] = is_vis
                self.state.persistent_settings[lname]["opacity"] = layer_opacity
                if lname not in self.added_legend_entries:
                    self.legend_widget.add_segmentation_row(lyr, lname, "#888888")
                    self.added_legend_entries.add(lname)
                elif hasattr(self.legend_widget, "register_sample_mask_layer"):
                    self.legend_widget.register_sample_mask_layer(
                        sample_name, lyr, lname, "#888888", layer_type="labels"
                    )

        def _on_yield(val: tuple) -> None:
            etype = val[0]
            if etype == "step_start":
                _, s_idx, n_s, sample_name, gname, step_idx, label = val
                self.state.segmentation_status[f"{gname}_{step_idx}"] = "Running"
                self.segmentation_panel.update_step_status(gname, step_idx, "Running")
                self.segmentation_panel.set_progress(
                    self._multi_done_steps,
                    total_steps,
                    f"[{s_idx}/{n_s}] {sample_name} | {gname}: {label}...",
                )
            elif etype == "step_done":
                _, s_idx, n_s, sample_name, gname, step_idx, label = val
                self._multi_done_steps += 1
                self.state.segmentation_status[f"{gname}_{step_idx}"] = "Done"
                self.segmentation_panel.update_step_status(gname, step_idx, "Done")
                self.segmentation_panel.set_progress(
                    self._multi_done_steps,
                    total_steps,
                    f"[{s_idx}/{n_s}] {sample_name} | {gname}: {label} done",
                )
            elif etype == "step_error":
                _, s_idx, n_s, sample_name, gname, step_idx, label, err_msg = val
                self._multi_done_steps += 1
                self.state.segmentation_status[f"{gname}_{step_idx}"] = "Failed"
                self.segmentation_panel.update_step_status(gname, step_idx, "Failed")
                self._seg_errors.append(
                    f"[{sample_name}] {gname} / {label} (step {step_idx + 1}): {err_msg}"
                )
                self.segmentation_panel.set_progress(
                    self._multi_done_steps,
                    total_steps,
                    f"[{s_idx}/{n_s}] {sample_name} | {gname}: {label} failed",
                )
            elif etype == "group_saved":
                _, _s_idx, _n_s, sample_name, group_name, saved_path_str, n_nuc, n_cyto = val
                saved_p = Path(saved_path_str)
                if n_nuc > 0 or n_cyto > 0:
                    self._multi_any_masks = True
                self.state.saved_mask_index.setdefault(sample_name, {})[group_name] = saved_p
                mask_root_cand = saved_p.parent.parent
                if mask_root_cand not in resolved_mask_roots:
                    resolved_mask_roots.append(mask_root_cand)
                if getattr(self.state, "saved_masks_dir", None) is None:
                    self.state.saved_masks_dir = mask_root_cand
                saved_samples_set.add(sample_name)
                entry = self.state.batch_results.get(sample_name)
                if not isinstance(entry, dict):
                    entry = {}
                    self.state.batch_results[sample_name] = entry
                entry[group_name] = {
                    "nuclear": None,
                    "cytoplasm": None,
                    "saved_path": saved_p,
                    "nuclear_cells": int(n_nuc),
                    "cytoplasm_cells": int(n_cyto),
                }
                batch_summary_rows.append(
                    {
                        "sample_name": sample_name,
                        "pipeline_name": group_name,
                        "mask_path": str(saved_p),
                        "nuclear_cells": int(n_nuc),
                        "cytoplasm_cells": int(n_cyto),
                    }
                )
            elif etype == "group_done":
                if len(val) >= 7:
                    _, _s_idx, _n_s, sample_name, group_name, res, saved_path_str = val[:7]
                else:
                    _, _s_idx, _n_s, sample_name, group_name, res = val[:6]
                    saved_path_str = ""
                nuc = res.get("nuclear")
                cyto = res.get("cytoplasm")
                if nuc is not None or cyto is not None:
                    self._multi_any_masks = True

                if saved_path_str:
                    saved_p = Path(saved_path_str)
                    self.state.saved_mask_index.setdefault(sample_name, {})[group_name] = saved_p
                    mask_root_cand = saved_p.parent.parent
                    if mask_root_cand not in resolved_mask_roots:
                        resolved_mask_roots.append(mask_root_cand)
                    if getattr(self.state, "saved_masks_dir", None) is None:
                        self.state.saved_masks_dir = mask_root_cand
                    saved_samples_set.add(sample_name)
                    batch_summary_rows.append(
                        {
                            "sample_name": sample_name,
                            "pipeline_name": group_name,
                            "mask_path": str(saved_p),
                            "nuclear_cells": _count_labels(nuc),
                            "cytoplasm_cells": _count_labels(cyto),
                        }
                    )

                entry = self.state.batch_results.get(sample_name)
                if not isinstance(entry, dict):
                    entry = {}
                    self.state.batch_results[sample_name] = entry
                entry[group_name] = res

                if group_name == active_group and nuc is not None:
                    self.state.masks_map[sample_name] = nuc
                if sample_name == rep_sample:
                    self.state.segmentation_results[group_name] = res

                if sample_name in displayed_samples:
                    t = self._get_sample_world_translate(sample_name)
                    is_vis = group_name == active_group
                    if nuc is not None:
                        _upsert_sample_mask_layer(
                            sample_name,
                            group_name,
                            nuc,
                            f"{group_name} Nuclear Mask",
                            t,
                            is_vis,
                            0.8,
                        )
                    if cyto is not None:
                        _upsert_sample_mask_layer(
                            sample_name,
                            group_name,
                            cyto,
                            f"{group_name} Cyto Mask",
                            t,
                            is_vis,
                            0.5,
                        )

        def _on_multi_all_done() -> None:
            if worker in self.pipeline_service._active_workers:
                self.pipeline_service._active_workers.remove(worker)
            self.segmentation_panel.set_running_state(False)
            if fatal_error[0]:
                return

            if save_to_disk and batch_summary_rows:
                summary_root = (
                    default_mask_root
                    or (resolved_mask_roots[0] if resolved_mask_roots else None)
                    or getattr(self.state, "saved_masks_dir", None)
                )
                if summary_root is not None:
                    write_batch_segmentation_summary(summary_root, batch_summary_rows)

            segmented_samples = [
                sn
                for sn, _img, _p in sample_sources
                if (
                    isinstance(self.state.batch_results.get(sn), dict)
                    and any(
                        isinstance(v, dict)
                        and (
                            v.get("nuclear") is not None
                            or v.get("cytoplasm") is not None
                            or v.get("saved_path") is not None
                        )
                        for v in self.state.batch_results[sn].values()
                    )
                )
                or sn in saved_samples_set
            ]
            qc_sample = (
                rep_sample
                if rep_sample in segmented_samples
                else (segmented_samples[0] if segmented_samples else None)
            )
            if qc_sample is not None:
                self.state.current_sample_name = qc_sample
                qc_entry = self.state.batch_results.get(qc_sample, {})
                in_mem_seg = {
                    g: r
                    for g, r in qc_entry.items()
                    if isinstance(r, dict)
                    and (r.get("nuclear") is not None or r.get("cytoplasm") is not None)
                }
                self.state.segmentation_results.clear()
                self.state.segmentation_results.update(in_mem_seg)
                if not in_mem_seg and qc_sample in self.state.saved_mask_index:
                    self._load_saved_masks_into_sample(
                        qc_sample, add_layers=False, preserve_existing=False
                    )

            self._sync_segmentation_sources()
            all_qc_samples = list(segmented_samples)
            for sn in sorted(getattr(self.state, "saved_mask_index", {}).keys()):
                if sn not in all_qc_samples:
                    all_qc_samples.append(sn)
            if hasattr(self.disagreement_panel, "update_available_samples"):
                self.disagreement_panel.update_available_samples(
                    all_qc_samples, active_sample=qc_sample
                )

            if not self._multi_any_masks:
                detail = (
                    "\n".join(self._seg_errors)
                    if self._seg_errors
                    else "Multi-sample segmentation failed. Check dependencies and parameters."
                )
                QMessageBox.warning(self.control_widget, "No Results", detail)
                return

            total_cells = 0
            for sn, _img, _p in sample_sources:
                m_arr = self.state.masks_map.get(sn)
                if m_arr is not None:
                    total_cells += _count_labels(m_arr)
                else:
                    b_ent = self.state.batch_results.get(sn)
                    if isinstance(b_ent, dict):
                        g_ent = b_ent.get(active_group)
                        if not isinstance(g_ent, dict) and b_ent:
                            g_ent = next(iter(b_ent.values()))
                        if isinstance(g_ent, dict):
                            total_cells += int(g_ent.get("nuclear_cells", 0) or 0)
            if n_groups >= 2:
                self.segmentation_panel.lbl_disagreement_status.setText(
                    f"Ready for disagreement check: {n_groups} pipeline(s) ({n_samples} samples)"
                )
            else:
                self.segmentation_panel.lbl_disagreement_status.setText(
                    f"Completed {active_group} across {n_samples} sample(s) ({total_cells:,} cells)"
                )
            self.segmentation_panel.lbl_studio_summary.setText(
                f"Pipelines: {n_groups} x {n_samples} samples ({total_cells:,} cells) | "
                "Disagreements: Ready | Features: Idle"
            )
            if self._seg_errors:
                QMessageBox.warning(
                    self.control_widget,
                    "Partial Segmentation Errors",
                    "Some multi-sample steps reported errors:\n\n"
                    + "\n".join(self._seg_errors[:10]),
                )

        def _on_multi_seg_error(exc: Exception) -> None:
            fatal_error[0] = True
            if worker in self.pipeline_service._active_workers:
                self.pipeline_service._active_workers.remove(worker)
            self.segmentation_panel.set_running_state(False)
            QMessageBox.critical(
                self.control_widget,
                "Segmentation Error",
                f"Multi-sample segmentation pipeline failed:\n{exc}",
            )

        worker = _process_all()
        worker.yielded.connect(_on_yield)
        worker.finished.connect(_on_multi_all_done)
        self.pipeline_service._active_workers.append(worker)
        self.track_worker(
            worker,
            on_error=_on_multi_seg_error,
            error_title="Segmentation Error",
            error_prefix="Multi-sample segmentation failed",
        )
        worker.start()

    def _on_segmentation_step_start(
        self, group_name: str, step_idx: int, method_name: str
    ) -> None:
        step_key = f"{group_name}_{step_idx}"
        self.state.segmentation_status[step_key] = "Running"
        self.segmentation_panel.update_step_status(group_name, step_idx, "Running")
        done = getattr(self, "_seg_completed_steps", 0)
        total = getattr(self, "_seg_total_steps", 0)
        msg = f"Running {group_name} step {step_idx + 1} ({method_name})..."
        self.segmentation_panel.set_progress(done, total, msg)
        iris_log("IRIS-Viewer", "Segmentation", msg)

    def _on_segmentation_error(
        self, group_name: str, step_idx: int, method_name: str, error_msg: str
    ) -> None:
        step_key = f"{group_name}_{step_idx}"
        self.state.segmentation_status[step_key] = "Failed"
        self.segmentation_panel.update_step_status(group_name, step_idx, "Failed")
        self._seg_completed_steps = getattr(self, "_seg_completed_steps", 0) + 1
        if not hasattr(self, "_seg_errors") or self._seg_errors is None:
            self._seg_errors = []
        self._seg_errors.append(
            f"{group_name} / {method_name} (step {step_idx + 1}): {error_msg}"
        )
        total = getattr(self, "_seg_total_steps", 0)
        self.segmentation_panel.set_progress(
            self._seg_completed_steps,
            total,
            f"Failed {group_name}: {method_name} ({self._seg_completed_steps}/{total})",
        )
        log_error(
            "IRIS-Viewer",
            "Segmentation",
            f"{group_name}/{method_name} (step {step_idx}): {error_msg}",
        )

    def _on_single_segmentation_done(
        self, group_name: str, step_idx: int, method_name: str, seg_result: dict
    ) -> None:
        step_key = f"{group_name}_{step_idx}"
        self.state.segmentation_status[step_key] = "Done"
        self.segmentation_panel.update_step_status(group_name, step_idx, "Done")
        self._seg_completed_steps = getattr(self, "_seg_completed_steps", 0) + 1
        total = getattr(self, "_seg_total_steps", 0)
        self.segmentation_panel.set_progress(
            self._seg_completed_steps,
            total,
            f"Completed {group_name}: {method_name} ({self._seg_completed_steps}/{total})",
        )

    def _on_group_complete(self, group_name: str, seg_result: dict) -> None:
        self.state.segmentation_results[group_name] = seg_result
        scale_val = ViewerController._get_scale_val(self)
        cur_sample = getattr(self.state, "current_sample_name", None)

        def _add_or_update_mask(data: np.ndarray | None, suffix: str) -> None:
            if data is None:
                return
            layer_name = f"{group_name} {suffix}"
            opac = 0.5 if "cyto" in suffix.lower() else 0.8
            meta: Dict[str, Any] = {
                "layer_type": "segmentation",
                "base_name": layer_name,
                "segmentation_name": layer_name,
            }
            if cur_sample:
                meta["sample_name"] = cur_sample
            lyr = ViewerController._upsert_labels_layer(
                self,
                data,
                layer_name=layer_name,
                scale_val=scale_val,
                translate=(0.0, 0.0),
                visible=False,
                metadata=meta,
                opacity=opac,
            )
            if cur_sample:
                sl = self.state.sample_layers_map.setdefault(cur_sample, [])
                if lyr not in sl:
                    sl.append(lyr)
            if layer_name not in self.added_legend_entries:
                self.legend_widget.add_segmentation_row(lyr, layer_name, "#888888")
                self.added_legend_entries.add(layer_name)
            elif cur_sample and hasattr(self.legend_widget, "register_sample_mask_layer"):
                self.legend_widget.register_sample_mask_layer(
                    cur_sample, lyr, layer_name, "#888888", layer_type="labels"
                )

        _add_or_update_mask(seg_result.get("nuclear"), "Nuclear Mask")
        _add_or_update_mask(seg_result.get("cytoplasm"), "Cyto Mask")
        if cur_sample and self._should_persist_masks_to_disk(cur_sample):
            self._persist_pipeline_mask_to_disk(
                cur_sample,
                group_name,
                seg_result.get("nuclear"),
                seg_result.get("cytoplasm"),
            )
        self._sync_segmentation_sources()

    def _on_all_segmentations_complete(self) -> None:
        self.segmentation_panel.set_running_state(False)
        masks = {
            m: res
            for m, res in self.state.segmentation_results.items()
            if res.get("nuclear") is not None or res.get("cytoplasm") is not None
        }
        seg_errors = getattr(self, "_seg_errors", [])
        if not masks:
            detail = (
                "\n".join(seg_errors)
                if seg_errors
                else "All segmentation groups failed.  Check dependencies and parameters."
            )
            QMessageBox.warning(
                self.control_widget,
                "Segmentation Failed" if seg_errors else "No Results",
                detail,
            )
            return

        self._sync_segmentation_sources()
        cur_s = self.state.current_sample_name
        if cur_s:
            b_entry = self.state.batch_results.get(cur_s)
            if not isinstance(b_entry, dict):
                b_entry = {}
                self.state.batch_results[cur_s] = b_entry
            b_entry.update(masks)

        if hasattr(self.disagreement_panel, "update_available_samples"):
            all_qc_samples: List[str] = []
            seen_qc: set[str] = set()
            qc_combo = getattr(self.disagreement_panel, "combo_qc_sample", None)
            if qc_combo is not None and hasattr(qc_combo, "count"):
                for idx in range(qc_combo.count()):
                    txt = str(qc_combo.itemText(idx) or "").strip()
                    if txt and txt not in seen_qc:
                        seen_qc.add(txt)
                        all_qc_samples.append(txt)
            for sn, val in getattr(self.state, "batch_results", {}).items():
                if sn and sn not in seen_qc and isinstance(val, dict) and val:
                    seen_qc.add(sn)
                    all_qc_samples.append(sn)
            for sn in sorted(getattr(self.state, "saved_mask_index", {}).keys()):
                if sn and sn not in seen_qc:
                    seen_qc.add(sn)
                    all_qc_samples.append(sn)
            if cur_s and cur_s not in seen_qc:
                seen_qc.add(cur_s)
                all_qc_samples.append(cur_s)
            self.disagreement_panel.update_available_samples(
                all_qc_samples, active_sample=cur_s
            )
        n = len(masks)
        active = self.state.active_segmentation_method or next(iter(masks))
        nuc_active, cyto_active = self.state.get_active_masks()
        n_cells = _count_labels(
            nuc_active if _has_positive_labels(nuc_active) else cyto_active
        )
        if n >= 2:
            self.segmentation_panel.lbl_disagreement_status.setText(
                f"Ready for disagreement check: {n} pipeline(s)"
            )
        else:
            self.segmentation_panel.lbl_disagreement_status.setText(
                f"Completed 1 pipeline ({active}); run >= 2 for disagreement check"
            )
        self.segmentation_panel.lbl_studio_summary.setText(
            f"Pipelines: {n} applied ({n_cells:,} cells) | Disagreements: Ready | Features: Idle"
        )
        if seg_errors:
            QMessageBox.warning(
                self.control_widget,
                "Partial Segmentation Errors",
                "Some segmentation steps failed:\n\n" + "\n".join(seg_errors[:10]),
            )

    def _cancel_segmentation(self) -> None:
        self.pipeline_service.cancel_all()
        self.segmentation_panel.set_running_state(False)

        for key in list(self.state.segmentation_status.keys()):
            if self.state.segmentation_status[key] in ("Running", "Queued"):
                self.state.segmentation_status[key] = "Cancelled"
                parts = key.rsplit("_", 1)
                if len(parts) == 2:
                    group_name, step_str = parts
                    try:
                        step_idx = int(step_str)
                        self.segmentation_panel.update_step_status(
                            group_name, step_idx, "Cancelled"
                        )
                    except ValueError:
                        pass

        self.state.batch_queue.clear()
        self.control_widget.btn_batch.setText("Batch Process All Samples")
        self.control_widget.btn_batch.setEnabled(True)

        QMessageBox.information(
            self.control_widget,
            "Cancellation Sent",
            "Segmentation cancellation requested.\n\n"
            "Note: a running deep-learning operation must finish its current "
            "tensor pass before the worker thread actually closes.",
        )

    # Active Mask & Disagreement QC

    def _clear_sample_dependent_qc_and_feature_state(
        self, *, preserve_cohort_tables: bool = False
    ) -> None:
        """Clear stale disagreement hotspots, QC overlays, and optionally feature export state."""
        self.state.disagreement_report = None
        self.state.disagreement_heatmap = None
        if hasattr(self, "_ctx") and self._ctx is not None:
            self._ctx.flagged_cells = []
            self._ctx.current_issue_idx = -1

        viewer = getattr(self, "viewer", None)
        if viewer is not None and hasattr(viewer, "layers"):
            for lname in (
                "Disagreement Heatmap",
                "Disagreement Contours",
                "Method Comparison Overlay",
                "Active Disagreement Isolation",
            ):
                if lname in viewer.layers:
                    viewer.layers[lname].visible = False
            if "Review BBox" in viewer.layers:
                try:
                    viewer.layers["Review BBox"].data = []
                except Exception:
                    pass

        rsvc = getattr(self, "review_svc", None)
        if rsvc is not None and isinstance(
            getattr(rsvc, "_dismissed_qc_methods", None), set
        ):
            rsvc._dismissed_qc_methods.clear()

        dp = getattr(self, "disagreement_panel", None)
        if dp is not None:
            if hasattr(dp, "clear_sample_state") and callable(dp.clear_sample_state):
                dp.clear_sample_state()
            else:
                if hasattr(dp, "clear_region_review"):
                    dp.clear_region_review()
                if hasattr(dp, "table_hotspots"):
                    dp.table_hotspots.setRowCount(0)
                if hasattr(dp, "lbl_issue_count"):
                    dp.lbl_issue_count.setText("0 hotspots")

        if not preserve_cohort_tables:
            self.state.features_df = None
            if hasattr(self.state, "features_adata"):
                self.state.features_adata = None
            fp = getattr(self, "feature_panel", None)
            if fp is not None:
                if hasattr(fp, "clear_sample_state") and callable(fp.clear_sample_state):
                    fp.clear_sample_state()
                elif hasattr(fp, "populate_preview"):
                    fp.populate_preview(pd.DataFrame())

    def _stash_current_sample_in_batch_results(self) -> None:
        """Preserve outgoing sample's in-memory segmentation pipelines in batch_results."""
        prev_s = getattr(self.state, "current_sample_name", None)
        if not prev_s or not getattr(self.state, "segmentation_results", None):
            return
        live_masks = {
            m: r
            for m, r in self.state.segmentation_results.items()
            if m != "Loaded"
            and isinstance(r, dict)
            and (r.get("nuclear") is not None or r.get("cytoplasm") is not None)
        }
        if not live_masks:
            return
        b_entry = self.state.batch_results.get(prev_s)
        if not isinstance(b_entry, dict):
            b_entry = {}
            self.state.batch_results[prev_s] = b_entry
        b_entry.update(live_masks)

    def _on_control_sample_selected(self, sample_name: str) -> None:
        """Handle Control sample dropdown change and keep Disagreement QC synchronized."""
        sample_name = str(sample_name or "").strip()
        if not sample_name or getattr(self, "_syncing_sample_switch", False):
            return
        self._syncing_sample_switch = True
        try:
            self._stash_current_sample_in_batch_results()
            self._clear_sample_dependent_qc_and_feature_state(
                preserve_cohort_tables=True
            )
            self.image_svc.on_sample_selected(sample_name)

            cached_entry = self.state.batch_results.get(sample_name)
            if isinstance(cached_entry, dict):
                in_mem = {
                    g: res
                    for g, res in cached_entry.items()
                    if isinstance(res, dict)
                    and (res.get("nuclear") is not None or res.get("cytoplasm") is not None)
                }
                if in_mem:
                    for g, res in in_mem.items():
                        self.state.segmentation_results.setdefault(g, res)

            dp = getattr(self, "disagreement_panel", None)
            qc_combo = getattr(dp, "combo_qc_sample", None) if dp is not None else None
            if qc_combo is not None and hasattr(qc_combo, "findText"):
                idx = qc_combo.findText(sample_name)
                if idx >= 0:
                    qc_combo.blockSignals(True)
                    qc_combo.setCurrentIndex(idx)
                    qc_combo.blockSignals(False)

            self._sync_segmentation_sources()
            if hasattr(self, "_sync_sample_scope_bars"):
                self._sync_sample_scope_bars()
            self._sync_downstream_panels()
        finally:
            self._syncing_sample_switch = False

    def _on_qc_sample_changed(self, sample_name: str) -> None:
        sample_name = str(sample_name).strip()
        if not sample_name or getattr(self, "_syncing_sample_switch", False):
            return

        self._syncing_sample_switch = True
        try:
            prev_sample = getattr(self.state, "current_sample_name", None)
            if prev_sample and prev_sample != sample_name:
                ViewerController._stash_current_sample_in_batch_results(self)

            entry = self.state.batch_results.get(sample_name)
            sample_seg: Dict[str, Dict[str, Optional[np.ndarray]]] = {}
            if isinstance(entry, dict):
                sample_seg = {
                    g: res
                    for g, res in entry.items()
                    if isinstance(res, dict)
                    and (res.get("nuclear") is not None or res.get("cytoplasm") is not None)
                }

            saved_entries = getattr(self.state, "saved_mask_index", {}).get(sample_name, {})
            missing_saved = isinstance(saved_entries, dict) and any(
                p_name not in sample_seg for p_name in saved_entries.keys()
            )
            if (not sample_seg or missing_saved) and (
                sample_name in getattr(self.state, "saved_mask_index", {})
                or (
                    getattr(self.state, "saved_masks_dir", None) is not None
                    and (Path(self.state.saved_masks_dir) / sample_name).is_dir()
                )
            ):
                self._load_saved_masks_into_sample(
                    sample_name,
                    add_layers=False,
                    preserve_existing=True,
                    target_dict=sample_seg,
                )

            cw = getattr(self, "control_widget", None)
            combo_s = getattr(cw, "combo_sample", None) if cw is not None else None
            if combo_s is not None and hasattr(combo_s, "findText"):
                idx = combo_s.findText(sample_name)
                if idx >= 0:
                    combo_s.blockSignals(True)
                    combo_s.setCurrentIndex(idx)
                    combo_s.blockSignals(False)

            is_multi_canvas = bool(getattr(self.state, "multi_sample_images", None)) or (
                len(getattr(self.state, "sample_layers_map", {}) or {}) > 1
            )
            file_map = getattr(self.state, "file_map", {}) or {}

            if not sample_seg:
                if not is_multi_canvas and sample_name in file_map and hasattr(self, "image_svc"):
                    ViewerController._clear_sample_dependent_qc_and_feature_state(
                        self, preserve_cohort_tables=True
                    )
                    self.image_svc.on_sample_selected(sample_name)
                    self._sync_segmentation_sources()
                    if hasattr(self, "_sync_sample_scope_bars"):
                        self._sync_sample_scope_bars()
                    self._sync_downstream_panels()
                return

            if (
                not is_multi_canvas
                and sample_name in file_map
                and (prev_sample != sample_name or self.state.raw_image is None)
            ):
                img_p = Path(file_map[sample_name])
                img_svc = getattr(self, "image_svc", None)
                viewer = getattr(self, "viewer", None)
                lw = getattr(self, "legend_widget", None)
                if (
                    img_svc is not None
                    and hasattr(img_svc, "_on_image_loaded")
                    and viewer is not None
                    and hasattr(viewer, "layers")
                    and img_p.is_file()
                ):
                    if hasattr(img_svc, "_sample_load_seq"):
                        img_svc._sample_load_seq += 1
                    viewer.layers.clear()
                    if lw is not None and hasattr(lw, "clear"):
                        lw.clear()
                    if hasattr(self, "added_legend_entries"):
                        self.added_legend_entries.clear()
                    msvc = getattr(self, "multi_sample_svc", None)
                    if msvc is not None and hasattr(msvc, "_added_master_legends"):
                        msvc._added_master_legends.clear()
                    self.state.sample_layers_map.clear()
                    try:
                        self.state.reset_sample_state(preserve_cohort_tables=True)
                    except TypeError:
                        self.state.reset_sample_state()
                    self.state.current_sample_name = sample_name
                    sel_map = getattr(self.state, "selected_channel_indices_map", None) or {}
                    pyr, _ = load_multichannel_tiff_pyramid(
                        img_p,
                        compute_contrast=False,
                        selected_channels=sel_map.get(sample_name),
                    )
                    img_svc._on_image_loaded((pyr, int(pyr[0].shape[0])), sample_name)
                    if "Loaded" not in sample_seg:
                        prev_clr_dup = getattr(self, "_clearing_layers", False)
                        self._clearing_layers = True
                        try:
                            for dup_name in ("Nuclear Segmentation", "Cytoplasm Segmentation"):
                                if dup_name in viewer.layers:
                                    viewer.layers.remove(viewer.layers[dup_name])
                        finally:
                            self._clearing_layers = prev_clr_dup
                else:
                    raw_arr, _ = load_multichannel_tiff(img_p)
                    self.state.raw_image = self.state.slice_selected_channels(sample_name, raw_arr)
            elif is_multi_canvas and hasattr(self, "_on_zoom_to_sample"):
                self._on_zoom_to_sample(sample_name)

            self.state.current_sample_name = sample_name
            self.state.segmentation_results.clear()
            self.state.segmentation_results.update(sample_seg)
            ViewerController._clear_sample_dependent_qc_and_feature_state(
                self, preserve_cohort_tables=True
            )

            if not is_multi_canvas and hasattr(self, "_upsert_labels_layer"):
                viewer = getattr(self, "viewer", None)
                lw = getattr(self, "legend_widget", None)
                scale_val = ViewerController._get_scale_val(self)
                if viewer is not None and hasattr(viewer, "layers"):
                    existing_bases = {get_layer_base_name(l) for l in viewer.layers}
                    for g_name, res in sample_seg.items():
                        for key, sfx, opac in (
                            ("nuclear", "Nuclear Mask", 0.8),
                            ("cytoplasm", "Cyto Mask", 0.5),
                        ):
                            arr = res.get(key) if isinstance(res, dict) else None
                            if arr is None:
                                continue
                            lname = f"{g_name} {sfx}"
                            if lname in existing_bases:
                                continue
                            meta = {
                                "sample_name": sample_name,
                                "layer_type": "segmentation",
                                "base_name": lname,
                                "segmentation_name": lname,
                            }
                            lyr = self._upsert_labels_layer(
                                arr,
                                layer_name=lname,
                                scale_val=scale_val,
                                translate=(0.0, 0.0),
                                visible=False,
                                metadata=meta,
                                opacity=opac,
                            )
                            self.state.sample_layers_map.setdefault(sample_name, []).append(lyr)
                            if lw is not None and hasattr(lw, "add_segmentation_row"):
                                lw.add_segmentation_row(lyr, lname, "#888888")
                                if isinstance(getattr(self, "added_legend_entries", None), set):
                                    self.added_legend_entries.add(lname)

            self._sync_segmentation_sources()
            if hasattr(self, "_sync_sample_scope_bars"):
                self._sync_sample_scope_bars()
            if hasattr(self, "_sync_downstream_panels"):
                self._sync_downstream_panels()

            dp = self.disagreement_panel
            if hasattr(dp, "set_final_mask_status"):
                cur_states = getattr(getattr(self, "review_svc", None), "_curated_states", {})
                self.state.curated_mask_state = cur_states.get(sample_name)
                self.state._curated_sample_name = sample_name
                if sample_name in cur_states:
                    curated = cur_states[sample_name]
                    n_cells = (
                        int(np.sum(np.unique(curated.nuclear) > 0))
                        if curated.nuclear.size > 0
                        else 0
                    )
                    dp.set_final_mask_status(
                        f"Final Mask: {FINAL_CURATED_MASK_NAME} "
                        f"({n_cells:,} cells | base={curated.base_method} | "
                        f"{curated.curated_regions_count} region(s) curated)",
                        active=True,
                    )
                elif FINAL_CURATED_MASK_NAME in sample_seg:
                    nuc_c = sample_seg[FINAL_CURATED_MASK_NAME].get("nuclear")
                    n_cells = int(np.sum(np.unique(nuc_c) > 0)) if nuc_c is not None else 0
                    dp.set_final_mask_status(
                        f"Final Mask: {FINAL_CURATED_MASK_NAME} ({n_cells:,} cells)",
                        active=True,
                    )
                else:
                    dp.set_final_mask_status("Final Mask: None", active=False)

            sp = getattr(self, "segmentation_panel", None)
            if sp is not None and sp.popup_dialog is not None and sp.popup_dialog.isVisible():
                sp.popup_dialog.refresh_data()
        finally:
            self._syncing_sample_switch = False

    def _on_active_segmentation_method_changed(self, method: str) -> None:
        method = str(method).strip()
        if not method:
            _update_feature_panel_cytoplasm_awareness(self)
            return
        if method not in self.state.segmentation_results:
            _update_feature_panel_cytoplasm_awareness(self, method)
            return
        if hasattr(self, "review_svc") and hasattr(self.review_svc, "set_active_mask_layers"):
            nuc, cyto = self.review_svc.set_active_mask_layers(method)
        else:
            nuc, cyto = self.state.set_active_segmentation_method(method)

        ViewerController._sync_masks_map_for_method(self, method, nuc)

        methods = [
            m
            for m, r in self.state.segmentation_results.items()
            if any(arr is not None for arr in _unpack_mask_entry(r))
        ]
        if hasattr(self, "feature_panel") and self.feature_panel is not None:
            self.feature_panel.update_mask_sources(methods, active=method)
        _update_feature_panel_cytoplasm_awareness(self, method)
        if hasattr(self, "disagreement_panel") and self.disagreement_panel is not None:
            if self.disagreement_panel.get_active_method() != method:
                self.disagreement_panel.update_available_methods(methods, active_method=method)

    def _on_overlay_color_or_palette_changed(self, *_args: Any) -> None:
        if hasattr(self, "review_svc") and self.review_svc is not None:
            self.review_svc.render_disagreement_overlays()
        sp = getattr(self, "segmentation_panel", None)
        if sp is not None and sp.popup_dialog is not None and sp.popup_dialog.isVisible():
            sp.popup_dialog.refresh_data()

    def _on_selected_qc_methods_changed(self, selected_methods: list) -> None:
        if not hasattr(self, "review_svc") or self.review_svc is None:
            return
        if (
            getattr(self.state, "disagreement_report", None) is not None
            and len(selected_methods) >= 1
        ):
            self.review_svc.update_disagreement_overlay(self.disagreement_panel.get_threshold())
        else:
            self.review_svc.render_disagreement_overlays()
        sp = getattr(self, "segmentation_panel", None)
        if sp is not None and sp.popup_dialog is not None and sp.popup_dialog.isVisible():
            sp.popup_dialog.refresh_data()

    def _compute_disagreement(self) -> None:
        rsvc = getattr(self, "review_svc", None)
        if rsvc is not None and isinstance(
            getattr(rsvc, "_dismissed_qc_methods", None), set
        ):
            rsvc._dismissed_qc_methods.clear()
        dp = self.disagreement_panel
        compare_mode = dp.combo_compare.currentText()
        ref_method = dp.get_reference_method() or None
        iou_threshold = dp.get_threshold()
        selected_methods: Optional[List[str]] = None
        if hasattr(dp, "get_selected_methods") and getattr(dp, "_methods", []):
            selected_methods = dp.get_selected_methods()
            if not selected_methods:
                QMessageBox.warning(
                    self.control_widget,
                    "No Methods Selected",
                    "Check at least one segmentation method in Method Comparison & Color Key.",
                )
                return

        seg_results: dict = {}
        for m, res in self.state.segmentation_results.items():
            if m == FINAL_CURATED_MASK_NAME and (
                selected_methods is None or m not in selected_methods
            ):
                continue
            if selected_methods is not None and m not in selected_methods:
                continue
            r_nuc, r_cyto = _unpack_mask_entry(res)
            if compare_mode == "Nuclear Masks":
                if r_nuc is not None:
                    seg_results[m] = {"nuclear": r_nuc, "cytoplasm": None}
            elif compare_mode == "Cytoplasm Masks":
                if r_cyto is not None:
                    seg_results[m] = {"nuclear": None, "cytoplasm": r_cyto}
            else:
                if r_nuc is not None or r_cyto is not None:
                    seg_results[m] = {"nuclear": r_nuc, "cytoplasm": r_cyto}

        if not seg_results:
            QMessageBox.warning(
                self.control_widget,
                "No Masks",
                "Run segmentation before computing model disagreements.",
            )
            return

        if ref_method not in seg_results:
            ref_method = None

        iris_log(
            "IRIS-Viewer",
            "Disagreement QC",
            f"Comparing {len(seg_results)} method(s) ({compare_mode}, IoU>={iou_threshold:.2f})...",
        )
        task_seq = getattr(self, "_disagreement_task_seq", 0) + 1
        self._disagreement_task_seq = task_seq
        if hasattr(dp, "_cancel_requested"):
            dp._cancel_requested = False
        dp.set_computing_state(True)

        @thread_worker
        def _run():
            return compute_model_disagreement(
                seg_results,
                compare_mode=compare_mode,
                reference_method=ref_method,
                iou_threshold=iou_threshold,
                selected_methods=selected_methods,
            )

        worker = _run()
        self._disagreement_worker = worker
        worker.returned.connect(
            lambda rep, seq=task_seq: self._on_disagreement_complete(
                rep, task_seq=seq
            )
        )
        self.track_worker(
            worker,
            on_error=lambda exc, seq=task_seq: self._on_disagreement_error(
                exc, task_seq=seq
            ),
            error_title="Disagreement Error",
            error_prefix="Failed to compute model disagreements",
        )
        worker.start()

    def _cancel_disagreement_compute(self) -> None:
        """Cancel an in-flight model disagreement worker and reset panel state."""
        self._disagreement_task_seq = getattr(self, "_disagreement_task_seq", 0) + 1
        worker = getattr(self, "_disagreement_worker", None)
        self._disagreement_worker = None
        if worker is not None and callable(getattr(worker, "quit", None)):
            try:
                worker.quit()
            except Exception:
                pass
        if hasattr(self, "disagreement_panel") and self.disagreement_panel is not None:
            self.disagreement_panel.set_computing_state(False)
        iris_log("IRIS-Viewer", "Disagreement QC", "Disagreement computation cancelled.")

    def _on_disagreement_error(
        self, exc: Exception, *, task_seq: Optional[int] = None
    ) -> None:
        if task_seq is not None and task_seq != getattr(
            self, "_disagreement_task_seq", task_seq
        ):
            return
        self._disagreement_worker = None
        self.disagreement_panel.set_computing_state(False)
        log_error("IRIS-Viewer", "Disagreement QC", f"Failed to compute disagreements: {exc}")
        QMessageBox.critical(
            self.control_widget,
            "Disagreement Error",
            f"Failed to compute model disagreements:\n{exc}",
        )

    def _on_disagreement_complete(
        self, report: Any, *, task_seq: Optional[int] = None
    ) -> None:
        if task_seq is not None and task_seq != getattr(
            self, "_disagreement_task_seq", task_seq
        ):
            return
        if bool(getattr(self.disagreement_panel, "cancel_requested", False)):
            self.disagreement_panel.set_computing_state(False)
            return
        self._disagreement_worker = None
        self.disagreement_panel.set_computing_state(False)
        self.state.disagreement_report = report
        self.state.disagreement_heatmap = report.disagreement_heatmap

        if not self.state.active_segmentation_method and report.reference_method:
            self._on_active_segmentation_method_changed(report.reference_method)

        self.review_svc.render_disagreement_overlays(report)

        iris_log(
            "IRIS-Viewer",
            "Disagreement QC",
            f"Complete: {report.agreed_cells}/{report.total_ref_cells} agreed, "
            f"{report.flagged_regions} flagged, mean IoU={report.mean_iou:.3f}.",
        )

        self.segmentation_panel.lbl_disagreement_status.setText(
            f"Disagreements: {report.flagged_regions:,} region(s) | "
            f"Mean IoU: {report.mean_iou:.3f} ({len(report.methods)} model(s))"
        )
        self.segmentation_panel.lbl_studio_summary.setText(
            f"Pipelines: Ready | Disagreements: {report.flagged_regions:,} flagged | "
            "Features: Idle"
        )
        if (
            self.segmentation_panel.popup_dialog is not None
            and self.segmentation_panel.popup_dialog.isVisible()
        ):
            self.segmentation_panel.popup_dialog.refresh_data()

    # Feature Extraction

    def _run_feature_extraction(
        self, selected_morphology: list, selected_intensity: list
    ) -> None:
        fp = self.feature_panel
        scope_mode = SCOPE_ACTIVE
        target_samples: List[str] = []
        if hasattr(fp, "sample_scope_bar"):
            all_samples, active_samples = ViewerController._sync_sample_scope_bars(self)
            scope_mode = fp.sample_scope_bar.get_scope_mode()
            target_samples = fp.get_target_samples(all_samples, active_samples)

        active_method = fp.get_selected_mask_source() or self.state.active_segmentation_method
        compartments = fp.get_selected_compartments()
        scale_val = float(self.control_widget.spin_scale.value())
        scale_calibrated = bool(getattr(self.state, "scale_calibrated", False))
        extract_ring_kwargs = build_extract_ring_kwargs(
            fp, scale_calibrated, extract_cell_features
        )
        markers = list(self.state.markers)
        region_id_to_name: Dict[int, str] = {
            int(s.class_id): str(s.name)
            for s in coerce_region_classes(getattr(self.state, "region_classes", None))
        }

        is_single_active = (
            scope_mode == SCOPE_ACTIVE
            and not self.state.multi_sample_images
            and not getattr(self.state, "mosaic_core_slots", None)
        )

        if is_single_active:
            nuc_mask, cyto_mask = self.state.get_active_masks()
            sample_tag = self.state.current_sample_name or "Sample"
            img_dir_single = getattr(self.state, "image_dir", None)
            if img_dir_single is None and sample_tag in getattr(self.state, "file_map", {}):
                img_dir_single = Path(self.state.file_map[sample_tag]).parent
            mask_root_single = getattr(self.state, "saved_masks_dir", None)
            if active_method and active_method in self.state.segmentation_results:
                nuc_mask, cyto_mask = _unpack_mask_entry(
                    self.state.segmentation_results[active_method]
                )
            elif active_method and sample_tag in getattr(self.state, "saved_mask_index", {}):
                sn_saved = self.state.saved_mask_index.get(sample_tag, {})
                if active_method in sn_saved:
                    loaded_dict = load_saved_sample_masks(
                        img_dir_single,
                        sample_tag,
                        mask_root=mask_root_single,
                        pipeline_names=[active_method],
                        discovered_entries=sn_saved if isinstance(sn_saved, dict) else None,
                    )
                    if active_method in loaded_dict:
                        nuc_mask = loaded_dict[active_method].get("nuclear")
                        cyto_mask = loaded_dict[active_method].get("cytoplasm")
                    else:
                        loaded_single = load_saved_pipeline_mask(Path(sn_saved[active_method]))
                        nuc_mask = loaded_single.get("nuclear")
                        cyto_mask = loaded_single.get("cytoplasm")
            has_nuc = _has_positive_labels(nuc_mask)
            has_cyto = _has_positive_labels(cyto_mask)
            if not has_nuc and not has_cyto:
                QMessageBox.warning(
                    self.control_widget,
                    "No Mask",
                    "Run segmentation or load a mask first.",
                )
                return
            if self.state.raw_image is None:
                QMessageBox.warning(self.control_widget, "No Image", "Load an image first.")
                return

            primary_mask = nuc_mask if has_nuc else cyto_mask
            cyto_arg = cyto_mask if (has_nuc and has_cyto) else None
            raw_img = self.state.raw_image
            ann_mask_single = getattr(self.state, "annotated_region_masks", {}).get(sample_tag)

            task_seq = getattr(self, "_feature_task_seq", 0) + 1
            self._feature_task_seq = task_seq
            if hasattr(self.feature_panel, "_cancel_requested"):
                self.feature_panel._cancel_requested = False
            self.feature_panel.set_extracting_state(True)
            iris_log(
                "IRIS-Viewer",
                "Features",
                f"Extracting features for '{sample_tag}'...",
            )

            @thread_worker
            def _extract_single():
                ann_mask_arg = ann_mask_single
                local_id_map = dict(region_id_to_name)
                if ann_mask_arg is None and (
                    img_dir_single is not None or mask_root_single is not None
                ):
                    try:
                        loaded_ann, loaded_cls = load_annotated_regions_mask_for_sample(
                            img_dir_single, sample_tag, mask_root=mask_root_single
                        )
                        if loaded_ann is not None:
                            ann_mask_arg = loaded_ann
                        if loaded_cls:
                            for s in coerce_region_classes(loaded_cls):
                                local_id_map.setdefault(int(s.class_id), str(s.name))
                    except Exception:
                        pass
                df = extract_cell_features(
                    mask=primary_mask,
                    raw_image=raw_img,
                    markers=markers,
                    scale_factor=scale_val,
                    selected_morphology=selected_morphology,
                    selected_intensity=selected_intensity,
                    cytoplasm_mask=cyto_arg,
                    compartments=compartments,
                    calibrated=scale_calibrated,
                    annotated_region_mask=ann_mask_arg,
                    region_id_to_name=local_id_map,
                    **extract_ring_kwargs,
                )
                if df is not None and not df.empty and "Image" not in df.columns:
                    df["Image"] = sample_tag
                return df

            worker = _extract_single()
            self._feature_worker = worker
            worker.returned.connect(
                lambda df, seq=task_seq: self._on_features_extracted(
                    df, task_seq=seq
                )
            )
            self.track_worker(
                worker,
                on_error=lambda exc, seq=task_seq: self._on_features_extraction_error(
                    exc, task_seq=seq
                ),
                error_title="Feature Extraction Error",
                error_prefix="Failed to extract features",
            )
            worker.start()
            return

        # Multi-sample canvas or Folder Scope (Selected Samples / All Samples)
        if scope_mode == SCOPE_ACTIVE:
            target_samples = list(
                self.state.multi_sample_images.keys()
                or getattr(self.state, "mosaic_core_slots", {}).keys()
            )

        if not target_samples:
            QMessageBox.warning(
                self.control_widget,
                "No Samples Selected",
                "Select at least one sample in Feature Scope before extracting.",
            )
            return

        curated_base_method: Optional[str] = None
        if active_method == FINAL_CURATED_MASK_NAME:
            cur_states_map = (
                getattr(getattr(self, "review_svc", None), "_curated_states", None) or {}
            )
            cur_obj = getattr(self.state, "curated_mask_state", None)
            if cur_obj is not None and getattr(cur_obj, "base_method", None):
                curated_base_method = str(cur_obj.base_method)
            if not curated_base_method and isinstance(cur_states_map, dict):
                for cs in cur_states_map.values():
                    bm = getattr(cs, "base_method", None)
                    if bm:
                        curated_base_method = str(bm)
                        break

        jobs: List[Tuple[str, Any, Any, Any]] = []
        any_image = False
        for sn in target_samples:
            img_src: Any = self.state.multi_sample_images.get(sn)
            if img_src is None and sn == self.state.current_sample_name:
                img_src = self.state.raw_image
            if img_src is None:
                img_src = self.state.file_map.get(sn)
            if img_src is None:
                continue
            any_image = True

            nuc_src: Any = None
            cyto_src: Any = None
            b_entry = self.state.batch_results.get(sn)
            sn_saved = getattr(self.state, "saved_mask_index", {}).get(sn)
            if not sn_saved:
                base_dir = (
                    getattr(self.state, "image_dir", None)
                    or (
                        Path(self.state.file_map[sn]).parent
                        if sn in self.state.file_map
                        else None
                    )
                )
                if base_dir is not None:
                    m_root = getattr(
                        self.state, "saved_masks_dir", None
                    ) or get_default_mask_root(Path(base_dir))
                    if Path(m_root).is_dir():
                        disc_sn = discover_saved_masks_in_directory(
                            Path(base_dir),
                            mask_root=Path(m_root),
                            sample_names=[sn],
                        ).get(sn, {})
                        if disc_sn:
                            self.state.saved_mask_index[sn] = dict(disc_sn)
                            sn_saved = disc_sn

            img_dir_for_sn = (
                getattr(self.state, "image_dir", None)
                or (
                    Path(self.state.file_map[sn]).parent
                    if sn in self.state.file_map
                    else None
                )
            )

            def _resolve_exact_method(method_name: Optional[str]) -> Tuple[Any, Any]:
                if not method_name:
                    return None, None
                if (
                    isinstance(b_entry, dict)
                    and method_name in b_entry
                    and _is_mask_pipeline_entry(b_entry[method_name])
                ):
                    b_pipe = b_entry[method_name]
                    n_val, c_val = _unpack_mask_entry(b_pipe)
                    if (
                        n_val is None
                        and c_val is None
                        and isinstance(b_pipe, dict)
                        and b_pipe.get("saved_path")
                    ):
                        return (
                            (
                                "__saved_pipeline__",
                                Path(b_pipe["saved_path"]),
                                method_name,
                                img_dir_for_sn,
                                getattr(self.state, "saved_masks_dir", None),
                            ),
                            None,
                        )
                    if n_val is not None or c_val is not None:
                        return n_val, c_val
                if (
                    sn == self.state.current_sample_name
                    and method_name in self.state.segmentation_results
                ):
                    n_val, c_val = _unpack_mask_entry(
                        self.state.segmentation_results[method_name]
                    )
                    if n_val is not None or c_val is not None:
                        return n_val, c_val
                if isinstance(sn_saved, dict) and method_name in sn_saved:
                    return (
                        (
                            "__saved_pipeline__",
                            Path(sn_saved[method_name]),
                            method_name,
                            img_dir_for_sn,
                            getattr(self.state, "saved_masks_dir", None),
                        ),
                        None,
                    )
                return None, None

            # Pass 1: exact active_method across batch_results, segmentation_results, and saved_mask_index
            if active_method:
                nuc_src, cyto_src = _resolve_exact_method(active_method)

            # Pass 2: uncurated sample fallback when active_method == FINAL_CURATED_MASK_NAME (never creating Final Curated Mask)
            if (
                nuc_src is None
                and cyto_src is None
                and active_method == FINAL_CURATED_MASK_NAME
            ):
                if curated_base_method:
                    nuc_src, cyto_src = _resolve_exact_method(curated_base_method)
                if nuc_src is None and cyto_src is None and isinstance(b_entry, dict):
                    fb_b = next(
                        (
                            k
                            for k, v in b_entry.items()
                            if k != FINAL_CURATED_MASK_NAME and _is_mask_pipeline_entry(v)
                        ),
                        None,
                    )
                    if fb_b:
                        nuc_src, cyto_src = _resolve_exact_method(fb_b)
                if (
                    nuc_src is None
                    and cyto_src is None
                    and sn == self.state.current_sample_name
                ):
                    fb_s = next(
                        (
                            k
                            for k in self.state.segmentation_results.keys()
                            if k != FINAL_CURATED_MASK_NAME
                        ),
                        None,
                    )
                    if fb_s:
                        nuc_src, cyto_src = _resolve_exact_method(fb_s)
                if (
                    nuc_src is None
                    and cyto_src is None
                    and isinstance(sn_saved, dict)
                    and sn_saved
                ):
                    fb_d = next(
                        (k for k in sn_saved.keys() if k != FINAL_CURATED_MASK_NAME),
                        next(iter(sn_saved)),
                    )
                    if fb_d:
                        nuc_src, cyto_src = _resolve_exact_method(fb_d)

            # Pass 3: masks_map, first saved pipeline (when no active_method), or companion mask sidecar
            if nuc_src is None and cyto_src is None and sn in self.state.masks_map:
                m_entry = self.state.masks_map[sn]
                if isinstance(m_entry, dict):
                    nuc_src = m_entry.get("nuclear")
                    cyto_src = m_entry.get("cytoplasm")
                else:
                    nuc_src = m_entry
                    if sn == self.state.current_sample_name:
                        cyto_src = self.state.cytoplasm_mask
            if (
                nuc_src is None
                and cyto_src is None
                and not active_method
                and isinstance(sn_saved, dict)
                and sn_saved
            ):
                nuc_src, cyto_src = _resolve_exact_method(next(iter(sn_saved)))
            # (e) companion <sn>_mask.tiff / <sn>_segmentation_mask.tiff (including workspace sidecar)
            if nuc_src is None and cyto_src is None and sn in self.state.file_map:
                img_p = Path(self.state.file_map[sn])
                for cand_name in (
                    f"{sn}_mask.tiff",
                    f"{sn}_mask.tif",
                    f"{sn}_segmentation_mask.tiff",
                    f"{sn}_segmentation_mask.tif",
                ):
                    cand_p = img_p.with_name(cand_name)
                    if cand_p.exists():
                        nuc_src = cand_p
                        break
                    ws_cand = resolve_sidecar_read_path(img_p.parent, cand_name)
                    if ws_cand is not None and ws_cand.exists():
                        nuc_src = ws_cand
                        break

            if nuc_src is not None or cyto_src is not None:
                jobs.append((sn, img_src, nuc_src, cyto_src))

        if not any_image:
            QMessageBox.warning(self.control_widget, "No Image", "Load an image first.")
            return
        if not jobs:
            QMessageBox.warning(
                self.control_widget,
                "No Mask",
                "Run segmentation or load masks for the target samples first.",
            )
            return

        task_seq = getattr(self, "_feature_task_seq", 0) + 1
        self._feature_task_seq = task_seq
        if hasattr(self.feature_panel, "_cancel_requested"):
            self.feature_panel._cancel_requested = False
        self.feature_panel.set_extracting_state(True)
        iris_log(
            "IRIS-Viewer",
            "Features",
            f"Extracting features across {len(jobs)} sample(s) (scope='{scope_mode}')...",
        )
        ann_masks_snap = dict(getattr(self.state, "annotated_region_masks", {}) or {})
        image_dir_snap = getattr(self.state, "image_dir", None)
        saved_masks_dir_snap = getattr(self.state, "saved_masks_dir", None)
        saved_mask_index_snap = dict(getattr(self.state, "saved_mask_index", {}) or {})
        file_map_snap = dict(getattr(self.state, "file_map", {}) or {})

        @thread_worker
        def _extract_multi():
            def _extract_one(job):
                if getattr(self, "_feature_task_seq", 0) != task_seq or bool(
                    getattr(fp, "cancel_requested", False)
                ):
                    return None
                sn, img_src, nuc_src, cyto_src = job
                raw_arr = None
                nuc_arr = None
                cyto_arr = None
                try:
                    if isinstance(img_src, (Path, str)):
                        raw_arr, _ = load_multichannel_tiff(Path(img_src))
                        raw_arr = self.state.slice_selected_channels(sn, raw_arr)
                    else:
                        raw_arr = img_src

                    if (
                        isinstance(nuc_src, tuple)
                        and nuc_src
                        and nuc_src[0] == "__saved_pipeline__"
                    ):
                        _, mask_p, pipe_name, img_dir_val, m_root_val = nuc_src
                        sn_entries = saved_mask_index_snap.get(sn)
                        loaded_dict = load_saved_sample_masks(
                            img_dir_val,
                            sn,
                            mask_root=m_root_val,
                            pipeline_names=[pipe_name],
                            discovered_entries=(
                                sn_entries if isinstance(sn_entries, dict) else None
                            ),
                        )
                        if pipe_name in loaded_dict:
                            nuc_arr = loaded_dict[pipe_name].get("nuclear")
                            cyto_arr = loaded_dict[pipe_name].get("cytoplasm")
                        else:
                            loaded_single = load_saved_pipeline_mask(Path(mask_p))
                            nuc_arr = loaded_single.get("nuclear")
                            cyto_arr = loaded_single.get("cytoplasm")
                    elif isinstance(nuc_src, Path):
                        loaded = load_existing_mask(nuc_src)
                        if loaded is None:
                            return None
                        if loaded.ndim == 3:
                            nuc_arr = loaded[0]
                            cyto_arr = loaded[1] if loaded.shape[0] > 1 else None
                        else:
                            nuc_arr = loaded
                            cyto_arr = None
                    else:
                        nuc_arr = nuc_src
                        cyto_arr = cyto_src

                    has_nuc = _has_positive_labels(nuc_arr)
                    has_cyto = _has_positive_labels(cyto_arr)
                    primary = nuc_arr if has_nuc else cyto_arr
                    cyto_arg = cyto_arr if (has_nuc and has_cyto) else None
                    if not _has_positive_labels(primary):
                        return None

                    sn_ann_mask = ann_masks_snap.get(sn)
                    sn_id_to_name = dict(region_id_to_name)
                    if sn_ann_mask is None:
                        sn_img_dir = image_dir_snap or (
                            Path(file_map_snap[sn]).parent if sn in file_map_snap else None
                        )
                        if sn_img_dir is not None or saved_masks_dir_snap is not None:
                            try:
                                loaded_ann, loaded_cls = load_annotated_regions_mask_for_sample(
                                    sn_img_dir, sn, mask_root=saved_masks_dir_snap
                                )
                                if (
                                    loaded_ann is None
                                    and saved_masks_dir_snap is None
                                    and sn in file_map_snap
                                    and sn_img_dir != Path(file_map_snap[sn]).parent
                                ):
                                    fb_dir = Path(file_map_snap[sn]).parent
                                    loaded_ann, loaded_cls = load_annotated_regions_mask_for_sample(
                                        fb_dir, sn, mask_root=get_default_mask_root(fb_dir)
                                    )
                                if loaded_ann is not None:
                                    sn_ann_mask = loaded_ann
                                if loaded_cls:
                                    for s in coerce_region_classes(loaded_cls):
                                        sn_id_to_name.setdefault(int(s.class_id), str(s.name))
                            except Exception:
                                pass

                    sub_df = extract_cell_features(
                        mask=primary,
                        raw_image=raw_arr,
                        markers=markers,
                        scale_factor=scale_val,
                        selected_morphology=selected_morphology,
                        selected_intensity=selected_intensity,
                        cytoplasm_mask=cyto_arg,
                        compartments=compartments,
                        calibrated=scale_calibrated,
                        annotated_region_mask=sn_ann_mask,
                        region_id_to_name=sn_id_to_name,
                        **extract_ring_kwargs,
                    )
                    if sub_df is not None and not sub_df.empty:
                        sub_df["Image"] = sn
                        iris_log(
                            "IRIS-Viewer",
                            "Features",
                            f"Extracted {len(sub_df):,} cells from '{sn}'.",
                        )
                        return sub_df
                    return None
                finally:
                    raw_arr = None
                    nuc_arr = None
                    cyto_arr = None

            max_workers = min(4, max(1, len(jobs)))
            if max_workers <= 1:
                raw_dfs = [_extract_one(jobs[0])] if jobs else []
            else:
                with ThreadPoolExecutor(max_workers=max_workers) as pool:
                    raw_dfs = list(pool.map(_extract_one, jobs))

            dfs = [d for d in raw_dfs if d is not None and not d.empty]
            if not dfs:
                return pd.DataFrame()
            combined = pd.concat(dfs, ignore_index=True)
            if getattr(dfs[0], "attrs", None):
                combined.attrs.update(dfs[0].attrs)
            return combined

        worker = _extract_multi()
        self._feature_worker = worker
        worker.returned.connect(
            lambda df, seq=task_seq: self._on_features_extracted(df, task_seq=seq)
        )
        self.track_worker(
            worker,
            on_error=lambda exc, seq=task_seq: self._on_features_extraction_error(
                exc, task_seq=seq
            ),
            error_title="Feature Extraction Error",
            error_prefix="Failed to extract features",
        )
        worker.start()

    def _cancel_feature_extraction(self) -> None:
        """Cancel an in-flight feature extraction worker and reset panel state."""
        self._feature_task_seq = getattr(self, "_feature_task_seq", 0) + 1
        worker = getattr(self, "_feature_worker", None)
        self._feature_worker = None
        if worker is not None and callable(getattr(worker, "quit", None)):
            try:
                worker.quit()
            except Exception:
                pass
        if hasattr(self, "feature_panel") and self.feature_panel is not None:
            self.feature_panel.set_extracting_state(False)
        iris_log("IRIS-Viewer", "Features", "Feature extraction cancelled.")

    def _on_features_extraction_error(
        self, exc: Exception, *, task_seq: Optional[int] = None
    ) -> None:
        if task_seq is not None and task_seq != getattr(
            self, "_feature_task_seq", task_seq
        ):
            return
        self._feature_worker = None
        self.feature_panel.set_extracting_state(False)
        log_error("IRIS-Viewer", "Features", f"Feature extraction failed: {exc}")
        QMessageBox.critical(
            self.control_widget,
            "Feature Extraction Error",
            f"Failed to extract features:\n{exc}",
        )

    def _on_features_extracted(
        self, df, *, task_seq: Optional[int] = None
    ) -> None:
        if task_seq is not None and task_seq != getattr(
            self, "_feature_task_seq", task_seq
        ):
            return
        if bool(getattr(self.feature_panel, "cancel_requested", False)):
            self.feature_panel.set_extracting_state(False)
            return
        self._feature_worker = None
        self.state.features_df = df
        self.state.drop_stale_master_table(df)
        if getattr(self.state, "master_df", None) is None:
            if hasattr(self.state, "verified_celltype_source_col"):
                self.state.verified_celltype_source_col = None
            if hasattr(self.state, "_replaced_phenotype_cols") and isinstance(
                self.state._replaced_phenotype_cols, set
            ):
                self.state._replaced_phenotype_cols.clear()
            ann_svc = getattr(self, "annotation_svc", None)
            if (
                ann_svc is not None
                and df is not None
                and not df.empty
                and hasattr(ann_svc, "_populate_celltype_combos")
            ):
                ann_svc._populate_celltype_combos(df)
        if hasattr(self.state, "features_adata"):
            self.state.features_adata = None
        if hasattr(self.state, "sync_features_anndata"):
            self.state.sync_features_anndata()
        self.feature_panel.set_extracting_state(False)
        self.feature_panel.populate_preview(df)
        self._sync_downstream_panels(df=df)
        if df is not None and not df.empty:
            n_samples = int(df["Image"].nunique()) if "Image" in df.columns else 1
            iris_log(
                "IRIS-Viewer",
                "Features",
                f"Complete: {len(df):,} cells x {len(df.columns)} features "
                f"across {n_samples} sample(s).",
            )
            self.segmentation_panel.lbl_studio_summary.setText(
                f"Pipelines: Ready | Disagreements: Ready | Features: {len(df):,} cells"
            )

    # Exports

    def _export_mask(self, fmt: str = "") -> None:
        nuc_mask, cyto_mask = self.state.get_active_masks()
        has_nuc = _has_positive_labels(nuc_mask)
        has_cyto = _has_positive_labels(cyto_mask)
        if not has_nuc and not has_cyto:
            QMessageBox.warning(
                self.control_widget,
                "No Mask",
                "Run segmentation or load a mask before exporting.",
            )
            return

        primary_mask = nuc_mask if has_nuc else cyto_mask
        cyto_arg = cyto_mask if (has_nuc and has_cyto) else None
        sample = self.state.current_sample_name or "sample"
        ext = fmt if fmt.startswith(".") else f".{fmt}" if fmt else ".tiff"
        default_name = f"{sample}_mask{ext}"

        filters = (
            "TIFF Image (*.tiff *.tif);;OME-TIFF Image (*.ome.tif *.ome.tiff);;"
            "PNG Image (*.png);;NumPy Array (*.npy);;NumPy Compressed (*.npz);;All Files (*)"
        )
        filepath, _selected_filter = QFileDialog.getSaveFileName(
            self.control_widget,
            "Export Segmentation Mask",
            default_name,
            filters,
        )
        if filepath:
            try:
                export_segmentation_mask(Path(filepath), primary_mask, cyto_arg)
                iris_log("IRIS-Viewer", "Export", f"Saved mask to {Path(filepath).name}.")
                QMessageBox.information(
                    self.control_widget,
                    "Export Complete",
                    f"Segmentation mask saved:\n{Path(filepath).name}",
                )
            except Exception as e:
                QMessageBox.critical(
                    self.control_widget, "Export Error", f"Failed to save mask: {e}"
                )

    @staticmethod
    def _write_h5ad_export(
        out_path: Path,
        df_export: pd.DataFrame,
        base_adata: Any = None,
    ) -> None:
        """Write *df_export* (preserving *base_adata* matrices/uns) to ``.h5ad``."""
        try:
            from iris_common.anndata_io import (
                dataframe_to_anndata,
                sync_dataframe_to_anndata,
                write_spatial_anndata,
            )

            ad_out = (
                sync_dataframe_to_anndata(base_adata, df_export)
                if base_adata is not None
                else dataframe_to_anndata(df_export)
            )
            write_spatial_anndata(ad_out, out_path)
        except ImportError:
            from iris_viewer.io.data_adapter import IrisDataAdapter

            ad_out = IrisDataAdapter(df_export).to_anndata()
            ad_out.write_h5ad(str(out_path))

    def _export_features(self, fmt: str = "") -> None:
        if self.state.features_df is None or self.state.features_df.empty:
            QMessageBox.warning(self.control_widget, "No Features", "Extract features first.")
            return
        sample = self.state.current_sample_name or "sample"
        ext = fmt if fmt.startswith(".") else f".{fmt}" if fmt else ".csv"
        default_name = f"{sample}_features{ext}"

        filters = (
            "CSV (*.csv);;Excel Workbook (*.xlsx);;Apache Parquet (*.parquet);;"
            "Tab-Separated Values (*.tsv);;JSON (*.json);;AnnData (*.h5ad);;All Files (*)"
        )
        filepath, selected_filter = QFileDialog.getSaveFileName(
            self.control_widget,
            "Export Features",
            default_name,
            filters,
        )
        if filepath:
            try:
                out_path = Path(filepath)
                if not out_path.suffix and "h5ad" in str(selected_filter or "").lower():
                    out_path = out_path.with_suffix(".h5ad")
                if out_path.suffix.lower() == ".h5ad":
                    adata = (
                        self.state.sync_features_anndata()
                        if hasattr(self.state, "sync_features_anndata")
                        else getattr(self.state, "features_adata", None)
                    )
                    df_export = self.state.features_df.copy()
                    if "Image" not in df_export.columns and sample:
                        df_export.insert(0, "Image", sample)
                    self._write_h5ad_export(out_path, df_export, base_adata=adata)
                else:
                    export_features_csv(out_path, self.state.features_df, sample)
                iris_log("IRIS-Viewer", "Export", f"Saved features to {out_path.name}.")
                QMessageBox.information(
                    self.control_widget,
                    "Export Complete",
                    f"Features saved:\n{out_path.name}",
                )
            except Exception as e:
                QMessageBox.critical(
                    self.control_widget, "Export Error", f"Failed to save features: {e}"
                )

    def _export_confidence(self, fmt: str = "") -> None:
        heatmap = self.state.disagreement_heatmap
        if heatmap is None and self.state.disagreement_report is not None:
            heatmap = getattr(self.state.disagreement_report, "disagreement_heatmap", None)
        if heatmap is None:
            QMessageBox.warning(
                self.control_widget,
                "No Disagreement Map",
                "Compute multi-model disagreements first before exporting the disagreement map.",
            )
            return
        sample = self.state.current_sample_name or "sample"
        ext = fmt if fmt.startswith(".") else f".{fmt}" if fmt else ".tiff"
        default_name = f"{sample}_disagreement{ext}"

        filters = (
            "TIFF Image (*.tiff *.tif);;PNG Heatmap (*.png);;"
            "NumPy Array (*.npy);;NumPy Compressed (*.npz);;All Files (*)"
        )
        filepath, _selected_filter = QFileDialog.getSaveFileName(
            self.control_widget,
            "Export Disagreement Map",
            default_name,
            filters,
        )
        if filepath:
            try:
                export_disagreement_map(Path(filepath), heatmap)
                iris_log(
                    "IRIS-Viewer",
                    "Export",
                    f"Saved disagreement map to {Path(filepath).name}.",
                )
                QMessageBox.information(
                    self.control_widget,
                    "Export Complete",
                    f"Disagreement heatmap saved:\n{Path(filepath).name}",
                )
            except Exception as e:
                QMessageBox.critical(
                    self.control_widget,
                    "Export Error",
                    f"Failed to save disagreement map: {e}",
                )

    def _export_updated_phenotypes(self, fmt: str = "") -> None:
        source_df = getattr(self.state, "master_df", None)
        using_features_fallback = False
        if source_df is None:
            source_df = getattr(self.state, "features_df", None)
            using_features_fallback = True
        if source_df is None or source_df.empty:
            QMessageBox.warning(
                self.control_widget, "No Annotation Data", "Load annotation data first."
            )
            return

        ext = fmt if fmt.startswith(".") else f".{fmt}" if fmt else ".csv"
        default_name = f"updated_phenotypes{ext}"
        filters = (
            "CSV (*.csv);;Excel Workbook (*.xlsx);;Apache Parquet (*.parquet);;"
            "Tab-Separated Values (*.tsv);;JSON (*.json);;AnnData (*.h5ad);;All Files (*)"
        )
        filepath, selected_filter = QFileDialog.getSaveFileName(
            self.control_widget,
            "Export Updated Phenotypes",
            default_name,
            filters,
        )
        if filepath:
            ref_col = self._resolve_active_phenotype_col()
            df_export = source_df.copy()

            if "Verified_CellType" in df_export.columns:
                src_col = getattr(self.state, "verified_celltype_source_col", None)
                replaced_cols = getattr(self.state, "_replaced_phenotype_cols", set()) or set()
                is_derived_override = (
                    src_col is None
                    and ref_col in ("HITL_Ensemble_CellType", "Cluster", "Manual_Gate")
                    and ref_col in df_export.columns
                    and any(
                        base_c in df_export.columns
                        for base_c in ("cell_type", "CellType", "GROUP", "Phenotype", "Label")
                    )
                )
                can_copy_verified = (
                    src_col in (None, ref_col)
                    and ref_col not in replaced_cols
                    and not is_derived_override
                )
                if can_copy_verified:
                    if ref_col and ref_col in df_export.columns:
                        df_export[ref_col] = df_export["Verified_CellType"]
                        if ref_col != "Verified_CellType":
                            df_export.drop(columns=["Verified_CellType"], inplace=True)
                    else:
                        updated_col_name = (
                            f"{ref_col}_updated" if ref_col else "phenotype_updated"
                        )
                        df_export[updated_col_name] = df_export["Verified_CellType"]
                        if updated_col_name != "Verified_CellType":
                            df_export.drop(columns=["Verified_CellType"], inplace=True)

            try:
                out_path = Path(filepath)
                if not out_path.suffix and "h5ad" in str(selected_filter or "").lower():
                    out_path = out_path.with_suffix(".h5ad")
                lower = str(out_path).lower()
                if lower.endswith(".h5ad"):
                    if using_features_fallback:
                        adata = (
                            self.state.sync_features_anndata()
                            if hasattr(self.state, "sync_features_anndata")
                            else getattr(self.state, "features_adata", None)
                        )
                    else:
                        adata = (
                            self.state.sync_master_anndata()
                            if hasattr(self.state, "sync_master_anndata")
                            else getattr(self.state, "master_adata", None)
                        )
                    self._write_h5ad_export(out_path, df_export, base_adata=adata)
                elif lower.endswith(".xlsx"):
                    df_export.to_excel(str(out_path), index=False)
                elif lower.endswith(".parquet"):
                    df_export.to_parquet(str(out_path), index=False)
                elif lower.endswith(".tsv") or lower.endswith(".txt"):
                    df_export.to_csv(str(out_path), sep="\t", index=False, encoding="utf-8")
                elif lower.endswith(".json"):
                    df_export.to_json(str(out_path), orient="records", indent=2)
                else:
                    df_export.to_csv(str(out_path), index=False, encoding="utf-8")
                QMessageBox.information(
                    self.control_widget,
                    "Export Complete",
                    f"Updated phenotypes saved:\n{out_path.name}",
                )
            except Exception as e:
                QMessageBox.critical(
                    self.control_widget, "Export Error", f"Failed to save file: {e}"
                )

    # Session

    @staticmethod
    def _sanitize_value_for_json(value: Any) -> Any:
        """Convert Colormap and non-JSON scalars into JSON-serializable values."""
        if value is None or isinstance(value, (bool, int, float, str)):
            return value
        if isinstance(value, np.generic):
            return value.item()
        if isinstance(value, Path):
            return str(value)
        if isinstance(value, dict):
            return {
                str(k): ViewerController._sanitize_value_for_json(v)
                for k, v in value.items()
            }
        if isinstance(value, (list, tuple)):
            return [ViewerController._sanitize_value_for_json(v) for v in value]
        if hasattr(value, "colors"):
            try:
                colors = getattr(value, "colors", None)
                if colors is not None and len(colors) > 0:
                    import matplotlib.colors as mcolors

                    return str(mcolors.to_hex(colors[-1][:3]))
            except Exception:
                pass
            name = getattr(value, "name", None)
            if name:
                return str(name)
        return str(value)

    @staticmethod
    def _hydrate_persistent_settings(raw_settings: Any) -> Dict[str, Any]:
        """Re-hydrate serialized hex/named colormaps inside persistent_settings."""
        if not isinstance(raw_settings, dict):
            return {}
        try:
            from napari.utils.colormaps import Colormap
        except ImportError:
            Colormap = None  # type: ignore

        hydrated: Dict[str, Any] = {}
        for key, cfg in raw_settings.items():
            if not isinstance(cfg, dict):
                hydrated[str(key)] = copy.deepcopy(cfg)
                continue
            entry = dict(cfg)
            cmap_val = entry.get("colormap")
            if isinstance(cmap_val, str) and Colormap is not None:
                c_str = cmap_val.strip()
                if c_str.startswith("#") or (
                    mcolors.is_color_like(c_str)
                    and c_str.lower()
                    not in ("gray", "red", "green", "blue", "cyan", "magenta", "yellow")
                ):
                    try:
                        rgb = list(mcolors.to_rgb(c_str))
                        colors = np.array([[0, 0, 0, 0], rgb + [1.0]])
                        entry["colormap"] = Colormap(colors, name=f"custom_{key}")
                    except Exception:
                        pass
            hydrated[str(key)] = entry
        return hydrated

    def _apply_persistent_settings_to_layers(
        self, saved_settings: Optional[Dict[str, Any]]
    ) -> None:
        """Apply saved visibility, opacity, contrast limits, and colormaps to viewer layers."""
        if not isinstance(saved_settings, dict) or not saved_settings:
            return
        viewer = getattr(self, "viewer", None)
        if viewer is None:
            return
        lw = getattr(self, "legend_widget", None)
        for lyr in getattr(viewer, "layers", []):
            lbase = get_layer_base_name(lyr)
            if not lbase:
                continue
            cfg = (
                saved_settings.get(lbase)
                or saved_settings.get(lbase.lower())
                or saved_settings.get(lbase.upper())
            )
            if not isinstance(cfg, dict):
                continue
            if "colormap" in cfg and hasattr(lyr, "colormap"):
                try:
                    lyr.colormap = cfg["colormap"]
                    if lw is not None and hasattr(lw, "update_row_color"):
                        cmap = lyr.colormap
                        if hasattr(cmap, "colors") and len(cmap.colors) > 0:
                            hex_c = mcolors.to_hex(cmap.colors[-1][:3])
                            lw.update_row_color(lbase, hex_c)
                except Exception:
                    pass
            if "contrast_limits" in cfg and hasattr(lyr, "contrast_limits"):
                try:
                    clims = cfg["contrast_limits"]
                    if isinstance(clims, (list, tuple)) and len(clims) == 2:
                        lo, hi = float(clims[0]), float(clims[1])
                        if np.isfinite(lo) and np.isfinite(hi) and lo < hi:
                            lyr.contrast_limits = [lo, hi]
                            meta_lyr = getattr(lyr, "metadata", None)
                            if isinstance(meta_lyr, dict):
                                meta_lyr.pop("_iris_pending_clims", None)
                except Exception:
                    pass
            if "opacity" in cfg and hasattr(lyr, "opacity"):
                try:
                    lyr.opacity = float(cfg["opacity"])
                except Exception:
                    pass
            if "blending" in cfg and hasattr(lyr, "blending"):
                try:
                    lyr.blending = str(cfg["blending"])
                except Exception:
                    pass
            if "contour" in cfg and hasattr(lyr, "contour"):
                try:
                    lyr.contour = int(cfg["contour"])
                except Exception:
                    pass
            if "visible" in cfg and hasattr(lyr, "visible"):
                try:
                    lyr.visible = bool(cfg["visible"])
                except Exception:
                    pass

    def _apply_restored_phenotype_col(
        self, sel_col: str, *, refresh_canvas: bool = True
    ) -> None:
        """Restore active phenotype column on control/canvas combos and refresh if requested."""
        clean_col = str(sel_col or "").strip()
        if not clean_col or clean_col == NO_PHENOTYPE_COLUMN_PLACEHOLDER:
            return
        active_df = _resolve_state_active_df(getattr(self, "state", None))
        col_in_df = isinstance(active_df, pd.DataFrame) and clean_col in active_df.columns
        if hasattr(self.state, "selected_phenotype_col"):
            self.state.selected_phenotype_col = clean_col
        for widget in (
            getattr(self, "control_widget", None),
            getattr(self, "comparison_widget", None),
        ):
            combo = getattr(widget, "combo_ref", None) if widget is not None else None
            if combo is None:
                continue
            idx = combo.findText(clean_col)
            if idx < 0 and col_in_df:
                combo.blockSignals(True)
                p_idx = combo.findText(NO_PHENOTYPE_COLUMN_PLACEHOLDER)
                if isinstance(p_idx, int) and p_idx >= 0:
                    combo.removeItem(p_idx)
                combo.addItem(clean_col)
                idx = combo.findText(clean_col)
                if hasattr(combo, "setEnabled"):
                    combo.setEnabled(True)
                combo.blockSignals(False)
            if idx >= 0:
                combo.blockSignals(True)
                combo.setCurrentIndex(idx)
                if hasattr(combo, "setEnabled"):
                    combo.setEnabled(True)
                combo.blockSignals(False)
        if refresh_canvas:
            if hasattr(self, "multi_sample_svc") and self.multi_sample_svc is not None:
                self.multi_sample_svc.update_phenotypes_on_canvas()
            if hasattr(self, "_on_phenotype_column_changed"):
                self._on_phenotype_column_changed(clean_col)
            else:
                ViewerController._on_phenotype_column_changed(self, clean_col)

    def _export_all_ui_state(self) -> Dict[str, Any]:
        """Collect JSON-safe ``export_ui_state()`` snapshots across all dock widgets and camera."""
        ui: Dict[str, Any] = {}

        def _collect(key: str, widget: Any) -> None:
            fn = getattr(widget, "export_ui_state", None)
            if callable(fn):
                try:
                    res = fn()
                    if isinstance(res, dict):
                        ui[key] = ViewerController._sanitize_value_for_json(res)
                except Exception:
                    pass

        cw = getattr(self, "control_widget", None)
        lw = getattr(self, "legend_widget", None)
        ap = getattr(self, "artifact_qc_panel", None)
        sp = getattr(self, "segmentation_panel", None)
        pb = getattr(sp, "pipeline_builder", None) if sp is not None else None
        dp = getattr(self, "disagreement_panel", None)
        fp = getattr(self, "feature_panel", None)
        pp = getattr(self, "phenotyper_panel", None)
        mw = getattr(self, "marker_widget", None) or getattr(self, "expression_widget", None)
        az = getattr(self, "analyzer_panel", None)

        _collect("control", cw)
        _collect("legend", lw)
        _collect("artifact_qc", ap)
        _collect("pipeline_builder", pb)
        if "pipeline_builder" not in ui and pb is not None:
            pb_fallback: Dict[str, Any] = {}
            if hasattr(pb, "should_save_masks_to_disk"):
                try:
                    sv = pb.should_save_masks_to_disk()
                    if isinstance(sv, bool):
                        pb_fallback["save_masks_to_disk"] = sv
                except Exception:
                    pass
            u_dir = ViewerController._user_mask_save_dir(self) if hasattr(self, "_user_mask_save_dir") else None
            if u_dir is not None:
                pb_fallback["mask_save_dir"] = str(u_dir)
            if pb_fallback:
                ui["pipeline_builder"] = pb_fallback
        _collect("disagreement", dp)
        _collect("feature", fp)
        _collect("phenotyper", pp)
        _collect("expression", mw)
        _collect("analyzer", az)

        viewer_ui: Dict[str, Any] = {}
        if sp is not None and hasattr(sp, "tabs") and hasattr(sp.tabs, "currentIndex"):
            try:
                seg_idx = sp.tabs.currentIndex()
                if isinstance(seg_idx, int):
                    viewer_ui["segmentation_step_index"] = seg_idx
            except Exception:
                pass
        docks = getattr(self, "_iris_docks", None)
        if isinstance(docks, dict):
            for d_name in ("Control", "Canvas", "Segmentation", "Phenotyper", "Expression", "Analyzer"):
                d_obj = docks.get(d_name)
                if d_obj is not None and hasattr(d_obj, "visibleRegion"):
                    try:
                        if not d_obj.visibleRegion().isEmpty():
                            viewer_ui["active_right_dock"] = d_name
                            break
                    except Exception:
                        pass
        viewer = getattr(self, "viewer", None)
        cam = getattr(viewer, "camera", None) if viewer is not None else None
        if cam is not None and len(getattr(viewer, "layers", [])) > 0:
            try:
                center = [float(v) for v in tuple(getattr(cam, "center", ()))]
                zoom = float(getattr(cam, "zoom", 1.0))
                if center and all(np.isfinite(c) for c in center) and np.isfinite(zoom) and zoom > 0.0:
                    viewer_ui["camera_center"] = center
                    viewer_ui["camera_zoom"] = zoom
                    viewer_ui["camera_locked"] = not bool(getattr(cam, "mouse_zoom", True))
            except Exception:
                pass
        if viewer_ui:
            ui["viewer"] = viewer_ui
        return ui

    def _apply_all_ui_state(
        self,
        ui_state: Optional[Dict[str, Any]],
        *,
        include_camera: bool = True,
    ) -> None:
        """Restore saved ``ui_state`` across all dock panels, active dock tab, and camera."""
        if not isinstance(ui_state, dict) or not ui_state:
            return

        def _apply(key: str, widget: Any) -> None:
            cfg = ui_state.get(key)
            fn = getattr(widget, "apply_ui_state", None)
            if isinstance(cfg, dict) and callable(fn):
                try:
                    fn(cfg)
                except Exception:
                    pass

        cw = getattr(self, "control_widget", None)
        lw = getattr(self, "legend_widget", None)
        ap = getattr(self, "artifact_qc_panel", None)
        sp = getattr(self, "segmentation_panel", None)
        dp = getattr(self, "disagreement_panel", None)
        fp = getattr(self, "feature_panel", None)
        pp = getattr(self, "phenotyper_panel", None)
        mw = getattr(self, "marker_widget", None) or getattr(self, "expression_widget", None)
        az = getattr(self, "analyzer_panel", None)

        _apply("control", cw)
        _apply("legend", lw)
        _apply("artifact_qc", ap)
        pb = getattr(sp, "pipeline_builder", None) if sp is not None else None
        if pb is not None and callable(getattr(pb, "apply_ui_state", None)):
            pb_cfg = ui_state.get("pipeline_builder")
            if isinstance(pb_cfg, dict):
                target_user_mask_dir = getattr(
                    getattr(self, "state", None), "user_mask_save_dir", None
                )
                pb_cfg = {
                    **pb_cfg,
                    "mask_save_dir": (
                        str(target_user_mask_dir)
                        if target_user_mask_dir is not None
                        else None
                    ),
                }
                try:
                    pb.apply_ui_state(pb_cfg)
                except Exception:
                    pass
        _apply("disagreement", dp)
        _apply("feature", fp)
        _apply("phenotyper", pp)
        _apply("expression", mw)
        _apply("analyzer", az)

        v_cfg = ui_state.get("viewer")
        if isinstance(v_cfg, dict):
            seg_idx = v_cfg.get("segmentation_step_index")
            if (
                isinstance(seg_idx, int)
                and sp is not None
                and hasattr(sp, "tabs")
                and 0 <= seg_idx < sp.tabs.count()
            ):
                sp.tabs.setCurrentIndex(seg_idx)
            active_dock = v_cfg.get("active_right_dock")
            docks = getattr(self, "_iris_docks", None)
            if isinstance(active_dock, str) and isinstance(docks, dict):
                d_obj = docks.get(active_dock)
                if d_obj is not None and hasattr(d_obj, "raise_"):
                    try:
                        d_obj.raise_()
                    except Exception:
                        pass
            if include_camera:
                ViewerController._apply_camera_ui_state(self, ui_state)

    def _apply_camera_ui_state(self, ui_state: Any) -> None:
        if not isinstance(ui_state, dict):
            return
        v_cfg = ui_state.get("viewer")
        if not isinstance(v_cfg, dict):
            return
        cw = getattr(self, "control_widget", None)
        viewer = getattr(self, "viewer", None)
        cam = getattr(viewer, "camera", None) if viewer is not None else None
        if cam is None:
            return
        c_center = v_cfg.get("camera_center")
        c_zoom = v_cfg.get("camera_zoom")
        try:
            if isinstance(c_center, (list, tuple)) and len(c_center) >= 2:
                cur_c = list(getattr(cam, "center", (0.0, 0.0, 0.0)))
                if len(c_center) == len(cur_c):
                    cam.center = tuple(float(v) for v in c_center)
                elif len(cur_c) >= 2:
                    cur_c[-2] = float(c_center[-2])
                    cur_c[-1] = float(c_center[-1])
                    cam.center = tuple(cur_c)
            if c_zoom is not None and float(c_zoom) > 0.0 and np.isfinite(float(c_zoom)):
                cam.zoom = float(c_zoom)
        except Exception:
            pass
        if "camera_locked" in v_cfg:
            locked = bool(v_cfg["camera_locked"])
            if cw is not None and hasattr(cw, "chk_lock_camera"):
                cw.chk_lock_camera.blockSignals(True)
                cw.chk_lock_camera.setChecked(locked)
                cw.chk_lock_camera.blockSignals(False)
            if hasattr(self, "_toggle_view_lock"):
                self._toggle_view_lock(locked)

    def _save_session(self, filepath: Optional[Union[str, Path]] = None) -> None:
        interactive = not filepath or isinstance(filepath, bool)
        if interactive:
            sample = self.state.current_sample_name or "session"
            selected_path, _ = QFileDialog.getSaveFileName(
                self.control_widget,
                "Save Session",
                f"{sample}_session.json",
                "JSON (*.json)",
            )
            if not selected_path:
                return
            filepath = selected_path

        lw = getattr(self, "legend_widget", None)
        if lw is not None and hasattr(lw, "get_channel_groups"):
            groups = lw.get_channel_groups()
            if isinstance(groups, dict) and hasattr(self.state, "channel_groups"):
                self.state.channel_groups.clear()
                self.state.channel_groups.update(groups)

        sp = getattr(self, "segmentation_panel", None)
        pb = getattr(sp, "pipeline_builder", None) if sp is not None else None
        if pb is not None and hasattr(pb, "export_pipelines_config"):
            configs = pb.export_pipelines_config()
            if isinstance(configs, list) and hasattr(self.state, "pipeline_configs"):
                self.state.pipeline_configs.clear()
                self.state.pipeline_configs.extend(configs)

        if hasattr(self.state, "active_canvas_samples"):
            mosaic_slots = getattr(self.state, "mosaic_core_slots", None) or {}
            sample_layers_map = getattr(self.state, "sample_layers_map", {}) or {}
            if mosaic_slots:
                active_samples = [str(s) for s in mosaic_slots.keys()]
            elif getattr(self.state, "multi_sample_images", None):
                active_samples = [str(s) for s in self.state.multi_sample_images.keys()]
            else:
                active_samples = [str(s) for s in sample_layers_map.keys()]
            if not active_samples and getattr(self.state, "current_sample_name", None):
                active_samples = [str(self.state.current_sample_name)]
            self.state.active_canvas_samples = active_samples

        if hasattr(self.state, "user_mask_save_dir") and hasattr(self, "_user_mask_save_dir"):
            self.state.user_mask_save_dir = self._user_mask_save_dir()

        if hasattr(self.state, "phenotype_visible"):
            pvis_acc: Dict[str, bool] = dict(getattr(self.state, "phenotype_visible", None) or {})
            viewer_now = getattr(self, "viewer", None)
            if viewer_now is not None:
                for lyr in getattr(viewer_now, "layers", []):
                    lmeta = getattr(lyr, "metadata", None)
                    if isinstance(lmeta, dict) and isinstance(lmeta.get("phenotype_visible"), dict):
                        for ct_k, ct_v in lmeta["phenotype_visible"].items():
                            pvis_acc[str(ct_k)] = bool(ct_v)
            if lw is not None and isinstance(getattr(lw, "ref_ct_rows", None), list):
                for row in lw.ref_ct_rows:
                    rname = str(getattr(row, "name", "") or "").strip()
                    if rname and hasattr(row, "checkbox"):
                        pvis_acc[rname] = bool(row.checkbox.isChecked())
            self.state.phenotype_visible = pvis_acc

        comp = getattr(self, "comparison_widget", None)
        if comp is not None:
            if hasattr(self.state, "canvas_grid_cols"):
                if hasattr(comp, "spin_cols"):
                    self.state.canvas_grid_cols = int(comp.spin_cols.value())
                elif hasattr(comp, "spin_grid_cols"):
                    self.state.canvas_grid_cols = int(comp.spin_grid_cols.value())
                elif hasattr(comp, "get_cols") and callable(comp.get_cols):
                    self.state.canvas_grid_cols = int(comp.get_cols())
            if hasattr(self.state, "canvas_grid_gap"):
                if hasattr(comp, "get_gap") and callable(comp.get_gap):
                    self.state.canvas_grid_gap = int(comp.get_gap())
                elif hasattr(comp, "spin_gap"):
                    self.state.canvas_grid_gap = int(round(float(comp.spin_gap.value())))

        if hasattr(self.state, "selected_phenotype_col") and hasattr(
            self, "_resolve_active_phenotype_col"
        ):
            self.state.selected_phenotype_col = self._resolve_active_phenotype_col()

        cw = getattr(self, "control_widget", None)
        if cw is not None and hasattr(cw, "get_coordinate_units") and hasattr(
            self.state, "set_coordinate_units"
        ):
            self.state.set_coordinate_units(cw.get_coordinate_units())

        if lw is not None and hasattr(self.state, "centroid_point_size"):
            if hasattr(lw, "get_centroid_size_px") and callable(lw.get_centroid_size_px):
                px_sz = float(lw.get_centroid_size_px())
                self.state.centroid_point_size = (
                    int(round(px_sz))
                    if abs(px_sz - round(px_sz)) < 1e-6
                    else round(px_sz, 3)
                )
            elif hasattr(lw, "spin_centroid_size"):
                self.state.centroid_point_size = int(round(float(lw.spin_centroid_size.value())))

        if lw is not None and hasattr(self.state, "outer_contour_enabled"):
            if hasattr(lw, "chk_outer_contour"):
                self.state.outer_contour_enabled = bool(lw.chk_outer_contour.isChecked())
            if hasattr(lw, "_outer_contour_color"):
                self.state.outer_contour_color = str(
                    lw._outer_contour_color or "#111111"
                )
            if hasattr(lw, "spin_outer_contour_width"):
                self.state.outer_contour_width = max(
                    1, min(5, int(lw.spin_outer_contour_width.value()))
                )

        orig_persistent = getattr(self.state, "persistent_settings", None)
        if isinstance(orig_persistent, dict):
            viewer = getattr(self, "viewer", None)
            if viewer is not None:
                skip_types = {
                    "bounds",
                    "tissue_boundary",
                    "artifact_annotations",
                    "roi_preview",
                    "review_bbox",
                    "disagreement_isolation",
                    "outer_mask_contour",
                }
                for lyr in getattr(viewer, "layers", []):
                    ltype = get_layer_type(lyr)
                    if ltype in skip_types:
                        continue
                    lbase = get_layer_base_name(lyr)
                    if not lbase:
                        continue
                    cfg = dict(orig_persistent.get(lbase, {}))
                    if hasattr(lyr, "visible"):
                        cfg["visible"] = bool(lyr.visible)
                    if hasattr(lyr, "opacity"):
                        cfg["opacity"] = float(lyr.opacity)
                    if hasattr(lyr, "blending"):
                        cfg["blending"] = str(lyr.blending)
                    if hasattr(lyr, "contour"):
                        cfg["contour"] = int(lyr.contour)
                    if ltype in ("channel", None) and hasattr(lyr, "contrast_limits"):
                        try:
                            clims = list(lyr.contrast_limits)
                            if len(clims) == 2:
                                cfg["contrast_limits"] = [
                                    float(clims[0]),
                                    float(clims[1]),
                                ]
                        except Exception:
                            pass
                    if (
                        ltype in ("channel", None)
                        and hasattr(lyr, "colormap")
                        and hasattr(lyr.colormap, "colors")
                    ):
                        cfg["colormap"] = lyr.colormap
                    orig_persistent[lbase] = cfg
            self.state.persistent_settings = ViewerController._sanitize_value_for_json(
                orig_persistent
            )
        session_file = Path(filepath)
        session_file.parent.mkdir(parents=True, exist_ok=True)

        pp = getattr(self, "phenotyper_panel", None)
        hitl_dlg = getattr(pp, "ensemble_studio_dialog", None) if pp is not None else None
        hitl_adata = (
            getattr(hitl_dlg, "adata", None)
            if hitl_dlg is not None and isinstance(getattr(hitl_dlg, "review_round", None), int)
            else None
        )

        has_master = (
            isinstance(getattr(self.state, "master_df", None), pd.DataFrame)
            and not self.state.master_df.empty
        )
        has_features = (
            isinstance(getattr(self.state, "features_df", None), pd.DataFrame)
            and not self.state.features_df.empty
        )

        def _table_coord_unit(df_obj: pd.DataFrame) -> str:
            df_attrs = getattr(df_obj, "attrs", {}) or {}
            return (
                "um"
                if (
                    df_attrs.get("coordinate_units") == "um"
                    and not df_attrs.get("coordinates_converted_from_um", False)
                )
                else "px"
            )

        def _write_companion_table(
            stem_or_path_no_ext: Path,
            df_obj: pd.DataFrame,
            adata_obj: Any,
        ) -> Path:
            eff_adata = adata_obj
            if (
                hitl_adata is not None
                and hasattr(hitl_adata, "n_obs")
                and int(hitl_adata.n_obs) == len(df_obj)
                and not adata_requires_h5ad(eff_adata)
            ):
                eff_adata = hitl_adata
            if adata_requires_h5ad(eff_adata):
                out_p = Path(f"{stem_or_path_no_ext}.h5ad")
                ViewerController._write_h5ad_export(out_p, df_obj, base_adata=eff_adata)
                return out_p
            out_p = Path(f"{stem_or_path_no_ext}.parquet")
            df_clean = df_obj.copy(deep=False)
            df_clean.attrs = dict(getattr(df_obj, "attrs", {}) or {})
            sanitize_df_attrs_inplace(df_clean)
            df_clean.to_parquet(str(out_p), index=False)
            return out_p

        if has_master:
            if hasattr(self.state, "sync_master_anndata"):
                self.state.sync_master_anndata()
        if has_features:
            if hasattr(self.state, "sync_features_anndata"):
                self.state.sync_features_anndata()

        bundle_dir = save_session_bundle(self, session_file)

        active_df = _resolve_state_active_df(self.state)
        if isinstance(active_df, pd.DataFrame) and not active_df.empty:
            is_master = has_master
            table_source = "master_df" if is_master else "features_df"
            active_adata = (
                getattr(
                    self.state,
                    "master_adata" if is_master else "features_adata",
                    None,
                )
                or _resolve_state_active_adata(self.state)
            )
            companion_base = session_file.with_name(f"{session_file.stem}.iris_cells")
            companion_path = _write_companion_table(companion_base, active_df, active_adata)
            if hasattr(self.state, "session_table_path"):
                self.state.session_table_path = companion_path
            if hasattr(self.state, "session_table_source"):
                self.state.session_table_source = table_source
            if hasattr(self.state, "session_table_coord_unit"):
                self.state.session_table_coord_unit = _table_coord_unit(active_df)

            if has_master and has_features:
                feat_base = bundle_dir / "features_cells"
                feat_companion = _write_companion_table(
                    feat_base,
                    self.state.features_df,
                    getattr(self.state, "features_adata", None),
                )
                if hasattr(self.state, "session_features_table_path"):
                    self.state.session_features_table_path = feat_companion
                if hasattr(self.state, "session_features_coord_unit"):
                    self.state.session_features_coord_unit = _table_coord_unit(
                        self.state.features_df
                    )
            elif hasattr(self.state, "session_features_table_path"):
                self.state.session_features_table_path = None
        else:
            if hasattr(self.state, "session_table_path"):
                self.state.session_table_path = None
            if hasattr(self.state, "session_table_source"):
                self.state.session_table_source = None
            if hasattr(self.state, "session_features_table_path"):
                self.state.session_features_table_path = None

        if hasattr(self.state, "ui_state"):
            self.state.ui_state = ViewerController._export_all_ui_state(self)

        try:
            threshold = self.disagreement_panel.get_threshold()
            self.state.save_session(session_file, disagreement_threshold=threshold)
        finally:
            if isinstance(orig_persistent, dict):
                self.state.persistent_settings = orig_persistent
        if interactive:
            QMessageBox.information(
                self.control_widget,
                "Session Saved",
                f"Session saved to:\n{filepath}",
            )

    def _load_session(self, filepath: Optional[Union[str, Path]] = None) -> None:
        interactive = not filepath or isinstance(filepath, bool)
        if interactive:
            selected_path, _ = QFileDialog.getOpenFileName(
                self.control_widget, "Load Session", "", "JSON (*.json)"
            )
            if not selected_path:
                return
            filepath = selected_path

        filepath = Path(filepath)
        if not filepath.is_file():
            if interactive:
                QMessageBox.warning(
                    self.control_widget,
                    "File Not Found",
                    f"Session file not found:\n{filepath}",
                )
            else:
                iris_log("IRIS-Viewer", "Session", f"Session file not found: {filepath}")
            return

        try:
            restored, raw_data = ViewerAppState.load_session(filepath)

            self.state.markers = list(restored.markers or [])
            self.state.active_segmentation_method = restored.active_segmentation_method
            self.state.current_sample_name = restored.current_sample_name
            hydrated_persistent = ViewerController._hydrate_persistent_settings(
                restored.persistent_settings
            )
            self.state.persistent_settings = hydrated_persistent
            saved_persistent = copy.deepcopy(hydrated_persistent)
            self.state.channel_colors = dict(restored.channel_colors or {})
            self.state.celltype_colors = dict(restored.celltype_colors or {})
            if hasattr(self.state, "channel_groups"):
                self.state.channel_groups.clear()
                self.state.channel_groups.update(
                    getattr(restored, "channel_groups", {}) or {}
                )
            if hasattr(self.state, "pipeline_configs"):
                self.state.pipeline_configs.clear()
                self.state.pipeline_configs.extend(
                    getattr(restored, "pipeline_configs", []) or []
                )
            if hasattr(self, "color_svc"):
                self.color_svc.default_colors.update(restored.channel_colors)
                self.color_svc.celltype_colors.update(restored.celltype_colors)
            if hasattr(self, "multi_sample_svc"):
                self.multi_sample_svc.DEFAULT_COLORS.update(restored.channel_colors)
                self.multi_sample_svc.CELLTYPE_COLORS.update(restored.celltype_colors)

            lw = getattr(self, "legend_widget", None)
            if (
                lw is not None
                and hasattr(lw, "set_channel_groups")
                and hasattr(self.state, "channel_groups")
            ):
                lw.set_channel_groups(self.state.channel_groups, emit=False)

            raw_pt_size = getattr(restored, "centroid_point_size", 6) or 6
            try:
                pt_f = max(1.0, min(200.0, float(raw_pt_size)))
                restored_pt_size: Union[int, float] = (
                    int(round(pt_f)) if abs(pt_f - round(pt_f)) < 1e-6 else round(pt_f, 3)
                )
            except (TypeError, ValueError):
                restored_pt_size = 6
            if hasattr(self.state, "centroid_point_size"):
                self.state.centroid_point_size = restored_pt_size
                if "centroid_point_size" in raw_data:
                    setattr(self.state, "_centroid_size_user_set", True)
            if lw is not None:
                if hasattr(lw, "set_centroid_size_px") and callable(lw.set_centroid_size_px):
                    lw.set_centroid_size_px(float(restored_pt_size), emit=False)
                elif hasattr(lw, "spin_centroid_size"):
                    lw.spin_centroid_size.blockSignals(True)
                    lw.spin_centroid_size.setValue(max(1, min(200, int(round(float(restored_pt_size))))))
                    lw.spin_centroid_size.blockSignals(False)

            restored_oc_enabled = bool(getattr(restored, "outer_contour_enabled", False))
            restored_oc_color = str(getattr(restored, "outer_contour_color", "#111111") or "#111111")
            try:
                restored_oc_width = max(1, min(5, int(getattr(restored, "outer_contour_width", 1) or 1)))
            except (TypeError, ValueError):
                restored_oc_width = 1
            if hasattr(self.state, "outer_contour_enabled"):
                self.state.outer_contour_enabled = restored_oc_enabled
            if hasattr(self.state, "outer_contour_color"):
                self.state.outer_contour_color = restored_oc_color
            if hasattr(self.state, "outer_contour_width"):
                self.state.outer_contour_width = restored_oc_width
            if lw is not None and hasattr(lw, "set_outer_contour_state"):
                lw.set_outer_contour_state(
                    restored_oc_enabled,
                    restored_oc_color,
                    restored_oc_width,
                    emit=False,
                )

            restored_dev = str(getattr(restored, "compute_device", "auto") or "auto")
            if hasattr(self.state, "compute_device"):
                self.state.compute_device = restored_dev
            os.environ["IRIS_COMPUTE_DEVICE"] = restored_dev
            cw = getattr(self, "control_widget", None)
            if (
                cw is not None
                and hasattr(cw, "set_compute_device")
                and callable(cw.set_compute_device)
            ):
                cw.set_compute_device(restored_dev)

            restored_cols = max(1, int(getattr(restored, "canvas_grid_cols", 4) or 4))
            restored_gap = max(0, int(getattr(restored, "canvas_grid_gap", 10)))
            if hasattr(self.state, "canvas_grid_cols"):
                self.state.canvas_grid_cols = restored_cols
            if hasattr(self.state, "canvas_grid_gap"):
                self.state.canvas_grid_gap = restored_gap
            comp = getattr(self, "comparison_widget", None)
            if comp is not None:
                for attr_name in ("spin_cols", "spin_grid_cols"):
                    spin_c = getattr(comp, attr_name, None)
                    if spin_c is not None:
                        spin_c.blockSignals(True)
                        spin_c.setValue(restored_cols)
                        spin_c.blockSignals(False)
                if hasattr(comp, "set_cols") and callable(comp.set_cols):
                    comp.set_cols(restored_cols)
                if hasattr(comp, "spin_gap"):
                    comp.spin_gap.blockSignals(True)
                    comp.spin_gap.setValue(restored_gap)
                    comp.spin_gap.blockSignals(False)
                elif hasattr(comp, "set_gap") and callable(comp.set_gap):
                    comp.set_gap(restored_gap)

            restored_pheno_col = str(
                getattr(restored, "selected_phenotype_col", "cell_type") or "cell_type"
            )
            if hasattr(self.state, "selected_phenotype_col"):
                self.state.selected_phenotype_col = restored_pheno_col
            self.state.selected_channel_indices = restored.selected_channel_indices
            self.state.selected_channel_indices_map = dict(
                restored.selected_channel_indices_map or {}
            )
            if hasattr(self.state, "saved_masks_dir"):
                self.state.saved_masks_dir = restored.saved_masks_dir
            if hasattr(self.state, "user_mask_save_dir"):
                self.state.user_mask_save_dir = getattr(restored, "user_mask_save_dir", None)
            if hasattr(self.state, "single_image_mode"):
                self.state.single_image_mode = bool(getattr(restored, "single_image_mode", False))
            if hasattr(self.state, "verified_celltype_source_col"):
                self.state.verified_celltype_source_col = getattr(
                    restored, "verified_celltype_source_col", None
                )
            if hasattr(self.state, "_replaced_phenotype_cols"):
                self.state._replaced_phenotype_cols = set(
                    getattr(restored, "_replaced_phenotype_cols", set()) or set()
                )
            if hasattr(self.state, "phenotype_visible"):
                self.state.phenotype_visible = dict(
                    getattr(restored, "phenotype_visible", None) or {}
                )
            if hasattr(self.state, "ui_state"):
                self.state.ui_state = dict(getattr(restored, "ui_state", None) or {})
            if hasattr(self.state, "annotation_path"):
                self.state.annotation_path = restored.annotation_path

            bundle_dir = restore_session_bundle_pre_canvas(self, filepath, restored)

            restored_cal = bool(getattr(restored, "scale_calibrated", False))
            restored_scale = (
                float(getattr(restored, "scale_factor", 1.0) or 1.0)
                if restored_cal
                else 1.0
            )
            explicit_uncalibrated = (
                "scale_calibrated" in raw_data or "scale_is_calibrated" in raw_data
            ) and not restored_cal
            if hasattr(self.state, "scale_user_overridden"):
                self.state.scale_user_overridden = bool(
                    getattr(restored, "scale_user_overridden", False)
                    or explicit_uncalibrated
                )
            if hasattr(self.state, "set_scale_calibration"):
                self.state.set_scale_calibration(restored_scale, restored_cal)
            else:
                self.state.scale_factor = restored_scale
                self.state.scale_calibrated = restored_cal

            restored_units = str(
                getattr(restored, "coordinate_units", "auto") or "auto"
            )
            if hasattr(self.state, "set_coordinate_units"):
                restored_units = self.state.set_coordinate_units(restored_units)
            for w in (cw, comp):
                if w is not None and hasattr(w, "set_coordinate_units"):
                    w.set_coordinate_units(restored_units, emit=False)

            if cw is not None and hasattr(cw, "set_scale_calibration"):
                cw.set_scale_calibration(
                    self.state.scale_factor,
                    self.state.scale_calibrated,
                    emit=True,
                )
            elif hasattr(self, "_propagate_scale_calibration"):
                self._propagate_scale_calibration(
                    self.state.scale_factor,
                    self.state.scale_calibrated,
                )

            sp = getattr(self, "segmentation_panel", None)
            if self.state.markers:
                if sp is not None and hasattr(sp, "update_channel_dropdowns"):
                    sp.update_channel_dropdowns(self.state.markers)
                mw = getattr(self, "marker_widget", None) or getattr(
                    self, "expression_widget", None
                )
                if mw is not None and hasattr(mw, "set_data"):
                    mw.set_data(markers=self.state.markers)
                pp = getattr(self, "phenotyper_panel", None)
                if pp is not None and hasattr(pp, "set_data"):
                    pp.set_data(markers=self.state.markers)

            pb = getattr(sp, "pipeline_builder", None) if sp is not None else None
            if (
                pb is not None
                and hasattr(pb, "import_pipelines_config")
                and getattr(self.state, "pipeline_configs", None)
            ):
                pb.import_pipelines_config(self.state.pipeline_configs)
            if pb is not None:
                pb_cfg = (getattr(self.state, "ui_state", None) or {}).get("pipeline_builder")
                target_user_mask_dir = getattr(self.state, "user_mask_save_dir", None)
                if (
                    target_user_mask_dir is None
                    and int(raw_data.get("version", 2) or 2) < 3
                    and restored.saved_masks_dir is not None
                    and Path(restored.saved_masks_dir).name != "iris_masks"
                ):
                    target_user_mask_dir = restored.saved_masks_dir
                if hasattr(self.state, "user_mask_save_dir"):
                    self.state.user_mask_save_dir = target_user_mask_dir
                if isinstance(pb_cfg, dict) and hasattr(pb, "apply_ui_state"):
                    pb_cfg = {
                        **pb_cfg,
                        "mask_save_dir": (
                            str(target_user_mask_dir)
                            if target_user_mask_dir is not None
                            else None
                        ),
                    }
                    pb.apply_ui_state(pb_cfg)
                else:
                    if hasattr(pb, "set_mask_save_dir"):
                        pb.set_mask_save_dir(target_user_mask_dir)
                    if isinstance(pb_cfg, dict) and "save_masks_to_disk" in pb_cfg:
                        chk_disk = getattr(pb, "chk_save_masks_to_disk", None)
                        if chk_disk is not None and hasattr(chk_disk, "setChecked"):
                            chk_disk.setChecked(bool(pb_cfg["save_masks_to_disk"]))

            raw_thresh = raw_data.get("disagreement_threshold", 0.65)
            thresh = max(
                0.0,
                min(1.0, float(0.65 if raw_thresh is None else raw_thresh)),
            )
            dp = getattr(self, "disagreement_panel", None)
            if dp is not None:
                if hasattr(dp, "set_threshold"):
                    dp.set_threshold(thresh, emit=False)
                elif hasattr(dp, "slider_threshold"):
                    dp.slider_threshold.setValue(int(round(thresh * 100)))

            self.state.apply_artifact_exclusion = bool(
                getattr(restored, "apply_artifact_exclusion", True)
            )
            restored_classes = getattr(restored, "region_classes", None)
            if restored_classes and hasattr(self.state, "region_classes"):
                self.state.region_classes = [
                    s.to_dict() for s in coerce_region_classes(restored_classes)
                ]
            ap = getattr(self, "artifact_qc_panel", None)
            if ap is not None:
                if hasattr(ap, "chk_apply_exclusion"):
                    ap.chk_apply_exclusion.blockSignals(True)
                    ap.chk_apply_exclusion.setChecked(self.state.apply_artifact_exclusion)
                    ap.chk_apply_exclusion.blockSignals(False)
                if restored_classes and hasattr(ap, "set_region_classes"):
                    ap.set_region_classes(self.state.region_classes, emit=False)

            if lw is not None and hasattr(lw, "set_centroid_size_px"):
                lw.set_centroid_size_px(float(restored_pt_size), emit=False)
            if comp is not None and hasattr(comp, "set_scale_calibration"):
                if hasattr(comp, "spin_gap"):
                    eff_gap = (
                        float(self.state.scale_factor)
                        if (self.state.scale_calibrated and self.state.scale_factor > 0.0)
                        else 1.0
                    )
                    comp.spin_gap.blockSignals(True)
                    comp.spin_gap.setValue(restored_gap * eff_gap if self.state.scale_calibrated else restored_gap)
                    comp.spin_gap.blockSignals(False)

            target_active_samples = [
                str(s)
                for s in (getattr(restored, "active_canvas_samples", []) or [])
                if str(s).strip()
            ]
            target_current_sample = getattr(restored, "current_sample_name", None)
            restored_mask_dir = getattr(restored, "saved_masks_dir", None)
            restored_ann_path = getattr(restored, "annotation_path", None)
            restored_sess_tbl = getattr(restored, "session_table_path", None)
            restored_areas_map = dict(getattr(restored, "areas_map", None) or {})
            if isinstance(getattr(self.state, "areas_map", None), dict):
                self.state.areas_map.clear()
                self.state.areas_map.update(restored_areas_map)
            restored_file_map = {
                str(sn): Path(p)
                for sn, p in (getattr(restored, "file_map", None) or {}).items()
                if p is not None
            }
            samples_to_load: List[str] = []
            missing_paths: List[str] = []

            def _standardize_restored_sources(
                src_dict: Dict[str, Any],
                fmap_hint: Dict[str, Path],
            ) -> Dict[str, Path]:
                sel_idx = self.state.selected_channel_indices
                out_map: Dict[str, Path] = {}
                need_std: Dict[str, Any] = {}
                for s_key, s_obj in src_dict.items():
                    hint_p = fmap_hint.get(s_key)
                    if (
                        hint_p is not None
                        and hint_p.is_file()
                        and hint_p.name.endswith(("_subset_image.tiff", "_standardized_image.tiff"))
                    ):
                        out_map[s_key] = hint_p
                    else:
                        need_std[s_key] = s_obj
                if need_std:
                    out_map.update(
                        standardize_directory_samples(
                            need_std,
                            sel_idx,
                            self.state.markers,
                        )
                    )
                return out_map

            is_single_mode = bool(getattr(self.state, "single_image_mode", False))
            if restored.image_dir and Path(restored.image_dir).is_dir():
                img_dir_path = Path(restored.image_dir)
                if hasattr(self, "_on_directory_loaded_artifact_qc"):
                    self._on_directory_loaded_artifact_qc(str(img_dir_path))
                if is_single_mode and restored_file_map:
                    all_dir_sources = discover_sample_sources(img_dir_path)
                    sources = {}
                    for sn, f_path in restored_file_map.items():
                        if sn in all_dir_sources:
                            sources[sn] = all_dir_sources[sn]
                        elif f_path.is_file():
                            try:
                                sources[sn] = discover_single_file_sample_source(f_path)
                            except Exception:
                                pass
                else:
                    raw_sources = discover_sample_sources(img_dir_path)
                    sources = {
                        sn: src
                        for sn, src in raw_sources.items()
                        if sn in restored_file_map
                        or not (
                            is_subset_sample_source(sn, src)
                            and strip_subset_suffix(sn) in raw_sources
                        )
                    }
                    for sn, f_path in restored_file_map.items():
                        if sn not in sources and f_path.is_file():
                            try:
                                sources[sn] = discover_single_file_sample_source(f_path)
                            except Exception:
                                pass
                self.state.image_dir = img_dir_path
                self.state.sample_sources = sources
                sample_names = sorted(sources.keys())

                if sample_names:
                    if not self.state.markers:
                        meta = probe_panel_metadata(
                            sources[sample_names[0]], directory=img_dir_path
                        )
                        probed = list(meta.get("channel_names") or [])
                        if probed:
                            self.state.markers = deduplicate_marker_names(probed)
                        else:
                            n_ch = int(meta.get("num_channels") or 1)
                            self.state.markers = [f"Ch_{i + 1}" for i in range(n_ch)]
                    self.state.file_map = _standardize_restored_sources(
                        sources, restored_file_map
                    )
                    self.state._directory_loaded_once = True
                else:
                    self.state.file_map = {}
            elif restored_file_map:
                existing_sources = {}
                for sn, f_path in restored_file_map.items():
                    if f_path.is_file():
                        try:
                            existing_sources[sn] = discover_single_file_sample_source(f_path)
                        except Exception:
                            missing_paths.append(str(f_path))
                    else:
                        missing_paths.append(str(f_path))
                if restored.image_dir and not Path(restored.image_dir).is_dir() and not existing_sources:
                    missing_paths.append(str(restored.image_dir))
                if existing_sources:
                    sample_names = sorted(existing_sources.keys())
                    first_dir = Path(existing_sources[sample_names[0]].primary_path).parent
                    if hasattr(self, "_on_directory_loaded_artifact_qc"):
                        self._on_directory_loaded_artifact_qc(str(first_dir))
                    self.state.image_dir = first_dir
                    self.state.sample_sources = existing_sources
                    if not self.state.markers:
                        meta = probe_panel_metadata(
                            existing_sources[sample_names[0]],
                            directory=None,
                            scan_directory=False,
                        )
                        probed = list(meta.get("channel_names") or [])
                        if probed:
                            self.state.markers = deduplicate_marker_names(probed)
                        else:
                            n_ch = int(meta.get("num_channels") or 1)
                            self.state.markers = [f"Ch_{i + 1}" for i in range(n_ch)]
                    self.state.file_map = _standardize_restored_sources(
                        existing_sources, restored_file_map
                    )
                    self.state._directory_loaded_once = True
                else:
                    sample_names = []
                    self.state.file_map = {}
            else:
                sample_names = []
                if restored.image_dir and not Path(restored.image_dir).is_dir():
                    missing_paths.append(str(restored.image_dir))
                if (
                    restored_mask_dir is not None
                    and Path(restored_mask_dir).is_dir()
                    and hasattr(self, "_on_load_saved_masks_requested")
                ):
                    self._on_load_saved_masks_requested(Path(restored_mask_dir))

            for sn, f_path in restored_file_map.items():
                resolved_p = self.state.file_map.get(sn)
                if resolved_p is None or not Path(resolved_p).exists():
                    if not f_path.is_file():
                        missing_paths.append(str(f_path))

            if sample_names and self.state.file_map:
                if cw is not None:
                    if hasattr(cw, "lbl_dir_path"):
                        if is_single_mode and len(self.state.file_map) == 1:
                            cw.lbl_dir_path.setText(str(next(iter(self.state.file_map.values()))))
                        else:
                            cw.lbl_dir_path.setText(str(self.state.image_dir))
                    if hasattr(cw, "update_sample_list"):
                        cw.update_sample_list(sample_names)
                if comp is not None and hasattr(comp, "update_sample_list"):
                    comp.update_sample_list(sample_names)
                if sp is not None and self.state.markers:
                    if hasattr(sp, "update_channel_dropdowns"):
                        sp.update_channel_dropdowns(self.state.markers)

                valid_active = [
                    s for s in target_active_samples if s in self.state.file_map
                ]
                if valid_active:
                    samples_to_load = valid_active
                elif (
                    target_current_sample
                    and target_current_sample in self.state.file_map
                ):
                    samples_to_load = [target_current_sample]
                else:
                    samples_to_load = [sample_names[0]]

                if sp is not None and hasattr(sp, "sync_sample_scope"):
                    sp.sync_sample_scope(
                        sample_names,
                        active_samples=(
                            samples_to_load
                            if len(samples_to_load) > 1
                            else samples_to_load[:1]
                        ),
                    )

                if (
                    restored_mask_dir is not None
                    and Path(restored_mask_dir).is_dir()
                    and hasattr(self, "_on_load_saved_masks_requested")
                ):
                    self._on_load_saved_masks_requested(Path(restored_mask_dir))
                    merge_bundle_masks_into_index(self, bundle_dir, sample_names)
                else:
                    mask_root, discovered_masks = _discover_masks_safe(
                        self.state.image_dir, sample_names=sample_names
                    )
                    if hasattr(self.state, "saved_masks_dir"):
                        self.state.saved_masks_dir = mask_root
                    if hasattr(self.state, "saved_mask_index"):
                        self.state.saved_mask_index.clear()
                        self.state.saved_mask_index.update(discovered_masks)
                    merge_bundle_masks_into_index(self, bundle_dir, sample_names)
                    discovered_masks = dict(getattr(self.state, "saved_mask_index", {}) or {})
                    if dp is not None and hasattr(dp, "update_available_samples"):
                        qc_s = sorted(discovered_masks.keys())
                        dp.update_available_samples(
                            qc_s, active_sample=qc_s[0] if qc_s else None
                        )
                    fp = getattr(self, "feature_panel", None)
                    if fp is not None and hasattr(fp, "update_mask_sources"):
                        saved_methods = []
                        seen_m: set[str] = set()
                        for p_map in discovered_masks.values():
                            for p_name in p_map.keys():
                                if p_name and p_name not in seen_m:
                                    seen_m.add(p_name)
                                    saved_methods.append(p_name)
                        if saved_methods:
                            fp.update_mask_sources(saved_methods)

            if restored_mask_dir is not None and not Path(restored_mask_dir).is_dir():
                missing_paths.append(str(restored_mask_dir))

            if (
                restored_ann_path is not None
                and not Path(restored_ann_path).is_file()
                and not (restored_sess_tbl is not None and Path(restored_sess_tbl).is_file())
            ):
                missing_paths.append(str(restored_ann_path))

            saved_ui_state = dict(getattr(self.state, "ui_state", None) or {})
            has_saved_cam = isinstance(saved_ui_state.get("viewer"), dict) and (
                "camera_center" in saved_ui_state["viewer"]
                or "camera_zoom" in saved_ui_state["viewer"]
            )
            self.state._restoring_session_camera = has_saved_cam

            if len(samples_to_load) > 1 and hasattr(self, "multi_sample_svc"):
                if hasattr(self, "viewer") and self.viewer is not None:
                    self.viewer.layers.clear()
                if lw is not None and hasattr(lw, "clear"):
                    lw.clear()
                if hasattr(self, "added_legend_entries"):
                    self.added_legend_entries.clear()
                if hasattr(self.multi_sample_svc, "_added_master_legends"):
                    self.multi_sample_svc._added_master_legends.clear()
                self.state.sample_layers_map.clear()
                self.state.reset_sample_state()
                if isinstance(getattr(self.state, "areas_map", None), dict):
                    self.state.areas_map.update(restored_areas_map)
                self.state.active_canvas_samples = list(samples_to_load)
                self.state.persistent_settings = copy.deepcopy(saved_persistent)

                if comp is not None and hasattr(comp, "list_samples"):
                    target_set = set(samples_to_load)
                    comp.list_samples.blockSignals(True)
                    for idx in range(comp.list_samples.count()):
                        item = comp.list_samples.item(idx)
                        item.setCheckState(
                            Qt.Checked if item.text() in target_set else Qt.Unchecked
                        )
                    comp.list_samples.blockSignals(False)

                _restore_session_cohort_table(
                    self,
                    restored,
                    raw_data,
                    restored_pheno_col,
                    restored_units,
                    missing_paths,
                    refresh_canvas=False,
                )

                def _on_multi_session_loaded() -> None:
                    try:
                        if isinstance(getattr(self.state, "areas_map", None), dict):
                            for a_k, a_v in restored_areas_map.items():
                                self.state.areas_map.setdefault(a_k, a_v)
                        self.state.persistent_settings.update(
                            copy.deepcopy(saved_persistent)
                        )
                        self._apply_persistent_settings_to_layers(saved_persistent)
                        if lw is not None and hasattr(lw, "set_channel_groups"):
                            lw.set_channel_groups(self.state.channel_groups, emit=False)
                        ViewerController._apply_all_ui_state(
                            self, saved_ui_state, include_camera=False
                        )
                        restore_session_bundle_post_canvas(self, bundle_dir)
                        ViewerController._apply_camera_ui_state(self, saved_ui_state)
                        if hasattr(self, "_sync_iris_welcome_overlay"):
                            self._sync_iris_welcome_overlay()
                        if hasattr(self, "_refresh_outer_contour_layers"):
                            self._refresh_outer_contour_layers()
                    finally:
                        self.state._restoring_session_camera = False

                try:
                    self.multi_sample_svc.add_samples_to_canvas(
                        samples_to_load, on_finished=_on_multi_session_loaded
                    )
                except TypeError:
                    self.multi_sample_svc.add_samples_to_canvas(samples_to_load)
                    _on_multi_session_loaded()
            elif len(samples_to_load) == 1 and hasattr(self, "image_svc"):
                single_s = samples_to_load[0]
                if hasattr(self, "viewer") and self.viewer is not None:
                    self.viewer.layers.clear()
                if lw is not None and hasattr(lw, "clear"):
                    lw.clear()
                if hasattr(self, "added_legend_entries"):
                    self.added_legend_entries.clear()
                if hasattr(self, "multi_sample_svc") and hasattr(
                    self.multi_sample_svc, "_added_master_legends"
                ):
                    self.multi_sample_svc._added_master_legends.clear()
                self.state.sample_layers_map.clear()
                self.state.reset_sample_state()
                if isinstance(getattr(self.state, "areas_map", None), dict):
                    self.state.areas_map.update(restored_areas_map)
                self.state.current_sample_name = single_s
                self.state.active_canvas_samples = [single_s]

                if cw is not None and hasattr(cw, "combo_sample"):
                    idx = cw.combo_sample.findText(single_s)
                    if idx >= 0:
                        cw.combo_sample.blockSignals(True)
                        cw.combo_sample.setCurrentIndex(idx)
                        cw.combo_sample.blockSignals(False)

                single_img_path = Path(self.state.file_map[single_s])
                if single_img_path.is_file():
                    sel_ch_single = (
                        getattr(self.state, "selected_channel_indices_map", None) or {}
                    ).get(single_s)
                    try:
                        pyramid, _ = load_multichannel_tiff_pyramid(
                            single_img_path,
                            selected_channels=sel_ch_single,
                        )
                    except TypeError:
                        pyramid, _ = load_multichannel_tiff_pyramid(single_img_path)
                        if sel_ch_single is not None:
                            pyramid = [lvl[sel_ch_single] for lvl in pyramid]
                    res = (pyramid, int(pyramid[0].shape[0]))
                    self.image_svc._on_image_loaded(res, single_s)
                else:
                    missing_paths.append(str(single_img_path))
                if isinstance(getattr(self.state, "areas_map", None), dict):
                    for a_k, a_v in restored_areas_map.items():
                        self.state.areas_map.setdefault(a_k, a_v)
                if hasattr(self, "_sync_segmentation_sources"):
                    self._sync_segmentation_sources()

                _restore_session_cohort_table(
                    self,
                    restored,
                    raw_data,
                    restored_pheno_col,
                    restored_units,
                    missing_paths,
                    refresh_canvas=True,
                )
                self.state.persistent_settings.update(copy.deepcopy(saved_persistent))
                self._apply_persistent_settings_to_layers(saved_persistent)
                if lw is not None and hasattr(lw, "set_channel_groups"):
                    lw.set_channel_groups(self.state.channel_groups, emit=False)
                ViewerController._apply_all_ui_state(
                    self, saved_ui_state, include_camera=False
                )
                restore_session_bundle_post_canvas(self, bundle_dir)
                if FINAL_CURATED_MASK_NAME in getattr(self.state, "segmentation_results", {}) and hasattr(
                    self, "_sync_segmentation_sources"
                ):
                    self._sync_segmentation_sources()
                ViewerController._apply_camera_ui_state(self, saved_ui_state)
                self.state._restoring_session_camera = False
            else:
                _restore_session_cohort_table(
                    self,
                    restored,
                    raw_data,
                    restored_pheno_col,
                    restored_units,
                    missing_paths,
                    refresh_canvas=True,
                )
                self._apply_persistent_settings_to_layers(saved_persistent)
                ViewerController._apply_all_ui_state(
                    self, saved_ui_state, include_camera=False
                )
                restore_session_bundle_post_canvas(self, bundle_dir)
                ViewerController._apply_camera_ui_state(self, saved_ui_state)
                self.state._restoring_session_camera = False

            if hasattr(self, "_sync_iris_welcome_overlay"):
                self._sync_iris_welcome_overlay()
            if hasattr(self, "_refresh_outer_contour_layers"):
                self._refresh_outer_contour_layers()

            unique_missing = list(dict.fromkeys(missing_paths))
            if unique_missing:
                log_warn(
                    "IRIS-Viewer",
                    "Session",
                    f"Missing path(s) while loading session '{filepath}': {', '.join(unique_missing)}",
                )
                if interactive:
                    QMessageBox.warning(
                        self.control_widget,
                        "Session Loaded With Missing Paths",
                        "Session restored, but the following path(s) were not found:\n\n"
                        + "\n".join(unique_missing),
                    )
            elif interactive:
                QMessageBox.information(
                    self.control_widget,
                    "Session Loaded",
                    f"Session restored from:\n{filepath}",
                )
        except Exception as exc:
            if interactive:
                QMessageBox.critical(
                    self.control_widget,
                    "Error",
                    f"Failed to load session:\n{exc}",
                )
            else:
                log_error("IRIS-Viewer", "Session", f"Failed to load session: {exc}")

    # Artifact QC & Region Exclusion

    _ARTIFACT_ANNOTATIONS_LAYER = "Artifact QC Annotations"
    _ANNOTATED_REGIONS_LAYER = "Annotated Regions Mask"
    _ARTIFACT_EXCLUSION_LAYER = "Artifact Exclusion Mask"

    @staticmethod
    def _qc_face_rgba(hex_color: str, alpha: float = 0.22) -> List[float]:
        try:
            rgb = list(mcolors.to_rgb(hex_color))
        except Exception:
            rgb = [1.0, 1.0, 1.0]
        return [float(rgb[0]), float(rgb[1]), float(rgb[2]), float(alpha)]

    @staticmethod
    def _build_annotated_regions_colormap(region_classes: Any = None) -> Any:
        specs = coerce_region_classes(region_classes)
        color_dict: Dict[Any, List[float]] = {
            None: [0.0, 0.0, 0.0, 0.0],
            0: [0.0, 0.0, 0.0, 0.0],
        }
        for spec in specs:
            try:
                rgb = list(mcolors.to_rgb(spec.color))
            except Exception:
                rgb = [1.0, 1.0, 1.0]
            color_dict[int(spec.class_id)] = [
                float(rgb[0]),
                float(rgb[1]),
                float(rgb[2]),
                1.0,
            ]
        if 4 not in color_dict:
            amber = list(mcolors.to_rgb("#FF9F0A"))
            color_dict[4] = [float(amber[0]), float(amber[1]), float(amber[2]), 1.0]
        if DirectLabelColormap is not None:
            return DirectLabelColormap(color_dict=color_dict)
        return color_dict

    @staticmethod
    def _build_artifact_exclusion_colormap(region_classes: Any = None) -> Any:
        specs = coerce_region_classes(region_classes)
        color_dict: Dict[Any, List[float]] = {
            None: [0.0, 0.0, 0.0, 0.0],
            0: [0.0, 0.0, 0.0, 0.0],
        }
        for spec in specs:
            if spec.is_excluded:
                try:
                    rgb = list(mcolors.to_rgb(spec.color))
                except Exception:
                    rgb = [1.0, 0.23, 0.19]
                color_dict[int(spec.class_id)] = [
                    float(rgb[0]),
                    float(rgb[1]),
                    float(rgb[2]),
                    1.0,
                ]
        if 4 not in color_dict:
            amber = list(mcolors.to_rgb("#FF9F0A"))
            color_dict[4] = [float(amber[0]), float(amber[1]), float(amber[2]), 1.0]
        if DirectLabelColormap is not None:
            return DirectLabelColormap(color_dict=color_dict)
        return color_dict

    def _get_region_class_specs(self) -> List[RegionClassSpec]:
        return coerce_region_classes(getattr(self.state, "region_classes", None))

    def _get_region_color_map(self) -> Dict[str, str]:
        return {spec.name: spec.color for spec in self._get_region_class_specs()}

    def _merge_region_classes_into_state(
        self,
        extra_classes: Any = None,
        *,
        annotations: Any = None,
        sync_panel: bool = True,
    ) -> List[RegionClassSpec]:
        base_specs = self._get_region_class_specs()
        by_name: Dict[str, Dict[str, Any]] = {s.name: s.to_dict() for s in base_specs}

        if extra_classes:
            for spec in coerce_region_classes(extra_classes):
                norm_name = normalize_qc_class_name(spec.name, base_specs)
                if not norm_name or spec.builtin:
                    continue
                if norm_name not in by_name:
                    used_ids = {int(v["class_id"]) for v in by_name.values()}
                    cid = int(spec.class_id)
                    if cid < 4 or cid in used_ids:
                        cid = max(used_ids, default=3) + 1
                    by_name[norm_name] = RegionClassSpec(
                        class_id=cid,
                        name=norm_name,
                        color=spec.color,
                        is_excluded=bool(spec.is_excluded),
                        builtin=False,
                    ).to_dict()

        if annotations:
            cur_specs = coerce_region_classes(list(by_name.values()))
            for entry in annotations:
                if isinstance(entry, ArtifactAnnotation):
                    raw_cls = entry.class_name
                elif isinstance(entry, dict):
                    raw_cls = str(entry.get("qc_class") or entry.get("class_name") or "")
                else:
                    continue
                norm_name = normalize_qc_class_name(raw_cls, cur_specs)
                if norm_name and norm_name not in by_name:
                    used_ids = {int(v["class_id"]) for v in by_name.values()}
                    cid = max(used_ids, default=3) + 1
                    pal_idx = max(0, cid - 4) % len(CUSTOM_COMPARTMENT_PALETTE)
                    by_name[norm_name] = {
                        "class_id": cid,
                        "name": norm_name,
                        "color": CUSTOM_COMPARTMENT_PALETTE[pal_idx],
                        "is_excluded": False,
                        "builtin": False,
                    }
                    cur_specs = coerce_region_classes(list(by_name.values()))

        merged = coerce_region_classes(list(by_name.values()))
        if hasattr(self.state, "region_classes"):
            self.state.region_classes = [s.to_dict() for s in merged]
        if sync_panel:
            ap = getattr(self, "artifact_qc_panel", None)
            if ap is not None and hasattr(ap, "set_region_classes"):
                ap.set_region_classes(
                    getattr(self.state, "region_classes", []),
                    emit=False,
                )
        return merged

    def _on_directory_loaded_artifact_qc(self, dir_path: Union[str, Path]) -> None:
        """Clear per-cohort Artifact QC annotations and masks on new directory load."""
        self._artifact_qc_dir = Path(dir_path) if dir_path else None
        if hasattr(self.state, "exclusion_masks"):
            self.state.exclusion_masks.clear()
        if hasattr(self.state, "artifact_class_maps"):
            self.state.artifact_class_maps.clear()
        if hasattr(self.state, "annotated_region_masks"):
            self.state.annotated_region_masks.clear()
        if hasattr(self.state, "artifact_annotations"):
            self.state.artifact_annotations.clear()

        viewer = getattr(self, "viewer", None)
        if viewer is not None:
            for lyr in list(getattr(viewer, "layers", [])):
                lname = getattr(lyr, "name", "")
                ltype = get_layer_type(lyr)
                lbase = get_layer_base_name(lyr)
                if (
                    lname in (
                        self._ARTIFACT_ANNOTATIONS_LAYER,
                        self._ANNOTATED_REGIONS_LAYER,
                        self._ARTIFACT_EXCLUSION_LAYER,
                    )
                    or ltype in ("artifact_annotations", "annotated_regions", "artifact_exclusion")
                    or lbase in (
                        self._ARTIFACT_ANNOTATIONS_LAYER,
                        self._ANNOTATED_REGIONS_LAYER,
                        self._ARTIFACT_EXCLUSION_LAYER,
                    )
                ):
                    try:
                        viewer.layers.remove(lyr)
                    except Exception:
                        pass
        self._refresh_artifact_qc_summaries()

    def _resolve_active_qc_samples(self) -> List[str]:
        if getattr(self.state, "multi_sample_images", None):
            return list(self.state.multi_sample_images.keys())
        if getattr(self.state, "mosaic_core_slots", None):
            return list(self.state.mosaic_core_slots.keys())
        cur = getattr(self.state, "current_sample_name", None)
        if cur:
            return [cur]
        if getattr(self.state, "raw_image", None) is not None:
            return ["Sample"]
        return []

    def _resolve_sample_shape(self, sample_name: str) -> Optional[Tuple[int, int]]:
        slot = (getattr(self.state, "mosaic_core_slots", None) or {}).get(sample_name)
        if isinstance(slot, dict) and slot.get("h") and slot.get("w"):
            return (int(round(float(slot["h"]))), int(round(float(slot["w"]))))
        candidates = [
            getattr(self.state, "multi_sample_images", {}).get(sample_name),
            (
                getattr(self.state, "raw_image", None)
                if sample_name == getattr(self.state, "current_sample_name", None)
                or sample_name == "Sample"
                else None
            ),
            getattr(self.state, "masks_map", {}).get(sample_name),
            (
                getattr(self.state, "current_mask", None)
                if sample_name == getattr(self.state, "current_sample_name", None)
                else None
            ),
            getattr(self.state, "annotated_region_masks", {}).get(sample_name),
            getattr(self.state, "exclusion_masks", {}).get(sample_name),
        ]
        for arr in candidates:
            if arr is not None and hasattr(arr, "shape") and len(arr.shape) >= 2:
                return (int(arr.shape[-2]), int(arr.shape[-1]))
        return None

    def _get_sample_offset_px(self, sample_name: str) -> Tuple[float, float]:
        mosaic_slots = getattr(self.state, "mosaic_core_slots", None) or {}
        if sample_name in mosaic_slots:
            m_slot = mosaic_slots[sample_name]
            return (
                float(m_slot.get("ty", 0.0)) - float(m_slot.get("origin_y", 0.0)),
                float(m_slot.get("tx", 0.0)) - float(m_slot.get("origin_x", 0.0)),
            )
        if not getattr(self.state, "multi_sample_images", None):
            return (0.0, 0.0)
        bbox_lyr = self._get_bounds_layer_for_sample(sample_name)
        if bbox_lyr is None:
            return (0.0, 0.0)
        scale_val = self._get_scale_val()
        t = tuple(getattr(bbox_lyr, "translate", (0.0, 0.0)))
        ty_w = float(t[-2]) if len(t) >= 2 else 0.0
        tx_w = float(t[-1]) if len(t) >= 2 else 0.0
        return (ty_w / scale_val, tx_w / scale_val)

    def _infer_sample_for_polygon(
        self, poly_yx: np.ndarray
    ) -> Tuple[str, Tuple[float, float]]:
        mosaic_slots = getattr(self.state, "mosaic_core_slots", None) or {}
        if mosaic_slots:
            cy_px = float(np.mean(poly_yx[:, 0]))
            cx_px = float(np.mean(poly_yx[:, 1]))
            for sn, m_slot in mosaic_slots.items():
                ty = float(m_slot.get("ty", 0.0))
                tx = float(m_slot.get("tx", 0.0))
                h = float(m_slot.get("h", 0.0))
                w = float(m_slot.get("w", 0.0))
                if ty <= cy_px <= ty + h and tx <= cx_px <= tx + w:
                    return sn, self._get_sample_offset_px(sn)
            cur_m = getattr(self.state, "current_sample_name", None)
            if cur_m not in mosaic_slots:
                cur_m = next(iter(mosaic_slots))
            return cur_m, self._get_sample_offset_px(cur_m)
        if not getattr(self.state, "multi_sample_images", None):
            sn = getattr(self.state, "current_sample_name", None) or "Sample"
            return sn, (0.0, 0.0)

        scale_val = self._get_scale_val()
        cy_px = float(np.mean(poly_yx[:, 0]))
        cx_px = float(np.mean(poly_yx[:, 1]))
        cy_w = cy_px * scale_val
        cx_w = cx_px * scale_val

        for sn in self.state.multi_sample_images:
            bbox_lyr = self._get_bounds_layer_for_sample(sn)
            if bbox_lyr is None:
                continue
            t = tuple(getattr(bbox_lyr, "translate", (0.0, 0.0)))
            ty_w = float(t[-2]) if len(t) >= 2 else 0.0
            tx_w = float(t[-1]) if len(t) >= 2 else 0.0
            data = getattr(bbox_lyr, "data", None)
            if not data:
                continue
            pts = np.asarray(data[0], dtype=float)
            if pts.ndim == 2 and pts.shape[0] >= 2 and pts.shape[1] >= 2:
                y_min = float(np.min(pts[:, -2])) * scale_val + ty_w
                y_max = float(np.max(pts[:, -2])) * scale_val + ty_w
                x_min = float(np.min(pts[:, -1])) * scale_val + tx_w
                x_max = float(np.max(pts[:, -1])) * scale_val + tx_w
                if y_min <= cy_w <= y_max and x_min <= cx_w <= x_max:
                    return sn, (ty_w / scale_val, tx_w / scale_val)

        cur = getattr(self.state, "current_sample_name", None)
        if cur not in self.state.multi_sample_images:
            cur = next(iter(self.state.multi_sample_images))
        return cur, self._get_sample_offset_px(cur)

    def _get_or_create_artifact_annotations_layer(self, *, focus: bool = False) -> Any:
        viewer = getattr(self, "viewer", None)
        if viewer is None:
            return None
        specs = self._get_region_class_specs()
        choices = [s.name for s in specs] or list(QC_CLASSES)
        ap = getattr(self, "artifact_qc_panel", None)
        raw_active = (
            ap.get_active_qc_class()
            if ap is not None and hasattr(ap, "get_active_qc_class")
            else QC_CLASS_VALID
        )
        active_cls = normalize_qc_class_name(raw_active, specs)
        if active_cls not in choices:
            active_cls = choices[0]

        if self._ARTIFACT_ANNOTATIONS_LAYER in viewer.layers:
            lyr = viewer.layers[self._ARTIFACT_ANNOTATIONS_LAYER]
            try:
                lyr.property_choices = {"qc_class": choices}
            except Exception:
                pass
        else:
            scale_val = self._get_scale_val()
            lyr = viewer.add_shapes(
                name=self._ARTIFACT_ANNOTATIONS_LAYER,
                properties={"qc_class": np.array([], dtype=object)},
                property_choices={"qc_class": choices},
                edge_width=2,
                opacity=0.85,
                scale=(scale_val, scale_val),
                metadata={
                    "layer_type": "artifact_annotations",
                    "base_name": self._ARTIFACT_ANNOTATIONS_LAYER,
                },
            )
            self._bring_layer_to_top(lyr)

        if id(lyr) not in self._bound_artifact_shapes_layers:
            events = getattr(lyr, "events", None)
            data_ev = getattr(events, "data", None)
            if data_ev is not None and hasattr(data_ev, "connect"):
                data_ev.connect(self._on_artifact_shapes_data_changed)
                self._bound_artifact_shapes_layers.add(id(lyr))

        self._apply_artifact_shapes_active_class(lyr, active_cls)
        if focus:
            lyr.visible = True
            try:
                viewer.layers.selection.active = lyr
            except Exception:
                pass
            lw = getattr(self, "legend_widget", None)
            if lw is not None and hasattr(lw, "set_active_layer"):
                lw.set_active_layer(lyr)
        return lyr

    def _apply_artifact_shapes_active_class(self, lyr: Any, qc_class: str) -> None:
        if lyr is None:
            return
        specs = self._get_region_class_specs()
        norm_cls = normalize_qc_class_name(qc_class, specs) or QC_CLASS_VALID
        color_map = {s.name: s.color for s in specs}
        hex_c = color_map.get(norm_cls, QC_CLASS_COLORS.get(norm_cls, "#FFFFFF"))
        try:
            lyr.current_properties = {"qc_class": norm_cls}
        except Exception:
            pass
        try:
            lyr.current_edge_color = hex_c
            lyr.current_face_color = self._qc_face_rgba(hex_c)
        except Exception:
            pass

    def _on_artifact_shapes_data_changed(self, event: Any = None) -> None:
        if self._syncing_artifact_shapes:
            return
        action = str(getattr(event, "action", "") or "").lower()
        if action in ("adding", "removing", "changing"):
            return
        self._sync_annotations_from_layer()

    def _sync_annotations_from_layer(self, lyr: Any = None) -> None:
        viewer = getattr(self, "viewer", None)
        if lyr is None:
            if viewer is None or self._ARTIFACT_ANNOTATIONS_LAYER not in viewer.layers:
                return
            lyr = viewer.layers[self._ARTIFACT_ANNOTATIONS_LAYER]

        if self._syncing_artifact_shapes:
            return

        specs = self._get_region_class_specs()
        valid_names = {s.name for s in specs}
        color_map = {s.name: s.color for s in specs}
        affected_samples: set[str] = set()

        self._syncing_artifact_shapes = True
        try:
            shapes = list(getattr(lyr, "data", []) or [])
            props = getattr(lyr, "properties", None) or {}
            raw_classes = list(props.get("qc_class", [])) if isinstance(props, dict) else []
            ap = getattr(self, "artifact_qc_panel", None)
            curr_props = getattr(lyr, "current_properties", None)
            curr_qc_raw = (
                curr_props.get("qc_class") if isinstance(curr_props, dict) else None
            )
            if isinstance(curr_qc_raw, (list, tuple, np.ndarray)) and len(curr_qc_raw) > 0:
                curr_qc_val = normalize_qc_class_name(str(curr_qc_raw[0]), specs)
            elif curr_qc_raw is not None:
                curr_qc_val = normalize_qc_class_name(str(curr_qc_raw), specs)
            else:
                curr_qc_val = ""
            if curr_qc_val in valid_names:
                default_cls = curr_qc_val
            elif ap is not None and hasattr(ap, "get_active_qc_class"):
                default_cls = normalize_qc_class_name(ap.get_active_qc_class(), specs)
            else:
                default_cls = QC_CLASS_VALID
            if default_cls not in valid_names:
                default_cls = QC_CLASS_VALID

            resolved_classes: List[str] = []
            valid_polys: List[np.ndarray] = []
            for idx, poly in enumerate(shapes):
                arr = np.asarray(poly, dtype=np.float64)
                if arr.ndim != 2 or arr.shape[0] < 1 or arr.shape[1] < 2:
                    continue
                cand_cls = (
                    normalize_qc_class_name(str(raw_classes[idx]), specs)
                    if idx < len(raw_classes)
                    else ""
                )
                cls_val = cand_cls if cand_cls in valid_names else default_cls
                resolved_classes.append(cls_val)
                valid_polys.append(arr[:, -2:])

            if [str(x) for x in raw_classes] != resolved_classes:
                try:
                    lyr.properties = {"qc_class": np.array(resolved_classes, dtype=object)}
                    self._apply_artifact_shapes_active_class(lyr, default_cls)
                except Exception:
                    pass
            if valid_polys:
                try:
                    lyr.edge_color = [color_map.get(c, "#FFFFFF") for c in resolved_classes]
                    lyr.face_color = [
                        self._qc_face_rgba(color_map.get(c, "#FFFFFF"))
                        for c in resolved_classes
                    ]
                except Exception:
                    pass

            multi_keys = list(
                getattr(self.state, "multi_sample_images", {}).keys()
                or getattr(self.state, "mosaic_core_slots", {}).keys()
            )
            if multi_keys:
                for sn in multi_keys:
                    if sn in self.state.artifact_annotations:
                        affected_samples.add(sn)
                    self.state.artifact_annotations.pop(sn, None)
            else:
                active_sn = getattr(self.state, "current_sample_name", None) or "Sample"
                if active_sn in self.state.artifact_annotations:
                    affected_samples.add(active_sn)
                self.state.artifact_annotations.pop(active_sn, None)

            for poly_yx, cls_name in zip(valid_polys, resolved_classes):
                sn, (ty_px, tx_px) = self._infer_sample_for_polygon(poly_yx)
                local_poly = poly_yx.copy()
                local_poly[:, 0] -= ty_px
                local_poly[:, 1] -= tx_px
                self.state.artifact_annotations.setdefault(sn, []).append(
                    {
                        "sample_name": sn,
                        "qc_class": cls_name,
                        "class_name": cls_name,
                        "polygon_yx": local_poly,
                    }
                )
                affected_samples.add(sn)
        finally:
            self._syncing_artifact_shapes = False

        specs_dicts = [s.to_dict() for s in specs]
        for sn in affected_samples:
            mask_root = self._resolve_mask_root(sn)
            if mask_root is None:
                continue
            sn_anns = self.state.artifact_annotations.get(sn, [])
            existing_ann_file = Path(mask_root) / str(sn) / REGION_ANNOTATIONS_FILENAME
            if sn_anns or existing_ann_file.is_file():
                try:
                    save_region_annotations_for_sample(
                        mask_root, sn, sn_anns, region_classes=specs_dicts
                    )
                except Exception:
                    pass

        self._refresh_artifact_qc_summaries()

    def _normalize_annotation_record(
        self, sample_name: str, entry: Any
    ) -> Optional[ArtifactAnnotation]:
        specs = self._get_region_class_specs()
        if isinstance(entry, ArtifactAnnotation):
            raw_cls = entry.class_name
            poly = np.asarray(entry.polygon_yx, dtype=np.float64)
            sn = entry.sample_name or sample_name
        elif isinstance(entry, dict):
            raw_cls = str(entry.get("qc_class") or entry.get("class_name") or "")
            poly = np.asarray(entry.get("polygon_yx"), dtype=np.float64)
            sn = str(entry.get("sample_name") or sample_name)
        else:
            return None

        cls_name = normalize_qc_class_name(raw_cls, specs)
        if not cls_name:
            return None
        if poly.ndim != 2 or poly.shape[0] < 1 or poly.shape[1] < 2:
            return None
        return ArtifactAnnotation(sample_name=sn, class_name=cls_name, polygon_yx=poly[:, -2:])

    def _sync_artifact_shapes_layer_from_state(self) -> None:
        viewer = getattr(self, "viewer", None)
        if viewer is None:
            self._refresh_artifact_qc_summaries()
            return

        active_samples = self._resolve_active_qc_samples()
        raw_all_entries: List[Any] = []
        for sn in active_samples:
            raw_all_entries.extend(self.state.artifact_annotations.get(sn, []))
        if raw_all_entries:
            self._merge_region_classes_into_state(annotations=raw_all_entries, sync_panel=True)

        color_map = self._get_region_color_map()
        polys: List[np.ndarray] = []
        classes: List[str] = []
        for sn in active_samples:
            ty_px, tx_px = self._get_sample_offset_px(sn)
            for entry in self.state.artifact_annotations.get(sn, []):
                ann = self._normalize_annotation_record(sn, entry)
                if ann is None:
                    continue
                shifted = ann.polygon_yx.copy()
                shifted[:, 0] += ty_px
                shifted[:, 1] += tx_px
                polys.append(shifted)
                classes.append(ann.class_name)

        has_layer = self._ARTIFACT_ANNOTATIONS_LAYER in viewer.layers
        if not polys and not has_layer:
            self._refresh_artifact_qc_summaries()
            return

        lyr = self._get_or_create_artifact_annotations_layer(focus=False)
        if lyr is None:
            self._refresh_artifact_qc_summaries()
            return

        self._syncing_artifact_shapes = True
        try:
            lyr.data = []
            try:
                lyr.properties = {"qc_class": np.array([], dtype=object)}
            except Exception:
                pass
            if polys:
                lyr.add(polys, shape_type=["polygon"] * len(polys))
                try:
                    lyr.properties = {"qc_class": np.array(classes, dtype=object)}
                    lyr.edge_color = [color_map.get(c, "#FFFFFF") for c in classes]
                    lyr.face_color = [
                        self._qc_face_rgba(color_map.get(c, "#FFFFFF")) for c in classes
                    ]
                except Exception:
                    pass
        finally:
            self._syncing_artifact_shapes = False

        self._refresh_artifact_qc_summaries()

    def _on_region_classes_changed(self, classes_list: Any) -> None:
        specs = coerce_region_classes(classes_list)
        if hasattr(self.state, "region_classes"):
            self.state.region_classes = [s.to_dict() for s in specs]

        choices = [s.name for s in specs]
        color_map = {s.name: s.color for s in specs}
        valid_set = set(choices)

        viewer = getattr(self, "viewer", None)
        if viewer is not None:
            if self._ARTIFACT_ANNOTATIONS_LAYER in viewer.layers:
                lyr = viewer.layers[self._ARTIFACT_ANNOTATIONS_LAYER]
                self._syncing_artifact_shapes = True
                try:
                    try:
                        lyr.property_choices = {"qc_class": choices}
                    except Exception:
                        pass
                    shapes = list(getattr(lyr, "data", []) or [])
                    props = getattr(lyr, "properties", None) or {}
                    raw_cls = list(props.get("qc_class", [])) if isinstance(props, dict) else []
                    ap = getattr(self, "artifact_qc_panel", None)
                    active_cls = (
                        normalize_qc_class_name(ap.get_active_qc_class(), specs)
                        if ap is not None and hasattr(ap, "get_active_qc_class")
                        else QC_CLASS_VALID
                    )
                    if active_cls not in valid_set:
                        active_cls = choices[0] if choices else QC_CLASS_VALID
                    resolved: List[str] = []
                    for idx in range(len(shapes)):
                        c_name = (
                            normalize_qc_class_name(str(raw_cls[idx]), specs)
                            if idx < len(raw_cls)
                            else ""
                        )
                        resolved.append(c_name if c_name in valid_set else active_cls)
                    if shapes:
                        try:
                            lyr.properties = {"qc_class": np.array(resolved, dtype=object)}
                            lyr.edge_color = [color_map.get(c, "#FFFFFF") for c in resolved]
                            lyr.face_color = [
                                self._qc_face_rgba(color_map.get(c, "#FFFFFF"))
                                for c in resolved
                            ]
                        except Exception:
                            pass
                    self._apply_artifact_shapes_active_class(lyr, active_cls)
                finally:
                    self._syncing_artifact_shapes = False

            ann_cmap = self._build_annotated_regions_colormap(
                getattr(self.state, "region_classes", None)
            )
            excl_cmap = self._build_artifact_exclusion_colormap(
                getattr(self.state, "region_classes", None)
            )
            for lyr in getattr(viewer, "layers", []):
                ltype = get_layer_type(lyr)
                lbase = get_layer_base_name(lyr)
                if ltype == "annotated_regions" or lbase == self._ANNOTATED_REGIONS_LAYER:
                    try:
                        if DirectLabelColormap is not None:
                            lyr.colormap = ann_cmap
                        else:
                            lyr.color = ann_cmap
                    except Exception:
                        pass
                elif ltype == "artifact_exclusion" or lbase == self._ARTIFACT_EXCLUSION_LAYER:
                    try:
                        if DirectLabelColormap is not None:
                            lyr.colormap = excl_cmap
                        else:
                            lyr.color = excl_cmap
                    except Exception:
                        pass

        self._refresh_artifact_qc_summaries()

    def _register_region_layer_in_legend(
        self,
        sample_name: str,
        lyr: Any,
        base_name: str,
    ) -> None:
        lw = getattr(self, "legend_widget", None)
        if lw is None:
            return
        entries = getattr(self, "added_legend_entries", None)
        if not isinstance(entries, set) or base_name not in entries:
            add_seg_fn = getattr(lw, "add_segmentation_row", None) or getattr(
                lw, "add_seg_row", None
            )
            if callable(add_seg_fn):
                add_seg_fn(
                    lyr,
                    base_name,
                    "#888888",
                    layer_type="labels",
                )
            if isinstance(entries, set):
                entries.add(base_name)
        elif hasattr(lw, "register_sample_mask_layer"):
            lw.register_sample_mask_layer(
                sample_name,
                lyr,
                base_name,
                "#888888",
                layer_type="labels",
            )

    def _upsert_annotated_regions_layer(
        self,
        sample_name: str,
        annotated_mask: Optional[np.ndarray],
        *,
        default_visible: bool = False,
    ) -> Any:
        viewer = getattr(self, "viewer", None)
        if viewer is None or annotated_mask is None:
            return None

        disp = np.asarray(annotated_mask, dtype=np.uint8)
        if disp.size == 0 or not np.any(disp > 0):
            return None

        scale_val = self._get_scale_val()
        ty_px, tx_px = self._get_sample_offset_px(sample_name)
        translate = (float(ty_px) * scale_val, float(tx_px) * scale_val)
        cmap = self._build_annotated_regions_colormap(
            getattr(self.state, "region_classes", None)
        )

        is_multi = bool(
            getattr(self.state, "multi_sample_images", None)
            or getattr(self.state, "mosaic_core_slots", None)
        )
        layer_name = (
            f"{self._ANNOTATED_REGIONS_LAYER} - {sample_name}"
            if is_multi
            else self._ANNOTATED_REGIONS_LAYER
        )

        target_lyr = None
        for cand in viewer.layers:
            if get_layer_base_name(cand) != self._ANNOTATED_REGIONS_LAYER:
                continue
            cand_sn = get_layer_sample_name(cand)
            if not is_multi or cand_sn in (sample_name, None):
                target_lyr = cand
                break

        meta = {
            "sample_name": sample_name,
            "layer_type": "annotated_regions",
            "base_name": self._ANNOTATED_REGIONS_LAYER,
            "selection_scope": "global",
        }

        if target_lyr is not None:
            ViewerController._assign_labels_layer_data(target_lyr, disp)
            if getattr(target_lyr, "name", "") != layer_name:
                try:
                    target_lyr.name = layer_name
                except Exception:
                    pass
            target_lyr.scale = (scale_val, scale_val)
            target_lyr.translate = translate
            target_lyr.opacity = 0.45
            if default_visible:
                target_lyr.visible = True
            try:
                if DirectLabelColormap is not None:
                    target_lyr.colormap = cmap
                else:
                    target_lyr.color = cmap
            except Exception:
                pass
            try:
                target_lyr.contour = 0
            except Exception:
                pass
            if isinstance(getattr(target_lyr, "metadata", None), dict):
                target_lyr.metadata.update(meta)
            self._bring_layer_to_top(target_lyr)
            lyr = target_lyr
        else:
            kwargs: Dict[str, Any] = {
                "name": layer_name,
                "opacity": 0.45,
                "visible": bool(default_visible),
                "scale": (scale_val, scale_val),
                "translate": translate,
                "metadata": meta,
            }
            if DirectLabelColormap is not None:
                kwargs["colormap"] = cmap
            else:
                kwargs["color"] = cmap
            lbl_data, lbl_kwargs = _labels_layer_args(disp, kwargs, multiscale_threshold=16384)
            lyr = viewer.add_labels(lbl_data, **lbl_kwargs)
            try:
                lyr.contour = 0
            except Exception:
                pass
            self._bring_layer_to_top(lyr)

        sl = self.state.sample_layers_map.setdefault(sample_name, [])
        if lyr not in sl:
            sl.append(lyr)

        self._register_region_layer_in_legend(sample_name, lyr, self._ANNOTATED_REGIONS_LAYER)
        return lyr

    def _remove_sample_exclusion_layer(self, sample_name: str) -> None:
        viewer = getattr(self, "viewer", None)
        is_multi = bool(
            getattr(self.state, "multi_sample_images", None)
            or getattr(self.state, "mosaic_core_slots", None)
        )
        removed_any = False
        if viewer is not None:
            for lyr in list(getattr(viewer, "layers", [])):
                if get_layer_base_name(lyr) != self._ARTIFACT_EXCLUSION_LAYER:
                    continue
                l_sn = get_layer_sample_name(lyr)
                if not is_multi or l_sn in (sample_name, None):
                    try:
                        viewer.layers.remove(lyr)
                        removed_any = True
                    except Exception:
                        pass
                    if l_sn and l_sn in self.state.sample_layers_map:
                        self.state.sample_layers_map[l_sn] = [
                            x for x in self.state.sample_layers_map[l_sn] if x is not lyr
                        ]
        if not removed_any:
            return

        lw = getattr(self, "legend_widget", None)
        if lw is not None:
            has_remaining = (
                any(
                    get_layer_base_name(lyr) == self._ARTIFACT_EXCLUSION_LAYER
                    for lyr in getattr(viewer, "layers", [])
                )
                if viewer is not None
                else False
            )
            if not has_remaining:
                if hasattr(lw, "remove_row"):
                    lw.remove_row(self._ARTIFACT_EXCLUSION_LAYER)
                if isinstance(getattr(self, "added_legend_entries", None), set):
                    self.added_legend_entries.discard(self._ARTIFACT_EXCLUSION_LAYER)
            elif hasattr(lw, "sample_group_widgets") and sample_name in lw.sample_group_widgets:
                sg = lw.sample_group_widgets[sample_name]
                child_row = sg.child_rows.pop(self._ARTIFACT_EXCLUSION_LAYER, None)
                if child_row is not None:
                    sg.body_layout.removeWidget(child_row)
                    child_row.hide()
                    child_row.setParent(None)
                    child_row.deleteLater()
                sg.child_layers.pop(self._ARTIFACT_EXCLUSION_LAYER, None)
                sg.refresh_master_state()
                if hasattr(lw, "_refresh_tier1_seg_checkboxes"):
                    lw._refresh_tier1_seg_checkboxes(only_name=self._ARTIFACT_EXCLUSION_LAYER)

    def _upsert_artifact_exclusion_layer(
        self,
        sample_name: str,
        class_map: Optional[np.ndarray],
        exclusion_mask: Optional[np.ndarray] = None,
        *,
        default_visible: bool = True,
    ) -> Any:
        viewer = getattr(self, "viewer", None)
        if viewer is None:
            return None

        if class_map is not None:
            disp = np.asarray(class_map, dtype=np.uint8).copy()
            if exclusion_mask is not None:
                excl_b = np.asarray(exclusion_mask) > 0
                disp = np.where((disp == 0) & excl_b, np.uint8(2), disp)
        elif exclusion_mask is not None:
            disp = np.where(
                np.asarray(exclusion_mask) > 0, np.uint8(2), np.uint8(0)
            ).astype(np.uint8)
        else:
            self._remove_sample_exclusion_layer(sample_name)
            return None

        if disp.size == 0 or not np.any(disp > 0):
            self._remove_sample_exclusion_layer(sample_name)
            return None

        scale_val = self._get_scale_val()
        ty_px, tx_px = self._get_sample_offset_px(sample_name)
        translate = (float(ty_px) * scale_val, float(tx_px) * scale_val)
        cmap = self._build_artifact_exclusion_colormap(
            getattr(self.state, "region_classes", None)
        )

        is_multi = bool(
            getattr(self.state, "multi_sample_images", None)
            or getattr(self.state, "mosaic_core_slots", None)
        )
        layer_name = (
            f"{self._ARTIFACT_EXCLUSION_LAYER} - {sample_name}"
            if is_multi
            else self._ARTIFACT_EXCLUSION_LAYER
        )
        target_lyr = None
        for cand in viewer.layers:
            if get_layer_base_name(cand) != self._ARTIFACT_EXCLUSION_LAYER:
                continue
            cand_sn = get_layer_sample_name(cand)
            if not is_multi or cand_sn in (sample_name, None):
                target_lyr = cand
                break

        meta = {
            "sample_name": sample_name,
            "layer_type": "artifact_exclusion",
            "base_name": self._ARTIFACT_EXCLUSION_LAYER,
            "selection_scope": "global",
        }

        if target_lyr is not None:
            ViewerController._assign_labels_layer_data(target_lyr, disp)
            if getattr(target_lyr, "name", "") != layer_name:
                try:
                    target_lyr.name = layer_name
                except Exception:
                    pass
            target_lyr.scale = (scale_val, scale_val)
            target_lyr.translate = translate
            target_lyr.opacity = 0.45
            target_lyr.visible = bool(default_visible)
            try:
                if DirectLabelColormap is not None:
                    target_lyr.colormap = cmap
                else:
                    target_lyr.color = cmap
            except Exception:
                pass
            try:
                target_lyr.contour = 0
            except Exception:
                pass
            if isinstance(getattr(target_lyr, "metadata", None), dict):
                target_lyr.metadata.update(meta)
            self._bring_layer_to_top(target_lyr)
            lyr = target_lyr
        else:
            kwargs: Dict[str, Any] = {
                "name": layer_name,
                "opacity": 0.45,
                "visible": bool(default_visible),
                "scale": (scale_val, scale_val),
                "translate": translate,
                "metadata": meta,
            }
            if DirectLabelColormap is not None:
                kwargs["colormap"] = cmap
            else:
                kwargs["color"] = cmap
            lbl_data, lbl_kwargs = _labels_layer_args(disp, kwargs, multiscale_threshold=16384)
            lyr = viewer.add_labels(lbl_data, **lbl_kwargs)
            try:
                lyr.contour = 0
            except Exception:
                pass
            self._bring_layer_to_top(lyr)

        sl = self.state.sample_layers_map.setdefault(sample_name, [])
        if lyr not in sl:
            sl.append(lyr)

        self._register_region_layer_in_legend(sample_name, lyr, self._ARTIFACT_EXCLUSION_LAYER)
        return lyr

    def _set_artifact_annotations_visible(self, visible: bool) -> None:
        viewer = getattr(self, "viewer", None)
        if viewer is None:
            return
        for lyr in getattr(viewer, "layers", []):
            if (
                getattr(lyr, "name", "") == self._ARTIFACT_ANNOTATIONS_LAYER
                or get_layer_type(lyr) == "artifact_annotations"
                or get_layer_base_name(lyr) == self._ARTIFACT_ANNOTATIONS_LAYER
            ):
                try:
                    lyr.visible = bool(visible)
                except Exception:
                    pass

    def _refresh_artifact_qc_summaries(self) -> None:
        ap = getattr(self, "artifact_qc_panel", None)
        if ap is None:
            return

        specs = self._get_region_class_specs()
        counts_by_class: Dict[str, int] = {s.name: 0 for s in specs}
        n_ann_samples = 0
        for sn, entries in getattr(self.state, "artifact_annotations", {}).items():
            valid_here = 0
            for entry in entries:
                ann = self._normalize_annotation_record(sn, entry)
                if ann is not None:
                    counts_by_class[ann.class_name] = counts_by_class.get(ann.class_name, 0) + 1
                    valid_here += 1
            if valid_here > 0:
                n_ann_samples += 1
        if hasattr(ap, "update_annotation_summary"):
            ap.update_annotation_summary(counts_by_class, n_ann_samples)

        ann_masks = getattr(self.state, "annotated_region_masks", {}) or {}
        nonempty_ann = {
            sn: arr for sn, arr in ann_masks.items() if arr is not None and np.any(np.asarray(arr) > 0)
        }
        if hasattr(ap, "update_regions_summary"):
            if not nonempty_ann:
                ap.update_regions_summary("Annotated Regions: None", active=False)
            else:
                cur = getattr(self.state, "current_sample_name", None)
                show_sn = cur if cur in nonempty_ann else next(iter(nonempty_ann))
                ann_arr = np.asarray(nonempty_ann[show_sn]) > 0
                pct_ann = (
                    (100.0 * float(np.count_nonzero(ann_arr)) / float(ann_arr.size))
                    if ann_arr.size > 0
                    else 0.0
                )
                ap.update_regions_summary(
                    f"Annotated Regions: {len(nonempty_ann)} sample(s) | "
                    f"{show_sn}: {pct_ann:.1f}% labeled",
                    active=True,
                )

        excl_map = getattr(self.state, "exclusion_masks", {}) or {}
        active_excl_map = {
            sn: arr for sn, arr in excl_map.items() if arr is not None and np.any(np.asarray(arr) > 0)
        }
        if not active_excl_map:
            if hasattr(ap, "update_exclusion_summary"):
                ap.update_exclusion_summary("Exclusion: None active", active=False)
            return

        apply_flag = bool(getattr(self.state, "apply_artifact_exclusion", True))
        cur = getattr(self.state, "current_sample_name", None)
        show_sn = cur if cur in active_excl_map else next(iter(active_excl_map))
        arr = np.asarray(active_excl_map[show_sn]) > 0
        pct = (100.0 * float(np.count_nonzero(arr)) / float(arr.size)) if arr.size > 0 else 0.0
        state_lbl = "active" if apply_flag else "paused"
        if hasattr(ap, "update_exclusion_summary"):
            ap.update_exclusion_summary(
                f"Exclusion ({state_lbl}): {len(active_excl_map)} sample(s) | "
                f"{show_sn}: {pct:.1f}% excluded",
                active=apply_flag,
            )

    def _autoload_sample_artifact_qc_from_disk(self, sample_name: str) -> None:
        img_dir = getattr(self.state, "image_dir", None)
        if img_dir is None and sample_name in getattr(self.state, "file_map", {}):
            img_dir = Path(self.state.file_map[sample_name]).parent
        mask_root = getattr(self.state, "saved_masks_dir", None)
        raw_bdir = getattr(self.state, "session_bundle_dir", None)
        bundle_mask_root = (
            Path(raw_bdir) / "iris_masks"
            if raw_bdir is not None and (Path(raw_bdir) / "iris_masks").is_dir()
            else None
        )
        if img_dir is None and mask_root is None and bundle_mask_root is None:
            return

        fallback_dir = (
            Path(self.state.file_map[sample_name]).parent
            if mask_root is None
            and sample_name in getattr(self.state, "file_map", {})
            and Path(self.state.file_map[sample_name]).parent != img_dir
            else None
        )

        loaded_classes: List[Dict[str, Any]] = []
        loaded_anns: List[Dict[str, Any]] = []
        if not self.state.artifact_annotations.get(sample_name):
            try:
                loaded_anns, ann_cls = load_region_annotations_for_sample(
                    img_dir, sample_name, mask_root=mask_root
                )
                if not loaded_anns and not ann_cls and bundle_mask_root is not None:
                    loaded_anns, ann_cls = load_region_annotations_for_sample(
                        img_dir, sample_name, mask_root=bundle_mask_root
                    )
                if not loaded_anns and not ann_cls and fallback_dir is not None:
                    loaded_anns, ann_cls = load_region_annotations_for_sample(
                        fallback_dir,
                        sample_name,
                        mask_root=get_default_mask_root(fallback_dir),
                    )
                if ann_cls:
                    loaded_classes.extend(ann_cls)
            except Exception:
                loaded_anns = []

        if (
            hasattr(self.state, "annotated_region_masks")
            and self.state.annotated_region_masks.get(sample_name) is None
        ):
            try:
                loaded_ann_mask, mask_cls = load_annotated_regions_mask_for_sample(
                    img_dir, sample_name, mask_root=mask_root
                )
                if loaded_ann_mask is None and bundle_mask_root is not None:
                    loaded_ann_mask, mask_cls = load_annotated_regions_mask_for_sample(
                        img_dir, sample_name, mask_root=bundle_mask_root
                    )
                if loaded_ann_mask is None and fallback_dir is not None:
                    loaded_ann_mask, mask_cls = load_annotated_regions_mask_for_sample(
                        fallback_dir,
                        sample_name,
                        mask_root=get_default_mask_root(fallback_dir),
                    )
                if mask_cls:
                    loaded_classes.extend(mask_cls)
                if loaded_ann_mask is not None:
                    self.state.annotated_region_masks[sample_name] = loaded_ann_mask
            except Exception:
                pass

        if self.state.exclusion_masks.get(sample_name) is None:
            try:
                loaded_excl, loaded_cls = load_exclusion_mask_for_sample(
                    img_dir, sample_name, mask_root=mask_root
                )
                if loaded_excl is None and bundle_mask_root is not None:
                    loaded_excl, loaded_cls = load_exclusion_mask_for_sample(
                        img_dir, sample_name, mask_root=bundle_mask_root
                    )
                if loaded_excl is None and fallback_dir is not None:
                    loaded_excl, loaded_cls = load_exclusion_mask_for_sample(
                        fallback_dir,
                        sample_name,
                        mask_root=get_default_mask_root(fallback_dir),
                    )
                if loaded_excl is not None:
                    self.state.exclusion_masks[sample_name] = loaded_excl
                    if loaded_cls is not None:
                        self.state.artifact_class_maps[sample_name] = loaded_cls
            except Exception:
                pass

        if loaded_classes or loaded_anns:
            self._merge_region_classes_into_state(
                loaded_classes, annotations=loaded_anns, sync_panel=True
            )

        if loaded_anns:
            norm_list: List[Dict[str, Any]] = []
            for entry in loaded_anns:
                ann = self._normalize_annotation_record(sample_name, entry)
                if ann is None:
                    continue
                norm_list.append(
                    {
                        "sample_name": ann.sample_name,
                        "qc_class": ann.class_name,
                        "class_name": ann.class_name,
                        "polygon_yx": ann.polygon_yx,
                    }
                )
            if norm_list:
                self.state.artifact_annotations[sample_name] = norm_list

    def _sync_artifact_qc_canvas_for_sample(self, sample_name: str) -> None:
        self._autoload_sample_artifact_qc_from_disk(sample_name)
        self._sync_artifact_shapes_layer_from_state()

        ann_mask = getattr(self.state, "annotated_region_masks", {}).get(sample_name)
        excl_mask = self.state.exclusion_masks.get(sample_name)
        class_map = self.state.artifact_class_maps.get(sample_name)

        if ann_mask is not None:
            self._upsert_annotated_regions_layer(sample_name, ann_mask, default_visible=False)
        if excl_mask is not None or class_map is not None:
            self._upsert_artifact_exclusion_layer(
                sample_name, class_map, excl_mask, default_visible=True
            )

        has_raster_masks = (
            ann_mask is not None and np.any(np.asarray(ann_mask) > 0)
        ) or (excl_mask is not None and np.any(np.asarray(excl_mask) > 0))
        if has_raster_masks:
            self._set_artifact_annotations_visible(False)
        elif self.state.artifact_annotations.get(sample_name):
            self._set_artifact_annotations_visible(True)

        self._refresh_artifact_qc_summaries()

    def _sync_artifact_qc_canvas_multi(self) -> None:
        multi_samples = list(
            getattr(self.state, "multi_sample_images", {}).keys()
            or getattr(self.state, "mosaic_core_slots", {}).keys()
        )
        for sn in multi_samples:
            self._autoload_sample_artifact_qc_from_disk(sn)

        self._sync_artifact_shapes_layer_from_state()

        any_raster = False
        any_anns = False
        for sn in multi_samples:
            ann_mask = getattr(self.state, "annotated_region_masks", {}).get(sn)
            excl_mask = self.state.exclusion_masks.get(sn)
            class_map = self.state.artifact_class_maps.get(sn)
            if ann_mask is not None:
                self._upsert_annotated_regions_layer(sn, ann_mask, default_visible=False)
                if np.any(np.asarray(ann_mask) > 0):
                    any_raster = True
            if excl_mask is not None or class_map is not None:
                self._upsert_artifact_exclusion_layer(
                    sn, class_map, excl_mask, default_visible=True
                )
                if excl_mask is not None and np.any(np.asarray(excl_mask) > 0):
                    any_raster = True
            if self.state.artifact_annotations.get(sn):
                any_anns = True

        if any_raster:
            self._set_artifact_annotations_visible(False)
        elif any_anns:
            self._set_artifact_annotations_visible(True)

        self._refresh_artifact_qc_summaries()

    def _on_artifact_annotation_tool_requested(self, tool_mode: str, qc_class: str) -> None:
        specs = self._get_region_class_specs()
        norm_cls = normalize_qc_class_name(qc_class, specs)
        valid_names = {s.name for s in specs}
        ap = getattr(self, "artifact_qc_panel", None)
        if ap is not None and norm_cls in valid_names:
            ap._active_qc_class = norm_cls
        lyr = self._get_or_create_artifact_annotations_layer(focus=True)
        if lyr is None:
            return
        lyr.visible = True
        self._bring_layer_to_top(lyr)
        self._apply_artifact_shapes_active_class(lyr, norm_cls or qc_class)
        try:
            lyr.mode = tool_mode
        except Exception:
            fallback = "add_polygon" if tool_mode == "add_polygon_lasso" else "select"
            try:
                lyr.mode = fallback
            except Exception:
                pass

    def _on_delete_selected_artifact_annotations(self) -> None:
        viewer = getattr(self, "viewer", None)
        if viewer is None or self._ARTIFACT_ANNOTATIONS_LAYER not in viewer.layers:
            return
        lyr = viewer.layers[self._ARTIFACT_ANNOTATIONS_LAYER]
        if getattr(lyr, "selected_data", None):
            try:
                lyr.remove_selected()
            except Exception:
                pass
            self._sync_annotations_from_layer(lyr)

    def _on_clear_artifact_annotations(self) -> None:
        active_samples = self._resolve_active_qc_samples()
        cleared_samples = (
            list(active_samples)
            if active_samples
            else list(getattr(self.state, "artifact_annotations", {}).keys())
        )
        if active_samples:
            for sn in active_samples:
                self.state.artifact_annotations.pop(sn, None)
        else:
            self.state.artifact_annotations.clear()

        specs_dicts = [s.to_dict() for s in self._get_region_class_specs()]
        for sn in cleared_samples:
            m_root = self._resolve_mask_root(sn)
            if m_root is not None:
                cand = Path(m_root) / str(sn) / REGION_ANNOTATIONS_FILENAME
                if cand.is_file():
                    try:
                        save_region_annotations_for_sample(
                            m_root, sn, [], region_classes=specs_dicts
                        )
                    except Exception:
                        pass

        viewer = getattr(self, "viewer", None)
        if viewer is not None and self._ARTIFACT_ANNOTATIONS_LAYER in viewer.layers:
            lyr = viewer.layers[self._ARTIFACT_ANNOTATIONS_LAYER]
            self._syncing_artifact_shapes = True
            try:
                lyr.data = []
                try:
                    lyr.properties = {"qc_class": np.array([], dtype=object)}
                except Exception:
                    pass
            finally:
                self._syncing_artifact_shapes = False
        self._refresh_artifact_qc_summaries()

    def _on_save_region_annotations(
        self, filepath: Optional[Union[str, Path]] = None
    ) -> Optional[Path]:
        viewer = getattr(self, "viewer", None)
        if viewer is not None and self._ARTIFACT_ANNOTATIONS_LAYER in viewer.layers:
            lyr = viewer.layers[self._ARTIFACT_ANNOTATIONS_LAYER]
            if getattr(lyr, "data", None):
                self._sync_annotations_from_layer(lyr)

        annotations_by_sample: Dict[str, List[Dict[str, Any]]] = {}
        for sn, entries in getattr(self.state, "artifact_annotations", {}).items():
            norm_items: List[Dict[str, Any]] = []
            for entry in entries or []:
                ann = self._normalize_annotation_record(sn, entry)
                if ann is not None:
                    norm_items.append(
                        {
                            "sample_name": ann.sample_name,
                            "class_name": ann.class_name,
                            "qc_class": ann.class_name,
                            "polygon_yx": ann.polygon_yx,
                        }
                    )
            if norm_items:
                annotations_by_sample[sn] = norm_items

        if not annotations_by_sample:
            QMessageBox.warning(
                self.control_widget,
                "No Annotations",
                "Draw or load at least one region annotation before saving.",
            )
            return None

        if not filepath or isinstance(filepath, bool):
            cur_sn = getattr(self.state, "current_sample_name", None) or "regions"
            img_dir = getattr(self.state, "image_dir", None)
            default_path = (
                str(Path(img_dir) / f"{cur_sn}_regions.geojson")
                if img_dir is not None
                else f"{cur_sn}_regions.geojson"
            )
            chosen, selected_filter = QFileDialog.getSaveFileName(
                self.control_widget,
                "Save Region Annotations",
                default_path,
                "QuPath GeoJSON (*.geojson);;IRIS Region Annotations (*.json)",
            )
            if not chosen:
                return None
            out_cand = Path(chosen)
            if not out_cand.suffix:
                suffix = ".json" if "*.json" in str(selected_filter or "") else ".geojson"
                out_cand = out_cand.with_suffix(suffix)
            filepath = out_cand

        specs_dicts = [s.to_dict() for s in self._get_region_class_specs()]
        out_path = export_region_annotations_file(
            Path(filepath), annotations_by_sample, region_classes=specs_dicts
        )
        iris_log(
            "IRIS-Viewer",
            "Artifact QC",
            f"Saved region annotations to '{out_path.name}'.",
        )
        return out_path

    def _on_load_region_annotations(
        self, filepath: Optional[Union[str, Path]] = None
    ) -> None:
        if not filepath or isinstance(filepath, bool):
            start_dir = (
                str(self.state.image_dir)
                if getattr(self.state, "image_dir", None) is not None
                else ""
            )
            chosen, _ = QFileDialog.getOpenFileName(
                self.control_widget,
                "Load Region Annotations",
                start_dir,
                "QuPath GeoJSON (*.geojson);;IRIS Region Annotations (*.json)",
            )
            if not chosen:
                return
            filepath = chosen

        active_samples = self._resolve_active_qc_samples()
        default_sn = (
            getattr(self.state, "current_sample_name", None)
            or (active_samples[0] if active_samples else "Sample")
        )
        try:
            loaded_by_sample, loaded_classes = import_region_annotations_file(
                Path(filepath), default_sample_name=default_sn
            )
        except Exception as exc:
            QMessageBox.critical(
                self.control_widget,
                "Load Annotations Failed",
                f"Failed to load region annotations:\n{exc}",
            )
            return

        flat_loaded: List[Dict[str, Any]] = []
        for items in loaded_by_sample.values():
            flat_loaded.extend(items or [])
        merged_specs = self._merge_region_classes_into_state(
            loaded_classes, annotations=flat_loaded, sync_panel=True
        )
        specs_dicts = [s.to_dict() for s in merged_specs]

        is_multi = bool(
            getattr(self.state, "multi_sample_images", None)
            or getattr(self.state, "mosaic_core_slots", None)
        )
        known_samples = set(getattr(self.state, "file_map", {}).keys()) | set(active_samples)
        for sn, items in loaded_by_sample.items():
            target_sn = sn
            if (
                not is_multi
                and len(loaded_by_sample) == 1
                and sn != default_sn
                and sn not in known_samples
            ):
                target_sn = default_sn
            norm_items: List[Dict[str, Any]] = []
            for entry in items or []:
                ann = self._normalize_annotation_record(target_sn, entry)
                if ann is None:
                    continue
                norm_items.append(
                    {
                        "sample_name": target_sn,
                        "qc_class": ann.class_name,
                        "class_name": ann.class_name,
                        "polygon_yx": ann.polygon_yx,
                    }
                )
            self.state.artifact_annotations[target_sn] = norm_items
            mask_root = self._resolve_mask_root(target_sn)
            if mask_root is not None:
                try:
                    save_region_annotations_for_sample(
                        mask_root, target_sn, norm_items, region_classes=specs_dicts
                    )
                except Exception:
                    pass

        self._sync_artifact_shapes_layer_from_state()
        self._set_artifact_annotations_visible(True)
        self._refresh_artifact_qc_summaries()
        iris_log(
            "IRIS-Viewer",
            "Artifact QC",
            f"Loaded region annotations from '{Path(filepath).name}'.",
        )

    def _on_apply_manual_exclusions(self) -> None:
        viewer = getattr(self, "viewer", None)
        if viewer is not None and self._ARTIFACT_ANNOTATIONS_LAYER in viewer.layers:
            lyr = viewer.layers[self._ARTIFACT_ANNOTATIONS_LAYER]
            if getattr(lyr, "data", None):
                self._sync_annotations_from_layer(lyr)

        active_samples = self._resolve_active_qc_samples()
        if not active_samples:
            QMessageBox.warning(
                self.control_widget,
                "No Image",
                "Load an image sample before applying drawn regions.",
            )
            return

        specs_dicts = [s.to_dict() for s in self._get_region_class_specs()]
        updated_samples: List[str] = []
        for sn in active_samples:
            raw_entries = self.state.artifact_annotations.get(sn, [])
            anns = [
                ann
                for ann in (self._normalize_annotation_record(sn, e) for e in raw_entries)
                if ann is not None
            ]
            if not anns:
                continue
            hw = self._resolve_sample_shape(sn)
            if hw is None:
                continue
            pred_res = rasterize_manual_exclusion_annotations(
                anns,
                hw,
                sample_name=sn,
                region_classes=specs_dicts,
            )
            ann_mask = getattr(pred_res, "annotated_mask", None)
            if ann_mask is None:
                ann_mask = pred_res.class_map
            if hasattr(self.state, "annotated_region_masks"):
                self.state.annotated_region_masks[sn] = ann_mask
            self.state.exclusion_masks[sn] = pred_res.exclusion_mask
            self.state.artifact_class_maps[sn] = pred_res.class_map

            mask_root = self._resolve_mask_root(sn)
            if mask_root is not None:
                save_region_annotations_for_sample(
                    mask_root, sn, raw_entries, region_classes=specs_dicts
                )
                if ann_mask is not None and np.any(np.asarray(ann_mask) > 0):
                    save_annotated_regions_mask_for_sample(
                        mask_root, sn, ann_mask, region_classes=specs_dicts
                    )
                if np.any(pred_res.exclusion_mask):
                    save_exclusion_mask_for_sample(
                        mask_root,
                        sn,
                        pred_res.exclusion_mask,
                        pred_res.class_map,
                        region_classes=specs_dicts,
                    )
                else:
                    for fname in (EXCLUSION_MASK_FILENAME, "exclusion_mask.tif"):
                        stale = Path(mask_root) / str(sn) / fname
                        if stale.is_file():
                            try:
                                stale.unlink()
                            except OSError:
                                pass

            self._upsert_annotated_regions_layer(sn, ann_mask, default_visible=False)
            self._upsert_artifact_exclusion_layer(
                sn, pred_res.class_map, pred_res.exclusion_mask, default_visible=True
            )
            updated_samples.append(sn)

        if not updated_samples:
            QMessageBox.warning(
                self.control_widget,
                "No Annotations",
                "Draw at least one region annotation on an active sample first.",
            )
            return

        self._set_artifact_annotations_visible(False)
        self._refresh_artifact_qc_summaries()
        if hasattr(self, "boundary_svc") and hasattr(
            self.boundary_svc, "recompute_sample_viable_areas"
        ):
            self.boundary_svc.recompute_sample_viable_areas(updated_samples)
        iris_log(
            "IRIS-Viewer",
            "Artifact QC",
            f"Applied manual region & exclusion masks for {len(updated_samples)} sample(s).",
        )

    def _on_train_artifact_classifier(self, config: Optional[Dict[str, Any]] = None) -> None:
        viewer = getattr(self, "viewer", None)
        if viewer is not None and self._ARTIFACT_ANNOTATIONS_LAYER in viewer.layers:
            lyr = viewer.layers[self._ARTIFACT_ANNOTATIONS_LAYER]
            if getattr(lyr, "data", None):
                self._sync_annotations_from_layer(lyr)

        ap = getattr(self, "artifact_qc_panel", None)
        cfg = (
            dict(config)
            if isinstance(config, dict)
            else (ap.get_training_config() if ap is not None else {})
        )
        classifier_type = str(cfg.get("classifier_type") or "Random Forest")
        channel_indices = cfg.get("channel_indices")
        channel_names = list(cfg.get("channel_names") or [])
        if not channel_names and getattr(self.state, "markers", None):
            if channel_indices is not None:
                channel_names = [
                    self.state.markers[idx]
                    for idx in channel_indices
                    if 0 <= int(idx) < len(self.state.markers)
                ]
            else:
                channel_names = list(self.state.markers)
        downsample = int(cfg.get("downsample") or 4)
        region_classes_cfg = cfg.get("region_classes") or getattr(
            self.state, "region_classes", None
        )

        annotations: List[ArtifactAnnotation] = []
        sample_sources: Dict[str, Any] = {}
        distinct_classes: set[str] = set()

        for sn, entries in getattr(self.state, "artifact_annotations", {}).items():
            for entry in entries:
                ann = self._normalize_annotation_record(sn, entry)
                if ann is None:
                    continue
                if ann.sample_name not in sample_sources:
                    img_src = self.state.multi_sample_images.get(ann.sample_name)
                    if img_src is None and (
                        ann.sample_name == getattr(self.state, "current_sample_name", None)
                        or ann.sample_name == "Sample"
                    ):
                        img_src = getattr(self.state, "raw_image", None)
                    if img_src is None:
                        img_src = getattr(self.state, "file_map", {}).get(ann.sample_name)
                    if img_src is None:
                        continue
                    sample_sources[ann.sample_name] = img_src
                annotations.append(ann)
                distinct_classes.add(ann.class_name)

        if len(distinct_classes) < 2 or not sample_sources:
            QMessageBox.warning(
                self.control_widget,
                "Insufficient Annotations",
                "Draw annotations for at least 2 distinct region classes on loaded sample "
                "image(s) before training.",
            )
            return

        task_seq = getattr(self, "_artifact_qc_task_seq", 0) + 1
        self._artifact_qc_task_seq = task_seq
        if ap is not None:
            if hasattr(ap, "_cancel_requested"):
                ap._cancel_requested = False
            ap.set_busy(True, f"Training {classifier_type}...")
        iris_log(
            "IRIS-Viewer",
            "Artifact QC",
            f"Training {classifier_type} classifier across {len(sample_sources)} sample(s)...",
        )

        @thread_worker
        def _train():
            loaded_images: Dict[str, Any] = {}
            for sn, src in sample_sources.items():
                if getattr(self, "_artifact_qc_task_seq", 0) != task_seq or bool(
                    getattr(ap, "cancel_requested", False)
                ):
                    return None
                if isinstance(src, (str, Path)):
                    img_arr, _ = load_multichannel_tiff(Path(src))
                    loaded_images[sn] = self.state.slice_selected_channels(sn, img_arr)
                else:
                    loaded_images[sn] = src
            return train_artifact_classifier(
                loaded_images,
                annotations,
                classifier_type=classifier_type,
                channel_indices=channel_indices,
                channel_names=channel_names,
                downsample=downsample,
                region_classes=region_classes_cfg,
            )

        def _on_done(model: Optional[ArtifactClassifierModel], seq: int = task_seq) -> None:
            if seq != getattr(self, "_artifact_qc_task_seq", seq) or model is None:
                return
            if bool(getattr(ap, "cancel_requested", False)):
                if ap is not None:
                    ap.set_busy(False)
                return
            self._artifact_qc_worker = None
            self.state.artifact_classifier = model
            if getattr(model, "region_classes", None):
                self._merge_region_classes_into_state(model.region_classes, sync_panel=True)
            score_txt = (
                f"{model.validation_metric}={model.validation_score:.3f}"
                if model.validation_score is not None
                else "Trained"
            )
            total_px = sum(model.class_pixel_counts.values())
            status_txt = f"{model.classifier_type}: {score_txt} ({total_px:,} px)"
            if ap is not None:
                ap.set_busy(False)
                ap.update_classifier_status(status_txt, trained=True)
            iris_log("IRIS-Viewer", "Artifact QC", f"Classifier ready: {status_txt}.")

        def _on_err(exc: Exception, seq: int = task_seq) -> None:
            if seq != getattr(self, "_artifact_qc_task_seq", seq):
                return
            self._artifact_qc_worker = None
            if ap is not None:
                ap.set_busy(False)
                ap.update_classifier_status(f"Training failed: {exc}", trained=False)
            QMessageBox.warning(
                self.control_widget,
                "Artifact QC Training Failed",
                f"Failed to train artifact classifier:\n{exc}",
            )

        worker = _train()
        self._artifact_qc_worker = worker
        worker.returned.connect(_on_done)
        self.track_worker(
            worker,
            on_error=_on_err,
            error_title="Artifact QC Training Error",
            error_prefix="Failed to train artifact classifier",
        )
        worker.start()

    def _on_save_artifact_classifier(
        self, filepath: Optional[Union[str, Path]] = None
    ) -> None:
        model = getattr(self.state, "artifact_classifier", None)
        if model is None:
            QMessageBox.warning(
                self.control_widget,
                "No Classifier",
                "Train or load an artifact classifier before saving.",
            )
            return
        selected_filter = ""
        if not filepath or isinstance(filepath, bool):
            chosen, selected_filter = QFileDialog.getSaveFileName(
                self.control_widget,
                "Save Artifact Classifier",
                "artifact_classifier.iris_qc.npz",
                "IRIS Tissue Classifier (*.iris_qc.npz *.npz);;Joblib Classifier (*.joblib *.pkl)",
            )
            if not chosen:
                return
            filepath = chosen
        out_path = Path(filepath)
        if not out_path.suffix:
            if "joblib" in str(selected_filter or "").lower():
                out_path = Path(f"{out_path}.joblib")
            else:
                out_path = Path(f"{out_path}.iris_qc.npz")
        save_artifact_classifier(model, out_path)
        iris_log(
            "IRIS-Viewer",
            "Artifact QC",
            f"Saved artifact classifier to {out_path.name}.",
        )

    def _on_load_artifact_classifier(
        self, filepath: Optional[Union[str, Path]] = None
    ) -> None:
        if not filepath or isinstance(filepath, bool):
            chosen, _ = QFileDialog.getOpenFileName(
                self.control_widget,
                "Load Artifact Classifier",
                "",
                "IRIS Tissue Classifier (*.iris_qc.npz *.npz);;Joblib Classifier (*.joblib *.pkl)",
            )
            if not chosen:
                return
            filepath = chosen
        try:
            model = load_artifact_classifier(Path(filepath))
        except Exception as exc:
            QMessageBox.critical(
                self.control_widget,
                "Load Failed",
                f"Failed to load artifact classifier:\n{exc}",
            )
            return

        self.state.artifact_classifier = model
        if getattr(model, "region_classes", None):
            self._merge_region_classes_into_state(model.region_classes, sync_panel=True)
        score_txt = (
            f"{model.validation_metric}={model.validation_score:.3f}"
            if model.validation_score is not None
            else "Loaded"
        )
        ch_names = [
            str(c) for c in (getattr(model, "channel_names", None) or []) if str(c).strip()
        ]
        ch_txt = f" | Channels: {', '.join(ch_names)}" if ch_names else ""
        ap = getattr(self, "artifact_qc_panel", None)
        if ap is not None:
            ap.update_classifier_status(
                f"{model.classifier_type} ({model.downsample}x): {score_txt}{ch_txt} ({Path(filepath).name})",
                trained=True,
            )
            if hasattr(ap, "combo_classifier"):
                idx = ap.combo_classifier.findText(model.classifier_type)
                if idx >= 0:
                    ap.combo_classifier.setCurrentIndex(idx)
            if hasattr(ap, "combo_downsample"):
                ds_prefix = f"{int(getattr(model, 'downsample', 4))}x"
                for i in range(ap.combo_downsample.count()):
                    if ap.combo_downsample.itemText(i).strip().lower().startswith(ds_prefix):
                        ap.combo_downsample.setCurrentIndex(i)
                        break

    def _on_predict_artifact_exclusions(
        self, config: Optional[Dict[str, Any]] = None
    ) -> None:
        model = getattr(self.state, "artifact_classifier", None)
        if model is None:
            QMessageBox.warning(
                self.control_widget,
                "No Classifier",
                "Train or load an artifact classifier before predicting regions.",
            )
            return

        ap = getattr(self, "artifact_qc_panel", None)
        cfg = (
            dict(config)
            if isinstance(config, dict)
            else (ap.get_prediction_config() if ap is not None else {})
        )
        prob_threshold = float(cfg.get("prob_threshold", 0.55))
        min_area_px = int(cfg.get("min_area_px", 250))
        region_classes_cfg = cfg.get("region_classes") or getattr(
            self.state, "region_classes", None
        )
        if region_classes_cfg is not None:
            region_classes_cfg = [s.to_dict() for s in coerce_region_classes(region_classes_cfg)]

        all_samples, active_samples = ViewerController._resolve_sample_scope_lists(self)
        if ap is not None and hasattr(ap, "get_target_samples"):
            target_samples = ap.get_target_samples(all_samples, active_samples)
        else:
            target_samples = list(cfg.get("target_samples") or active_samples)

        sample_sources: List[Tuple[str, Any, Optional[Path]]] = []
        for sn in target_samples:
            img = self.state.multi_sample_images.get(sn)
            if img is None and (
                sn == getattr(self.state, "current_sample_name", None) or sn == "Sample"
            ):
                img = getattr(self.state, "raw_image", None)
            img_path = getattr(self.state, "file_map", {}).get(sn)
            if img is not None or img_path is not None:
                sample_sources.append((sn, img, img_path))

        if not sample_sources:
            QMessageBox.warning(
                self.control_widget,
                "No Sample Images",
                "Load or select at least one sample image before predicting regions.",
            )
            return

        displayed_samples = set(getattr(self.state, "multi_sample_images", {}).keys()) | set(
            getattr(self.state, "sample_layers_map", {}).keys()
        )
        if (
            getattr(self.state, "raw_image", None) is not None
            and getattr(self.state, "current_sample_name", None)
        ):
            displayed_samples.add(self.state.current_sample_name)

        default_mask_root = self._resolve_mask_root()
        annotations_snapshot: Dict[str, List[Any]] = {
            sn: list(entries)
            for sn, entries in getattr(self.state, "artifact_annotations", {}).items()
            if entries
        }
        task_seq = getattr(self, "_artifact_qc_task_seq", 0) + 1
        self._artifact_qc_task_seq = task_seq
        if ap is not None:
            if hasattr(ap, "_cancel_requested"):
                ap._cancel_requested = False
            ap.set_busy(True)
            ap.update_exclusion_summary(
                f"Predicting regions across {len(sample_sources)} sample(s)...",
                active=True,
            )

        predicted_samples: List[str] = []

        @thread_worker
        def _predict():
            marker_snapshot = list(self.state.markers)
            for sn, img, img_path in sample_sources:
                if getattr(self, "_artifact_qc_task_seq", 0) != task_seq or bool(
                    getattr(ap, "cancel_requested", False)
                ):
                    break
                loaded_from_disk = img is None and img_path is not None
                if loaded_from_disk:
                    img, _ = load_multichannel_tiff(Path(img_path))
                    img = self.state.slice_selected_channels(sn, img)
                if img is None:
                    continue
                try:
                    res = predict_artifact_regions(
                        img,
                        model,
                        prob_threshold=prob_threshold,
                        min_area_px=min_area_px,
                        region_classes=region_classes_cfg,
                        channel_names=marker_snapshot,
                    )
                    if getattr(self, "_artifact_qc_task_seq", 0) != task_seq or bool(
                        getattr(ap, "cancel_requested", False)
                    ):
                        break
                    res_classes = getattr(res, "region_classes", None) or region_classes_cfg
                    ann_mask = getattr(res, "annotated_mask", None)
                    s_root = default_mask_root
                    if s_root is None and img_path is not None:
                        s_root = resolve_writable_mask_root(
                            Path(img_path).parent, create=True
                        )
                    if s_root is not None:
                        if ann_mask is not None and np.any(np.asarray(ann_mask) > 0):
                            save_annotated_regions_mask_for_sample(
                                s_root, sn, ann_mask, region_classes=res_classes
                            )
                        if np.any(res.exclusion_mask):
                            save_exclusion_mask_for_sample(
                                s_root,
                                sn,
                                res.exclusion_mask,
                                res.class_map,
                                region_classes=res_classes,
                            )
                        else:
                            for fname in (EXCLUSION_MASK_FILENAME, "exclusion_mask.tif"):
                                stale = Path(s_root) / str(sn) / fname
                                if stale.is_file():
                                    try:
                                        stale.unlink()
                                    except OSError:
                                        pass
                        if sn in annotations_snapshot:
                            save_region_annotations_for_sample(
                                s_root,
                                sn,
                                annotations_snapshot[sn],
                                region_classes=res_classes,
                            )
                    yield (sn, res, sn in displayed_samples)
                finally:
                    if loaded_from_disk:
                        img = None

        def _on_yield(item: tuple, seq: int = task_seq) -> None:
            if seq != getattr(self, "_artifact_qc_task_seq", seq) or bool(
                getattr(ap, "cancel_requested", False)
            ):
                return
            sn, res, is_disp = item
            if getattr(res, "region_classes", None):
                self._merge_region_classes_into_state(res.region_classes, sync_panel=True)
            ann_mask = getattr(res, "annotated_mask", None)
            if ann_mask is None:
                ann_mask = res.class_map
            if hasattr(self.state, "annotated_region_masks"):
                self.state.annotated_region_masks[sn] = ann_mask
            self.state.exclusion_masks[sn] = res.exclusion_mask
            self.state.artifact_class_maps[sn] = res.class_map
            predicted_samples.append(sn)
            if is_disp or sn == getattr(self.state, "current_sample_name", None):
                self._upsert_annotated_regions_layer(sn, ann_mask, default_visible=False)
                self._upsert_artifact_exclusion_layer(
                    sn, res.class_map, res.exclusion_mask, default_visible=True
                )

        def _on_done(seq: int = task_seq) -> None:
            if seq != getattr(self, "_artifact_qc_task_seq", seq):
                return
            self._artifact_qc_worker = None
            if ap is not None:
                ap.set_busy(False)
            self._set_artifact_annotations_visible(False)
            self._refresh_artifact_qc_summaries()
            if (
                predicted_samples
                and hasattr(self, "boundary_svc")
                and hasattr(self.boundary_svc, "recompute_sample_viable_areas")
            ):
                self.boundary_svc.recompute_sample_viable_areas(predicted_samples)
            iris_log(
                "IRIS-Viewer",
                "Artifact QC",
                f"Predicted region & exclusion masks for {len(predicted_samples)} sample(s).",
            )

        def _on_err(exc: Exception, seq: int = task_seq) -> None:
            if seq != getattr(self, "_artifact_qc_task_seq", seq):
                return
            self._artifact_qc_worker = None
            if ap is not None:
                ap.set_busy(False)
            self._refresh_artifact_qc_summaries()
            QMessageBox.warning(
                self.control_widget,
                "Artifact QC Prediction Error",
                f"Failed to predict artifact exclusions:\n{exc}",
            )

        worker = _predict()
        self._artifact_qc_worker = worker
        worker.yielded.connect(_on_yield)
        worker.finished.connect(_on_done)
        self.track_worker(
            worker,
            on_error=_on_err,
            error_title="Artifact QC Prediction Error",
            error_prefix="Failed to predict artifact exclusions",
        )
        worker.start()

    def _cancel_artifact_qc_task(self) -> None:
        """Cancel an in-flight Artifact QC training or prediction worker."""
        self._artifact_qc_task_seq = getattr(self, "_artifact_qc_task_seq", 0) + 1
        worker = getattr(self, "_artifact_qc_worker", None)
        self._artifact_qc_worker = None
        if worker is not None and callable(getattr(worker, "quit", None)):
            try:
                worker.quit()
            except Exception:
                pass
        ap = getattr(self, "artifact_qc_panel", None)
        if ap is not None:
            ap.set_busy(False)
        self._refresh_artifact_qc_summaries()
        iris_log("IRIS-Viewer", "Artifact QC", "Artifact QC operation cancelled.")

    def _on_clear_artifact_exclusion(self) -> None:
        active_samples = self._resolve_active_qc_samples()
        targets = (
            active_samples
            if active_samples
            else list(getattr(self.state, "exclusion_masks", {}).keys())
        )
        for sn in targets:
            self.state.exclusion_masks.pop(sn, None)
            self.state.artifact_class_maps.pop(sn, None)
            m_root = self._resolve_mask_root(sn)
            if m_root is not None:
                for fname in (EXCLUSION_MASK_FILENAME, "exclusion_mask.tif"):
                    cand = m_root / sn / fname
                    if cand.is_file():
                        try:
                            cand.unlink()
                        except OSError:
                            pass

        viewer = getattr(self, "viewer", None)
        is_multi = bool(getattr(self.state, "multi_sample_images", None))
        if viewer is not None:
            target_set = set(targets)
            for lyr in list(getattr(viewer, "layers", [])):
                if get_layer_base_name(lyr) != self._ARTIFACT_EXCLUSION_LAYER:
                    continue
                l_sn = get_layer_sample_name(lyr)
                if not is_multi or not target_set or l_sn in target_set or l_sn is None:
                    try:
                        viewer.layers.remove(lyr)
                    except Exception:
                        pass
                    if l_sn and l_sn in self.state.sample_layers_map:
                        self.state.sample_layers_map[l_sn] = [
                            x for x in self.state.sample_layers_map[l_sn] if x is not lyr
                        ]

        lw = getattr(self, "legend_widget", None)
        if lw is not None and hasattr(lw, "remove_row"):
            has_remaining = (
                any(
                    get_layer_base_name(lyr) == self._ARTIFACT_EXCLUSION_LAYER
                    for lyr in getattr(viewer, "layers", [])
                )
                if viewer is not None
                else False
            )
            if not has_remaining:
                lw.remove_row(self._ARTIFACT_EXCLUSION_LAYER)
                if isinstance(getattr(self, "added_legend_entries", None), set):
                    self.added_legend_entries.discard(self._ARTIFACT_EXCLUSION_LAYER)

        self._refresh_artifact_qc_summaries()
        if hasattr(self, "boundary_svc") and hasattr(
            self.boundary_svc, "recompute_sample_viable_areas"
        ):
            self.boundary_svc.recompute_sample_viable_areas(targets if targets else None)

    def _on_apply_artifact_exclusion_toggled(self, enabled: bool) -> None:
        self.state.apply_artifact_exclusion = bool(enabled)
        self._refresh_artifact_qc_summaries()
        if hasattr(self, "boundary_svc") and hasattr(
            self.boundary_svc, "recompute_sample_viable_areas"
        ):
            self.boundary_svc.recompute_sample_viable_areas()

    def _resolve_sample_exclusion_mask(
        self, sample_name: Optional[str] = None
    ) -> Optional[np.ndarray]:
        if not bool(getattr(self.state, "apply_artifact_exclusion", True)):
            return None
        sn = sample_name or getattr(self.state, "current_sample_name", None)
        if not sn:
            if getattr(self.state, "raw_image", None) is not None:
                sn = "Sample"
            else:
                return None

        excl_masks = getattr(self.state, "exclusion_masks", None)
        if isinstance(excl_masks, dict) and sn in excl_masks:
            arr = excl_masks[sn]
            if arr is not None:
                return np.asarray(arr, dtype=bool)

        img_dir = getattr(self.state, "image_dir", None)
        if img_dir is None and sn in getattr(self.state, "file_map", {}):
            img_dir = Path(self.state.file_map[sn]).parent
        mask_root = getattr(self.state, "saved_masks_dir", None)
        if img_dir is not None or mask_root is not None:
            try:
                loaded_excl, loaded_cls = load_exclusion_mask_for_sample(
                    img_dir, sn, mask_root=mask_root
                )
                if loaded_excl is not None:
                    self.state.exclusion_masks[sn] = loaded_excl
                    if loaded_cls is not None:
                        self.state.artifact_class_maps[sn] = loaded_cls
                    return np.asarray(loaded_excl, dtype=bool)
            except Exception:
                pass
        return None
