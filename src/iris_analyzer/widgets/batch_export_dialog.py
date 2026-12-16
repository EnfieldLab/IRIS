"""IRIS Spatial Batch Export Dialog for one-click cohort tables and figures."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from qtpy.QtCore import Signal
from qtpy.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from iris_analyzer.batch_export import (
    HEADLESS_THEME_PRESETS,
    SpatialBatchExportConfig,
    SpatialBatchExportResult,
    run_spatial_batch_export,
)
from iris_common.engine.statistics import infer_sample_group_map
from iris_common.logging import iris_log
from iris_common.widgets.publication_studio import DPI_OPTIONS
from iris_common.widgets.theme import (
    BUTTON_CTA,
    BUTTON_SECONDARY,
    SECTION_SUBTITLE_STYLE,
    SHARED_DARK_THEME,
    configure_dark_comboboxes,
    configure_independent_window,
    create_section_card,
    style_section_header,
)

EXPORT_MODE_OPTIONS: Tuple[Tuple[str, str], ...] = (
    ("Results Only (Tables & Manifest)", "results_only"),
    ("Figures Only (PDF / PNG / SVG)", "figures_only"),
    ("Both Results & Figures", "both"),
)

_INTERACTION_METHOD_MAP: Dict[str, str] = {
    "cozi": "cozi",
    "classical": "classical",
}

_CN_METHOD_MAP: Dict[str, str] = {
    "moving window": "moving_window",
    "moving_window": "moving_window",
    "cozi neighbor preference": "cozi",
    "cozi": "cozi",
    "spatial-lda": "spatial_lda",
    "spatial_lda": "spatial_lda",
}


class SpatialBatchExportDialog(QDialog):
    """Non-blocking dialog configuring and running headless spatial batch export."""

    _progress_signal = Signal(float, str)

    def __init__(
        self,
        data: Any = None,
        *,
        ctx: Any = None,
        cell_type_col: str = "cell_type",
        sample_col: Optional[str] = None,
        scale_factor: float = 1.0,
        scale_calibrated: bool = False,
        rois: Optional[Sequence[Any]] = None,
        image_shapes: Optional[Dict[str, Tuple[int, int]]] = None,
        interaction_method: str = "cozi",
        cn_method: str = "moving_window",
        dataset_name: str = "iris_cohort",
        default_output_dir: Optional[str] = None,
        density_unit: str = "mm2",
        alpha_ratio: float = 0.3,
        area_mode: str = "auto_concave_hull",
        proportion_mode: str = "total",
        parent_subset: Optional[Sequence[str]] = None,
        pseudocount: float = 1e-4,
        include_unassigned: bool = False,
        graph_mode: str = "delaunay",
        graph_hop: int = 1,
        graph_exact_ring: bool = True,
        k_neighbors: Optional[int] = None,
        graph_k: int = 10,
        radius_um: float = 50.0,
        max_edge_um: Optional[float] = None,
        n_permutations: int = 200,
        fdr_threshold: float = 0.05,
        z_threshold: float = 1.96,
        cn_window_mode: str = "knn",
        cn_n_niches: int = 8,
        cn_k: int = 15,
        cn_radius_um: float = 50.0,
        cn_cluster_method: str = "kmeans",
        cn_leiden_resolution: float = 1.0,
        cn_coordination_method: str = "cozi",
        cn_include_self: bool = True,
        lda_n_topics: int = 6,
        lda_difference_penalty: float = 0.25,
        lda_n_iters: Optional[int] = None,
        lda_max_iters: int = 35,
        group_map: Optional[Dict[str, str]] = None,
        donor_col: Optional[str] = None,
        random_state: int = 42,
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self.data: Any = data
        self.ctx: Any = ctx
        self.cell_type_col: str = str(cell_type_col or "cell_type")
        self.sample_col: Optional[str] = (
            str(sample_col).strip()
            if (sample_col is not None and str(sample_col).strip())
            else None
        )
        self.donor_col: Optional[str] = (
            str(donor_col).strip() if (donor_col is not None and str(donor_col).strip()) else None
        )
        self.scale_factor: float = float(scale_factor) if scale_factor and float(scale_factor) > 0 else 1.0
        self.scale_calibrated: bool = bool(scale_calibrated)
        self.rois: Optional[List[Any]] = list(rois) if rois else None
        self.random_state: int = int(random_state)
        self.image_shapes: Optional[Dict[str, Tuple[int, int]]] = (
            dict(image_shapes) if image_shapes is not None else None
        )
        self.interaction_method: str = _INTERACTION_METHOD_MAP.get(
            str(interaction_method or "cozi").strip().lower(), "cozi"
        )
        self.cn_method: str = _CN_METHOD_MAP.get(
            str(cn_method or "moving_window").strip().lower(), "moving_window"
        )
        self.dataset_name: str = str(dataset_name or "iris_cohort").strip() or "iris_cohort"
        self.density_unit: str = str(density_unit or "mm2")
        self.alpha_ratio: float = float(alpha_ratio)
        self.area_mode: str = str(area_mode or "auto_concave_hull")
        self.proportion_mode: str = str(proportion_mode or "total")
        self.parent_subset: Optional[List[str]] = (
            list(parent_subset) if parent_subset is not None else None
        )
        self.pseudocount: float = float(pseudocount) if float(pseudocount) > 0 else 1e-4
        self.include_unassigned: bool = bool(include_unassigned)
        self.graph_mode: str = str(graph_mode or "delaunay")
        self.graph_hop: int = int(graph_hop)
        self.graph_exact_ring: bool = bool(graph_exact_ring)
        eff_k = int(k_neighbors) if k_neighbors is not None else int(graph_k)
        self.graph_k: int = eff_k
        self.k_neighbors: int = eff_k
        self.radius_um: float = float(radius_um)
        self.max_edge_um: Optional[float] = (
            float(max_edge_um) if max_edge_um is not None else None
        )
        self.n_permutations: int = int(n_permutations)
        self.fdr_threshold: float = float(fdr_threshold)
        self.z_threshold: float = float(z_threshold)
        self.cn_window_mode: str = str(cn_window_mode or "knn")
        self.cn_n_niches: int = int(cn_n_niches)
        self.cn_k: int = int(cn_k)
        self.cn_radius_um: float = float(cn_radius_um)
        self.cn_cluster_method: str = str(cn_cluster_method or "kmeans")
        self.cn_leiden_resolution: float = float(cn_leiden_resolution)
        self.cn_coordination_method: str = str(cn_coordination_method or "cozi")
        self.cn_include_self: bool = bool(cn_include_self)
        self.lda_n_topics: int = int(lda_n_topics)
        self.lda_difference_penalty: float = float(lda_difference_penalty)
        self.lda_n_iters: Optional[int] = int(lda_n_iters) if lda_n_iters is not None else None
        self.lda_max_iters: int = int(lda_max_iters)
        self.group_map: Optional[Dict[str, str]] = (
            dict(group_map)
            if group_map is not None
            else infer_sample_group_map(
                data,
                sample_col=self.sample_col,
                cell_type_col=self.cell_type_col,
            )
        )
        self.last_result: Optional[SpatialBatchExportResult] = None
        self._active_worker: Any = None
        self._is_closing: bool = False
        self._progress_signal.connect(self._on_sync_progress)

        self.setWindowTitle("Spatial Batch Export")
        configure_independent_window(self)
        self.resize(580, 640)
        self.setStyleSheet(SHARED_DARK_THEME)
        self._build_ui(default_output_dir)
        configure_dark_comboboxes(self)
        self._sync_mode_controls()

    def _build_ui(self, default_output_dir: Optional[str]) -> None:
        outer = QVBoxLayout(self)
        outer.setContentsMargins(12, 12, 12, 12)
        outer.setSpacing(10)

        hdr = QLabel("Spatial Batch Export")
        style_section_header(hdr)
        outer.addWidget(hdr)

        sub = QLabel(
            "Run selected spatial modules headlessly across all samples in scope "
            "and export structured tables, single-cell AnnData, or vector/raster figures."
        )
        sub.setStyleSheet(SECTION_SUBTITLE_STYLE)
        sub.setWordWrap(True)
        outer.addWidget(sub)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setStyleSheet("QScrollArea { border: none; background-color: transparent; }")
        body = QWidget()
        body_layout = QVBoxLayout(body)
        body_layout.setContentsMargins(0, 0, 0, 0)
        body_layout.setSpacing(10)

        mode_card, mode_layout = create_section_card("Export Mode & Modules")
        mode_form = QFormLayout()
        mode_form.setContentsMargins(0, 0, 0, 0)
        mode_form.setSpacing(6)

        self.combo_export_mode = QComboBox()
        for label, code in EXPORT_MODE_OPTIONS:
            self.combo_export_mode.addItem(label, userData=code)
        self.combo_export_mode.setCurrentIndex(0)
        self.combo_export_mode.currentIndexChanged.connect(self._sync_mode_controls)
        mode_form.addRow("Export Mode:", self.combo_export_mode)
        mode_layout.addLayout(mode_form)

        mod_row = QHBoxLayout()
        mod_row.setSpacing(12)
        self.chk_density = QCheckBox("Density")
        self.chk_density.setChecked(True)
        self.chk_proportions = QCheckBox("Proportions")
        self.chk_proportions.setChecked(True)
        self.chk_interactions = QCheckBox("Interactions")
        self.chk_interactions.setChecked(True)
        self.chk_neighborhoods = QCheckBox("Neighborhoods")
        self.chk_neighborhoods.setChecked(True)
        for chk in (
            self.chk_density,
            self.chk_proportions,
            self.chk_interactions,
            self.chk_neighborhoods,
        ):
            mod_row.addWidget(chk)
        mod_row.addStretch(1)
        mode_layout.addLayout(mod_row)
        body_layout.addWidget(mode_card)

        self.results_card, res_layout = create_section_card("Result Table & Data Formats")
        res_row = QHBoxLayout()
        res_row.setSpacing(14)
        self.chk_xlsx = QCheckBox("Excel Workbook (.xlsx)")
        self.chk_xlsx.setChecked(True)
        self.chk_csv = QCheckBox("CSV Tables (.csv)")
        self.chk_csv.setChecked(True)
        self.chk_h5ad = QCheckBox("Single-Cell AnnData (.h5ad)")
        self.chk_h5ad.setChecked(True)
        for chk in (self.chk_xlsx, self.chk_csv, self.chk_h5ad):
            res_row.addWidget(chk)
        res_row.addStretch(1)
        res_layout.addLayout(res_row)
        body_layout.addWidget(self.results_card)

        self.figures_card, fig_layout = create_section_card("Figure Export Settings")
        fmt_row = QHBoxLayout()
        fmt_row.setSpacing(14)
        fmt_row.addWidget(QLabel("Formats:"))
        self.chk_pdf = QCheckBox("PDF")
        self.chk_pdf.setChecked(True)
        self.chk_png = QCheckBox("PNG")
        self.chk_png.setChecked(True)
        self.chk_svg = QCheckBox("SVG")
        self.chk_svg.setChecked(True)
        for chk in (self.chk_pdf, self.chk_png, self.chk_svg):
            fmt_row.addWidget(chk)
        fmt_row.addStretch(1)
        fig_layout.addLayout(fmt_row)

        fig_form = QFormLayout()
        fig_form.setContentsMargins(0, 0, 0, 0)
        fig_form.setSpacing(6)

        self.combo_theme = QComboBox()
        self.combo_theme.addItems(list(HEADLESS_THEME_PRESETS.keys()))
        if "Classic White" in HEADLESS_THEME_PRESETS:
            self.combo_theme.setCurrentText("Classic White")
        fig_form.addRow("Figure Theme:", self.combo_theme)

        self.combo_dpi = QComboBox()
        for dpi_val in DPI_OPTIONS:
            self.combo_dpi.addItem(f"{int(dpi_val)} DPI", userData=int(dpi_val))
        idx_300 = self.combo_dpi.findData(300)
        if idx_300 >= 0:
            self.combo_dpi.setCurrentIndex(idx_300)
        fig_form.addRow("Raster DPI:", self.combo_dpi)
        fig_layout.addLayout(fig_form)
        body_layout.addWidget(self.figures_card)

        out_card, out_layout = create_section_card("Output Directory")
        dir_row = QHBoxLayout()
        dir_row.setSpacing(8)
        default_path = default_output_dir or str((Path.cwd() / "iris_spatial_export").resolve())
        self.edit_output_dir = QLineEdit(default_path)
        self.btn_browse = QPushButton("Browse")
        self.btn_browse.setStyleSheet(BUTTON_SECONDARY)
        self.btn_browse.clicked.connect(self._choose_output_dir)
        dir_row.addWidget(self.edit_output_dir, 1)
        dir_row.addWidget(self.btn_browse)
        out_layout.addLayout(dir_row)
        body_layout.addWidget(out_card)

        body_layout.addStretch(1)
        scroll.setWidget(body)
        outer.addWidget(scroll, 1)

        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        outer.addWidget(self.progress_bar)

        self.lbl_status = QLabel("Ready to run batch export.")
        self.lbl_status.setStyleSheet(SECTION_SUBTITLE_STYLE)
        self.lbl_status.setWordWrap(True)
        outer.addWidget(self.lbl_status)

        btn_row = QHBoxLayout()
        btn_row.setSpacing(8)
        self.btn_close = QPushButton("Close")
        self.btn_close.setStyleSheet(BUTTON_SECONDARY)
        self.btn_close.clicked.connect(self.close)
        self.btn_run = QPushButton("Run Batch Export")
        self.btn_run.setStyleSheet(BUTTON_CTA)
        self.btn_run.setMinimumHeight(30)
        self.btn_run.clicked.connect(lambda: self.run_export())
        btn_row.addStretch(1)
        btn_row.addWidget(self.btn_close)
        btn_row.addWidget(self.btn_run)
        outer.addLayout(btn_row)

    def current_export_mode(self) -> str:
        """Return canonical ``results_only``, ``figures_only``, or ``both`` code."""
        code = self.combo_export_mode.currentData()
        if isinstance(code, str) and code in ("results_only", "figures_only", "both"):
            return code
        txt = self.combo_export_mode.currentText().strip().lower()
        if "figure" in txt and "both" not in txt and "result" not in txt:
            return "figures_only"
        if "both" in txt:
            return "both"
        return "results_only"

    def _sync_mode_controls(self) -> None:
        mode = self.current_export_mode()
        enable_results = mode in ("results_only", "both")
        enable_figures = mode in ("figures_only", "both")

        for chk in (self.chk_xlsx, self.chk_csv, self.chk_h5ad):
            chk.setEnabled(enable_results)
        for widget in (self.chk_pdf, self.chk_png, self.chk_svg, self.combo_theme, self.combo_dpi):
            widget.setEnabled(enable_figures)

    def _choose_output_dir(self) -> None:
        start = self.edit_output_dir.text().strip() or str(Path.cwd())
        chosen = QFileDialog.getExistingDirectory(self, "Select Batch Export Directory", start)
        if chosen:
            self.edit_output_dir.setText(chosen)

    def selected_modules(self) -> Tuple[str, ...]:
        """Return tuple of checked module codes."""
        mods: List[str] = []
        if self.chk_density.isChecked():
            mods.append("density")
        if self.chk_proportions.isChecked():
            mods.append("proportions")
        if self.chk_interactions.isChecked():
            mods.append("interactions")
        if self.chk_neighborhoods.isChecked():
            mods.append("neighborhoods")
        return tuple(mods)

    def selected_figure_formats(self) -> Tuple[str, ...]:
        """Return tuple of selected vector/raster figure formats."""
        fmts: List[str] = []
        if self.chk_pdf.isChecked():
            fmts.append("pdf")
        if self.chk_png.isChecked():
            fmts.append("png")
        if self.chk_svg.isChecked():
            fmts.append("svg")
        return tuple(fmts) if fmts else ("pdf", "png", "svg")

    def build_config(self) -> SpatialBatchExportConfig:
        """Build ``SpatialBatchExportConfig`` from current dialog widget state."""
        mods = self.selected_modules()
        if not mods:
            raise ValueError("Select at least one spatial analysis module to export.")
        out_dir = self.edit_output_dir.text().strip() or str(Path.cwd() / "iris_spatial_export")
        dpi_val = self.combo_dpi.currentData()
        dpi = int(dpi_val) if dpi_val is not None else 300
        return SpatialBatchExportConfig(
            output_dir=out_dir,
            export_mode=self.current_export_mode(),
            export_xlsx=bool(self.chk_xlsx.isChecked()),
            export_csv=bool(self.chk_csv.isChecked()),
            export_h5ad=bool(self.chk_h5ad.isChecked()),
            modules=mods,
            cell_type_col=self.cell_type_col,
            sample_col=self.sample_col,
            donor_col=self.donor_col,
            scale_factor=self.scale_factor,
            scale_calibrated=self.scale_calibrated,
            group_map=self.group_map,
            density_unit=self.density_unit,
            alpha_ratio=self.alpha_ratio,
            area_mode=self.area_mode,
            rois=list(self.rois) if self.rois else None,
            image_shapes=self.image_shapes,
            proportion_mode=self.proportion_mode,
            parent_subset=self.parent_subset,
            pseudocount=self.pseudocount,
            include_unassigned=self.include_unassigned,
            interaction_method=self.interaction_method,
            graph_mode=self.graph_mode,
            graph_hop=self.graph_hop,
            graph_exact_ring=self.graph_exact_ring,
            graph_k=self.graph_k,
            k_neighbors=self.k_neighbors,
            radius_um=self.radius_um,
            max_edge_um=self.max_edge_um,
            n_permutations=self.n_permutations,
            fdr_threshold=self.fdr_threshold,
            z_threshold=self.z_threshold,
            cn_method=self.cn_method,
            cn_window_mode=self.cn_window_mode,
            cn_n_niches=self.cn_n_niches,
            cn_k=self.cn_k,
            cn_radius_um=self.cn_radius_um,
            cn_cluster_method=self.cn_cluster_method,
            cn_leiden_resolution=self.cn_leiden_resolution,
            cn_coordination_method=self.cn_coordination_method,
            cn_include_self=self.cn_include_self,
            lda_n_topics=self.lda_n_topics,
            lda_difference_penalty=self.lda_difference_penalty,
            lda_n_iters=self.lda_n_iters,
            lda_max_iters=self.lda_max_iters,
            figure_formats=self.selected_figure_formats(),
            figure_theme=self.combo_theme.currentText() or "Classic White",
            figure_dpi=dpi,
            dataset_name=self.dataset_name,
            random_state=int(self.random_state),
        )

    def _execute_export(
        self,
        cfg: SpatialBatchExportConfig,
        *,
        progress_cb: Optional[Callable[..., None]] = None,
    ) -> SpatialBatchExportResult:
        return run_spatial_batch_export(self.data, cfg, progress_callback=progress_cb)

    def run_export(self, *, sync: Optional[bool] = None) -> Optional[SpatialBatchExportResult]:
        """Run spatial batch export (async via Napari ``thread_worker`` when available)."""
        if self.data is None:
            QMessageBox.information(
                self,
                "No Single-Cell Data",
                "Load single-cell data before running batch export.",
            )
            return None

        try:
            cfg = self.build_config()
        except ValueError as exc:
            QMessageBox.warning(self, "Invalid Export Configuration", str(exc))
            return None

        has_tracker = (
            self.ctx is not None
            and hasattr(self.ctx, "track_worker")
            and callable(self.ctx.track_worker)
        )
        use_async = (not sync) if sync is not None else bool(has_tracker)

        if use_async and has_tracker:
            from napari.qt import thread_worker

            self.btn_run.setEnabled(False)
            self.btn_run.setText("Exporting")
            self.progress_bar.setValue(0)
            self.lbl_status.setText("Running spatial batch export...")

            def _thread_progress(fraction: float, message: str = "") -> None:
                if not self._is_closing:
                    try:
                        self._progress_signal.emit(float(fraction), str(message))
                    except RuntimeError:
                        pass

            @thread_worker
            def _worker():
                return self._execute_export(cfg, progress_cb=_thread_progress)

            worker = _worker()
            worker.returned.connect(self._on_export_complete)
            self.ctx.track_worker(
                worker,
                on_error=self._on_export_error,
                error_title="Batch Export Error",
                error_prefix="Spatial batch export failed",
            )
            self._active_worker = worker
            worker.start()
            return None

        self.btn_run.setEnabled(False)
        self.progress_bar.setValue(5)
        try:
            res = self._execute_export(
                cfg,
                progress_cb=self._on_sync_progress,
            )
        except Exception as exc:
            self._on_export_error(exc)
            return None
        self._on_export_complete(res)
        return res

    def _on_sync_progress(self, fraction: float, message: str) -> None:
        if self._is_closing:
            return
        pct = max(0, min(100, int(round(float(fraction) * 100.0))))
        self.progress_bar.setValue(pct)
        self.lbl_status.setText(str(message))

    def _on_export_complete(self, result: SpatialBatchExportResult) -> None:
        self._active_worker = None
        if self._is_closing:
            return
        self.btn_run.setEnabled(True)
        self.btn_run.setText("Run Batch Export")
        self.progress_bar.setValue(100)
        self.last_result = result
        n_tbl = len(result.written_tables) + len(result.written_single_cell)
        n_fig = len(result.written_figures)
        msg = (
            f"Export complete ({result.export_mode}): "
            f"{n_tbl} table(s), {n_fig} figure(s) saved to {result.output_dir}"
        )
        if result.errors:
            msg += f" ({len(result.errors)} module warning(s))"
        self.lbl_status.setText(msg)
        iris_log("IRIS-Analyzer", "BatchExport", msg, flush=True)

    def _on_export_error(self, exc: Exception) -> None:
        self._active_worker = None
        if self._is_closing:
            return
        self.btn_run.setEnabled(True)
        self.btn_run.setText("Run Batch Export")
        self.lbl_status.setText(f"Batch export error: {exc}")
        iris_log("IRIS-Analyzer", "BatchExport", f"Batch export failed: {exc}", level="ERROR", flush=True)

    def closeEvent(self, event: Any) -> None:
        """Disconnect active worker callbacks cleanly before closing dialog."""
        self._is_closing = True
        try:
            self._progress_signal.disconnect(self._on_sync_progress)
        except Exception:
            pass
        worker = self._active_worker
        self._active_worker = None
        if worker is not None:
            for sig_name, slot in (
                ("returned", self._on_export_complete),
                ("errored", self._on_export_error),
            ):
                sig = getattr(worker, sig_name, None)
                if sig is not None and hasattr(sig, "disconnect"):
                    try:
                        sig.disconnect(slot)
                    except Exception:
                        try:
                            sig.disconnect()
                        except Exception:
                            pass
        super().closeEvent(event)
        return None


__all__ = [
    "EXPORT_MODE_OPTIONS",
    "SpatialBatchExportDialog",
]
