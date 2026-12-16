"""Unified dockable segmentation, disagreement QC, and feature extraction panel."""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence

from qtpy.QtCore import Signal
from qtpy.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from iris_viewer.widgets.artifact_qc_panel import ArtifactQCPanelWidget
from iris_viewer.widgets.disagreement_panel import DisagreementPanelWidget
from iris_viewer.widgets.feature_panel import FeaturePanelWidget
from iris_viewer.widgets.segmentation_pipeline_builder import (
    MultiSelectButton,
    PipelineBuilderWidget,
    PipelineGroupWidget,
    StepWidget,
)
from iris_viewer.widgets.segmentation_studio_dialog import SegmentationStudioDialog
from iris_viewer.widgets.styles import (
    COLOR_INFO,
    POPOUT_BUTTON_STYLE,
    SECTION_SUBTITLE_STYLE,
    SECTION_TITLE_STYLE,
    SHARED_DARK_THEME,
    create_section_card,
    segmented_nav_button_style,
)


class SegmentationPanelWidget(QWidget):
    """Dock widget combining Segmentation Pipelines, Disagreement QC, and Feature Extraction."""

    runSequence = Signal(dict)
    cancelSequence = Signal()
    previewRoiRequested = Signal(str, list)
    drawPreviewRoiRequested = Signal()
    clearPreviewRoiRequested = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setStyleSheet(SHARED_DARK_THEME)
        self.ctx = None
        self.popup_dialog: Optional[SegmentationStudioDialog] = None

        self._build_ui()

    def _build_ui(self) -> None:
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        main_layout = QVBoxLayout(self)
        main_layout.setContentsMargins(10, 10, 10, 10)
        main_layout.setSpacing(6)

        # Top Configuration Box
        config_box, cb = create_section_card(margins=(10, 6, 10, 10), spacing=8)

        header_row = QHBoxLayout()
        title = QLabel("Segmentation Module")
        title.setStyleSheet(SECTION_TITLE_STYLE)
        header_row.addWidget(title)
        header_row.addStretch()

        self.btn_studio_popout = QPushButton("⤢ Pop-up Window")
        self.btn_studio_popout.setToolTip("Open Segmentation Disagreement QC window")
        self.btn_studio_popout.setStyleSheet(POPOUT_BUTTON_STYLE)
        self.btn_studio_popout.setMinimumHeight(28)
        self.btn_studio_popout.clicked.connect(self.open_studio_dialog)
        header_row.addWidget(self.btn_studio_popout)
        cb.addLayout(header_row)

        nav_row = QHBoxLayout()
        nav_row.setSpacing(6)
        self.btn_nav_artifact_qc = QPushButton("1. Tissue QC")
        self.btn_nav_pipelines = QPushButton("2. Segment")
        self.btn_nav_disagreement = QPushButton("3. Review")
        self.btn_nav_features = QPushButton("4. Features")

        self.nav_buttons = [
            self.btn_nav_artifact_qc,
            self.btn_nav_pipelines,
            self.btn_nav_disagreement,
            self.btn_nav_features,
        ]
        for i, btn in enumerate(self.nav_buttons):
            btn.setCheckable(True)
            btn.setMinimumHeight(28)
            btn.clicked.connect(lambda _checked, idx=i: self._switch_sub_panel(idx))
            nav_row.addWidget(btn)
        self.btn_nav_pipelines.setChecked(True)
        cb.addLayout(nav_row)

        self.lbl_studio_summary = QLabel(
            "Tissue QC: Ready | Segment: Ready | Review: Ready | Features: Idle"
        )
        self.lbl_studio_summary.setStyleSheet(SECTION_SUBTITLE_STYLE)
        cb.addWidget(self.lbl_studio_summary)
        main_layout.addWidget(config_box)

        # Stacked Sub-panels
        self.stack = QStackedWidget()
        self.stack.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)

        # 0: Artifact QC Panel
        self.artifact_qc_panel = ArtifactQCPanelWidget(self)
        self.artifact_qc_panel.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.stack.addWidget(self.artifact_qc_panel)

        # 1: Pipeline Builder
        self.pipeline_builder = PipelineBuilderWidget(self)
        self.pipeline_builder.runSequence.connect(self.runSequence.emit)
        self.pipeline_builder.cancelSequence.connect(self.cancelSequence.emit)
        self.pipeline_builder.previewRoiRequested.connect(self.previewRoiRequested.emit)
        self.pipeline_builder.drawPreviewRoiRequested.connect(
            self.drawPreviewRoiRequested.emit
        )
        self.pipeline_builder.clearPreviewRoiRequested.connect(
            self._on_clear_preview_roi
        )
        self.pipeline_builder.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.stack.addWidget(self.pipeline_builder)

        # 2: Disagreement Panel
        self.disagreement_panel = DisagreementPanelWidget(self)
        self.disagreement_panel.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.stack.addWidget(self.disagreement_panel)

        # 3: Feature Panel
        self.feature_panel = FeaturePanelWidget(self)
        self.feature_panel.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.stack.addWidget(self.feature_panel)

        main_layout.addWidget(self.stack, 1)
        for sa in self.findChildren(QScrollArea):
            sa.setFrameShape(QFrame.NoFrame)
            sa.viewport().setAutoFillBackground(False)
            if sa.widget() is not None:
                sa.widget().setAutoFillBackground(False)
        self._switch_sub_panel(1)

    @property
    def lbl_disagreement_status(self) -> QLabel:
        return self.pipeline_builder.lbl_disagreement_status

    @property
    def lbl_consensus_status(self) -> QLabel:
        """Backward-compatible alias for lbl_disagreement_status."""
        return self.pipeline_builder.lbl_disagreement_status

    def open_studio_dialog(self) -> None:
        if self.popup_dialog is None:
            self.popup_dialog = SegmentationStudioDialog(
                parent=self.window(),
                ctx=self.ctx,
                disagreement_panel=self.disagreement_panel,
                feature_panel=self.feature_panel,
            )
        self.popup_dialog.refresh_data()
        self.popup_dialog.show()
        self.popup_dialog.raise_()
        self.popup_dialog.activateWindow()

    def _switch_sub_panel(self, idx: int) -> None:
        self.stack.setCurrentIndex(idx)
        self._update_nav_styles(idx)

    def _update_nav_styles(self, active_idx: int) -> None:
        for i, btn in enumerate(self.nav_buttons):
            is_active = i == active_idx
            btn.blockSignals(True)
            btn.setChecked(is_active)
            btn.blockSignals(False)
            btn.setStyleSheet(segmented_nav_button_style(is_active))

    def sync_available_results(
        self,
        methods: List[str],
        active_method: Optional[str] = None,
        cell_counts: Optional[Dict[str, int]] = None,
    ) -> None:
        """Synchronize completed segmentation group names across Disagreement & Feature panels."""
        self.disagreement_panel.update_available_methods(
            methods,
            active_method=active_method,
            cell_counts=cell_counts,
        )
        self.feature_panel.update_mask_sources(methods, active=active_method)

    def sync_sample_scope(
        self,
        all_samples: Sequence[str],
        active_samples: Optional[Sequence[str]] = None,
    ) -> None:
        """Synchronize sample scope lists across Artifact QC, Pipeline, and Feature panels."""
        self.artifact_qc_panel.set_samples(all_samples, active_samples)
        self.pipeline_builder.set_samples(all_samples, active_samples)
        self.feature_panel.set_samples(all_samples, active_samples)

    def update_channel_dropdowns(self, markers: list) -> None:
        self.artifact_qc_panel.update_channel_dropdowns(markers)
        self.pipeline_builder.update_channel_dropdowns(markers)

    def set_channel_providers(self, groups_provider, active_provider) -> None:
        """Forward dynamic channel-group and active-channel providers to selectors."""
        self.artifact_qc_panel.set_channel_providers(groups_provider, active_provider)
        self.pipeline_builder.set_channel_providers(groups_provider, active_provider)

    def clear_preview_roi(self, *, emit_signal: bool = True) -> None:
        """Clear interactive ROI preview shapes and preview mask overlays if present."""
        ctx = getattr(self, "ctx", None)
        state = getattr(ctx, "state", None) if ctx is not None else None
        if state is not None and hasattr(state, "preview_roi_bbox"):
            state.preview_roi_bbox = None
        viewer = getattr(ctx, "viewer", None) if ctx is not None else None
        if viewer is not None and hasattr(viewer, "layers"):
            for layer_name in (
                "Segmentation Preview ROI",
                "ROI Preview - Nuclear",
                "ROI Preview - Cytoplasm",
            ):
                if layer_name in viewer.layers:
                    try:
                        viewer.layers.remove(viewer.layers[layer_name])
                    except Exception:
                        pass
        legend = getattr(ctx, "legend_widget", None) if ctx is not None else None
        if legend is not None:
            remove_fn = getattr(legend, "remove_row", None) or getattr(
                legend, "remove_row_by_name", None
            )
            if callable(remove_fn):
                for layer_name in (
                    "Segmentation Preview ROI",
                    "ROI Preview - Nuclear",
                    "ROI Preview - Cytoplasm",
                ):
                    try:
                        remove_fn(layer_name)
                    except Exception:
                        pass
        if hasattr(self, "pipeline_builder") and hasattr(self.pipeline_builder, "btn_preview_roi"):
            self.pipeline_builder.btn_preview_roi.setEnabled(True)
        self.stop_progress("ROI preview cleared")
        if emit_signal and not getattr(self, "_emitting_clear_preview", False):
            self._emitting_clear_preview = True
            try:
                self.clearPreviewRoiRequested.emit()
            finally:
                self._emitting_clear_preview = False

    def _on_clear_preview_roi(self) -> None:
        self.clear_preview_roi(emit_signal=True)

    def clear_sample_state(self) -> None:
        """Reset sample-scoped Disagreement QC and Feature Extraction UI states."""
        self.disagreement_panel.clear_sample_state()
        self.feature_panel.clear_sample_state()

    def set_scale_calibration(self, scale_factor: float, calibrated: bool) -> None:
        """Broadcast spatial calibration state across segmentation sub-panels."""
        self.artifact_qc_panel.set_scale_calibration(scale_factor, calibrated)
        self.pipeline_builder.set_scale_calibration(scale_factor, calibrated)
        self.disagreement_panel.set_scale_calibration(scale_factor, calibrated)
        self.feature_panel.set_scale_calibration(scale_factor, calibrated)
        if self.popup_dialog is not None:
            self.popup_dialog.set_scale_calibration(scale_factor, calibrated)

    def update_available_methods(self, methods: list) -> None:
        self.pipeline_builder.update_available_methods(methods)

    def update_step_status(self, group_name: str, step_idx: int, status: str) -> None:
        self.pipeline_builder.update_step_status(group_name, step_idx, status)

    def set_progress(self, current: int, total: int, text: Optional[str] = None) -> None:
        """Forward progress updates to the pipeline builder progress bar and summary label."""
        self.pipeline_builder.set_progress(current, total, text=text)
        if text:
            self.lbl_studio_summary.setText(text)
            self.lbl_studio_summary.setStyleSheet(
                f"color: {COLOR_INFO}; font-size: 11px; font-weight: bold; "
                "background-color: transparent;"
            )

    def stop_progress(self, summary_text: Optional[str] = None) -> None:
        """Hide the progress bar and optionally update the summary text."""
        self.pipeline_builder.stop_progress()
        if summary_text is not None:
            self.lbl_studio_summary.setText(summary_text)
        self.lbl_studio_summary.setStyleSheet(SECTION_SUBTITLE_STYLE)

    def set_running_state(self, is_running: bool) -> None:
        self.pipeline_builder.set_running_state(is_running)
        if is_running:
            self.lbl_studio_summary.setText(
                "Tissue QC: Ready | Segment: Running... | Review: Pending | Features: Idle"
            )
            self.lbl_studio_summary.setStyleSheet(
                f"color: {COLOR_INFO}; font-size: 11px; font-weight: bold; "
                "background-color: transparent;"
            )
        else:
            self.lbl_studio_summary.setText(
                "Tissue QC: Ready | Segment: Ready | Review: Ready | Features: Idle"
            )
            self.lbl_studio_summary.setStyleSheet(SECTION_SUBTITLE_STYLE)


# Alias for backward compatibility
IrisSegmentationWidget = SegmentationPanelWidget

__all__ = [
    "ArtifactQCPanelWidget",
    "DisagreementPanelWidget",
    "MultiSelectButton",
    "StepWidget",
    "PipelineGroupWidget",
    "PipelineBuilderWidget",
    "SegmentationStudioDialog",
    "SegmentationPanelWidget",
    "IrisSegmentationWidget",
]
