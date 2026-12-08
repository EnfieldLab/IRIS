"""Cohort Gating Assessment & Sample Impact Window.

- Evaluates gating yields and percentages across multi-sample cohorts (scoped to parent population when sub-gating).
- Provides per-sample bar charts, statistical summaries, and UTF-8 CSV exports.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure
from qtpy.QtCore import Qt, Signal
from qtpy.QtGui import QColor
from qtpy.QtWidgets import (
    QComboBox,
    QDialog,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
)

from iris_common.widgets.sample_scope import (
    SCOPE_ACTIVE,
    SCOPE_ALL,
    SCOPE_SELECTED,
    _normalize_sample_name,
)
from iris_common.widgets.theme import (
    BUTTON_CTA,
    COLOR_CARD_BG,
    COLOR_CARD_BORDER,
    COLOR_CTA_HOVER,
    COLOR_DANGER,
    COLOR_INFO,
    COLOR_MUTED,
    COLOR_STUDIO,
    COLOR_TEXT_HEADER,
    CONFIDENCE_HIGH_COLOR,
    DIALOG_DARK_THEME,
    PUBLICATION_RC_PRESETS,
    configure_independent_window,
    create_section_card,
    style_section_header,
)
from iris_viewer.widgets.phenotyping.thresholding import find_sample_column

_IRIS_DARK_RC = PUBLICATION_RC_PRESETS["IRIS Dark"]

_LEGACY_SCOPE_MAP = {
    "All Samples (Cohort)": SCOPE_ALL,
    "Selected Sample": SCOPE_SELECTED,
    "Actively Loaded Sample": SCOPE_ACTIVE,
}


class _ScopeComboBox(QComboBox):
    """QComboBox accepting canonical and legacy scope labels seamlessly."""

    @staticmethod
    def _normalize_label(text: str) -> str:
        return _LEGACY_SCOPE_MAP.get(text, text)

    def findText(self, text: str, *args, **kwargs) -> int:
        """Find item index for canonical or legacy scope text.

        Args:
            text: Scope label to look up.
            *args: Positional arguments forwarded to ``QComboBox.findText``.
            **kwargs: Keyword arguments forwarded to ``QComboBox.findText``.

        Returns:
            Matching combo box item index, or ``-1`` if absent.
        """
        idx = super().findText(text, *args, **kwargs)
        if idx < 0:
            mapped = self._normalize_label(text)
            if mapped != text:
                return super().findText(mapped, *args, **kwargs)
        return idx

    def setCurrentText(self, text: str) -> None:
        """Select scope entry after normalizing legacy labels.

        Args:
            text: Scope label to select.
        """
        super().setCurrentText(self._normalize_label(text))


class SampleImpactDialog(QDialog):
    """Window evaluating the impact of the current gating threshold across samples.

    Displays a real-time horizontal distribution chart and breakdown table for
    cohort, selected, or actively loaded samples.
    """
    sampleSelected = Signal(str)

    def __init__(self, parent=None):
        """Initialize the Cohort Gating Assessment dialog.

        Args:
            parent: Optional parent Qt widget.
        """
        super().__init__(parent)
        self.setWindowTitle("Cohort Gating Assessment")
        self.resize(900, 640)
        self.setMinimumSize(750, 500)
        configure_independent_window(self)
        self.setStyleSheet(DIALOG_DARK_THEME)

        self.last_df: Optional[pd.DataFrame] = None
        self.last_mask: Optional[np.ndarray] = None
        self.last_parent_mask: Optional[np.ndarray] = None
        self.last_parent_label: Optional[str] = None
        self.last_gate_label: str = "Active Gate"
        self.last_mx: str = "Marker X"
        self.last_my: str = "Marker Y"
        self.current_stats: List[Dict[str, Any]] = []

        self._build_ui()

    def _build_ui(self):
        main_layout = QVBoxLayout(self)
        main_layout.setContentsMargins(12, 12, 12, 12)
        main_layout.setSpacing(10)

        # Top Control Row
        top_bar = QHBoxLayout()
        top_bar.addWidget(QLabel("Scope:"))
        self.combo_scope = _ScopeComboBox()
        self.combo_scope.addItems([SCOPE_ALL, SCOPE_SELECTED, SCOPE_ACTIVE])
        self.combo_scope.currentIndexChanged.connect(self._recalculate)
        top_bar.addWidget(self.combo_scope)

        top_bar.addWidget(QLabel("Sort By:"))
        self.combo_sort = QComboBox()
        self.combo_sort.addItems(["% Positive (High to Low)", "% Positive (Low to High)", "Sample Name (A-Z)", "Total Cells"])
        self.combo_sort.currentIndexChanged.connect(self._recalculate)
        top_bar.addWidget(self.combo_sort)

        top_bar.addStretch(1)

        self.btn_export = QPushButton("Export CSV")
        self.btn_export.setStyleSheet(BUTTON_CTA)
        self.btn_export.setMinimumHeight(28)
        self.btn_export.clicked.connect(self._export_csv)
        top_bar.addWidget(self.btn_export)

        main_layout.addLayout(top_bar)

        # KPI Summary Banner Box (Title placed inside card)
        self.box_kpi, bl_kpi = create_section_card("Cohort Gating Assessment")

        row_kpi_vals = QHBoxLayout()
        self.lbl_gate_desc = QLabel("Active Gate: None")
        self.lbl_gate_desc.setStyleSheet(
            f"color: {CONFIDENCE_HIGH_COLOR}; font-weight: bold; font-size: 12px;"
        )
        row_kpi_vals.addWidget(self.lbl_gate_desc)

        self.lbl_cohort_stats = QLabel("Cohort Total: 0 / 0 cells (0.0%)")
        self.lbl_cohort_stats.setStyleSheet(
            f"color: {COLOR_INFO}; font-weight: bold; font-size: 12px;"
        )
        row_kpi_vals.addWidget(self.lbl_cohort_stats)

        self.lbl_sample_range = QLabel("Sample Range: 0.0% - 0.0% | Mean: 0.0%")
        style_section_header(self.lbl_sample_range, subtitle=True)
        row_kpi_vals.addWidget(self.lbl_sample_range)
        row_kpi_vals.addStretch(1)
        bl_kpi.addLayout(row_kpi_vals)

        main_layout.addWidget(self.box_kpi)

        # Splitter: Left chart, Right table
        splitter = QSplitter(Qt.Horizontal)

        # Chart container
        chart_box, bl_chart = create_section_card("Per-Sample Positive Distribution")

        self.figure = Figure(figsize=(5.5, 5.0), dpi=90)
        self.figure.patch.set_facecolor(_IRIS_DARK_RC["figure.facecolor"])
        self.canvas = FigureCanvas(self.figure)
        bl_chart.addWidget(self.canvas)
        splitter.addWidget(chart_box)

        # Table container
        table_box, bl_table = create_section_card("Sample Breakdown Table")

        self.table = QTableWidget(0, 6)
        self.table.setHorizontalHeaderLabels(["Sample", "Total Cells", "Positive", "% Positive", "Negative", "% Negative"])
        self.table.verticalHeader().setVisible(False)
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.setAlternatingRowColors(True)
        self.table.itemDoubleClicked.connect(lambda it: self.sampleSelected.emit(self.table.item(it.row(), 0).text()))
        bl_table.addWidget(self.table)
        splitter.addWidget(table_box)

        splitter.setSizes([460, 440])
        main_layout.addWidget(splitter, 1)

    def update_distribution(
        self,
        df: Optional[pd.DataFrame],
        positive_mask: Optional[np.ndarray],
        gate_label: str,
        mx: str,
        my: str,
        selected_samples: Optional[List[str]] = None,
        active_sample: Optional[str] = None,
        parent_mask: Optional[np.ndarray] = None,
        parent_label: Optional[str] = None,
    ):
        """Update cross-sample calculations and redraw distribution charts.

        Args:
            df: Feature table containing per-cell marker intensities and sample IDs.
            positive_mask: Boolean mask selecting cells passing the current gate.
            gate_label: Display label describing the active gate.
            mx: Marker name plotted on the X axis.
            my: Marker name plotted on the Y axis.
            selected_samples: Optional list of selected sample names for scoped filtering.
            active_sample: Optional currently active sample name.
            parent_mask: Optional boolean mask restricting denominators to a parent gate.
            parent_label: Optional parent gate label displayed in the summary banner.
        """
        self.last_df = df
        self.last_mask = positive_mask
        self.last_parent_mask = parent_mask
        self.last_parent_label = parent_label
        self.last_gate_label = gate_label
        self.last_mx = mx
        self.last_my = my
        self.selected_samples = selected_samples or []
        self.active_sample = active_sample
        self._recalculate()

    def _recalculate(self):
        if self.last_df is None or self.last_df.empty or self.last_mask is None:
            self._render_empty()
            return

        df = self.last_df
        sample_col = find_sample_column(df)
        if sample_col is None:
            df = df.copy()
            df['Sample'] = "Sample_1"
            sample_col = 'Sample'

        scope = self.combo_scope.currentText()
        mask = np.asarray(self.last_mask, dtype=bool)

        scope_mask = np.ones(len(df), dtype=bool)
        if scope.startswith("Selected") and getattr(self, "selected_samples", None):
            norm_targets = {_normalize_sample_name(s) for s in self.selected_samples}
            exact_targets = {str(s).strip() for s in self.selected_samples}
            s_vals = df[sample_col].where(df[sample_col].notna(), "").astype(str).str.strip()
            scope_mask = scope_mask & (
                s_vals.isin(exact_targets) | s_vals.map(_normalize_sample_name).isin(norm_targets)
            ).to_numpy()
        elif scope.startswith("Active") and getattr(self, "active_sample", None):
            act_str = str(self.active_sample).strip()
            act_norm = _normalize_sample_name(act_str)
            s_vals = df[sample_col].where(df[sample_col].notna(), "").astype(str).str.strip()
            scope_mask = scope_mask & (
                (s_vals == act_str) | (s_vals.map(_normalize_sample_name) == act_norm)
            ).to_numpy()

        scoped_df = df[scope_mask]
        if len(scoped_df) == 0:
            self._render_empty("No cells match selected sample scope.")
            return

        has_parent = (
            self.last_parent_mask is not None
            and len(self.last_parent_mask) == len(df)
        )
        parent_arr = (
            np.asarray(self.last_parent_mask, dtype=bool)
            if has_parent
            else np.ones(len(df), dtype=bool)
        )
        eval_indices = scope_mask & parent_arr
        sub_df = df[eval_indices]
        sub_mask = mask[eval_indices]

        sample_stats = []
        unique_samples = list(
            dict.fromkeys(
                scoped_df[sample_col].where(scoped_df[sample_col].notna(), "").astype(str).tolist()
            )
        )

        total_pos_all = int(sub_mask.sum())
        total_cells_all = len(sub_df)
        pct_all = (total_pos_all / total_cells_all) * 100.0 if total_cells_all > 0 else 0.0

        sub_sample_vals = (
            sub_df[sample_col].where(sub_df[sample_col].notna(), "").astype(str).to_numpy()
            if len(sub_df) > 0
            else np.empty(0, dtype=object)
        )
        for s_name in unique_samples:
            s_mask = sub_sample_vals == str(s_name)
            s_tot = int(s_mask.sum())
            s_pos = int((s_mask & sub_mask).sum()) if s_tot > 0 else 0
            s_pct = (s_pos / s_tot) * 100.0 if s_tot > 0 else 0.0
            s_neg = s_tot - s_pos
            s_neg_pct = (100.0 - s_pct) if s_tot > 0 else 0.0
            sample_stats.append({
                'sample': str(s_name),
                'total': s_tot,
                'positive': s_pos,
                'pct_pos': s_pct,
                'negative': s_neg,
                'pct_neg': s_neg_pct
            })

        sort_opt = self.combo_sort.currentText()
        if "High to Low" in sort_opt:
            sample_stats.sort(key=lambda x: x['pct_pos'], reverse=True)
        elif "Low to High" in sort_opt:
            sample_stats.sort(key=lambda x: x['pct_pos'])
        elif "A-Z" in sort_opt:
            sample_stats.sort(key=lambda x: x['sample'])
        else:
            sample_stats.sort(key=lambda x: x['total'], reverse=True)

        self.current_stats = sample_stats

        pct_list = [s['pct_pos'] for s in sample_stats]
        min_p, max_p = (min(pct_list), max(pct_list)) if pct_list else (0.0, 0.0)
        mean_p = float(np.mean(pct_list)) if pct_list else 0.0

        parent_suffix = (
            f" | Parent: {self.last_parent_label}" if getattr(self, "last_parent_label", None) else ""
        )
        self.lbl_gate_desc.setText(
            f"Active Gate: {self.last_gate_label} ({self.last_mx}/{self.last_my}){parent_suffix}"
        )
        self.lbl_cohort_stats.setText(f"Cohort Total: {total_pos_all:,} / {total_cells_all:,} cells ({pct_all:.1f}%)")
        self.lbl_sample_range.setText(f"Samples: {len(sample_stats)} | Range: {min_p:.1f}% - {max_p:.1f}% | Mean: {mean_p:.1f}%")

        self.table.setRowCount(len(sample_stats))
        for r, st in enumerate(sample_stats):
            vals = [
                st['sample'],
                f"{st['total']:,}",
                f"{st['positive']:,}",
                f"{st['pct_pos']:.1f}%",
                f"{st['negative']:,}",
                f"{st['pct_neg']:.1f}%"
            ]
            for c, text in enumerate(vals):
                it = QTableWidgetItem(text)
                it.setForeground(QColor("#E0E0E0"))
                if c > 0:
                    it.setTextAlignment(Qt.AlignCenter)
                self.table.setItem(r, c, it)

        self.figure.clear()
        ax = self.figure.add_subplot(111)
        ax.set_facecolor(_IRIS_DARK_RC["axes.facecolor"])

        chart_samples = sample_stats[:35]
        names = [s['sample'] for s in chart_samples][::-1]
        pcts = [s['pct_pos'] for s in chart_samples][::-1]
        y_pos = np.arange(len(names))

        colors = [COLOR_CTA_HOVER if p >= mean_p else COLOR_STUDIO for p in pcts]
        ax.barh(
            y_pos,
            pcts,
            color=colors,
            height=0.65,
            edgecolor=_IRIS_DARK_RC["axes.facecolor"],
            alpha=0.85,
        )
        ax.axvline(
            mean_p,
            color=COLOR_DANGER,
            linestyle='--',
            linewidth=1.5,
            label=f"Mean: {mean_p:.1f}%",
        )

        ax.set_yticks(y_pos)
        ax.set_yticklabels(names, fontsize=8, color=COLOR_TEXT_HEADER)
        ax.set_xlabel("% Positive Cells", color=COLOR_TEXT_HEADER, fontsize=10)
        ax.set_xlim(0, max(100.0, max_p * 1.05 if max_p > 0 else 100.0))
        ax.tick_params(colors=COLOR_MUTED, labelsize=8)
        for sp in ax.spines.values():
            sp.set_color(COLOR_CARD_BORDER)
        ax.grid(True, color=COLOR_CARD_BORDER, linestyle='--', linewidth=0.5, alpha=0.5, axis='x')
        ax.legend(
            loc='lower right',
            facecolor=COLOR_CARD_BG,
            edgecolor=COLOR_CARD_BORDER,
            labelcolor=COLOR_TEXT_HEADER,
            fontsize=8,
        )

        self.figure.tight_layout()
        self.canvas.draw()

    def _render_empty(self, msg="No active data available."):
        self.table.setRowCount(0)
        self.figure.clear()
        ax = self.figure.add_subplot(111)
        ax.set_facecolor(_IRIS_DARK_RC["axes.facecolor"])
        for sp in ax.spines.values():
            sp.set_color(COLOR_CARD_BORDER)
        ax.text(0.5, 0.5, msg, color=COLOR_MUTED, ha='center', va='center', fontsize=11)
        self.canvas.draw()

    def _export_csv(self):
        if not self.current_stats:
            QMessageBox.warning(self, "No Data", "No sample statistics to export.")
            return
        path, _ = QFileDialog.getSaveFileName(self, "Export Sample Gating Distribution", "sample_gating_distribution.csv", "CSV (*.csv)")
        if path:
            pd.DataFrame(self.current_stats).to_csv(path, index=False, encoding="utf-8")
            QMessageBox.information(self, "Export Complete", f"Saved sample statistics to {Path(path).name}")
