"""Panel configuration dialog for mapping multiplex channel indices to marker labels.

- Supports selecting a subset of channels via checkboxes (Select All / Clear All)
- Pre-populates detected marker labels and deduplicates labels on confirmation
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Sequence

import pandas as pd
from qtpy.QtCore import Qt
from qtpy.QtWidgets import (
    QDialog,
    QFileDialog,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
)

from iris_viewer.widgets.styles import (
    BUTTON_CTA,
    BUTTON_PRIMARY,
    BUTTON_SECONDARY,
    DIALOG_DARK_THEME,
    SECTION_SUBTITLE_STYLE,
)


def _deduplicate_labels(names: Sequence[str]) -> List[str]:
    """Deduplicate marker labels case-insensitively with ``_2``, ``_3`` suffixes."""
    try:
        from iris_viewer.io.loaders import deduplicate_marker_names

        return list(deduplicate_marker_names(names))
    except ImportError:
        seen: set[str] = set()
        out: List[str] = []
        for idx, raw in enumerate(names):
            base = str(raw or "").strip() or f"Ch_{idx + 1}"
            cand = base
            suffix = 2
            while cand.lower() in seen:
                cand = f"{base}_{suffix}"
                suffix += 1
            seen.add(cand.lower())
            out.append(cand)
        return out


def _parse_mapping_sheet_local(filepath: str) -> Dict[int, str]:
    """Parse 0-based channel index to marker label mapping from CSV/XLSX."""
    lower_path = filepath.lower()
    df = pd.read_csv(filepath) if lower_path.endswith(".csv") else pd.read_excel(filepath)
    col_lookup = {str(c).lower().strip(): c for c in df.columns}
    chan_col = next(
        (col_lookup[k] for k in ("channels", "channel", "index") if k in col_lookup),
        None,
    )
    marker_col = next(
        (col_lookup[k] for k in ("markers", "marker", "name", "label") if k in col_lookup),
        None,
    )
    if chan_col is None or marker_col is None:
        raise KeyError(
            "Columns must include channel ('channels'/'channel'/'index') and "
            "marker ('markers'/'marker'/'name'/'label') headers."
        )

    raw_pairs: List[tuple[int, str]] = []
    for _, row in df.iterrows():
        try:
            raw_idx = int(float(row[chan_col]))
        except (TypeError, ValueError):
            continue
        label_val = row[marker_col]
        if pd.isna(label_val):
            continue
        label = str(label_val).strip()
        if label:
            raw_pairs.append((raw_idx, label))

    if not raw_pairs:
        return {}
    offset = 0 if min(idx for idx, _ in raw_pairs) == 0 else 1
    return {idx - offset: lbl for idx, lbl in raw_pairs if (idx - offset) >= 0}


class ViewerPanelConfigDialog(QDialog):
    """Dialog to map multiplexed image channel indices to biological marker labels."""

    def __init__(
        self,
        num_channels: int,
        parent=None,
        initial_markers: Optional[Sequence[str]] = None,
    ):
        super().__init__(parent)
        self.num_channels = int(num_channels)
        self._initial_markers: List[str] = (
            [str(m).strip() if m is not None else "" for m in initial_markers]
            if initial_markers
            else []
        )
        self.marker_panel: List[str] = []
        self.selected_channel_indices: List[int] = list(range(self.num_channels))

        self.setWindowTitle("IRIS — Marker Panel Configuration")
        self.resize(500, 560)
        self.setModal(True)

        self.setStyleSheet(DIALOG_DARK_THEME)
        self._init_ui()

    def _init_ui(self):
        layout = QVBoxLayout()
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(12)

        info_lbl = QLabel(
            f"Detected Dimension: {self.num_channels} Channels.\n"
            "Select channels to load and assign marker labels manually or upload a "
            "channel-to-marker mapping spreadsheet."
        )
        info_lbl.setStyleSheet(SECTION_SUBTITLE_STYLE)
        info_lbl.setWordWrap(True)
        layout.addWidget(info_lbl)

        io_row = QHBoxLayout()
        io_row.setSpacing(8)
        self.btn_load_sheet = QPushButton("Import Mapping Sheet (.csv / .xlsx)")
        self.btn_load_sheet.setStyleSheet(BUTTON_PRIMARY)
        self.btn_load_sheet.clicked.connect(self._import_panel_sheet)
        io_row.addWidget(self.btn_load_sheet, 1)

        self.btn_select_all = QPushButton("Select All")
        self.btn_select_all.setStyleSheet(BUTTON_SECONDARY)
        self.btn_select_all.clicked.connect(lambda: self._set_all_channels_checked(True))
        io_row.addWidget(self.btn_select_all)

        self.btn_clear_all = QPushButton("Clear All")
        self.btn_clear_all.setStyleSheet(BUTTON_SECONDARY)
        self.btn_clear_all.clicked.connect(lambda: self._set_all_channels_checked(False))
        io_row.addWidget(self.btn_clear_all)
        layout.addLayout(io_row)

        self.table = QTableWidget(self.num_channels, 2)
        self.table.setHorizontalHeaderLabels(["Channels", "Marker Labels"])
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.table.verticalHeader().setVisible(False)

        for idx in range(self.num_channels):
            chan_item = QTableWidgetItem(f"Channel {idx + 1}")
            chan_item.setFlags(
                (chan_item.flags() & ~Qt.ItemIsEditable) | Qt.ItemIsUserCheckable
            )
            chan_item.setCheckState(Qt.Checked)
            chan_item.setTextAlignment(Qt.AlignCenter)
            self.table.setItem(idx, 0, chan_item)

            le = QLineEdit()
            le.setPlaceholderText(f"Marker label for Channel {idx + 1}")
            if self._initial_markers:
                if idx < len(self._initial_markers) and self._initial_markers[idx]:
                    le.setText(self._initial_markers[idx])
            elif idx == 0:
                le.setText("DAPI")
            self.table.setCellWidget(idx, 1, le)

        layout.addWidget(self.table)

        btn_row = QHBoxLayout()
        btn_row.addStretch()
        self.btn_cancel = QPushButton("Cancel")
        self.btn_cancel.setStyleSheet(BUTTON_SECONDARY)
        self.btn_cancel.clicked.connect(self.reject)
        btn_row.addWidget(self.btn_cancel)

        self.btn_confirm = QPushButton("Confirm Channel to Marker Mapping")
        self.btn_confirm.setStyleSheet(BUTTON_CTA)
        self.btn_confirm.clicked.connect(self._validate_and_accept)
        btn_row.addWidget(self.btn_confirm)
        layout.addLayout(btn_row)

        self.setLayout(layout)

    def _set_all_channels_checked(self, checked: bool) -> None:
        """Check or uncheck every channel row in the mapping table."""
        state = Qt.Checked if checked else Qt.Unchecked
        for idx in range(self.num_channels):
            item = self.table.item(idx, 0)
            if item is not None:
                item.setCheckState(state)

    def _import_panel_sheet(self):
        filepath, _ = QFileDialog.getOpenFileName(
            self,
            "Open Sheet",
            "",
            "Mapping Sheets (*.csv *.xlsx *.xls);;All Files (*)",
        )
        if not filepath:
            return
        try:
            try:
                from iris_viewer.io.loaders import parse_channel_mapping_dict

                mapping = parse_channel_mapping_dict(Path(filepath))
            except ImportError:
                mapping = _parse_mapping_sheet_local(filepath)

            for chan_idx, marker_name in mapping.items():
                if 0 <= int(chan_idx) < self.num_channels:
                    le = self.table.cellWidget(int(chan_idx), 1)
                    if isinstance(le, QLineEdit):
                        le.setText(str(marker_name).strip())
            QMessageBox.information(
                self,
                "Success",
                "Channel-to-marker mapping template parsed successfully!",
            )
        except Exception as e:
            QMessageBox.critical(
                self,
                "Parsing Discrepancy",
                f"Channel-to-marker mapping parsing exception: {str(e)}",
            )

    def _validate_and_accept(self):
        selected_indices: List[int] = []
        raw_labels: List[str] = []
        for idx in range(self.num_channels):
            item = self.table.item(idx, 0)
            if item is not None and item.checkState() != Qt.Checked:
                continue
            selected_indices.append(idx)
            le = self.table.cellWidget(idx, 1)
            text = le.text().strip() if isinstance(le, QLineEdit) else ""
            raw_labels.append(text if text else f"Ch_{idx + 1}")

        if not selected_indices:
            QMessageBox.warning(
                self,
                "No Channels Selected",
                "Select at least one channel before confirming.",
            )
            return

        self.selected_channel_indices = selected_indices
        self.marker_panel = _deduplicate_labels(raw_labels)
        self.accept()
