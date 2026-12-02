"""Panel configuration dialog for mapping multiplex channel indices to marker labels."""
from __future__ import annotations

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


class ViewerPanelConfigDialog(QDialog):
    """Dialog to map multiplexed image channel indices to biological marker labels."""

    def __init__(self, num_channels: int, parent=None):
        super().__init__(parent)
        self.num_channels = num_channels
        self.marker_panel = []

        self.setWindowTitle("IRIS — Marker Panel Configuration")
        self.resize(480, 550)
        self.setModal(True)

        self.setStyleSheet(DIALOG_DARK_THEME)
        self._init_ui()

    def _init_ui(self):
        layout = QVBoxLayout()
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(12)

        info_lbl = QLabel(
            f"Detected Dimension: {self.num_channels} Channels.\n"
            "Assign marker labels manually or upload a channel-to-marker mapping spreadsheet."
        )
        info_lbl.setStyleSheet(SECTION_SUBTITLE_STYLE)
        info_lbl.setWordWrap(True)
        layout.addWidget(info_lbl)

        io_row = QHBoxLayout()
        self.btn_load_sheet = QPushButton("Import Mapping Sheet (.csv / .xlsx)")
        self.btn_load_sheet.setStyleSheet(BUTTON_PRIMARY)
        self.btn_load_sheet.clicked.connect(self._import_panel_sheet)
        io_row.addWidget(self.btn_load_sheet)
        layout.addLayout(io_row)

        self.table = QTableWidget(self.num_channels, 2)
        self.table.setHorizontalHeaderLabels(["Channels", "Marker Labels"])
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.table.verticalHeader().setVisible(False)

        for idx in range(self.num_channels):
            chan_item = QTableWidgetItem(f"Channel {idx + 1}")
            chan_item.setFlags(chan_item.flags() & ~Qt.ItemIsEditable)
            chan_item.setTextAlignment(Qt.AlignCenter)
            self.table.setItem(idx, 0, chan_item)

            le = QLineEdit()
            le.setPlaceholderText(f"Marker label for Channel {idx + 1}")
            if idx == 0:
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

    def _import_panel_sheet(self):
        filepath, _ = QFileDialog.getOpenFileName(self, "Open Sheet", "", "File Extensions (*.csv *.xlsx *.xls)")
        if not filepath:
            return
        try:
            df = pd.read_csv(filepath) if filepath.endswith('.csv') else pd.read_excel(filepath)
            df.columns = [c.lower().strip() for c in df.columns]
            if 'channels' not in df.columns or 'markers' not in df.columns:
                raise KeyError("Columns must have header names designated explicitly: 'channels' and 'markers'.")

            for _, row in df.iterrows():
                try:
                    chan_idx = int(row['channels']) - 1
                    if 0 <= chan_idx < self.num_channels:
                        le = self.table.cellWidget(chan_idx, 1)
                        if isinstance(le, QLineEdit):
                            le.setText(str(row['markers']).strip())
                except Exception:
                    continue
            QMessageBox.information(self, "Success", "Channel-to-marker mapping template parsed successfully!")
        except Exception as e:
            QMessageBox.critical(self, "Parsing Discrepancy", f"Channel-to-marker mapping parsing exception: {str(e)}")

    def _validate_and_accept(self):
        panel_labels = []
        for idx in range(self.num_channels):
            le = self.table.cellWidget(idx, 1)
            text = le.text().strip() if isinstance(le, QLineEdit) else f"Ch_{idx + 1}"
            panel_labels.append(text if text else f"Ch_{idx + 1}")
        self.marker_panel = panel_labels
        self.accept()
