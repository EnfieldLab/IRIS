"""Comprehensive Round 8 verification suite covering:

1. Item 1 (`legend.py`):
   - Channel right-click menu excludes "Solo Channel" and "Change Channel Color..."
     while preserving group assignment/removal actions.
   - `_ChannelGroupSection` has `btn_solo is None`, borderless chevron toggles,
     #262930 container styling, and "Channels" sub-section label.
   - `Samples (N)` header replaces `btn_collapse_all_samples` with `Show All` / `Hide All`
     (`btn_show_all_samples` / `btn_hide_all_samples`, `set_all_samples_visibility`) while
     preserving `_collapse_all_samples()`.
2. Item 2 (`disagreement_panel.py`, `segmentation_studio_dialog.py`, `review_service.py`):
   - Hands-free `[1..9]`, `[0]`, `[Space]` keyboard curation + auto-advance across both
     `SegmentationStudioDialog` and docked `DisagreementPanelWidget`, with `ShortcutOverride`
     and editable input (`spin_threshold` / `QLineEdit`) focus protection.
   - Color-coded Active Marker row under `"Hotspot #xxx"` in Composite Overlay &
     Side-by-Side Per Method modes plus `mini_marker_row` and live sync from `Legend`.
   - Manual `0.00-1.00` `spin_threshold` two-way sync, `180 ms` debounced slider drag,
     threshold clamping, and re-entrancy protection.
3. Item 3 (`controller.py`, `multi_sample_service.py`, `review_service.py`):
   - Animated IRIS blinking GIF (`ctrl.iris_welcome`) raised over `QtWelcomeWidget` at
     startup, hidden on single/multi-sample load, and restored on Clear Canvas.
   - Zero Qt stylesheet parse warnings, zero non-empty `QGroupBox` titles, and zero emojis
     across all Round 8 modified `src/` files.
"""
from __future__ import annotations

import pathlib
import re
import time
from typing import List

import napari
import numpy as np
import pytest
import tifffile
from qtpy.QtCore import QEvent, Qt, QtMsgType, qInstallMessageHandler
from qtpy.QtGui import QColor, QKeyEvent, QMovie
from qtpy.QtTest import QTest
from qtpy.QtWidgets import (
    QApplication,
    QDoubleSpinBox,
    QFrame,
    QGroupBox,
    QLabel,
    QLineEdit,
    QWidget,
)

from iris_viewer.app.controller import ViewerController
from iris_viewer.engine.curation import NO_CELL_CHOICE
from iris_viewer.engine.disagreement import compute_model_disagreement
from iris_viewer.widgets.disagreement_panel import resolve_patch_channels_from_ctx
from iris_viewer.widgets.legend import ViewerLegendWidget
from iris_viewer.widgets.segmentation_studio_dialog import SegmentationStudioDialog

ROUND8_SRC_FILES = [
    "src/iris_viewer/widgets/legend.py",
    "src/iris_viewer/widgets/disagreement_panel.py",
    "src/iris_viewer/widgets/segmentation_studio_dialog.py",
    "src/iris_viewer/app/controller.py",
    "src/iris_viewer/app/services/multi_sample_service.py",
    "src/iris_viewer/app/services/review_service.py",
]


@pytest.fixture(scope="module")
def qapp():
    return QApplication.instance() or QApplication([])


def _pump_until(qapp: QApplication, predicate, timeout_s: float = 20.0) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        qapp.processEvents()
        if predicate():
            return
        time.sleep(0.02)
    qapp.processEvents()
    assert predicate(), f"Timed out after {timeout_s}s waiting for condition"


def _close_controller(ctrl: ViewerController, qapp: QApplication) -> None:
    sp = getattr(ctrl, "segmentation_panel", None)
    if sp is not None and getattr(sp, "popup_dialog", None) is not None:
        try:
            sp.popup_dialog.close()
        except Exception:
            pass
    try:
        ctrl.viewer.close()
    except Exception:
        pass
    qapp.processEvents()


def _populate_three_model_fixture(
    ctrl: ViewerController,
    *,
    markers: List[str] | None = None,
    visible_markers: set[str] | None = None,
) -> None:
    """Populate *ctrl* with channel layers, 3-model masks, and a DisagreementReport."""
    h, w = 120, 120
    markers = markers or ["DAPI", "PanCK", "Ki67"]
    visible_markers = visible_markers if visible_markers is not None else {"DAPI", "PanCK"}
    default_colors = {
        "DAPI": "#4488FF",
        "PanCK": "#FFCC00",
        "Ki67": "#FF3366",
    }

    img = np.zeros((len(markers), h, w), dtype=np.float32)
    img[0, 12:22, 12:20] = 900.0
    img[0, 12:22, 26:34] = 900.0
    img[0, 46:58, 12:24] = 850.0
    img[0, 92:102, 92:102] = 950.0
    if len(markers) > 1:
        img[1, 10:25, 10:36] = 750.0
        img[1, 44:60, 10:30] = 700.0
    if len(markers) > 2:
        img[2, 12:22, 12:34] = 650.0

    nuc_a = np.zeros((h, w), dtype=np.uint32)
    cyto_a = np.zeros((h, w), dtype=np.uint32)
    nuc_a[10:24, 10:36] = 1
    cyto_a[8:26, 8:38] = 1
    nuc_a[46:58, 10:20] = 2
    cyto_a[44:60, 8:22] = 2
    nuc_a[10:24, 80:94] = 3
    cyto_a[8:26, 78:96] = 3
    nuc_a[90:104, 90:104] = 4
    cyto_a[88:106, 88:106] = 4

    nuc_b = np.zeros((h, w), dtype=np.uint32)
    cyto_b = np.zeros((h, w), dtype=np.uint32)
    nuc_b[10:24, 10:22] = 1
    cyto_b[8:26, 8:22] = 1
    nuc_b[10:24, 24:36] = 2
    cyto_b[8:26, 23:38] = 2
    nuc_b[46:58, 16:28] = 3
    cyto_b[44:60, 15:30] = 3
    nuc_b[90:104, 90:104] = 4
    cyto_b[88:106, 88:106] = 4

    nuc_c = nuc_b.copy()
    cyto_c = cyto_b.copy()

    ctrl.state.raw_image = img
    ctrl.state.markers = list(markers)
    ctrl.state.current_sample_name = "SampleR8"

    for idx, m_name in enumerate(markers):
        hex_c = default_colors.get(m_name, "#00E5FF")
        ctrl.state.channel_colors[m_name] = hex_c
        ctrl.state.channel_colors[m_name.lower()] = hex_c
        ctrl.state.channel_colors[m_name.upper()] = hex_c
        lyr = ctrl.viewer.add_image(
            img[idx],
            name=m_name,
            colormap="gray",
            visible=(m_name in visible_markers),
            metadata={"marker": m_name, "layer_type": "channel"},
        )
        ctrl.legend_widget.add_channel_row(lyr, m_name, hex_c)

    ctrl.state.segmentation_results = {
        "ModelA": {"nuclear": nuc_a, "cytoplasm": cyto_a},
        "ModelB": {"nuclear": nuc_b, "cytoplasm": cyto_b},
        "ModelC": {"nuclear": nuc_c, "cytoplasm": cyto_c},
    }
    ctrl.disagreement_panel.update_available_methods(
        ["ModelA", "ModelB", "ModelC"], active_method="ModelA"
    )
    ctrl.disagreement_panel.combo_ref_method.setCurrentText("ModelA")
    report = compute_model_disagreement(
        ctrl.state.segmentation_results,
        compare_mode="Nuclear Masks",
        reference_method="ModelA",
        iou_threshold=0.75,
    )
    ctrl.state.disagreement_report = report
    ctrl.review_svc.render_disagreement_overlays(report)


def _send_shortcut_and_key(
    target: QWidget, key: int, text: str = ""
) -> tuple[QKeyEvent, QKeyEvent]:
    sc_ev = QKeyEvent(QEvent.ShortcutOverride, key, Qt.NoModifier, text)
    QApplication.sendEvent(target, sc_ev)
    kp_ev = QKeyEvent(QEvent.KeyPress, key, Qt.NoModifier, text)
    QApplication.sendEvent(target, kp_ev)
    kr_ev = QKeyEvent(QEvent.KeyRelease, key, Qt.NoModifier, text)
    QApplication.sendEvent(target, kr_ev)
    return sc_ev, kp_ev


def _pill_marker_colors(pill_widgets: List[QWidget]) -> List[tuple[str, str]]:
    out: List[tuple[str, str]] = []
    for pill in pill_widgets:
        lbl = pill.findChild(QLabel)
        swatch = pill.findChild(QFrame)
        name = lbl.text() if lbl is not None else ""
        style = swatch.styleSheet() if swatch is not None else ""
        match = re.search(r"background-color:\s*(#[0-9a-fA-F]{6})", style)
        out.append((name, match.group(1).lower() if match else ""))
    return out


# ---------------------------------------------------------------------------
# Item 1: Legend Cleanup, Chevrons, Dark Styling, and Show/Hide All Samples
# ---------------------------------------------------------------------------


def test_round8_legend_context_menu_chevrons_dark_surface_and_show_hide_all(qapp):
    """Verify Legend right-click menu, borderless chevrons, #262930 styling, Show/Hide All."""
    viewer = napari.Viewer(show=False)
    legend = ViewerLegendWidget(viewer)
    try:
        markers = ["DAPI", "PanCK", "CD3", "CD8", "Ki67"]
        dummy = np.zeros((16, 16), dtype=np.uint8)
        for m in markers:
            lyr = viewer.add_image(
                dummy,
                name=m,
                colormap="gray",
                visible=(m in {"DAPI", "PanCK"}),
                metadata={"marker": m, "layer_type": "channel"},
            )
            legend.add_channel_row(lyr, m, "#44AAFF")

        legend.create_channel_group("Tumor", ["DAPI", "PanCK", "Ki67"])

        # Right-click menu inside group excludes Solo Channel & Change Channel Color...
        menu_grouped = legend._build_channel_context_menu("PanCK", current_group="Tumor")
        assert not any(act.isSeparator() for act in menu_grouped.actions())
        texts_grouped = [act.text() for act in menu_grouped.actions()]
        assert texts_grouped == [
            "+ Add to New Group...",
            "Assign to Groups",
            'Remove from "Tumor"',
            "Remove from All Groups",
        ]
        assert "Solo Channel" not in texts_grouped
        assert "Change Channel Color..." not in texts_grouped

        # Right-click menu for unassigned channel preserves group assignment options
        menu_unassigned = legend._build_channel_context_menu("CD3", current_group=None)
        texts_unassigned = [act.text() for act in menu_unassigned.actions()]
        assert "+ Add to New Group..." in texts_unassigned
        assert "Assign to Groups" in texts_unassigned
        assert "Solo Channel" not in texts_unassigned
        assert "Change Channel Color..." not in texts_unassigned

        assign_act = next(a for a in menu_unassigned.actions() if a.text() == "Assign to Groups")
        tumor_sub = next(a for a in assign_act.menu().actions() if a.text() == "Tumor")
        assert tumor_sub.isChecked() is False
        tumor_sub.trigger()
        assert "CD3" in legend.channel_groups["Tumor"]

        # Section headers have btn_solo is None, borderless chevrons, #262930 styling, "Channels"
        sec_tumor = legend._channel_group_widgets["Tumor"]
        u_sec = legend._ungrouped_section
        assert sec_tumor.btn_solo is None
        assert u_sec is not None
        assert u_sec.btn_solo is None
        assert u_sec.lbl_title.text() == "Channels (0/1)"
        assert "Ungrouped Channels" not in u_sec.lbl_title.text()

        assert sec_tumor.btn_expand.text() == "\u25be"
        assert "border: none" in sec_tumor.btn_expand.styleSheet().lower()
        assert "#262930" in sec_tumor.styleSheet()
        assert "#14161d" not in sec_tumor.styleSheet().lower()
        assert "#363c49" in sec_tumor.styleSheet().lower()

        sec_tumor.btn_expand.click()
        assert sec_tumor.expanded is False
        assert sec_tumor.btn_expand.text() == "\u25b8"
        assert sec_tumor.body_widget.isHidden()
        sec_tumor.btn_expand.click()
        assert sec_tumor.expanded is True
        assert sec_tumor.btn_expand.text() == "\u25be"
        assert not sec_tumor.body_widget.isHidden()

        quick_bar = legend.findChild(QFrame, "MaskQuickBar")
        assert quick_bar is not None
        assert "#262930" in quick_bar.styleSheet()
        assert "#14161d" not in quick_bar.styleSheet().lower()

        # Remove from "Tumor" & Remove from All Groups actions work cleanly
        menu_after = legend._build_channel_context_menu("CD3", current_group="Tumor")
        rem_one = next(a for a in menu_after.actions() if a.text() == 'Remove from "Tumor"')
        rem_one.trigger()
        assert "CD3" not in legend.channel_groups["Tumor"]
        assert legend._ungrouped_section.lbl_title.text() == "Channels (0/2)"

        # Samples (N) header: Show All / Hide All + _collapse_all_samples()
        mask_arr = np.zeros((16, 16), dtype=np.uint32)
        mask_arr[4:12, 4:12] = 1
        bounds_poly = np.array([[0.0, 0.0], [0.0, 16.0], [16.0, 16.0], [16.0, 0.0]])
        sample_layers = {}
        for idx, sn in enumerate(("S1", "S2", "S3")):
            nuc_l = viewer.add_labels(
                mask_arr,
                name="Nuclear Mask",
                visible=True,
                translate=(0.0, float(idx * 30)),
                metadata={
                    "sample_name": sn,
                    "base_name": "Nuclear Mask",
                    "layer_type": "segmentation",
                },
            )
            cyto_l = viewer.add_labels(
                mask_arr,
                name="Cyto Mask",
                visible=True,
                translate=(0.0, float(idx * 30)),
                metadata={
                    "sample_name": sn,
                    "base_name": "Cyto Mask",
                    "layer_type": "segmentation",
                },
            )
            bnd_l = viewer.add_shapes(
                [bounds_poly],
                shape_type="polygon",
                name=f"Bounds - {sn}",
                visible=True,
                translate=(0.0, float(idx * 30)),
                metadata={
                    "sample_name": sn,
                    "base_name": "Sample Bounds",
                    "layer_type": "bounds",
                },
            )
            legend.add_segmentation_row(nuc_l, "Nuclear Mask", "#4CC9F0")
            legend.add_segmentation_row(cyto_l, "Cyto Mask", "#F72585")
            legend.add_ref_row(bnd_l, f"Bounds - {sn}", "yellow", layer_type="shapes")
            sample_layers[sn] = [nuc_l, cyto_l, bnd_l]

        assert not hasattr(legend, "btn_collapse_all_samples")
        assert legend.lbl_samples_header.text() == "Samples (3)"
        assert legend.btn_show_all_samples.text() == "Show All"
        assert legend.btn_hide_all_samples.text() == "Hide All"

        sg1 = legend.sample_group_widgets["S1"]
        assert "#262930" in sg1.styleSheet()
        assert "#14161d" not in sg1.styleSheet().lower()
        assert sg1.expanded is False
        assert sg1.btn_expand.text() == "\u25b8"
        sg1.btn_expand.click()
        assert sg1.expanded is True
        assert sg1.btn_expand.text() == "\u25be"
        legend._collapse_all_samples()
        assert sg1.expanded is False
        assert sg1.btn_expand.text() == "\u25b8"

        # Partial visibility -> Hide All -> Show All
        legend.sample_group_widgets["S2"].child_rows["Nuclear Mask"].checkbox.setChecked(False)
        assert sample_layers["S2"][0].visible is False
        assert sample_layers["S1"][0].visible is True

        legend.btn_hide_all_samples.click()
        for sn in ("S1", "S2", "S3"):
            assert all(not lyr.visible for lyr in sample_layers[sn])
            assert legend.sample_group_widgets[sn].master_checkbox.checkState() == Qt.Unchecked
        assert all(row.checkbox.checkState() == Qt.Unchecked for row in legend.seg_rows)
        # Channel layers remain unaffected by sample Hide All
        assert viewer.layers["DAPI"].visible is True

        legend.btn_show_all_samples.click()
        for sn in ("S1", "S2", "S3"):
            assert all(lyr.visible for lyr in sample_layers[sn])
            assert legend.sample_group_widgets[sn].master_checkbox.checkState() == Qt.Checked
        assert all(row.checkbox.checkState() == Qt.Checked for row in legend.seg_rows)
    finally:
        viewer.close()
        qapp.processEvents()


# ---------------------------------------------------------------------------
# Item 2A: Hands-Free Keyboard [1..9], [0], [Space] + Focus Protection
# ---------------------------------------------------------------------------


def test_round8_hands_free_hotspot_keyboard_shortcuts_studio_and_dock(qapp):
    """Verify [1..9], [0], [Space] work across Studio & Dock while editable inputs stay safe."""
    ctrl = ViewerController()
    try:
        _populate_three_model_fixture(ctrl)
        dp = ctrl.disagreement_panel
        studio = SegmentationStudioDialog(
            ctx=ctrl._ctx,
            disagreement_panel=dp,
            feature_panel=ctrl.feature_panel,
        )
        ctrl.segmentation_panel.popup_dialog = studio
        try:
            studio.show()
            studio.raise_()
            studio.activateWindow()
            studio.right_tabs.setCurrentIndex(1)
            ctrl.review_svc.jump_to_issue(0)
            qapp.processEvents()

            assert len(ctrl._ctx.flagged_cells) == 3
            assert studio.chk_auto_advance.isChecked() is True

            # 1. Focus on table_issues -> Key_2 keeps ModelB and auto-advances
            studio.table_issues.setFocus()
            qapp.processEvents()
            idx0 = ctrl._ctx.current_issue_idx
            sc2, _ = _send_shortcut_and_key(studio.table_issues, Qt.Key_2, "2")
            qapp.processEvents()
            assert sc2.isAccepted() is True
            assert studio.table_issues.item(idx0, 7).text() == "ModelB"
            assert ctrl._ctx.current_issue_idx == (idx0 + 1) % 3

            # 2. Focus on canvas_hotspot -> Key_Space skips without editing
            studio.canvas_hotspot.setFocus()
            qapp.processEvents()
            idx1 = ctrl._ctx.current_issue_idx
            rid1 = ctrl._ctx.flagged_cells[idx1].region_id
            sc_sp, _ = _send_shortcut_and_key(studio.canvas_hotspot, Qt.Key_Space, " ")
            qapp.processEvents()
            assert sc_sp.isAccepted() is True
            assert rid1 not in ctrl.state.curated_mask_state.region_decisions
            assert ctrl._ctx.current_issue_idx == (idx1 + 1) % 3

            # 3. Focus on combo_hotspot_view -> ShortcutOverride blocks QComboBox Space steal
            studio.combo_hotspot_view.setFocus()
            qapp.processEvents()
            idx2 = ctrl._ctx.current_issue_idx
            sc_cb, _ = _send_shortcut_and_key(studio.combo_hotspot_view, Qt.Key_Space, " ")
            qapp.processEvents()
            assert sc_cb.isAccepted() is True
            assert studio.combo_hotspot_view.currentText() == "Composite Overlay"
            assert ctrl._ctx.current_issue_idx == (idx2 + 1) % 3

            # Jump to Model-Exclusive artifact and press Key_0 with focus on combo_hotspot_view
            art_idx = next(
                i
                for i, it in enumerate(ctrl._ctx.flagged_cells)
                if it.category == "Model-Exclusive"
            )
            ctrl.review_svc.jump_to_issue(art_idx)
            studio.chk_auto_advance.setChecked(False)
            studio.combo_hotspot_view.setFocus()
            qapp.processEvents()
            _send_shortcut_and_key(studio.combo_hotspot_view, Qt.Key_0, "0")
            qapp.processEvents()
            assert studio.table_issues.item(art_idx, 7).text() == NO_CELL_CHOICE

            # Key_9 out of range returns False safely without modifying curation
            assert studio.trigger_hotspot_key(Qt.Key_9, "9") is False

            # 4. Focus protection on spin_threshold & QLineEdit inside Studio
            QApplication.setActiveWindow(studio)
            studio.spin_threshold.setFocus()
            qapp.processEvents()
            assert QApplication.focusWidget() is not None
            before_decisions = dict(ctrl.state.curated_mask_state.region_decisions)
            before_idx = ctrl._ctx.current_issue_idx
            QTest.keyClick(QApplication.focusWidget(), Qt.Key_1)
            qapp.processEvents()
            assert ctrl.state.curated_mask_state.region_decisions == before_decisions
            assert ctrl._ctx.current_issue_idx == before_idx
            studio.spin_threshold.editingFinished.emit()
            qapp.processEvents()
            assert not studio.spin_threshold.hasFocus()

            line_edit_studio = QLineEdit(studio)
            line_edit_studio.show()
            line_edit_studio.setFocus()
            qapp.processEvents()
            assert QApplication.focusWidget() is line_edit_studio
            before_decisions = dict(ctrl.state.curated_mask_state.region_decisions)
            QTest.keyClick(line_edit_studio, Qt.Key_1)
            QTest.keyClick(line_edit_studio, Qt.Key_Space)
            qapp.processEvents()
            assert line_edit_studio.text() == "1 "
            assert ctrl.state.curated_mask_state.region_decisions == before_decisions
            line_edit_studio.clearFocus()
            qapp.processEvents()
            line_edit_studio.deleteLater()

            # 5. Docked DisagreementPanelWidget: ShortcutOverride + KeyPress blocking Napari steal
            studio.hide()
            dp.show()
            dp.raise_()
            dp.activateWindow()
            QApplication.setActiveWindow(dp.window())
            dp.chk_auto_advance.setChecked(True)
            ctrl.review_svc.jump_to_issue(0)
            qapp.processEvents()

            dp.canvas_mini_hotspot.setFocus()
            qapp.processEvents()
            dp_idx0 = ctrl._ctx.current_issue_idx
            dp_sc, _ = _send_shortcut_and_key(dp.canvas_mini_hotspot, Qt.Key_1, "1")
            qapp.processEvents()
            assert dp_sc.isAccepted() is True
            assert ctrl.state.curated_mask_state.region_decisions[
                ctrl._ctx.flagged_cells[dp_idx0].region_id
            ] == "ModelA"
            assert ctrl._ctx.current_issue_idx == (dp_idx0 + 1) % 3

            # Space skips via QApplication eventFilter even when dispatched to dock window
            dp_idx1 = ctrl._ctx.current_issue_idx
            dp.setFocus()
            qapp.processEvents()
            assert QApplication.focusWidget() is not None and dp.isAncestorOf(
                QApplication.focusWidget()
            )
            sc_win, _ = _send_shortcut_and_key(dp.window(), Qt.Key_Space, " ")
            qapp.processEvents()
            assert sc_win.isAccepted() is True
            assert ctrl._ctx.current_issue_idx == (dp_idx1 + 1) % 3

            # Key_0 on dp sets No Cell / Artifact
            dp.chk_auto_advance.setChecked(False)
            cur_dp_idx = ctrl._ctx.current_issue_idx
            dp.canvas_mini_hotspot.setFocus()
            qapp.processEvents()
            _send_shortcut_and_key(dp.canvas_mini_hotspot, Qt.Key_0, "0")
            qapp.processEvents()
            assert ctrl.state.curated_mask_state.region_decisions[
                ctrl._ctx.flagged_cells[cur_dp_idx].region_id
            ] == NO_CELL_CHOICE

            # Editable QLineEdit / spin_threshold protection in dock widget
            dp_edit = QLineEdit(dp)
            dp_edit.show()
            dp_edit.setFocus()
            qapp.processEvents()
            assert QApplication.focusWidget() is dp_edit
            before_decisions = dict(ctrl.state.curated_mask_state.region_decisions)
            QTest.keyClick(dp_edit, Qt.Key_2)
            QTest.keyClick(dp_edit, Qt.Key_Space)
            qapp.processEvents()
            assert dp_edit.text() == "2 "
            assert ctrl.state.curated_mask_state.region_decisions == before_decisions
            dp_edit.deleteLater()

            dp.spin_threshold.setFocus()
            qapp.processEvents()
            assert QApplication.focusWidget() is not None
            before_decisions = dict(ctrl.state.curated_mask_state.region_decisions)
            QTest.keyClick(QApplication.focusWidget(), Qt.Key_3)
            qapp.processEvents()
            assert ctrl.state.curated_mask_state.region_decisions == before_decisions
            dp.spin_threshold.editingFinished.emit()
            qapp.processEvents()
            assert not dp.spin_threshold.hasFocus()
        finally:
            ctrl.segmentation_panel.popup_dialog = None
            studio.close()
            qapp.processEvents()
    finally:
        _close_controller(ctrl, qapp)


# ---------------------------------------------------------------------------
# Item 2B: Active Marker Row + Side-by-Side Legend + Live Legend Sync
# ---------------------------------------------------------------------------


def test_round8_active_marker_row_side_by_side_and_live_legend_sync(qapp):
    """Verify color-coded Active Marker row in Composite/Side-by-Side & live Legend sync."""
    ctrl = ViewerController()
    try:
        _populate_three_model_fixture(
            ctrl,
            markers=["DAPI", "PanCK", "Ki67"],
            visible_markers={"DAPI", "PanCK"},
        )
        dp = ctrl.disagreement_panel
        studio = SegmentationStudioDialog(
            ctx=ctrl._ctx,
            disagreement_panel=dp,
            feature_panel=ctrl.feature_panel,
        )
        ctrl.segmentation_panel.popup_dialog = studio
        try:
            dp.show()
            studio.show()
            studio.right_tabs.setCurrentIndex(1)
            ctrl.review_svc.jump_to_issue(0)
            qapp.processEvents()

            # resolve_patch_channels_from_ctx prioritizes state.channel_colors first
            _names, active_idxs, ch_colors, _limits = resolve_patch_channels_from_ctx(ctrl._ctx)
            assert active_idxs == [0, 1]
            assert ch_colors[0].lower() == "#4488ff"
            assert ch_colors[1].lower() == "#ffcc00"

            # Composite Overlay mode: header bar has title + active marker pills + mini row
            assert studio.lbl_hotspot_title.text().startswith("Hotspot #")
            assert studio.hotspot_header_bar.isAncestorOf(studio.lbl_hotspot_title)
            assert studio.hotspot_header_bar.isAncestorOf(studio.hotspot_marker_row)
            assert _pill_marker_colors(studio._hotspot_marker_pill_widgets) == [
                ("DAPI", "#4488ff"),
                ("PanCK", "#ffcc00"),
            ]
            assert _pill_marker_colors(dp._mini_marker_pill_widgets) == [
                ("DAPI", "#4488ff"),
                ("PanCK", "#ffcc00"),
            ]

            # Side-by-Side Per Method keeps header bar + marker pills without duplicate figure suptitle/legend
            studio.combo_hotspot_view.setCurrentText("Side-by-Side Per Method")
            qapp.processEvents()
            assert len(studio.fig_hotspot.axes) == 3
            assert studio.fig_hotspot._suptitle is None
            assert len(studio.fig_hotspot.legends) == 0
            assert studio.lbl_hotspot_title.text().startswith("Hotspot #")
            assert studio.hotspot_header_bar.isAncestorOf(studio.lbl_hotspot_title)
            assert studio.hotspot_header_bar.isAncestorOf(studio.hotspot_marker_row)
            sbs_titles = [ax.get_title() for ax in studio.fig_hotspot.axes]
            assert [t.split(" (")[0] for t in sbs_titles] == ["ModelA", "ModelB", "ModelC"]
            method_colors = dp.get_method_colors()
            for ax, m_name in zip(studio.fig_hotspot.axes, ["ModelA", "ModelB", "ModelC"]):
                assert QColor(ax.title.get_color()).name().lower() == QColor(
                    method_colors[m_name]
                ).name().lower()
            assert _pill_marker_colors(studio._hotspot_marker_pill_widgets) == [
                ("DAPI", "#4488ff"),
                ("PanCK", "#ffcc00"),
            ]

            # Legend channelColorChanged immediately updates both dock and Studio inspectors
            ctrl.legend_widget._apply_channel_color("PanCK", "#00FF88")
            qapp.processEvents()
            assert studio.fig_hotspot._suptitle is None
            assert len(studio.fig_hotspot.legends) == 0
            assert _pill_marker_colors(studio._hotspot_marker_pill_widgets) == [
                ("DAPI", "#4488ff"),
                ("PanCK", "#00ff88"),
            ]
            assert _pill_marker_colors(dp._mini_marker_pill_widgets) == [
                ("DAPI", "#4488ff"),
                ("PanCK", "#00ff88"),
            ]

            # Legend / layer visibility toggle syncs live after 40 ms debounce timer
            ki67_row = next(r for r in ctrl.legend_widget.channel_rows if r.name == "Ki67")
            ki67_row.checkbox.setChecked(True)
            _pump_until(
                qapp,
                lambda: [n for n, _ in _pill_marker_colors(studio._hotspot_marker_pill_widgets)]
                == ["DAPI", "PanCK", "Ki67"],
            )
            assert _pill_marker_colors(dp._mini_marker_pill_widgets) == [
                ("DAPI", "#4488ff"),
                ("PanCK", "#00ff88"),
                ("Ki67", "#ff3366"),
            ]
            assert studio.fig_hotspot._suptitle is None
            assert len(studio.fig_hotspot.legends) == 0

            panck_row = next(r for r in ctrl.legend_widget.channel_rows if r.name == "PanCK")
            panck_row.checkbox.setChecked(False)
            _pump_until(
                qapp,
                lambda: [n for n, _ in _pill_marker_colors(studio._hotspot_marker_pill_widgets)]
                == ["DAPI", "Ki67"],
            )
            assert _pill_marker_colors(dp._mini_marker_pill_widgets) == [
                ("DAPI", "#4488ff"),
                ("Ki67", "#ff3366"),
            ]
        finally:
            ctrl.segmentation_panel.popup_dialog = None
            studio.close()
            qapp.processEvents()
    finally:
        _close_controller(ctrl, qapp)


# ---------------------------------------------------------------------------
# Item 2C: Manual 0.00-1.00 spin_threshold, Two-Way Sync & 180 ms Debounce
# ---------------------------------------------------------------------------


def test_round8_threshold_spinbox_two_way_sync_debounce_and_clamping(qapp):
    """Verify spin_threshold two-way sync, 180ms slider drag debounce, and clamping."""
    ctrl = ViewerController()
    try:
        _populate_three_model_fixture(ctrl)
        dp = ctrl.disagreement_panel
        studio = SegmentationStudioDialog(
            ctx=ctrl._ctx,
            disagreement_panel=dp,
            feature_panel=ctrl.feature_panel,
        )
        ctrl.segmentation_panel.popup_dialog = studio
        try:
            dp.show()
            studio.show()
            qapp.processEvents()

            for w in (dp, studio):
                assert isinstance(w.spin_threshold, QDoubleSpinBox)
                assert w.spin_threshold.minimum() == pytest.approx(0.0)
                assert w.spin_threshold.maximum() == pytest.approx(1.0)
                assert w.spin_threshold.decimals() == 2
                assert w.spin_threshold.singleStep() == pytest.approx(0.05)
                assert w.spin_threshold.focusPolicy() == Qt.ClickFocus
                assert w.spin_threshold.keyboardTracking() is False
            assert dp.lbl_threshold_value.isVisible() is False
            assert studio.lbl_threshold_val.isVisible() is False

            # Two-way sync: dock spinbox -> studio + review_svc
            dp.spin_threshold.setValue(0.82)
            qapp.processEvents()
            assert dp.slider_threshold.value() == 82
            assert studio.spin_threshold.value() == pytest.approx(0.82)
            assert studio.slider_threshold.value() == 82
            assert ctrl.state.disagreement_report.iou_threshold == pytest.approx(0.82)

            # Two-way sync: studio spinbox -> dock + review_svc
            studio.spin_threshold.setValue(0.45)
            qapp.processEvents()
            assert studio.slider_threshold.value() == 45
            assert dp.spin_threshold.value() == pytest.approx(0.45)
            assert dp.slider_threshold.value() == 45
            assert ctrl.state.disagreement_report.iou_threshold == pytest.approx(0.45)

            # set_threshold(emit=False) updates widgets without triggering recompute
            dp_emits: List[float] = []
            dp.thresholdChanged.connect(lambda v: dp_emits.append(v))
            dp.set_threshold(0.55, emit=False)
            assert dp_emits == []
            assert dp.get_threshold() == pytest.approx(0.55)
            assert dp.slider_threshold.value() == 55
            assert dp.lbl_threshold_value.text() == "0.55"

            # Debounced drag on dock slider: no burst emissions during drag, single flush on release
            dp_emits.clear()
            dp.slider_threshold.setSliderDown(True)
            for pos in (30, 40, 52, 72):
                dp.slider_threshold.setValue(pos)
                qapp.processEvents()
            assert dp_emits == []
            assert dp.spin_threshold.value() == pytest.approx(0.72)
            dp.slider_threshold.setSliderDown(False)
            dp.slider_threshold.sliderReleased.emit()
            qapp.processEvents()
            assert dp_emits == [pytest.approx(0.72)]
            assert studio.spin_threshold.value() == pytest.approx(0.72)

            # Debounced drag on dock slider also flushes after 180 ms timer without release
            dp_emits.clear()
            dp.slider_threshold.setSliderDown(True)
            dp.slider_threshold.setValue(61)
            qapp.processEvents()
            assert dp_emits == []
            _pump_until(qapp, lambda: len(dp_emits) == 1, timeout_s=2.0)
            assert dp_emits == [pytest.approx(0.61)]
            dp.slider_threshold.setSliderDown(False)

            # Debounced drag on studio slider -> zero burst emissions during drag, 1 on release
            dp_emits.clear()
            studio.slider_threshold.setSliderDown(True)
            for pos in (25, 48, 86):
                studio.slider_threshold.setValue(pos)
                qapp.processEvents()
            assert dp_emits == []
            assert studio.spin_threshold.value() == pytest.approx(0.86)
            studio.slider_threshold.setSliderDown(False)
            studio.slider_threshold.sliderReleased.emit()
            qapp.processEvents()
            assert dp_emits == [pytest.approx(0.86)]
            assert dp.get_threshold() == pytest.approx(0.86)
            assert ctrl.state.disagreement_report.iou_threshold == pytest.approx(0.86)

            # ReviewService clamping and re-entrancy guard
            ctrl.review_svc.update_disagreement_overlay(1.45)
            assert dp.get_threshold() == pytest.approx(1.00)
            ctrl.review_svc._updating_threshold = True
            try:
                assert ctrl.review_svc.update_disagreement_overlay(0.20) is None
            finally:
                ctrl.review_svc._updating_threshold = False
        finally:
            ctrl.segmentation_panel.popup_dialog = None
            studio.close()
            qapp.processEvents()
    finally:
        _close_controller(ctrl, qapp)


# ---------------------------------------------------------------------------
# Item 3: Animated IRIS Welcome GIF Lifecycle & Clear Canvas Recovery
# ---------------------------------------------------------------------------


def test_round8_welcome_gif_visibility_lifecycle_and_clear_canvas(qapp, tmp_path):
    """Verify iris_welcome is visible over QtWelcomeWidget on startup & after Clear Canvas."""
    img_dir = tmp_path / "welcome_samples"
    img_dir.mkdir()
    sample_a = np.full((2, 32, 32), 200, dtype=np.uint16)
    sample_b = np.full((2, 32, 32), 300, dtype=np.uint16)
    p_a = img_dir / "CoreA_r1c1_image.tiff"
    p_b = img_dir / "CoreB_r1c2_image.tiff"
    tifffile.imwrite(str(p_a), sample_a)
    tifffile.imwrite(str(p_b), sample_b)

    ctrl = ViewerController()
    try:
        # Wait past the 200 ms enforce_window_size QTimer to verify welcome stays up
        QTest.qWait(260)
        qapp.processEvents()

        qt_viewer = ctrl.viewer.window._qt_viewer
        canvas_native = qt_viewer.canvas.native
        running_state = getattr(
            getattr(QMovie, "MovieState", QMovie), "Running", QMovie.Running
        )

        def _assert_welcome_showing() -> None:
            assert len(ctrl.viewer.layers) == 0
            assert getattr(qt_viewer, "show_welcome_screen", False) is False
            assert ctrl.iris_welcome.isVisible() is True
            assert ctrl.iris_welcome._movie.state() == running_state
            children = list(canvas_native.children())
            ww = getattr(qt_viewer, "_welcome_widget", None)
            if ww is not None:
                assert ww.isVisible() is False
                if ww in children and ctrl.iris_welcome in children:
                    assert children.index(ctrl.iris_welcome) > children.index(ww)
            for child in canvas_native.findChildren(QWidget):
                if "Welcome" in type(child).__name__:
                    assert child.isVisible() is False
                    if child in children and ctrl.iris_welcome in children:
                        assert children.index(ctrl.iris_welcome) > children.index(child)

        _assert_welcome_showing()

        # Single sample load hides iris_welcome
        ctrl.state.image_dir = img_dir
        ctrl.state.markers = ["DAPI", "PanCK"]
        ctrl.state.file_map = {"CoreA_r1c1": p_a, "CoreB_r1c2": p_b}
        ctrl.image_svc.on_sample_selected("CoreA_r1c1")
        _pump_until(
            qapp,
            lambda: ctrl.state.raw_image is not None and len(ctrl._active_workers) == 0,
        )
        qapp.processEvents()
        assert len(ctrl.viewer.layers) > 0
        assert ctrl.iris_welcome.isVisible() is False

        # Clear Canvas button (clearCanvasTriggered) restores animated iris_welcome
        ctrl.comparison_widget.btn_clear.click()
        qapp.processEvents()
        _pump_until(qapp, lambda: ctrl.iris_welcome.isVisible() is True, timeout_s=2.0)
        _assert_welcome_showing()

        # Multi-sample load hides iris_welcome
        ctrl.multi_sample_svc.add_samples_to_canvas(["CoreA_r1c1", "CoreB_r1c2"])
        _pump_until(
            qapp,
            lambda: (
                set(ctrl.state.multi_sample_images.keys()) == {"CoreA_r1c1", "CoreB_r1c2"}
                and len(ctrl._active_workers) == 0
            ),
        )
        qapp.processEvents()
        assert len(ctrl.viewer.layers) > 0
        assert ctrl.iris_welcome.isVisible() is False

        # Direct multi_sample_svc.clear_canvas() restores animated iris_welcome
        ctrl.multi_sample_svc.clear_canvas()
        qapp.processEvents()
        _assert_welcome_showing()
    finally:
        _close_controller(ctrl, qapp)


# ---------------------------------------------------------------------------
# Regression Hygiene: Zero QSS Warnings, Zero QGroupBox Titles, Zero Emojis
# ---------------------------------------------------------------------------


def test_round8_static_hygiene_qss_warnings_qgroupbox_titles_and_emojis(qapp):
    """Verify zero emojis in Round 8 src/, zero QGroupBox titles, and zero QSS warnings."""
    repo_root = pathlib.Path(__file__).resolve().parents[1]
    emoji_re = re.compile(r"[\U0001F300-\U0001FAFF\u2600-\u27BF]")

    emoji_hits: List[str] = []
    for rel in ROUND8_SRC_FILES:
        text = (repo_root / rel).read_text(encoding="utf-8")
        if emoji_re.search(text):
            emoji_hits.append(rel)
    assert emoji_hits == []

    qss_warnings: List[str] = []

    def _msg_handler(mode, _ctx, message):
        if mode in (QtMsgType.QtWarningMsg, QtMsgType.QtCriticalMsg):
            lower = str(message).lower()
            if "could not parse stylesheet" in lower or "stylesheet" in lower:
                qss_warnings.append(str(message))

    prev_handler = qInstallMessageHandler(_msg_handler)
    ctrl = ViewerController()
    studio = None
    try:
        _populate_three_model_fixture(ctrl)
        ctrl.legend_widget.create_channel_group("Panel", ["DAPI", "PanCK"])
        ctrl.legend_widget.show()
        ctrl.disagreement_panel.show()

        studio = SegmentationStudioDialog(
            ctx=ctrl._ctx,
            disagreement_panel=ctrl.disagreement_panel,
            feature_panel=ctrl.feature_panel,
        )
        ctrl.segmentation_panel.popup_dialog = studio
        studio.show()
        studio.right_tabs.setCurrentIndex(1)
        ctrl.review_svc.jump_to_issue(0)
        studio.combo_hotspot_view.setCurrentText("Side-by-Side Per Method")
        studio.hotspot_keep_buttons["ModelB"].click()
        ctrl.multi_sample_svc.clear_canvas()
        qapp.processEvents()

        for widget in (
            ctrl.legend_widget,
            ctrl.disagreement_panel,
            ctrl.segmentation_panel,
            ctrl.control_widget,
            ctrl.comparison_widget,
            studio,
        ):
            for box in widget.findChildren(QGroupBox):
                assert box.title() == "", (
                    f"{type(widget).__name__} has non-empty QGroupBox title {box.title()!r}"
                )
    finally:
        ctrl.segmentation_panel.popup_dialog = None
        if studio is not None:
            studio.close()
        _close_controller(ctrl, qapp)
        qInstallMessageHandler(prev_handler)

    assert qss_warnings == []
