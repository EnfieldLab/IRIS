"""Consolidated tests for ViewerLegendWidget channel groups, 2-tier TMA accordions, canonical #232832/#3c4352 card styling, Active Legend consolidation, and iris_welcome GIF overlay."""
from __future__ import annotations

import re
import time
from typing import Any, List, Tuple

import matplotlib.colors as mcolors
import napari
import numpy as np
import pytest
import tifffile
from qtpy.QtCore import Qt
from qtpy.QtGui import QMovie
from qtpy.QtTest import QTest
from qtpy.QtWidgets import QFrame, QLabel, QWidget

from iris_viewer.app.controller import ViewerController
from iris_viewer.core.layers import get_layer_base_name, get_layer_sample_name
from iris_viewer.engine.artifact_qc import (
    CUSTOM_COMPARTMENT_PALETTE,
    QC_CLASS_ARTIFACT,
    QC_CLASS_COLORS,
    QC_CLASS_IDS,
    QC_CLASS_NECROSIS,
    QC_CLASS_VALID,
    coerce_region_classes,
)
from iris_viewer.io.mask_store import (
    get_default_mask_root,
    save_annotated_regions_mask_for_sample,
    save_exclusion_mask_for_sample,
    save_pipeline_mask_for_sample,
)
from iris_viewer.widgets.legend import ViewerLegendWidget

try:
    from napari.utils.colormaps import DirectLabelColormap
except ImportError:
    DirectLabelColormap = None


def _pump_until(qapp, predicate, timeout_s: float = 20.0) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        qapp.processEvents()
        if predicate():
            return
        time.sleep(0.02)
    qapp.processEvents()
    assert predicate(), f"Timed out after {timeout_s}s waiting for condition"


def _close_controller(ctrl: ViewerController, qapp) -> None:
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


def _collect_canvas_legend_rows(canvas_legend) -> List[Tuple[str, str]]:
    """Extract (label_text, color_hex) entries rendered inside CanvasLegendOverlay."""
    rows: List[Tuple[str, str]] = []
    layout = canvas_legend.layout
    for idx in range(layout.count()):
        item = layout.itemAt(idx)
        row_lyt = item.layout() if item is not None else None
        if row_lyt is None or row_lyt.count() < 2:
            continue
        swatch_w = row_lyt.itemAt(0).widget()
        name_w = row_lyt.itemAt(1).widget()
        if isinstance(name_w, QLabel):
            qss = swatch_w.styleSheet() if swatch_w is not None else ""
            match = re.search(r"background-color:\s*(#[0-9a-fA-F]{6})", qss)
            hex_c = match.group(1).upper() if match else ""
            rows.append((name_w.text(), hex_c))
    return rows



def _assert_rgba_close(actual: Any, hex_color: str) -> None:
    expected = list(mcolors.to_rgb(hex_color)) + [1.0]
    np.testing.assert_allclose(actual, expected, atol=1e-4)



@pytest.mark.slow_regression
def test_round7_legend_non_exclusive_channel_groups_45_markers(qapp):
    """Verify overlapping channel groups, mirror sync, context menu, tri-state, solo, search."""
    import napari

    viewer = napari.Viewer(show=False)
    legend = ViewerLegendWidget(viewer)
    try:
        extra_markers = [f"Marker_{i:02d}" for i in range(6, 46)]
        markers = ["DAPI", "PanCK", "Ki67", "CD3", "CD8"] + extra_markers
        assert len(markers) == 45

        dummy = np.zeros((16, 16), dtype=np.uint8)
        for m in markers:
            vis = m in {"DAPI", "PanCK"}
            lyr = viewer.add_image(
                dummy,
                name=m,
                colormap="gray",
                visible=vis,
                metadata={"marker": m, "layer_type": "channel"},
            )
            legend.add_channel_row(lyr, m, "#FFFFFF")

        assert len(legend.channel_rows) == 45

        groups_emitted: List[dict] = []
        legend.channelGroupsChanged.connect(lambda g: groups_emitted.append(g))

        legend.create_channel_group("Nuclear & Tumor", ["DAPI", "PanCK", "Ki67", "Marker_06"])
        legend.create_channel_group("Immune & Prolif", ["DAPI", "CD3", "CD8", "Ki67", "Marker_07"])
        legend.create_channel_group("Epithelial Check", ["PanCK", "Ki67", "Marker_08"])

        # Canonical channel_rows stays at 45 while shared markers mirror in groups + Channels
        assert len(legend.channel_rows) == 45
        assert len(legend._channel_row_mirrors["DAPI"]) == 3
        assert len(legend._channel_row_mirrors["PanCK"]) == 3
        assert len(legend._channel_row_mirrors["Ki67"]) == 4
        assert len(groups_emitted) == 3

        # Synchronized checkboxes across mirrored copies of DAPI
        dapi_mirrors = legend._channel_row_mirrors["DAPI"]
        assert all(r.checkbox.isChecked() is True for r in dapi_mirrors)
        dapi_mirrors[0].checkbox.setChecked(False)
        assert viewer.layers["DAPI"].visible is False
        assert all(r.checkbox.isChecked() is False for r in dapi_mirrors)

        # Synchronized color swatches across mirrored copies of Ki67
        ki67_mirrors = legend._channel_row_mirrors["Ki67"]
        color_events: List[tuple[str, str]] = []
        legend.channelColorChanged.connect(lambda n, hx: color_events.append((n, hx)))
        ki67_mirrors[0].update_swatch_display("#00FFAA")
        ki67_mirrors[0].colorChanged.emit("Ki67", "#00FFAA")
        assert all(r.hex_color.lower() == "#00ffaa" for r in ki67_mirrors)
        assert color_events[-1][0] == "Ki67"
        assert color_events[-1][1].lower() == "#00ffaa"
        mapped_rgba = viewer.layers["Ki67"].colormap.colors[-1][:3]
        assert mcolors.to_hex(mapped_rgba).lower() == "#00ffaa"

        # Right-click context menu on Ki67 inside "Nuclear & Tumor"
        menu = legend._build_channel_context_menu("Ki67", current_group="Nuclear & Tumor")
        top_texts = [act.text() for act in menu.actions() if not act.isSeparator()]
        assert "+ Add to New Group..." in top_texts
        assert "Assign to Groups" in top_texts
        assert 'Remove from "Nuclear & Tumor"' in top_texts
        assert "Remove from All Groups" in top_texts
        assert "Solo Channel" not in top_texts
        assert "Change Channel Color..." not in top_texts

        assign_action = next(a for a in menu.actions() if a.text() == "Assign to Groups")
        sub_menu = assign_action.menu()
        sub_actions = {a.text(): a for a in sub_menu.actions()}
        assert sub_actions["Nuclear & Tumor"].isChecked() is True
        assert sub_actions["Immune & Prolif"].isChecked() is True
        assert sub_actions["Epithelial Check"].isChecked() is True

        # Remove Ki67 from "Nuclear & Tumor" via menu action
        rem_act = next(a for a in menu.actions() if a.text() == 'Remove from "Nuclear & Tumor"')
        rem_act.trigger()
        assert "Ki67" not in legend.channel_groups["Nuclear & Tumor"]
        assert "Ki67" in legend.channel_groups["Immune & Prolif"]
        assert len(legend._channel_row_mirrors["Ki67"]) == 3

        # Solo Channel API preserved (menu action removed in Round 8)
        legend.solo_single_channel("Ki67")
        assert viewer.layers["Ki67"].visible is True
        assert sum(1 for m in markers if viewer.layers[m].visible) == 1

        # Tri-state group header checkbox (PartiallyChecked -> Checked -> Unchecked)
        sec_immune = legend._channel_group_widgets["Immune & Prolif"]
        # Ki67 is visible, DAPI/CD3/CD8/Marker_07 are hidden -> PartiallyChecked
        assert sec_immune.checkbox.checkState() == Qt.PartiallyChecked
        assert "(1/5)" in sec_immune.lbl_title.text()

        sec_immune.checkbox.setCheckState(Qt.Checked)
        for m in legend.channel_groups["Immune & Prolif"]:
            assert viewer.layers[m].visible is True
        assert sec_immune.checkbox.checkState() == Qt.Checked
        assert "(5/5)" in sec_immune.lbl_title.text()

        sec_immune.checkbox.setCheckState(Qt.Unchecked)
        for m in legend.channel_groups["Immune & Prolif"]:
            assert viewer.layers[m].visible is False
        assert sec_immune.checkbox.checkState() == Qt.Unchecked
        assert "(0/5)" in sec_immune.lbl_title.text()

        # Group header Solo button removed in Round 8; solo_channel_group API preserved
        sec_epi = legend._channel_group_widgets["Epithelial Check"]
        assert sec_epi.btn_solo is None
        legend.solo_channel_group("Epithelial Check")
        epi_set = set(legend.channel_groups["Epithelial Check"])
        for m in markers:
            assert viewer.layers[m].visible is (m in epi_set)

        # Permanent main section uses "Channels" label and retains all 45 registered markers
        assert legend._ungrouped_section is not None
        assert len(legend._ungrouped_section.rows) == 45
        assert legend._ungrouped_section.lbl_title.text() == "Channels (3/45)"

        # Search & Active filter
        legend.txt_channel_search.setText("Marker_08")
        assert not sec_epi.isHidden()
        assert legend._channel_group_widgets["Immune & Prolif"].isHidden()
        legend.txt_channel_search.clear()

        legend.btn_filter_active_channels.setChecked(True)
        for row in sec_epi.rows:
            assert not row.isHidden()
        for row in legend._channel_group_widgets["Immune & Prolif"].rows:
            if row.name in epi_set:
                assert not row.isHidden()
            else:
                assert row.isHidden()
        legend.btn_filter_active_channels.setChecked(False)

        # Preservation across clear()
        expected_groups = legend.get_channel_groups()
        legend.clear()
        assert legend.channel_rows == []
        assert legend.get_channel_groups() == expected_groups

        for m in markers:
            legend.add_channel_row(viewer.layers[m], m, "#FFFFFF")
        assert len(legend.channel_rows) == 45
        assert len(legend._ungrouped_section.rows) == 45
        assert len(legend._channel_row_mirrors["Ki67"]) == 3
    finally:
        viewer.close()
        qapp.processEvents()


# 6. 2-Tier Global + Collapsible Per-Sample Segmentation Masks (25 TMA Samples)


@pytest.mark.slow_regression
def test_round7_legend_two_tier_25_tma_samples_and_zoom(qapp):
    """Verify 25 TMA sample accordions, consolidated Tier 1, opacity/contour, override, and zoom."""
    ctrl = ViewerController()
    try:
        samples = [f"TMA_r{r}c{c}" for r in range(1, 6) for c in range(1, 6)]
        assert len(samples) == 25

        mask_arr = np.zeros((16, 16), dtype=np.uint32)
        mask_arr[4:12, 4:12] = 1
        bounds_poly = np.array([[0.0, 0.0], [0.0, 16.0], [16.0, 16.0], [16.0, 0.0]])
        bound_poly = np.array([[2.0, 2.0], [2.0, 14.0], [14.0, 14.0], [14.0, 2.0]])

        nuc_layers = {}
        cyto_layers = {}
        for idx, sn in enumerate(samples):
            row_i, col_i = divmod(idx, 5)
            ty, tx = float(row_i * 40), float(col_i * 40)

            nuc_lyr = ctrl.viewer.add_labels(
                mask_arr,
                name="Nuclear Mask",
                opacity=0.8,
                visible=True,
                translate=(ty, tx),
                metadata={
                    "sample_name": sn,
                    "base_name": "Nuclear Mask",
                    "layer_type": "segmentation",
                },
            )
            nuc_lyr.contour = 0
            ctrl.multi_sample_svc._register_layer(nuc_lyr, "Nuclear Mask")
            ctrl.legend_widget.add_segmentation_row(nuc_lyr, "Nuclear Mask", "#4CC9F0")
            nuc_layers[sn] = nuc_lyr

            cyto_lyr = ctrl.viewer.add_labels(
                mask_arr,
                name="Cyto Mask",
                opacity=0.5,
                visible=True,
                translate=(ty, tx),
                metadata={
                    "sample_name": sn,
                    "base_name": "Cyto Mask",
                    "layer_type": "segmentation",
                },
            )
            cyto_lyr.contour = 0
            ctrl.multi_sample_svc._register_layer(cyto_lyr, "Cyto Mask")
            ctrl.legend_widget.add_segmentation_row(cyto_lyr, "Cyto Mask", "#F72585")
            cyto_layers[sn] = cyto_lyr

            b_lyr = ctrl.viewer.add_shapes(
                [bounds_poly],
                shape_type="polygon",
                name=f"Bounds - {sn}",
                edge_color="yellow",
                face_color="transparent",
                translate=(ty, tx),
                metadata={"sample_name": sn, "layer_type": "bounds", "base_name": "Sample Bounds"},
            )
            ctrl.multi_sample_svc._register_layer(b_lyr, "Sample Bounds")
            ctrl.legend_widget.add_ref_row(b_lyr, f"Bounds - {sn}", "yellow", layer_type="shapes")

            t_lyr = ctrl.viewer.add_shapes(
                [bound_poly],
                shape_type="polygon",
                name=f"Boundary - {sn}",
                edge_color="white",
                face_color="white",
                opacity=0.5,
                translate=(ty, tx),
                metadata={
                    "sample_name": sn,
                    "layer_type": "tissue_boundary",
                    "base_name": "Tissue Boundaries",
                },
            )
            ctrl.multi_sample_svc._register_layer(t_lyr, "Tissue Boundaries")
            ctrl.legend_widget.add_ref_row(
                t_lyr, f"Boundary - {sn}", "#FFFFFF", layer_type="shapes"
            )
            ctrl.state.sample_layers_map[sn] = [nuc_lyr, cyto_lyr, b_lyr, t_lyr]

        lw = ctrl.legend_widget
        # All 25 sample accordions start collapsed by default
        assert len(lw.sample_group_widgets) == 25
        assert lw.lbl_samples_header.text() == "Samples (25)"
        for sg in lw.sample_group_widgets.values():
            assert sg.expanded is False
            assert sg.body_widget.isHidden()

        # Bounds - <sample> and Boundary - <sample> consolidate into Tier 1 rows
        tier1_names = [r.name for r in lw.seg_rows]
        assert tier1_names == ["Nuclear Mask", "Cyto Mask", "Sample Bounds", "Tissue Boundaries"]

        # CanvasLegendOverlay skips Boundary - and Bounds - utility layers
        ctrl.control_widget.canvas_legend.show()
        ctrl.control_widget.canvas_legend.refresh()
        overlay_labels = [
            lbl.text() for lbl in ctrl.control_widget.canvas_legend.findChildren(QLabel)
        ]
        assert not any("Boundary -" in t for t in overlay_labels)
        assert not any("Bounds -" in t for t in overlay_labels)

        # Tier 1 Filled vs Outline + Nuc / Cyto opacity quick-bar
        assert lw.spin_nuc_opacity.value() == pytest.approx(0.8)
        assert lw.spin_cyto_opacity.value() == pytest.approx(0.5)
        lw.btn_mask_outline.click()
        assert all(lyr.contour == 2 for lyr in nuc_layers.values())
        assert all(lyr.contour == 2 for lyr in cyto_layers.values())
        lw.btn_mask_filled.click()
        assert all(lyr.contour == 0 for lyr in nuc_layers.values())
        assert all(lyr.contour == 0 for lyr in cyto_layers.values())

        lw.spin_nuc_opacity.setValue(0.35)
        assert all(lyr.opacity == pytest.approx(0.35) for lyr in nuc_layers.values())
        assert all(lyr.opacity == pytest.approx(0.50) for lyr in cyto_layers.values())
        lw.spin_cyto_opacity.setValue(0.20)
        assert all(lyr.opacity == pytest.approx(0.20) for lyr in cyto_layers.values())
        assert all(lyr.opacity == pytest.approx(0.35) for lyr in nuc_layers.values())

        # Independent per-sample visibility override without hiding the other 24
        target_sample = "TMA_r3c4"
        sg_target = lw.sample_group_widgets[target_sample]
        sg_target.child_rows["Nuclear Mask"].checkbox.setChecked(False)
        assert nuc_layers[target_sample].visible is False
        for sn in samples:
            if sn != target_sample:
                assert nuc_layers[sn].visible is True
        tier1_nuc_row = next(r for r in lw.seg_rows if r.name == "Nuclear Mask")
        assert tier1_nuc_row.checkbox.checkState() == Qt.PartiallyChecked

        # Tier 1 global toggle updates all 25 samples
        tier1_nuc_row.checkbox.setCheckState(Qt.Unchecked)
        assert all(lyr.visible is False for lyr in nuc_layers.values())
        tier1_nuc_row.checkbox.setCheckState(Qt.Checked)
        assert all(lyr.visible is True for lyr in nuc_layers.values())
        assert all(
            sg.child_rows["Nuclear Mask"].checkbox.isChecked() is True
            for sg in lw.sample_group_widgets.values()
        )

        # Sample search, Show All / Hide All, and _collapse_all_samples()
        sg_target.set_expanded(True)
        assert sg_target.expanded is True
        lw.txt_sample_search.setText("TMA_r3c4")
        assert not sg_target.isHidden()
        assert lw.sample_group_widgets["TMA_r1c1"].isHidden()
        lw.txt_sample_search.clear()
        assert not hasattr(lw, "btn_collapse_all_samples")
        assert lw.btn_show_all_samples.text() == "Show All"
        assert lw.btn_hide_all_samples.text() == "Hide All"
        lw.btn_hide_all_samples.click()
        assert all(not lyr.visible for lyr in nuc_layers.values())
        assert all(not lyr.visible for lyr in cyto_layers.values())
        lw.btn_show_all_samples.click()
        assert all(lyr.visible for lyr in nuc_layers.values())
        assert all(lyr.visible for lyr in cyto_layers.values())
        lw._collapse_all_samples()
        assert all(not sg.expanded for sg in lw.sample_group_widgets.values())

        # Zoom button -> sampleZoomRequested -> MultiSampleService.zoom_to_sample
        sg_target.btn_zoom.click()
        qapp.processEvents()
        # TMA_r3c4 is index 13 -> row=2, col=3 -> translate=(80, 120), center=(88, 128)
        cam_center = tuple(float(v) for v in ctrl.viewer.camera.center[-2:])
        assert cam_center[0] == pytest.approx(88.0, abs=1.0)
        assert cam_center[1] == pytest.approx(128.0, abs=1.0)
    finally:
        _close_controller(ctrl, qapp)


def test_round8_legend_context_menu_chevrons_dark_surface_and_show_hide_all(qapp):
    """Verify Legend right-click menu, borderless chevrons, #232832 styling, Show/Hide All."""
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

        # Section headers have btn_solo is None, borderless chevrons, #232832 styling, "Channels"
        sec_tumor = legend._channel_group_widgets["Tumor"]
        u_sec = legend._ungrouped_section
        assert sec_tumor.btn_solo is None
        assert u_sec is not None
        assert u_sec.btn_solo is None
        assert [r.name for r in u_sec.rows] == markers
        assert u_sec.lbl_title.text() == "Channels (2/5)"
        assert "Ungrouped Channels" not in u_sec.lbl_title.text()

        assert sec_tumor.btn_expand.text() == "\u25be"
        assert "border: none" in sec_tumor.btn_expand.styleSheet().lower()
        assert "#232832" in sec_tumor.styleSheet()
        assert "#14161d" not in sec_tumor.styleSheet().lower()
        assert "#3c4352" in sec_tumor.styleSheet().lower()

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
        assert "#232832" in quick_bar.styleSheet()
        assert "#14161d" not in quick_bar.styleSheet().lower()

        # Remove from "Tumor" & Remove from All Groups actions work cleanly
        menu_after = legend._build_channel_context_menu("CD3", current_group="Tumor")
        rem_one = next(a for a in menu_after.actions() if a.text() == 'Remove from "Tumor"')
        rem_one.trigger()
        assert "CD3" not in legend.channel_groups["Tumor"]
        assert legend._ungrouped_section.lbl_title.text() == "Channels (2/5)"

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
        assert "#232832" in sg1.styleSheet()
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


@pytest.mark.slow_regression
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



@pytest.mark.slow_regression
def test_active_legend_consolidation_two_tier_and_single_sample(qapp, tmp_path):
    """Verify Active Legend #FFFFFF rows and Tier 1 vs Tier 2 smart consolidation."""
    cohort_dir = tmp_path / "tma_r11"
    cohort_dir.mkdir()
    mask_root = get_default_mask_root(cohort_dir)

    custom_classes = coerce_region_classes(
        [{"name": "Tumor", "color": "#AF52DE", "is_excluded": False}]
    )
    tumor_id = next(s.class_id for s in custom_classes if s.name == "Tumor")

    file_map = {}
    for sn, offset in (("Sample_A", 0), ("Sample_B", 10)):
        img = np.zeros((3, 80, 80), dtype=np.float32)
        img[0, 12:24, 12:24] = 800.0
        img_p = cohort_dir / f"{sn}.ome.tiff"
        tifffile.imwrite(str(img_p), img, photometric="minisblack")
        file_map[sn] = img_p

        nuc_cp = np.zeros((80, 80), dtype=np.uint32)
        cyto_cp = np.zeros((80, 80), dtype=np.uint32)
        nuc_cp[12 + offset : 22 + offset, 12 + offset : 22 + offset] = 1
        cyto_cp[10 + offset : 24 + offset, 10 + offset : 24 + offset] = 1
        save_pipeline_mask_for_sample(mask_root, sn, "Cellpose", nuc_cp, cyto_cp)

        nuc_sd = np.zeros((80, 80), dtype=np.uint32)
        cyto_sd = np.zeros((80, 80), dtype=np.uint32)
        nuc_sd[30 + offset : 40 + offset, 30 + offset : 40 + offset] = 1
        cyto_sd[28 + offset : 42 + offset, 28 + offset : 42 + offset] = 1
        save_pipeline_mask_for_sample(mask_root, sn, "StarDist", nuc_sd, cyto_sd)

        ann_mask = np.zeros((80, 80), dtype=np.uint8)
        ann_mask[5:25, 5:25] = QC_CLASS_IDS[QC_CLASS_VALID]
        ann_mask[5:25, 50:75] = QC_CLASS_IDS[QC_CLASS_ARTIFACT]
        ann_mask[50:75, 5:25] = QC_CLASS_IDS[QC_CLASS_NECROSIS]
        ann_mask[50:75, 50:75] = tumor_id
        save_annotated_regions_mask_for_sample(
            mask_root, sn, ann_mask, region_classes=custom_classes
        )

        excl = np.zeros((80, 80), dtype=bool)
        excl[5:25, 50:75] = True
        excl[50:75, 5:25] = True
        cls_map = np.zeros((80, 80), dtype=np.uint8)
        cls_map[5:25, 50:75] = QC_CLASS_IDS[QC_CLASS_ARTIFACT]
        cls_map[50:75, 5:25] = QC_CLASS_IDS[QC_CLASS_NECROSIS]
        save_exclusion_mask_for_sample(
            mask_root, sn, excl, cls_map, region_classes=custom_classes
        )

    ctrl = ViewerController()
    try:
        ctrl.state.image_dir = cohort_dir
        ctrl.state.saved_masks_dir = mask_root
        ctrl.state.markers = ["DAPI", "PanCK", "SMA"]
        ctrl.state.file_map = file_map
        ctrl.segmentation_panel.update_channel_dropdowns(ctrl.state.markers)

        ctrl.multi_sample_svc.add_samples_to_canvas(["Sample_A", "Sample_B"])
        _pump_until(
            qapp,
            lambda: (
                set(ctrl.state.multi_sample_images.keys()) == {"Sample_A", "Sample_B"}
                and len(ctrl._active_workers) == 0
            ),
        )
        qapp.processEvents()

        lw = ctrl.legend_widget
        expected_seg_bases = [
            "Cellpose Nuclear Mask",
            "Cellpose Cyto Mask",
            "StarDist Nuclear Mask",
            "StarDist Cyto Mask",
            "Annotated Regions Mask",
            "Artifact Exclusion Mask",
        ]
        tier1_colors = {r.name: r.hex_color.upper() for r in lw.seg_rows}
        for bname in expected_seg_bases:
            assert tier1_colors.get(bname) == "#888888", f"Tier 1 {bname} expected #888888"

        for sn in ("Sample_A", "Sample_B"):
            sg = lw.sample_group_widgets[sn]
            for bname in expected_seg_bases:
                assert bname in sg.child_rows
                assert sg.child_rows[bname].hex_color.upper() == "#888888"

        layer_map = {lyr.name: lyr for lyr in ctrl.viewer.layers}
        for sn in ("Sample_A", "Sample_B"):
            ann_lyr = layer_map[f"Annotated Regions Mask - {sn}"]
            excl_lyr = layer_map[f"Artifact Exclusion Mask - {sn}"]
            assert get_layer_base_name(ann_lyr) == "Annotated Regions Mask"
            assert get_layer_sample_name(ann_lyr) == sn
            assert get_layer_base_name(excl_lyr) == "Artifact Exclusion Mask"
            assert get_layer_sample_name(excl_lyr) == sn
            assert ann_lyr.visible is False
            assert excl_lyr.visible is True
            if DirectLabelColormap is not None:
                assert isinstance(ann_lyr.colormap, DirectLabelColormap)
                _assert_rgba_close(ann_lyr.colormap.color_dict[1], QC_CLASS_COLORS[QC_CLASS_VALID])
                _assert_rgba_close(
                    ann_lyr.colormap.color_dict[2], QC_CLASS_COLORS[QC_CLASS_ARTIFACT]
                )
                _assert_rgba_close(
                    ann_lyr.colormap.color_dict[3], QC_CLASS_COLORS[QC_CLASS_NECROSIS]
                )
                _assert_rgba_close(
                    ann_lyr.colormap.color_dict[tumor_id],
                    CUSTOM_COMPARTMENT_PALETTE[0],
                )
                assert isinstance(excl_lyr.colormap, DirectLabelColormap)
                _assert_rgba_close(
                    excl_lyr.colormap.color_dict[2], QC_CLASS_COLORS[QC_CLASS_ARTIFACT]
                )
                _assert_rgba_close(
                    excl_lyr.colormap.color_dict[3], QC_CLASS_COLORS[QC_CLASS_NECROSIS]
                )

        # Enable Active Legend (CanvasLegendOverlay)
        ctrl.control_widget.chk_canvas_legend.setChecked(True)
        ctrl.control_widget.canvas_legend.set_visible(True)
        qapp.processEvents()

        # Initially Annotated Regions Mask is hidden, Artifact Exclusion Mask is visible (#FFFFFF)
        rows_init = _collect_canvas_legend_rows(ctrl.control_widget.canvas_legend)
        assert ("Artifact Exclusion Mask", "#FFFFFF") in rows_init
        assert all("Annotated Regions Mask" not in lbl for lbl, _ in rows_init)

        # Toggle Tier 1 Annotated Regions Mask ON -> BOTH render as #FFFFFF in Active Legend
        tier1_ann = next(r for r in lw.seg_rows if r.name == "Annotated Regions Mask")
        tier1_ann.checkbox.setCheckState(Qt.Checked)
        qapp.processEvents()
        rows_dual = _collect_canvas_legend_rows(ctrl.control_widget.canvas_legend)
        assert ("Annotated Regions Mask", "#FFFFFF") in rows_dual
        assert ("Artifact Exclusion Mask", "#FFFFFF") in rows_dual

        # Smart Active Legend Consolidation (2 samples):
        # Toggle Tier 1 "Cellpose Cyto Mask" ON across all samples -> ONE consolidated row
        tier1_cp_cyto = next(r for r in lw.seg_rows if r.name == "Cellpose Cyto Mask")
        tier1_cp_cyto.checkbox.setCheckState(Qt.Unchecked)
        qapp.processEvents()
        tier1_cp_cyto.checkbox.setCheckState(Qt.Checked)
        qapp.processEvents()

        rows_global = _collect_canvas_legend_rows(ctrl.control_widget.canvas_legend)
        cp_cyto_labels_global = [lbl for lbl, _ in rows_global if "Cellpose Cyto Mask" in lbl]
        assert cp_cyto_labels_global == ["Cellpose Cyto Mask"]

        # Uncheck Sample_B via Tier 2 -> switches Active Legend to "Cellpose Cyto Mask - Sample_A"
        sg_b = lw.sample_group_widgets["Sample_B"]
        sg_b.child_rows["Cellpose Cyto Mask"].checkbox.setChecked(False)
        qapp.processEvents()
        rows_partial = _collect_canvas_legend_rows(ctrl.control_widget.canvas_legend)
        cp_cyto_labels_partial = [lbl for lbl, _ in rows_partial if "Cellpose Cyto Mask" in lbl]
        assert cp_cyto_labels_partial == ["Cellpose Cyto Mask - Sample_A"]

        # Toggle Sample_A via Tier 2 (_on_sample_child_toggled) -> stays sample-qualified
        sg_a = lw.sample_group_widgets["Sample_A"]
        sg_a.child_rows["Cellpose Cyto Mask"].checkbox.setChecked(False)
        qapp.processEvents()
        sg_a.child_rows["Cellpose Cyto Mask"].checkbox.setChecked(True)
        qapp.processEvents()
        rows_sample_a = _collect_canvas_legend_rows(ctrl.control_widget.canvas_legend)
        cp_cyto_labels_a = [lbl for lbl, _ in rows_sample_a if "Cellpose Cyto Mask" in lbl]
        assert cp_cyto_labels_a == ["Cellpose Cyto Mask - Sample_A"]
    finally:
        _close_controller(ctrl, qapp)

    # Part C: 1-sample Tier 1 global vs Tier 2 sample toggling in Active Legend
    ctrl_single = ViewerController()
    try:
        ctrl_single.state.image_dir = cohort_dir
        ctrl_single.state.saved_masks_dir = mask_root
        ctrl_single.state.markers = ["DAPI", "PanCK", "SMA"]
        ctrl_single.state.file_map = {"Sample_A": file_map["Sample_A"]}
        ctrl_single.segmentation_panel.update_channel_dropdowns(ctrl_single.state.markers)

        ctrl_single.image_svc.on_sample_selected("Sample_A")
        _pump_until(
            qapp,
            lambda: (
                ctrl_single.state.raw_image is not None
                and len(ctrl_single._active_workers) == 0
                and "Cellpose Cyto Mask" in [r.name for r in ctrl_single.legend_widget.seg_rows]
            ),
        )
        qapp.processEvents()

        ctrl_single.control_widget.chk_canvas_legend.setChecked(True)
        ctrl_single.control_widget.canvas_legend.set_visible(True)
        qapp.processEvents()

        lw1 = ctrl_single.legend_widget
        tier1_cyto = next(r for r in lw1.seg_rows if r.name == "Cellpose Cyto Mask")
        assert tier1_cyto.hex_color.upper() == "#888888"

        # Tier 1 global toggle ON -> unconsolidated base label "Cellpose Cyto Mask"
        tier1_cyto.checkbox.setCheckState(Qt.Unchecked)
        qapp.processEvents()
        tier1_cyto.checkbox.setCheckState(Qt.Checked)
        qapp.processEvents()
        rows_1s_global = _collect_canvas_legend_rows(ctrl_single.control_widget.canvas_legend)
        assert [lbl for lbl, _ in rows_1s_global if "Cellpose Cyto Mask" in lbl] == [
            "Cellpose Cyto Mask"
        ]

        # Tier 2 sample child toggle -> "Cellpose Cyto Mask - Sample_A"
        sg1 = lw1.sample_group_widgets["Sample_A"]
        sg1.child_rows["Cellpose Cyto Mask"].checkbox.setChecked(False)
        qapp.processEvents()
        sg1.child_rows["Cellpose Cyto Mask"].checkbox.setChecked(True)
        qapp.processEvents()
        rows_1s_sample = _collect_canvas_legend_rows(ctrl_single.control_widget.canvas_legend)
        assert [lbl for lbl, _ in rows_1s_sample if "Cellpose Cyto Mask" in lbl] == [
            "Cellpose Cyto Mask - Sample_A"
        ]

        # Tier 1 global toggle again -> back to "Cellpose Cyto Mask"
        tier1_cyto.checkbox.setCheckState(Qt.Unchecked)
        qapp.processEvents()
        tier1_cyto.checkbox.setCheckState(Qt.Checked)
        qapp.processEvents()
        rows_1s_back = _collect_canvas_legend_rows(ctrl_single.control_widget.canvas_legend)
        assert [lbl for lbl, _ in rows_1s_back if "Cellpose Cyto Mask" in lbl] == [
            "Cellpose Cyto Mask"
        ]
    finally:
        _close_controller(ctrl_single, qapp)


def test_laptop_geometry_dark_tooltips_spatial_overlay_and_engine_metadata(qapp, monkeypatch):
    """Verify laptop clamp, dark tooltips, elided-only labels, gridSpacingChanged, lazy ROI norm, and feature scale attrs."""
    import sys
    import types

    import dask.array as da
    import pandas as pd
    from qtpy.QtCore import QRect, QSize
    from qtpy.QtGui import QPalette
    from qtpy.QtWidgets import QDialog, QSizePolicy, QToolTip

    from iris_common.widgets.publication_studio import PublicationPlotStudioDialog
    from iris_common.widgets.sample_scope import SCOPE_SELECTED, SampleScopeBar
    from iris_common.widgets.theme import apply_dark_tooltip_theme, configure_independent_window
    from iris_viewer.engine.feature_extraction import extract_cell_features
    from iris_viewer.engine.pipeline import (
        SegmentationSequence,
        SegmentationStep,
        crop_roi_and_segment_sync,
    )
    from iris_viewer.engine.segmentation.base import SegmentationBackend
    from iris_viewer.engine.segmentation.instanseg_backend import InstanSegBackend
    from iris_viewer.widgets.image_control import ImageControlWidget
    from iris_viewer.widgets.multi_sample import MultiSampleComparisonWidget
    from iris_viewer.widgets.segmentation_studio_dialog import SegmentationStudioDialog
    from iris_viewer.widgets.welcome_overlay import (
        IrisCanvasLogoOverlay,
        IrisWelcomeLaunchpad,
    )

    # 1. Welcome blinking eye laptop-safe sizing & dead signal cleanup
    assert IrisWelcomeLaunchpad is IrisCanvasLogoOverlay
    for dead_sig in (
        "loadSingleImageRequested",
        "loadDirectoryRequested",
        "loadAnnotationRequested",
        "loadSessionRequested",
    ):
        assert not hasattr(IrisCanvasLogoOverlay, dead_sig)

    host_canvas = QWidget()
    host_canvas.resize(1280, 720)
    overlay = IrisCanvasLogoOverlay(host_canvas, target_canvas=host_canvas)
    try:
        assert overlay.minimumSizeHint() == QSize(0, 0)
        assert overlay.sizeHint() == QSize(240, 160)
        assert overlay.sizePolicy().horizontalPolicy() == QSizePolicy.Ignored
        assert overlay.lbl_logo.sizePolicy().horizontalPolicy() == QSizePolicy.Ignored
        if overlay._movie.isValid():
            scaled = overlay._movie.scaledSize()
            assert 0 < scaled.width() <= 560
            assert 0 < scaled.height() <= 372
    finally:
        overlay.close()
        host_canvas.close()

    # 2. Laptop 1280x720 window clamp + SegmentationStudioDialog right_tabs minimum width
    class _FakeLaptopScreen:
        def availableGeometry(self):
            return QRect(0, 25, 1280, 695)

    dlg_laptop = QDialog()
    dlg_laptop.resize(1380, 820)
    dlg_laptop.setMinimumSize(980, 700)
    monkeypatch.setattr(dlg_laptop, "screen", lambda: _FakeLaptopScreen())
    configure_independent_window(dlg_laptop)
    assert dlg_laptop.width() <= int(1280 * 0.92)
    assert dlg_laptop.height() <= int(695 * 0.92)
    dlg_laptop.close()

    studio_dlg = SegmentationStudioDialog()
    try:
        assert studio_dlg.right_tabs.minimumWidth() == 520
        assert hasattr(studio_dlg, "_legacy_base_container")
        assert hasattr(studio_dlg, "lbl_threshold_val")
    finally:
        studio_dlg.close()

    # 3. Dark QToolTip theme, scoped QLabel rules, and elided-only tooltips
    apply_dark_tooltip_theme(qapp)
    qss_once = qapp.styleSheet()
    apply_dark_tooltip_theme(qapp)
    assert qapp.styleSheet() == qss_once
    assert qapp.styleSheet().count("QToolTip") == qss_once.count("QToolTip")
    tip_pal = QToolTip.palette()
    role_base = getattr(QPalette, "ToolTipBase", QPalette.ColorRole.ToolTipBase)
    role_text = getattr(QPalette, "ToolTipText", QPalette.ColorRole.ToolTipText)
    assert tip_pal.color(role_base).name().lower() == "#161b22"
    assert tip_pal.color(role_text).name().lower() == "#e6edf3"

    viewer = napari.Viewer(show=False)
    legend = ViewerLegendWidget(viewer)
    ctrl_w = ImageControlWidget(viewer=viewer)
    try:
        short_lyr = viewer.add_image(
            np.zeros((32, 32), dtype=np.uint8),
            name="DAPI",
            metadata={"marker": "DAPI", "layer_type": "channel"},
        )
        long_name = "Ultra_Long_Fluorescence_Channel_Marker_Label_For_Elision_Check"
        long_lyr = viewer.add_image(
            np.zeros((32, 32), dtype=np.uint8),
            name=long_name,
            metadata={"marker": long_name, "layer_type": "channel"},
        )
        legend.add_channel_row(short_lyr, "DAPI", "#0088FF")
        legend.add_channel_row(long_lyr, long_name, "#FF8800")
        legend.resize(260, 500)
        legend.show()
        qapp.processEvents()

        short_row = next(r for r in legend.channel_rows if r.name == "DAPI")
        long_row = next(r for r in legend.channel_rows if r.name == long_name)
        assert "QLabel#LegendRowLabel" in short_row.label.styleSheet()
        assert short_row.label.displayed_text() == "DAPI"
        assert short_row.label.toolTip() == ""

        long_row.label.resize(60, 20)
        qapp.processEvents()
        assert long_row.label.displayed_text() != long_name
        assert long_row.label.toolTip() == long_name

        # Custom ROI action tooltip is preserved even when not elided
        roi_lyr = viewer.add_shapes(
            [np.array([[2.0, 2.0], [2.0, 14.0], [14.0, 14.0], [14.0, 2.0]])],
            shape_type="polygon",
            name="Segmentation Preview ROI",
            metadata={"layer_type": "roi_preview"},
        )
        legend.add_ref_row(roi_lyr, "Segmentation Preview ROI", "#00FFAA", layer_type="shapes")
        roi_row = next(r for r in legend.seg_rows if r.name == "Segmentation Preview ROI")
        roi_row.label.resize(320, 20)
        qapp.processEvents()
        assert "Click to select and edit ROI on canvas" in roi_row.label.toolTip()
        roi_row.label.setToolTip("")
        assert roi_row.label.toolTip() == ""

        # spatial_overlay layer routes to Spatial Overlays in both Legend and CanvasLegendOverlay
        sp_lyr = viewer.add_shapes(
            [np.array([[4.0, 4.0], [4.0, 20.0], [20.0, 20.0], [20.0, 4.0]])],
            shape_type="polygon",
            name="NN Distance - Core1",
            metadata={
                "layer_type": "spatial_overlay",
                "sample_name": "Core1",
                "base_name": "NN Distance",
                "vmin": 0.0,
                "vmax": 50.0,
                "cmap": "viridis",
                "colorbar_label": "NN Distance (um)",
            },
        )
        legend.add_ref_row(sp_lyr, "NN Distance", "#44AAFF", layer_type="shapes")
        assert any(r.name == "NN Distance" for r in legend.spatial_overlay_rows)
        assert all(r.name != "NN Distance" for r in legend.seg_rows)

        # Screenshot hook flushes pending timers and scales overlays on custom size=(W, H)
        ctrl_w.chk_canvas_legend.setChecked(True)
        ctrl_w.canvas_legend.set_visible(True)
        ctrl_w.canvas_legend._schedule_refresh()
        assert ctrl_w.canvas_legend._refresh_timer.isActive() is True
        hi_shot = viewer.screenshot(canvas_only=True, size=(900, 1200))
        assert hi_shot.shape[:2] == (900, 1200)
        assert ctrl_w.canvas_legend._refresh_timer.isActive() is False
    finally:
        ctrl_w.close()
        legend.close()
        viewer.close()
        qapp.processEvents()

    scope_bar = SampleScopeBar()
    try:
        scope_bar.set_samples(["CoreA", "CoreB"], active_samples=["CoreA"])
        scope_bar.set_scope_mode(SCOPE_SELECTED)
        scope_bar.set_checked_samples(["CoreA", "CoreB"])
        assert scope_bar.btn_sample_picker.toolTip() == "CoreA, CoreB"
        scope_bar.set_checked_samples(["CoreA"])
        assert scope_bar.btn_sample_picker.text() == "CoreA"
        assert scope_bar.btn_sample_picker.toolTip() == ""
    finally:
        scope_bar.close()

    pub_dlg = PublicationPlotStudioDialog(
        summary_df=pd.DataFrame({"cell_type": ["CD8", "VeryLongCategoryNameExceedingOneHundredPixels"], "Value": [1.0, 2.0]})
    )
    try:
        pub_dlg.sidebar.set_categories(["CD8", "VeryLongCategoryNameExceedingOneHundredPixels"])
        cat_labels = [
            w for w in pub_dlg.findChildren(QLabel)
            if w.text() in {"CD8", "VeryLongCategoryNameExceedingOneHundredPixels"}
        ]
        short_cat = next(w for w in cat_labels if w.text() == "CD8")
        long_cat = next(w for w in cat_labels if "VeryLongCategory" in w.text())
        assert short_cat.toolTip() == ""
        assert long_cat.toolTip() == "VeryLongCategoryNameExceedingOneHundredPixels"
    finally:
        pub_dlg.close()

    # 4. MultiSampleComparisonWidget.gridSpacingChanged, lazy Dask ROI norm, InstanSeg & feature attrs
    comp = MultiSampleComparisonWidget()
    try:
        emitted_gaps: List[int] = []
        comp.gridSpacingChanged.connect(emitted_gaps.append)
        comp.spin_gap.setValue(24.0)
        comp.spin_gap.editingFinished.emit()
        assert emitted_gaps == [24]
    finally:
        comp.close()

    seen_limits: List[Any] = []

    class _CaptureLimitsBackend(SegmentationBackend):
        name = "CaptureBackend"
        supports_cytoplasm = False

        def is_available(self) -> bool:
            return True

        def get_default_params(self) -> dict:
            return {}

        def segment(self, image, nuclear_channel, membrane_channel=None, diameter=None, **kwargs):
            seen_limits.append(kwargs.get("norm_limits"))
            return {"nuclear": np.zeros(image.shape[-2:], dtype=np.uint32), "cytoplasm": None}

    full_np = np.zeros((1, 128, 128), dtype=np.float32)
    full_np[0, 0:64, 0:64] = np.linspace(100.0, 1000.0, 64 * 64, dtype=np.float32).reshape(64, 64)
    full_np[0, 64:128, 64:128] = 20.0
    lazy_dask = da.from_array(full_np, chunks=(1, 64, 64))
    seq_lazy = SegmentationSequence(
        steps=[SegmentationStep("CaptureBackend", {"nuclear_channel": 0}, rule="Nuclear (Base)")]
    )
    crop_roi_and_segment_sync(
        seq_lazy,
        full_np,
        (64, 64, 128, 128),
        {"CaptureBackend": _CaptureLimitsBackend()},
        device="cpu",
    )
    crop_roi_and_segment_sync(
        seq_lazy,
        lazy_dask,
        (64, 64, 128, 128),
        {"CaptureBackend": _CaptureLimitsBackend()},
        device="cpu",
    )
    assert len(seen_limits) == 2
    assert seen_limits[0] is not None and seen_limits[1] is not None
    assert seen_limits[1][0][1] == pytest.approx(seen_limits[0][0][1], rel=1e-4)
    assert seen_limits[1][0][1] > 500.0

    import torch

    captured_tensors: List[np.ndarray] = []

    class _FakeIS:
        def __init__(self, *_a, **_kw):
            pass

        def eval_medium_image(self, tensor, **_kw):
            captured_tensors.append(tensor.detach().cpu().numpy().copy())
            h_t, w_t = tensor.shape[-2:]
            return (torch.zeros((1, 2, h_t, w_t), dtype=torch.int32),)

    fake_is_mod = types.ModuleType("instanseg")
    fake_is_mod.InstanSeg = _FakeIS
    monkeypatch.setitem(sys.modules, "instanseg", fake_is_mod)

    is_b = InstanSegBackend()
    ramp = np.linspace(10.0, 500.0, 32 * 32, dtype=np.float32).reshape(1, 32, 32)
    p5, p95 = np.percentile(ramp[0], [5.0, 95.0])
    is_b.segment(ramp, nuclear_channel=0, membrane_channel=None, device="cpu", norm_pmin=5.0, norm_pmax=95.0)
    is_b.segment(
        ramp,
        nuclear_channel=0,
        membrane_channel=None,
        device="cpu",
        norm_pmin=5.0,
        norm_pmax=95.0,
        norm_limits={0: (float(p5), float(p95))},
    )
    np.testing.assert_allclose(captured_tensors[0], captured_tensors[1], rtol=1e-5, atol=1e-5)

    mask_feat = np.zeros((16, 16), dtype=np.uint32)
    mask_feat[4:10, 4:10] = 1
    feat_df = extract_cell_features(
        mask_feat,
        np.ones((1, 16, 16), dtype=np.float32) * 50.0,
        ["DAPI"],
        scale_factor=0.5,
        calibrated=True,
    )
    assert feat_df.attrs["scale_factor"] == pytest.approx(0.5)
    assert feat_df.attrs["scale_calibrated"] is True
    assert feat_df.attrs["coordinate_units"] == "px"

