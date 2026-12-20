"""End-to-end tests for maskless colored centroids, workspace sessions, UI specs, and spatial overlays."""
from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import matplotlib.colors as mcolors
import numpy as np
import pandas as pd
import pytest
import tifffile
from qtpy.QtTest import QTest
from qtpy.QtWidgets import (
    QCheckBox,
    QDockWidget,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLayout,
    QPushButton,
    QTabBar,
)

from iris_analyzer import (
    ConcentricLayerResult,
    VoronoiTessellationResult,
    build_spatial_graph,
    compute_clipped_voronoi_cells,
    compute_concentric_neighbor_layers,
    extract_graph_edge_segments_yx,
)
from iris_analyzer.widgets.density_widget import (
    DENSITY_GEOMETRY_CHOICES,
    GEOMETRY_CENTROID,
    GEOMETRY_MASK,
    GEOMETRY_VORONOI,
    RENDER_GEOMETRY_CHOICES,
    ROISpec,
)
from iris_analyzer.widgets.interactions_widget import (
    OVERLAY_KIND_CHOICES,
    OVERLAY_NND,
    SHELL_GEOMETRY_CHOICES,
    SHELL_LAYER_DEPTH_CHOICES,
    PairwiseInteractionStudioDialog,
)
from iris_common.widgets.publication_studio import (
    PublicationPlotStudioDialog,
    TabbedPublicationStudioDialog,
)
from iris_common.widgets.theme import (
    BUTTON_CTA,
    BUTTON_PRIMARY,
    BUTTON_SECONDARY,
    SHARED_DARK_THEME,
)
from iris_viewer.app.controller import ViewerController
from iris_viewer.app.services.image_service import standardize_directory_samples
from iris_viewer.io.loaders import discover_sample_sources
from iris_viewer.widgets.image_control import (
    ImageControlWidget,
    resolve_accelerator_badge_spec,
)
from iris_viewer.widgets.legend import ViewerLegendWidget
from iris_viewer.widgets.marker_expression.dialog import MarkerExpressionDialog
from iris_viewer.widgets.multi_sample import MultiSampleComparisonWidget
from iris_viewer.widgets.phenotyping.diagnostics_dialog import PhenotyperDiagnosticDialog
from iris_viewer.widgets.phenotyping.ensemble_studio_dialog import HITLEnsembleStudioDialog
from iris_viewer.widgets.phenotyping.gating_studio_dialog import GatingStudioDialog
from iris_viewer.widgets.segmentation_panel import SegmentationPanelWidget


def _pump_until(qapp, predicate, timeout_s: float = 15.0) -> None:
    """Process Qt events until *predicate()* returns True or timeout expires."""
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        qapp.processEvents()
        if predicate():
            return
        QTest.qWait(25)
    qapp.processEvents()
    assert predicate(), "Timed out waiting for async Qt condition."


def _close_controller(qapp, ctrl: ViewerController) -> None:
    """Safely drain active workers, close child dialogs, and tear down ViewerController."""
    if ctrl is None:
        return
    try:
        sp = getattr(ctrl, "segmentation_panel", None)
        if sp is not None and getattr(sp, "popup_dialog", None) is not None:
            sp.popup_dialog.close()
        ap = getattr(ctrl, "analyzer_panel", None)
        if ap is not None:
            for attr in (
                "density_widget",
                "proportion_widget",
                "interactions_widget",
                "neighborhoods_widget",
            ):
                sub = getattr(ap, attr, None)
                pop = getattr(sub, "popup_dialog", None) if sub is not None else None
                if pop is not None:
                    pop.close()
    except Exception:
        pass
    try:
        QTest.qWait(260)
        qapp.processEvents()
    except Exception:
        pass
    try:
        _pump_until(qapp, lambda: len(getattr(ctrl, "_active_workers", [])) == 0, timeout_s=8.0)
    except AssertionError:
        pass
    try:
        ctrl.viewer.close()
    finally:
        qapp.processEvents()


def _create_synthetic_ome_tiffs(
    img_dir: Path,
    sample_names: Sequence[str],
    markers: Sequence[str] = ("CD3", "CD8"),
    shape: Tuple[int, int] = (120, 120),
) -> Path:
    """Write deterministic synthetic multi-channel OME-TIFF files into *img_dir*."""
    img_dir.mkdir(parents=True, exist_ok=True)
    h, w = int(shape[0]), int(shape[1])
    for s_idx, sname in enumerate(sample_names):
        arr = np.zeros((len(markers), h, w), dtype=np.uint16)
        for ch_idx in range(len(markers)):
            base = 200 * (s_idx + 1) + 50 * (ch_idx + 1)
            yy, xx = np.mgrid[0:h, 0:w]
            arr[ch_idx] = (base + ((xx * 3 + yy * 5 + ch_idx * 40) % 500)).astype(np.uint16)
        tifffile.imwrite(
            img_dir / f"{sname}.ome.tif",
            arr,
            photometric="minisblack",
            metadata={"axes": "CYX", "Channel": {"Name": list(markers)}},
        )
    return img_dir


def _build_grid_cells_df(
    sample_names: Sequence[str],
    grid_n: int = 6,
    spacing_px: float = 16.0,
    origin_px: float = 18.0,
) -> pd.DataFrame:
    """Create a structured single-cell annotation DataFrame for maskless spatial tests."""
    cell_types = ["Tumor", "CD8_T", "Macrophage"]
    rows: List[dict] = []
    for s_idx, sname in enumerate(sample_names):
        obj_num = 1
        for iy in range(grid_n):
            for ix in range(grid_n):
                if ix < grid_n // 2:
                    ct = "Tumor"
                elif (ix + iy + s_idx) % 3 == 0:
                    ct = "Macrophage"
                else:
                    ct = "CD8_T"
                px = origin_px + ix * spacing_px
                py = origin_px + iy * spacing_px
                rows.append(
                    {
                        "Image": sname,
                        "ObjectNumber": obj_num,
                        "Pos_X": float(px),
                        "Pos_Y": float(py),
                        "cell_type": ct,
                        "CD3": 120.0 if ct == "CD8_T" else 25.0,
                        "CD8": 95.0 if ct == "CD8_T" else (45.0 if ct == "Macrophage" else 15.0),
                    }
                )
                obj_num += 1
    assert set(cell_types).issubset({r["cell_type"] for r in rows})
    return pd.DataFrame(rows)


def _bind_directory_to_controller(
    ctrl: ViewerController,
    img_dir: Path,
    markers: Sequence[str],
) -> List[str]:
    """Bind *img_dir* sample sources into *ctrl* without interactive dialogs."""
    sources = discover_sample_sources(img_dir)
    sample_names = sorted(sources.keys())
    ctrl.state.image_dir = img_dir
    ctrl.state.sample_sources = sources
    ctrl.state.markers = list(markers)
    ctrl.state.file_map = standardize_directory_samples(sources, None, list(markers))
    ctrl.state._directory_loaded_once = True
    ctrl.control_widget.lbl_dir_path.setText(str(img_dir))
    ctrl.control_widget.update_sample_list(sample_names)
    ctrl.comparison_widget.update_sample_list(sample_names)
    ctrl.segmentation_panel.update_channel_dropdowns(list(markers))
    return sample_names


def _find_parent_hbox_containing(root_layout: QLayout, target_widget) -> QHBoxLayout | None:
    """Recursively locate the QHBoxLayout that directly holds *target_widget*."""
    for i in range(root_layout.count()):
        item = root_layout.itemAt(i)
        if item is None:
            continue
        if item.widget() is target_widget and isinstance(root_layout, QHBoxLayout):
            return root_layout
        sub = item.layout()
        if sub is not None:
            found = _find_parent_hbox_containing(sub, target_widget)
            if found is not None:
                return found
    return None


def _get_bounds_offsets(ctrl: ViewerController, sample_names: Sequence[str]) -> Dict[str, Tuple[float, float]]:
    """Extract canvas ``(y, x)`` world translations per sample from Bounds layers."""
    offsets: Dict[str, Tuple[float, float]] = {}
    for sname in sample_names:
        for lyr in ctrl.viewer.layers:
            meta = getattr(lyr, "metadata", None)
            if isinstance(meta, dict) and meta.get("sample_name") == sname and meta.get("layer_type") == "bounds":
                t = tuple(float(v) for v in lyr.translate[-2:])
                offsets[sname] = (t[0], t[1])
                break
        if sname not in offsets:
            s_layers = ctrl.state.sample_layers_map.get(sname, [])
            if s_layers:
                t = tuple(float(v) for v in s_layers[0].translate[-2:])
                offsets[sname] = (t[0], t[1])
    return offsets


def test_image_control_widget_ui_layout_buttons_and_compute_specs(qapp) -> None:
    """Verify ImageControlWidget display controls, button hierarchy, and compute badges."""
    widget = ImageControlWidget()
    try:
        assert widget.btn_load_marker_color.text() == "Load Marker Colors"
        assert widget.btn_load_celltype_color.text() == "Load Cell Type Colors"

        group_boxes = widget.findChildren(type(widget.output_group))
        display_box = next(
            box
            for box in group_boxes
            if any(lbl.text() == "Canvas Display & Overlays" for lbl in box.findChildren(QLabel))
        )
        display_labels = [lbl.text() for lbl in display_box.findChildren(QLabel)]
        assert "Resolution" in display_labels
        assert "Viewing Window Size" in display_labels

        h_dividers = [
            f for f in display_box.findChildren(QFrame) if f.frameShape() == QFrame.HLine
        ]
        assert h_dividers == []

        sb_hbox = _find_parent_hbox_containing(display_box.layout(), widget.chk_show_scalebar)
        assert sb_hbox is not None
        assert _find_parent_hbox_containing(display_box.layout(), widget.chk_scalebar_in_export) is sb_hbox

        leg_hbox = _find_parent_hbox_containing(display_box.layout(), widget.chk_canvas_legend)
        assert leg_hbox is not None
        assert widget.chk_canvas_legend.text() == "Show Legend on Canvas"
        assert widget.chk_legend_in_export.text() == "Include Legend in Screenshot"
        assert _find_parent_hbox_containing(display_box.layout(), widget.chk_legend_in_export) is leg_hbox

        assert isinstance(widget.chk_lock_camera, QCheckBox)
        assert widget.chk_lock_camera.text() == "Lock Camera View"
        disp_layout = display_box.layout()
        view_title_idx = next(
            i
            for i in range(disp_layout.count())
            if disp_layout.itemAt(i).widget() is not None
            and isinstance(disp_layout.itemAt(i).widget(), QLabel)
            and disp_layout.itemAt(i).widget().text() == "Viewing Window Size"
        )
        assert disp_layout.indexOf(widget.chk_lock_camera) == -1
        status_idx = disp_layout.indexOf(widget.lbl_canvas_size_status)
        assert view_title_idx < status_idx

        from iris_viewer.widgets.legend import ViewerLegendWidget

        legend_w = ViewerLegendWidget(None)
        try:
            assert legend_w.view_quick_bar.objectName() == "LegendViewQuickBar"
            assert legend_w.main_layout.indexOf(legend_w.view_quick_bar) < legend_w.main_layout.indexOf(
                legend_w.scroll
            )
            assert legend_w.chk_lock_camera.parentWidget() is legend_w.view_quick_bar
            assert legend_w.chk_lock_camera.text() == "Lock Camera View"
            assert legend_w.btn_reset_view.parentWidget() is legend_w.view_quick_bar
            assert legend_w.btn_reset_view.text() == "Reset View"
        finally:
            legend_w.close()
            legend_w.deleteLater()

        view_lock_events: List[bool] = []
        lock_cam_events: List[bool] = []
        widget.viewLockToggled.connect(view_lock_events.append)
        widget.lockCameraChanged.connect(lock_cam_events.append)
        widget.chk_lock_camera.setChecked(True)
        qapp.processEvents()
        assert view_lock_events == [True]
        assert lock_cam_events == [True]

        assert widget.btn_load_dir.styleSheet() == BUTTON_PRIMARY
        assert widget.btn_load_anno.styleSheet() == BUTTON_PRIMARY
        assert widget.btn_batch.styleSheet() == BUTTON_CTA
        assert widget.btn_batch_export is widget.btn_batch

        primary_buttons = [
            btn for btn in widget.findChildren(QPushButton) if btn.styleSheet() == BUTTON_PRIMARY
        ]
        assert set(primary_buttons) == {widget.btn_load_dir, widget.btn_load_anno}

        utility_buttons = [
            widget.btn_load_marker_color,
            widget.btn_load_celltype_color,
            widget.btn_load_mask,
            widget.btn_load_mask_dir,
            widget.btn_save_session,
            widget.btn_load_session,
            widget.btn_auto_segment,
            widget.btn_save_bounds,
            widget.btn_reset_scale_px,
            widget.btn_apply_canvas_size,
            widget.btn_reset_canvas_size,
            widget.btn_copy_canvas,
            widget.btn_save_canvas,
            widget.btn_save_viewer,
            widget.btn_export_mask,
            widget.btn_export_features,
            widget.btn_export_confidence,
            widget.btn_export_anno,
        ]
        for btn in utility_buttons:
            assert btn.styleSheet() == BUTTON_SECONDARY

        assert widget.lbl_sys_platform.text().startswith("System:")
        assert "CPU:" in widget.lbl_cpu.text()
        assert "Cores Available" in widget.lbl_cpu.text()
        assert widget.lbl_gpu.text()
        dev_values = [
            str(widget.combo_compute_device.itemData(i))
            for i in range(widget.combo_compute_device.count())
        ]
        assert "auto" in dev_values
        assert "cpu" in dev_values

        mps_text, mps_qss = resolve_accelerator_badge_spec("darwin", has_mps=True, has_cuda=False)
        assert mps_text == "Apple Silicon (MPS)"
        assert "#3A6A9A" in mps_qss

        cuda_text, cuda_qss = resolve_accelerator_badge_spec(
            "win32", has_mps=False, has_cuda=True, cuda_name="RTX 4090"
        )
        assert "CUDA" in cuda_text
        assert "#2D6A4F" in cuda_qss

        win_text, win_qss = resolve_accelerator_badge_spec("win32", has_mps=False, has_cuda=False)
        assert win_text
        assert "#2D6A4F" in win_qss
    finally:
        widget.close()
        qapp.processEvents()


def test_multisample_legend_theme_segmentation_and_dialog_sizes(qapp) -> None:
    """Verify Canvas card defaults, Legend copy cleanup, dark theme rules, and 1320x840 dialogs."""
    comp = MultiSampleComparisonWidget()
    legend = ViewerLegendWidget(viewer=None)
    seg_panel = SegmentationPanelWidget()

    df_diag = _build_grid_cells_df(["S1"], grid_n=4)
    summary_df = pd.DataFrame({"cell_type": ["Tumor", "CD8_T"], "Value": [12.5, 8.0]})

    dialogs = []
    try:
        assert comp.spin_gap.value() == 10
        assert any(
            lbl.text() == "Sample Selection & Canvas Layout"
            for lbl in comp.findChildren(QLabel)
        )

        assert all(
            "Layer visibility and color controls." not in lbl.text()
            for lbl in legend.findChildren(QLabel)
        )

        assert "QDialog" in SHARED_DARK_THEME
        assert "#1f232b" in SHARED_DARK_THEME
        assert "QScrollArea" in SHARED_DARK_THEME
        assert "background-color: transparent;" in SHARED_DARK_THEME

        assert seg_panel.btn_studio_popout.minimumHeight() >= 28

        dlg_expr = MarkerExpressionDialog(
            df_diag, markers=["CD3", "CD8"], celltype_col="cell_type"
        )
        dlg_pub = PublicationPlotStudioDialog(summary_df=summary_df)
        dlg_tab = TabbedPublicationStudioDialog(title="Test Studio")
        dlg_pheno = PhenotyperDiagnosticDialog(df=df_diag)
        dlg_gate = GatingStudioDialog()
        dlg_ens = HITLEnsembleStudioDialog(df=df_diag)
        dialogs.extend([dlg_expr, dlg_pub, dlg_tab, dlg_pheno, dlg_gate, dlg_ens])

        for dlg in dialogs:
            assert (dlg.width(), dlg.height()) == (1320, 840)
    finally:
        for dlg in dialogs:
            dlg.close()
        seg_panel.close()
        legend.close()
        comp.close()
        qapp.processEvents()


@pytest.mark.slow_regression
def test_live_controller_dock_titles_legend_tab_order_and_compute_sync(qapp) -> None:
    """Verify live ViewerController dock names, raised Legend tab, and compute device sync."""
    ctrl = ViewerController(show=False)
    try:
        QTest.qWait(260)
        qapp.processEvents()

        qt = ctrl.viewer.window._qt_window
        docks = qt.findChildren(QDockWidget)
        titles = {d.windowTitle() for d in docks}
        assert {"Control", "Canvas", "Segmentation", "Phenotyper", "Expression", "Analyzer", "Legend"}.issubset(titles)
        assert "TMA" not in titles
        assert "Marker" not in titles

        layer_list_dock = next(
            (d for d in docks if d.windowTitle().lower() == "layer list"), None
        )
        assert layer_list_dock is not None

        leg_wrapper = ctrl._legend_dock_wrapper
        assert leg_wrapper.windowTitle() == "Legend"
        assert leg_wrapper in qt.tabifiedDockWidgets(layer_list_dock)

        matched_tabbar = next(
            (
                tb
                for tb in qt.findChildren(QTabBar)
                if "legend" in [tb.tabText(i).lower() for i in range(tb.count())]
                and "layer list" in [tb.tabText(i).lower() for i in range(tb.count())]
            ),
            None,
        )
        assert matched_tabbar is not None
        assert matched_tabbar.tabText(matched_tabbar.currentIndex()) == "Legend"

        prev_env = os.environ.get("IRIS_COMPUTE_DEVICE")
        try:
            resolved_cpu = ctrl.control_widget.set_compute_device("cpu", emit=True)
            qapp.processEvents()
            assert resolved_cpu == "cpu"
            assert ctrl.state.compute_device == "cpu"
            assert os.environ.get("IRIS_COMPUTE_DEVICE") == "cpu"

            resolved_auto = ctrl.control_widget.set_compute_device("auto", emit=True)
            qapp.processEvents()
            assert resolved_auto == "auto"
            assert ctrl.state.compute_device == "auto"
        finally:
            if prev_env is None:
                os.environ.pop("IRIS_COMPUTE_DEVICE", None)
            else:
                os.environ["IRIS_COMPUTE_DEVICE"] = prev_env
    finally:
        _close_controller(qapp, ctrl)


@pytest.mark.slow_regression
def test_save_and_load_session_restores_workspace_maskless_centroids_and_scale(
    qapp, tmp_path: Path
) -> None:
    """Save full maskless workspace session and verify complete automatic restoration."""
    markers = ("CD3", "CD8")
    img_dir = _create_synthetic_ome_tiffs(tmp_path / "images", ["S_A", "S_B"], markers=markers, shape=(80, 80))

    df_ann = _build_grid_cells_df(["S_A", "S_B"], grid_n=4, spacing_px=14.0, origin_px=12.0)
    anno_path = tmp_path / "annotations.xlsx"
    df_ann.to_excel(anno_path, index=False)

    ct_colors_path = tmp_path / "celltype_colors.csv"
    pd.DataFrame(
        {
            "cell_type": ["Tumor", "CD8_T", "Macrophage"],
            "color": ["#FF2244", "#11DD77", "#3399FF"],
        }
    ).to_csv(ct_colors_path, index=False)

    session_path = tmp_path / "iris_workspace_session.json"

    prev_dev = os.environ.get("IRIS_COMPUTE_DEVICE")
    try:
        ctrl1 = ViewerController(show=False)
        try:
            QTest.qWait(260)
            qapp.processEvents()
            sample_names = _bind_directory_to_controller(ctrl1, img_dir, markers)
            ctrl1.multi_sample_svc.add_samples_to_canvas(sample_names)
            _pump_until(
                qapp,
                lambda: len(ctrl1._active_workers) == 0
                and set(sample_names).issubset(ctrl1.state.multi_sample_images.keys()),
            )

            ctrl1.annotation_svc.load_annotation_file(str(anno_path), show_dialog=False)
            qapp.processEvents()
            ctrl1.color_svc.load_celltype_colors(str(ct_colors_path), show_dialog=False)
            qapp.processEvents()

            # Uncalibrated px mode: 11 px -> lyr.size == 11.0 px
            assert ctrl1.state.scale_calibrated is False
            assert ctrl1.legend_widget.spin_centroid_size.suffix() == " px"
            ctrl1.legend_widget.spin_centroid_size.setValue(11)
            qapp.processEvents()
            ctrl1_pts = [
                lyr
                for lyr in ctrl1.viewer.layers
                if lyr.__class__.__name__ == "Points"
                and isinstance(getattr(lyr, "metadata", None), dict)
                and lyr.metadata.get("layer_type") == "phenotype"
                and lyr.metadata.get("representation") == "centroid"
            ]
            assert len(ctrl1_pts) == 6
            for lyr in ctrl1_pts:
                assert np.allclose(lyr.size, 11.0)
            assert ctrl1.state.centroid_point_size == 11
            assert ctrl1.legend_widget.get_centroid_size_px() == pytest.approx(11.0)

            # Calibrated um mode at 0.5 um/px: 11 px rescales to 5.5 um, then 11.0 um -> 22.0 px
            ctrl1.control_widget.spin_scale.setValue(0.5)
            qapp.processEvents()
            assert ctrl1.state.scale_calibrated is True
            assert ctrl1.legend_widget.spin_centroid_size.suffix() == " \u00b5m"
            assert ctrl1.legend_widget.spin_centroid_size.value() == pytest.approx(5.5)

            ctrl1.legend_widget.spin_centroid_size.setValue(11.0)
            ctrl1.control_widget.set_compute_device("cpu", emit=True)
            qapp.processEvents()
            for lyr in ctrl1_pts:
                assert np.allclose(lyr.size, 22.0)
            assert ctrl1.state.centroid_point_size == 22
            assert ctrl1.legend_widget.get_centroid_size_px() == pytest.approx(22.0)

            ctrl1._save_session(session_path)
            assert session_path.is_file()
        finally:
            _close_controller(qapp, ctrl1)

        ctrl2 = ViewerController(show=False)
        try:
            QTest.qWait(260)
            qapp.processEvents()
            ctrl2._load_session(session_path)
            _pump_until(
                qapp,
                lambda: len(ctrl2._active_workers) == 0
                and {"S_A", "S_B"}.issubset(ctrl2.state.multi_sample_images.keys()),
            )
            qapp.processEvents()

            assert ctrl2.state.image_dir == img_dir
            assert set(ctrl2.state.sample_layers_map.keys()) == {"S_A", "S_B"}

            img_layers = [
                lyr
                for lyr in ctrl2.viewer.layers
                if lyr.__class__.__name__ == "Image"
            ]
            assert len(img_layers) == 4

            assert ctrl2.state.master_df is not None
            assert len(ctrl2.state.master_df) == len(df_ann)
            assert set(ctrl2.state.master_df["Image"].astype(str)) == {"S_A", "S_B"}

            pts_layers = [
                lyr
                for lyr in ctrl2.viewer.layers
                if lyr.__class__.__name__ == "Points"
                and isinstance(getattr(lyr, "metadata", None), dict)
                and lyr.metadata.get("layer_type") == "phenotype"
                and lyr.metadata.get("representation") == "centroid"
            ]
            assert len(pts_layers) == 6
            assert {lyr.metadata.get("sample_name") for lyr in pts_layers} == {"S_A", "S_B"}

            tumor_layers = [lyr for lyr in pts_layers if lyr.name.startswith("Tumor")]
            assert len(tumor_layers) == 2
            expected_tumor_rgb = np.array(mcolors.to_rgb("#FF2244"))
            for lyr in tumor_layers:
                assert np.allclose(lyr.face_color[0, :3], expected_tumor_rgb, atol=0.03)
                assert np.allclose(lyr.size, 22.0)

            assert ctrl2.state.scale_calibrated is True
            assert ctrl2.state.scale_factor == pytest.approx(0.5)
            assert ctrl2.control_widget.spin_scale.value() == pytest.approx(0.5)
            assert ctrl2.state.centroid_point_size == 22
            assert ctrl2.legend_widget.spin_centroid_size.value() == pytest.approx(11.0)
            assert ctrl2.legend_widget.spin_centroid_size.suffix() == " \u00b5m"
            assert ctrl2.legend_widget.get_centroid_size_px() == pytest.approx(22.0)
            assert ctrl2.state.compute_device == "cpu"
            assert ctrl2.control_widget.combo_compute_device.currentData() == "cpu"
        finally:
            _close_controller(qapp, ctrl2)
    finally:
        if prev_dev is None:
            os.environ.pop("IRIS_COMPUTE_DEVICE", None)
        else:
            os.environ["IRIS_COMPUTE_DEVICE"] = prev_dev


def test_maskless_centroids_single_and_multi_sample_legend_and_curation(
    qapp, tmp_path: Path
) -> None:
    """Verify maskless colored centroids, Legend controls, swatch edits, and click curation."""
    markers = ("CD3", "CD8")
    img_dir = _create_synthetic_ome_tiffs(tmp_path / "images", ["S1", "S2"], markers=markers, shape=(120, 120))
    df_ann = _build_grid_cells_df(["S1", "S2"], grid_n=4, spacing_px=18.0, origin_px=16.0)
    anno_csv = tmp_path / "cells.csv"
    df_ann.to_csv(anno_csv, index=False)

    ctrl = ViewerController(show=False)
    try:
        QTest.qWait(260)
        qapp.processEvents()
        sample_names = _bind_directory_to_controller(ctrl, img_dir, markers)

        ctrl.image_svc.on_sample_selected("S1")
        _pump_until(
            qapp,
            lambda: len(ctrl._active_workers) == 0
            and "S1" in ctrl.state.sample_layers_map
            and len(ctrl.state.sample_layers_map["S1"]) >= 2,
        )
        ctrl.annotation_svc.load_annotation_file(str(anno_csv), show_dialog=False)
        qapp.processEvents()

        assert not ctrl.state.masks_map
        assert ctrl.state.current_mask is None

        single_pts = [
            lyr
            for lyr in ctrl.viewer.layers
            if lyr.__class__.__name__ == "Points"
            and isinstance(getattr(lyr, "metadata", None), dict)
            and lyr.metadata.get("layer_type") == "phenotype"
            and lyr.metadata.get("representation") == "centroid"
        ]
        assert len(single_pts) == 3
        for lyr in single_pts:
            ct_name = lyr.name.split(" [")[0]
            hex_c = ctrl.color_svc.get_celltype_color(ct_name)
            assert np.allclose(lyr.face_color[0, :3], mcolors.to_rgb(hex_c), atol=0.03)

        assert not ctrl.legend_widget.centroid_size_container.isHidden()
        row_names = {r.name for r in ctrl.legend_widget.ref_ct_rows}
        assert {"Tumor", "CD8_T", "Macrophage"}.issubset(row_names)

        ctrl.multi_sample_svc.add_samples_to_canvas(sample_names)
        _pump_until(
            qapp,
            lambda: len(ctrl._active_workers) == 0
            and set(sample_names).issubset(ctrl.state.multi_sample_images.keys()),
        )
        qapp.processEvents()

        multi_pts = [
            lyr
            for lyr in ctrl.viewer.layers
            if lyr.__class__.__name__ == "Points"
            and isinstance(getattr(lyr, "metadata", None), dict)
            and lyr.metadata.get("layer_type") == "phenotype"
            and lyr.metadata.get("representation") == "centroid"
        ]
        assert len(multi_pts) == 6
        assert {lyr.metadata.get("sample_name") for lyr in multi_pts} == {"S1", "S2"}
        assert not ctrl.legend_widget.centroid_size_container.isHidden()

        ctrl.legend_widget.spin_centroid_size.setValue(14)
        qapp.processEvents()
        for lyr in multi_pts:
            assert np.allclose(lyr.size, 14.0)

        tumor_row = next(r for r in ctrl.legend_widget.ref_ct_rows if r.name == "Tumor")
        tumor_row.update_swatch_display("#00FFAA")
        tumor_row.colorChanged.emit("Tumor", "#00FFAA")
        qapp.processEvents()
        tumor_pts = [lyr for lyr in multi_pts if lyr.name.startswith("Tumor")]
        assert len(tumor_pts) == 2
        expected_rgb = np.array(mcolors.to_rgb("#00FFAA"))
        for lyr in tumor_pts:
            assert np.allclose(lyr.face_color[0, :3], expected_rgb, atol=0.03)

        offsets = _get_bounds_offsets(ctrl, sample_names)
        assert "S2" in offsets
        target_row = df_ann[(df_ann["Image"] == "S2") & (df_ann["cell_type"] == "Tumor")].iloc[0]
        target_oid = int(target_row["ObjectNumber"])
        world_yx = np.array(
            [
                float(target_row["Pos_Y"]) + offsets["S2"][0],
                float(target_row["Pos_X"]) + offsets["S2"][1],
            ],
            dtype=float,
        )

        hit_id, hit_sample = ctrl.curation_svc.get_cell_at_position(world_yx)
        assert hit_id == target_oid
        assert hit_sample == "S2"

        ctrl.curation_svc.apply_quick_phenotype_change(target_oid, "CD8_T", "cell_type", "S2")
        qapp.processEvents()

        updated_row = ctrl.state.master_df[
            (ctrl.state.master_df["Image"] == "S2")
            & (ctrl.state.master_df["ObjectNumber"] == target_oid)
        ]
        assert updated_row["cell_type"].iloc[0] == "CD8_T"

        s2_tumor = next(
            lyr
            for lyr in ctrl.viewer.layers
            if lyr.__class__.__name__ == "Points"
            and lyr.metadata.get("layer_type") == "phenotype"
            and lyr.metadata.get("sample_name") == "S2"
            and lyr.name.startswith("Tumor")
        )
        s2_cd8 = next(
            lyr
            for lyr in ctrl.viewer.layers
            if lyr.__class__.__name__ == "Points"
            and lyr.metadata.get("layer_type") == "phenotype"
            and lyr.metadata.get("sample_name") == "S2"
            and lyr.name.startswith("CD8_T")
        )
        assert target_oid not in s2_tumor.metadata["object_ids"]
        assert target_oid in s2_cd8.metadata["object_ids"]

        ctrl.curation_svc.apply_quick_phenotype_change(target_oid, "Stromal_New", "cell_type", "S2")
        qapp.processEvents()
        updated_row2 = ctrl.state.master_df[
            (ctrl.state.master_df["Image"] == "S2")
            & (ctrl.state.master_df["ObjectNumber"] == target_oid)
        ]
        assert updated_row2["cell_type"].iloc[0] == "Stromal_New"
        assert target_oid not in s2_cd8.metadata["object_ids"]

        s2_new = next(
            (
                lyr
                for lyr in ctrl.viewer.layers
                if lyr.__class__.__name__ == "Points"
                and lyr.metadata.get("layer_type") == "phenotype"
                and lyr.metadata.get("sample_name") == "S2"
                and lyr.name.startswith("Stromal_New")
            ),
            None,
        )
        assert s2_new is not None
        assert s2_new.metadata["object_ids"] == [target_oid]
        assert len(s2_new.data) == 1
    finally:
        _close_controller(qapp, ctrl)


def test_voronoi_tessellation_and_concentric_shell_engine_unit() -> None:
    """Unit-test Voronoi clipping, edge extraction, and exact BFS 1-/2-/3-layer shells."""
    df_multi = pd.DataFrame(
        {
            "Image": ["S1", "S1", "S1", "S1", "S2", "S2"],
            "Pos_X": [20.0, 20.0, 45.0, 70.0, 15.0, 35.0],
            "Pos_Y": [20.0, 20.0, 25.0, 60.0, 20.0, 22.0],
            "cell_type": ["A", "A", "B", "A", "A", "B"],
        }
    )
    vor_res = compute_clipped_voronoi_cells(
        df_multi,
        pixel_size_um=1.0,
        calibrated=True,
        max_cell_radius_um=25.0,
        image_shapes_by_sample={"S1": (100, 100), "S2": (80, 80)},
    )
    assert isinstance(vor_res, VoronoiTessellationResult)
    assert len(vor_res.polygons_yx) == len(df_multi)
    assert vor_res.unit_label == "cells/mm\u00b2"
    assert set(vor_res.sample_slices.keys()) == {"S1", "S2"}

    for idx in vor_res.sample_slices["S1"]:
        poly = vor_res.polygons_yx[int(idx)]
        assert poly is not None and len(poly) >= 3
        assert np.all(poly[:, 0] >= -1e-6) and np.all(poly[:, 0] <= 100.0 + 1e-6)
        assert np.all(poly[:, 1] >= -1e-6) and np.all(poly[:, 1] <= 100.0 + 1e-6)
        cy = float(df_multi["Pos_Y"].iloc[int(idx)])
        cx = float(df_multi["Pos_X"].iloc[int(idx)])
        radii = np.hypot(poly[:, 0] - cy, poly[:, 1] - cx)
        assert float(np.max(radii)) <= 25.0 + 1e-5

    for idx in vor_res.sample_slices["S2"]:
        poly = vor_res.polygons_yx[int(idx)]
        assert poly is not None and len(poly) >= 3
        assert np.all(poly[:, 0] <= 80.0 + 1e-6)
        assert np.all(poly[:, 1] <= 80.0 + 1e-6)

    assert np.all(np.isfinite(vor_res.local_density))
    assert np.all(vor_res.local_density > 0.0)

    vor_px = compute_clipped_voronoi_cells(
        df_multi,
        pixel_size_um=0.5,
        calibrated=False,
        max_cell_radius_um=25.0,
        image_shapes_by_sample={"S1": (100, 100), "S2": (80, 80)},
    )
    assert vor_px.unit_label == "cells/px\u00b2"
    assert np.allclose(vor_px.local_density, 1.0 / vor_px.areas_px2)

    xs, ys = np.meshgrid(np.arange(5) * 20.0 + 10.0, np.arange(5) * 20.0 + 10.0)
    grid_rows = []
    idx_counter = 0
    for r in range(5):
        for c in range(5):
            md = abs(r - 2) + abs(c - 2)
            ct = "Anchor" if md == 0 else ("T_Cell" if md == 1 else ("Macrophage" if md == 2 else "Tumor"))
            grid_rows.append(
                {
                    "Image": "Lattice",
                    "ObjectNumber": idx_counter + 1,
                    "Pos_X": float(xs[r, c]),
                    "Pos_Y": float(ys[r, c]),
                    "cell_type": ct,
                }
            )
            idx_counter += 1
    df_lattice = pd.DataFrame(grid_rows)
    graph = build_spatial_graph(
        df_lattice,
        mode="radius",
        radius_um=22.0,
        microns_per_pixel=1.0,
        sample_col="Image",
    )

    segs_all = extract_graph_edge_segments_yx(graph, sample_name="Lattice")
    assert segs_all.ndim == 3 and segs_all.shape[1:] == (2, 2)
    assert segs_all.shape[0] == 40
    segs_short = extract_graph_edge_segments_yx(graph, sample_name="Lattice", max_length_px=15.0)
    assert segs_short.shape == (0, 2, 2)

    shell_res = compute_concentric_neighbor_layers(
        graph,
        df_lattice["cell_type"].tolist(),
        ["Anchor"],
        max_layers=3,
        sample_name="Lattice",
    )
    assert isinstance(shell_res, ConcentricLayerResult)
    assert int(np.sum(shell_res.cell_layer == 0)) == 1
    assert int(np.sum(shell_res.cell_layer == 1)) == 4
    assert int(np.sum(shell_res.cell_layer == 2)) == 8
    assert int(np.sum(shell_res.cell_layer == 3)) == 8
    assert int(np.sum(shell_res.cell_layer == -1)) == 4

    assert set(shell_res.hop_edges_by_layer.keys()) == {1, 2, 3}
    for hop_layer, (src_idx, dst_idx) in shell_res.hop_edges_by_layer.items():
        assert len(src_idx) > 0
        assert np.all(shell_res.cell_layer[src_idx] == hop_layer - 1)
        assert np.all(shell_res.cell_layer[dst_idx] == hop_layer)

    summary = shell_res.layer_summary_df
    assert set(summary["layer"].tolist()) == {1, 2, 3}
    assert np.all(np.isfinite(summary["log2_enrichment"].to_numpy(dtype=float)))
    for layer_id in (1, 2, 3):
        sub_s = summary[summary["layer"] == layer_id]
        assert float(sub_s["proportion"].sum()) == pytest.approx(1.0)
        assert np.allclose(
            sub_s["percentage"].to_numpy(dtype=float),
            sub_s["proportion"].to_numpy(dtype=float) * 100.0,
        )


@pytest.mark.slow_regression
def test_all_four_analyzer_canvas_overlays_maskless_multisample_e2e(
    qapp, tmp_path: Path
) -> None:
    """Exercise all 4 Analyzer tabs' spatial overlays and Clear cleanup on maskless Canvas grid."""
    markers = ("CD3", "CD8")
    sample_names = ["Core_r1c1", "Core_r1c2"]
    img_dir = _create_synthetic_ome_tiffs(tmp_path / "images", sample_names, markers=markers, shape=(120, 120))
    df_ann = _build_grid_cells_df(sample_names, grid_n=6, spacing_px=16.0, origin_px=18.0)
    anno_csv = tmp_path / "cohort.csv"
    df_ann.to_csv(anno_csv, index=False)

    ctrl = ViewerController(show=False)
    studio = None
    try:
        QTest.qWait(260)
        qapp.processEvents()
        _bind_directory_to_controller(ctrl, img_dir, markers)
        ctrl.multi_sample_svc.add_samples_to_canvas(sample_names)
        _pump_until(
            qapp,
            lambda: len(ctrl._active_workers) == 0
            and set(sample_names).issubset(ctrl.state.multi_sample_images.keys()),
        )
        ctrl.annotation_svc.load_annotation_file(str(anno_csv), show_dialog=False)
        qapp.processEvents()

        assert not ctrl.state.masks_map
        assert ctrl.state.current_mask is None
        offsets = _get_bounds_offsets(ctrl, sample_names)
        assert set(offsets.keys()) == {"Core_r1c1", "Core_r1c2"}
        assert offsets["Core_r1c1"] == pytest.approx((0.0, 0.0))
        assert offsets["Core_r1c2"] == pytest.approx((0.0, 130.0))

        panel = ctrl.analyzer_panel

        def _tab_overlay_layers(tab_key: str) -> List[object]:
            return [
                lyr
                for lyr in ctrl.viewer.layers
                if isinstance(getattr(lyr, "metadata", None), dict)
                and lyr.metadata.get("analyzer_tab") == tab_key
            ]

        def _assert_translations_match(layers: Sequence[object]) -> None:
            matched_samples = set()
            for lyr in layers:
                sname = lyr.metadata.get("sample_name")
                if sname in offsets:
                    trans = tuple(float(v) for v in lyr.translate[-2:])
                    assert trans == pytest.approx(offsets[sname])
                    matched_samples.add(sname)
            assert matched_samples == set(offsets.keys())

        # 1. Density tab: 2-choice geometry (legacy Centroid maps to Voronoi Shapes) + Clear
        panel.switch_tab(0)
        dw = panel.density_widget
        assert list(DENSITY_GEOMETRY_CHOICES) == [
            GEOMETRY_MASK,
            GEOMETRY_VORONOI,
        ]
        assert [
            dw.combo_render_geometry.itemText(i) for i in range(dw.combo_render_geometry.count())
        ] == list(DENSITY_GEOMETRY_CHOICES)
        assert list(RENDER_GEOMETRY_CHOICES) == [
            GEOMETRY_MASK,
            GEOMETRY_VORONOI,
            GEOMETRY_CENTROID,
        ]
        assert [
            dw.combo_canvas_overlay.itemText(i) for i in range(dw.combo_canvas_overlay.count())
        ] == ["Local Cell Density"]
        dw.set_rois(
            [
                ROISpec(
                    name=f"{sname}_ROI",
                    sample=sname,
                    inclusion_polygons=[
                        np.array([[10.0, 10.0], [10.0, 110.0], [110.0, 110.0], [110.0, 10.0]])
                    ],
                )
                for sname in sample_names
            ],
            source_mode="Custom Drawn / JSON ROIs",
        )
        dw.combo_area_mode.setCurrentText("Custom Drawn / JSON ROIs")
        dw.compute_density()

        assert dw.combo_render_geometry.currentText() == GEOMETRY_VORONOI
        dens_vor_layers = dw.show_overlay_on_canvas()
        assert len(dens_vor_layers) == 2
        assert all(lyr.__class__.__name__ == "Shapes" for lyr in dens_vor_layers)
        _assert_translations_match(dens_vor_layers)

        dw.combo_render_geometry.setCurrentText(GEOMETRY_CENTROID)
        assert dw.combo_render_geometry.currentText() == GEOMETRY_VORONOI
        dens_legacy_layers = dw.show_overlay_on_canvas()
        assert len(dens_legacy_layers) == 2
        assert all(lyr.__class__.__name__ == "Shapes" for lyr in dens_legacy_layers)
        _assert_translations_match(dens_legacy_layers)

        assert dw.clear_canvas_overlays() >= 2
        assert _tab_overlay_layers("density") == []

        # 2. Proportions tab: Local Diversity (Shannon) (Voronoi + Centroids) + Clear
        panel.switch_tab(1)
        pw = panel.proportion_widget
        assert [
            pw.combo_canvas_overlay.itemText(i) for i in range(pw.combo_canvas_overlay.count())
        ] == ["Local Diversity (Shannon)"]
        pw.compute_proportions()
        assert pw.combo_render_geometry.currentText() == GEOMETRY_VORONOI
        prop_layers = pw.show_overlay_on_canvas()
        assert len(prop_layers) == 2
        assert all(lyr.__class__.__name__ == "Shapes" for lyr in prop_layers)
        _assert_translations_match(prop_layers)

        pw.combo_render_geometry.setCurrentText(GEOMETRY_CENTROID)
        prop_pt_layers = pw.show_overlay_on_canvas()
        assert len(prop_pt_layers) == 2
        assert all(lyr.__class__.__name__ == "Points" for lyr in prop_pt_layers)
        _assert_translations_match(prop_pt_layers)

        assert pw.clear_canvas_overlays() >= 2
        assert _tab_overlay_layers("proportion") == []

        # 3. Interactions tab: all 6 canvas overlay modes + Studio 1-/2-/3-layer tab + Clear
        panel.switch_tab(2)
        iw = panel.interactions_widget
        iw.spin_permutations.setValue(50)
        iw.run_analysis(sync=True)
        qapp.processEvents()

        assert list(OVERLAY_KIND_CHOICES) == [
            "Pairwise Interacting Edges (Source <-> Target)",
            "Delaunay Triangulation (Lines)",
            "Voronoi Diagram (Cells)",
            "Voronoi + Delaunay Dual Overlay",
            "1-, 2-, and 3-Layer Neighbor Shells",
            OVERLAY_NND,
        ]

        iw.combo_overlay_kind.setCurrentText("Pairwise Interacting Edges (Source <-> Target)")
        iw.combo_source_type.setCurrentText("Tumor")
        iw.combo_target_type.setCurrentText("CD8_T")
        segs_pair = iw.highlight_edges_on_canvas()
        assert len(segs_pair) > 0
        pair_layers = _tab_overlay_layers("interactions")
        assert len(pair_layers) == 2
        assert all(lyr.__class__.__name__ == "Shapes" for lyr in pair_layers)
        assert all(set(lyr.shape_type) == {"line"} for lyr in pair_layers)
        _assert_translations_match(pair_layers)
        all_edge_xs = np.concatenate(
            [
                np.asarray(seg)[:, 1] + float(lyr.translate[-1])
                for lyr in pair_layers
                for seg in lyr.data
            ]
        )
        c2_x_off = offsets["Core_r1c2"][1]
        assert np.any(all_edge_xs < c2_x_off)
        assert np.any(all_edge_xs >= c2_x_off)

        iw.combo_overlay_kind.setCurrentText("Delaunay Triangulation (Lines)")
        segs_del = iw.highlight_edges_on_canvas()
        assert len(segs_del) > 0
        del_layers = _tab_overlay_layers("interactions")
        assert len(del_layers) == 2
        assert all(lyr.__class__.__name__ == "Shapes" for lyr in del_layers)
        _assert_translations_match(del_layers)

        iw.combo_overlay_kind.setCurrentText("Voronoi Diagram (Cells)")
        iw.highlight_edges_on_canvas()
        vor_int_layers = _tab_overlay_layers("interactions")
        assert len(vor_int_layers) == 2
        assert all(lyr.__class__.__name__ == "Shapes" for lyr in vor_int_layers)
        _assert_translations_match(vor_int_layers)

        iw.combo_overlay_kind.setCurrentText("Voronoi + Delaunay Dual Overlay")
        segs_dual = iw.highlight_edges_on_canvas()
        assert len(segs_dual) > 0
        dual_layers = _tab_overlay_layers("interactions")
        assert len(dual_layers) == 4
        assert any("Voronoi" in lyr.name for lyr in dual_layers)
        assert any("Delaunay" in lyr.name for lyr in dual_layers)
        _assert_translations_match(dual_layers)

        assert list(SHELL_GEOMETRY_CHOICES) == [
            "Nuclear Mask + Hop Lines",
            "Voronoi Cells + Hop Lines",
            "Centroids + Hop Lines",
        ]
        iw.combo_overlay_kind.setCurrentText("1-, 2-, and 3-Layer Neighbor Shells")
        iw.combo_source_type.setCurrentText("Tumor")
        first_depth = next(iter(SHELL_LAYER_DEPTH_CHOICES.keys()))
        iw.combo_shell_layers.setCurrentText(first_depth)
        for geom_choice in SHELL_GEOMETRY_CHOICES:
            iw.combo_shell_geometry.setCurrentText(geom_choice)
            segs_shell = iw.highlight_edges_on_canvas()
            assert len(segs_shell) > 0
            shell_layers = _tab_overlay_layers("interactions")
            assert len(shell_layers) >= 2
            _assert_translations_match(shell_layers)

        assert iw.clear_canvas_overlays() >= 2
        assert _tab_overlay_layers("interactions") == []

        studio = iw.open_popup_window()
        assert isinstance(studio, PairwiseInteractionStudioDialog)
        assert studio.tabs.count() == 8
        assert studio.tabs.tabText(3) == "1- / 2- / 3-Layer Shell Enrichment"
        assert studio.tabs.tabText(4) == "Conditional Cell Ratio (CCR) Heatmap"
        assert studio.tabs.tabText(5) == "Nearest-Neighbor Distance (Source -> Target)"
        assert studio.tabs.tabText(6) == "Spatial Co-Occurrence"
        studio.tabs.setCurrentIndex(3)
        qapp.processEvents()
        assert len(studio.current_figure().axes) == 2

        # 4. Neighborhoods tab: Voronoi CN polygons on maskless multi-sample grid + Clear
        panel.switch_tab(3)
        nw = panel.neighborhoods_widget
        nw.combo_render_geometry.setCurrentText("Auto (Mask or Voronoi)")
        assert nw.combo_render_geometry.currentText() == GEOMETRY_VORONOI
        nw.spin_mw_niches.setValue(3)
        nw.extract_neighborhoods(sync=True)
        qapp.processEvents()

        cn_vor_layers = [
            lyr
            for lyr in ctrl.viewer.layers
            if isinstance(getattr(lyr, "metadata", None), dict)
            and lyr.metadata.get("iris_neighborhood_overlay")
        ]
        assert len(cn_vor_layers) == 2
        assert all(lyr.__class__.__name__ == "Shapes" for lyr in cn_vor_layers)
        assert all(lyr.metadata.get("iris_neighborhood_voronoi") is True for lyr in cn_vor_layers)
        _assert_translations_match(cn_vor_layers)

        assert nw.clear_canvas_overlays() >= 2
        remaining_cn = [
            lyr
            for lyr in ctrl.viewer.layers
            if isinstance(getattr(lyr, "metadata", None), dict)
            and lyr.metadata.get("iris_neighborhood_overlay")
        ]
        assert remaining_cn == []
    finally:
        if studio is not None:
            studio.close()
        _close_controller(qapp, ctrl)
