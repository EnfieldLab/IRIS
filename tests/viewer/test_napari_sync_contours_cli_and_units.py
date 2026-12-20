"""End-to-end tests for Napari property sync, outer contours, Analyzer overlays, CLI, and units."""
from __future__ import annotations

import ast
import io
import os
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import matplotlib.colors as mcolors
import numpy as np
import pandas as pd
import pytest
import tifffile
from qtpy.QtCore import Qt, qInstallMessageHandler
from qtpy.QtTest import QTest
from qtpy.QtWidgets import QHBoxLayout, QLabel, QWidget
from skimage.segmentation import find_boundaries

from iris_analyzer.widgets.analyzer_panel import IrisAnalyzerPanelWidget
from iris_analyzer.widgets.density_widget import (
    DENSITY_GEOMETRY_CHOICES,
    GEOMETRY_AUTO,
    GEOMETRY_CENTROID,
    GEOMETRY_MASK,
    GEOMETRY_VORONOI,
    RENDER_GEOMETRY_CHOICES,
    render_scalar_values_on_mask,
)
from iris_analyzer.widgets.interactions_widget import (
    SHELL_GEOMETRY_CHOICES,
    SHELL_LAYER_DEPTH_CHOICES,
)
from iris_analyzer.widgets.neighborhoods_widget import (
    METHOD_MOVING_WINDOW,
    METHOD_SPATIAL_LDA,
    OVERLAY_DISCRETE,
    OVERLAY_ENTROPY,
    OVERLAY_TOPIC_PROB,
)
from iris_common.logging import (
    VALID_VERBOSITY_LEVELS,
    get_log_file,
    get_log_verbosity,
    iris_log,
    log_error,
    log_info,
    log_warn,
    set_log_file,
    set_log_verbosity,
)
from iris_viewer.app.controller import ViewerController
from iris_viewer.app.services.image_service import standardize_directory_samples
from iris_viewer.io.loaders import discover_sample_sources
from iris_viewer.main import (
    _normalize_cli_argv,
    apply_cli_launch_options,
    build_cli_parser,
    build_setup_segmentation_parser,
    collect_runtime_info,
    main,
)
from iris_viewer.widgets.phenotyping.patch_gallery_widget import (
    SpatialPatchGalleryWidget,
)

_VOID_QT_EVENT_NAMES = frozenset(
    {
        "closeEvent",
        "keyPressEvent",
        "mousePressEvent",
        "mouseDoubleClickEvent",
        "mouseReleaseEvent",
        "mouseMoveEvent",
        "wheelEvent",
        "resizeEvent",
        "paintEvent",
        "showEvent",
        "hideEvent",
        "_on_canvas_double_click",
        "_on_outer_contour_color_click",
    }
)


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
    """Drain active workers, close child popups, and tear down ViewerController."""
    if ctrl is None:
        return
    try:
        sp = getattr(ctrl, "segmentation_panel", None)
        if sp is not None and getattr(sp, "popup_dialog", None) is not None:
            sp.popup_dialog.close()
        pp = getattr(ctrl, "phenotyper_panel", None)
        if pp is not None:
            for attr in ("ensemble_studio_dialog", "iris_grid_dialog"):
                dlg = getattr(pp, attr, None)
                if dlg is not None:
                    dlg.close()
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
    yy, xx = np.mgrid[0:h, 0:w]
    for s_idx, sname in enumerate(sample_names):
        arr = np.zeros((len(markers), h, w), dtype=np.uint16)
        for ch_idx in range(len(markers)):
            base = 200 * (s_idx + 1) + 50 * (ch_idx + 1)
            arr[ch_idx] = (base + ((xx * 3 + yy * 5 + ch_idx * 40) % 500)).astype(np.uint16)
        tifffile.imwrite(
            img_dir / f"{sname}.ome.tif",
            arr,
            photometric="minisblack",
            metadata={"axes": "CYX", "Channel": {"Name": list(markers)}},
        )
    return img_dir


def _build_grid_cells_and_masks(
    sample_names: Sequence[str],
    *,
    grid_n: int = 5,
    spacing_px: float = 18.0,
    origin_px: float = 18.0,
    shape: Tuple[int, int] = (120, 120),
    disk_radius: float = 4.0,
) -> Tuple[pd.DataFrame, Dict[str, np.ndarray]]:
    """Create matching cell table rows and non-overlapping nuclear segmentation masks."""
    h, w = int(shape[0]), int(shape[1])
    yy, xx = np.mgrid[0:h, 0:w]
    rows: List[dict] = []
    masks: Dict[str, np.ndarray] = {}

    for s_idx, sname in enumerate(sample_names):
        mask_2d = np.zeros((h, w), dtype=np.uint16)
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
                dist2 = (yy - py) ** 2 + (xx - px) ** 2
                mask_2d[dist2 <= disk_radius ** 2] = obj_num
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
        masks[sname] = mask_2d

    return pd.DataFrame(rows), masks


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


def _extract_canvas_legend_entries(canvas_legend) -> Dict[str, str]:
    """Extract ``{label_text: hex_color}`` rows and colorbar cards rendered in Active Legend."""
    if hasattr(canvas_legend, "flush_pending_refresh"):
        canvas_legend.flush_pending_refresh()
    entries: Dict[str, str] = {}
    root_layout = getattr(canvas_legend, "layout", None)
    if root_layout is None:
        return entries
    for idx in range(root_layout.count()):
        item = root_layout.itemAt(idx)
        if item is None:
            continue
        card = item.widget()
        if card is not None and card.objectName() == "CanvasLegendColorbarCard":
            card_labels = card.findChildren(QLabel)
            grad_widgets = [w for w in card.findChildren(QWidget) if hasattr(w, "_stops")]
            if card_labels and grad_widgets and getattr(grad_widgets[0], "_stops", None):
                entries[card_labels[0].text()] = str(grad_widgets[0]._stops[-1]).lower()
            continue
        sub = item.layout()
        if not isinstance(sub, QHBoxLayout):
            continue
        labels = [
            sub.itemAt(j).widget()
            for j in range(sub.count())
            if sub.itemAt(j) is not None and isinstance(sub.itemAt(j).widget(), QLabel)
        ]
        if len(labels) < 2:
            continue
        swatch_lbl, name_lbl = labels[0], labels[1]
        m = re.search(r"background-color:\s*(#[0-9A-Fa-f]{6})", swatch_lbl.styleSheet())
        if m:
            entries[name_lbl.text()] = m.group(1).lower()
    return entries


def _extract_canvas_legend_colorbars(canvas_legend) -> Dict[str, List[str]]:
    """Extract ``{title: gradient_stops}`` from ``CanvasLegendColorbarCard`` widgets."""
    if hasattr(canvas_legend, "flush_pending_refresh"):
        canvas_legend.flush_pending_refresh()
    cards: Dict[str, List[str]] = {}
    root_layout = getattr(canvas_legend, "layout", None)
    if root_layout is None:
        return cards
    for idx in range(root_layout.count()):
        item = root_layout.itemAt(idx)
        card = item.widget() if item is not None else None
        if card is None or card.objectName() != "CanvasLegendColorbarCard":
            continue
        card_labels = card.findChildren(QLabel)
        grad_widgets = [w for w in card.findChildren(QWidget) if hasattr(w, "_stops")]
        if card_labels and grad_widgets:
            cards[card_labels[0].text()] = [str(s).lower() for s in grad_widgets[0]._stops]
    return cards


def _iter_direct_returns(fn_node: ast.FunctionDef) -> List[ast.Return]:
    """Return ``ast.Return`` nodes belonging directly to *fn_node*, skipping nested scopes."""
    found: List[ast.Return] = []
    stack: List[ast.AST] = list(fn_node.body)
    while stack:
        node = stack.pop()
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)):
            continue
        if isinstance(node, ast.Return):
            found.append(node)
        else:
            stack.extend(ast.iter_child_nodes(node))
    return found


@pytest.mark.slow_regression
def test_virtual_return_signatures_ast_and_analyzer_canvas_double_click(
    qapp, repo_root: Path
) -> None:
    """Verify Qt virtual override return types via AST and live QTest.mouseDClick on all 4 Analyzer tabs."""
    src_root = repo_root / "src"
    bad_void_returns: List[str] = []
    bad_event_filters: List[str] = []
    bad_analyzer_lambdas: List[str] = []

    for py_path in sorted(src_root.rglob("*.py")):
        rel = str(py_path.relative_to(repo_root))
        tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=str(py_path))
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef):
                if node.name in _VOID_QT_EVENT_NAMES:
                    for ret in _iter_direct_returns(node):
                        is_none = ret.value is None or (
                            isinstance(ret.value, ast.Constant) and ret.value.value is None
                        )
                        if not is_none:
                            bad_void_returns.append(f"{rel}:{ret.lineno} ({node.name})")
                elif node.name == "eventFilter":
                    rets = _iter_direct_returns(node)
                    if not rets:
                        bad_event_filters.append(f"{rel}:{node.lineno} (missing return)")
                    for ret in rets:
                        is_none = ret.value is None or (
                            isinstance(ret.value, ast.Constant) and ret.value.value is None
                        )
                        if is_none:
                            bad_event_filters.append(f"{rel}:{ret.lineno} (returns None)")

            if "iris_analyzer" in py_path.parts and isinstance(node, ast.Assign):
                for tgt in node.targets:
                    if (
                        isinstance(tgt, ast.Attribute)
                        and tgt.attr == "mouseDoubleClickEvent"
                        and isinstance(node.value, ast.Lambda)
                    ):
                        bad_analyzer_lambdas.append(f"{rel}:{node.lineno}")

    assert bad_void_returns == [], f"Non-None return in void Qt handler: {bad_void_returns}"
    assert bad_event_filters == [], f"Invalid eventFilter return: {bad_event_filters}"
    assert bad_analyzer_lambdas == [], f"Lambda mouseDoubleClickEvent in Analyzer: {bad_analyzer_lambdas}"

    df_cells, _ = _build_grid_cells_and_masks(["S1", "S2"], grid_n=4, spacing_px=16.0)
    panel = IrisAnalyzerPanelWidget()
    panel.resize(920, 740)
    panel.show()

    captured_errors: List[str] = []
    orig_excepthook = sys.excepthook
    prev_msg_handler = None

    def _trap_excepthook(exc_type, exc_value, exc_tb) -> None:
        captured_errors.append(f"{exc_type.__name__}: {exc_value}")
        orig_excepthook(exc_type, exc_value, exc_tb)

    def _trap_qt_msg(msg_type, context, message) -> None:
        text = str(message)
        if "TypeError" in text or "sipBadCatcherResult" in text:
            captured_errors.append(text)
        if prev_msg_handler is not None:
            prev_msg_handler(msg_type, context, message)

    sys.excepthook = _trap_excepthook
    prev_msg_handler = qInstallMessageHandler(_trap_qt_msg)
    try:
        panel.set_data(df_cells, markers=["CD3", "CD8"], celltype_col="cell_type")
        qapp.processEvents()

        panel.switch_tab(0)
        panel.density_widget.compute_density()
        panel.switch_tab(1)
        panel.proportion_widget.compute_proportions()
        panel.switch_tab(2)
        panel.interactions_widget.spin_permutations.setValue(25)
        panel.interactions_widget.run_analysis(sync=True)
        panel.switch_tab(3)
        panel.neighborhoods_widget.spin_mw_niches.setValue(3)
        panel.neighborhoods_widget.extract_neighborhoods(sync=True)
        qapp.processEvents()

        widgets = (
            panel.density_widget,
            panel.proportion_widget,
            panel.interactions_widget,
            panel.neighborhoods_widget,
        )
        for tab_idx, sub_w in enumerate(widgets):
            panel.switch_tab(tab_idx)
            qapp.processEvents()
            assert sub_w.canvas.width() > 0 and sub_w.canvas.height() > 0
            QTest.mouseDClick(sub_w.canvas, Qt.LeftButton)
            qapp.processEvents()
            assert sub_w.popup_dialog is not None
            assert sub_w.popup_dialog.isVisible()
            sub_w.popup_dialog.close()
            qapp.processEvents()

        assert captured_errors == [], f"Unexpected Qt/Python exceptions on double-click: {captured_errors}"
    finally:
        qInstallMessageHandler(prev_msg_handler)
        sys.excepthook = orig_excepthook
        panel.close()
        qapp.processEvents()


def test_napari_two_way_shapes_and_points_sync_e2e(qapp, tmp_path: Path) -> None:
    """Verify two-way Napari Shapes & Points property sync with Legend, ColorService, and Active Legend."""
    markers = ("CD3", "CD8")
    sample_names = ["S1", "S2"]
    img_dir = _create_synthetic_ome_tiffs(tmp_path / "images", sample_names, markers=markers, shape=(120, 120))
    df_ann, _ = _build_grid_cells_and_masks(sample_names, grid_n=5, spacing_px=18.0, origin_px=16.0)
    anno_csv = tmp_path / "cells.csv"
    df_ann.to_csv(anno_csv, index=False)

    ctrl = ViewerController(show=False)
    try:
        QTest.qWait(260)
        qapp.processEvents()
        ctrl.control_widget.chk_canvas_legend.setChecked(True)
        _bind_directory_to_controller(ctrl, img_dir, markers)
        ctrl.multi_sample_svc.add_samples_to_canvas(sample_names)
        _pump_until(
            qapp,
            lambda: len(ctrl._active_workers) == 0
            and set(sample_names).issubset(ctrl.state.multi_sample_images.keys()),
        )
        ctrl.annotation_svc.load_annotation_file(str(anno_csv), show_dialog=False)
        qapp.processEvents()

        # Points sync (Item 4) on centroid phenotype layers across S1 and S2
        tumor_layers = [
            lyr
            for lyr in ctrl.viewer.layers
            if lyr.__class__.__name__ == "Points"
            and isinstance(getattr(lyr, "metadata", None), dict)
            and lyr.metadata.get("layer_type") == "phenotype"
            and lyr.metadata.get("representation") == "centroid"
            and lyr.name.startswith("Tumor")
        ]
        assert len(tumor_layers) == 2
        s1_tumor, s2_tumor = tumor_layers[0], tumor_layers[1]
        assert np.allclose(s1_tumor.border_width, 0.05, atol=1e-4)
        assert float(np.max(s1_tumor.border_color[:, 3])) == pytest.approx(0.0, abs=1e-4)

        s1_tumor.selected_data = set()
        s1_tumor.current_size = 13.0
        qapp.processEvents()
        assert np.allclose(s1_tumor.size, 13.0)
        assert np.allclose(s2_tumor.size, 13.0)
        assert ctrl.state.centroid_point_size == 13
        assert ctrl.legend_widget.spin_centroid_size.value() == pytest.approx(13.0)

        s1_tumor.current_face_color = "#22CC99"
        qapp.processEvents()
        expected_rgb = np.array(mcolors.to_rgb("#22CC99"))
        assert np.allclose(s1_tumor.face_color[:, :3], expected_rgb, atol=0.03)
        assert np.allclose(s2_tumor.face_color[:, :3], expected_rgb, atol=0.03)
        tumor_row = next(r for r in ctrl.legend_widget.ref_ct_rows if r.name == "Tumor")
        assert tumor_row.hex_color.lower() == "#22cc99"
        assert ctrl.color_svc.get_celltype_color("Tumor").lower() == "#22cc99"
        assert ctrl.state.celltype_colors["Tumor"].lower() == "#22cc99"
        active_entries = _extract_canvas_legend_entries(ctrl.control_widget.canvas_legend)
        assert active_entries.get("Tumor") == "#22cc99"

        s1_tumor.current_border_color = "#FFFF00"
        qapp.processEvents()
        yellow_rgb = np.array(mcolors.to_rgb("#FFFF00"))
        assert np.allclose(s1_tumor.border_color[:, :3], yellow_rgb, atol=0.03)
        assert np.all(s1_tumor.border_color[:, 3] > 0.5)
        assert np.allclose(s2_tumor.border_color[:, :3], yellow_rgb, atol=0.03)
        assert np.all(np.asarray(s1_tumor.border_width) > 0.0)

        # Verify zero border_width bumps automatically > 0 when visible border color is set
        zero_pts = ctrl.viewer.add_points(
            np.array([[10.0, 10.0], [20.0, 20.0]]),
            name="ZeroBorderTest",
            size=6.0,
            border_width=0.0,
            border_width_is_relative=True,
            border_color="transparent",
        )
        zero_pts.selected_data = set()
        zero_pts.current_border_color = "#FF00FF"
        qapp.processEvents()
        assert np.all(np.asarray(zero_pts.border_width) > 0.0)
        assert np.all(zero_pts.border_color[:, 3] > 0.5)
        ctrl.viewer.layers.remove(zero_pts)

        s1_tumor.current_symbol = "diamond"
        qapp.processEvents()
        assert {str(sym).lower() for sym in s1_tumor.symbol} == {"diamond"}
        assert {str(sym).lower() for sym in s2_tumor.symbol} == {"diamond"}

        # Calibrated centroid size sync from Napari back to Legend spinbox
        ctrl.control_widget.spin_scale.setValue(0.5)
        qapp.processEvents()
        s1_tumor.current_size = 14.0
        qapp.processEvents()
        assert ctrl.legend_widget.spin_centroid_size.value() == pytest.approx(7.0)
        assert ctrl.legend_widget.get_centroid_size_px() == pytest.approx(14.0)
        ctrl.control_widget.reset_scale_to_px()
        qapp.processEvents()

        # Shapes sync (Item 3) on Voronoi polygons and Delaunay lines
        ctrl.analyzer_panel.switch_tab(2)
        iw = ctrl.analyzer_panel.interactions_widget
        iw.spin_permutations.setValue(25)
        iw.run_analysis(sync=True)
        iw.combo_overlay_kind.setCurrentText("Voronoi + Delaunay Dual Overlay")
        iw.highlight_edges_on_canvas()
        qapp.processEvents()

        int_layers = [
            lyr
            for lyr in ctrl.viewer.layers
            if isinstance(getattr(lyr, "metadata", None), dict)
            and lyr.metadata.get("analyzer_tab") == "interactions"
            and lyr.__class__.__name__ == "Shapes"
        ]
        vor_lyr = next(lyr for lyr in int_layers if "Voronoi" in lyr.name)
        del_lyr = next(lyr for lyr in int_layers if "Delaunay" in lyr.name)
        vor_lyr.selected_data = set()
        del_lyr.selected_data = set()

        del_lyr.current_edge_width = 3.5
        qapp.processEvents()
        assert np.allclose(del_lyr.edge_width, 3.5)

        del_lyr.current_edge_color = "#FF00AA"
        qapp.processEvents()
        pink_rgb = np.array(mcolors.to_rgb("#FF00AA"))
        assert np.allclose(del_lyr.edge_color[:, :3], pink_rgb, atol=0.03)
        assert del_lyr.metadata.get("legend_color") == "#ff00aa"
        del_row = next(
            r for r in ctrl.legend_widget.spatial_overlay_rows if r.name == "Delaunay Triangulation"
        )
        assert del_row.hex_color.lower() == "#ff00aa"
        active_entries = _extract_canvas_legend_entries(ctrl.control_widget.canvas_legend)
        assert active_entries.get("Delaunay Triangulation") == "#ff00aa"

        vor_lyr.current_edge_width = 2.0
        qapp.processEvents()
        assert np.allclose(vor_lyr.edge_width, 2.0)

        vor_lyr.current_face_color = "#00DD88"
        qapp.processEvents()
        mint_rgb = np.array(mcolors.to_rgb("#00DD88"))
        assert np.allclose(vor_lyr.face_color[:, :3], mint_rgb, atol=0.03)
        assert np.all(vor_lyr.face_color[:, 3] >= 0.2)
        assert float(np.mean(vor_lyr.face_color[:, 3])) < 0.95
        assert vor_lyr.metadata.get("legend_color") == "#00dd88"
        vor_row = next(
            r for r in ctrl.legend_widget.spatial_overlay_rows if r.name == "Voronoi Cells"
        )
        assert vor_row.hex_color.lower() == "#00dd88"
        active_entries = _extract_canvas_legend_entries(ctrl.control_widget.canvas_legend)
        assert active_entries.get("Voronoi Cells") == "#00dd88"

        vor_lyr.current_edge_color = "#FFFFFF"
        qapp.processEvents()
        assert np.allclose(vor_lyr.edge_color[:, :3], np.array([1.0, 1.0, 1.0]), atol=0.03)
        active_entries = _extract_canvas_legend_entries(ctrl.control_widget.canvas_legend)
        assert active_entries.get("Voronoi Cells") == "#00dd88"
    finally:
        _close_controller(qapp, ctrl)


@pytest.mark.slow_regression
def test_analyzer_mask_voronoi_centroid_hierarchy_and_shell_recolor_e2e(
    qapp, tmp_path: Path
) -> None:
    """Verify Mask -> Voronoi -> Centroid hierarchy across all 4 Analyzer tabs and Active Legend sync."""
    markers = ("CD3", "CD8")
    sample_names = ["S1", "S2"]
    img_dir = _create_synthetic_ome_tiffs(tmp_path / "images", sample_names, markers=markers, shape=(120, 120))
    df_ann, masks_by_sample = _build_grid_cells_and_masks(
        sample_names, grid_n=5, spacing_px=18.0, origin_px=18.0, shape=(120, 120), disk_radius=4.0
    )
    for sname, mask_2d in masks_by_sample.items():
        s_dir = img_dir / "iris_masks" / sname
        s_dir.mkdir(parents=True, exist_ok=True)
        tifffile.imwrite(s_dir / f"{sname}_mask.tiff", mask_2d)

    anno_csv = tmp_path / "cells.csv"
    df_ann.to_csv(anno_csv, index=False)

    ctrl = ViewerController(show=False)
    try:
        QTest.qWait(260)
        qapp.processEvents()
        ctrl.control_widget.chk_canvas_legend.setChecked(True)
        _bind_directory_to_controller(ctrl, img_dir, markers)
        ctrl.multi_sample_svc.add_samples_to_canvas(sample_names)
        _pump_until(
            qapp,
            lambda: len(ctrl._active_workers) == 0
            and set(sample_names).issubset(ctrl.state.multi_sample_images.keys()),
        )
        ctrl.annotation_svc.load_annotation_file(str(anno_csv), show_dialog=False)
        qapp.processEvents()

        assert set(ctrl.state.masks_map.keys()) == {"S1", "S2"}
        panel = ctrl.analyzer_panel

        def _tab_layers(tab_key: str) -> List[Any]:
            return [
                lyr
                for lyr in ctrl.viewer.layers
                if isinstance(getattr(lyr, "metadata", None), dict)
                and lyr.metadata.get("analyzer_tab") == tab_key
            ]

        # 1. With Nuclear Mask loaded: default geometry auto-selects Mask overlays on all 4 tabs
        panel.switch_tab(0)
        dw = panel.density_widget
        dw_geom_items = [
            dw.combo_render_geometry.itemText(i)
            for i in range(dw.combo_render_geometry.count())
        ]
        assert dw_geom_items == list(DENSITY_GEOMETRY_CHOICES)
        assert list(DENSITY_GEOMETRY_CHOICES) == [GEOMETRY_MASK, GEOMETRY_VORONOI]
        assert GEOMETRY_CENTROID not in dw_geom_items
        assert GEOMETRY_AUTO not in dw_geom_items
        assert dw.combo_render_geometry.currentText() == GEOMETRY_MASK
        dw.compute_density()
        dens_mask_layers = dw.show_overlay_on_canvas()
        assert len(dens_mask_layers) == 2
        assert all(lyr.__class__.__name__ == "Image" for lyr in dens_mask_layers)
        assert all(lyr.metadata.get("geometry") == GEOMETRY_MASK for lyr in dens_mask_layers)
        assert np.allclose(dens_mask_layers[0].colormap.colors[0], [0.0, 0.0, 0.0, 0.0])

        panel.switch_tab(1)
        pw = panel.proportion_widget
        assert [
            pw.combo_render_geometry.itemText(i)
            for i in range(pw.combo_render_geometry.count())
        ] == list(RENDER_GEOMETRY_CHOICES)
        assert pw.combo_render_geometry.currentText() == GEOMETRY_MASK
        pw.compute_proportions()
        prop_mask_layers = pw.show_overlay_on_canvas()
        assert len(prop_mask_layers) == 2
        assert all(lyr.__class__.__name__ == "Image" for lyr in prop_mask_layers)
        assert all(lyr.metadata.get("geometry") == GEOMETRY_MASK for lyr in prop_mask_layers)

        panel.switch_tab(2)
        iw = panel.interactions_widget
        iw.spin_permutations.setValue(25)
        iw.run_analysis(sync=True)
        iw.combo_overlay_kind.setCurrentText("1-, 2-, and 3-Layer Neighbor Shells")
        iw.combo_source_type.setCurrentText("Tumor")
        iw.combo_shell_layers.setCurrentText(next(iter(SHELL_LAYER_DEPTH_CHOICES.keys())))
        assert len(SHELL_GEOMETRY_CHOICES) == 3
        assert iw.combo_shell_geometry.currentText() == SHELL_GEOMETRY_CHOICES[0]
        iw.highlight_edges_on_canvas()
        qapp.processEvents()

        shell_mask_layers = [
            lyr for lyr in _tab_layers("interactions") if lyr.metadata.get("shell_layer") is not None
        ]
        assert len(shell_mask_layers) >= 4
        assert all(lyr.__class__.__name__ == "Image" for lyr in shell_mask_layers)
        assert all(lyr.metadata.get("geometry") == GEOMETRY_MASK for lyr in shell_mask_layers)

        # Item 7 (Mask mode): recolor Anchor and Layer 1 via Legend and check Active Legend
        anchor_row = next(
            r for r in ctrl.legend_widget.spatial_overlay_rows if r.name == "Anchor (Layer 0)"
        )
        layer1_row = next(
            r for r in ctrl.legend_widget.spatial_overlay_rows if r.name == "Layer 1 (1-Hop)"
        )
        anchor_row.update_swatch_display("#33FF66")
        anchor_row.colorChanged.emit("Anchor (Layer 0)", "#33FF66")
        layer1_row.update_swatch_display("#33AAFF")
        layer1_row.colorChanged.emit("Layer 1 (1-Hop)", "#33AAFF")
        qapp.processEvents()

        anchor_imgs = [lyr for lyr in shell_mask_layers if lyr.metadata.get("shell_layer") == 0]
        layer1_imgs = [lyr for lyr in shell_mask_layers if lyr.metadata.get("shell_layer") == 1]
        assert anchor_imgs and layer1_imgs
        for lyr in anchor_imgs:
            assert np.allclose(lyr.colormap.colors[1, :3], mcolors.to_rgb("#33FF66"), atol=0.03)
        for lyr in layer1_imgs:
            assert np.allclose(lyr.colormap.colors[1, :3], mcolors.to_rgb("#33AAFF"), atol=0.03)
        active_entries = _extract_canvas_legend_entries(ctrl.control_widget.canvas_legend)
        assert active_entries.get("Anchor (Layer 0)") == "#33ff66"
        assert active_entries.get("Layer 1 (1-Hop)") == "#33aaff"
        iw.clear_canvas_overlays()

        # Item 5 & Item 8: Neighborhoods default Mask mode -> CN Labels + live Active Legend sync
        panel.switch_tab(3)
        nw = panel.neighborhoods_widget
        assert nw.combo_render_geometry.currentText() == GEOMETRY_MASK
        nw.set_method(METHOD_MOVING_WINDOW)
        nw.spin_mw_niches.setValue(3)
        nw.combo_overlay_mode.setCurrentText(OVERLAY_DISCRETE)
        nw.extract_neighborhoods(sync=True)
        qapp.processEvents()

        cn_lbl_layers = [
            lyr
            for lyr in ctrl.viewer.layers
            if isinstance(getattr(lyr, "metadata", None), dict)
            and lyr.metadata.get("iris_neighborhood_overlay")
        ]
        assert len(cn_lbl_layers) == 2
        assert all(lyr.__class__.__name__ == "Labels" for lyr in cn_lbl_layers)

        active_entries = _extract_canvas_legend_entries(ctrl.control_widget.canvas_legend)
        for cid in sorted(nw.niche_metadata.keys()):
            cname = nw.niche_metadata[cid]["name"]
            chex = nw.niche_metadata[cid]["color"].lower()
            assert cname in active_entries
            assert active_entries[cname] == chex
            assert active_entries[cname] != "#000000"

        nw.set_cn_name(0, "Tumor_Core")
        qapp.processEvents()
        active_entries = _extract_canvas_legend_entries(ctrl.control_widget.canvas_legend)
        assert "Tumor_Core" in active_entries
        assert "CN 0" not in active_entries

        nw.set_cn_color(1, "#00E5FF")
        qapp.processEvents()
        active_entries = _extract_canvas_legend_entries(ctrl.control_widget.canvas_legend)
        cn1_name = nw.niche_metadata[1]["name"]
        assert active_entries.get(cn1_name) == "#00e5ff"

        cn1_row = next(r for r in ctrl.legend_widget.cn_rows if r.name == cn1_name)
        cn1_row.update_swatch_display("#FF44AA")
        cn1_row.colorChanged.emit(cn1_name, "#FF44AA")
        qapp.processEvents()
        active_entries = _extract_canvas_legend_entries(ctrl.control_widget.canvas_legend)
        assert active_entries.get(cn1_name) == "#ff44aa"

        cn1_row.checkbox.setChecked(False)
        qapp.processEvents()
        active_entries = _extract_canvas_legend_entries(ctrl.control_widget.canvas_legend)
        assert cn1_name not in active_entries
        assert "Tumor_Core" in active_entries

        cn1_row.checkbox.setChecked(True)
        qapp.processEvents()

        # Spatial-LDA continuous overlays render CanvasLegendColorbarCard gradient colorbars
        nw.set_method(METHOD_SPATIAL_LDA)
        nw.spin_lda_topics.setValue(3)
        nw.extract_neighborhoods(sync=True)
        qapp.processEvents()

        nw.combo_overlay_mode.setCurrentText(OVERLAY_TOPIC_PROB)
        qapp.processEvents()
        topic_cbars = _extract_canvas_legend_colorbars(ctrl.control_widget.canvas_legend)
        topic_keys = [k for k in topic_cbars if "Topic" in k]
        assert topic_keys
        assert all(len(topic_cbars[k]) >= 2 and topic_cbars[k][-1] != "#000000" for k in topic_keys)

        nw.combo_overlay_mode.setCurrentText(OVERLAY_ENTROPY)
        qapp.processEvents()
        ent_cbars = _extract_canvas_legend_colorbars(ctrl.control_widget.canvas_legend)
        ent_keys = [k for k in ent_cbars if "Entropy" in k]
        assert ent_keys
        assert all(len(ent_cbars[k]) >= 2 and ent_cbars[k][-1] != "#000000" for k in ent_keys)

        # Also validate render_scalar_values_on_mask helper directly produces transparent bin 0
        scalar_lyr = render_scalar_values_on_mask(
            ctrl.viewer,
            masks_by_sample["S1"],
            np.array([1, 2, 3], dtype=np.int64),
            np.array([0.1, 0.5, 0.9], dtype=np.float64),
            name="DirectScalarMaskCheck",
        )
        assert scalar_lyr is not None
        assert len(scalar_lyr.colormap.colors) == 256
        assert np.allclose(scalar_lyr.colormap.colors[0], [0.0, 0.0, 0.0, 0.0])
        ctrl.viewer.layers.remove(scalar_lyr)

        # 2. Remove nuclear masks -> Auto geometry falls back to Voronoi polygons on all 4 tabs
        ctrl.state.masks_map.clear()
        ctrl.state.current_mask = None
        ctrl.state.cytoplasm_mask = None
        ctrl.state.segmentation_results.clear()
        for lyr in list(ctrl.viewer.layers):
            meta = getattr(lyr, "metadata", None)
            if (
                lyr.__class__.__name__ == "Labels"
                or (isinstance(meta, dict) and meta.get("layer_type") == "segmentation")
            ):
                ctrl.viewer.layers.remove(lyr)
                for s_list in ctrl.state.sample_layers_map.values():
                    if lyr in s_list:
                        s_list.remove(lyr)
        qapp.processEvents()

        panel.switch_tab(0)
        assert dw.combo_render_geometry.currentText() == GEOMETRY_VORONOI
        dw.combo_render_geometry.setCurrentText(GEOMETRY_AUTO)
        assert dw.combo_render_geometry.currentText() == GEOMETRY_VORONOI
        dens_vor = dw.show_overlay_on_canvas()
        assert len(dens_vor) == 2
        assert all(lyr.__class__.__name__ == "Shapes" for lyr in dens_vor)
        assert all(lyr.metadata.get("geometry") == GEOMETRY_VORONOI for lyr in dens_vor)

        panel.switch_tab(1)
        assert pw.combo_render_geometry.currentText() == GEOMETRY_VORONOI
        pw.combo_render_geometry.setCurrentText(GEOMETRY_AUTO)
        assert pw.combo_render_geometry.currentText() == GEOMETRY_VORONOI
        prop_vor = pw.show_overlay_on_canvas()
        assert len(prop_vor) == 2
        assert all(lyr.__class__.__name__ == "Shapes" for lyr in prop_vor)
        assert all(lyr.metadata.get("geometry") == GEOMETRY_VORONOI for lyr in prop_vor)

        panel.switch_tab(2)
        assert iw.combo_shell_geometry.currentText() == SHELL_GEOMETRY_CHOICES[1]
        iw.combo_overlay_kind.setCurrentText("1-, 2-, and 3-Layer Neighbor Shells")
        iw.combo_shell_geometry.setCurrentText(GEOMETRY_AUTO)
        assert iw.combo_shell_geometry.currentText() == SHELL_GEOMETRY_CHOICES[1]
        iw.highlight_edges_on_canvas()
        qapp.processEvents()

        shell_vor_layers = [
            lyr for lyr in _tab_layers("interactions") if lyr.metadata.get("shell_layer") is not None
        ]
        assert len(shell_vor_layers) >= 4
        assert all(lyr.__class__.__name__ == "Shapes" for lyr in shell_vor_layers)
        assert all(lyr.metadata.get("geometry") == GEOMETRY_VORONOI for lyr in shell_vor_layers)
        assert all(lyr.metadata.get("shapes_style") == "filled_polygon" for lyr in shell_vor_layers)

        # Item 7 (Voronoi mode): recolor Anchor & Layer 1 -> retains filled alpha >= 0.2 (never 0.08)
        anchor_row = next(
            r for r in ctrl.legend_widget.spatial_overlay_rows if r.name == "Anchor (Layer 0)"
        )
        layer1_row = next(
            r for r in ctrl.legend_widget.spatial_overlay_rows if r.name == "Layer 1 (1-Hop)"
        )
        anchor_row.update_swatch_display("#22FF88")
        anchor_row.colorChanged.emit("Anchor (Layer 0)", "#22FF88")
        layer1_row.update_swatch_display("#4488FF")
        layer1_row.colorChanged.emit("Layer 1 (1-Hop)", "#4488FF")
        qapp.processEvents()

        anchor_vor = [lyr for lyr in shell_vor_layers if lyr.metadata.get("shell_layer") == 0]
        layer1_vor = [lyr for lyr in shell_vor_layers if lyr.metadata.get("shell_layer") == 1]
        for lyr in anchor_vor:
            assert np.allclose(lyr.face_color[:, :3], mcolors.to_rgb("#22FF88"), atol=0.03)
            assert np.all(lyr.face_color[:, 3] >= 0.2)
            assert not np.allclose(lyr.face_color[:, 3], 0.08, atol=0.02)
        for lyr in layer1_vor:
            assert np.allclose(lyr.face_color[:, :3], mcolors.to_rgb("#4488FF"), atol=0.03)
            assert np.all(lyr.face_color[:, 3] >= 0.2)
            assert not np.allclose(lyr.face_color[:, 3], 0.08, atol=0.02)
        active_entries = _extract_canvas_legend_entries(ctrl.control_widget.canvas_legend)
        assert active_entries.get("Anchor (Layer 0)") == "#22ff88"
        assert active_entries.get("Layer 1 (1-Hop)") == "#4488ff"

        panel.switch_tab(3)
        nw.set_method(METHOD_MOVING_WINDOW)
        nw.combo_overlay_mode.setCurrentText(OVERLAY_DISCRETE)
        assert nw.combo_render_geometry.currentText() == GEOMETRY_VORONOI
        nw.combo_render_geometry.setCurrentText(GEOMETRY_AUTO)
        assert nw.combo_render_geometry.currentText() == GEOMETRY_VORONOI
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

        # 3. Legacy Centroid on Density maps to Voronoi (Shapes); Proportions/Interactions/Neighborhoods render Points
        panel.switch_tab(0)
        dw.combo_render_geometry.setCurrentText(GEOMETRY_CENTROID)
        assert dw.combo_render_geometry.currentText() == GEOMETRY_VORONOI
        dens_vor = dw.show_overlay_on_canvas()
        assert len(dens_vor) == 2
        assert all(lyr.__class__.__name__ == "Shapes" for lyr in dens_vor)

        panel.switch_tab(1)
        pw.combo_render_geometry.setCurrentText(GEOMETRY_CENTROID)
        prop_pts = pw.show_overlay_on_canvas()
        assert len(prop_pts) == 2
        assert all(lyr.__class__.__name__ == "Points" for lyr in prop_pts)

        panel.switch_tab(2)
        assert SHELL_GEOMETRY_CHOICES[2] == "Centroids + Hop Lines"
        iw.combo_shell_geometry.setCurrentText(SHELL_GEOMETRY_CHOICES[2])
        iw.highlight_edges_on_canvas()
        qapp.processEvents()
        shell_pts = [
            lyr for lyr in _tab_layers("interactions") if lyr.metadata.get("shell_layer") is not None
        ]
        assert len(shell_pts) >= 4
        assert all(lyr.__class__.__name__ == "Points" for lyr in shell_pts)

        panel.switch_tab(3)
        nw.combo_render_geometry.setCurrentText(GEOMETRY_CENTROID)
        cn_pts = nw.render_canvas_overlay()
        qapp.processEvents()
        assert len(cn_pts) == 2
        assert all(lyr.__class__.__name__ == "Points" for lyr in cn_pts)
    finally:
        _close_controller(qapp, ctrl)


@pytest.mark.slow_regression
def test_outer_segmentation_contour_layer_e2e(qapp, tmp_path: Path) -> None:
    """Verify independent 1 px outer contour ring, custom color/width, Filled/Outline independence, and removal."""
    markers = ("CD3", "CD8")
    img_dir = _create_synthetic_ome_tiffs(tmp_path / "images", ["S1"], markers=markers, shape=(80, 80))
    _, masks = _build_grid_cells_and_masks(["S1"], grid_n=3, spacing_px=20.0, origin_px=20.0, shape=(80, 80), disk_radius=5.0)
    mask_2d = masks["S1"]
    mask_path = tmp_path / "S1_mask.tiff"
    tifffile.imwrite(mask_path, mask_2d)

    ctrl = ViewerController(show=False)
    try:
        QTest.qWait(260)
        qapp.processEvents()
        ctrl.control_widget.chk_canvas_legend.setChecked(True)
        _bind_directory_to_controller(ctrl, img_dir, markers)
        ctrl.image_svc.on_sample_selected("S1")
        _pump_until(
            qapp,
            lambda: len(ctrl._active_workers) == 0
            and "S1" in ctrl.state.sample_layers_map
            and len(ctrl.state.sample_layers_map["S1"]) >= 2,
        )
        ctrl.image_svc.on_load_existing_mask(str(mask_path))
        qapp.processEvents()

        seg_lyr = next(
            lyr
            for lyr in ctrl.viewer.layers
            if lyr.__class__.__name__ == "Labels" and lyr.name == "Nuclear Segmentation"
        )
        assert seg_lyr.contour == 0
        assert ctrl.legend_widget.chk_outer_contour.isChecked() is False
        assert not any(lyr.name.startswith("Cell Outer Contour") for lyr in ctrl.viewer.layers)

        # Enable 1 px outer segmentation contour
        ctrl.legend_widget.chk_outer_contour.setChecked(True)
        qapp.processEvents()
        assert ctrl.state.outer_contour_enabled is True

        contour_lyr = next(
            (lyr for lyr in ctrl.viewer.layers if lyr.name == "Cell Outer Contour"),
            None,
        )
        assert contour_lyr is not None
        assert contour_lyr.metadata.get("layer_type") == "outer_mask_contour"

        outer_arr = np.asarray(contour_lyr.data) > 0
        expected_1px = find_boundaries(mask_2d, connectivity=1, mode="outer")
        assert np.any(outer_arr)
        assert not np.any(outer_arr & (mask_2d > 0))
        assert np.array_equal(outer_arr, expected_1px)

        active_entries = _extract_canvas_legend_entries(ctrl.control_widget.canvas_legend)
        assert "Cell Outer Contour" not in active_entries

        # Custom hex color + width=2 update
        ctrl.legend_widget.set_outer_contour_state(True, "#00FFCC", 2, emit=True)
        qapp.processEvents()
        assert ctrl.state.outer_contour_color == "#00ffcc"
        assert ctrl.state.outer_contour_width == 2

        contour_lyr_w2 = next(lyr for lyr in ctrl.viewer.layers if lyr.name == "Cell Outer Contour")
        assert np.allclose(contour_lyr_w2.colormap.colors[1, :3], mcolors.to_rgb("#00FFCC"), atol=0.02)
        outer_w2 = np.asarray(contour_lyr_w2.data) > 0
        assert int(np.sum(outer_w2)) > int(np.sum(expected_1px))
        assert np.all(outer_w2[expected_1px])

        # Filled (contour=0) / Outline (contour=2) on Nuclear Segmentation remain untouched
        ctrl.legend_widget.set_mask_render_mode("outline")
        qapp.processEvents()
        assert seg_lyr.contour == 2
        assert any(lyr.name == "Cell Outer Contour" for lyr in ctrl.viewer.layers)

        ctrl.legend_widget.set_mask_render_mode("filled")
        qapp.processEvents()
        assert seg_lyr.contour == 0
        assert any(lyr.name == "Cell Outer Contour" for lyr in ctrl.viewer.layers)

        # Disable removes contour layer cleanly while keeping Nuclear Segmentation
        ctrl.legend_widget.chk_outer_contour.setChecked(False)
        qapp.processEvents()
        assert ctrl.state.outer_contour_enabled is False
        assert not any(lyr.name.startswith("Cell Outer Contour") for lyr in ctrl.viewer.layers)
        assert seg_lyr in ctrl.viewer.layers
    finally:
        _close_controller(qapp, ctrl)


@pytest.mark.slow_regression
def test_logging_verbosity_file_and_headless_cli_inspect_info(
    repo_root: Path, tmp_path: Path
) -> None:
    """Test all 5 terminal verbosity levels, log file output, and headless iris info / inspect CLI."""
    prev_verb = get_log_verbosity()
    prev_file = get_log_file()
    try:
        assert VALID_VERBOSITY_LEVELS == ("detailed", "concise", "warn", "error", "silent")
        assert set_log_verbosity("quiet") == "warn"
        assert set_log_verbosity("normal") == "detailed"

        log_path = tmp_path / "logs" / "iris_session.log"
        set_log_file(log_path)
        assert get_log_file() == log_path
        assert log_path.parent.is_dir()

        long_msg = "Summary " + ("x" * 170)

        # Detailed
        set_log_verbosity("detailed")
        buf = io.StringIO()
        ret_str = log_info("IRIS-Viewer", "Test", "Running step 1", file=buf)
        assert ret_str == "[IRIS-Viewer] [Test] Running step 1"
        log_info("IRIS-Viewer", "Test", long_msg, file=buf)
        log_warn("IRIS-Viewer", "Test", "Warning notice", file=buf)
        log_error("IRIS-Viewer", "Test", "Error notice", file=buf)
        out = buf.getvalue()
        assert "Running step 1" in out
        assert long_msg in out
        assert "Warning notice" in out
        assert "Error notice" in out

        # Concise: filters chatter, keeps Stage complete / WARN / ERROR, truncates > 140 chars
        set_log_verbosity("concise")
        buf = io.StringIO()
        log_info("IRIS-Viewer", "Test", "Running noisy step", file=buf)
        log_info("IRIS-Viewer", "Test", "Stage 1 complete.", file=buf)
        log_info("IRIS-Viewer", "Test", long_msg, file=buf)
        iris_log("IRIS-Viewer", "Test", "debug details", level="DEBUG", file=buf)
        log_warn("IRIS-Viewer", "Test", "Keep warning", file=buf)
        log_error("IRIS-Viewer", "Test", "Keep error", file=buf)
        lines = [ln for ln in buf.getvalue().splitlines() if ln.strip()]
        assert all("Running noisy step" not in ln for ln in lines)
        assert all("debug details" not in ln for ln in lines)
        assert any("Stage 1 complete." in ln for ln in lines)
        assert any("Keep warning" in ln for ln in lines)
        assert any("Keep error" in ln for ln in lines)
        trunc_line = next(ln for ln in lines if "Summary " in ln)
        assert len(trunc_line) == 140 and trunc_line.endswith("...")

        # Warn
        set_log_verbosity("warn")
        buf = io.StringIO()
        log_info("IRIS-Viewer", "Test", "Hidden info", file=buf)
        log_warn("IRIS-Viewer", "Test", "Visible warn", file=buf)
        log_error("IRIS-Viewer", "Test", "Visible err", file=buf)
        assert "Hidden info" not in buf.getvalue()
        assert "Visible warn" in buf.getvalue()
        assert "Visible err" in buf.getvalue()

        # Error
        set_log_verbosity("error")
        buf = io.StringIO()
        log_info("IRIS-Viewer", "Test", "Hidden info", file=buf)
        log_warn("IRIS-Viewer", "Test", "Hidden warn", file=buf)
        log_error("IRIS-Viewer", "Test", "Only error", file=buf)
        assert "Hidden info" not in buf.getvalue()
        assert "Hidden warn" not in buf.getvalue()
        assert "Only error" in buf.getvalue()

        # Silent: skips both stream and file
        set_log_verbosity("silent")
        before_bytes = log_path.read_text(encoding="utf-8")
        buf = io.StringIO()
        returned_silent = log_error("IRIS-Viewer", "Test", "Silent error", file=buf)
        assert returned_silent == "[IRIS-Viewer] [Test] [ERROR] Silent error"
        assert buf.getvalue() == ""
        assert log_path.read_text(encoding="utf-8") == before_bytes
        assert "Visible warn" in before_bytes
    finally:
        set_log_verbosity(prev_verb)
        set_log_file(prev_file)

    # Headless CLI tests in isolated subprocess with napari and qtpy blocked
    import importlib.util

    df_cells, masks = _build_grid_cells_and_masks(["S1"], grid_n=3, spacing_px=16.0, shape=(80, 80))
    csv_path = tmp_path / "cells.csv"
    tsv_path = tmp_path / "cells.tsv"
    xlsx_path = tmp_path / "cells.xlsx"
    df_cells.to_csv(csv_path, index=False)
    df_cells.to_csv(tsv_path, sep="\t", index=False)
    df_cells.to_excel(xlsx_path, index=False)

    has_parquet = (
        importlib.util.find_spec("pyarrow") is not None
        or importlib.util.find_spec("fastparquet") is not None
    )
    parquet_check = ""
    if has_parquet:
        parquet_path = tmp_path / "cells.parquet"
        df_cells.to_parquet(parquet_path, index=False)
        parquet_check = f"assert main(['inspect', {str(parquet_path)!r}]) == 0; "

    img_dir = _create_synthetic_ome_tiffs(tmp_path / "images", ["S1"], markers=("CD3", "CD8"), shape=(80, 80))
    tifffile.imwrite(img_dir / "S1_mask.tiff", masks["S1"])
    tiff_path = img_dir / "S1.ome.tif"

    probe_code = (
        "import sys; "
        "sys.modules['napari'] = None; "
        "sys.modules['qtpy'] = None; "
        "sys.modules['PyQt5'] = None; "
        "sys.modules['PyQt6'] = None; "
        "from iris_viewer.main import main; "
        "assert main(['info']) == 0; "
        "assert main(['--info']) == 0; "
        f"assert main(['inspect', {str(csv_path)!r}]) == 0; "
        f"assert main(['inspect', {str(tsv_path)!r}]) == 0; "
        f"assert main(['inspect', {str(xlsx_path)!r}]) == 0; "
        f"{parquet_check}"
        f"assert main(['inspect', {str(img_dir)!r}]) == 0; "
        f"assert main(['inspect', {str(tiff_path)!r}]) == 0; "
        f"assert main(['inspect', {str(tmp_path / 'missing.csv')!r}]) == 1; "
        "print('HEADLESS_CLI_OK')"
    )
    env = os.environ.copy()
    env["PYTHONPATH"] = str(repo_root / "src") + os.pathsep + env.get("PYTHONPATH", "")
    proc = subprocess.run(
        [sys.executable, "-c", probe_code],
        cwd=str(repo_root),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Subprocess failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert "HEADLESS_CLI_OK" in proc.stdout
    assert "Runtime Info" in proc.stdout
    assert "companion_mask=yes" in proc.stdout


@pytest.mark.slow_regression
def test_cli_apply_launch_options_e2e(qapp, tmp_path: Path) -> None:
    """Verify apply_cli_launch_options wires verbosity, scale, device, image-dir, mask-dir, annotation, and samples."""
    markers = ("CD3", "CD8")
    sample_names = ["S1", "S2"]
    img_dir = _create_synthetic_ome_tiffs(tmp_path / "images", sample_names, markers=markers, shape=(80, 80))
    df_ann, masks = _build_grid_cells_and_masks(sample_names, grid_n=3, spacing_px=16.0, shape=(80, 80))

    mask_dir = tmp_path / "masks"
    for sname, m_arr in masks.items():
        s_dir = mask_dir / sname
        s_dir.mkdir(parents=True, exist_ok=True)
        tifffile.imwrite(s_dir / f"{sname}_mask.tiff", m_arr)

    anno_csv = tmp_path / "cells.csv"
    df_ann.to_csv(anno_csv, index=False)

    prev_verb = get_log_verbosity()
    prev_dev = os.environ.get("IRIS_COMPUTE_DEVICE")
    ctrl = ViewerController(show=False)
    try:
        QTest.qWait(260)
        qapp.processEvents()
        parser = build_cli_parser()
        args = parser.parse_args(
            _normalize_cli_argv(
                [
                    "--verbosity",
                    "concise",
                    "--scale",
                    "0.5",
                    "--device",
                    "cpu",
                    "--image-dir",
                    str(img_dir),
                    "--mask-dir",
                    str(mask_dir),
                    "--annotation",
                    str(anno_csv),
                    "--sample",
                    "S1,S2",
                ]
            )
        )
        apply_cli_launch_options(ctrl, args)
        _pump_until(
            qapp,
            lambda: len(ctrl._active_workers) == 0
            and set(sample_names).issubset(ctrl.state.multi_sample_images.keys()),
        )
        qapp.processEvents()

        assert get_log_verbosity() == "concise"
        assert ctrl.state.scale_calibrated is True
        assert ctrl.state.scale_factor == pytest.approx(0.5)
        assert ctrl.control_widget.spin_scale.value() == pytest.approx(0.5)
        assert ctrl.state.compute_device == "cpu"
        assert ctrl.state.image_dir == img_dir
        assert set(ctrl.state.saved_mask_index.keys()) == {"S1", "S2"}
        assert set(ctrl.state.masks_map.keys()) == {"S1", "S2"}
        assert ctrl.state.master_df is not None
        assert len(ctrl.state.master_df) == len(df_ann)
        assert set(ctrl.state.active_canvas_samples) == {"S1", "S2"}
    finally:
        set_log_verbosity(prev_verb)
        if prev_dev is None:
            os.environ.pop("IRIS_COMPUTE_DEVICE", None)
        else:
            os.environ["IRIS_COMPUTE_DEVICE"] = prev_dev
        _close_controller(qapp, ctrl)


@pytest.mark.slow_regression
def test_scale_calibration_px_um_and_reset_roundtrip_e2e(qapp) -> None:
    """Verify 1.0 um/px editingFinished/activate_um_calibration, 0.5 um/px rescaling, and Reset to px across all widgets."""
    df_cells, _ = _build_grid_cells_and_masks(["S1"], grid_n=4, spacing_px=16.0, shape=(80, 80))

    ctrl = ViewerController(show=False)
    gallery = None
    studio = None
    try:
        QTest.qWait(260)
        qapp.processEvents()

        ctrl.state.markers = ["CD3", "CD8"]
        ctrl.state.master_df = df_cells
        ctrl.phenotyper_panel.set_data(df_cells, markers=["CD3", "CD8"])

        gallery = SpatialPatchGalleryWidget(host_panel=ctrl.phenotyper_panel, ctx=ctrl._ctx)
        ctrl.phenotyper_panel.patch_gallery = gallery
        studio = ctrl.phenotyper_panel._ensure_ensemble_studio_dialog(refresh=False)

        if "Cellpose" not in ctrl.segmentation_panel.pipeline_builder.available_methods:
            ctrl.segmentation_panel.update_available_methods(
                ["Cellpose", "StarDist", "InstanSeg"]
            )
        group_widget = ctrl.segmentation_panel.pipeline_builder.tab_widget.widget(0)
        step_widget = group_widget.step_widgets[0]
        step_widget.combo_method.setCurrentText("Cellpose")
        qapp.processEvents()

        # Baseline uncalibrated px mode
        assert ctrl.control_widget.is_scale_calibrated() is False
        assert not hasattr(ctrl.control_widget, "lbl_scale_unit_mode")
        assert not hasattr(ctrl.control_widget, "lbl_scale_status_badge")
        assert ctrl.control_widget.custom_scale_bar._unit == "px"
        assert ctrl.comparison_widget.lbl_grid_gap.text() == "Grid gap (px):"
        assert ctrl.comparison_widget.get_grid_gap() == 10
        assert ctrl.legend_widget.lbl_centroid_size.text() == "Centroid Size (px):"
        assert ctrl.legend_widget.get_centroid_size_px() == pytest.approx(6.0)
        assert step_widget.lbl_cp_min_size.text() == "Min Size (px\u00b2):"
        assert step_widget.spin_cp_min_size.value() == pytest.approx(15.0)
        assert step_widget.get_step_config(["CD3", "CD8"]).params["min_size"] == 15
        assert ctrl.phenotyper_panel.spin_cs_crop_size.suffix() == " px"
        assert ctrl.phenotyper_panel._get_cs_crop_size_px() == 128
        assert gallery.spin_radius.suffix() == " px"
        assert gallery._get_crop_radius_px() == 40
        assert studio.spin_patch_radius.suffix() == " px"
        assert studio._get_patch_radius_px() == 45
        assert studio.canvas_grid_ctrl.radius == 45

        # Activate 1.0 um/px via editingFinished
        ctrl.control_widget.spin_scale.editingFinished.emit()
        qapp.processEvents()
        assert ctrl.control_widget.is_scale_calibrated() is True
        assert ctrl.control_widget.custom_scale_bar._unit == "\u00b5m"
        assert ctrl.control_widget.btn_reset_scale_px.isEnabled() is True
        assert ctrl.comparison_widget.lbl_grid_gap.text() == "Grid gap (\u00b5m):"
        assert ctrl.comparison_widget.get_grid_gap() == 10
        assert ctrl.legend_widget.lbl_centroid_size.text() == "Centroid Size (\u00b5m):"
        assert ctrl.legend_widget.get_centroid_size_px() == pytest.approx(6.0)
        assert step_widget.lbl_cp_min_size.text() == "Min Size (\u00b5m\u00b2):"
        assert step_widget.get_step_config(["CD3", "CD8"]).params["min_size"] == 15
        assert ctrl.phenotyper_panel.spin_cs_crop_size.suffix() == " \u00b5m"
        assert gallery.spin_radius.suffix() == " \u00b5m"
        assert studio.spin_patch_radius.suffix() == " \u00b5m"

        # Reset and verify direct activate_um_calibration() at 1.0 um/px
        ctrl.control_widget.reset_scale_to_px()
        qapp.processEvents()
        assert ctrl.control_widget.is_scale_calibrated() is False
        ctrl.control_widget.activate_um_calibration()
        qapp.processEvents()
        assert ctrl.control_widget.is_scale_calibrated() is True
        assert ctrl.control_widget.custom_scale_bar._unit == "\u00b5m"

        # Rescale to 0.5 um/px via ViewerController
        ctrl.control_widget.spin_scale.setValue(0.5)
        qapp.processEvents()
        assert ctrl.state.scale_calibrated is True
        assert ctrl.state.scale_factor == pytest.approx(0.5)

        assert ctrl.comparison_widget.lbl_grid_gap.text() == "Grid gap (\u00b5m):"
        assert ctrl.comparison_widget.spin_gap.value() == pytest.approx(5.0)
        assert ctrl.comparison_widget.get_grid_gap() == 10

        assert ctrl.legend_widget.lbl_centroid_size.text() == "Centroid Size (\u00b5m):"
        assert ctrl.legend_widget.spin_centroid_size.value() == pytest.approx(3.0)
        assert ctrl.legend_widget.get_centroid_size_px() == pytest.approx(6.0)

        assert step_widget.lbl_cp_min_size.text() == "Min Size (\u00b5m\u00b2):"
        assert step_widget.spin_cp_min_size.value() == pytest.approx(15.0 * 0.25)
        cp_min_size = step_widget.get_step_config(["CD3", "CD8"]).params["min_size"]
        assert isinstance(cp_min_size, int) and cp_min_size == 15

        assert ctrl.phenotyper_panel.spin_cs_crop_size.suffix() == " \u00b5m"
        assert ctrl.phenotyper_panel.spin_cs_crop_size.value() == pytest.approx(64.0)
        assert ctrl.phenotyper_panel._get_cs_crop_size_px() == 128

        assert gallery.spin_radius.suffix() == " \u00b5m"
        assert gallery.spin_radius.value() == pytest.approx(20.0)
        assert gallery._get_crop_radius_px() == 40

        assert studio.spin_patch_radius.suffix() == " \u00b5m"
        assert studio.spin_patch_radius.value() == pytest.approx(22.5)
        assert studio._get_patch_radius_px() == 45
        assert studio.canvas_grid_ctrl.radius == 45

        # Editing in calibrated um converts cleanly to px
        ctrl.comparison_widget.spin_gap.setValue(7.5)
        assert ctrl.comparison_widget.get_grid_gap() == 15
        ctrl.comparison_widget.spin_gap.setValue(5.0)
        assert ctrl.comparison_widget.get_grid_gap() == 10

        ctrl.legend_widget.spin_centroid_size.setValue(11.0)
        qapp.processEvents()
        assert ctrl.legend_widget.get_centroid_size_px() == pytest.approx(22.0)
        ctrl.legend_widget.spin_centroid_size.setValue(3.0)
        qapp.processEvents()
        assert ctrl.legend_widget.get_centroid_size_px() == pytest.approx(6.0)

        # Clean Reset to px roundtrip (including focus safety on spin_scale)
        ctrl.control_widget.spin_scale.setFocus()
        ctrl.control_widget.reset_scale_to_px()
        qapp.processEvents()
        assert ctrl.control_widget.is_scale_calibrated() is False
        assert ctrl.control_widget.custom_scale_bar._unit == "px"
        assert ctrl.control_widget.spin_scale.value() == pytest.approx(1.0)

        assert ctrl.comparison_widget.lbl_grid_gap.text() == "Grid gap (px):"
        assert ctrl.comparison_widget.spin_gap.value() == pytest.approx(10.0)
        assert ctrl.comparison_widget.get_grid_gap() == 10

        assert ctrl.legend_widget.lbl_centroid_size.text() == "Centroid Size (px):"
        assert ctrl.legend_widget.spin_centroid_size.value() == pytest.approx(6.0)
        assert ctrl.legend_widget.get_centroid_size_px() == pytest.approx(6.0)

        assert step_widget.lbl_cp_min_size.text() == "Min Size (px\u00b2):"
        assert step_widget.spin_cp_min_size.value() == pytest.approx(15.0)
        assert step_widget.get_step_config(["CD3", "CD8"]).params["min_size"] == 15

        assert ctrl.phenotyper_panel.spin_cs_crop_size.suffix() == " px"
        assert ctrl.phenotyper_panel.spin_cs_crop_size.value() == pytest.approx(128.0)
        assert ctrl.phenotyper_panel._get_cs_crop_size_px() == 128

        assert gallery.spin_radius.suffix() == " px"
        assert gallery.spin_radius.value() == pytest.approx(40.0)
        assert gallery._get_crop_radius_px() == 40

        assert studio.spin_patch_radius.suffix() == " px"
        assert studio.spin_patch_radius.value() == pytest.approx(45.0)
        assert studio._get_patch_radius_px() == 45
        assert studio.canvas_grid_ctrl.radius == 45
    finally:
        if gallery is not None:
            gallery.close()
        _close_controller(qapp, ctrl)


@pytest.mark.slow_regression
def test_cli_info_segmentation_suite_and_tf_keras_headless(
    repo_root: Path, capsys
) -> None:
    """Verify iris info reports Segmentation Suite and tensorflow/keras headlessly."""
    info = collect_runtime_info()
    assert "tensorflow" in info["packages"]
    assert "keras" in info["packages"]
    assert set(info["segmentation_backends"].keys()) == {
        "cellpose",
        "instanseg",
        "stardist",
    }

    rc = main(["info"])
    assert rc == 0
    captured = capsys.readouterr()
    assert "- tensorflow:" in captured.out
    assert "- keras:" in captured.out
    assert "Segmentation Suite (Cellpose / InstanSeg / StarDist):" in captured.out
    assert "- Cellpose:" in captured.out
    assert "- InstanSeg:" in captured.out
    assert "- StarDist:" in captured.out

    probe_code = (
        "import sys; "
        "sys.modules['napari'] = None; "
        "sys.modules['qtpy'] = None; "
        "sys.modules['PyQt5'] = None; "
        "sys.modules['PyQt6'] = None; "
        "from iris_viewer.main import main; "
        "assert main(['info']) == 0; "
        "assert sys.modules['napari'] is None; "
        "assert sys.modules['qtpy'] is None; "
        "assert sys.modules['PyQt5'] is None; "
        "assert sys.modules['PyQt6'] is None; "
        "print('HEADLESS_INFO_SUITE_OK')"
    )
    env = os.environ.copy()
    env["PYTHONPATH"] = str(repo_root / "src") + os.pathsep + env.get("PYTHONPATH", "")
    proc = subprocess.run(
        [sys.executable, "-c", probe_code],
        cwd=str(repo_root),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert "HEADLESS_INFO_SUITE_OK" in proc.stdout
    assert "- tensorflow:" in proc.stdout
    assert "- keras:" in proc.stdout
    assert "Segmentation Suite (Cellpose / InstanSeg / StarDist):" in proc.stdout
    assert "- Cellpose:" in proc.stdout
    assert "- InstanSeg:" in proc.stdout
    assert "- StarDist:" in proc.stdout


def test_cli_setup_segmentation_check_only_and_invalid_models_headless(
    repo_root: Path, monkeypatch, capsys
) -> None:
    """Verify iris setup-segmentation parser, mocked execution, and headless subprocess CLI."""
    parser = build_setup_segmentation_parser()
    parsed = parser.parse_args(
        ["--check-only", "--models", "cellpose,instanseg,stardist", "--device", "cpu"]
    )
    assert parsed.check_only is True
    assert parsed.models == "cellpose,instanseg,stardist"
    assert parsed.device == "cpu"

    recorded_calls: List[Dict[str, Any]] = []

    def _fake_setup_models(**kwargs: Any) -> Dict[str, Dict[str, Any]]:
        recorded_calls.append(dict(kwargs))
        return {
            "cellpose": {
                "name": "Cellpose",
                "available": True,
                "version": "4.0.0",
                "default_model": "cpsam_v2",
                "weights_cached": True,
                "weights_path": "/tmp/cpsam_v2",
                "notes": [],
            },
            "instanseg": {
                "name": "InstanSeg",
                "available": True,
                "version": "0.1.0",
                "default_model": "fluorescence_nuclei_and_cells",
                "weights_cached": False,
                "weights_path": None,
                "notes": [],
            },
            "stardist": {
                "name": "StarDist",
                "available": False,
                "version": None,
                "default_model": "2D_versatile_fluo",
                "weights_cached": False,
                "weights_path": None,
                "install_hint": 'pip install "stardist>=0.9.1"',
                "notes": ["Missing package(s): stardist"],
            },
        }

    monkeypatch.setattr(
        "iris_viewer.engine.segmentation.setup_segmentation_models",
        _fake_setup_models,
    )

    rc_check = main(
        [
            "setup-segmentation",
            "--check-only",
            "--download-weights",
            "--models",
            "cellpose,instanseg,stardist",
        ]
    )
    assert rc_check == 0
    assert recorded_calls[-1] == {
        "models": ["cellpose", "instanseg", "stardist"],
        "download_weights": False,
        "verify_inference": False,
        "device": "auto",
    }
    check_io = capsys.readouterr()
    assert "IRIS Segmentation Setup (device=auto):" in check_io.out
    assert "- Cellpose: installed (4.0.0)" in check_io.out
    assert "- StarDist: not installed" in check_io.out

    rc_strict = main(
        [
            "setup-segmentation",
            "--check-only",
            "--strict",
            "--models",
            "cellpose,instanseg,stardist",
        ]
    )
    assert rc_strict == 1
    capsys.readouterr()

    rc_bad = main(["setup-segmentation", "--models", "unknown"])
    assert rc_bad == 1
    bad_io = capsys.readouterr()
    assert "Unsupported segmentation model" in bad_io.err

    probe_code = (
        "import sys; "
        "sys.modules['napari'] = None; "
        "sys.modules['qtpy'] = None; "
        "sys.modules['PyQt5'] = None; "
        "sys.modules['PyQt6'] = None; "
        "from iris_viewer.main import main; "
        "assert main(['setup-segmentation', '--check-only', '--models', 'cellpose,instanseg,stardist']) == 0; "
        "assert main(['setup-segmentation', '--models', 'unknown']) == 1; "
        "assert sys.modules['napari'] is None; "
        "assert sys.modules['qtpy'] is None; "
        "assert sys.modules['PyQt5'] is None; "
        "assert sys.modules['PyQt6'] is None; "
        "print('HEADLESS_SETUP_SEG_OK')"
    )
    env = os.environ.copy()
    env["PYTHONPATH"] = str(repo_root / "src") + os.pathsep + env.get("PYTHONPATH", "")
    proc = subprocess.run(
        [sys.executable, "-c", probe_code],
        cwd=str(repo_root),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert "HEADLESS_SETUP_SEG_OK" in proc.stdout
    assert "IRIS Segmentation Setup" in proc.stdout
    assert "Cellpose:" in proc.stdout
    assert "InstanSeg:" in proc.stdout
    assert "StarDist:" in proc.stdout
    assert "Unsupported segmentation model" in proc.stderr
