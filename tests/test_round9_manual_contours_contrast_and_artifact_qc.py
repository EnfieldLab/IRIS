"""Comprehensive Round 9 verification suite covering:

1. Item 1 (Manual Hotspot Cell Contours):
   - Headless `curation.splice_manual_polygons_into_region` with 1 and multiple polygons,
     strict `N_nuc == N_cyto` pairing, neighbor preservation, `MANUAL_CELL_CHOICE` provenance,
     and `auto_adjudicate_consensus_mask` preservation.
   - Interactive Qt + Matplotlib tests on `SegmentationStudioDialog` (Composite & Side-by-Side)
     and `DisagreementPanelWidget`: `[D]` Draw Mode, mouse drag/click drawing 1..K contours,
     `[Backspace]` undo, `[Esc]` cancel, `[Enter]` commit -> `"Manual (K)"` in `table_issues`,
     `Final Curated Mask` registration, auto-advance, and saved contour overlay on revisit.
2. Item 2 (Side-by-Side Header Cleanup + Local Contrast Default & Noise-Floor Guard):
   - `Side-by-Side Per Method` deduplication (`_suptitle is None`, `len(fig_hotspot.legends) == 0`,
     Qt header bar + active marker pills intact).
   - `chk_hotspot_autocontrast.isChecked() is False` by default; `compose_multichannel_patch_rgb`
     default `local_autocontrast=False` matches global limits; `local_autocontrast=True` with valid
     `contrast_limits` guards noise-only channels while boosting true dim signal.
3. Item 3 (Pre-Segmentation Artifact QC & Random Forest Classifier):
   - Headless `artifact_qc.py`: zero top-level `qtpy`/`napari` imports, `extract_multiscale_qc_features`
     on NumPy and lazy Dask arrays, `train_artifact_classifier` validation + RF/ET/HGB models,
     `predict_artifact_regions` separating intact cells vs synthetic bubble/fold/necrosis with
     hole-filling & min-area filtering + `joblib` roundtrip, `rasterize_manual_exclusion_annotations`,
     and `filter_masks_by_exclusion`.
   - Persistence (`mask_store.py`), `compute_viable_tissue_area` (`geometry.py`), and `pipeline.py`
     (`iter_execute_sequence` + `crop_roi_and_segment_sync`) yielding zero cells in excluded regions.
   - GUI/Controller/BoundaryService/BatchService end-to-end integration and static hygiene checks.
"""
from __future__ import annotations

import ast
import importlib.util
import inspect
import pathlib
import re
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import dask.array as da
import numpy as np
import pandas as pd
import pytest
import tifffile
from dask.callbacks import Callback
from matplotlib.backend_bases import MouseEvent
from qtpy.QtCore import QEvent, Qt, QtMsgType, qInstallMessageHandler
from qtpy.QtGui import QKeyEvent
from qtpy.QtWidgets import (
    QApplication,
    QFileDialog,
    QGroupBox,
    QMessageBox,
    QPushButton,
    QWidget,
)

from iris_common.widgets.sample_scope import SCOPE_ALL
from iris_viewer.app.controller import ViewerController
from iris_viewer.core.state import ViewerAppState
from iris_viewer.engine.artifact_qc import (
    QC_CLASS_ARTIFACT,
    QC_CLASS_COLORS,
    QC_CLASS_IDS,
    QC_CLASS_VALID,
    QC_CLASSES,
    SUPPORTED_CLASSIFIERS,
    ArtifactAnnotation,
    extract_multiscale_qc_features,
    filter_masks_by_exclusion,
    load_artifact_classifier,
    normalize_qc_class_name,
    predict_artifact_regions,
    rasterize_manual_exclusion_annotations,
    save_artifact_classifier,
    train_artifact_classifier,
)
from iris_viewer.engine.curation import (
    FINAL_CURATED_MASK_NAME,
    MANUAL_CELL_CHOICE,
    NO_CELL_CHOICE,
    auto_adjudicate_consensus_mask,
    initialize_curated_mask,
    splice_manual_polygons_into_region,
    splice_method_into_regions,
)
from iris_viewer.engine.disagreement import (
    compose_multichannel_patch_rgb,
    compute_model_disagreement,
)
from iris_viewer.engine.geometry import (
    compute_tissue_boundary_mask,
    compute_viable_tissue_area,
    recompute_area_from_vertices,
)
from iris_viewer.engine.pipeline import (
    SegmentationSequence,
    SegmentationStep,
    crop_roi_and_segment_sync,
    iter_execute_sequence,
)
from iris_viewer.engine.segmentation.base import SegmentationBackend
from iris_viewer.io.mask_store import (
    EXCLUSION_MASK_FILENAME,
    discover_saved_masks_in_directory,
    get_default_mask_root,
    load_exclusion_mask_for_sample,
    load_saved_sample_masks,
    save_exclusion_mask_for_sample,
    save_pipeline_mask_for_sample,
)
from iris_viewer.widgets.artifact_qc_panel import ArtifactQCPanelWidget
from iris_viewer.widgets.segmentation_panel import SegmentationPanelWidget
from iris_viewer.widgets.segmentation_studio_dialog import SegmentationStudioDialog

try:
    from napari.utils.colormaps import DirectLabelColormap
except ImportError:
    DirectLabelColormap = None

ROUND9_SRC_FILES = [
    "src/iris_viewer/engine/artifact_qc.py",
    "src/iris_viewer/engine/curation.py",
    "src/iris_viewer/engine/disagreement.py",
    "src/iris_viewer/engine/geometry.py",
    "src/iris_viewer/engine/pipeline.py",
    "src/iris_viewer/io/mask_store.py",
    "src/iris_viewer/core/state.py",
    "src/iris_viewer/widgets/artifact_qc_panel.py",
    "src/iris_viewer/widgets/segmentation_panel.py",
    "src/iris_viewer/widgets/disagreement_panel.py",
    "src/iris_viewer/widgets/segmentation_studio_dialog.py",
    "src/iris_viewer/app/controller.py",
    "src/iris_viewer/app/services/review_service.py",
    "src/iris_viewer/app/services/boundary_service.py",
    "src/iris_viewer/app/services/batch_service.py",
]


@pytest.fixture(scope="module")
def qapp():
    return QApplication.instance() or QApplication([])


def _pump_until(qapp: QApplication, predicate, timeout_s: float = 25.0) -> None:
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


def _populate_three_model_hotspot_fixture(ctrl: ViewerController) -> None:
    """Populate *ctrl* with 3-model masks, channels, and a DisagreementReport."""
    h, w = 120, 120
    markers = ["DAPI", "PanCK", "Ki67"]
    colors = {"DAPI": "#4488FF", "PanCK": "#FFCC00", "Ki67": "#FF3366"}

    img = np.zeros((len(markers), h, w), dtype=np.float32)
    # Hotspot 0 (Split) nuclei at y=12..22, x=12..20 and x=26..34
    img[0, 12:22, 12:20] = 900.0
    img[0, 12:22, 26:34] = 900.0
    # Hotspot 1 (Boundary Shift)
    img[0, 46:58, 12:24] = 850.0
    # Agreed cell bottom-right
    img[0, 92:102, 92:102] = 950.0
    img[1, 10:25, 10:36] = 750.0
    img[1, 44:60, 10:30] = 700.0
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
    ctrl.state.current_sample_name = "SampleR9"

    for idx, m_name in enumerate(markers):
        hex_c = colors[m_name]
        ctrl.state.channel_colors[m_name] = hex_c
        ctrl.state.channel_colors[m_name.lower()] = hex_c
        ctrl.state.channel_colors[m_name.upper()] = hex_c
        lyr = ctrl.viewer.add_image(
            img[idx],
            name=m_name,
            colormap="gray",
            visible=(m_name in {"DAPI", "PanCK"}),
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


def _mpl_drag_polygon(
    canvas: Any,
    ax: Any,
    points_patch_yx: Sequence[Tuple[float, float]],
) -> None:
    """Simulate a freehand mouse press -> drag motions -> release on a Matplotlib canvas."""
    assert len(points_patch_yx) >= 3
    y0, x0 = points_patch_yx[0]
    dx0, dy0 = ax.transData.transform((x0, y0))
    ev_press = MouseEvent(
        "button_press_event", canvas, int(round(dx0)), int(round(dy0)), button=1
    )
    canvas.callbacks.process("button_press_event", ev_press)

    for y, x in points_patch_yx[1:]:
        dx, dy = ax.transData.transform((x, y))
        ev_move = MouseEvent(
            "motion_notify_event", canvas, int(round(dx)), int(round(dy)), button=1
        )
        canvas.callbacks.process("motion_notify_event", ev_move)

    yl, xl = points_patch_yx[-1]
    dxl, dyl = ax.transData.transform((xl, yl))
    ev_rel = MouseEvent(
        "button_release_event", canvas, int(round(dxl)), int(round(dyl)), button=1
    )
    canvas.callbacks.process("button_release_event", ev_rel)


def _mpl_click_polygon(
    canvas: Any,
    ax: Any,
    vertices_patch_yx: Sequence[Tuple[float, float]],
    *,
    close_with: str = "right_click",
) -> None:
    """Simulate click-by-click polygon drawing closed by right-click or double-click."""
    assert len(vertices_patch_yx) >= 3
    for y, x in vertices_patch_yx:
        dx, dy = ax.transData.transform((x, y))
        px, py = int(round(dx)), int(round(dy))
        canvas.callbacks.process(
            "button_press_event",
            MouseEvent("button_press_event", canvas, px, py, button=1),
        )
        canvas.callbacks.process(
            "button_release_event",
            MouseEvent("button_release_event", canvas, px, py, button=1),
        )

    yl, xl = vertices_patch_yx[-1]
    dxl, dyl = ax.transData.transform((xl, yl))
    pxl, pyl = int(round(dxl)), int(round(dyl))
    if close_with == "double_click":
        canvas.callbacks.process(
            "button_press_event",
            MouseEvent("button_press_event", canvas, pxl, pyl, button=1, dblclick=True),
        )
    else:
        canvas.callbacks.process(
            "button_press_event",
            MouseEvent("button_press_event", canvas, pxl, pyl, button=3),
        )


def _make_artifact_qc_sample(
    shape_hw: Tuple[int, int] = (192, 192),
    *,
    seed: int = 7,
) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
    """Build a synthetic 3-channel tissue image with intact cells + bubble/fold/necrosis."""
    rng = np.random.default_rng(seed)
    h, w = shape_hw
    img = rng.normal(loc=25.0, scale=4.0, size=(3, h, w)).clip(0, 65000).astype(np.float32)

    yy, xx = np.ogrid[:h, :w]

    # Quadrant 1 (top-left, y=10..84, x=10..84): intact cells (nuclear in ch0 + membrane in ch1)
    intact_mask = np.zeros((h, w), dtype=bool)
    intact_mask[8:88, 8:88] = True
    for cy in range(18, 82, 16):
        for cx in range(18, 82, 16):
            dist2 = (yy - cy) ** 2 + (xx - cx) ** 2
            nuc = dist2 <= 9.0
            mem = (dist2 > 9.0) & (dist2 <= 25.0)
            img[0, nuc] = 950.0 + rng.normal(0, 15, int(np.count_nonzero(nuc)))
            img[1, mem] = 650.0 + rng.normal(0, 15, int(np.count_nonzero(mem)))

    # Quadrant 2 (top-right, y=18..74, x=116..172): bright multi-channel autofluorescent fold
    fold_mask = np.zeros((h, w), dtype=bool)
    fold_mask[20:72, 118:170] = True
    for ch in range(3):
        img[ch, fold_mask] = 2200.0 + rng.normal(0, 40, int(np.count_nonzero(fold_mask)))

    # Quadrant 3 (bottom-left, center=(140, 46)): bubble with hollow dark interior + bright rim
    r_bubble = np.sqrt((yy - 140.0) ** 2 + (xx - 46.0) ** 2)
    bubble_interior = r_bubble < 14.0
    bubble_rim = (r_bubble >= 14.0) & (r_bubble <= 24.0)
    bubble_full = r_bubble <= 24.0
    for ch in range(3):
        img[ch, bubble_interior] = 2.0
        img[ch, bubble_rim] = 1750.0 + rng.normal(0, 30, int(np.count_nonzero(bubble_rim)))

    # Quadrant 4 (bottom-right, y=114..176, x=114..176): diffuse amorphous necrosis
    necrosis_mask = np.zeros((h, w), dtype=bool)
    necrosis_mask[116:174, 116:174] = True
    n_nec = int(np.count_nonzero(necrosis_mask))
    img[0, necrosis_mask] = 520.0 + rng.normal(0, 140, n_nec)
    img[1, necrosis_mask] = 620.0 + rng.normal(0, 160, n_nec)
    img[2, necrosis_mask] = 740.0 + rng.normal(0, 180, n_nec)

    img = np.clip(img, 0.0, 65000.0).astype(np.float32)
    regions = {
        "intact": intact_mask,
        "fold": fold_mask,
        "bubble_interior": bubble_interior,
        "bubble_rim": bubble_rim,
        "bubble_full": bubble_full,
        "necrosis": necrosis_mask,
    }
    return img, regions


class _RegionAwareDummyBackend(SegmentationBackend):
    """Fast deterministic backend segmenting bright ch0 nuclei (> 300) via connected labels."""

    def __init__(self, name: str = "DummyCell", shift_x: int = 0) -> None:
        self.name = name
        self.supports_cytoplasm = True
        self._shift_x = shift_x

    def is_available(self) -> bool:
        return True

    def get_default_params(self) -> dict:
        return {"nuclear_channel": 0, "membrane_channels": [1]}

    def segment(
        self,
        image: np.ndarray,
        nuclear_channel: int = 0,
        membrane_channel: Optional[int] = None,
        diameter: Optional[float] = None,
        device: str = "cpu",
        expand_radius: int = 0,
        **kwargs: Any,
    ) -> dict:
        from scipy.ndimage import binary_dilation
        from scipy.ndimage import label as cc_label

        arr = np.asarray(image)
        plane = arr if arr.ndim == 2 else arr[int(nuclear_channel)]
        fg = plane > 300.0
        nuc, _ = cc_label(fg)
        nuc = nuc.astype(np.uint32)
        if self._shift_x != 0 and np.any(nuc > 0):
            shifted = np.zeros_like(nuc)
            if self._shift_x > 0:
                shifted[:, self._shift_x :] = nuc[:, : -self._shift_x]
            nuc = shifted
        cyto = np.zeros_like(nuc)
        for cid in [int(v) for v in np.unique(nuc) if v > 0]:
            dil = binary_dilation(nuc == cid, iterations=2)
            cyto[(dil) & (cyto == 0)] = cid
            cyto[nuc == cid] = cid
        return {"nuclear": nuc, "cytoplasm": cyto}


# ---------------------------------------------------------------------------
# Item 1: Manual Hotspot Cell Contours (Headless Engine + Studio + Dock)
# ---------------------------------------------------------------------------


def test_round9_headless_splice_manual_polygons_and_consensus_preservation():
    """Verify headless manual polygon splicing, pairing, provenance, and consensus."""
    assert MANUAL_CELL_CHOICE == "Manual"
    h, w = 120, 120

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

    seg = {
        "ModelA": {"nuclear": nuc_a, "cytoplasm": cyto_a},
        "ModelB": {"nuclear": nuc_b, "cytoplasm": cyto_b},
        "ModelC": {"nuclear": nuc_b.copy(), "cytoplasm": cyto_b.copy()},
    }
    report = compute_model_disagreement(
        seg, compare_mode="Nuclear Masks", reference_method="ModelA", iou_threshold=0.75
    )
    split_item = next(it for it in report.items if it.category == "Split")
    shift_item = next(it for it in report.items if it.category == "Boundary Shift")
    excl_item = next(it for it in report.items if it.category == "Model-Exclusive")

    curated = initialize_curated_mask(seg, "ModelA")
    with pytest.raises(ValueError, match="At least one valid polygon"):
        splice_manual_polygons_into_region(curated, seg, [], item=split_item)

    # 1. Single polygon splice on Model-Exclusive hotspot
    single_poly = np.array([[12, 82], [12, 92], [22, 92], [22, 82]], dtype=float)
    cur_one = splice_manual_polygons_into_region(
        curated,
        seg,
        [single_poly],
        item=excl_item,
        dilation_radius=4,
    )
    assert cur_one.region_decisions[excl_item.region_id] == "Manual (1)"
    assert excl_item.region_id in cur_one.manual_region_masks
    assert cur_one.manual_region_masks[excl_item.region_id]["cell_count"] == 1
    assert set(np.unique(cur_one.nuclear).tolist()) == set(
        np.unique(cur_one.cytoplasm).tolist()
    )
    manual_ids_one = [
        cid for cid, m in cur_one.cell_source_methods.items() if m == MANUAL_CELL_CHOICE
    ]
    assert len(manual_ids_one) == 1
    assert MANUAL_CELL_CHOICE in cur_one.method_legend

    # 2. Multi-polygon (2 cells) splice on Split hotspot with watershed membrane dilation
    poly_left = np.array([[11, 11], [11, 20], [22, 20], [22, 11]], dtype=float)
    poly_right = np.array([[11, 25], [11, 34], [22, 34], [22, 25]], dtype=float)
    mem_img = np.full((h, w), 100.0, dtype=np.float32)
    mem_img[10:25, 22:24] = 800.0

    cur_two = splice_manual_polygons_into_region(
        cur_one,
        seg,
        [poly_left, poly_right],
        item=split_item,
        dilation_radius=5,
        dilation_mode="watershed",
        membrane_image=mem_img,
    )
    assert cur_two.region_decisions[split_item.region_id] == "Manual (2)"
    assert cur_two.manual_region_masks[split_item.region_id]["cell_count"] == 2
    # Strict N_nuc == N_cyto pairing and contiguous 1..N IDs
    uniq_nuc = sorted(int(v) for v in np.unique(cur_two.nuclear) if v > 0)
    uniq_cyto = sorted(int(v) for v in np.unique(cur_two.cytoplasm) if v > 0)
    assert uniq_nuc == uniq_cyto == list(range(1, len(uniq_nuc) + 1))

    # Neighbor agreed cell at bottom-right is preserved with ModelA provenance
    agreed_cid = int(cur_two.nuclear[96, 96])
    assert agreed_cid > 0
    assert cur_two.cell_source_methods[agreed_cid] == "ModelA"
    assert int(cur_two.cytoplasm[96, 96]) == agreed_cid

    # Both newly inserted cells carry MANUAL_CELL_CHOICE provenance & source_map code
    c_left = int(cur_two.nuclear[16, 15])
    c_right = int(cur_two.nuclear[16, 29])
    assert c_left > 0 and c_right > 0 and c_left != c_right
    assert cur_two.cell_source_methods[c_left] == MANUAL_CELL_CHOICE
    assert cur_two.cell_source_methods[c_right] == MANUAL_CELL_CHOICE
    manual_code = cur_two.method_legend.index(MANUAL_CELL_CHOICE) + 1
    assert int(cur_two.source_map[16, 15]) == manual_code
    assert int(cur_two.source_map[16, 29]) == manual_code

    # 3. auto_adjudicate_consensus_mask preserves Manual picks and replays manual polygons
    cons = auto_adjudicate_consensus_mask(seg, report, existing_curated=cur_two)
    assert cons.region_decisions[split_item.region_id] == "Manual (2)"
    assert cons.region_decisions[excl_item.region_id] == "Manual (1)"
    assert split_item.region_id in cons.manual_region_masks
    assert excl_item.region_id in cons.manual_region_masks
    assert cons.region_decisions[shift_item.region_id].startswith("Consensus: ")
    c_left_cons = int(cons.nuclear[16, 15])
    c_right_cons = int(cons.nuclear[16, 29])
    assert c_left_cons > 0 and c_right_cons > 0 and c_left_cons != c_right_cons
    assert cons.cell_source_methods[c_left_cons] == MANUAL_CELL_CHOICE
    assert cons.cell_source_methods[c_right_cons] == MANUAL_CELL_CHOICE
    assert set(np.unique(cons.nuclear).tolist()) == set(np.unique(cons.cytoplasm).tolist())

    # 4. Overriding a manual hotspot with a model method clears manual_region_masks[rid]
    overridden = splice_method_into_regions(cons, seg, NO_CELL_CHOICE, items=[excl_item])
    assert overridden.region_decisions[excl_item.region_id] == NO_CELL_CHOICE
    assert excl_item.region_id not in overridden.manual_region_masks


def test_round9_studio_manual_contours_composite_and_side_by_side_workflow(qapp):
    """Verify interactive [D] Draw Mode, drag/click contours, undo/cancel/commit, and revisit."""
    ctrl = ViewerController()
    try:
        _populate_three_model_hotspot_fixture(ctrl)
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

            rid0 = ctrl._ctx.flagged_cells[0].region_id
            assert studio.btn_draw_manual_cell.isChecked() is False
            assert studio.manual_draw_toolbar.isVisible() is False

            # Focus protection on spin_threshold blocks [D]
            studio.spin_threshold.setFocus()
            qapp.processEvents()
            _send_shortcut_and_key(studio.spin_threshold, Qt.Key_D, "d")
            qapp.processEvents()
            assert studio._manual_drawer.active is False
            studio.spin_threshold.clearFocus()
            studio.canvas_hotspot.setFocus()
            qapp.processEvents()

            # Switch to Side-by-Side Per Method and toggle Draw Mode with [D]
            studio.combo_hotspot_view.setCurrentText("Side-by-Side Per Method")
            qapp.processEvents()
            assert len(studio.fig_hotspot.axes) == 3

            _send_shortcut_and_key(studio, Qt.Key_D, "d")
            qapp.processEvents()
            assert studio._manual_drawer.active is True
            assert studio.btn_draw_manual_cell.isChecked() is True
            assert studio.manual_draw_toolbar.isVisible() is True
            assert studio.canvas_hotspot.cursor().shape() == Qt.CrossCursor

            # Focus protection on spin_manual_cyto_radius: [Enter] commits spin & clears focus
            studio.spin_manual_cyto_radius.setFocus()
            qapp.processEvents()
            _send_shortcut_and_key(studio.spin_manual_cyto_radius, Qt.Key_Return, "\r")
            qapp.processEvents()
            assert studio._manual_drawer.active is True
            assert studio.spin_manual_cyto_radius.hasFocus() is False
            studio.canvas_hotspot.setFocus()
            qapp.processEvents()

            # Drag freehand contour #1 on subplot 0 -> mirrored green overlay across all 3 axes
            ax0 = studio.fig_hotspot.axes[0]
            _mpl_drag_polygon(
                studio.canvas_hotspot,
                ax0,
                [(12.0, 12.0), (12.0, 20.0), (22.0, 20.0), (22.0, 12.0)],
            )
            qapp.processEvents()
            assert len(studio._manual_completed_polys) == 1
            assert studio.btn_commit_manual_cells.text() == "Apply Manual (1) [Enter]"
            assert studio.btn_commit_manual_cells.isEnabled() is True
            # Each completed poly adds 2 artists (line + fill) per axis across 3 axes -> 6 artists
            assert len(studio._manual_drawer.overlay_artists) >= 6

            # Click-by-click contour #2 on subplot 1 + [Backspace] undo vertex then polygon
            ax1 = studio.fig_hotspot.axes[1]
            _mpl_click_polygon(
                studio.canvas_hotspot,
                ax1,
                [(12.0, 26.0), (12.0, 34.0), (22.0, 34.0), (22.0, 26.0)],
                close_with="double_click",
            )
            qapp.processEvents()
            assert len(studio._manual_completed_polys) == 2
            assert studio.btn_commit_manual_cells.text() == "Apply Manual (2) [Enter]"

            # Place 1 active vertex, undo vertex with [Backspace], then undo polygon #2
            dx_tmp, dy_tmp = ax0.transData.transform((15.0, 15.0))
            studio.canvas_hotspot.callbacks.process(
                "button_press_event",
                MouseEvent(
                    "button_press_event",
                    studio.canvas_hotspot,
                    int(round(dx_tmp)),
                    int(round(dy_tmp)),
                    button=1,
                ),
            )
            studio.canvas_hotspot.callbacks.process(
                "button_release_event",
                MouseEvent(
                    "button_release_event",
                    studio.canvas_hotspot,
                    int(round(dx_tmp)),
                    int(round(dy_tmp)),
                    button=1,
                ),
            )
            assert len(studio._manual_active_vertices) == 1
            _send_shortcut_and_key(studio, Qt.Key_Backspace)
            qapp.processEvents()
            assert len(studio._manual_active_vertices) == 0
            assert len(studio._manual_completed_polys) == 2

            _send_shortcut_and_key(studio, Qt.Key_Backspace)
            qapp.processEvents()
            assert len(studio._manual_completed_polys) == 1

            # [Esc] cancels Draw Mode and clears draft
            _send_shortcut_and_key(studio, Qt.Key_Escape)
            qapp.processEvents()
            assert studio._manual_drawer.active is False
            assert studio.btn_draw_manual_cell.isChecked() is False
            assert studio.manual_draw_toolbar.isVisible() is False
            assert studio._manual_completed_polys == []

            # Switch to Composite Overlay, re-enable Draw Mode [D], draw 2 cells, commit [Enter]
            studio.combo_hotspot_view.setCurrentText("Composite Overlay")
            qapp.processEvents()
            assert len(studio.fig_hotspot.axes) == 1

            _send_shortcut_and_key(studio, Qt.Key_D, "d")
            qapp.processEvents()
            ax_comp = studio.fig_hotspot.axes[0]
            _mpl_drag_polygon(
                studio.canvas_hotspot,
                ax_comp,
                [(12.0, 12.0), (12.0, 20.0), (22.0, 20.0), (22.0, 12.0)],
            )
            _mpl_click_polygon(
                studio.canvas_hotspot,
                ax_comp,
                [(12.0, 26.0), (12.0, 34.0), (22.0, 34.0), (22.0, 26.0)],
                close_with="right_click",
            )
            studio.spin_manual_cyto_radius.setValue(6)
            studio.chk_auto_advance.setChecked(True)
            qapp.processEvents()
            assert studio.btn_commit_manual_cells.text() == "Apply Manual (2) [Enter]"

            _send_shortcut_and_key(studio, Qt.Key_Return, "\r")
            qapp.processEvents()

            # Auto-advanced to hotspot 1, table row 0 updated to "Manual (2)" in emerald green
            assert ctrl._ctx.current_issue_idx == 1
            assert studio._manual_drawer.active is False
            picked_item = studio.table_issues.item(0, 7)
            assert picked_item.text() == "Manual (2)"
            assert picked_item.foreground().color().name().lower() == "#34c759"
            assert FINAL_CURATED_MASK_NAME in ctrl.state.segmentation_results
            curated = ctrl.state.curated_mask_state
            assert curated is not None
            assert curated.region_decisions[rid0] == "Manual (2)"
            assert MANUAL_CELL_CHOICE in curated.cell_source_methods.values()
            assert set(np.unique(curated.nuclear).tolist()) == set(
                np.unique(curated.cytoplasm).tolist()
            )

            # With Auto-advance unchecked, committing 1 cell stays on hotspot 1
            studio.chk_auto_advance.setChecked(False)
            _send_shortcut_and_key(studio, Qt.Key_D, "d")
            qapp.processEvents()
            _mpl_drag_polygon(
                studio.canvas_hotspot,
                studio.fig_hotspot.axes[0],
                [(18.0, 18.0), (18.0, 26.0), (28.0, 26.0), (28.0, 18.0)],
            )
            _send_shortcut_and_key(studio, Qt.Key_Return, "\r")
            qapp.processEvents()
            assert ctrl._ctx.current_issue_idx == 1
            rid1 = ctrl._ctx.flagged_cells[1].region_id
            assert studio.table_issues.item(1, 7).text() == "Manual (1)"
            assert ctrl.state.curated_mask_state.region_decisions[rid1] == "Manual (1)"

            # Revisiting hotspot 0 displays saved green manual contours on Studio and Dock
            ctrl.review_svc.jump_to_issue(0)
            qapp.processEvents()
            assert studio.btn_draw_manual_cell.text() == "[D] Draw Cell(s) [Picked]"
            assert len(studio._manual_drawer._saved_global_polys) == 2
            assert len(studio._manual_drawer.overlay_artists) >= 4
            assert len(dp._manual_drawer._saved_global_polys) == 2
            assert len(dp._manual_drawer.overlay_artists) >= 4
            assert dp.btn_draw_manual_cell.text() == "[D] Draw Cell(s) [Picked]"
        finally:
            ctrl.segmentation_panel.popup_dialog = None
            studio.close()
            qapp.processEvents()
    finally:
        _close_controller(ctrl, qapp)


def test_round9_dock_manual_contours_and_controller_wiring(qapp):
    """Verify docked DisagreementPanelWidget [D] manual drawing and controller wiring."""
    ctrl = ViewerController()
    try:
        _populate_three_model_hotspot_fixture(ctrl)
        dp = ctrl.disagreement_panel
        dp.show()
        ctrl.review_svc.jump_to_issue(0)
        qapp.processEvents()

        rid0 = ctrl._ctx.flagged_cells[0].region_id
        assert dp.btn_draw_manual_cell.isChecked() is False
        assert dp.manual_draw_toolbar.isVisible() is False

        # [D] shortcut activates Draw Mode on docked DisagreementPanelWidget
        dp.canvas_mini_hotspot.setFocus()
        qapp.processEvents()
        _send_shortcut_and_key(dp, Qt.Key_D, "d")
        qapp.processEvents()
        assert dp._manual_drawer.active is True
        assert dp.btn_draw_manual_cell.isChecked() is True
        assert dp.manual_draw_toolbar.isVisible() is True

        ax_mini = dp.fig_mini_hotspot.axes[0]
        _mpl_drag_polygon(
            dp.canvas_mini_hotspot,
            ax_mini,
            [(12.0, 12.0), (12.0, 20.0), (22.0, 20.0), (22.0, 12.0)],
        )
        qapp.processEvents()
        assert len(dp._manual_completed_polys) == 1
        assert dp.btn_commit_manual_cells.text() == "Apply (1) [Enter]"

        # Commit via [Enter] -> hotspotManualPolygonsRequested -> ReviewService -> Final Curated Mask
        dp.chk_auto_advance.setChecked(True)
        _send_shortcut_and_key(dp, Qt.Key_Return, "\r")
        qapp.processEvents()

        assert ctrl._ctx.current_issue_idx == 1
        assert dp._manual_drawer.active is False
        curated = ctrl.state.curated_mask_state
        assert curated is not None
        assert curated.region_decisions[rid0] == "Manual (1)"
        assert MANUAL_CELL_CHOICE in curated.cell_source_methods.values()
        assert FINAL_CURATED_MASK_NAME in ctrl.state.segmentation_results

        # Revisiting hotspot 0 renders saved green manual contours in dock preview
        ctrl.review_svc.jump_to_issue(0)
        qapp.processEvents()
        assert dp.btn_draw_manual_cell.text() == "[D] Draw Cell(s) [Picked]"
        assert len(dp._manual_drawer._saved_global_polys) == 1
        assert len(dp._manual_drawer.overlay_artists) >= 2
    finally:
        _close_controller(ctrl, qapp)


# ---------------------------------------------------------------------------
# Item 2: Side-by-Side Header Cleanup + Local Contrast Default & Noise-Floor Guard
# ---------------------------------------------------------------------------


def test_round9_side_by_side_dedup_local_contrast_default_and_noise_floor_guard(qapp):
    """Verify Side-by-Side header deduplication, Local Contrast OFF default, and noise guard."""
    # 1. Headless compose_multichannel_patch_rgb default and noise-floor guard
    sig = inspect.signature(compose_multichannel_patch_rgb)
    assert sig.parameters["local_autocontrast"].default is False

    rng = np.random.default_rng(19)
    h, w = 48, 48
    img = np.zeros((3, h, w), dtype=np.float32)
    # Ch 0: bright signal cell
    img[0, 10:30, 10:30] = 800.0
    # Ch 1: empty marker channel with read noise (2..18) vs global range (0..1000)
    img[1] = rng.uniform(2.0, 18.0, size=(h, w)).astype(np.float32)
    # Ch 2: true dim marker signal (peak 300) vs global range (0..1000)
    img[2] = 5.0
    img[2, 14:26, 14:26] = 300.0

    limits = {0: (0.0, 1000.0), 1: (0.0, 1000.0), 2: (0.0, 1000.0)}
    colors = {0: "#0000FF", 1: "#FF0000", 2: "#00FF00"}

    # Default local_autocontrast=False matches global contrast limits
    rgb_default = compose_multichannel_patch_rgb(
        img, (0, 0, h, w), channel_indices=[0, 1, 2], channel_colors=colors, contrast_limits=limits
    )
    rgb_global = compose_multichannel_patch_rgb(
        img,
        (0, 0, h, w),
        channel_indices=[0, 1, 2],
        channel_colors=colors,
        contrast_limits=limits,
        local_autocontrast=False,
    )
    assert rgb_default is not None and rgb_global is not None
    np.testing.assert_allclose(rgb_default, rgb_global, atol=1e-6)
    # Noise-only red channel stays near 0 (18 / 1000 = 0.018), dim green at 0.30
    assert float(np.max(rgb_default[:, :, 0])) <= 0.02
    assert float(np.max(rgb_default[:, :, 1])) == pytest.approx(0.30, abs=0.01)

    # local_autocontrast=True with valid global limits prevents noise channel saturation
    # while boosting true dim signal (300 > 0 + 0.25 * 1000)
    rgb_local = compose_multichannel_patch_rgb(
        img,
        (0, 0, h, w),
        channel_indices=[0, 1, 2],
        channel_colors=colors,
        contrast_limits=limits,
        local_autocontrast=True,
    )
    assert rgb_local is not None
    assert float(np.max(rgb_local[:, :, 0])) <= 0.08
    assert float(np.max(rgb_local[:, :, 1])) == pytest.approx(1.0, abs=0.02)

    # 2. UI defaults & Side-by-Side Per Method header deduplication
    ctrl = ViewerController()
    try:
        _populate_three_model_hotspot_fixture(ctrl)
        # Set global contrast limits on PanCK (noise-only in bottom-right) and test Studio
        for lyr in ctrl.viewer.layers:
            if getattr(lyr, "name", "") in {"DAPI", "PanCK", "Ki67"}:
                lyr.contrast_limits = (0.0, 1000.0)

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

            assert studio.chk_hotspot_autocontrast.isChecked() is False

            studio.combo_hotspot_view.setCurrentText("Side-by-Side Per Method")
            qapp.processEvents()
            assert studio.fig_hotspot._suptitle is None
            assert len(studio.fig_hotspot.legends) == 0
            assert len(studio.fig_hotspot.axes) == 3
            assert studio.lbl_hotspot_title.text().startswith("Hotspot #")
            assert studio.hotspot_header_bar.isAncestorOf(studio.lbl_hotspot_title)
            assert len(studio._hotspot_marker_pill_widgets) == 2
            assert [ax.get_title().split(" (")[0] for ax in studio.fig_hotspot.axes] == [
                "ModelA",
                "ModelB",
                "ModelC",
            ]
        finally:
            ctrl.segmentation_panel.popup_dialog = None
            studio.close()
            qapp.processEvents()
    finally:
        _close_controller(ctrl, qapp)


# ---------------------------------------------------------------------------
# Item 3: Headless Artifact QC Engine, Persistence, Geometry & Pipeline
# ---------------------------------------------------------------------------


def test_round9_artifact_qc_engine_headless_dask_and_classifiers(tmp_path):
    """Verify headless artifact_qc.py, Dask lazy slicing, RF/ET/HGB, and filtering."""
    repo_root = pathlib.Path(__file__).resolve().parents[1]
    qc_path = repo_root / "src" / "iris_viewer" / "engine" / "artifact_qc.py"
    tree = ast.parse(qc_path.read_text(encoding="utf-8"), filename=str(qc_path))

    bad_imports: List[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if any(tok in alias.name.lower() for tok in ("qtpy", "pyqt", "pyside", "napari")):
                    bad_imports.append(alias.name)
        elif isinstance(node, ast.ImportFrom) and node.module:
            if any(tok in node.module.lower() for tok in ("qtpy", "pyqt", "pyside", "napari")):
                bad_imports.append(node.module)
    assert bad_imports == []

    saved_modules = {k: sys.modules.get(k) for k in ("qtpy", "napari") if k in sys.modules}
    sys.modules["qtpy"] = None  # type: ignore[assignment]
    sys.modules["napari"] = None  # type: ignore[assignment]
    try:
        spec = importlib.util.spec_from_file_location("_headless_artifact_qc", qc_path)
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = mod
        spec.loader.exec_module(mod)
        assert mod.QC_CLASS_VALID == "Valid Tissue"
        sys.modules.pop(spec.name, None)
    finally:
        for k in ("qtpy", "napari"):
            if k in saved_modules:
                sys.modules[k] = saved_modules[k]
            else:
                sys.modules.pop(k, None)

    train_img, train_regions = _make_artifact_qc_sample(seed=11)
    test_img, test_regions = _make_artifact_qc_sample(seed=29)

    # 1. Lazy Dask feature extraction matches dense NumPy without computing full volume
    feats_np, full_hw, ds_hw, f_names, res_ch = extract_multiscale_qc_features(
        train_img, channel_indices=[0, 1, 2], downsample=4
    )
    assert full_hw == (192, 192)
    assert ds_hw == (48, 48)
    assert res_ch == [0, 1, 2]
    assert feats_np.shape == (48, 48, 17 * 3 + 4)
    assert "pan_coactivation" in f_names
    assert "ch0_st_lam1_s1.0" in f_names and "ch0_st_lam2_s2.5" in f_names

    dask_img = da.from_array(train_img, chunks=(1, 64, 64))
    computed_shapes: List[tuple] = []

    class _TrackCompute(Callback):
        def _posttask(self, key, result, dsk, state, worker_id):
            if isinstance(result, np.ndarray):
                computed_shapes.append(result.shape)

    with _TrackCompute():
        feats_da, _, _, _, _ = extract_multiscale_qc_features(
            dask_img, channel_indices=[0, 1], downsample=4
        )
    feats_np_2ch, _, _, f_names_2ch, _ = extract_multiscale_qc_features(
        train_img, channel_indices=[0, 1], downsample=4
    )
    np.testing.assert_allclose(feats_da, feats_np_2ch, atol=1e-6)
    assert len(f_names_2ch) == 17 * 2 + 4
    assert all(s != train_img.shape for s in computed_shapes)

    # 2D image support
    feats_2d, hw_2d, ds_2d, f_names_2d, ch_2d = extract_multiscale_qc_features(
        train_img[0], downsample=4
    )
    assert hw_2d == (192, 192) and ds_2d == (48, 48) and ch_2d == [0]
    assert len(f_names_2d) == 17 and feats_2d.shape == (48, 48, 17)

    # 2. Validation checks on train_artifact_classifier & legacy alias normalization
    assert QC_CLASSES == ("Valid Tissue", "Artifact/Fold/Bubble", "Necrosis")
    assert normalize_qc_class_name("Artifact / Fold") == QC_CLASS_ARTIFACT
    assert normalize_qc_class_name("Bubble") == QC_CLASS_ARTIFACT

    ann_valid = ArtifactAnnotation(
        "S_train",
        QC_CLASS_VALID,
        np.array([[12, 12], [12, 80], [80, 80], [80, 12]], dtype=float),
    )
    ann_fold = ArtifactAnnotation(
        "S_train",
        "Artifact / Fold",
        np.array([[22, 120], [22, 168], [70, 168], [70, 120]], dtype=float),
    )
    ann_bubble = ArtifactAnnotation(
        "S_train",
        "Bubble",
        np.array([[118, 24], [118, 68], [162, 68], [162, 24]], dtype=float),
    )
    ann_necrosis = ArtifactAnnotation(
        "S_train",
        "Necrosis",
        np.array([[118, 118], [118, 172], [172, 172], [172, 118]], dtype=float),
    )

    with pytest.raises(ValueError, match="At least one sample image"):
        train_artifact_classifier({}, [ann_valid, ann_fold])
    with pytest.raises(ValueError, match="at least 2 distinct region classes"):
        train_artifact_classifier({"S_train": train_img}, [ann_valid])
    with pytest.raises(ValueError, match="at least 2 distinct region classes"):
        train_artifact_classifier({"S_train": train_img}, [ann_fold])
    with pytest.raises(ValueError, match="Unsupported classifier_type"):
        train_artifact_classifier(
            {"S_train": train_img}, [ann_valid, ann_fold], classifier_type="UnknownModel"
        )

    # 3. Fit all 3 classifiers (RF, Extra Trees, HistGradientBoosting)
    all_anns = [ann_valid, ann_fold, ann_bubble, ann_necrosis]
    models: Dict[str, Any] = {}
    for clf_name in SUPPORTED_CLASSIFIERS:
        mdl = train_artifact_classifier(
            {"S_train": train_img},
            all_anns,
            classifier_type=clf_name,
            channel_indices=[0, 1, 2],
            channel_names=["DAPI", "PanCK", "Autofluo"],
            downsample=4,
            random_state=42,
        )
        assert mdl.classifier_type == clf_name
        assert mdl.validation_score is not None and 0.70 <= mdl.validation_score <= 1.0
        if clf_name in ("Random Forest", "Extra Trees"):
            assert mdl.validation_metric == "OOB Accuracy"
        else:
            assert "Accuracy" in mdl.validation_metric
        assert mdl.class_pixel_counts[QC_CLASS_VALID] > 0
        assert mdl.class_pixel_counts[QC_CLASS_ARTIFACT] > 0
        models[clf_name] = mdl

    # 4. Predict on unseen test image: intact cells kept vs fold, bubble (filled), necrosis excluded
    rf_model = models["Random Forest"]
    pred = predict_artifact_regions(
        test_img, rf_model, prob_threshold=0.55, min_area_px=200, fill_holes=True
    )
    assert pred.exclusion_mask.shape == (192, 192)
    assert pred.exclusion_mask.dtype == bool
    assert pred.class_map.shape == (192, 192)
    assert pred.probability_map.shape == (192, 192)

    intact_excl_rate = float(np.mean(pred.exclusion_mask[test_regions["intact"]]))
    fold_excl_rate = float(np.mean(pred.exclusion_mask[test_regions["fold"]]))
    bubble_interior_rate = float(np.mean(pred.exclusion_mask[test_regions["bubble_interior"]]))
    necrosis_excl_rate = float(np.mean(pred.exclusion_mask[test_regions["necrosis"]]))

    assert intact_excl_rate < 0.15
    assert fold_excl_rate > 0.75
    assert bubble_interior_rate > 0.75
    assert necrosis_excl_rate > 0.75

    # Joblib save / load roundtrip produces identical exclusion_mask and class_map
    mdl_path = tmp_path / "models" / "artifact_rf.joblib"
    save_artifact_classifier(rf_model, mdl_path)
    loaded_mdl = load_artifact_classifier(mdl_path)
    pred_loaded = predict_artifact_regions(
        test_img, loaded_mdl, prob_threshold=0.55, min_area_px=200, fill_holes=True
    )
    np.testing.assert_array_equal(pred.exclusion_mask, pred_loaded.exclusion_mask)
    np.testing.assert_array_equal(pred.class_map, pred_loaded.class_map)

    # Hole-filling & min_area_px filtering verification on subset-class model (rim-only Bubble)
    rim_only_anns = [
        ann_valid,
        ArtifactAnnotation(
            "S_train",
            "Bubble",
            np.array([[116, 36], [116, 56], [126, 56], [126, 36]], dtype=float),
        ),
    ]
    bubble_mdl = train_artifact_classifier(
        {"S_train": train_img},
        rim_only_anns,
        classifier_type="Random Forest",
        channel_indices=[0, 1, 2],
        downsample=4,
    )
    pred_filled = predict_artifact_regions(
        test_img, bubble_mdl, prob_threshold=0.55, min_area_px=100, fill_holes=True
    )
    pred_unfilled = predict_artifact_regions(
        test_img, bubble_mdl, prob_threshold=0.55, min_area_px=100, fill_holes=False
    )
    assert np.mean(pred_filled.exclusion_mask[test_regions["bubble_interior"]]) >= np.mean(
        pred_unfilled.exclusion_mask[test_regions["bubble_interior"]]
    )
    pred_huge_min = predict_artifact_regions(
        test_img, rf_model, prob_threshold=0.55, min_area_px=50000, fill_holes=True
    )
    assert not np.any(pred_huge_min.exclusion_mask)

    # 5. rasterize_manual_exclusion_annotations with Valid Tissue clearing
    manual_res = rasterize_manual_exclusion_annotations(
        [
            {
                "sample_name": "S1",
                "class_name": "Artifact / Fold",
                "polygon_yx": [[10, 10], [10, 40], [40, 40], [40, 10]],
            },
            {
                "sample_name": "S1",
                "class_name": QC_CLASS_VALID,
                "polygon_yx": [[15, 15], [15, 30], [30, 30], [30, 15]],
            },
            ArtifactAnnotation(
                "S2",
                "Necrosis",
                np.array([[0, 0], [0, 50], [50, 50], [50, 0]], dtype=float),
            ),
        ],
        (64, 64),
        sample_name="S1",
    )
    assert bool(manual_res.exclusion_mask[12, 12]) is True
    assert int(manual_res.class_map[12, 12]) == QC_CLASS_IDS[QC_CLASS_ARTIFACT]
    assert bool(manual_res.exclusion_mask[22, 22]) is False
    assert int(manual_res.class_map[22, 22]) == 0
    assert int(manual_res.annotated_mask[22, 22]) == QC_CLASS_IDS[QC_CLASS_VALID]
    assert bool(manual_res.exclusion_mask[5, 5]) is False

    # 6. filter_masks_by_exclusion keeps strict N_nuc == N_cyto
    nuc_m = np.zeros((60, 60), dtype=np.uint32)
    cyto_m = np.zeros((60, 60), dtype=np.uint32)
    nuc_m[5:15, 5:15] = 1
    cyto_m[3:17, 3:17] = 1
    nuc_m[25:35, 25:35] = 2
    cyto_m[23:37, 23:37] = 2
    nuc_m[45:55, 45:55] = 3
    cyto_m[43:57, 43:57] = 3
    excl = np.zeros((60, 60), dtype=bool)
    excl[22:38, 22:38] = True
    f_nuc, f_cyto = filter_masks_by_exclusion(nuc_m, cyto_m, excl)
    assert f_nuc is not None and f_cyto is not None
    assert sorted(int(v) for v in np.unique(f_nuc) if v > 0) == [1, 2]
    assert sorted(int(v) for v in np.unique(f_cyto) if v > 0) == [1, 2]
    assert int(np.max(f_nuc[25:35, 25:35])) == 0
    assert int(np.max(f_cyto[23:37, 23:37])) == 0


def test_round9_artifact_qc_persistence_geometry_and_pipeline(tmp_path):
    """Verify mask_store exclusion TIFF persistence, viable area, and pipeline exclusion."""
    image_dir = tmp_path / "cohort_r9"
    image_dir.mkdir()
    mask_root = get_default_mask_root(image_dir)

    excl = np.zeros((100, 100), dtype=bool)
    excl[50:90, 50:90] = True
    cls_map = np.zeros((100, 100), dtype=np.uint8)
    cls_map[50:90, 50:90] = QC_CLASS_IDS[QC_CLASS_ARTIFACT]

    out_p = save_exclusion_mask_for_sample(mask_root, "Sample_01", excl, cls_map)
    assert out_p is not None and out_p.name == EXCLUSION_MASK_FILENAME and out_p.is_file()

    loaded_excl, loaded_cls = load_exclusion_mask_for_sample(image_dir, "Sample_01")
    assert loaded_excl is not None and loaded_cls is not None
    np.testing.assert_array_equal(loaded_excl, excl)
    np.testing.assert_array_equal(loaded_cls, cls_map)

    # Save a real pipeline mask alongside exclusion_mask.tiff and verify discovery ignores exclusion
    dummy_nuc = np.zeros((100, 100), dtype=np.uint32)
    dummy_nuc[10:20, 10:20] = 1
    save_pipeline_mask_for_sample(mask_root, "Sample_01", "PipeA", dummy_nuc, dummy_nuc)
    discovered = discover_saved_masks_in_directory(image_dir, mask_root=mask_root)
    assert "Sample_01" in discovered
    assert set(discovered["Sample_01"].keys()) == {"PipeA"}

    # Sample_02 with ONLY exclusion_mask.tiff must NOT be discovered as a segmentation pipeline
    save_exclusion_mask_for_sample(mask_root, "Sample_02", excl, None)
    discovered_after = discover_saved_masks_in_directory(image_dir, mask_root=mask_root)
    assert "Sample_02" not in discovered_after
    loaded_2 = load_saved_sample_masks(image_dir, "Sample_02", mask_root=mask_root)
    assert loaded_2 == {}

    # Geometry: compute_viable_tissue_area
    verts = np.array([[10.0, 10.0], [10.0, 90.0], [90.0, 90.0], [90.0, 10.0]])
    raw_area, _ = recompute_area_from_vertices(verts, (100, 100), scale_factor=1.0)
    viable_no_excl, txt_no_excl, zero_excl = compute_viable_tissue_area(
        verts, (100, 100), exclusion_mask=None, scale_factor=1.0
    )
    assert viable_no_excl == pytest.approx(raw_area)
    assert txt_no_excl.endswith("px²")
    assert zero_excl == 0.0

    viable_area, viable_txt, excluded_area = compute_viable_tissue_area(
        verts, (100, 100), exclusion_mask=excl, scale_factor=0.5
    )
    assert excluded_area > 0.0
    assert viable_area < raw_area * 0.25
    assert viable_txt.endswith("µm²")

    # Pipeline: iter_execute_sequence and crop_roi_and_segment_sync yield zero cells in excluded
    img = np.zeros((2, 100, 100), dtype=np.float32)
    img[0, 15:25, 15:25] = 800.0
    img[0, 60:70, 60:70] = 800.0
    img_orig = img.copy()

    seq = SegmentationSequence(
        steps=[
            SegmentationStep(
                method_name="DummyCell",
                params={"nuclear_channel": 0, "membrane_channels": [1]},
                rule="Independent",
            )
        ]
    )
    backends = {"DummyCell": _RegionAwareDummyBackend()}
    events = list(
        iter_execute_sequence(
            "Group1", seq, img, backends=backends, device="cpu", exclusion_mask=excl
        )
    )
    # Input array is never mutated
    np.testing.assert_array_equal(img, img_orig)
    final_ev = next(ev for ev in events if ev[0] == "group_done")
    nuc_res = final_ev[2]["nuclear"]
    cyto_res = final_ev[2]["cytoplasm"]
    assert nuc_res is not None and cyto_res is not None
    assert int(np.max(nuc_res[excl])) == 0
    assert int(np.max(cyto_res[excl])) == 0
    assert int(np.max(nuc_res[15:25, 15:25])) == 1
    assert set(np.unique(nuc_res).tolist()) == set(np.unique(cyto_res).tolist())

    # crop_roi_and_segment_sync crops exclusion_mask cleanly to ROI
    roi_res = crop_roi_and_segment_sync(
        seq,
        img,
        roi_bbox=(45, 45, 95, 95),
        backends=backends,
        device="cpu",
        exclusion_mask=excl,
    )
    assert roi_res["nuclear"] is not None
    assert roi_res["nuclear"].shape == (50, 50)
    assert int(np.max(roi_res["nuclear"])) == 0


# ---------------------------------------------------------------------------
# Item 3: GUI / Controller / BoundaryService / BatchService E2E + Hygiene
# ---------------------------------------------------------------------------


def test_round9_artifact_qc_gui_controller_boundary_and_batch_e2e(qapp, tmp_path, monkeypatch):
    """Verify SegmentationPanel 4-tab nav, QC layer sync, RF train/predict, boundary, batch."""
    monkeypatch.setattr(QMessageBox, "information", staticmethod(lambda *a, **k: QMessageBox.Ok))
    monkeypatch.setattr(QMessageBox, "warning", staticmethod(lambda *a, **k: QMessageBox.Ok))

    # 1. Static hygiene across all Round 9 src/ files (zero emojis, QSS, QGroupBox, ellipses)
    repo_root = pathlib.Path(__file__).resolve().parents[1]
    emoji_re = re.compile(r"[\U0001F300-\U0001FAFF\u2600-\u27BF]")
    for rel in ROUND9_SRC_FILES:
        text = (repo_root / rel).read_text(encoding="utf-8")
        assert not emoji_re.search(text), f"Emoji found in {rel}"

    # 2. SegmentationPanelWidget 4-step nav & default index 1 + ArtifactQCPanelWidget controls
    qss_warnings: List[str] = []

    def _msg_handler(mode, _ctx, message):
        if mode in (QtMsgType.QtWarningMsg, QtMsgType.QtCriticalMsg):
            lower = str(message).lower()
            if "could not parse stylesheet" in lower or "stylesheet" in lower:
                qss_warnings.append(str(message))

    prev_handler = qInstallMessageHandler(_msg_handler)
    sp = SegmentationPanelWidget()
    try:
        sp.show()
        qapp.processEvents()
        assert [b.text() for b in sp.nav_buttons] == [
            "Artifact QC",
            "Pipelines",
            "Disagreements",
            "Features",
        ]
        assert sp.stack.currentIndex() == 1
        assert sp.btn_nav_pipelines.isChecked() is True
        assert isinstance(sp.artifact_qc_panel, ArtifactQCPanelWidget)

        sp.btn_nav_artifact_qc.click()
        qapp.processEvents()
        assert sp.stack.currentIndex() == 0

        ap = sp.artifact_qc_panel
        assert ap.chk_apply_exclusion.isChecked() is True
        for btn in ap.findChildren(QPushButton):
            assert not btn.text().endswith("..."), f"Unexpected ellipsis on {btn.text()!r}"
        for box in ap.findChildren(QGroupBox):
            assert box.title() == ""

        # >16 markers capped to 16 default checked channels
        markers_20 = [f"M{i:02d}" for i in range(20)]
        sp.update_channel_dropdowns(markers_20)
        assert len(ap.get_selected_channel_names()) == 16

        # Two-way slider <-> spinbox sync on prob threshold
        ap.slider_prob_threshold.setValue(72)
        qapp.processEvents()
        assert ap.spin_prob_threshold.value() == pytest.approx(0.72)
        ap.spin_prob_threshold.setValue(0.40)
        qapp.processEvents()
        assert ap.slider_prob_threshold.value() == 40
    finally:
        sp.close()
        qapp.processEvents()
        qInstallMessageHandler(prev_handler)
    assert qss_warnings == []

    # 3. Full ViewerController E2E: annotations -> train RF -> save/load -> multi-sample predict
    #    -> BoundaryService viable area -> single/ROI/BatchService exclusion -> session/reset
    cohort_dir = tmp_path / "cohort_e2e"
    cohort_dir.mkdir()
    img1, reg1 = _make_artifact_qc_sample(seed=41)
    img2, reg2 = _make_artifact_qc_sample(seed=53)
    p1 = cohort_dir / "SampleA_image.tiff"
    p2 = cohort_dir / "SampleB_image.tiff"
    tifffile.imwrite(str(p1), img1, photometric="minisblack")
    tifffile.imwrite(str(p2), img2, photometric="minisblack")

    ctrl = ViewerController()
    try:
        ctrl.pipeline_service.backends["DummyCell"] = _RegionAwareDummyBackend("DummyCell")
        ctrl.segmentation_panel.update_available_methods(["DummyCell"])

        ctrl.state.image_dir = cohort_dir
        ctrl.state.markers = ["DAPI", "PanCK", "Autofluo"]
        ctrl.state.file_map = {"SampleA": p1, "SampleB": p2}
        ctrl.segmentation_panel.update_channel_dropdowns(ctrl.state.markers)
        ctrl.control_widget.update_sample_list(["SampleA", "SampleB"])
        ctrl.comparison_widget.update_sample_list(["SampleA", "SampleB"])
        ctrl.segmentation_panel.sync_sample_scope(["SampleA", "SampleB"], active_samples=["SampleA"])

        # Add both samples onto multi-sample canvas
        ctrl.multi_sample_svc.add_samples_to_canvas(["SampleA", "SampleB"])
        _pump_until(
            qapp,
            lambda: (
                set(ctrl.state.multi_sample_images.keys()) == {"SampleA", "SampleB"}
                and len(ctrl._active_workers) == 0
            ),
        )
        qapp.processEvents()

        ap = ctrl.artifact_qc_panel
        # Request lasso tool -> safely creates "Artifact QC Annotations" layer with fallback if needed
        ap.class_buttons[QC_CLASS_VALID].click()
        ap.tool_buttons["add_polygon_lasso"].click()
        qapp.processEvents()
        assert "Artifact QC Annotations" in ctrl.viewer.layers
        ann_lyr = ctrl.viewer.layers["Artifact QC Annotations"]

        ty_a, tx_a = ctrl._get_sample_offset_px("SampleA")
        polys_local = [
            (QC_CLASS_VALID, np.array([[12, 12], [12, 80], [80, 80], [80, 12]], dtype=float)),
            (
                "Artifact / Fold",
                np.array([[22, 120], [22, 168], [70, 168], [70, 120]], dtype=float),
            ),
            ("Bubble", np.array([[118, 24], [118, 68], [162, 68], [162, 24]], dtype=float)),
            ("Necrosis", np.array([[118, 118], [118, 172], [172, 172], [172, 118]], dtype=float)),
        ]
        shifted_polys = []
        classes = []
        for cls_name, p_loc in polys_local:
            p_sh = p_loc.copy()
            p_sh[:, 0] += ty_a
            p_sh[:, 1] += tx_a
            shifted_polys.append(p_sh)
            classes.append(cls_name)
        ann_lyr.add(shifted_polys, shape_type="polygon")
        ann_lyr.properties = {"qc_class": np.array(classes, dtype=object)}
        ctrl._sync_annotations_from_layer(ann_lyr)
        qapp.processEvents()

        assert len(ctrl.state.artifact_annotations.get("SampleA", [])) == 4
        assert "4 region(s)" in ap.lbl_annotation_summary.text()
        assert list(QC_CLASSES) == ["Valid Tissue", "Artifact/Fold/Bubble", "Necrosis"]
        assert len(ann_lyr.edge_color) == 4
        assert set(QC_CLASS_COLORS.keys()) == set(QC_CLASSES)

        # Apply manual exclusions -> "Artifact Exclusion Mask" Labels layer + legend entry
        ap.btn_apply_manual_only.click()
        qapp.processEvents()
        assert "SampleA" in ctrl.state.exclusion_masks
        excl_layers = [
            lyr
            for lyr in ctrl.viewer.layers
            if lyr.name == "Artifact Exclusion Mask"
            or lyr.name.startswith("Artifact Exclusion Mask - ")
        ]
        assert len(excl_layers) >= 1
        if DirectLabelColormap is not None:
            assert isinstance(excl_layers[0].colormap, DirectLabelColormap)
        assert "Artifact Exclusion Mask" in ctrl.added_legend_entries

        # Train Random Forest via worker
        ap.combo_classifier.setCurrentText("Random Forest")
        ap.combo_downsample.setCurrentText("4x (Balanced)")
        ap.btn_train_classifier.click()
        _pump_until(
            qapp,
            lambda: (
                ctrl.state.artifact_classifier is not None and len(ctrl._active_workers) == 0
            ),
        )
        assert "OOB Accuracy" in ap.lbl_classifier_status.text()

        # Save & Load classifier roundtrip via controller
        clf_file = tmp_path / "rf_qc_model.joblib"
        ctrl._on_save_artifact_classifier(clf_file)
        assert clf_file.is_file()
        ctrl.state.artifact_classifier = None
        ctrl._on_load_artifact_classifier(clf_file)
        assert ctrl.state.artifact_classifier is not None

        # Predict exclusions across All Samples (SampleA + SampleB) -> saves exclusion_mask.tiff
        ap.sample_scope_bar.set_scope_mode(SCOPE_ALL)
        ap.spin_min_area.setValue(200)
        ap.btn_predict_exclusions.click()
        _pump_until(
            qapp,
            lambda: (
                {"SampleA", "SampleB"}.issubset(ctrl.state.exclusion_masks.keys())
                and len(ctrl._active_workers) == 0
            ),
        )
        mask_root = get_default_mask_root(cohort_dir)
        assert (mask_root / "SampleA" / EXCLUSION_MASK_FILENAME).is_file()
        assert (mask_root / "SampleB" / EXCLUSION_MASK_FILENAME).is_file()
        assert np.mean(ctrl.state.exclusion_masks["SampleB"][reg2["fold"]]) > 0.75
        assert np.mean(ctrl.state.exclusion_masks["SampleB"][reg2["intact"]]) < 0.15

        # BoundaryService viable tissue area calculation & applyExclusionToggled sync
        for sn in ("SampleA", "SampleB"):
            pts = [[10.0, 10.0], [10.0, 180.0], [180.0, 180.0], [180.0, 10.0]]
            ctrl.state.resolved_dfs[sn] = pd.DataFrame(
                {"Pos_Y": [p[0] for p in pts], "Pos_X": [p[1] for p in pts]}
            )
            ctrl.state.masks_map[sn] = np.zeros((192, 192), dtype=np.uint32)
            verts, _, _, _ = compute_tissue_boundary_mask(ctrl.state.resolved_dfs[sn], (192, 192))
            t_lyr = ctrl.viewer.add_shapes(
                [verts],
                shape_type="polygon",
                name=f"Boundary - {sn}",
                metadata={"sample_name": sn, "layer_type": "tissue_boundary"},
            )
            ctrl.state.sample_layers_map.setdefault(sn, []).append(t_lyr)

        updated_viable = ctrl.boundary_svc.recompute_sample_viable_areas(["SampleA", "SampleB"])
        assert updated_viable["SampleA"] < 170.0 * 170.0
        assert ctrl.state.areas_map["SampleA"] == pytest.approx(updated_viable["SampleA"])

        # Toggling apply_artifact_exclusion OFF restores full area; toggling ON reduces again
        ap.chk_apply_exclusion.setChecked(False)
        qapp.processEvents()
        assert ctrl.state.apply_artifact_exclusion is False
        assert ctrl.state.areas_map["SampleA"] > updated_viable["SampleA"]
        assert ctrl._resolve_sample_exclusion_mask("SampleA") is None

        ap.chk_apply_exclusion.setChecked(True)
        qapp.processEvents()
        assert ctrl.state.apply_artifact_exclusion is True
        assert ctrl.state.areas_map["SampleA"] == pytest.approx(updated_viable["SampleA"])

        # BatchService respects exclusion_mask from snapshot (SampleA), disk (SampleB),
        # and on-the-fly prediction (SampleC)
        img3, reg3 = _make_artifact_qc_sample(seed=67)
        p3 = cohort_dir / "SampleC_image.tiff"
        tifffile.imwrite(str(p3), img3, photometric="minisblack")
        ctrl.state.file_map["SampleC"] = p3
        ctrl.state.exclusion_masks.pop("SampleB", None)
        ctrl.state.active_segmentation_method = "DummyCell"
        pb = ctrl.segmentation_panel.pipeline_builder
        grp0 = pb.tab_widget.widget(0)
        pb.tab_widget.setTabText(0, "DummyCell")
        grp0.step_widgets[0].combo_method.setCurrentText("DummyCell")
        ctrl.batch_svc.run_batch_processing()
        _pump_until(
            qapp,
            lambda: (
                set(ctrl.state.batch_results.keys()) == {"SampleA", "SampleB", "SampleC"}
                and ctrl.control_widget.btn_batch.isEnabled()
                and len(ctrl._active_workers) == 0
            ),
        )
        for sn, reg in (("SampleA", reg1), ("SampleB", reg2), ("SampleC", reg3)):
            saved_masks = load_saved_sample_masks(cohort_dir, sn, mask_root=mask_root)
            assert "DummyCell" in saved_masks
            nuc_saved = saved_masks["DummyCell"]["nuclear"]
            assert nuc_saved is not None
            excl_loaded, _ = load_exclusion_mask_for_sample(cohort_dir, sn, mask_root=mask_root)
            assert excl_loaded is not None
            assert int(np.max(nuc_saved[excl_loaded])) == 0
            assert int(np.max(nuc_saved[reg["intact"]])) > 0

        # State reset & session persistence checks (controller._save_session -> _load_session)
        ctrl.state.reset_sample_state()
        assert ctrl.state.artifact_classifier is not None
        assert ctrl.state.apply_artifact_exclusion is True

        sess_dict = ctrl.state.to_session_dict()
        assert sess_dict["apply_artifact_exclusion"] is True
        restored_state = ViewerAppState.from_session_dict(
            {**sess_dict, "apply_artifact_exclusion": False}
        )
        assert restored_state.apply_artifact_exclusion is False

        sess_path = tmp_path / "r9_session.json"
        ctrl.state.apply_artifact_exclusion = False
        monkeypatch.setattr(
            QFileDialog,
            "getSaveFileName",
            staticmethod(lambda *a, **k: (str(sess_path), "JSON (*.json)")),
        )
        ctrl._save_session()
        ctrl.state.apply_artifact_exclusion = True
        ap.chk_apply_exclusion.setChecked(True)
        ctrl._load_session(sess_path)
        assert ctrl.state.apply_artifact_exclusion is False
        assert ap.chk_apply_exclusion.isChecked() is False

        # Directory load clears per-cohort annotations and exclusion masks
        ctrl._on_directory_loaded_artifact_qc(cohort_dir)
        assert ctrl.state.artifact_annotations == {}
        assert ctrl.state.exclusion_masks == {}
        assert ctrl.state.artifact_class_maps == {}
    finally:
        _close_controller(ctrl, qapp)
