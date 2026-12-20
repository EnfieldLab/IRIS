"""Reusable headless ViewerController fixture and fast per-test reset helper for viewer tests."""
from __future__ import annotations

import gc
import time
from typing import Any

import pytest
from qtpy.QtCore import QCoreApplication, QEvent
from qtpy.QtTest import QTest

from iris_viewer.app.controller import ViewerController


def _drain_controller_workers(ctrl: ViewerController, qapp: Any, timeout_s: float = 8.0) -> None:
    """Wait for background segmentation/QC/feature workers on *ctrl* to finish cleanly."""
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        qapp.processEvents()
        if (
            len(getattr(ctrl, "_active_workers", [])) == 0
            and getattr(ctrl, "_feature_worker", None) is None
            and getattr(ctrl, "_disagreement_worker", None) is None
            and getattr(ctrl, "_artifact_qc_worker", None) is None
        ):
            return
        QTest.qWait(8)
    for worker in list(getattr(ctrl, "_active_workers", [])):
        try:
            worker.quit()
        except Exception:
            pass
    qapp.processEvents()


def reset_viewer_controller(
    ctrl: ViewerController,
    qapp: Any,
    *,
    base_backends: dict[str, Any] | None = None,
    orig_canvas_legend: Any = None,
) -> None:
    """Reset layers, state, legend, and transient panels on *ctrl* without recreating Napari."""
    _drain_controller_workers(ctrl, qapp)

    sp = getattr(ctrl, "segmentation_panel", None)
    pb = getattr(sp, "pipeline_builder", None) if sp is not None else None
    if pb is not None:
        if hasattr(pb, "set_samples"):
            pb.set_samples([])
        if hasattr(pb, "set_mask_save_dir"):
            pb.set_mask_save_dir(None)
    if sp is not None and getattr(sp, "popup_dialog", None) is not None:
        try:
            sp.popup_dialog.close()
            sp.popup_dialog.deleteLater()
        except Exception:
            pass
        sp.popup_dialog = None
    if getattr(ctrl, "_seg_studio_dialog", None) is not None:
        try:
            ctrl._seg_studio_dialog.close()
            ctrl._seg_studio_dialog.deleteLater()
        except Exception:
            pass
        ctrl._seg_studio_dialog = None

    cw = getattr(ctrl, "control_widget", None)
    if cw is not None:
        cur_cl = getattr(cw, "canvas_legend", None)
        if orig_canvas_legend is not None and cur_cl is not orig_canvas_legend:
            if cur_cl is not None:
                try:
                    cur_cl.set_visible(False)
                    cur_cl.close()
                    cur_cl.deleteLater()
                except Exception:
                    pass
            cw.canvas_legend = orig_canvas_legend
        if getattr(cw, "canvas_legend", None) is not None:
            try:
                cw.canvas_legend.set_visible(False)
            except Exception:
                pass

    if base_backends is not None:
        ctrl.pipeline_service.backends.clear()
        ctrl.pipeline_service.backends.update(base_backends)

    ctrl.multi_sample_svc.clear_canvas()
    ctrl.state.reset_all()
    ctrl._ctx.state = ctrl.state
    ctrl._ctx.flagged_cells = []
    ctrl._ctx.current_issue_idx = -1
    ctrl.added_legend_entries.clear()
    ctrl._bound_artifact_shapes_layers.clear()
    ctrl._preview_roi_bound.clear()
    ctrl._seg_errors.clear()
    ctrl._last_propagated_scale_cal = None

    lw = getattr(ctrl, "legend_widget", None)
    if lw is not None:
        if hasattr(lw, "clear_channel_groups"):
            lw.clear_channel_groups(emit=False)
        if hasattr(lw, "clear"):
            lw.clear()
        lw._centroid_mode_active = False

    if hasattr(ctrl.review_svc, "_dismissed_qc_methods"):
        ctrl.review_svc._dismissed_qc_methods.clear()
    if hasattr(ctrl.review_svc, "_curated_states"):
        ctrl.review_svc._curated_states.clear()

    if cw is not None:
        cw.set_scale_calibration(1.0, False, emit=False)
        if hasattr(cw, "set_coordinate_units"):
            cw.set_coordinate_units("auto", emit=False)
        if hasattr(cw, "lbl_dir_path"):
            cw.lbl_dir_path.setText("No folder loaded")
        if hasattr(cw, "update_sample_list"):
            cw.update_sample_list([])
        if hasattr(cw, "combo_ref"):
            cw.combo_ref.blockSignals(True)
            cw.combo_ref.clear()
            cw.combo_ref.blockSignals(False)

    comp = getattr(ctrl, "comparison_widget", None)
    if comp is not None:
        if hasattr(comp, "update_sample_list"):
            comp.update_sample_list([])
        if hasattr(comp, "spin_gap"):
            comp.spin_gap.blockSignals(True)
            comp.spin_gap.setDecimals(0)
            comp.spin_gap.setRange(0.0, 50000.0)
            comp.spin_gap.setSingleStep(1.0)
            comp.spin_gap.setValue(10.0)
            comp.spin_gap.blockSignals(False)

    dp = getattr(ctrl, "disagreement_panel", None)
    if dp is not None:
        if hasattr(dp, "set_final_mask_status"):
            dp.set_final_mask_status("Final Mask: None", active=False)
        if hasattr(dp, "chk_show_contours"):
            dp.chk_show_contours.blockSignals(True)
            dp.chk_show_contours.setChecked(True)
            dp.chk_show_contours.blockSignals(False)
        if hasattr(dp, "chk_show_heatmap"):
            dp.chk_show_heatmap.blockSignals(True)
            dp.chk_show_heatmap.setChecked(False)
            dp.chk_show_heatmap.blockSignals(False)

    fp = getattr(ctrl, "feature_panel", None)
    if fp is not None:
        if hasattr(fp, "clear_sample_state"):
            fp.clear_sample_state()
        if hasattr(fp, "combo_active_mask"):
            fp.combo_active_mask.blockSignals(True)
            fp.combo_active_mask.clear()
            fp.combo_active_mask.blockSignals(False)

    ap = getattr(ctrl, "analyzer_panel", None)
    if ap is not None:
        ap.df = None
        dw = getattr(ap, "density_widget", None)
        if dw is not None:
            dw.rois.clear()
            dw._bound_layers.clear()
        nw = getattr(ap, "neighborhoods_widget", None)
        if nw is not None and hasattr(nw, "_hidden_cn_ids"):
            nw._hidden_cn_ids.clear()

    pp = getattr(ctrl, "phenotyper_panel", None)
    if pp is not None and hasattr(pp, "df"):
        pp.df = None

    ctrl._propagate_scale_calibration(1.0, False)
    if hasattr(ctrl.state, "scale_user_overridden"):
        ctrl.state.scale_user_overridden = False
    qapp.processEvents()


@pytest.fixture(scope="module")
def _module_viewer_ctrl_bundle(qapp: Any):
    """Construct one headless ViewerController per test module and tear it down cleanly."""
    pre_widgets = set(qapp.topLevelWidgets())
    try:
        ctrl = ViewerController(show=False)
    except TypeError:
        ctrl = ViewerController()
        qt_win = getattr(getattr(ctrl.viewer, "window", None), "_qt_window", None)
        if qt_win is not None:
            qt_win.hide()
    win_timer = getattr(ctrl, "_window_size_timer", None)
    if win_timer is not None:
        win_timer.stop()
    qapp.processEvents()

    owned_widgets = [w for w in qapp.topLevelWidgets() if w not in pre_widgets]
    for w in owned_widgets:
        try:
            w.setProperty("_iris_keep_alive", True)
        except RuntimeError:
            pass

    base_backends = dict(ctrl.pipeline_service.backends)
    orig_canvas_legend = getattr(getattr(ctrl, "control_widget", None), "canvas_legend", None)
    try:
        yield ctrl, base_backends, orig_canvas_legend
    finally:
        _drain_controller_workers(ctrl, qapp)
        for w in owned_widgets:
            try:
                w.setProperty("_iris_keep_alive", False)
            except RuntimeError:
                pass
        try:
            ctrl.viewer.close()
        except Exception:
            pass
        ev_type = getattr(QEvent, "DeferredDelete", None) or QEvent.Type.DeferredDelete
        for w in owned_widgets:
            try:
                w.close()
                w.deleteLater()
            except RuntimeError:
                pass
        qapp.processEvents()
        QCoreApplication.sendPostedEvents(None, ev_type)
        qapp.processEvents()
        gc.collect()


@pytest.fixture
def viewer_ctrl(qapp: Any, _module_viewer_ctrl_bundle: tuple[ViewerController, dict[str, Any], Any]):
    """Provide a clean, pre-reset ViewerController shared within the test module."""
    ctrl, base_backends, orig_canvas_legend = _module_viewer_ctrl_bundle
    reset_viewer_controller(
        ctrl,
        qapp,
        base_backends=base_backends,
        orig_canvas_legend=orig_canvas_legend,
    )
    try:
        yield ctrl
    finally:
        reset_viewer_controller(
            ctrl,
            qapp,
            base_backends=base_backends,
            orig_canvas_legend=orig_canvas_legend,
        )
