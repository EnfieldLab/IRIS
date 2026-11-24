"""Comprehensive Round 11 verification and end-to-end test suite covering:

1. Merged Artifact/Fold/Bubble class, legacy aliases, custom region classes,
   ilastik/QuPath multi-scale filter bank (Gauss/Grad/LoG + structure tensor eigenvalues
   + cross-channel features) on NumPy and lazy Dask, pure-compartment and mixed
   RF training/prediction, and manual rasterization with non-excluded overwrite clearing.
2. ArtifactQCPanelWidget custom class UI (add/remove/color/exclude/save/load/compactness),
   default grey (#888888) Legend swatches in Tier 1 & Tier 2, dual colored canvas
   DirectLabelColormaps (Annotated Regions Mask invisible by default vs Artifact Exclusion
   Mask visible by default) with #FFFFFF Active Legend swatches, and smart Active Legend
   consolidation across both 2-sample and 1-sample Tier 1 global vs Tier 2 sample toggling.
3. Dual persistence (region_annotations.json, annotated_regions_mask.tiff,
   exclusion_mask.tiff), QuPath GeoJSON + IRIS JSON export/import round-trip, discovery
   omission in loaders & mask_store, single-sample and multi-sample cohort auto-reload,
   and Annotated_Region single-cell tagging in feature extraction.
"""
from __future__ import annotations

import json
import re
import time
from typing import Any, Dict, List, Tuple

import dask.array as da
import matplotlib.colors as mcolors
import numpy as np
import pytest
import tifffile
from dask.callbacks import Callback
from qtpy.QtCore import Qt, QtMsgType, qInstallMessageHandler
from qtpy.QtGui import QColor
from qtpy.QtWidgets import (
    QApplication,
    QColorDialog,
    QGroupBox,
    QLabel,
    QMessageBox,
    QPushButton,
)

from iris_common.widgets.sample_scope import SCOPE_ALL
from iris_viewer.app.controller import ViewerController
from iris_viewer.core.layers import get_layer_base_name, get_layer_sample_name
from iris_viewer.core.state import ViewerAppState
from iris_viewer.engine.artifact_qc import (
    CUSTOM_COMPARTMENT_PALETTE,
    QC_CLASS_ARTIFACT,
    QC_CLASS_COLORS,
    QC_CLASS_IDS,
    QC_CLASS_NECROSIS,
    QC_CLASS_VALID,
    QC_CLASSES,
    QC_EXCLUDED_CLASSES,
    QC_ID_TO_CLASS,
    ArtifactAnnotation,
    RegionClassSpec,
    coerce_region_classes,
    default_region_classes,
    extract_multiscale_qc_features,
    normalize_qc_class_name,
    predict_artifact_regions,
    rasterize_manual_exclusion_annotations,
    train_artifact_classifier,
)
from iris_viewer.engine.feature_extraction import extract_cell_features
from iris_viewer.io.loaders import discover_image_files
from iris_viewer.io.mask_store import (
    ANNOTATED_REGIONS_MASK_FILENAME,
    EXCLUSION_MASK_FILENAME,
    REGION_ANNOTATIONS_FILENAME,
    discover_saved_masks_in_directory,
    get_default_mask_root,
    load_annotated_regions_mask_for_sample,
    load_exclusion_mask_for_sample,
    load_region_annotations_for_sample,
    save_annotated_regions_mask_for_sample,
    save_exclusion_mask_for_sample,
    save_pipeline_mask_for_sample,
)
from iris_viewer.widgets.artifact_qc_panel import ArtifactQCPanelWidget
from iris_viewer.widgets.segmentation_panel import SegmentationPanelWidget

try:
    from napari.utils.colormaps import DirectLabelColormap
except ImportError:
    DirectLabelColormap = None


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


def _make_compartment_and_artifact_image(
    shape_hw: Tuple[int, int] = (160, 160),
    *,
    seed: int = 11,
) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
    """Build a 3-channel synthetic image with Tumor, Stroma, Fold/Bubble, and Necrosis."""
    rng = np.random.default_rng(seed)
    h, w = shape_hw
    img = rng.normal(loc=20.0, scale=3.0, size=(3, h, w)).clip(0, 65000).astype(np.float32)

    # Top-left (10..70, 10..70): Tumor compartment (strong ch0 nuclear + strong ch1 PanCK)
    tumor_mask = np.zeros((h, w), dtype=bool)
    tumor_mask[10:70, 10:70] = True
    n_tum = int(np.count_nonzero(tumor_mask))
    img[0, tumor_mask] = 750.0 + rng.normal(0, 20, n_tum)
    img[1, tumor_mask] = 1400.0 + rng.normal(0, 30, n_tum)
    img[2, tumor_mask] = 40.0 + rng.normal(0, 5, n_tum)

    # Bottom-left (90..150, 10..70): Stroma compartment (moderate ch0 + strong ch2 SMA)
    stroma_mask = np.zeros((h, w), dtype=bool)
    stroma_mask[90:150, 10:70] = True
    n_str = int(np.count_nonzero(stroma_mask))
    img[0, stroma_mask] = 350.0 + rng.normal(0, 15, n_str)
    img[1, stroma_mask] = 50.0 + rng.normal(0, 5, n_str)
    img[2, stroma_mask] = 1350.0 + rng.normal(0, 30, n_str)

    # Top-right (15..65, 95..145): Artifact/Fold/Bubble (saturated across all channels)
    artifact_mask = np.zeros((h, w), dtype=bool)
    artifact_mask[15:65, 95:145] = True
    n_art = int(np.count_nonzero(artifact_mask))
    for ch in range(3):
        img[ch, artifact_mask] = 3200.0 + rng.normal(0, 45, n_art)

    # Bottom-right (95..145, 95..145): Necrosis (broad noisy multi-channel diffuse debris)
    necrosis_mask = np.zeros((h, w), dtype=bool)
    necrosis_mask[95:145, 95:145] = True
    n_nec = int(np.count_nonzero(necrosis_mask))
    img[0, necrosis_mask] = 540.0 + rng.normal(0, 130, n_nec)
    img[1, necrosis_mask] = 680.0 + rng.normal(0, 140, n_nec)
    img[2, necrosis_mask] = 760.0 + rng.normal(0, 150, n_nec)

    img = np.clip(img, 0.0, 65000.0).astype(np.float32)
    return img, {
        "tumor": tumor_mask,
        "stroma": stroma_mask,
        "artifact": artifact_mask,
        "necrosis": necrosis_mask,
    }


def _assert_rgba_close(actual: Any, hex_color: str) -> None:
    expected = list(mcolors.to_rgb(hex_color)) + [1.0]
    np.testing.assert_allclose(actual, expected, atol=1e-4)


# ---------------------------------------------------------------------------
# Test 1: Merged Class, Multi-Scale Filter Bank, Custom Compartments & Dual Pred
# ---------------------------------------------------------------------------


def test_round11_merged_class_filter_bank_custom_compartments_and_dual_prediction():
    """Verify merged Artifact/Fold/Bubble, 17*C+4 filter bank, pure/mixed RF, and rasterization."""
    # 1. Built-in class constants & legacy alias normalization
    assert QC_CLASSES == ("Valid Tissue", "Artifact/Fold/Bubble", "Necrosis")
    assert QC_EXCLUDED_CLASSES == ("Artifact/Fold/Bubble", "Necrosis")
    assert QC_CLASS_ARTIFACT == "Artifact/Fold/Bubble"
    assert QC_CLASS_IDS == {
        "Valid Tissue": 1,
        "Artifact/Fold/Bubble": 2,
        "Necrosis": 3,
    }
    assert QC_ID_TO_CLASS == {
        1: "Valid Tissue",
        2: "Artifact/Fold/Bubble",
        3: "Necrosis",
    }
    assert QC_CLASS_COLORS == {
        "Valid Tissue": "#34C759",
        "Artifact/Fold/Bubble": "#FF3B30",
        "Necrosis": "#FF9F0A",
    }

    assert normalize_qc_class_name("Artifact / Fold") == "Artifact/Fold/Bubble"
    assert normalize_qc_class_name("Bubble") == "Artifact/Fold/Bubble"
    assert normalize_qc_class_name("Artifact / Fold / Bubble") == "Artifact/Fold/Bubble"
    assert normalize_qc_class_name("Bubble / Detachment") == "Artifact/Fold/Bubble"
    assert normalize_qc_class_name("Necrosis / Debris") == "Necrosis"

    # 2. coerce_region_classes assigns unique positive IDs >= 4 for custom compartments/exclusions
    defaults = default_region_classes()
    assert [s.class_id for s in defaults] == [1, 2, 3]
    coerced = coerce_region_classes(
        [
            {"name": "Tumor", "color": "#AF52DE", "is_excluded": False, "class_id": 2},
            RegionClassSpec(class_id=4, name="Stroma", color="#00E5FF", is_excluded=False),
            {"name": "Debris", "color": "#FF2D55", "is_excluded": True},
        ]
    )
    by_name = {s.name: s for s in coerced}
    assert list(by_name.keys())[:3] == list(QC_CLASSES)
    assert by_name["Tumor"].is_excluded is False
    assert by_name["Stroma"].class_id == 4
    assert by_name["Debris"].is_excluded is True
    custom_ids = [by_name[n].class_id for n in ("Tumor", "Stroma", "Debris")]
    assert all(cid >= 4 for cid in custom_ids)
    assert len(set(custom_ids)) == 3

    # 3. ilastik/QuPath multi-scale filter bank on NumPy vs lazy Dask without full .compute()
    img_train, reg_train = _make_compartment_and_artifact_image(seed=13)
    img_test, reg_test = _make_compartment_and_artifact_image(seed=29)

    feats_np, full_hw, ds_hw, f_names, res_ch = extract_multiscale_qc_features(
        img_train, channel_indices=[0, 1, 2], downsample=4
    )
    assert full_hw == (160, 160)
    assert ds_hw == (40, 40)
    assert res_ch == [0, 1, 2]
    assert feats_np.shape == (40, 40, 17 * 3 + 4)
    assert len(f_names) == 17 * 3 + 4
    for expected_tok in (
        "ch0_norm",
        "ch0_gauss_s0.7",
        "ch0_grad_s1.6",
        "ch0_log_s3.5",
        "ch0_gauss_s5.0",
        "ch0_st_lam1_s1.0",
        "ch0_st_lam2_s1.0",
        "ch0_st_lam1_s2.5",
        "ch0_st_lam2_s2.5",
        "cross_mean",
        "cross_max",
        "cross_std",
        "pan_coactivation",
    ):
        assert expected_tok in f_names

    dask_img = da.from_array(img_train, chunks=(1, 40, 40))
    computed_shapes: List[tuple] = []

    class _NoFullComputeTracker(Callback):
        def _posttask(self, key, result, dsk, state, worker_id):
            if isinstance(result, np.ndarray):
                computed_shapes.append(result.shape)

    with _NoFullComputeTracker():
        feats_da, _, _, f_names_da, _ = extract_multiscale_qc_features(
            dask_img, channel_indices=[0, 1, 2], downsample=4
        )
    np.testing.assert_allclose(feats_da, feats_np, atol=1e-6)
    assert f_names_da == f_names
    assert all(shape != img_train.shape for shape in computed_shapes)

    # Single-channel omits cross-channel summaries (17 features)
    feats_1ch, _, _, f_names_1ch, _ = extract_multiscale_qc_features(
        img_train[0], downsample=4
    )
    assert feats_1ch.shape == (40, 40, 17)
    assert len(f_names_1ch) == 17

    # 4. Pure tissue compartment RF training (Tumor vs Stroma, zero excluded classes)
    ann_tumor = ArtifactAnnotation(
        "S1", "Tumor", np.array([[12, 12], [12, 68], [68, 68], [68, 12]], dtype=float)
    )
    ann_stroma = ArtifactAnnotation(
        "S1", "Stroma", np.array([[92, 12], [92, 68], [148, 68], [148, 12]], dtype=float)
    )
    pure_model = train_artifact_classifier(
        {"S1": img_train},
        [ann_tumor, ann_stroma],
        classifier_type="Random Forest",
        channel_indices=[0, 1, 2],
        downsample=4,
        region_classes=coerced,
    )
    assert pure_model.class_pixel_counts["Tumor"] > 0
    assert pure_model.class_pixel_counts["Stroma"] > 0

    pred_pure = predict_artifact_regions(
        img_test,
        pure_model,
        prob_threshold=0.55,
        min_area_px=100,
        region_classes=coerced,
    )
    tumor_id = by_name["Tumor"].class_id
    stroma_id = by_name["Stroma"].class_id
    assert not np.any(pred_pure.exclusion_mask)
    assert not np.any(pred_pure.class_map > 0)
    assert pred_pure.excluded_fraction == 0.0
    assert np.mean(pred_pure.annotated_mask[reg_test["tumor"]] == tumor_id) > 0.85
    assert np.mean(pred_pure.annotated_mask[reg_test["stroma"]] == stroma_id) > 0.85
    assert pred_pure.annotated_fractions["Tumor"] > 0.1
    assert pred_pure.annotated_fractions["Stroma"] > 0.1

    # 5. Mixed compartments + excluded classes (Tumor, Stroma, Artifact/Fold/Bubble, Necrosis)
    ann_art = ArtifactAnnotation(
        "S1",
        QC_CLASS_ARTIFACT,
        np.array([[18, 98], [18, 142], [62, 142], [62, 98]], dtype=float),
    )
    ann_nec = ArtifactAnnotation(
        "S1",
        QC_CLASS_NECROSIS,
        np.array([[98, 98], [98, 142], [142, 142], [142, 98]], dtype=float),
    )
    mixed_model = train_artifact_classifier(
        {"S1": img_train},
        [ann_tumor, ann_stroma, ann_art, ann_nec],
        classifier_type="Random Forest",
        channel_indices=[0, 1, 2],
        downsample=4,
        region_classes=coerced,
    )
    pred_mixed = predict_artifact_regions(
        img_test,
        mixed_model,
        prob_threshold=0.50,
        min_area_px=150,
        region_classes=coerced,
    )
    assert np.mean(pred_mixed.annotated_mask[reg_test["tumor"]] == tumor_id) > 0.80
    assert np.mean(pred_mixed.annotated_mask[reg_test["stroma"]] == stroma_id) > 0.80
    assert np.mean(pred_mixed.annotated_mask[reg_test["artifact"]] == QC_CLASS_IDS[QC_CLASS_ARTIFACT]) > 0.80
    assert np.mean(pred_mixed.annotated_mask[reg_test["necrosis"]] == QC_CLASS_IDS[QC_CLASS_NECROSIS]) > 0.80
    # class_map & exclusion_mask cover ONLY is_excluded=True classes
    assert np.mean(pred_mixed.exclusion_mask[reg_test["artifact"]]) > 0.80
    assert np.mean(pred_mixed.exclusion_mask[reg_test["necrosis"]]) > 0.80
    assert np.mean(pred_mixed.exclusion_mask[reg_test["tumor"]]) < 0.05
    assert np.mean(pred_mixed.exclusion_mask[reg_test["stroma"]]) < 0.05
    assert set(np.unique(pred_mixed.class_map).tolist()) - {0} <= {
        QC_CLASS_IDS[QC_CLASS_ARTIFACT],
        QC_CLASS_IDS[QC_CLASS_NECROSIS],
        by_name["Debris"].class_id,
    }

    # 6. Manual rasterization: compartments + excluded classes + overwrite clearing
    manual = rasterize_manual_exclusion_annotations(
        [
            {
                "sample_name": "S1",
                "class_name": "Artifact / Fold",
                "polygon_yx": [[10, 10], [10, 50], [50, 50], [50, 10]],
            },
            {
                "sample_name": "S1",
                "class_name": "Debris",
                "polygon_yx": [[60, 10], [60, 80], [80, 80], [80, 10]],
            },
            {
                "sample_name": "S1",
                "class_name": "Tumor",
                "polygon_yx": [[20, 20], [20, 40], [40, 40], [40, 20]],
            },
            {
                "sample_name": "S1",
                "class_name": QC_CLASS_VALID,
                "polygon_yx": [[65, 25], [65, 55], [75, 55], [75, 25]],
            },
            {
                "sample_name": "S1",
                "class_name": "Stroma",
                "polygon_yx": [[85, 85], [85, 110], [110, 110], [110, 85]],
            },
        ],
        (120, 120),
        sample_name="S1",
        region_classes=coerced,
    )
    # Outer artifact frame remains excluded in both masks
    assert int(manual.annotated_mask[14, 14]) == QC_CLASS_IDS[QC_CLASS_ARTIFACT]
    assert int(manual.class_map[14, 14]) == QC_CLASS_IDS[QC_CLASS_ARTIFACT]
    assert bool(manual.exclusion_mask[14, 14]) is True
    # Tumor painted over Artifact/Fold clears exclusion_mask & class_map while keeping Tumor ID
    assert int(manual.annotated_mask[30, 30]) == tumor_id
    assert int(manual.class_map[30, 30]) == 0
    assert bool(manual.exclusion_mask[30, 30]) is False
    # Valid Tissue painted over excluded Debris clears exclusion_mask & class_map
    assert int(manual.annotated_mask[65, 15]) == by_name["Debris"].class_id
    assert bool(manual.exclusion_mask[65, 15]) is True
    assert int(manual.annotated_mask[70, 35]) == QC_CLASS_IDS[QC_CLASS_VALID]
    assert int(manual.class_map[70, 35]) == 0
    assert bool(manual.exclusion_mask[70, 35]) is False
    # Stroma is non-excluded in annotated_mask only
    assert int(manual.annotated_mask[95, 95]) == stroma_id
    assert int(manual.class_map[95, 95]) == 0
    # Unannotated corner stays 0
    assert int(manual.annotated_mask[5, 5]) == 0

    # 7. Headless ViewerAppState lifecycle & session serialization
    st = ViewerAppState()
    st.region_classes = [s.to_dict() for s in coerced]
    st.annotated_region_masks["S1"] = manual.annotated_mask.copy()
    st.reset_sample_state()
    assert st.annotated_region_masks == {}
    assert any(c["name"] == "Tumor" for c in st.region_classes)
    restored = ViewerAppState.from_session_dict(st.to_session_dict())
    assert [c["name"] for c in restored.region_classes] == [s.name for s in coerced]


# ---------------------------------------------------------------------------
# Test 2: Custom Class UI, Grey Legend Swatches, Dual Colormaps & Consolidation
# ---------------------------------------------------------------------------


def test_round11_qc_panel_ui_grey_legend_dual_colormaps_and_active_legend_consolidation(
    qapp, tmp_path, monkeypatch
):
    """Verify ArtifactQCPanelWidget custom class UI, #888888 Legend, dual colormaps, and Active Legend."""
    # Part A: ArtifactQCPanelWidget custom class CRUD, color/exclude, signals, and hygiene
    qss_warnings: List[str] = []

    def _msg_handler(mode, _ctx, message):
        if mode in (QtMsgType.QtWarningMsg, QtMsgType.QtCriticalMsg):
            lower = str(message).lower()
            if "could not parse stylesheet" in lower or "stylesheet" in lower:
                qss_warnings.append(str(message))

    prev_handler = qInstallMessageHandler(_msg_handler)
    sp = SegmentationPanelWidget()
    try:
        sp.resize(360, 720)
        sp.show()
        sp.btn_nav_artifact_qc.click()
        qapp.processEvents()

        ap: ArtifactQCPanelWidget = sp.artifact_qc_panel
        assert ap.get_active_qc_class() == QC_CLASS_ARTIFACT
        assert list(ap.class_buttons.keys()) == list(QC_CLASSES)
        assert ap.class_excl_checkboxes == {}
        assert ap.class_delete_buttons == {}

        emitted_classes: List[List[Dict[str, Any]]] = []
        save_hits: List[bool] = []
        load_hits: List[bool] = []
        ap.regionClassesChanged.connect(lambda lst: emitted_classes.append(list(lst)))
        ap.saveAnnotationsRequested.connect(lambda: save_hits.append(True))
        ap.loadAnnotationsRequested.connect(lambda: load_hits.append(True))

        # Add custom compartment (Tumor, Exclude unchecked)
        ap.txt_new_class_name.setText("Tumor")
        ap.chk_new_class_excluded.setChecked(False)
        ap.btn_add_class.click()
        qapp.processEvents()
        assert "Tumor" in ap.class_buttons
        assert "Tumor" in ap.class_excl_checkboxes
        assert ap.class_excl_checkboxes["Tumor"].isChecked() is False
        assert "Tumor" in ap.class_delete_buttons

        # Add custom excluded class (Debris, Exclude checked)
        ap.txt_new_class_name.setText("Debris")
        ap.chk_new_class_excluded.setChecked(True)
        ap.btn_add_class.click()
        qapp.processEvents()
        assert "Debris" in ap.class_buttons
        assert ap.class_excl_checkboxes["Debris"].isChecked() is True
        assert ap.chk_new_class_excluded.isChecked() is False

        # Customize color via swatch dialog
        monkeypatch.setattr(
            QColorDialog,
            "getColor",
            staticmethod(lambda *a, **k: QColor("#00E5FF")),
        )
        ap.class_color_buttons["Tumor"].click()
        qapp.processEvents()
        tumor_spec = next(c for c in ap.get_region_classes() if c["name"] == "Tumor")
        assert tumor_spec["color"].upper() == "#00E5FF"
        assert "#00E5FF" in ap.class_color_buttons["Tumor"].styleSheet().upper()

        # Toggle Exclude checkbox on Tumor
        ap.class_excl_checkboxes["Tumor"].setChecked(True)
        qapp.processEvents()
        assert next(c for c in ap.get_region_classes() if c["name"] == "Tumor")["is_excluded"] is True
        ap.class_excl_checkboxes["Tumor"].setChecked(False)
        qapp.processEvents()
        assert next(c for c in ap.get_region_classes() if c["name"] == "Tumor")["is_excluded"] is False

        # Remove custom class Debris; built-ins stay protected
        ap.class_delete_buttons["Debris"].click()
        qapp.processEvents()
        assert "Debris" not in ap.class_buttons
        assert ap.remove_custom_class(QC_CLASS_VALID) is False
        assert len(emitted_classes) >= 5

        # Save / Load Annotations signals
        ap.btn_save_annotations.click()
        ap.btn_load_annotations.click()
        qapp.processEvents()
        assert save_hits == [True]
        assert load_hits == [True]

        # Compact width, zero ellipses, zero QGroupBox titles
        assert ap.minimumWidth() == 0
        assert ap.content_widget.minimumSizeHint().width() <= 380
        for btn in ap.findChildren(QPushButton):
            assert "..." not in btn.text() and "\u2026" not in btn.text()
        for box in ap.findChildren(QGroupBox):
            assert box.title() == ""
    finally:
        sp.close()
        qapp.processEvents()
        qInstallMessageHandler(prev_handler)
    assert qss_warnings == []

    # Part B: 2-sample TMA ViewerController (Legend #888888, dual colormaps, Active Legend)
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


# ---------------------------------------------------------------------------
# Test 3: Dual Persistence, GeoJSON/JSON I/O, Cohort Reload & Annotated_Region
# ---------------------------------------------------------------------------


def test_round11_persistence_geojson_json_reload_and_annotated_region_extraction(
    qapp, tmp_path, monkeypatch
):
    """Verify GeoJSON/JSON round-trip, dual disk persistence, discovery skip, reload & cell tagging."""
    monkeypatch.setattr(QMessageBox, "information", staticmethod(lambda *a, **k: QMessageBox.Ok))
    monkeypatch.setattr(QMessageBox, "warning", staticmethod(lambda *a, **k: QMessageBox.Ok))

    cohort_dir = tmp_path / "cohort_r11_e2e"
    cohort_dir.mkdir()
    mask_root = get_default_mask_root(cohort_dir)

    img1, _ = _make_compartment_and_artifact_image(shape_hw=(160, 160), seed=51)
    img2, _ = _make_compartment_and_artifact_image(shape_hw=(160, 160), seed=73)
    p1 = cohort_dir / "Core1_image.tiff"
    p2 = cohort_dir / "Core2_image.tiff"
    tifffile.imwrite(str(p1), img1, photometric="minisblack")
    tifffile.imwrite(str(p2), img2, photometric="minisblack")

    # Save deterministic cell masks (4 cells in distinct compartments + Unannotated)
    nuc = np.zeros((160, 160), dtype=np.uint32)
    cyto = np.zeros((160, 160), dtype=np.uint32)
    cell_boxes = {
        1: (25, 35, 25, 35),     # Inside Tumor (10..70, 10..70)
        2: (105, 115, 25, 35),   # Inside Stroma (90..150, 10..70)
        3: (15, 25, 76, 86),     # Inside Valid Tissue (10..40, 72..92)
        4: (130, 140, 146, 156), # Unannotated (outside drawn polygons)
    }
    for cid, (y0, y1, x0, x1) in cell_boxes.items():
        nuc[y0:y1, x0:x1] = cid
        cyto[max(0, y0 - 2) : min(160, y1 + 2), max(0, x0 - 2) : min(160, x1 + 2)] = cid

    for sn in ("Core1", "Core2"):
        save_pipeline_mask_for_sample(mask_root, sn, "CellSeg", nuc, cyto)

    # Phase A: Draw annotations, export GeoJSON + JSON, clear, re-import, apply manual & predict RF
    ctrl = ViewerController()
    try:
        ctrl.state.image_dir = cohort_dir
        ctrl.state.saved_masks_dir = mask_root
        ctrl.state.markers = ["DAPI", "PanCK", "SMA"]
        ctrl.state.file_map = {"Core1": p1, "Core2": p2}
        ctrl.segmentation_panel.update_channel_dropdowns(ctrl.state.markers)

        ctrl.image_svc.on_sample_selected("Core1")
        _pump_until(
            qapp,
            lambda: ctrl.state.raw_image is not None and len(ctrl._active_workers) == 0,
        )
        qapp.processEvents()

        ap = ctrl.artifact_qc_panel
        ap.add_custom_class("Tumor", color="#AF52DE", is_excluded=False, emit=True)
        ap.add_custom_class("Stroma", color="#00E5FF", is_excluded=False, emit=True)
        qapp.processEvents()

        ap.tool_buttons["add_polygon"].click()
        qapp.processEvents()
        ann_lyr = ctrl.viewer.layers["Artifact QC Annotations"]

        polys = [
            np.array([[10, 10], [10, 70], [70, 70], [70, 10]], dtype=float),      # Tumor
            np.array([[90, 10], [90, 70], [150, 70], [150, 10]], dtype=float),    # Stroma
            np.array([[10, 72], [10, 92], [40, 92], [40, 72]], dtype=float),      # Valid Tissue
            np.array([[15, 95], [15, 145], [65, 145], [65, 95]], dtype=float),    # Artifact/Fold/Bubble
            np.array([[95, 95], [95, 142], [142, 142], [142, 95]], dtype=float),  # Necrosis
        ]
        classes = ["Tumor", "Stroma", QC_CLASS_VALID, QC_CLASS_ARTIFACT, QC_CLASS_NECROSIS]
        ann_lyr.add(polys, shape_type="polygon")
        ann_lyr.properties = {"qc_class": np.array(classes, dtype=object)}
        ctrl._sync_annotations_from_layer(ann_lyr)
        qapp.processEvents()

        # Export to both .geojson (QuPath FeatureCollection schema) and .json
        geojson_path = tmp_path / "exported_regions.geojson"
        json_path = tmp_path / "exported_regions.json"
        out_geo = ctrl._on_save_region_annotations(geojson_path)
        out_json = ctrl._on_save_region_annotations(json_path)
        assert out_geo == geojson_path and geojson_path.is_file()
        assert out_json == json_path and json_path.is_file()

        geo_payload = json.loads(geojson_path.read_text(encoding="utf-8"))
        assert geo_payload["type"] == "FeatureCollection"
        assert len(geo_payload["features"]) == 5
        feat0 = geo_payload["features"][0]
        assert feat0["type"] == "Feature"
        assert feat0["geometry"]["type"] == "Polygon"
        ring0 = feat0["geometry"]["coordinates"][0]
        assert ring0[0] == ring0[-1]
        assert feat0["properties"]["objectType"] == "annotation"
        assert feat0["properties"]["classification"]["name"] == "Tumor"
        assert feat0["properties"]["classification"]["isExcluded"] is False
        assert isinstance(feat0["properties"]["classification"]["color"], list)

        # Clear annotations & custom classes, then import GeoJSON -> identical restoration
        ctrl._on_clear_artifact_annotations()
        ap.remove_custom_class("Tumor", emit=True)
        ap.remove_custom_class("Stroma", emit=True)
        qapp.processEvents()
        assert ctrl.state.artifact_annotations.get("Core1", []) == []
        assert "Tumor" not in ap.class_buttons and "Stroma" not in ap.class_buttons

        ctrl._on_load_region_annotations(geojson_path)
        qapp.processEvents()
        assert "Tumor" in ap.class_buttons and "Stroma" in ap.class_buttons
        restored_geo_classes = [a["class_name"] for a in ctrl.state.artifact_annotations["Core1"]]
        assert restored_geo_classes == classes
        assert np.allclose(ctrl.state.artifact_annotations["Core1"][0]["polygon_yx"], polys[0])

        # Clear again, then import IRIS JSON -> identical restoration
        ctrl._on_clear_artifact_annotations()
        ap.remove_custom_class("Tumor", emit=True)
        ap.remove_custom_class("Stroma", emit=True)
        qapp.processEvents()
        ctrl._on_load_region_annotations(json_path)
        qapp.processEvents()
        assert "Tumor" in ap.class_buttons and "Stroma" in ap.class_buttons
        assert [a["class_name"] for a in ctrl.state.artifact_annotations["Core1"]] == classes
        assert np.allclose(ctrl.state.artifact_annotations["Core1"][1]["polygon_yx"], polys[1])

        # Apply manual exclusions -> saves all 3 files under iris_masks/Core1/
        ctrl._on_apply_manual_exclusions()
        qapp.processEvents()

        core1_dir = mask_root / "Core1"
        assert (core1_dir / REGION_ANNOTATIONS_FILENAME).is_file()
        assert (core1_dir / ANNOTATED_REGIONS_MASK_FILENAME).is_file()
        assert (core1_dir / EXCLUSION_MASK_FILENAME).is_file()

        # Train RF & predict across All Samples -> also verify persistence on Core2
        ap.combo_downsample.setCurrentText("4x (Balanced)")
        ctrl._on_train_artifact_classifier()
        _pump_until(
            qapp,
            lambda: (
                ctrl.state.artifact_classifier is not None and len(ctrl._active_workers) == 0
            ),
        )
        ap.sample_scope_bar.set_scope_mode(SCOPE_ALL)
        ctrl._on_predict_artifact_exclusions()
        _pump_until(
            qapp,
            lambda: (
                {"Core1", "Core2"}.issubset(ctrl.state.annotated_region_masks.keys())
                and len(ctrl._active_workers) == 0
            ),
        )
        core2_dir = mask_root / "Core2"
        assert (core2_dir / ANNOTATED_REGIONS_MASK_FILENAME).is_file()
        assert (core2_dir / EXCLUSION_MASK_FILENAME).is_file()

        # Verify loaders & mask_store omit annotated_regions_mask.tiff and exclusion_mask.tiff
        assert discover_image_files(cohort_dir) == {"Core1": p1, "Core2": p2}
        assert discover_image_files(core1_dir) == {}
        discovered_masks = discover_saved_masks_in_directory(cohort_dir, mask_root=mask_root)
        assert set(discovered_masks["Core1"].keys()) == {"CellSeg"}
        assert set(discovered_masks["Core2"].keys()) == {"CellSeg"}

        # Write crisp manual-rasterized masks (containing 0 Unannotated pixels) back to disk
        # so single-sample & multi-sample reload + feature extraction verify exact cell tagging.
        custom_specs = ctrl._get_region_class_specs()
        for sn in ("Core1", "Core2"):
            manual_res = rasterize_manual_exclusion_annotations(
                [
                    ArtifactAnnotation(sn, cls_name, poly)
                    for cls_name, poly in zip(classes, polys)
                ],
                (160, 160),
                sample_name=sn,
                region_classes=custom_specs,
            )
            save_annotated_regions_mask_for_sample(
                mask_root, sn, manual_res.annotated_mask, region_classes=custom_specs
            )
            save_exclusion_mask_for_sample(
                mask_root,
                sn,
                manual_res.exclusion_mask,
                manual_res.class_map,
                region_classes=custom_specs,
            )

        loaded_ann, loaded_cls = load_annotated_regions_mask_for_sample(
            cohort_dir, "Core1", mask_root=mask_root
        )
        loaded_excl, loaded_cmap = load_exclusion_mask_for_sample(
            cohort_dir, "Core1", mask_root=mask_root
        )
        loaded_vec, _ = load_region_annotations_for_sample(
            cohort_dir, "Core1", mask_root=mask_root
        )
        assert loaded_ann is not None and loaded_excl is not None and loaded_cmap is not None
        assert len(loaded_vec) == 5
        assert any(c["name"] == "Tumor" for c in loaded_cls)
    finally:
        _close_controller(ctrl, qapp)

    # Direct headless extract_cell_features verification (majority vote + unknown ID fallback)
    direct_ann = np.zeros((160, 160), dtype=np.uint8)
    direct_ann[20:40, 20:40] = 4  # Tumor
    direct_ann[100:120, 20:40] = 5  # Stroma
    direct_ann[12:28, 74:88] = 1  # Valid Tissue
    direct_ann[128:142, 144:158] = 99  # Unknown ID -> Region_99 fallback
    df_direct = extract_cell_features(
        nuc,
        img1,
        ["DAPI", "PanCK", "SMA"],
        cytoplasm_mask=cyto,
        annotated_region_mask=direct_ann,
        region_id_to_name={1: QC_CLASS_VALID, 4: "Tumor", 5: "Stroma"},
    )
    assert df_direct.set_index("ObjectNumber")["Annotated_Region"].to_dict() == {
        1: "Tumor",
        2: "Stroma",
        3: QC_CLASS_VALID,
        4: "Region_99",
    }

    # Phase B: Single-sample reload (ImageService) & Annotated_Region feature extraction
    ctrl_single = ViewerController()
    try:
        ctrl_single.state.markers = ["DAPI", "PanCK", "SMA"]
        ctrl_single.image_svc.on_load_directory(str(cohort_dir))
        _pump_until(
            qapp,
            lambda: (
                ctrl_single.state.raw_image is not None
                and len(ctrl_single._active_workers) == 0
                and "Core1" in ctrl_single.state.annotated_region_masks
            ),
        )
        qapp.processEvents()

        assert "Tumor" in ctrl_single.artifact_qc_panel.class_buttons
        assert "Stroma" in ctrl_single.artifact_qc_panel.class_buttons
        assert len(ctrl_single.state.artifact_annotations.get("Core1", [])) == 5

        ann_shapes_lyr = ctrl_single.viewer.layers["Artifact QC Annotations"]
        ann_reg_lyr = ctrl_single.viewer.layers["Annotated Regions Mask"]
        excl_lyr = ctrl_single.viewer.layers["Artifact Exclusion Mask"]
        assert ann_shapes_lyr.visible is False
        assert ann_reg_lyr.visible is False
        assert excl_lyr.visible is True

        # Clicking draw tool re-shows Artifact QC Annotations
        ctrl_single.artifact_qc_panel.btn_tool_polygon.click()
        qapp.processEvents()
        assert ann_shapes_lyr.visible is True

        ctrl_single.feature_panel.combo_active_mask.setCurrentText("CellSeg")
        ctrl_single._run_feature_extraction(["area"], ["mean"])
        _pump_until(
            qapp,
            lambda: (
                ctrl_single.state.features_df is not None
                and len(ctrl_single._active_workers) == 0
            ),
        )
        df_single = ctrl_single.state.features_df
        assert "Annotated_Region" in df_single.columns
        by_cid = df_single.set_index("ObjectNumber")["Annotated_Region"].to_dict()
        assert by_cid == {
            1: "Tumor",
            2: "Stroma",
            3: QC_CLASS_VALID,
            4: "Unannotated",
        }
    finally:
        _close_controller(ctrl_single, qapp)

    # Phase C: Multi-sample reload (MultiSampleService) & Annotated_Region cohort extraction
    ctrl_multi = ViewerController()
    try:
        ctrl_multi.state.image_dir = cohort_dir
        ctrl_multi.state.saved_masks_dir = mask_root
        ctrl_multi.state.markers = ["DAPI", "PanCK", "SMA"]
        ctrl_multi.state.file_map = {"Core1": p1, "Core2": p2}
        ctrl_multi.segmentation_panel.update_channel_dropdowns(ctrl_multi.state.markers)

        ctrl_multi.multi_sample_svc.add_samples_to_canvas(["Core1", "Core2"])
        _pump_until(
            qapp,
            lambda: (
                set(ctrl_multi.state.multi_sample_images.keys()) == {"Core1", "Core2"}
                and len(ctrl_multi._active_workers) == 0
            ),
        )
        qapp.processEvents()

        assert "Tumor" in ctrl_multi.artifact_qc_panel.class_buttons
        assert "Stroma" in ctrl_multi.artifact_qc_panel.class_buttons
        ann_shapes_multi = ctrl_multi.viewer.layers["Artifact QC Annotations"]
        assert ann_shapes_multi.visible is False
        for sn in ("Core1", "Core2"):
            assert ctrl_multi.viewer.layers[f"Annotated Regions Mask - {sn}"].visible is False
            assert ctrl_multi.viewer.layers[f"Artifact Exclusion Mask - {sn}"].visible is True

        ctrl_multi.artifact_qc_panel.btn_tool_lasso.click()
        qapp.processEvents()
        assert ann_shapes_multi.visible is True

        ctrl_multi.feature_panel.combo_active_mask.setCurrentText("CellSeg")
        ctrl_multi.feature_panel.sample_scope_bar.set_scope_mode(SCOPE_ALL)
        ctrl_multi._run_feature_extraction(["area"], ["mean"])
        _pump_until(
            qapp,
            lambda: (
                ctrl_multi.state.features_df is not None
                and len(ctrl_multi._active_workers) == 0
            ),
        )
        df_multi = ctrl_multi.state.features_df
        assert set(df_multi["Image"].unique()) == {"Core1", "Core2"}
        assert "Annotated_Region" in df_multi.columns
        for sn in ("Core1", "Core2"):
            sub = df_multi[df_multi["Image"] == sn].set_index("ObjectNumber")[
                "Annotated_Region"
            ].to_dict()
            assert sub == {
                1: "Tumor",
                2: "Stroma",
                3: QC_CLASS_VALID,
                4: "Unannotated",
            }
    finally:
        _close_controller(ctrl_multi, qapp)
