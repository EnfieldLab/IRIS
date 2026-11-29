"""Round 14 comprehensive verification suite for IRIS Grid, contours, and Stage 4 UX.

Covers:
1. ``iris_masks/<sample>/<Pipeline>_mask.tiff`` discovery (StarDist / InstanSeg),
   exclusion of QC masks (``exclusion_mask.tiff``, ``annotated_regions_mask.tiff``),
   and unmasked FOV fallback (``require_mask=False`` vs ``require_mask=True``) with
   reticle rendering controlled by Mask Width.
2. ``_orig_object_number == -1`` sentinel skipping, concave centroid snapping onto the
   nearest positive mask label, solid swatch styling, and distinct anti-aliased target
   and neighbor contour pixels across both ``_render_tile_rgb`` and
   ``_render_tile_pixmap``.
3. ``IRISGridDialog`` pan/zoom mosaic viewer, ``"IRIS Grid"`` terminology across UI
   widgets, grid switching (``4x4``, ``6x6``, ``8x8``), zoom actions, two-way contour
   and channel synchronization, and leaving Napari viewer grid/layers untouched.
4. Stage 4 decluttered layout: stay-open ``Channels`` menu with live filtering,
   5-column default review queue with ``All Columns`` toggle and rich tooltips,
   collapsible ``Retrain & Notes`` drawer (including auto-expand on AL dry-run), and
   end-to-end quick adjudication inside ``IRISGridDialog``.
"""
from __future__ import annotations

from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Tuple

import napari
import numpy as np
import pandas as pd
import pytest
import tifffile
from qtpy.QtCore import Qt
from qtpy.QtGui import QImage
from qtpy.QtWidgets import (
    QAction,
    QApplication,
    QCheckBox,
    QComboBox,
    QGraphicsPathItem,
    QGraphicsPixmapItem,
    QLabel,
    QMenu,
    QPushButton,
    QTabWidget,
)

from iris_viewer.core.context import AppContext
from iris_viewer.core.state import ViewerAppState
from iris_viewer.widgets.phenotyping.ensemble_inspector_widgets import (
    extract_positive_cell_id,
    resolve_patch_mask_and_target_id,
)
from iris_viewer.widgets.phenotyping.ensemble_studio_dialog import HITLEnsembleStudioDialog
from iris_viewer.widgets.phenotyping.panel import PhenotyperPanelWidget
from iris_viewer.widgets.phenotyping.patch_gallery_widget import (
    DiskBackedFOVPatchProvider,
    IRISGridDialog,
    SpatialPatchGalleryWidget,
)


@pytest.fixture(scope="session")
def qapp():
    """Ensure a QApplication instance is active for Qt tests."""
    return QApplication.instance() or QApplication([])


def _qpixmap_to_rgb_array(pixmap: Any) -> np.ndarray:
    """Convert a QPixmap into an ``(H, W, 3)`` uint8 numpy array."""
    qimg = pixmap.toImage().convertToFormat(QImage.Format_RGB888)
    w, h = int(qimg.width()), int(qimg.height())
    ptr = qimg.bits()
    ptr.setsize(qimg.byteCount())
    raw = np.frombuffer(ptr, dtype=np.uint8).reshape((h, qimg.bytesPerLine()))
    return raw[:, : w * 3].reshape((h, w, 3)).copy()


def _make_panel_ctx(
    df: pd.DataFrame,
    markers: List[str],
    *,
    viewer: Optional[Any] = None,
    file_map: Optional[Dict[str, str]] = None,
) -> AppContext:
    state = ViewerAppState()
    state.features_df = df
    state.master_df = df.copy()
    state.current_mapped_df = df.copy()
    if "Image" in df.columns:
        state.resolved_dfs = {
            str(s): df[df["Image"] == s].copy() for s in df["Image"].unique()
        }
    state.markers = list(markers)
    if file_map is not None:
        state.file_map = dict(file_map)

    combo_ref = QComboBox()
    ref_cols = [c for c in ("GROUP", "Ref_CellType") if c in df.columns]
    if ref_cols:
        combo_ref.addItems(ref_cols)
    cw = SimpleNamespace(combo_ref=combo_ref)
    if viewer is None:
        viewer = SimpleNamespace(layers=[], camera=SimpleNamespace(center=(32.0, 32.0), zoom=1.0))
    return AppContext(viewer=viewer, state=state, control_widget=cw)


def _make_multicore_cohort(
    n_cores: int = 4,
    n_per_core: int = 36,
    *,
    seed: int = 202,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    prior = pd.DataFrame(
        {
            "CD3": [1.0, 1.0, 0.0, 0.0],
            "CD4": [1.0, 0.0, 0.0, 0.0],
            "CD8": [0.0, 1.0, 0.0, 0.0],
            "CD20": [0.0, 0.0, 1.0, 0.0],
            "CK": [0.0, 0.0, 0.0, 1.0],
        },
        index=pd.Index(
            ["CD4+ T cells", "CD8+ T cells", "B cells", "Epithelial cells"],
            name="CellTypes",
        ),
    )
    cts = list(prior.index)
    rows: List[Dict[str, Any]] = []
    for c_idx in range(n_cores):
        cname = f"Core_{c_idx + 1}"
        for obj_num in range(1, n_per_core + 1):
            ct = cts[(obj_num - 1) % len(cts)]
            sig = prior.loc[ct]
            grid_i = (obj_num - 1) % 6
            px = float(20 + (grid_i % 3) * 24)
            py = float(20 + (grid_i // 3) * 28)
            rows.append(
                {
                    "ObjectNumber": obj_num,
                    "Image": cname,
                    "Pos_X": px,
                    "Pos_Y": py,
                    "area": float(rng.uniform(75.0, 130.0)),
                    "perimeter": float(rng.uniform(32.0, 42.0)),
                    "major_axis_length": float(rng.uniform(11.0, 15.0)),
                    "minor_axis_length": float(rng.uniform(8.0, 10.5)),
                    "eccentricity": float(rng.uniform(0.3, 0.7)),
                    "DAPI_mean": float(rng.normal(28.0, 2.5)),
                    "Ki67_mean": float(rng.normal(5.0, 1.5)),
                    "CD3_mean": max(
                        0.05, float(rng.normal(24.0 if sig["CD3"] == 1 else 0.4, 2.0))
                    ),
                    "CD4_mean": max(
                        0.05, float(rng.normal(22.0 if sig["CD4"] == 1 else 0.4, 2.0))
                    ),
                    "CD8_mean": max(
                        0.05, float(rng.normal(22.0 if sig["CD8"] == 1 else 0.4, 2.0))
                    ),
                    "CD20_mean": max(
                        0.05, float(rng.normal(25.0 if sig["CD20"] == 1 else 0.4, 2.0))
                    ),
                    "CK_mean": max(
                        0.05, float(rng.normal(26.0 if sig["CK"] == 1 else 0.4, 2.0))
                    ),
                    "GROUP": ct,
                }
            )
    return pd.DataFrame(rows), prior


def _collect_napari_grid_hits(root_widget: Any) -> List[str]:
    hits: List[str] = []
    for cls in (QPushButton, QAction, QLabel, QCheckBox):
        for w in root_widget.findChildren(cls):
            for txt in (w.text(), w.toolTip()):
                if txt and "napari grid" in txt.lower():
                    hits.append(f"{cls.__name__}: {txt!r}")
    for tw in root_widget.findChildren(QTabWidget):
        for i in range(tw.count()):
            ttxt = tw.tabText(i)
            if "napari grid" in ttxt.lower():
                hits.append(f"QTabWidget[{i}]: {ttxt!r}")
    return hits


# ---------------------------------------------------------------------------
# 1. iris_masks/<sample>/<Pipeline>_mask.tiff Discovery & Unmasked Fallback
# ---------------------------------------------------------------------------


def test_round14_iris_masks_discovery_and_unmasked_fallback(qapp, tmp_path):
    """Verify iris_masks pipeline mask discovery, QC mask ignoring, and unmasked fallback."""
    markers = ["DAPI", "CD3", "CD20", "CK"]

    img_alpha = np.zeros((4, 96, 96), dtype=np.float32)
    img_alpha[0, 42:54, 42:54] = 25.0
    img_alpha_path = tmp_path / "SampleAlpha_image.tiff"
    tifffile.imwrite(str(img_alpha_path), img_alpha, photometric="minisblack")

    img_beta = np.zeros((4, 96, 96), dtype=np.float32)
    img_beta[2, 42:54, 42:54] = 25.0
    img_beta_path = tmp_path / "SampleBeta_image.tiff"
    tifffile.imwrite(str(img_beta_path), img_beta, photometric="minisblack")

    # Zero-signal unmasked images so reticle pixels are unambiguously testable
    img_unmasked = np.zeros((4, 96, 96), dtype=np.float32)
    img_unmasked_path = tmp_path / "SampleUnmasked_image.tiff"
    tifffile.imwrite(str(img_unmasked_path), img_unmasked, photometric="minisblack")

    img_bare_path = tmp_path / "SampleBare_image.tiff"
    tifffile.imwrite(str(img_bare_path), img_unmasked, photometric="minisblack")

    masks_root = tmp_path / "iris_masks"
    alpha_dir = masks_root / "SampleAlpha"
    beta_dir = masks_root / "SampleBeta"
    unmasked_dir = masks_root / "SampleUnmasked"
    alpha_dir.mkdir(parents=True)
    beta_dir.mkdir(parents=True)
    unmasked_dir.mkdir(parents=True)

    mask_alpha = np.zeros((96, 96), dtype=np.int32)
    mask_alpha[42:54, 42:54] = 3
    tifffile.imwrite(str(alpha_dir / "StarDist_mask.tiff"), mask_alpha)

    mask_beta = np.zeros((96, 96), dtype=np.int32)
    mask_beta[42:54, 42:54] = 5
    tifffile.imwrite(str(beta_dir / "InstanSeg_mask.tiff"), mask_beta)

    # QC masks must be ignored as cell segmentation masks everywhere
    qc_mask = np.ones((96, 96), dtype=np.int32) * 99
    for qc_parent in (tmp_path, alpha_dir, beta_dir, unmasked_dir):
        tifffile.imwrite(str(qc_parent / "exclusion_mask.tiff"), qc_mask)
        tifffile.imwrite(str(qc_parent / "annotated_regions_mask.tiff"), qc_mask)

    # 1. Verify PhenotyperPanelWidget._find_companion_mask_path
    resolved_a = PhenotyperPanelWidget._find_companion_mask_path("SampleAlpha", img_alpha_path)
    resolved_b = PhenotyperPanelWidget._find_companion_mask_path("SampleBeta", img_beta_path)
    resolved_u = PhenotyperPanelWidget._find_companion_mask_path(
        "SampleUnmasked", img_unmasked_path
    )
    resolved_bare = PhenotyperPanelWidget._find_companion_mask_path("SampleBare", img_bare_path)

    assert resolved_a is not None and resolved_a.name == "StarDist_mask.tiff"
    assert resolved_b is not None and resolved_b.name == "InstanSeg_mask.tiff"
    assert resolved_u is None
    assert resolved_bare is None

    # 2. Verify DiskBackedFOVPatchProvider discovery
    provider = DiskBackedFOVPatchProvider(external_folder=str(tmp_path))
    provider.set_default_channel_names(markers)
    assert provider.indexed_samples() == [
        "samplealpha",
        "samplebare",
        "samplebeta",
        "sampleunmasked",
    ]
    assert provider._mask_index["samplealpha"][1].name == "StarDist_mask.tiff"
    assert provider._mask_index["samplebeta"][1].name == "InstanSeg_mask.tiff"
    assert "sampleunmasked" not in provider._mask_index
    assert "samplebare" not in provider._mask_index

    fov_a = provider.resolve_fov("SampleAlpha")
    fov_b = provider.resolve_fov("SampleBeta")
    fov_u = provider.resolve_fov("SampleUnmasked")
    assert fov_a is not None and fov_a[1] is not None and 3 in fov_a[1]
    assert fov_b is not None and fov_b[1] is not None and 5 in fov_b[1]
    assert fov_u is not None and fov_u[1] is None

    # 3. Verify resolve_fov_for_cell_crop (require_mask=False) vs require_mask=True
    df_panel = pd.DataFrame(
        {
            "ObjectNumber": [1, 1, 1],
            "Image": ["SampleAlpha", "SampleUnmasked", "SampleBare"],
            "Pos_X": [48.0, 48.0, 48.0],
            "Pos_Y": [48.0, 48.0, 48.0],
            "DAPI_mean": [10.0, 0.0, 0.0],
            "CD3_mean": [1.0, 0.0, 0.0],
            "CD20_mean": [1.0, 0.0, 0.0],
            "CK_mean": [1.0, 0.0, 0.0],
        }
    )
    ctx = _make_panel_ctx(
        df_panel,
        markers,
        file_map={
            "SampleAlpha": str(img_alpha_path),
            "SampleUnmasked": str(img_unmasked_path),
            "SampleBare": str(img_bare_path),
        },
    )
    panel = PhenotyperPanelWidget(ctx=ctx)
    gallery = SpatialPatchGalleryWidget(provider=provider, host_panel=panel, ctx=ctx)
    try:
        panel.set_data(df=df_panel, markers=markers)

        crop_u = panel.resolve_fov_for_cell_crop("SampleUnmasked")
        assert crop_u is not None
        assert crop_u[0].shape == (4, 96, 96)
        assert crop_u[1] is None
        assert len(crop_u[2]) == 4

        crop_bare = panel.resolve_fov_for_cell_crop("SampleBare")
        assert crop_bare is not None
        assert crop_bare[0].shape == (4, 96, 96)
        assert crop_bare[1] is None

        assert (
            panel._load_fov_for_sample(
                "SampleUnmasked", ctx.state, load_from_disk=True, require_mask=True
            )
            is None
        )
        assert (
            panel._load_fov_for_sample(
                "SampleBare", ctx.state, load_from_disk=True, require_mask=True
            )
            is None
        )
        loaded_a_req = panel._load_fov_for_sample(
            "SampleAlpha", ctx.state, load_from_disk=True, require_mask=True
        )
        assert loaded_a_req is not None and loaded_a_req[2] is not None and 3 in loaded_a_req[2]

        # 4. Verify unmasked target reticle visibility follows Mask Width
        unmasked_df = pd.DataFrame(
            [
                {
                    "cell_id": 1,
                    "file": "SampleUnmasked",
                    "voron_x": 48.0,
                    "voron_y": 48.0,
                    "ensemble_confidence": 0.55,
                    "candidate_label": "T cells",
                }
            ]
        )
        gallery.set_gallery_cells(unmasked_df, markers=markers, title="Unmasked Reticle Test")
        row_u = unmasked_df.iloc[0].to_dict()

        gallery.set_contour_style(2.5, target_hex="#FF0055", neighbor_hex="#00FF88")
        qapp.processEvents()
        rgb_on = gallery._render_tile_rgb(row_u)
        assert rgb_on is not None
        target_rgb = np.array([1.0, 0.0, 85.0 / 255.0], dtype=np.float32)
        n_ret_rgb_on = int(np.all(np.isclose(rgb_on, target_rgb, atol=0.05), axis=-1).sum())
        assert n_ret_rgb_on > 0

        pix_on = gallery._render_tile_pixmap(row_u, 160)
        assert pix_on is not None
        arr_on = _qpixmap_to_rgb_array(pix_on)
        n_ret_pix_on = int(
            ((arr_on[..., 0] > 180) & (arr_on[..., 1] < 40) & (arr_on[..., 2] > 45)).sum()
        )
        assert n_ret_pix_on > 0

        gallery.set_contour_style(0.0, target_hex="#FF0055", neighbor_hex="#00FF88")
        qapp.processEvents()
        rgb_off = gallery._render_tile_rgb(row_u)
        assert rgb_off is not None
        assert float(np.max(rgb_off)) == pytest.approx(0.0, abs=1e-5)

        pix_off = gallery._render_tile_pixmap(row_u, 160)
        assert pix_off is not None
        arr_off = _qpixmap_to_rgb_array(pix_off)
        assert int(arr_off.max()) == 0
    finally:
        gallery.close()
        panel.close()
        qapp.processEvents()


# ---------------------------------------------------------------------------
# 2. _orig_object_number == -1 Sentinel, Concave Snap & Anti-Aliased Colors
# ---------------------------------------------------------------------------


def test_round14_sentinel_fix_concave_snap_and_contour_colors(qapp, tmp_path):
    """Verify -1 sentinel skipping, concave centroid snap, and target/neighbor contours."""
    markers = ["DAPI", "CD3", "CD20", "CK"]
    img = np.zeros((4, 96, 96), dtype=np.float32)
    mask = np.zeros((96, 96), dtype=np.int32)

    # Crescent target cell (ID=7) around (48, 48): center (48, 48) == 0, nearest pixel <= 3 px
    yy, xx = np.ogrid[:96, :96]
    dist = np.sqrt((yy - 48.0) ** 2 + (xx - 48.0) ** 2)
    crescent = (dist >= 2.5) & (dist <= 7.0) & ~((xx > 50) & (yy >= 46) & (yy <= 50))
    mask[crescent] = 7
    # Touching / adjacent neighbor cell (ID=12) on the left rim (x=34..40, touching x=41)
    mask[43:54, 34:41] = 12
    assert int(mask[48, 48]) == 0
    assert np.min(dist[mask == 7]) <= 3.0

    # Faint fluorescence in interior only so contour colors remain clean against dark margin
    img[0, 47:50, 42:45] = 12.0

    tifffile.imwrite(str(tmp_path / "Crescent_image.tiff"), img, photometric="minisblack")
    m_dir = tmp_path / "iris_masks" / "Crescent"
    m_dir.mkdir(parents=True)
    tifffile.imwrite(str(m_dir / "StarDist_mask.tiff"), mask)

    row = {
        "_orig_object_number": -1,
        "cell_id": 99999,
        "file": "Crescent",
        "voron_x": 48.0,
        "voron_y": 48.0,
        "ensemble_confidence": 0.64,
        "candidate_label": "T cells",
        "triage_reason": "model_disagreement",
    }

    # Sentinel -1 is skipped by extract_positive_cell_id
    assert extract_positive_cell_id(row) == 99999
    assert extract_positive_cell_id({"_orig_object_number": -1, "ObjectNumber": -1}) is None

    # Cohort-reindexed 99999 is not in mask -> snaps onto concave crescent ID=7 (NOT -1)
    sub_mask, target_id, _crop_box = resolve_patch_mask_and_target_id(
        mask,
        pos_x=48.0,
        pos_y=48.0,
        radius=40,
        h=96,
        w=96,
        target_cell_id=99999,
        max_snap_px=6.0,
    )
    assert sub_mask is not None
    assert target_id == 7

    provider = DiskBackedFOVPatchProvider(external_folder=str(tmp_path))
    provider.set_default_channel_names(markers)
    gallery = SpatialPatchGalleryWidget(provider=provider)
    try:
        gallery.set_gallery_cells(pd.DataFrame([row]), markers=markers, title="Crescent Snap")
        gallery.set_contour_style(2.5, target_hex="#FF0055", neighbor_hex="#00FF88")
        qapp.processEvents()

        assert gallery.spin_mask_width.value() == pytest.approx(2.5)
        assert "#ff0055" in gallery.btn_target_color.styleSheet().lower()
        assert "#00ff88" in gallery.btn_neighbor_color.styleSheet().lower()

        # _render_tile_rgb pixel verification
        rgb = gallery._render_tile_rgb(row)
        assert rgb is not None
        tgt_mask_rgb = (rgb[..., 0] > 0.85) & (rgb[..., 1] < 0.15) & (rgb[..., 2] > 0.20) & (
            rgb[..., 2] < 0.48
        )
        nb_mask_rgb = (rgb[..., 0] < 0.15) & (rgb[..., 1] > 0.70) & (rgb[..., 2] > 0.35)
        assert int(tgt_mask_rgb.sum()) > 0
        assert int(nb_mask_rgb.sum()) > 0

        # _render_tile_pixmap QImage pixel verification
        pix = gallery._render_tile_pixmap(row, 180)
        assert pix is not None
        arr = _qpixmap_to_rgb_array(pix)
        tgt_mask_pix = (arr[..., 0] > 180) & (arr[..., 1] < 45) & (arr[..., 2] > 45) & (
            arr[..., 2] < 130
        )
        nb_mask_pix = (arr[..., 0] < 45) & (arr[..., 1] > 170) & (arr[..., 2] > 80)
        assert int(tgt_mask_pix.sum()) > 0
        assert int(nb_mask_pix.sum()) > 0

        # Contour width 0.0 disables contours cleanly in both renderers
        gallery.set_contour_style(0.0, target_hex="#FF0055", neighbor_hex="#00FF88")
        qapp.processEvents()
        assert gallery.spin_mask_width.value() == pytest.approx(0.0)

        rgb_zero = gallery._render_tile_rgb(row)
        assert rgb_zero is not None
        assert not bool(
            ((rgb_zero[..., 0] > 0.85) & (rgb_zero[..., 1] < 0.15) & (rgb_zero[..., 2] > 0.20)).any()
        )
        assert not bool(
            ((rgb_zero[..., 0] < 0.15) & (rgb_zero[..., 1] > 0.70) & (rgb_zero[..., 2] > 0.35)).any()
        )

        pix_zero = gallery._render_tile_pixmap(row, 180)
        assert pix_zero is not None
        arr_zero = _qpixmap_to_rgb_array(pix_zero)
        assert int(((arr_zero[..., 0] > 180) & (arr_zero[..., 2] > 45)).sum()) == 0
        assert int(((arr_zero[..., 1] > 170) & (arr_zero[..., 2] > 80)).sum()) == 0
    finally:
        gallery.close()
        qapp.processEvents()


# ---------------------------------------------------------------------------
# 3. IRISGridDialog Mosaic Viewer & "IRIS Grid" Terminology
# ---------------------------------------------------------------------------


def test_round14_iris_grid_dialog_mosaic_zoom_sync_and_terminology(qapp, tmp_path):
    """Verify IRISGridDialog tiles, vector contours, grid/zoom controls, sync, and viewer purity."""
    markers = ["DAPI", "CD3", "CD20", "CK"]
    img = np.zeros((4, 96, 96), dtype=np.float32)
    mask = np.zeros((96, 96), dtype=np.int32)
    mask[42:54, 42:54] = 1
    mask[42:54, 28:38] = 2
    img[0, 42:54, 42:54] = 24.0
    img[1, 42:54, 42:54] = 18.0
    img[2, 42:54, 28:38] = 20.0

    tifffile.imwrite(str(tmp_path / "GridSample_image.tiff"), img, photometric="minisblack")
    m_dir = tmp_path / "iris_masks" / "GridSample"
    m_dir.mkdir(parents=True)
    tifffile.imwrite(str(m_dir / "StarDist_mask.tiff"), mask)

    cells = [
        {
            "cell_id": i + 1,
            "_orig_object_number": 1,
            "file": "GridSample",
            "voron_x": 48.0,
            "voron_y": 48.0,
            "ensemble_confidence": 0.60,
            "candidate_label": "T cells",
            "triage_reason": "model_disagreement",
        }
        for i in range(65)
    ]
    df_cells = pd.DataFrame(cells)

    viewer = napari.Viewer(show=False)
    ctx = _make_panel_ctx(df_cells, markers, viewer=viewer)
    provider = DiskBackedFOVPatchProvider(external_folder=str(tmp_path))
    provider.set_default_channel_names(markers)
    gallery = SpatialPatchGalleryWidget(provider=provider, ctx=ctx)
    dlg: Optional[IRISGridDialog] = None
    try:
        gallery.set_gallery_cells(df_cells, markers=markers, title="IRIS Grid Test")
        qapp.processEvents()

        assert "IRIS Grid" in gallery.btn_iris_grid.text()
        assert _collect_napari_grid_hits(gallery) == []

        dlg = gallery.open_in_iris_grid()
        assert isinstance(dlg, IRISGridDialog)
        assert bool(dlg.windowFlags() & Qt.Window)
        dlg.show()
        qapp.processEvents()
        assert _collect_napari_grid_hits(dlg) == []

        # Mosaic tiles + vector contours in QGraphicsScene
        pixmap_items = [it for it in dlg.scene.items() if isinstance(it, QGraphicsPixmapItem)]
        path_items = [it for it in dlg.scene.items() if isinstance(it, QGraphicsPathItem)]
        assert len(pixmap_items) == 9
        assert len(path_items) >= 9

        # Grid dimension switching across 4x4, 6x6, 8x8
        dlg.combo_grid.setCurrentText("4x4")
        qapp.processEvents()
        assert dlg.grid_dimensions() == (4, 4)
        assert dlg.rendered_patch_count() == 16
        assert (gallery._grid_rows, gallery._grid_cols) == (4, 4)

        dlg.combo_grid.setCurrentText("6x6")
        qapp.processEvents()
        assert dlg.grid_dimensions() == (6, 6)
        assert dlg.rendered_patch_count() == 36

        dlg.combo_grid.setCurrentText("8x8")
        qapp.processEvents()
        assert dlg.grid_dimensions() == (8, 8)
        assert dlg.rendered_patch_count() == 64

        # Zoom controls (1:1, Zoom +, Zoom -, Fit Grid)
        dlg.btn_zoom_reset.click()
        qapp.processEvents()
        assert dlg.view.current_zoom() == pytest.approx(1.0, abs=1e-3)

        dlg.btn_zoom_in.click()
        qapp.processEvents()
        z_in = dlg.view.current_zoom()
        assert z_in > 1.1

        dlg.btn_zoom_out.click()
        qapp.processEvents()
        z_out = dlg.view.current_zoom()
        assert z_out < z_in

        dlg.btn_fit_grid.click()
        qapp.processEvents()
        assert dlg.view.current_zoom() > 0.0

        # Two-way sync: Target Color, Neighbor Color, Mask Width, channel color/toggle
        gallery.set_contour_style(3.0, target_hex="#FF2244", neighbor_hex="#11EE99")
        qapp.processEvents()
        assert dlg.spin_mask_width.value() == pytest.approx(3.0)
        assert "#ff2244" in dlg.btn_target_color.styleSheet().lower()
        assert "#11ee99" in dlg.btn_neighbor_color.styleSheet().lower()
        pen_hexes = {
            it.pen().color().name().lower()
            for it in dlg.scene.items()
            if isinstance(it, QGraphicsPathItem)
        }
        assert "#ff2244" in pen_hexes
        assert "#11ee99" in pen_hexes

        dlg.spin_mask_width.setValue(1.5)
        qapp.processEvents()
        assert gallery.spin_mask_width.value() == pytest.approx(1.5)

        gallery.set_channel_color("CD3", "#CC00FF")
        qapp.processEvents()
        assert "#cc00ff" in dlg._channel_swatches["CD3"].styleSheet().lower()

        prev_cd20 = bool(dlg._channel_pills["CD20"].isChecked())
        dlg._channel_pills["CD20"].click()
        qapp.processEvents()
        assert bool(gallery._channel_pills["CD20"].isChecked()) is (not prev_cd20)

        dlg.spin_mask_width.setValue(0.0)
        qapp.processEvents()
        assert gallery.spin_mask_width.value() == pytest.approx(0.0)
        assert [it for it in dlg.scene.items() if isinstance(it, QGraphicsPathItem)] == []

        # Napari viewer must stay completely untouched
        assert ctx.viewer.grid.enabled is False
        assert not any(lyr.name.startswith("HITL Gallery | ") for lyr in ctx.viewer.layers)
    finally:
        if dlg is not None:
            dlg.close()
        gallery.close()
        viewer.close()
        qapp.processEvents()


# ---------------------------------------------------------------------------
# 4. Stage 4 Decluttered Layout, Channels Menu, 5-Col Queue, Drawer & Adjudication
# ---------------------------------------------------------------------------


def test_round14_stage4_layout_channels_menu_queue_drawer_and_in_grid_adjudication(qapp, tmp_path):
    """Verify Stage 4 stay-open Channels menu, 5-col queue, collapsible drawer, and IRIS Grid actions."""
    df_cohort, cohort_prior = _make_multicore_cohort(n_cores=4, n_per_core=36, seed=202)
    masks_root = tmp_path / "iris_masks"
    for c_idx in range(4):
        cname = f"Core_{c_idx + 1}"
        img = np.zeros((5, 96, 96), dtype=np.float32)
        mask = np.zeros((96, 96), dtype=np.int32)
        for obj_num in range(1, 37):
            grid_i = (obj_num - 1) % 6
            px = int(20 + (grid_i % 3) * 24)
            py = int(20 + (grid_i // 3) * 28)
            mask[py - 5 : py + 5, px - 5 : px + 5] = obj_num
            img[0, py - 5 : py + 5, px - 5 : px + 5] = 20.0
            img[3, py - 5 : py + 5, px - 5 : px + 5] = 18.0
        tifffile.imwrite(str(tmp_path / f"{cname}_image.tiff"), img, photometric="minisblack")
        c_dir = masks_root / cname
        c_dir.mkdir(parents=True)
        tifffile.imwrite(str(c_dir / "StarDist_mask.tiff"), mask)

    viewer = napari.Viewer(show=False)
    ctx = _make_panel_ctx(
        df_cohort,
        ["DAPI", "CD3", "CD4", "CD8", "CD20", "CK"],
        viewer=viewer,
    )
    studio = HITLEnsembleStudioDialog(df=df_cohort, ctx=ctx)
    gal: Optional[SpatialPatchGalleryWidget] = None
    dlg: Optional[IRISGridDialog] = None
    try:
        assert _collect_napari_grid_hits(studio) == []

        studio.prior_widget.set_prior(cohort_prior, all_markers=list(cohort_prior.columns))
        studio.spin_min_seeds.setValue(12)
        studio._on_run_stage1_clicked()
        qapp.processEvents()

        studio.chk_outer_cv.setChecked(False)
        studio._on_run_stage2_clicked()
        qapp.processEvents()

        studio.spin_agree_thresh.setValue(0.85)
        studio.spin_top2_margin.setValue(0.95)
        studio.chk_unanimous_relief.setChecked(False)
        studio._on_run_stage3_clicked()
        qapp.processEvents()

        studio._patch_provider.set_external_folder(str(tmp_path))
        studio.show()
        studio.show_stage_tab(3)
        qapp.processEvents()

        # 1. Stay-open Channels QMenu & search filtering on standalone SpatialPatchGalleryWidget
        gal = SpatialPatchGalleryWidget(provider=studio._patch_provider, ctx=ctx)
        low_cells = studio.df_working[
            studio.df_working["confidence_level"].astype(str) == "LOW"
        ].head(18)
        gal.set_gallery_cells(
            low_cells,
            markers=["DAPI", "CD3", "CD4", "CD8", "CD20", "CK"],
            title="Stage 4 Standalone Gallery",
        )
        qapp.processEvents()
        assert isinstance(gal.channels_menu, QMenu)
        assert gal.channels_menu.isAncestorOf(gal.edit_channel_search)
        assert gal.channels_menu.isAncestorOf(gal.btn_top_channels)
        assert gal.channels_menu.isAncestorOf(gal.btn_all_channels)
        assert gal.channels_menu.isAncestorOf(gal.chk_local_contrast)
        assert len(gal._channel_pills) >= 4
        assert len(gal._channel_swatches) >= 4
        first_ch = next(iter(gal._channel_pills.keys()))
        assert gal.channels_menu.isAncestorOf(gal._channel_pills[first_ch])
        assert gal.channels_menu.isAncestorOf(gal._channel_swatches[first_ch])

        gal.edit_channel_search.setText("CD20")
        qapp.processEvents()
        assert not gal.channels_menu._row_widgets["CD20"].isHidden()
        assert gal.channels_menu._row_widgets["CD3"].isHidden()
        assert gal.channels_menu._row_widgets["CD4"].isHidden()

        gal.edit_channel_search.setText("")
        qapp.processEvents()
        assert all(not w.isHidden() for w in gal.channels_menu._row_widgets.values())

        # 2. 4-column biological default queue + rich tooltips + chk_queue_all_cols toggle
        studio.combo_queue_mode.setCurrentText("Expression Clusters")
        studio.combo_review_status.setCurrentText("Pending LOW")
        qapp.processEvents()

        assert not studio.chk_queue_all_cols.isChecked()
        assert studio.table_review_queue.columnCount() == 4
        cluster_headers = [
            studio.table_review_queue.horizontalHeaderItem(i).text() for i in range(4)
        ]
        assert cluster_headers == [
            "Cluster",
            "Marker Signature",
            "Top-2 Candidates",
            "Cells",
        ]
        cluster_tip = studio.table_review_queue.item(0, 0).toolTip()
        assert "Cluster:" in cluster_tip
        assert "Agreement:" in cluster_tip
        assert "Conflict:" in cluster_tip
        assert "Marker Summary:" in cluster_tip

        studio.chk_queue_all_cols.setChecked(True)
        qapp.processEvents()
        assert studio.table_review_queue.columnCount() == 9
        studio.chk_queue_all_cols.setChecked(False)
        qapp.processEvents()
        assert studio.table_review_queue.columnCount() == 4

        studio.combo_queue_mode.setCurrentText("Individual Cells")
        qapp.processEvents()
        assert studio.table_review_queue.columnCount() == 4
        cell_headers = [
            studio.table_review_queue.horizontalHeaderItem(i).text() for i in range(4)
        ]
        assert cell_headers == ["Top-2 Candidates", "Triage", "Sample", "Conf"]
        cell_tip = studio.table_review_queue.item(0, 0).toolTip()
        assert "cell_id:" in cell_tip
        assert "Agreement:" in cell_tip
        assert "Margin:" in cell_tip
        assert "Triage Reason:" in cell_tip

        studio.chk_queue_all_cols.setChecked(True)
        qapp.processEvents()
        assert studio.table_review_queue.columnCount() == 10
        studio.chk_queue_all_cols.setChecked(False)
        qapp.processEvents()
        assert studio.table_review_queue.columnCount() == 4

        # 3. Collapsible Retrain & Notes drawer
        assert not studio.retrain_drawer_container.isVisible()
        assert not studio.btn_retrain_drawer_toggle.isChecked()
        assert "Retrain (" in studio.btn_retrain_drawer_toggle.text()

        studio.btn_retrain_drawer_toggle.click()
        qapp.processEvents()
        assert studio.retrain_drawer_container.isVisible()
        assert studio.btn_retrain_drawer_toggle.isChecked()

        studio.btn_retrain_drawer_toggle.click()
        qapp.processEvents()
        assert not studio.retrain_drawer_container.isVisible()

        # 4a. Studio Stage 4 Canvas Patch Grid controller + Show/Exit buttons
        studio.combo_queue_mode.setCurrentText("Micro-Cluster Batches")
        qapp.processEvents()
        assert studio.table_review_queue.rowCount() >= 1
        studio._inspect_queue_row(0)
        qapp.processEvents()

        studio.btn_show_on_canvas.click()
        qapp.processEvents()
        assert studio.canvas_grid_ctrl.is_active is True
        assert studio.btn_exit_canvas_grid.isEnabled() is True
        assert len(studio.canvas_grid_ctrl.tiles) >= 1
        assert "Patch Grid - Target Contours" in [lyr.name for lyr in viewer.layers]

        studio.btn_exit_canvas_grid.click()
        qapp.processEvents()
        assert studio.canvas_grid_ctrl.is_active is False
        assert studio.btn_exit_canvas_grid.isEnabled() is False
        assert not any(lyr.name.startswith("Patch Grid - ") for lyr in viewer.layers)

        # 4b. Standalone IRISGridDialog quick adjudication with explicit callbacks
        mock_events: List[Tuple[str, List[int], str]] = []
        pheno_opts = list(cohort_prior.index)

        def _mock_accept(rows: Any) -> None:
            mock_events.append(("accept", [int(r["cell_id"]) for r in rows], ""))

        def _mock_runner_up(rows: Any) -> None:
            mock_events.append(("runner_up", [int(r["cell_id"]) for r in rows], ""))

        def _mock_unassigned(rows: Any) -> None:
            mock_events.append(("unassigned", [int(r["cell_id"]) for r in rows], ""))

        def _mock_apply(rows: Any, label: str) -> None:
            mock_events.append(("apply", [int(r["cell_id"]) for r in rows], str(label)))

        def _mock_quant(rows: Any) -> None:
            mock_events.append(("quant", [int(r["cell_id"]) for r in rows], ""))

        gal.set_adjudication_callbacks(
            accept_candidate=_mock_accept,
            assign_runner_up=_mock_runner_up,
            mark_unassigned=_mock_unassigned,
            apply_phenotype=_mock_apply,
            open_quant_profile=_mock_quant,
            phenotype_options=lambda: pheno_opts,
        )
        dlg = gal.open_in_iris_grid()
        assert isinstance(dlg, IRISGridDialog)
        dlg.show()
        qapp.processEvents()
        assert dlg.adjudication_bar.isVisible()

        row0_gal = gal.get_selected_cell_row()
        assert row0_gal is not None
        cid0_gal = int(row0_gal["cell_id"])
        dlg.btn_accept_candidate.click()
        dlg.btn_assign_runner_up.click()
        dlg.btn_mark_unassigned.click()
        dlg.combo_phenotype.setCurrentText("Custom_Novel_T")
        dlg.btn_apply_phenotype.click()
        dlg.btn_quant_profile.click()
        qapp.processEvents()

        assert [ev[0] for ev in mock_events] == [
            "accept",
            "runner_up",
            "unassigned",
            "apply",
            "quant",
        ]
        assert all(ev[1] == [cid0_gal] for ev in mock_events)
        assert mock_events[3][2] == "Custom_Novel_T"

        # 4c. Studio Stage 4 adjudication actions update df_working, Retrain (N), and AL dry-run
        studio.combo_queue_mode.setCurrentText("Individual Cells")
        qapp.processEvents()
        assert studio.table_review_queue.rowCount() >= 5

        def _selected_first_cid() -> int:
            idx = studio._selected_df_indices()[0]
            return int(studio.df_working.at[idx, "cell_id"])

        # Action A: Accept
        cid_a = _selected_first_cid()
        cand_a = str(
            studio.df_working.loc[studio.df_working["cell_id"] == cid_a, "candidate_label"].iloc[0]
        )
        studio.btn_accept_candidate.click()
        qapp.processEvents()
        rec_a = studio.df_working[studio.df_working["cell_id"] == cid_a].iloc[0]
        assert rec_a["review_status"] == "reviewed"
        assert rec_a["confidence_level"] == "HUMAN_VERIFIED"
        assert rec_a["human_label"] == cand_a
        assert rec_a["final_phenotype"] == cand_a

        # Action B: Runner-Up
        cid_b = _selected_first_cid()
        row_b = studio.df_working[studio.df_working["cell_id"] == cid_b].iloc[0]
        ru_b = studio._extract_runner_up(row_b)
        studio.btn_assign_runner_up.click()
        qapp.processEvents()
        rec_b = studio.df_working[studio.df_working["cell_id"] == cid_b].iloc[0]
        assert rec_b["review_status"] == "reviewed"
        assert rec_b["confidence_level"] == "HUMAN_VERIFIED"
        assert rec_b["human_label"] == ru_b
        assert rec_b["final_phenotype"] == ru_b

        # Action C: Unassigned
        cid_c = _selected_first_cid()
        studio.btn_mark_unassigned.click()
        qapp.processEvents()
        rec_c = studio.df_working[studio.df_working["cell_id"] == cid_c].iloc[0]
        assert rec_c["review_status"] == "reviewed"
        assert rec_c["confidence_level"] == "VERIFIED_UNASSIGNED"
        assert rec_c["human_label"] == "Unassigned"
        assert rec_c["final_phenotype"] == "Unassigned"

        # Action D: Assign ("B cells")
        cid_d = _selected_first_cid()
        studio.combo_adjudicate_label.setCurrentText("B cells")
        studio.btn_apply_review_label.click()
        qapp.processEvents()
        rec_d = studio.df_working[studio.df_working["cell_id"] == cid_d].iloc[0]
        assert rec_d["review_status"] == "reviewed"
        assert rec_d["confidence_level"] == "HUMAN_VERIFIED"
        assert rec_d["human_label"] == "B cells"
        assert rec_d["final_phenotype"] == "B cells"

        assert studio._verified_total_count >= 4
        assert f"Retrain ({studio._verified_total_count:,})" in studio.btn_retrain_drawer_toggle.text()
        assert not studio.retrain_drawer_container.isVisible()

        # 5. AL dry-run auto-expands Retrain & Notes drawer cleanly
        studio.chk_al_dry_run.setChecked(True)
        studio._on_run_al_retrain_clicked()
        qapp.processEvents()
        assert studio.retrain_drawer_container.isVisible()
        assert studio.btn_retrain_drawer_toggle.isChecked()
        assert studio.last_al_res is not None and studio.last_al_res.dry_run is True

        # Custom novel phenotype via Studio Assign
        cid_e = _selected_first_cid()
        studio.combo_adjudicate_label.setCurrentText("Custom_Novel_T")
        studio.btn_apply_review_label.click()
        qapp.processEvents()
        rec_e = studio.df_working[studio.df_working["cell_id"] == cid_e].iloc[0]
        assert rec_e["human_label"] == "Custom_Novel_T"
        assert rec_e["final_phenotype"] == "Custom_Novel_T"
        assert "Custom_Novel_T" in studio._get_adjudication_phenotype_options()
    finally:
        if dlg is not None:
            dlg.close()
        if gal is not None:
            gal.close()
        studio.close()
        viewer.close()
        qapp.processEvents()
