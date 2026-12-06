"""Consolidated tests for IrisDataAdapter, IrisPhenotypeMapper, leak-column filtering, sparse mask IDs, and 41-col Excel reload."""
from __future__ import annotations

import sys
import types
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Tuple
from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import pytest
from qtpy.QtWidgets import QComboBox

from iris_phenotyper.hitl_ensemble.schema_bridge import (
    detect_available_markers,
    load_prior_marker_info,
)
from iris_viewer.core.context import AppContext
from iris_viewer.core.state import ViewerAppState
from iris_viewer.io.data_adapter import IrisDataAdapter, IrisPhenotypeMapper
from iris_viewer.widgets.phenotyping.ensemble_inspector_widgets import (
    resolve_patch_mask_and_target_id,
)
from iris_viewer.widgets.phenotyping.panel import PhenotyperPanelWidget

_MARKERS_17_ORDER_A: Tuple[str, ...] = (
    "DAPI",
    "TRITC",
    "Cy5",
    "CD3",
    "FoxP3",
    "CD4",
    "CD8",
    "CD20",
    "CD56",
    "CD11c",
    "CD68",
    "aSMA",
    "PD-L1",
    "CD45",
    "PD-1",
    "CK",
    "Ki67",
)
_MORPH_7_COLS: Tuple[str, ...] = (
    "area",
    "dilated_area",
    "annular_area",
    "circularity",
    "sphericity",
    "eccentricity",
    "elongation",
)
_PRIOR_12_CELL_TYPES: Tuple[str, ...] = (
    "aSMA+ cells",
    "Epithelial cells",
    "PD-L1+ Tumour cells",
    "B cells",
    "CD56+ cells",
    "CD11c+ cells",
    "Macrophages",
    "CD4+ T cells",
    "CD8+ T cells",
    "PD1+ CD8+ T cells",
    "Other T cells",
    "Other Immune cells",
)
_APPENDED_12_COLS: Tuple[str, ...] = (
    "HITLEnsemble",
    "HITLEnsemble_OpenWorld",
    "HITLEnsemble_PriorOnly",
    "HITLEnsemble_Confidence",
    "MAPS",
    "MAPS_Confidence",
    "STELLAR",
    "STELLAR_Confidence",
    "ASTIR",
    "ASTIR_Confidence",
    "Nimbus",
    "Nimbus_Confidence",
)


def test_iris_phenotype_mapper_resolve_ids_vectorized_and_dilation_fallback():
    """Verify IrisPhenotypeMapper.resolve_ids handles direct lookup, 3x3 window dilation fallback, and out-of-bounds."""
    # Create a 20x20 label mask with cell 101 at (5, 5) and cell 102 at (15, 15)
    mask = np.zeros((20, 20), dtype=np.int32)
    mask[5:8, 5:8] = 101
    mask[15:18, 15:18] = 102

    df = pd.DataFrame({
        "Pos_X": [6.0, 4.0, 16.0, -5.0, 100.0, "invalid"],
        "Pos_Y": [6.0, 5.0, 16.0, 10.0, 10.0, 5.0],
        "cell_type": ["Tumor", "Tumor", "Stroma", "Immune", "Immune", "Other"],
    })

    mapper = IrisPhenotypeMapper(mask=mask, df=df, target_col="cell_type")
    resolved_df = mapper.resolve_ids()

    assert "ObjectNumber" in resolved_df.columns
    # Row 0: Direct hit at (6, 6) -> 101
    assert resolved_df.loc[0, "ObjectNumber"] == 101
    # Row 1: Centroid at (4, 5) is 1 px to the left of mask[5:8, 5:8], 3x3 window hits 101
    assert resolved_df.loc[1, "ObjectNumber"] == 101
    # Row 2: Direct hit at (16, 16) -> 102
    assert resolved_df.loc[2, "ObjectNumber"] == 102
    # Row 3, 4, 5: Out of bounds or invalid -> 0
    assert resolved_df.loc[3, "ObjectNumber"] == 0
    assert resolved_df.loc[4, "ObjectNumber"] == 0
    assert resolved_df.loc[5, "ObjectNumber"] == 0


def test_iris_phenotype_mapper_get_masks_by_type_categorical_lut():
    """Verify IrisPhenotypeMapper.get_masks_by_type produces accurate binary masks via fast categorical LUT."""
    h, w = 30, 30
    mask = np.zeros((h, w), dtype=np.int32)
    # Cells 1 and 2 are Tumor; Cell 3 is Stroma
    mask[2:5, 2:5] = 1
    mask[8:12, 8:12] = 2
    mask[20:25, 20:25] = 3

    df = pd.DataFrame({
        "ObjectNumber": [1, 2, 3],
        "cell_type": ["Tumor", "Tumor", "Stroma"],
    })

    mapper = IrisPhenotypeMapper(mask=mask, df=df, target_col="cell_type")
    type_masks = mapper.get_masks_by_type()

    assert "Tumor" in type_masks
    assert "Stroma" in type_masks

    tumor_mask, _ = type_masks["Tumor"]
    stroma_mask, _ = type_masks["Stroma"]

    # Tumor should have pixels from cell 1 (3x3 = 9) and cell 2 (4x4 = 16) = 25 pixels
    assert np.sum(tumor_mask) == 25
    assert np.all(tumor_mask[2:5, 2:5] == 1)
    assert np.all(tumor_mask[8:12, 8:12] == 1)
    assert np.all(tumor_mask[20:25, 20:25] == 0)

    # Stroma should have pixels from cell 3 (5x5 = 25 pixels)
    assert np.sum(stroma_mask) == 25
    assert np.all(stroma_mask[20:25, 20:25] == 1)
    assert np.all(stroma_mask[2:5, 2:5] == 0)


def test_iris_data_adapter_canonical_coordinates_and_sample_extraction(tmp_path):
    """Verify IrisDataAdapter produces canonical Pos_X, Pos_Y and per_sample slices."""
    csv_file = tmp_path / "annotations.csv"
    raw_df = pd.DataFrame({
        "Image": ["sample_1.tiff", "sample_1.tiff", "sample_2.tiff"],
        "ObjectNumber": [1, 2, 3],
        "Centroid_X": [15.5, 25.5, 35.5],
        "Centroid_Y": [10.0, 20.0, 30.0],
        "cell_type": ["B_cell", "T_cell", "Tumor"],
        "CD3": [100.0, 200.0, 50.0],
    })
    raw_df.to_csv(csv_file, index=False)

    adapter = IrisDataAdapter.from_file(csv_file)
    norm = adapter.normalised

    # Canonical columns standardisation
    assert "Pos_X" in norm.columns
    assert "Pos_Y" in norm.columns
    assert "ObjectNumber" in norm.columns
    assert "cell_type" in norm.columns
    assert list(norm["Pos_X"]) == [15.5, 25.5, 35.5]
    assert list(norm["Pos_Y"]) == [10.0, 20.0, 30.0]

    # Sample slicing
    samples = adapter.per_sample()
    assert "sample_1" in samples
    assert "sample_2" in samples
    assert len(samples["sample_1"]) == 2
    assert len(samples["sample_2"]) == 1


def _make_phenotyper_ctx(
    df: pd.DataFrame,
    markers: List[str],
    *,
    img: np.ndarray | None = None,
    mask: np.ndarray | None = None,
    sample_name: str = "Core_01",
    ref_cols: List[str] | None = None,
) -> AppContext:
    """Create a lightweight AppContext matching PhenotyperPanelWidget expectations."""
    state = ViewerAppState()
    state.features_df = df
    state.master_df = df.copy()
    state.current_mapped_df = df.copy()
    state.markers = list(markers)
    state.raw_image = img
    state.current_mask = mask
    state.current_sample_name = sample_name
    if sample_name:
        state.resolved_dfs = {sample_name: df.copy()}

    combo_ref = QComboBox()
    combo_ref.addItems(ref_cols or ["Ref_CellType"])
    cw = SimpleNamespace(combo_ref=combo_ref)
    return AppContext(state=state, control_widget=cw)



def _make_round18_leak_schema_df() -> pd.DataFrame:
    """Create a synthetic DataFrame containing biological, technical, and leak columns."""
    return pd.DataFrame(
        {
            "file": ["Core_01", "Core_01", "Core_02", "Core_02"],
            "voron_x": [10.0, 20.0, 30.0, 40.0],
            "voron_y": [15.0, 25.0, 35.0, 45.0],
            "area": [100.0, 120.0, 110.0, 130.0],
            "dilated_area": [180.0, 200.0, 190.0, 210.0],
            "annular_area": [80.0, 80.0, 80.0, 80.0],
            "nuclear_area": [50.0, 60.0, 55.0, 65.0],
            "cyto_area": [50.0, 60.0, 55.0, 65.0],
            "DNA_Amount": [500.0, 600.0, 550.0, 650.0],
            "integrated_dna": [510.0, 610.0, 560.0, 660.0],
            "circularity": [0.85, 0.86, 0.87, 0.88],
            "sphericity": [0.90, 0.91, 0.92, 0.93],
            "elongation": [1.1, 1.2, 1.1, 1.3],
            "roundness": [0.8, 0.85, 0.82, 0.88],
            "CD3": [5.0, 0.2, 5.5, 0.1],
            "CD4": [4.5, 0.1, 4.8, 0.2],
            "CK_mean": [0.1, 8.0, 0.2, 8.5],
            "DNA_Amount_mean": [500.0, 600.0, 550.0, 650.0],
        }
    )


def _make_round18_synth_prior_excel(tmp_path: Path) -> Path:
    """Create a synthetic multi-sheet prior Excel workbook."""
    synth_xlsx = tmp_path / "synth_prior.xlsx"
    df_func = pd.DataFrame(
        {
            "CellTypes": ["Other CD45+ cells", "Other Immune cells"],
            "CD45": [1.0, 1.0],
            "CD3": [np.nan, 0.0],
            "CD4": [np.nan, 0.0],
        }
    )
    df_lin = pd.DataFrame(
        {
            "CellTypes": ["CD4+ T cells", "CD4+ T cells", "B cells"],
            "CD45": [1.0, 1.0, 1.0],
            "CD3": [0.0, 1.0, 0.0],
            "CD4": [1.0, 1.0, 0.0],
            "CD20": [0.0, 0.0, 1.0],
        }
    )
    with pd.ExcelWriter(synth_xlsx, engine="openpyxl") as writer:
        df_func.to_excel(writer, sheet_name="functional", index=False)
        df_lin.to_excel(writer, sheet_name="lineage", index=False)
    return synth_xlsx


def _make_round18_sparse_mask() -> Tuple[int, int, np.ndarray]:
    """Build a (2, 120, 120) sparse-ID mask with a distractor ID=1 cell."""
    h, w = 120, 120
    msk_2ch = np.zeros((2, h, w), dtype=np.int32)
    # Distractor cell with ID 1 at top-left (16, 16) to trigger regenerated cell_id collision
    msk_2ch[0, 12:20, 12:20] = 1
    msk_2ch[1, 9:23, 9:23] = 1
    msk_2ch[1, 12:20, 12:20] = 0

    # Three sparse-ID cells with nuclear core [ch0] + annular cyto ring [ch1] (0 inside nucleus)
    sparse_cells = [
        (7282, 40, 40),
        (9105, 40, 82),
        (15040, 84, 60),
    ]
    for cid, cy, cx in sparse_cells:
        msk_2ch[0, cy - 4 : cy + 4, cx - 4 : cx + 4] = cid
        msk_2ch[1, cy - 8 : cy + 8, cx - 8 : cx + 8] = cid
        msk_2ch[1, cy - 4 : cy + 4, cx - 4 : cx + 4] = 0
    return h, w, msk_2ch


def test_round18_schema_leak_exclusion_and_prior_excel_loading(qapp, tmp_path, iris_test_dir):
    """Verify leak-column filtering across HITL/panel and Excel prior loading."""
    # A. Schema leak filtering
    df = _make_round18_leak_schema_df()

    detected = detect_available_markers(df)
    assert detected == ["CD3", "CD4", "CK"]

    for leak_col in (
        "dilated_area",
        "annular_area",
        "nuclear_area",
        "cyto_area",
        "DNA_Amount",
        "integrated_dna",
        "voron_x",
        "voron_y",
        "circularity",
        "sphericity",
        "elongation",
        "roundness",
    ):
        assert PhenotyperPanelWidget._is_technical_channel(leak_col) is True
    for bio_col in ("CD3", "CD4", "CK", "PD-L1", "FoxP3"):
        assert PhenotyperPanelWidget._is_technical_channel(bio_col) is False

    # B. Synthetic multi-sheet prior Excel ("functional" first, "lineage" second + duplicate index)
    synth_xlsx = _make_round18_synth_prior_excel(tmp_path)

    synth_prior = load_prior_marker_info(synth_xlsx)
    assert not synth_prior.index.has_duplicates
    assert list(synth_prior.index) == ["CD4+ T cells", "B cells"]
    assert "Other CD45+ cells" not in synth_prior.index
    # Duplicate kept last -> CD3 == 1.0
    assert float(synth_prior.loc["CD4+ T cells", "CD3"]) == 1.0

    # C. Real read-only IRIS_Test prior_marker_info.xlsx
    real_prior_xlsx = iris_test_dir / "prior_marker_info.xlsx"
    if real_prior_xlsx.is_file():
        real_prior = load_prior_marker_info(real_prior_xlsx)
        assert real_prior.shape == (12, 12)
        assert not real_prior.index.has_duplicates
        assert "Other CD45+ cells" not in real_prior.index
        assert "Other T cells" in real_prior.index
        assert "Other Immune cells" in real_prior.index
        assert "Epithelial cells" in real_prior.index

    # D. Cluster marker check-state exclusion
    ctx = _make_phenotyper_ctx(df, ["CD3", "CD4", "CK", "DNA_Amount", "dilated_area", "voron_x"])
    panel = PhenotyperPanelWidget(ctx=ctx)
    try:
        panel.set_data(
            df=df,
            markers=["CD3", "CD4", "CK", "DNA_Amount", "dilated_area", "voron_x"],
        )

        # Technical/leak channels stay unchecked in clustering marker list
        checked_m = set(panel._get_checked_clustering_markers())
        assert "CD3" in checked_m and "CD4" in checked_m and "CK" in checked_m
        assert "DNA_Amount" not in checked_m
        assert "dilated_area" not in checked_m
        assert "voron_x" not in checked_m
    finally:
        panel.close()
        qapp.processEvents()


@pytest.mark.external_phenotyper
def test_round18_external_phenotyper_schema_and_prior_loading(qapp, tmp_path, iris_test_dir):
    """Verify leak-column filtering and Excel prior loading across MAPS, STELLAR, and ASTIR."""
    from iris_phenotyper.astir.pipeline import normalize_marker_config
    from iris_phenotyper.maps import MAPSPhenotyper
    from iris_phenotyper.stellar import STELLARPhenotyper

    df = _make_round18_leak_schema_df()
    clean_df = df.drop(columns=["CK_mean", "DNA_Amount_mean"]).assign(CK=[0.1, 8.0, 0.2, 8.5])

    maps_feats = MAPSPhenotyper(include_cell_size=True)._detect_feature_columns(clean_df)
    assert set(maps_feats) == {"CD3", "CD4", "CK", "area"}

    stellar_feats = STELLARPhenotyper()._resolve_feature_cols(clean_df, target_df=clean_df)
    assert stellar_feats == ["CD3", "CD4", "CK"]

    synth_xlsx = _make_round18_synth_prior_excel(tmp_path)
    synth_prior = load_prior_marker_info(synth_xlsx)

    ct_synth, st_synth, hi_synth = normalize_marker_config(synth_xlsx)
    assert st_synth is None and hi_synth is None
    assert ct_synth == {"CD4+ T cells": ["CD45", "CD3", "CD4"], "B cells": ["CD45", "CD20"]}

    ct_df_norm, _, _ = normalize_marker_config(synth_prior)
    assert ct_df_norm == ct_synth

    real_prior_xlsx = iris_test_dir / "prior_marker_info.xlsx"
    if real_prior_xlsx.is_file():
        ct_real, _, _ = normalize_marker_config(real_prior_xlsx)
        assert ct_real is not None and len(ct_real) == 12
        assert set(["CD3", "CD8", "PD-1"]).issubset(set(ct_real["PD1+ CD8+ T cells"]))

    ctx = _make_phenotyper_ctx(df, ["CD3", "CD4", "CK", "DNA_Amount", "dilated_area", "voron_x"])
    panel = PhenotyperPanelWidget(ctx=ctx)
    try:
        panel.set_data(
            df=df,
            markers=["CD3", "CD4", "CK", "DNA_Amount", "dilated_area", "voron_x"],
        )
        assert panel.btn_load_astir_yaml.text() == "Load Marker Config"
        assert panel.btn_nimbus_load_rules.text() == "Load Rules"

        target_xlsx = real_prior_xlsx if real_prior_xlsx.is_file() else synth_xlsx
        expected_n = 12 if real_prior_xlsx.is_file() else 2
        loaded_panel = panel.load_astir_yaml(str(target_xlsx))
        assert len(loaded_panel.rules) == expected_n
        assert panel.edit_astir_yaml.text() == str(target_xlsx)
        assert panel.edit_nimbus_rules.text() == str(target_xlsx)
        assert f"{expected_n} cell types" in panel.lbl_astir_yaml_summary.text()
    finally:
        panel.close()
        qapp.processEvents()


def test_round18_sparse_mask_id_resolution_and_patch_collision_guard():
    """Verify sparse-ID (2, H, W) mask resolution, alignment, and collision guard."""
    h, w, msk_2ch = _make_round18_sparse_mask()

    # 1. Direct _resolve_fov_mask_ids_for_rows on (2, H, W) with colliding cell_id=[1,2,3] & offset
    sub_df = pd.DataFrame(
        {
            "cell_id": [1, 2, 3],
            "voron_x": [40.0, 82.0, 69.0],  # 3rd point sits 1 px outside cyto ring (6px snap)
            "voron_y": [40.0, 40.0, 84.0],
        }
    )
    resolved_ids = PhenotyperPanelWidget._resolve_fov_mask_ids_for_rows(sub_df, msk_2ch)
    np.testing.assert_array_equal(resolved_ids, np.array([7282, 9105, 15040], dtype=np.int64))

    # Even when cell_id happens to overlap >50% with mask IDs (1 exists, 2/3 at far corner)
    msk_collide = msk_2ch.copy()
    msk_collide[0, 100:106, 10:16] = 2
    msk_collide[0, 100:106, 24:30] = 3
    resolved_collide = PhenotyperPanelWidget._resolve_fov_mask_ids_for_rows(sub_df, msk_collide)
    np.testing.assert_array_equal(resolved_collide, np.array([7282, 9105, 15040], dtype=np.int64))

    # 2. _align_series_to_mask using msk_2d=(2, H, W) maps sparse IDs cleanly onto rows
    pred_series = pd.Series(
        ["CD4+ T cells", "B cells", "Epithelial cells"],
        index=pd.Index([7282, 9105, 15040], dtype=np.int64),
    )
    aligned = PhenotyperPanelWidget._align_series_to_mask(
        sub_df, np.ones(3, dtype=bool), pred_series, "Unassigned", msk_2d=msk_2ch
    )
    assert list(aligned) == ["CD4+ T cells", "B cells", "Epithelial cells"]

    # 3. resolve_patch_mask_and_target_id collision guard (neighbor ID=1 vs center sparse ID=7282)
    # Crop centered on (40, 40) with radius=32 contains BOTH (40, 40) ID=7282 and (16, 16) ID=1!
    sub_mask, target_id, _ = resolve_patch_mask_and_target_id(
        msk_2ch,
        pos_x=40.0,
        pos_y=40.0,
        radius=32,
        h=h,
        w=w,
        target_cell_id=1,
        max_snap_px=6.0,
    )
    assert sub_mask is not None
    assert target_id == 7282

    # When target_cell_id matches a nearby cell within snap_limit (2 px offset), it keeps cand_id
    _, target_snap, _ = resolve_patch_mask_and_target_id(
        msk_2ch,
        pos_x=49.0,  # 1 px outside cell 7282's cyto edge (x=48)
        pos_y=40.0,
        radius=32,
        h=h,
        w=w,
        target_cell_id=7282,
        max_snap_px=6.0,
    )
    assert target_snap == 7282


@pytest.mark.external_phenotyper
def test_round18_external_cellsighter_and_nimbus_sparse_mask_alignment(qapp, monkeypatch):
    """Verify end-to-end CellSighter & Nimbus sparse (2, H, W) pipeline alignment without ObjectNumber."""
    h, w, msk_2ch = _make_round18_sparse_mask()

    rng = np.random.default_rng(1805)
    img = rng.uniform(0.1, 0.5, size=(3, h, w)).astype(np.float32)
    df_fov = pd.DataFrame(
        {
            "file": ["Core_Sparse"] * 3,
            "voron_x": [40.0, 82.0, 60.0],
            "voron_y": [40.0, 40.0, 84.0],
            "CD3": [8.0, 0.2, 0.2],
            "CD20": [0.2, 9.0, 0.2],
            "CK": [0.2, 0.2, 10.0],
            "Ref_CellType": ["T cells", "B cells", "Epithelial cells"],
        }
    )

    captured_lbl_dicts: List[Dict[int, str]] = []

    class _MockCellSighter:
        def __init__(self, **_kw):
            pass

        def fit(self, images, masks, labels, **_kw):
            captured_lbl_dicts.extend(labels)

        def predict(self, image, mask, **_kw):
            idx = pd.Index([7282, 9105, 15040], dtype=np.int64)
            return SimpleNamespace(
                labels=pd.Series(["T cells", "B cells", "Epithelial cells"], index=idx),
                confidence=pd.Series([0.95, 0.92, 0.98], index=idx),
            )

    fake_cs_mod = types.ModuleType("iris_phenotyper.cellsighter")
    fake_cs_mod.CellSighterPhenotyper = _MockCellSighter
    monkeypatch.setitem(sys.modules, "iris_phenotyper.cellsighter", fake_cs_mod)

    torch = pytest.importorskip("torch")

    from iris_phenotyper.nimbus.pipeline import _get_unet_classes

    tiny_unet = _get_unet_classes()["NimbusUNet"](filters_root=8, padding="reflect").eval()
    monkeypatch.setattr(
        "iris_phenotyper.nimbus.pipeline.load_nimbus_model",
        lambda **_kwargs: (tiny_unet, torch.device("cpu"), None),
    )

    markers = ["CD3", "CD20", "CK"]
    ctx = _make_phenotyper_ctx(
        df_fov,
        markers,
        img=img,
        mask=msk_2ch,
        sample_name="Core_Sparse",
        ref_cols=["Ref_CellType"],
    )
    ctx.state.get_active_masks = MagicMock(return_value=(msk_2ch[0], msk_2ch[1]))

    panel = PhenotyperPanelWidget(ctx=ctx)
    try:
        panel.set_data(df=df_fov, markers=markers)
        panel.combo_cs_mode.setCurrentText("Train on Reference Column")
        panel.combo_cs_ref_col.setCurrentText("Ref_CellType")
        panel._run_cellsighter()

        assert len(captured_lbl_dicts) == 1
        assert captured_lbl_dicts[0] == {
            7282: "T cells",
            9105: "B cells",
            15040: "Epithelial cells",
        }
        assert list(df_fov["CellSighter_CellType"]) == ["T cells", "B cells", "Epithelial cells"]
        assert df_fov["CellSighter_CellType_Confidence"].notna().all()

        panel.chk_nimbus_tta.setChecked(False)
        panel.combo_nimbus_mode.setCurrentText("Panel Marker Rules")
        panel._run_nimbus()
        assert not panel.lbl_nimbus_status.text().startswith("Nimbus error")
        assert "Nimbus_CellType" in df_fov.columns
        for m in markers:
            pos_col = f"{m}_nimbus_positivity"
            assert pos_col in df_fov.columns
            assert df_fov[pos_col].notna().all()
    finally:
        panel.close()
        qapp.processEvents()


def _make_synthetic_41col_df(n_rows: int = 24, seed: int = 20) -> pd.DataFrame:
    """Build a synthetic DataFrame matching the 41-col Round 20 Excel schema."""
    rng = np.random.default_rng(seed)
    data: Dict[str, Any] = {
        "file": [f"A1_r1c{(i % 3) + 1}_ALL_NM" for i in range(n_rows)],
        "voron_x": rng.uniform(10.0, 500.0, size=n_rows),
        "voron_y": rng.uniform(10.0, 500.0, size=n_rows),
        "GROUP": [
            _PRIOR_12_CELL_TYPES[i % len(_PRIOR_12_CELL_TYPES)]
            if i % 5 != 0
            else "Unassigned"
            for i in range(n_rows)
        ],
    }
    for m in _MARKERS_17_ORDER_A:
        data[m] = rng.uniform(0.0, 30.0, size=n_rows)
    data["area"] = rng.uniform(60.0, 140.0, size=n_rows)
    data["dilated_area"] = data["area"] + rng.uniform(15.0, 40.0, size=n_rows)
    data["annular_area"] = data["dilated_area"] - data["area"]
    data["DNA_Amount"] = rng.uniform(100.0, 500.0, size=n_rows)
    data["circularity"] = rng.uniform(0.5, 0.98, size=n_rows)
    data["sphericity"] = rng.uniform(0.6, 0.95, size=n_rows)
    data["eccentricity"] = rng.uniform(0.1, 0.85, size=n_rows)
    data["elongation"] = rng.uniform(1.0, 2.2, size=n_rows)

    phenos = [
        "CD4+ T cells" if i % 2 == 0 else "Epithelial cells" for i in range(n_rows)
    ]
    data["HITLEnsemble"] = phenos
    data["HITLEnsemble_OpenWorld"] = [
        "Unassigned" if i == 3 else p for i, p in enumerate(phenos)
    ]
    data["HITLEnsemble_PriorOnly"] = phenos
    data["HITLEnsemble_Confidence"] = [
        "HIGH" if i % 3 != 0 else "LOW" for i in range(n_rows)
    ]
    data["MAPS"] = phenos
    data["MAPS_Confidence"] = rng.uniform(0.6, 0.99, size=n_rows)
    data["STELLAR"] = phenos
    data["STELLAR_Confidence"] = rng.uniform(0.6, 0.99, size=n_rows)
    data["ASTIR"] = phenos
    data["ASTIR_Confidence"] = rng.uniform(0.5, 0.95, size=n_rows)
    data["Nimbus"] = [
        np.nan if data["file"][i] == "A1_r1c1_ALL_NM" else phenos[i]
        for i in range(n_rows)
    ]
    data["Nimbus_Confidence"] = [
        np.nan if data["file"][i] == "A1_r1c1_ALL_NM" else float(rng.uniform(0.5, 0.95))
        for i in range(n_rows)
    ]
    df = pd.DataFrame(data)
    assert df.shape == (n_rows, 41)
    return df


def test_round20_iris_data_adapter_41col_excel_reload(tmp_path: Path) -> None:
    """Verify IrisDataAdapter reloads 41-col + boolean/positivity Excel with strictly 17 markers."""
    df_41 = _make_synthetic_41col_df(n_rows=30, seed=2001)
    xlsx_41 = tmp_path / "synthetic_41col.xlsx"
    summary_df = pd.DataFrame({"Method": ["HITLEnsemble"], "Accuracy": [0.996]})
    with pd.ExcelWriter(xlsx_41, engine="openpyxl") as writer:
        df_41.to_excel(writer, sheet_name="Sheet1", index=False)
        summary_df.to_excel(writer, sheet_name="Metrics_Summary", index=False)

    adapter_default = IrisDataAdapter.from_file(xlsx_41)
    adapter_named = IrisDataAdapter.from_file(xlsx_41, sheet_name="Sheet1")

    for adapter in (adapter_default, adapter_named):
        assert len(adapter.markers) == 17
        assert adapter.markers == list(_MARKERS_17_ORDER_A)
        assert set(adapter.morph_cols) == set(_MORPH_7_COLS)
        for col in (
            "GROUP",
            "cell_type",
            "Image",
            "Pos_X",
            "Pos_Y",
            *_APPENDED_12_COLS,
        ):
            assert col in adapter.normalised.columns
        for bad in (
            *_MORPH_7_COLS,
            *_APPENDED_12_COLS,
            "DNA_Amount",
            "file",
            "voron_x",
            "voron_y",
            "GROUP",
        ):
            assert bad not in adapter.markers

    # Extended hardening check: boolean IsLowConf, *_nimbus_positivity, *_prob, integrated_dna
    df_ext = df_41.copy()
    df_ext["IsLowConf"] = [i % 4 == 0 for i in range(len(df_ext))]
    df_ext["is_novel"] = [i % 7 == 0 for i in range(len(df_ext))]
    df_ext["CD3_nimbus_positivity"] = np.linspace(0.05, 0.95, len(df_ext))
    df_ext["nimbus_pos_CD4"] = np.linspace(0.10, 0.90, len(df_ext))
    df_ext["CD8_prob"] = np.linspace(0.01, 0.99, len(df_ext))
    df_ext["HITLEnsemble_Confidence"] = np.linspace(0.4, 0.99, len(df_ext))
    df_ext["integrated_dna"] = np.linspace(100.0, 400.0, len(df_ext))
    df_ext["triage_reason"] = "high_confidence_consensus"
    df_ext["eval_split"] = "fold_0"

    xlsx_ext = tmp_path / "synthetic_41col_extended.xlsx"
    with pd.ExcelWriter(xlsx_ext, engine="openpyxl") as writer:
        df_ext.to_excel(writer, sheet_name="Sheet1", index=False)
        summary_df.to_excel(writer, sheet_name="Metrics_Summary", index=False)

    adapter_ext = IrisDataAdapter.from_file(xlsx_ext)
    assert adapter_ext.markers == list(_MARKERS_17_ORDER_A)
    assert len(adapter_ext.markers) == 17

    df_ext_sb = df_ext.drop(columns=["CD8_prob"]).copy()
    df_ext_sb["prob_CD8"] = np.linspace(0.01, 0.99, len(df_ext_sb))
    assert detect_available_markers(df_ext_sb) == list(_MARKERS_17_ORDER_A)
    for col in ("HITLEnsemble", "HITLEnsemble_OpenWorld", "HITLEnsemble_PriorOnly", "IsLowConf"):
        assert col in adapter_ext.normalised.columns

