"""Regression tests for condensed HITL exports, tissue classifiers, and sequential segmentation."""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Tuple

import dask
import dask.array as da
import matplotlib.colors as mcolors
import numpy as np
import pandas as pd
import pytest
from qtpy.QtWidgets import QMessageBox
from scipy.ndimage import distance_transform_edt
from scipy.ndimage import label as cc_label
from skimage.segmentation import watershed

from iris_analyzer.density import generate_intensity_tissue_mask_and_polygons
from iris_analyzer.neighborhoods import MovingWindowCNResult
from iris_analyzer.widgets import CellularNeighborhoodsWidget
from iris_analyzer.widgets.density_widget import GEOMETRY_VORONOI
from iris_analyzer.widgets.neighborhoods_widget import OVERLAY_DISCRETE
from iris_phenotyper.hitl_ensemble import (
    CONDENSED_HITL_EXPORT_COLUMNS,
    build_condensed_hitl_export_df,
    build_hitl_summary_sheet_df,
    export_condensed_hitl_table,
)
from iris_viewer.app.services.boundary_service import BoundaryService
from iris_viewer.core.context import AppContext
from iris_viewer.core.state import ViewerAppState
from iris_viewer.engine.artifact_qc import (
    ArtifactAnnotation,
    RegionClassSpec,
    filter_masks_by_exclusion,
    load_artifact_classifier,
    predict_artifact_regions,
    save_artifact_classifier,
    train_artifact_classifier,
)
from iris_viewer.engine.feature_extraction import extract_cell_features
from iris_viewer.engine.pipeline import (
    SegmentationSequence,
    SegmentationStep,
    _precompute_sequence_norm_limits,
    execute_group_sync,
)
from iris_viewer.engine.segmentation.base import SegmentationBackend
from iris_viewer.widgets.phenotyping import PhenotyperPanelWidget

_RAW_17_MARKERS: Tuple[str, ...] = (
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

_RAW_8_MORPH_COLS: Tuple[str, ...] = (
    "area",
    "dilated_area",
    "annular_area",
    "DNA_Amount",
    "circularity",
    "sphericity",
    "eccentricity",
    "elongation",
)


class _MockLayerList(list):
    """Lightweight Napari-compatible layer list supporting string name lookup and membership."""

    def __contains__(self, item: object) -> bool:
        if isinstance(item, str):
            return any(getattr(lyr, "name", None) == item for lyr in self)
        return super().__contains__(item)

    def __getitem__(self, key: Any) -> Any:
        if isinstance(key, str):
            for lyr in self:
                if getattr(lyr, "name", None) == key:
                    return lyr
            raise KeyError(key)
        return super().__getitem__(key)


class _MockViewer:
    """Minimal headless viewer stub for Voronoi raster and boundary service tests."""

    def __init__(self) -> None:
        self.layers = _MockLayerList()

    def add_labels(self, data: np.ndarray, **kwargs: Any) -> SimpleNamespace:
        lyr = SimpleNamespace(
            data=data,
            name=kwargs.get("name", "Labels"),
            opacity=kwargs.get("opacity", 1.0),
            visible=kwargs.get("visible", True),
            scale=kwargs.get("scale", (1.0, 1.0)),
            translate=kwargs.get("translate", (0.0, 0.0)),
            colormap=kwargs.get("colormap"),
            color=kwargs.get("color"),
            contour=0,
            selected_label=0,
            metadata=dict(kwargs.get("metadata") or {}),
            events=None,
        )
        self.layers.append(lyr)
        return lyr

    def add_shapes(self, data: Any, **kwargs: Any) -> SimpleNamespace:
        lyr = SimpleNamespace(
            data=data,
            shape_type=kwargs.get("shape_type", "polygon"),
            name=kwargs.get("name", "Shapes"),
            opacity=kwargs.get("opacity", 0.5),
            visible=kwargs.get("visible", True),
            scale=kwargs.get("scale", (1.0, 1.0)),
            translate=kwargs.get("translate", (0.0, 0.0)),
            metadata=dict(kwargs.get("metadata") or {}),
            events=None,
        )
        self.layers.append(lyr)
        return lyr


def _build_raw_29col_df(n_rows: int = 20) -> pd.DataFrame:
    rng = np.random.default_rng(101)
    groups = [
        "CD8+ T cells"
        if i % 4 == 0
        else ("Epithelial cells" if i % 4 == 1 else ("Macrophages" if i % 4 == 2 else "Unassigned"))
        for i in range(n_rows)
    ]
    cols: Dict[str, Any] = {
        "file": [f"Core_r1c{(i % 2) + 1}" for i in range(n_rows)],
        "voron_x": rng.uniform(15.0, 480.0, size=n_rows),
        "voron_y": rng.uniform(25.0, 510.0, size=n_rows),
        "GROUP": groups,
    }
    for marker in _RAW_17_MARKERS:
        cols[marker] = rng.uniform(1.0, 120.0, size=n_rows)
    cols["area"] = rng.uniform(75.0, 180.0, size=n_rows)
    cols["dilated_area"] = cols["area"] + rng.uniform(20.0, 55.0, size=n_rows)
    cols["annular_area"] = cols["dilated_area"] - cols["area"]
    cols["DNA_Amount"] = rng.uniform(200.0, 900.0, size=n_rows)
    cols["circularity"] = rng.uniform(0.55, 0.96, size=n_rows)
    cols["sphericity"] = rng.uniform(0.60, 0.94, size=n_rows)
    cols["eccentricity"] = rng.uniform(0.12, 0.82, size=n_rows)
    cols["elongation"] = rng.uniform(1.02, 2.15, size=n_rows)
    df = pd.DataFrame(cols)
    assert df.shape == (n_rows, 29)
    return df


def test_condensed_hitl_exporter_group_summary_final_phenotype_and_voronoi_raster_colors(
    qapp: Any,
    tmp_path: Path,
) -> None:
    """Verify 37-col condensed HITL export, GROUP summary, final_phenotype priority, and >15k Voronoi colors."""
    raw_df = _build_raw_29col_df(n_rows=20)
    expected_29 = list(raw_df.columns)
    assert expected_29[:7] == ["file", "voron_x", "voron_y", "GROUP", "DAPI", "TRITC", "Cy5"]
    assert expected_29[-8:] == list(_RAW_8_MORPH_COLS)
    assert len(CONDENSED_HITL_EXPORT_COLUMNS) == 8

    df_working = raw_df.copy()
    df_working["_source_row_idx"] = np.arange(len(raw_df), dtype=np.int64)
    df_working["voron_x_px"] = df_working["voron_x"] * 2.0
    df_working["voron_y_px"] = df_working["voron_y"] * 2.0
    df_working["area_px2"] = df_working["area"]
    df_working["area_um2"] = df_working["area"] * 0.25
    df_working["prior_z::CD8"] = np.linspace(-1.0, 2.5, len(raw_df))
    df_working["prior_prob::CD8+ T cells"] = np.linspace(0.1, 0.95, len(raw_df))
    df_working["prior_sim::Epithelial cells"] = np.linspace(0.05, 0.85, len(raw_df))
    df_working["raw::DAPI"] = df_working["DAPI"].to_numpy()
    df_working["sim_Macrophages"] = np.linspace(0.2, 0.8, len(raw_df))
    df_working["pred_lightgbm"] = ["CD8+ T cells"] * len(raw_df)

    stage3_labels = [
        "Epithelial cells" if i % 2 == 0 else "Macrophages" for i in range(len(raw_df))
    ]
    final_labels = list(stage3_labels)
    final_labels[0] = "CD8+ T cells"
    final_labels[3] = "Unassigned"
    df_working["ensemble_label"] = stage3_labels
    df_working["final_phenotype"] = final_labels
    df_working["ensemble_confidence"] = np.linspace(0.55, 0.99, len(raw_df))
    df_working["confidence_level"] = [
        "HUMAN_VERIFIED" if i == 0 else ("HIGH" if i % 3 != 0 else "LOW")
        for i in range(len(raw_df))
    ]
    df_working["review_status"] = [
        "reviewed" if i == 0 else ("auto_unassigned" if i == 3 else "")
        for i in range(len(raw_df))
    ]
    df_working["ensemble_agreement"] = np.full(len(raw_df), 0.75, dtype=np.float64)
    df_working["top2_candidates"] = ["CD8+ T cells (0.82) | Epithelial cells (0.14)"] * len(raw_df)
    df_working["triage_reason"] = [
        "pan_negative_or_artefact" if i == 3 else "model_disagreement"
        for i in range(len(raw_df))
    ]
    df_working["qc_artifact_mask"] = [i == 19 for i in range(len(raw_df))]

    expected_37 = expected_29 + list(CONDENSED_HITL_EXPORT_COLUMNS)
    assert len(expected_37) == 37

    # Both raw_source_df alignment and standalone scratch-column stripping must yield identical 37 cols
    df_from_raw = build_condensed_hitl_export_df(df_working, raw_source_df=raw_df)
    df_stripped = build_condensed_hitl_export_df(df_working)
    for out_df in (df_from_raw, df_stripped):
        assert list(out_df.columns) == expected_37
        assert not any(
            str(c).startswith(("prior_z::", "prior_prob::", "prior_sim::", "raw::", "sim_", "pred_"))
            for c in out_df.columns
        )
        for col in expected_29:
            if pd.api.types.is_numeric_dtype(raw_df[col]):
                assert np.allclose(out_df[col].to_numpy(), raw_df[col].to_numpy())
            else:
                assert out_df[col].tolist() == raw_df[col].tolist()
        assert out_df.loc[0, "HITL_Phenotype"] == "CD8+ T cells"
        assert out_df.loc[0, "HITL_Stage3_PreReview"] == "Epithelial cells"
        assert out_df.loc[0, "HITL_Confidence_Tier"] == "HUMAN_VERIFIED"
        assert out_df.loc[3, "HITL_Confidence_Tier"] == "AUTO_UNASSIGNED"
        assert out_df.loc[19, "HITL_Confidence_Tier"] == "QC_EXCLUDED"

    summary_df = build_hitl_summary_sheet_df(df_from_raw, reference_col="GROUP")
    sections = set(summary_df["Section"].tolist())
    assert {
        "Cohort_Overview",
        "Confidence_Tier",
        "Reference_Concordance",
        "Phenotype_Distribution",
    } <= sections
    tot_row = summary_df.loc[summary_df["Category"] == "Total_Cells"].iloc[0]
    assert int(tot_row["Count"]) == 20
    ref_rows = summary_df.loc[summary_df["Section"] == "Reference_Concordance"]
    assert {
        "Labeled_Reference_Accuracy",
        "Assigned_Lineage_Accuracy",
        "Weighted_F1",
        "Macro_F1",
        "Cohen_Kappa",
    } <= set(ref_rows["Category"].tolist())
    assert sum("GROUP" in str(n) for n in ref_rows["Notes"].tolist()) >= 4

    csv_path = tmp_path / "hitl_condensed.csv"
    xlsx_path = tmp_path / "hitl_condensed.xlsx"
    export_condensed_hitl_table(
        df_working, csv_path, raw_source_df=raw_df, reference_col="GROUP"
    )
    export_condensed_hitl_table(
        df_working, xlsx_path, raw_source_df=raw_df, reference_col="GROUP"
    )

    csv_loaded = pd.read_csv(csv_path)
    assert list(csv_loaded.columns) == expected_37
    assert np.allclose(csv_loaded["voron_x"].to_numpy(), raw_df["voron_x"].to_numpy())
    assert np.allclose(csv_loaded["area"].to_numpy(), raw_df["area"].to_numpy())

    with pd.ExcelFile(xlsx_path) as xf:
        assert xf.sheet_names == ["Sheet1", "HITL_Summary"]
        sheet1_df = pd.read_excel(xf, sheet_name="Sheet1")
        summary_x_df = pd.read_excel(xf, sheet_name="HITL_Summary")
    assert list(sheet1_df.columns) == expected_37
    assert np.allclose(sheet1_df["DAPI"].to_numpy(), raw_df["DAPI"].to_numpy())
    assert set(summary_x_df["Section"].tolist()) == sections

    # PhenotyperPanelWidget.apply_hitl_predictions prioritizes final_phenotype over ensemble_label
    panel = PhenotyperPanelWidget()
    nw = CellularNeighborhoodsWidget()
    try:
        panel_df = pd.DataFrame(
            {
                "Image": ["Core_A"] * 4,
                "ObjectNumber": [1, 2, 3, 4],
                "Pos_X": [10.0, 20.0, 30.0, 40.0],
                "Pos_Y": [15.0, 25.0, 35.0, 45.0],
                "CD3_mean": [8.0, 1.0, 7.5, 0.5],
                "CK_mean": [0.5, 9.0, 0.8, 8.5],
            }
        )
        st = ViewerAppState()
        st.master_df = panel_df.copy()
        st.markers = ["CD3", "CK"]
        panel.ctx = AppContext(viewer=None, state=st)
        panel.set_data(st.master_df, markers=["CD3", "CK"])

        pred_df = pd.DataFrame(
            {
                "ensemble_label": ["Macrophages", "Epithelial cells", "B cells", "Macrophages"],
                "final_phenotype": ["CD8+ T cells", "PD-L1+ Tumour cells", "", np.nan],
                "ensemble_confidence": [0.96, 0.91, 0.84, 0.77],
                "ensemble_agreement": [1.0, 0.75, 0.75, 0.5],
                "confidence_level": ["HUMAN_VERIFIED", "HUMAN_VERIFIED", "HIGH", "LOW"],
            }
        )
        panel.apply_hitl_predictions(pred_df, target_col="HITL_Ensemble_CellType")
        active_after = panel.manual_gating.get_active_dataframe()
        assert active_after is not None
        assert active_after["HITL_Ensemble_CellType"].tolist() == [
            "CD8+ T cells",
            "PD-L1+ Tumour cells",
            "B cells",
            "Macrophages",
        ]

        # >15,000-cell discrete CN Voronoi raster stores seed_cn_ids & maps 1..N to updated colors
        n_cells = 15_024
        k_niches = 4
        gx = (np.arange(n_cells, dtype=np.float64) % 128) * 2.0 + 2.0
        gy = (np.arange(n_cells, dtype=np.float64) // 128) * 2.0 + 2.0
        cn_ids = np.arange(n_cells, dtype=np.int64) % k_niches
        cn_df = pd.DataFrame(
            {
                "Image": ["Sample_Large"] * n_cells,
                "ObjectNumber": np.arange(1, n_cells + 1, dtype=np.int64),
                "Pos_X": gx,
                "Pos_Y": gy,
                "cell_type": [
                    "Tumor" if c % 2 == 0 else "Immune" for c in cn_ids.tolist()
                ],
                "Cellular_Neighborhood_ID": cn_ids,
                "Cellular_Neighborhood": [f"CN {c}" for c in cn_ids.tolist()],
            }
        )
        centers = np.full((k_niches, 2), 0.5, dtype=np.float64)
        enr = np.zeros((k_niches, 2), dtype=np.float64)
        rep_df = pd.DataFrame(
            {
                "Sample": ["Sample_Large"] * k_niches,
                "CN_ID": list(range(k_niches)),
                "Proportion": [0.25] * k_niches,
            }
        )
        cn_res = MovingWindowCNResult(
            updated_df=cn_df,
            centers=centers,
            log2_enrichment=enr,
            cell_types=["Tumor", "Immune"],
            replicates_df=rep_df,
            metadata={"cn_names": [f"CN {i}" for i in range(k_niches)]},
        )

        mock_viewer = _MockViewer()
        cn_state = ViewerAppState()
        cn_state.current_sample_name = "Sample_Large"
        nw.ctx = AppContext(viewer=mock_viewer, state=cn_state)
        nw._image_shapes = {"Sample_Large": (260, 260)}
        nw.last_result = cn_res
        nw._populate_metadata_table(cn_res)
        nw.combo_overlay_mode.setCurrentText(OVERLAY_DISCRETE)
        nw._user_selected_geometry = True
        nw.combo_render_geometry.setCurrentText(GEOMETRY_VORONOI)

        vor_layers = nw.render_canvas_overlay()
        assert len(vor_layers) == 1
        vor_lyr = vor_layers[0]
        assert vor_lyr.metadata.get("iris_neighborhood_voronoi_raster") is True
        assert "seed_cn_ids" in vor_lyr.metadata
        assert len(vor_lyr.metadata["seed_cn_ids"]) == n_cells
        assert int(vor_lyr.data.max()) > k_niches

        custom_palette = {
            0: "#123456",
            1: "#654321",
            2: "#00AA88",
            3: "#DD2277",
        }
        for cid, hex_col in custom_palette.items():
            nw.niche_metadata[cid]["color"] = hex_col
        nw._refresh_discrete_label_colormaps()

        cmap_obj = vor_lyr.colormap
        assert cmap_obj is not None
        cdict = cmap_obj.color_dict
        # Check seeds well above K (1..15024) map to updated niche RGBA without blanking cells > K
        for probe_seed in (1, 2, 3, 4, 5, 17, 1024, 15_021, 15_022, 15_023, 15_024):
            expected_cid = int(cn_ids[probe_seed - 1])
            exp_rgb = mcolors.to_rgb(custom_palette[expected_cid])
            mapped_rgba = np.asarray(cdict[probe_seed], dtype=np.float32)
            assert mapped_rgba.shape == (4,)
            assert float(mapped_rgba[3]) == pytest.approx(0.72, abs=1e-3)
            assert np.allclose(mapped_rgba[:3], exp_rgb, atol=1e-2)
    finally:
        nw.close()
        panel.close()
        qapp.processEvents()


def test_tissue_classifier_persistence_channel_matching_hole_safety_gain_shift_and_lazy_boundaries(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Verify .iris_qc.npz pickle-free persistence, channel matching, core preservation, 50x gain, and lazy Dask boundaries."""
    monkeypatch.setattr(QMessageBox, "warning", staticmethod(lambda *a, **k: QMessageBox.Ok))
    monkeypatch.setattr(QMessageBox, "information", staticmethod(lambda *a, **k: QMessageBox.Ok))

    region_classes = [
        RegionClassSpec(
            class_id=1, name="Valid Tissue", color="#2ECC71", is_excluded=False, builtin=True
        ),
        RegionClassSpec(class_id=4, name="Background", color="#95A5A6", is_excluded=True),
        RegionClassSpec(class_id=5, name="Fold Artifact", color="#E74C3C", is_excluded=True),
    ]

    rng = np.random.default_rng(202)
    h, w = 144, 144
    # Background encloses central Valid Tissue core [40:104, 40:104] plus Fold Artifact strip [8:30, 108:136]
    dapi = rng.uniform(1.0, 3.0, size=(h, w)).astype(np.float32)
    panck = rng.uniform(0.5, 2.0, size=(h, w)).astype(np.float32)
    cd45 = rng.uniform(0.5, 2.0, size=(h, w)).astype(np.float32)

    # Central Valid Tissue core (64x64 -> 32x32 = 1024 working px at downsample=2)
    yy, xx = np.ogrid[:h, :w]
    checker = (((yy // 3) + (xx // 3)) % 2).astype(np.float32)
    core_sl = (slice(40, 104), slice(40, 104))
    dapi[core_sl] = 45.0 + 12.0 * checker[core_sl] + rng.uniform(0.0, 3.0, size=(64, 64))
    panck[core_sl] = 60.0 + 15.0 * (1.0 - checker[core_sl]) + rng.uniform(0.0, 4.0, size=(64, 64))
    cd45[core_sl] = 28.0 + 8.0 * checker[core_sl] + rng.uniform(0.0, 2.5, size=(64, 64))

    # Bright saturated Fold Artifact patch inside top-right border
    fold_sl = (slice(8, 32), slice(108, 136))
    dapi[fold_sl] = 220.0 + rng.uniform(0.0, 8.0, size=(24, 28))
    panck[fold_sl] = 240.0 + rng.uniform(0.0, 8.0, size=(24, 28))
    cd45[fold_sl] = 235.0 + rng.uniform(0.0, 8.0, size=(24, 28))

    img_train = np.stack([dapi, panck, cd45], axis=0).astype(np.float32)

    poly_bg = np.array([[6.0, 6.0], [6.0, 34.0], [34.0, 34.0], [34.0, 6.0]])
    poly_fold = np.array([[10.0, 110.0], [10.0, 134.0], [30.0, 134.0], [30.0, 110.0]])
    poly_valid = np.array([[46.0, 46.0], [46.0, 98.0], [98.0, 98.0], [98.0, 46.0]])

    # Excluded-only classes without any non-excluded tissue class must raise ValueError
    with pytest.raises(ValueError, match="non-excluded"):
        train_artifact_classifier(
            {"Slide_Train": img_train},
            [
                ArtifactAnnotation("Slide_Train", "Background", poly_bg),
                ArtifactAnnotation("Slide_Train", "Fold Artifact", poly_fold),
            ],
            channel_indices=[0, 1, 2],
            channel_names=["DAPI", "PanCK", "CD45"],
            downsample=2,
            region_classes=region_classes,
            random_state=42,
        )

    model = train_artifact_classifier(
        {"Slide_Train": img_train},
        [
            ArtifactAnnotation("Slide_Train", "Valid Tissue", poly_valid),
            ArtifactAnnotation("Slide_Train", "Background", poly_bg),
            ArtifactAnnotation("Slide_Train", "Fold Artifact", poly_fold),
        ],
        channel_indices=[0, 1, 2],
        channel_names=["DAPI", "PanCK", "CD45"],
        downsample=2,
        region_classes=region_classes,
        random_state=42,
    )

    npz_path = save_artifact_classifier(model, tmp_path / "tissue_qc.iris_qc.npz")
    joblib_path = save_artifact_classifier(model, tmp_path / "tissue_qc.joblib")

    with np.load(npz_path, allow_pickle=False) as archive:
        assert len(archive.files) > 0
        for key in archive.files:
            _ = archive[key]

    loaded_joblib = load_artifact_classifier(joblib_path)
    assert loaded_joblib.channel_names == ["DAPI", "PanCK", "CD45"]

    reloaded = load_artifact_classifier(npz_path)
    assert reloaded.channel_names == ["DAPI", "PanCK", "CD45"]
    assert set(reloaded.channel_fg_medians_by_name.keys()) == {"DAPI", "PanCK", "CD45"}

    pred_orig = predict_artifact_regions(
        img_train,
        reloaded,
        fill_holes=True,
        min_area_px=64,
        channel_names=["DAPI", "PanCK", "CD45"],
    )

    # Central Valid Tissue core enclosed by Background must remain 100% unexcluded when fill_holes=True
    core_inner = (slice(48, 96), slice(48, 96))
    assert not np.any(pred_orig.exclusion_mask[core_inner])
    assert np.all(pred_orig.annotated_mask[core_inner] == 1)
    assert float(np.mean(pred_orig.exclusion_mask[12:28, 112:132])) > 0.95
    assert float(np.mean(pred_orig.exclusion_mask[8:32, 8:32])) > 0.95

    # Permuted target channel order [CD45, DAPI, ExtraCh, PanCK] matches original predictions
    extra_ch = rng.uniform(500.0, 1500.0, size=(h, w)).astype(np.float32)
    img_permuted = np.stack([cd45, dapi, extra_ch, panck], axis=0)
    pred_perm = predict_artifact_regions(
        img_permuted,
        reloaded,
        fill_holes=True,
        min_area_px=64,
        channel_names=["CD45", "DAPI", "ExtraCh", "PanCK"],
    )
    assert np.array_equal(pred_perm.exclusion_mask, pred_orig.exclusion_mask)
    assert np.array_equal(pred_perm.annotated_mask, pred_orig.annotated_mask)
    assert np.allclose(pred_perm.probability_map, pred_orig.probability_map, atol=1e-5)

    # Missing PanCK raises ValueError naming PanCK
    with pytest.raises(ValueError, match="PanCK"):
        predict_artifact_regions(
            img_train,
            reloaded,
            channel_names=["CD45", "DAPI", "CD3"],
        )

    # Cross-slide 50x exposure / uint16 gain shift aligns via channel_fg_medians
    img_gain50_u16 = np.clip(np.rint(img_train * 50.0), 0, 65535).astype(np.uint16)
    pred_gain50 = predict_artifact_regions(
        img_gain50_u16,
        reloaded,
        fill_holes=True,
        min_area_px=64,
        channel_names=["DAPI", "PanCK", "CD45"],
    )
    assert not np.any(pred_gain50.exclusion_mask[core_inner])
    assert float(np.mean(pred_gain50.exclusion_mask[12:28, 112:132])) > 0.95
    inter = int(np.sum(pred_gain50.exclusion_mask & pred_orig.exclusion_mask))
    union = int(np.sum(pred_gain50.exclusion_mask | pred_orig.exclusion_mask))
    assert float(inter) / float(max(1, union)) > 0.95

    # Lazy 3D Dask (40, 2048, 2048) computes ONLY requested channel 7 and bridges nuclear-dot tissue
    computed_channels: List[int] = []

    def _make_plane(ch_id: int) -> np.ndarray:
        computed_channels.append(int(ch_id))
        if int(ch_id) != 7:
            raise AssertionError(f"Unselected channel {ch_id} should never be computed")
        plane = np.zeros((2048, 2048), dtype=np.uint16)
        # Sparse grid of 6x6 px nuclear dots spaced every 14 px across [512:1536, 512:1536]
        for y0 in range(512, 1530, 14):
            for x0 in range(512, 1530, 14):
                plane[y0 : y0 + 6, x0 : x0 + 6] = 1200
        return plane

    lazy_planes = [
        da.from_delayed(
            dask.delayed(_make_plane)(c),
            shape=(2048, 2048),
            dtype=np.uint16,
        )
        for c in range(40)
    ]
    lazy_stack = da.stack(lazy_planes, axis=0)
    assert lazy_stack.shape == (40, 2048, 2048)

    t_mask, incl_polys, _ = generate_intensity_tissue_mask_and_polygons(
        lazy_stack,
        channel_idx=7,
        microns_per_pixel=1.0,
    )
    assert set(computed_channels) == {7}
    assert t_mask.shape == (2048, 2048)
    assert len(incl_polys) >= 1
    assert float(np.mean(t_mask[560:1480, 560:1480] > 0)) > 0.90
    assert int(np.sum(t_mask[:256, :256])) == 0

    # BoundaryService.auto_segment_boundary on (1) raw unsegmented image and (2) maskless centroid table
    raw_unseg = np.zeros((2, 128, 128), dtype=np.float32)
    raw_unseg[0, 24:104, 28:100] = 150.0
    st_raw = ViewerAppState()
    st_raw.current_sample_name = "SampleRaw"
    st_raw.raw_image = raw_unseg
    st_raw.current_mask = None
    st_raw.master_df = None
    viewer_raw = _MockViewer()
    leg_raw = SimpleNamespace(add_ref_row=lambda *a, **k: None)
    ctx_raw = AppContext(viewer=viewer_raw, state=st_raw, legend_widget=leg_raw)
    BoundaryService(ctx_raw).auto_segment_boundary()
    assert "Boundary - SampleRaw" in viewer_raw.layers
    assert st_raw.areas_map.get("SampleRaw", 0.0) > 2000.0

    yy_pts, xx_pts = np.meshgrid(
        np.linspace(30.0, 110.0, 8),
        np.linspace(25.0, 105.0, 8),
        indexing="ij",
    )
    centroid_df = pd.DataFrame(
        {
            "Image": ["SampleCentroids"] * yy_pts.size,
            "Pos_Y": yy_pts.ravel(),
            "Pos_X": xx_pts.ravel(),
        }
    )
    st_tbl = ViewerAppState()
    st_tbl.raw_image = None
    st_tbl.current_mask = None
    st_tbl.master_df = centroid_df
    viewer_tbl = _MockViewer()
    leg_tbl = SimpleNamespace(add_ref_row=lambda *a, **k: None)
    ctx_tbl = AppContext(viewer=viewer_tbl, state=st_tbl, legend_widget=leg_tbl)
    BoundaryService(ctx_tbl).auto_segment_boundary()
    assert "Boundary - SampleCentroids" in viewer_tbl.layers
    assert st_tbl.areas_map.get("SampleCentroids", 0.0) > 2000.0


class _DeterministicSequentialBackend(SegmentationBackend):
    """Deterministic multi-marker backend encoding positive integer label planes directly."""

    name = "MockSequentialMarker"
    supports_cytoplasm = True

    def __init__(self) -> None:
        self.calls: List[Dict[str, Any]] = []

    def is_available(self) -> bool:
        return True

    def get_default_params(self) -> Dict[str, Any]:
        return {"nuclear_channel": 0, "membrane_channel": None, "diameter": None}

    def segment(
        self,
        image: np.ndarray,
        nuclear_channel: int = 0,
        membrane_channel: Optional[int] = None,
        diameter: Optional[float] = None,
        device: str = "cpu",
        expand_radius: int = 0,
        **kwargs: Any,
    ) -> Dict[str, Optional[np.ndarray]]:
        self.calls.append(
            {
                "shape": tuple(image.shape),
                "nuclear_channel": nuclear_channel,
                "membrane_channel": membrane_channel,
                "skip_nuclear": bool(kwargs.get("skip_nuclear", False)),
                "norm_limits": kwargs.get("norm_limits"),
            }
        )
        if kwargs.get("skip_nuclear", False) and membrane_channel is not None:
            cyto_plane = np.rint(np.asarray(image[int(membrane_channel)], dtype=np.float64)).astype(
                np.uint32
            )
            return {"nuclear": None, "cytoplasm": cyto_plane}
        nuc_plane = np.rint(np.asarray(image[int(nuclear_channel)], dtype=np.float64)).astype(
            np.uint32
        )
        return {"nuclear": nuc_plane, "cytoplasm": None}


def test_sequential_segmentation_union_geodesic_dilation_wsi_seams_and_feature_invariants() -> None:
    """Verify sequential cytoplasm union, <25% graze immunity, bisector split, obstacle geodesic dilation, WSI seams, and features."""
    h, w = 120, 160
    nuc_gt = np.zeros((h, w), dtype=np.uint32)
    marker1_blobs = np.zeros((h, w), dtype=np.uint32)
    marker2_blobs = np.zeros((h, w), dtype=np.uint32)
    ring_wall = np.zeros((h, w), dtype=np.float32)

    # Cell 1: Marker-1+ thin 4 px-wide vertical barrier cell at x in [58:62], y in [20:100]
    nuc_gt[56:64, 58:62] = 1
    marker1_blobs[20:100, 58:62] = 10

    # Cell 2: Marker-1+ cell at [16:24, 16:24] with cytoplasm [12:28, 12:28]
    nuc_gt[16:24, 16:24] = 2
    marker1_blobs[12:28, 12:28] = 20
    # Step 2 Marker 2 tries to overlap/steal right half of Cell 2 [12:28, 20:34]
    marker2_blobs[12:28, 20:34] = 21

    # Cell 3: Marker-2+ cell with 8x8=64 px nucleus [80:88, 16:24]; grazed by 4 px (6.25% < 25%) debris in Step 1
    nuc_gt[80:88, 16:24] = 3
    marker1_blobs[74:81, 16:20] = 30  # overlaps [80:81, 16:20] = 4 px (6.25% of 64 px nucleus)
    marker2_blobs[76:92, 12:28] = 31  # true 100%-overlap cytoplasm in Step 2

    # Cells 4 & 5: Multi-nucleate touching Marker-2+ blob [20:36, 100:136] enclosing Nuc 4 [24:32, 104:112] & Nuc 5 [24:32, 124:132]
    nuc_gt[24:32, 104:112] = 4
    nuc_gt[24:32, 124:132] = 5
    marker2_blobs[20:36, 100:136] = 40

    # Cell 6: Unmatched nucleus at [56:64, 50:56], just 2 px left of 4 px-wide Cell 1 barrier [58:62]
    nuc_gt[56:64, 50:56] = 6

    img_seq = np.stack(
        [
            nuc_gt.astype(np.float32),
            marker1_blobs.astype(np.float32),
            marker2_blobs.astype(np.float32),
            ring_wall,
        ],
        axis=0,
    )

    backend = _DeterministicSequentialBackend()
    backends = {backend.name: backend}

    # Include an empty membrane_channels=[] Cytoplasm (Sequential) step first to verify clean skip
    seq = SegmentationSequence(
        steps=[
            SegmentationStep(backend.name, {"nuclear_channel": 0}, rule="Nuclear (Base)"),
            SegmentationStep(
                backend.name,
                {"nuclear_channel": 0, "membrane_channels": []},
                rule="Cytoplasm (Sequential)",
            ),
            SegmentationStep(
                backend.name,
                {"nuclear_channel": 0, "membrane_channels": [1]},
                rule="Cytoplasm (Sequential)",
            ),
            SegmentationStep(
                backend.name,
                {"nuclear_channel": 0, "membrane_channels": [2]},
                rule="Cytoplasm (Sequential)",
            ),
            SegmentationStep(
                "Dilation",
                {"dilation_radius": 12, "dilation_mode": "distance"},
                rule="Cytoplasm (Dilate Remaining)",
            ),
        ],
        auto_complete_cytoplasm=False,
    )

    # Also verify empty membrane_channels=[] alone leaves global_cyto untouched (None)
    seq_empty_only = SegmentationSequence(
        steps=[
            SegmentationStep(backend.name, {"nuclear_channel": 0}, rule="Nuclear (Base)"),
            SegmentationStep(
                backend.name,
                {"nuclear_channel": 0, "membrane_channels": []},
                rule="Cytoplasm (Sequential)",
            ),
        ],
        auto_complete_cytoplasm=False,
    )
    res_empty = execute_group_sync("EmptyMemCheck", seq_empty_only, img_seq, backends, device="cpu")
    assert res_empty["cytoplasm"] is None
    assert len(backend.calls) == 1  # Cytoplasm (Sequential) with [] never called backend.segment

    backend.calls.clear()
    errors: List[str] = []
    res = execute_group_sync(
        "SequentialMultiMarker",
        seq,
        img_seq,
        backends,
        device="cpu",
        errors_out=errors,
    )
    assert errors == []
    assert len(backend.calls) == 3  # Nuclear + Marker 1 + Marker 2 (empty step skipped)
    nuc_out = res["nuclear"]
    cyto_out = res["cytoplasm"]
    assert nuc_out is not None and cyto_out is not None
    assert np.array_equal(nuc_out, nuc_gt)
    assert set(np.unique(cyto_out).tolist()) - {0} == {1, 2, 3, 4, 5, 6}

    # Step 1 Cell 1 (4 px barrier) & Cell 2 preserved 100% without stealing or chopping by Step 2 or Dilation
    assert np.all(cyto_out[20:100, 58:62] == 1)
    assert int(np.sum(cyto_out == 1)) == 80 * 4
    assert np.all(cyto_out[12:28, 12:28] == 2)
    assert int(np.sum(cyto_out == 2)) == 16 * 16

    # Cell 3 (<25% debris graze ignored in Step 1) claimed its full 16x16 Marker-2 cytoplasm in Step 2
    assert np.all(cyto_out[76:92, 12:28] == 3)
    assert int(np.sum(cyto_out == 3)) == 16 * 16

    # Multi-nucleate blob [20:36, 100:136] split along exact equidistant seed-Voronoi bisector
    seed_sub = np.zeros((16, 36), dtype=np.int32)
    seed_sub[4:12, 4:12] = 4
    seed_sub[4:12, 24:32] = 5
    expected_ws = watershed(
        distance_transform_edt(seed_sub == 0),
        markers=seed_sub,
        mask=np.ones((16, 36), dtype=bool),
    )
    assert np.array_equal(cyto_out[20:36, 100:136], expected_ws)

    # Geodesic remaining-cell dilation expanded Cell 6 WITHOUT tunneling across 4 px-wide Cell 1 at x in [58:62]
    assert int(np.sum((cyto_out == 6) & (np.arange(w)[np.newaxis, :] >= 62))) == 0
    assert int(np.sum(cyto_out == 6)) > int(np.sum(nuc_out == 6))
    for cid in (1, 2, 3, 4, 5, 6):
        _, n_comp = cc_label(cyto_out == cid, structure=np.ones((3, 3), dtype=np.int32))
        assert n_comp == 1, f"Cell {cid} fragmented into {n_comp} components"

    # Plasma-membrane ring wall stops "watershed" dilation at the bright ridge
    mem_h, mem_w = 80, 100
    nuc_ring = np.zeros((mem_h, mem_w), dtype=np.float32)
    nuc_ring[38:43, 38:43] = 1.0  # Cell A centered at x=40
    nuc_ring[38:43, 58:63] = 2.0  # Cell B centered at x=60 (midpoint x=50)
    mem_ring = np.zeros((mem_h, mem_w), dtype=np.float32)
    yy_r, xx_r = np.ogrid[:mem_h, :mem_w]
    dist_a = np.hypot(yy_r - 40.0, xx_r - 40.0)
    # Bright plasma-membrane ring wall encircling Cell A at radius ~5.5 px (ridge at x ~ 45..46, well left of midpoint x=50)
    mem_ring[(dist_a >= 5.0) & (dist_a <= 6.2)] = 200.0
    img_ring = np.stack([nuc_ring, mem_ring], axis=0)

    seq_dist = SegmentationSequence(
        steps=[
            SegmentationStep(backend.name, {"nuclear_channel": 0}, rule="Nuclear (Base)"),
            SegmentationStep(
                "Dilation",
                {"dilation_radius": 14, "dilation_mode": "distance"},
                rule="Cytoplasm (Dilate Remaining)",
            ),
        ]
    )
    seq_ws = SegmentationSequence(
        steps=[
            SegmentationStep(backend.name, {"nuclear_channel": 0}, rule="Nuclear (Base)"),
            SegmentationStep(
                "Dilation",
                {
                    "dilation_radius": 14,
                    "dilation_mode": "watershed",
                    "membrane_channels": [1],
                },
                rule="Cytoplasm (Dilate Remaining)",
            ),
        ]
    )
    cyto_dist = execute_group_sync("RingDist", seq_dist, img_ring, backends, device="cpu")["cytoplasm"]
    cyto_ws = execute_group_sync("RingWS", seq_ws, img_ring, backends, device="cpu")["cytoplasm"]
    assert cyto_dist is not None and cyto_ws is not None
    max_x_dist = int(np.nonzero(cyto_dist[40, :] == 1)[0].max())
    max_x_ws = int(np.nonzero(cyto_ws[40, :] == 1)[0].max())
    assert max_x_dist >= 49
    assert max_x_ws <= 46

    # WSI tiled execution: sparse-marker (nuc > 0) | (proj > 0) normalization, label subset invariant, and cross-seam dilation
    wsi_h, wsi_w = 160, 220
    wsi_nuc = np.zeros((wsi_h, wsi_w), dtype=np.float32)
    wsi_mem = np.zeros((wsi_h, wsi_w), dtype=np.float32)
    # Populate many nuclear support pixels across tissue while keeping Marker 1 sparse (~1 cell positive)
    nid_counter = 1
    for ry in range(20, 140, 24):
        for rx in range(20, 200, 28):
            if abs(rx - 124) < 14 and abs(ry - 80) < 14:
                continue
            wsi_nuc[ry : ry + 6, rx : rx + 6] = float(nid_counter)
            nid_counter += 1
    # Only Cell 1 is Marker-1+ (sparse marker < 2% of nuclear tissue support)
    wsi_mem[18:28, 18:28] = 50.0
    # Unmatched cell placed right next to tile boundary x=128 (x in [121:127], y in [77:83])
    seam_nid = nid_counter
    wsi_nuc[77:83, 121:127] = float(seam_nid)
    wsi_img = np.stack([wsi_nuc, wsi_mem], axis=0)

    seq_wsi = SegmentationSequence(
        steps=[
            SegmentationStep(backend.name, {"nuclear_channel": 0}, rule="Nuclear (Base)"),
            SegmentationStep(
                backend.name,
                {"nuclear_channel": 0, "membrane_channels": [1]},
                rule="Cytoplasm (Sequential)",
            ),
        ],
        auto_complete_cytoplasm=True,
        fallback_dilation_radius=9,
        fallback_dilation_mode="distance",
    )
    norm_lims = _precompute_sequence_norm_limits(
        seq_wsi, wsi_img, None, wsi_tile_threshold_px=4096
    )
    # Because membrane norm uses (nuc > 0) | (proj > 0) tissue support and >95% of nuclei are Marker-1 negative, p1 == 0.0
    assert 1 in norm_lims
    assert norm_lims[1][1][0] == pytest.approx(0.0)
    assert norm_lims[1][1][1] == pytest.approx(50.0)

    wsi_tiled = execute_group_sync(
        "WSISeq",
        seq_wsi,
        wsi_img,
        backends,
        device="cpu",
        wsi_tile_threshold_px=4096,
        wsi_tile_size=128,
        wsi_tile_overlap=32,
    )
    t_nuc = wsi_tiled["nuclear"]
    t_cyto = wsi_tiled["cytoplasm"]
    assert t_nuc is not None and t_cyto is not None
    nuc_ids = set(np.unique(t_nuc).tolist()) - {0}
    cyto_ids = set(np.unique(t_cyto).tolist()) - {0}
    assert cyto_ids <= nuc_ids
    assert cyto_ids == nuc_ids

    # Seam cell centered at (80, 124) must dilate symmetrically across the x=128 tile boundary into x >= 132
    seam_gid = int(t_nuc[80, 124])
    assert seam_gid > 0
    seam_xs = np.nonzero(t_cyto[80, :] == seam_gid)[0]
    assert int(seam_xs.min()) <= 114
    assert int(seam_xs.max()) >= 133

    # filter_masks_by_exclusion keeps unmatched cytoplasm 0 when auto_complete_cytoplasm=False
    excl_mask = np.zeros((wsi_h, wsi_w), dtype=bool)
    excl_mask[75:86, 119:130] = True  # exclude the seam cell
    seq_no_auto = SegmentationSequence(
        steps=seq_wsi.steps,
        auto_complete_cytoplasm=False,
    )
    res_no_auto = execute_group_sync(
        "NoAutoExcl",
        seq_no_auto,
        wsi_img,
        backends,
        device="cpu",
        exclusion_mask=excl_mask,
    )
    na_nuc = res_no_auto["nuclear"]
    na_cyto = res_no_auto["cytoplasm"]
    assert na_nuc is not None and na_cyto is not None
    na_nuc_ids = set(np.unique(na_nuc).tolist()) - {0}
    na_cyto_ids = set(np.unique(na_cyto).tolist()) - {0}
    assert len(na_nuc_ids) >= 10
    assert len(na_cyto_ids) == 1
    assert na_cyto_ids < na_nuc_ids

    # Direct filter_masks_by_exclusion call also preserves 0 cytoplasm for unmatched surviving cells
    raw_n = np.zeros((40, 40), dtype=np.uint32)
    raw_c = np.zeros((40, 40), dtype=np.uint32)
    raw_n[5:11, 5:11] = 1
    raw_c[3:13, 3:13] = 1  # matched cell 1
    raw_n[5:11, 20:26] = 2  # unmatched cell 2 (cyto == 0)
    raw_n[25:31, 25:31] = 3  # excluded cell 3
    excl_small = np.zeros((40, 40), dtype=bool)
    excl_small[24:33, 24:33] = True
    fnuc, fcyto = filter_masks_by_exclusion(raw_n, raw_c, excl_small)
    assert fnuc is not None and fcyto is not None
    assert set(np.unique(fnuc).tolist()) - {0} == {1, 2}
    assert set(np.unique(fcyto).tolist()) - {0} == {1}
    assert int(np.sum(fcyto[fnuc == 2])) == 0

    # extract_cell_features satisfies area == nuclear_area + cyto_area and retains < 9 px overhangs on matched nuclei
    feat_nuc = np.zeros((48, 48), dtype=np.uint32)
    feat_cyto = np.zeros((48, 48), dtype=np.uint32)
    # Cell 1: matched nucleus (6x6 = 36 px) + 5 px (< 9 px) nuclear overhang sticking outside cytoplasm [10:20, 10:20]
    feat_nuc[12:18, 12:18] = 1  # 36 px inside cyto
    feat_nuc[13:18, 20:21] = 1  # 5 px overhang outside cyto (< 9 px!)
    feat_cyto[10:20, 10:20] = 1  # 100 px (includes 36 px inner nuc + 64 px cyto ring, excludes 5 px overhang)
    # Cell 2: unmatched nuclear-only cell (6x6 = 36 px, cyto == 0)
    feat_nuc[30:36, 30:36] = 2

    feat_img = np.ones((2, 48, 48), dtype=np.float32) * 10.0
    feat_img[1, 10:20, 10:20] = 50.0
    df_feat = extract_cell_features(
        feat_nuc,
        feat_img,
        ["DAPI", "Marker1"],
        cytoplasm_mask=feat_cyto,
    )
    assert len(df_feat) == 2
    assert np.allclose(
        df_feat["area"].to_numpy(),
        df_feat["nuclear_area"].to_numpy() + df_feat["cyto_area"].to_numpy(),
    )
    row1 = df_feat.loc[df_feat["ObjectNumber"] == 1].iloc[0]
    row2 = df_feat.loc[df_feat["ObjectNumber"] == 2].iloc[0]
    # Cell 1 retains all 36 + 5 = 41 nuclear pixels + 64 non-nuclear cytoplasm pixels = 105 whole-cell area
    assert float(row1["nuclear_area"]) == pytest.approx(41.0)
    assert float(row1["cyto_area"]) == pytest.approx(64.0)
    assert float(row1["area"]) == pytest.approx(105.0)
    # Cell 2 has 36 nuclear pixels, 0 cytoplasm pixels, 36 whole-cell area
    assert float(row2["nuclear_area"]) == pytest.approx(36.0)
    assert float(row2["cyto_area"]) == pytest.approx(0.0)
    assert float(row2["area"]) == pytest.approx(36.0)
