"""Analytical synthetic phantoms and headless verification suite for IRIS.

Provides deterministic (``seed=42``) synthetic ground-truth phantoms with closed-form
analytical expectations spanning subcellular feature extraction, exclusion QC,
phenotyping evaluation, density/ROIs, compositional proportions/CLR/diversity,
spatial interactions/NND, cellular neighborhoods/renaming, cohort statistics/FDR,
AnnData ``.h5ad`` round-trip serialization, and spatial batch export.

This module is strictly headless: it must never import Qt, PyQt, PySide, napari,
or Qt Matplotlib backends anywhere in its AST.
"""

from __future__ import annotations

import math
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from scipy import stats as scipy_stats

from iris_common.logging import log_info

__all__ = [
    "build_phantom_1_subcellular_compartments",
    "verify_phantom_1_subcellular_compartments",
    "build_phantom_2_phenotyping_evaluation",
    "verify_phantom_2_phenotyping_evaluation",
    "build_phantom_3_density_and_rois",
    "verify_phantom_3_density_and_rois",
    "build_phantom_4_proportions_clr_diversity",
    "verify_phantom_4_proportions_clr_diversity",
    "build_phantom_5_spatial_interactions",
    "verify_phantom_5_spatial_interactions",
    "build_phantom_6_cellular_neighborhoods",
    "verify_phantom_6_cellular_neighborhoods",
    "build_phantom_7_cohort_statistics_and_fdr",
    "verify_phantom_7_cohort_statistics_and_fdr",
    "verify_h5ad_roundtrip_and_batch_export",
    "verify_all_synthetic_ground_truth",
]


def _make_check(name: str, passed: bool, detail: str) -> Dict[str, Any]:
    """Build a normalized verification check record."""
    return {
        "name": str(name),
        "passed": bool(passed),
        "detail": str(detail),
    }


def _approx_equal(
    actual: Any,
    expected: Any,
    *,
    rtol: float = 1e-9,
    atol: float = 1e-9,
) -> bool:
    """Return True when scalars are finite and match within tolerance."""
    try:
        a = float(actual)
        b = float(expected)
    except (TypeError, ValueError):
        return False
    if not (math.isfinite(a) and math.isfinite(b)):
        return False
    return bool(math.isclose(a, b, rel_tol=rtol, abs_tol=atol))


def _array_stats(values: np.ndarray) -> Dict[str, float]:
    """Compute exact closed-form population statistics (ddof=0) for an array."""
    arr = np.asarray(values, dtype=np.float64)
    return {
        "area": float(arr.size),
        "sum": float(np.sum(arr)),
        "mean": float(np.mean(arr)),
        "median": float(np.median(arr)),
        "std": float(np.std(arr, ddof=0)),
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
    }


def _disk_inner_boundary_mask(mask: np.ndarray) -> np.ndarray:
    """Compute exact 4-connected inner perimeter pixels for a boolean mask."""
    padded = np.pad(mask.astype(bool), 1, mode="constant", constant_values=False)
    interior = (
        padded[1:-1, 1:-1]
        & padded[:-2, 1:-1]
        & padded[2:, 1:-1]
        & padded[1:-1, :-2]
        & padded[1:-1, 2:]
    )
    return mask.astype(bool) & (~interior)


def build_phantom_1_subcellular_compartments(seed: int = 42) -> Dict[str, Any]:
    """Build Phantom 1 for subcellular compartments, FE-2 NaN, FE-4 QC, and FE-1 mem.

    Constructs a deterministic ``(C=4, 96, 96)`` synthetic image plus matching
    ``nuclear_mask``, ``cytoplasm_mask``, ``whole_cell_mask``, and ``exclusion_mask``:

    - Cell 1: Concentric nuclear disk (``r=3``, 29 px), annular cytoplasm (84 px),
      1-px membrane perimeter ring (32 px), deterministic intensity gradients.
    - Cell 2: Concentric square cell (``8x8`` whole, ``4x4`` nuclear, 28-px membrane)
      with exact bimodal halves yielding closed-form mean/median/std/min/max/sum.
    - Cell 3: Nucleus-only cell (``5x5`` nuclear, 0-px cytoplasm) expecting ``NaN``
      for all cytoplasm intensity columns while preserving ``cyto_area == 0.0``.
    - Cell 4: Concave C-shaped crescent (90 px) with 0 percent excluded overlap whose
      geometric centroid ``(60, 59)`` lands strictly inside an excluded hole.
    - Cell 5: Partially occluded cell whose nucleus survives and excluded cytoplasm
      pixels are removed by ``filter_masks_by_exclusion``.
    - Cell 6: Fully occluded cell expecting complete removal from both masks.
    """
    _rng = np.random.default_rng(seed)
    _ = float(_rng.random())  # Bind seed for reproducible interface compliance
    height, width = 96, 96
    markers = ["DAPI", "CD3", "PanCK", "Ki67"]
    raw_image = np.zeros((len(markers), height, width), dtype=np.float32)

    nuclear_mask = np.zeros((height, width), dtype=np.int32)
    cytoplasm_mask = np.zeros((height, width), dtype=np.int32)
    whole_cell_mask = np.zeros((height, width), dtype=np.int32)
    exclusion_mask = np.zeros((height, width), dtype=bool)

    yy, xx = np.ogrid[:height, :width]
    parity_even = ((yy + xx) % 2) == 0

    # Cell 1: concentric disks centered at (20, 20)
    dist2_c1 = (yy - 20) ** 2 + (xx - 20) ** 2
    c1_nuc = dist2_c1 <= 9
    c1_whole = dist2_c1 <= 36
    c1_cyto = c1_whole & (~c1_nuc)
    c1_mem = _disk_inner_boundary_mask(c1_whole)

    nuclear_mask[c1_nuc] = 1
    cytoplasm_mask[c1_cyto] = 1
    whole_cell_mask[c1_whole] = 1

    raw_image[0, c1_nuc & parity_even] = 120.0
    raw_image[0, c1_nuc & (~parity_even)] = 80.0
    raw_image[0, c1_cyto] = 10.0

    raw_image[1, c1_nuc] = 5.0
    raw_image[1, c1_cyto & (~c1_mem)] = 15.0
    raw_image[1, c1_mem] = 250.0

    raw_image[2, c1_nuc] = 2.0
    raw_image[2, c1_cyto] = 60.0

    raw_image[3, c1_nuc & parity_even] = 90.0
    raw_image[3, c1_nuc & (~parity_even)] = 30.0
    raw_image[3, c1_cyto] = 0.0

    # Cell 2: concentric exact rectangles at [40:48, 10:18] (whole 64, nuc 16, cyto 48, mem 28)
    c2_whole = np.zeros((height, width), dtype=bool)
    c2_whole[40:48, 10:18] = True
    c2_nuc = np.zeros((height, width), dtype=bool)
    c2_nuc[42:46, 12:16] = True
    c2_cyto = c2_whole & (~c2_nuc)
    c2_mem = _disk_inner_boundary_mask(c2_whole)

    nuclear_mask[c2_nuc] = 2
    cytoplasm_mask[c2_cyto] = 2
    whole_cell_mask[c2_whole] = 2

    # Nuclear DAPI: half 50.0 (y < 44), half 150.0 (y >= 44) -> mean=100, med=100, std=50
    c2_nuc_top = c2_nuc & (yy < 44)
    c2_nuc_bot = c2_nuc & (yy >= 44)
    raw_image[0, c2_nuc_top] = 50.0
    raw_image[0, c2_nuc_bot] = 150.0
    # Cyto DAPI: 24 px at 20.0 (y < 44), 24 px at 40.0 (y >= 44) -> mean=30, med=30, std=10
    raw_image[0, c2_cyto & (yy < 44)] = 20.0
    raw_image[0, c2_cyto & (yy >= 44)] = 40.0
    # CD3 on Cell 2: membrane 14 px at 20.0 (y < 44), 14 px at 60.0 (y >= 44) -> mean=40, std=20
    raw_image[1, c2_nuc] = 4.0
    raw_image[1, c2_cyto & (~c2_mem)] = 8.0
    raw_image[1, c2_mem & (yy < 44)] = 20.0
    raw_image[1, c2_mem & (yy >= 44)] = 60.0
    raw_image[2, c2_whole] = 45.0
    raw_image[3, c2_nuc] = 25.0

    # Cell 3: nucleus-only cell (0-px cytoplasm)
    c3_nuc = np.zeros((height, width), dtype=bool)
    c3_nuc[15:20, 50:55] = True
    nuclear_mask[c3_nuc] = 3
    whole_cell_mask[c3_nuc] = 3
    raw_image[0, c3_nuc] = 110.0
    raw_image[1, c3_nuc] = 12.0
    raw_image[2, c3_nuc] = 6.0
    raw_image[3, c3_nuc] = 40.0

    # Exclusion QC masks (separate paired arrays for artifact_qc testing)
    qc_nuclear = np.zeros((height, width), dtype=np.int32)
    qc_cytoplasm = np.zeros((height, width), dtype=np.int32)

    # Cell 4: concave C-crescent (90 px) whose centroid (60, 59) lands inside excluded hole
    c4_nuc = np.zeros((height, width), dtype=bool)
    c4_nuc[54:57, 54:66] = True
    c4_nuc[63:66, 54:66] = True
    c4_nuc[57:63, 54:57] = True
    qc_nuclear[c4_nuc] = 4
    exclusion_mask[57:63, 57:66] = True

    # Cell 5: intact nucleus outside exclusion + cytoplasm partially overlapping exclusion
    c5_nuc = np.zeros((height, width), dtype=bool)
    c5_nuc[75:81, 20:26] = True
    c5_cyto = np.zeros((height, width), dtype=bool)
    c5_cyto[73:83, 18:28] = True
    c5_cyto &= ~c5_nuc
    qc_nuclear[c5_nuc] = 5
    qc_cytoplasm[c5_cyto] = 5
    exclusion_mask[72:85, 26:31] = True

    # Cell 6: wholly inside exclusion mask (must be dropped from both nuclear and cyto)
    c6_nuc = np.zeros((height, width), dtype=bool)
    c6_nuc[75:80, 65:70] = True
    c6_cyto = np.zeros((height, width), dtype=bool)
    c6_cyto[74:81, 64:71] = True
    c6_cyto &= ~c6_nuc
    qc_nuclear[c6_nuc] = 6
    qc_cytoplasm[c6_cyto] = 6
    exclusion_mask[73:82, 63:72] = True

    # Closed-form expectations for Cell 1 (count=13 even, 16 odd inside r<=3: 13*120 + 16*80 = 2840)
    c1_nuc_dapi = np.concatenate([np.full(13, 120.0), np.full(16, 80.0)])
    c1_mem_cd3 = raw_image[1, c1_mem]

    expected = {
        "cell_1": {
            "nuclear_area": 29.0,
            "cyto_area": 84.0,
            "whole_area": 113.0,
            "mem_area": 32.0,
            "nc_area_ratio": 29.0 / 84.0,
            "DAPI_nuc": _array_stats(c1_nuc_dapi),
            "CD3_mem": _array_stats(c1_mem_cd3),
            "PanCK_cyto": {"mean": 60.0, "median": 60.0, "std": 0.0, "min": 60.0, "max": 60.0, "sum": 5040.0},
        },
        "cell_2": {
            "nuclear_area": 16.0,
            "cyto_area": 48.0,
            "whole_area": 64.0,
            "mem_area": 28.0,
            "DAPI_nuc": {"mean": 100.0, "median": 100.0, "std": 50.0, "min": 50.0, "max": 150.0, "sum": 1600.0},
            "DAPI_cyto": {"mean": 30.0, "median": 30.0, "std": 10.0, "min": 20.0, "max": 40.0, "sum": 1440.0},
            "CD3_mem": {"mean": 40.0, "median": 40.0, "std": 20.0, "min": 20.0, "max": 60.0, "sum": 1120.0},
        },
        "cell_3_nucleus_only": {
            "nuclear_area": 25.0,
            "cyto_area": 0.0,
            "cyto_intensity_expected_nan": True,
        },
        "qc_exclusion": {
            "retained_ids": [4, 5],
            "removed_ids": [6],
            "c4_centroid_yx": (60, 59),
            "c5_surviving_cyto_px": int(np.sum(c5_cyto & (~exclusion_mask))),
        },
        "schema_bridge_markers": ["CD3", "DAPI", "Ki67", "PanCK"],
    }

    # Unpaired nuclear / cytoplasm reconciliation fixture (nuc IDs {1, 2}, cyto IDs {1, 3})
    unpaired_nuc = np.zeros((32, 32), dtype=np.int32)
    unpaired_cyto = np.zeros((32, 32), dtype=np.int32)
    unpaired_nuc[2:6, 2:6] = 1
    unpaired_cyto[1:7, 1:7] = 1
    unpaired_cyto[2:6, 2:6] = 0
    unpaired_nuc[18:22, 2:6] = 2
    unpaired_cyto[10:16, 10:16] = 3
    unpaired_raw = np.zeros((1, 32, 32), dtype=np.float32)
    unpaired_raw[0, 1:7, 1:7] = 100.0
    unpaired_raw[0, 18:22, 2:6] = 50.0
    unpaired_raw[0, 10:16, 10:16] = 75.0

    # NaN-safe CSR median fixture: Cell 1 has 7x10, 7x30, 2xNaN -> nanmedian=20.0; Cell 2 is all-50
    nan_csr_mask = np.zeros((16, 16), dtype=np.int32)
    nan_csr_mask[2:6, 2:6] = 1
    nan_csr_mask[10:14, 2:6] = 2
    nan_csr_image = np.full((1, 16, 16), 50.0, dtype=np.float32)
    c1_vals = np.array([10.0] * 7 + [30.0] * 7 + [np.nan, np.nan], dtype=np.float32)
    nan_csr_image[0, 2:6, 2:6] = c1_vals.reshape(4, 4)

    # High-ID uint32 mask > 65535 for PNG overflow guard
    uint32_high_id_mask = np.zeros((16, 16), dtype=np.uint32)
    uint32_high_id_mask[4:8, 4:8] = np.uint32(70_000)

    return {
        "raw_image": raw_image,
        "markers": markers,
        "nuclear_mask": nuclear_mask,
        "cytoplasm_mask": cytoplasm_mask,
        "whole_cell_mask": whole_cell_mask,
        "qc_nuclear_mask": qc_nuclear,
        "qc_cytoplasm_mask": qc_cytoplasm,
        "exclusion_mask": exclusion_mask,
        "unpaired_nuc_mask": unpaired_nuc,
        "unpaired_cyto_mask": unpaired_cyto,
        "unpaired_raw_image": unpaired_raw,
        "nan_csr_mask": nan_csr_mask,
        "nan_csr_image": nan_csr_image,
        "uint32_high_id_mask": uint32_high_id_mask,
        "expected": expected,
    }


def verify_phantom_1_subcellular_compartments(
    spec: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Verify Phantom 1 feature extraction, 0-px cyto NaN, mem regex, and hole QC."""
    t0 = time.perf_counter()
    data = spec or build_phantom_1_subcellular_compartments()
    exp = data["expected"]
    checks: List[Dict[str, Any]] = []

    try:
        from iris_phenotyper.hitl_ensemble.schema_bridge import detect_available_markers
        from iris_viewer.engine.artifact_qc import filter_masks_by_exclusion
        from iris_viewer.engine.feature_extraction import extract_cell_features

        df = extract_cell_features(
            data["nuclear_mask"],
            data["raw_image"],
            data["markers"],
            scale_factor=1.0,
            cytoplasm_mask=data["cytoplasm_mask"],
            compartments=["nuclear", "cytoplasm", "whole_cell", "membrane"],
        )

        # Cell 1 checks
        row1 = df.loc[df["ObjectNumber"] == 1].iloc[0]
        c1_ok = (
            _approx_equal(row1["nuclear_area"], exp["cell_1"]["nuclear_area"])
            and _approx_equal(row1["cyto_area"], exp["cell_1"]["cyto_area"])
            and _approx_equal(row1["area"], exp["cell_1"]["whole_area"])
            and _approx_equal(row1["nc_area_ratio"], exp["cell_1"]["nc_area_ratio"])
            and _approx_equal(row1["DAPI_nuc_mean"], exp["cell_1"]["DAPI_nuc"]["mean"], rtol=1e-6, atol=1e-6)
            and _approx_equal(row1["DAPI_nuc_median"], exp["cell_1"]["DAPI_nuc"]["median"], rtol=1e-6, atol=1e-6)
            and _approx_equal(row1["DAPI_nuc_std"], exp["cell_1"]["DAPI_nuc"]["std"], rtol=1e-6, atol=1e-6)
            and _approx_equal(row1["DAPI_nuc_sum"], exp["cell_1"]["DAPI_nuc"]["sum"], rtol=1e-6, atol=1e-6)
            and _approx_equal(row1["CD3_mem_mean"], exp["cell_1"]["CD3_mem"]["mean"], rtol=1e-6, atol=1e-6)
            and _approx_equal(row1["CD3_mem_sum"], exp["cell_1"]["CD3_mem"]["sum"], rtol=1e-6, atol=1e-6)
            and _approx_equal(row1["PanCK_cyto_mean"], exp["cell_1"]["PanCK_cyto"]["mean"], rtol=1e-6, atol=1e-6)
        )
        checks.append(_make_check("phantom_1_cell1_concentric", c1_ok, f"DAPI_nuc_mean={row1['DAPI_nuc_mean']:.6f}"))

        # Cell 2 exact bimodal statistics
        row2 = df.loc[df["ObjectNumber"] == 2].iloc[0]
        c2_ok = True
        for comp_prefix, stat_dict in (
            ("DAPI_nuc", exp["cell_2"]["DAPI_nuc"]),
            ("DAPI_cyto", exp["cell_2"]["DAPI_cyto"]),
            ("CD3_mem", exp["cell_2"]["CD3_mem"]),
        ):
            for stat_name, val in stat_dict.items():
                if not _approx_equal(row2[f"{comp_prefix}_{stat_name}"], val):
                    c2_ok = False
        checks.append(
            _make_check(
                "phantom_1_cell2_exact_stats",
                c2_ok,
                f"DAPI_nuc_std={row2['DAPI_nuc_std']:.4f}, CD3_mem_mean={row2['CD3_mem_mean']:.4f}",
            )
        )

        # Cell 3 nucleus-only FE-2 0-px cyto NaN check
        row3 = df.loc[df["ObjectNumber"] == 3].iloc[0]
        cyto_cols = [
            f"{m}_cyto_{stat}"
            for m in data["markers"]
            for stat in ("mean", "median", "std", "min", "max", "sum")
            if f"{m}_cyto_{stat}" in df.columns
        ]
        nan_ok = (
            _approx_equal(row3["nuclear_area"], 25.0)
            and _approx_equal(row3["cyto_area"], 0.0)
            and bool(cyto_cols)
            and all(bool(np.isnan(row3[c])) for c in cyto_cols)
        )
        checks.append(
            _make_check(
                "phantom_1_fe2_zero_cyto_nan",
                nan_ok,
                f"CD3_cyto_mean={row3.get('CD3_cyto_mean')}",
            )
        )

        # FE-4 concave centroid-in-hole retention + paired cyto masking
        nuc_f, cyto_f = filter_masks_by_exclusion(
            data["qc_nuclear_mask"],
            data["qc_cytoplasm_mask"],
            data["exclusion_mask"],
            max_overlap_fraction=0.50,
        )
        assert nuc_f is not None and cyto_f is not None
        c4_lbl = int(nuc_f[55, 55])
        c5_lbl = int(nuc_f[77, 22])
        c5_cyto_lbl = int(cyto_f[74, 20])
        c6_nuc_lbl = int(nuc_f[77, 67])
        c6_cyto_lbl = int(cyto_f[75, 65])
        qc_ok = (
            c4_lbl > 0
            and int(np.sum(nuc_f == c4_lbl)) == 90
            and c5_lbl > 0
            and c5_lbl != c4_lbl
            and int(np.sum(nuc_f == c5_lbl)) == 36
            and c5_cyto_lbl == c5_lbl
            and int(np.sum(cyto_f == c5_cyto_lbl)) == exp["qc_exclusion"]["c5_surviving_cyto_px"]
            and c6_nuc_lbl == 0
            and c6_cyto_lbl == 0
            and int(np.sum(cyto_f[data["exclusion_mask"]] > 0)) == 0
            and int(np.sum(nuc_f[data["exclusion_mask"]] > 0)) == 0
        )
        checks.append(
            _make_check(
                "phantom_1_fe4_concave_and_cyto_qc",
                qc_ok,
                f"c4_lbl={c4_lbl}, c5_lbl={c5_lbl}, c5_cyto_px={int(np.sum(cyto_f == c5_cyto_lbl))}, excluded_cyto_rem={int(np.sum(cyto_f[data['exclusion_mask']] > 0))}",
            )
        )

        # FE-1 HITL schema_bridge skips *_mem_* compartments
        detected = sorted(detect_available_markers(df))
        fe1_ok = detected == exp["schema_bridge_markers"] and not any(
            m.endswith("_mem") for m in detected
        )
        checks.append(_make_check("phantom_1_fe1_schema_bridge_mem", fe1_ok, f"detected={detected}"))

        # Unpaired nuclear + cytoplasm mask reconciliation (ID 2 nuc-only, ID 3 cyto-only)
        df_unpaired = extract_cell_features(
            data["unpaired_nuc_mask"],
            data["unpaired_raw_image"],
            ["DAPI"],
            scale_factor=1.0,
            cytoplasm_mask=data["unpaired_cyto_mask"],
            compartments=["nuclear", "cytoplasm", "whole_cell"],
        )
        ids_present = set(df_unpaired["ObjectNumber"].astype(int).tolist())
        unp_ok = {1, 2}.issubset(ids_present)
        if 2 in ids_present:
            r2_u = df_unpaired.loc[df_unpaired["ObjectNumber"] == 2].iloc[0]
            unp_ok = unp_ok and _approx_equal(r2_u["cyto_area"], 0.0) and bool(np.isnan(r2_u["DAPI_cyto_mean"]))
        if 3 in ids_present:
            r3_u = df_unpaired.loc[df_unpaired["ObjectNumber"] == 3].iloc[0]
            unp_ok = (
                unp_ok
                and _approx_equal(r3_u["nuclear_area"], 0.0)
                and _approx_equal(r3_u["cyto_area"], 36.0)
                and bool(np.isnan(r3_u["DAPI_nuc_mean"]))
                and _approx_equal(r3_u["DAPI_cyto_mean"], 75.0)
            )
        checks.append(
            _make_check(
                "phantom_1_unpaired_mask_reconciliation",
                unp_ok,
                f"ids_present={sorted(ids_present)}",
            )
        )

        # NaN-safe CSR median check
        df_nan = extract_cell_features(
            data["nan_csr_mask"],
            data["nan_csr_image"],
            ["DAPI"],
            scale_factor=1.0,
            selected_morphology=["area"],
            selected_intensity=["mean", "median"],
        )
        r1_n = df_nan.loc[df_nan["ObjectNumber"] == 1].iloc[0]
        r2_n = df_nan.loc[df_nan["ObjectNumber"] == 2].iloc[0]
        nan_med_col = "DAPI_median" if "DAPI_median" in df_nan.columns else "DAPI_nuc_median"
        nan_csr_ok = (
            _approx_equal(r1_n[nan_med_col], 20.0, rtol=1e-6, atol=1e-6)
            and _approx_equal(r2_n[nan_med_col], 50.0, rtol=1e-6, atol=1e-6)
        )
        checks.append(
            _make_check(
                "phantom_1_nan_safe_csr_median",
                nan_csr_ok,
                f"c1_median={r1_n.get(nan_med_col)}, c2_median={r2_n.get(nan_med_col)}",
            )
        )

        # uint32 mask > 65535 PNG ValueError guard + lossless TIFF preservation
        import tifffile

        from iris_viewer.io.exporters import export_segmentation_mask

        with tempfile.TemporaryDirectory(prefix="iris_p1_u32_") as tmpdir:
            png_path = Path(tmpdir) / "high_id.png"
            tif_path = Path(tmpdir) / "high_id.tif"
            png_rejected = False
            try:
                export_segmentation_mask(png_path, data["uint32_high_id_mask"])
            except ValueError:
                png_rejected = True
            export_segmentation_mask(tif_path, data["uint32_high_id_mask"])
            tif_loaded = tifffile.imread(str(tif_path))
            u32_ok = png_rejected and int(np.max(tif_loaded)) == 70_000
        checks.append(
            _make_check(
                "phantom_1_uint32_high_id_mask_export",
                u32_ok,
                f"png_rejected={png_rejected}",
            )
        )
    except Exception as exc:
        checks.append(_make_check("phantom_1_exception", False, repr(exc)))

    return {
        "name": "phantom_1_subcellular_compartments",
        "passed": all(c["passed"] for c in checks),
        "checks": checks,
        "elapsed_s": time.perf_counter() - t0,
    }


def build_phantom_2_phenotyping_evaluation(seed: int = 42) -> Dict[str, Any]:
    """Build Phantom 2 for closed-form phenotyping metrics and edge cases.

    Includes:
    - 18 annotated rows across 3 classes (``T_cell``, ``Tumor``, ``Macrophage``) with exact
      known confusion matrix, accuracy ``5/6``, balanced accuracy ``5/6``, and Cohen's
      kappa ``0.75``.
    - 6 unannotated ground-truth rows (``""``, ``NaN``, ``"nan"``) that must be filtered
      out before concordance scoring, plus an annotated row whose prediction is ``NaN``
      (must count as an evaluated error, never dropped).
    - Single-class HITL evaluation subset expecting finite ``cohen_kappa == 0.0``
      without any ``RuntimeWarning`` and ``macro_f1 == report_df.loc["macro avg", "f1-score"]``.
    """
    _rng = np.random.default_rng(seed)
    _ = float(_rng.random())

    y_true_clean = ["T_cell"] * 6 + ["Tumor"] * 6 + ["Macrophage"] * 6
    y_pred_clean = (
        ["T_cell"] * 5
        + ["Tumor"]
        + ["Tumor"] * 4
        + ["T_cell", "Macrophage"]
        + ["Macrophage"] * 6
    )

    # Exact closed-form stats on labels=["Macrophage", "T_cell", "Tumor"]
    # CM (rows=true, cols=pred):
    #   Macrophage: [6, 0, 0] -> P=6/7, R=6/6=1.0, F1=12/13
    #   T_cell:     [0, 5, 1] -> P=5/6, R=5/6, F1=5/6
    #   Tumor:      [1, 1, 4] -> P=4/5, R=4/6=2/3, F1=8/11
    f1_mac = 12.0 / 13.0
    f1_t = 5.0 / 6.0
    f1_tum = 8.0 / 11.0
    macro_f1_clean = (f1_mac + f1_t + f1_tum) / 3.0
    weighted_f1_clean = (6 * f1_mac + 6 * f1_t + 6 * f1_tum) / 18.0
    # p_o = 15/18 = 5/6; p_e = (6*7 + 6*6 + 6*5) / 324 = 108/324 = 1/3 -> kappa = 0.75
    kappa_clean = (5.0 / 6.0 - 1.0 / 3.0) / (1.0 - 1.0 / 3.0)

    # Cohort DataFrame including unannotated gt rows ("", NaN, "nan") and NaN pred on annotated row
    annotated_df = pd.DataFrame(
        {
            "Image": ["S1"] * 9 + ["S2"] * 9,
            "Pos_X": np.arange(18, dtype=float) * 10.0,
            "Pos_Y": np.full(18, 10.0),
            "DAPI_mean": np.full(18, 100.0),
            "CD3_mean": [100.0 if c == "T_cell" else 2.0 for c in y_true_clean],
            "PanCK_mean": [100.0 if c == "Tumor" else 2.0 for c in y_true_clean],
            "CD68_mean": [100.0 if c == "Macrophage" else 2.0 for c in y_true_clean],
            "gt_label": y_true_clean,
            "pred_label": list(y_pred_clean[:-1]) + [np.nan],
        }
    )
    unannotated_df = pd.DataFrame(
        {
            "Image": ["S1", "S1", "S2", "S2", "S2", "S2"],
            "Pos_X": np.arange(18, 24, dtype=float) * 10.0,
            "Pos_Y": np.full(6, 20.0),
            "DAPI_mean": np.full(6, 100.0),
            "CD3_mean": np.full(6, 5.0),
            "PanCK_mean": np.full(6, 5.0),
            "CD68_mean": np.full(6, 5.0),
            "gt_label": ["", "", np.nan, np.nan, "nan", "nan"],
            "pred_label": ["Tumor", "T_cell", "Tumor", "Macrophage", "T_cell", "Tumor"],
        }
    )
    df_cohort = pd.concat([annotated_df, unannotated_df], ignore_index=True)

    # Single-class HITL benchmark input
    y_true_single = np.zeros(8, dtype=int)
    y_pred_single = np.zeros(8, dtype=int)
    y_prob_single = np.tile(np.array([[0.92, 0.08]], dtype=float), (8, 1))

    # Multi-class HITL input with missing class 2 in y_pred (exercises zero_division=0 parity)
    y_true_hitl = np.array([0, 0, 0, 1, 1, 1, 2, 2, 2], dtype=int)
    y_pred_hitl = np.array([0, 0, 1, 1, 1, 0, 0, 1, 1], dtype=int)
    y_prob_hitl = np.tile(np.array([[0.6, 0.3, 0.1]], dtype=float), (9, 1))

    # HITL linear photon gain core-alignment fixture (dim core scaled 0.4x relative to bright core)
    gain_markers = ["DAPI", "CD3", "PanCK", "Ki67"]
    prior_gain = pd.DataFrame(
        {
            "DAPI": [1, 1, 1],
            "CD3": [0, 1, 0],
            "PanCK": [1, 0, 0],
            "Ki67": [0, 0, 1],
        },
        index=["Tumor", "T_cell", "Prolif"],
    )
    rng_g = np.random.default_rng(seed + 10)
    n_core = 480
    bright_rows: List[Dict[str, Any]] = []
    dim_rows: List[Dict[str, Any]] = []
    for idx in range(n_core):
        pop = idx % 3
        base_cd3 = (4000.0 if idx % 6 < 3 else 500.0) if pop == 1 else 25.0
        base_ck = 5000.0 if pop == 0 else 25.0
        base_ki = 3500.0 if pop == 2 else 20.0
        base_dapi = 4500.0
        jx = float(rng_g.uniform(0.95, 1.05))
        jy = float(rng_g.uniform(0.95, 1.05))
        bright_rows.append(
            {
                "file": "Core_Bright",
                "voron_x": float((idx % 20) * 15.0),
                "voron_y": float((idx // 20) * 15.0),
                "DAPI": base_dapi * jx,
                "CD3": base_cd3 * jy,
                "PanCK": base_ck * jx,
                "Ki67": base_ki * jy,
            }
        )
        dim_scale = 0.35
        dim_rows.append(
            {
                "file": "Core_Dim",
                "voron_x": float((idx % 20) * 15.0 + 500.0),
                "voron_y": float((idx // 20) * 15.0),
                "DAPI": base_dapi * dim_scale * jx,
                "CD3": base_cd3 * dim_scale * jy,
                "PanCK": base_ck * dim_scale * jx,
                "Ki67": base_ki * dim_scale * jy,
            }
        )
    df_gain_bright = pd.DataFrame(bright_rows)
    df_gain_dim = pd.DataFrame(dim_rows)

    expected = {
        "clean_3class": {
            "n_samples": 18,
            "accuracy": 15.0 / 18.0,
            "balanced_accuracy": (1.0 + 5.0 / 6.0 + 4.0 / 6.0) / 3.0,
            "macro_f1": macro_f1_clean,
            "weighted_f1": weighted_f1_clean,
            "cohens_kappa": kappa_clean,
            "cm_raw": np.array([[6, 0, 0], [0, 5, 1], [1, 1, 4]], dtype=int),
            "labels": ["Macrophage", "T_cell", "Tumor"],
        },
        "filtered_annotated_count": 18,
        "annotated_nan_pred_expected_accuracy": 14.0 / 18.0,
        "single_class_cohen_kappa": 0.0,
    }

    return {
        "y_true_clean": y_true_clean,
        "y_pred_clean": y_pred_clean,
        "df_cohort": df_cohort,
        "y_true_single": y_true_single,
        "y_pred_single": y_pred_single,
        "y_prob_single": y_prob_single,
        "y_true_hitl": y_true_hitl,
        "y_pred_hitl": y_pred_hitl,
        "y_prob_hitl": y_prob_hitl,
        "class_names_single": ["ClassA", "ClassB"],
        "class_names_hitl": ["ClassA", "ClassB", "ClassC"],
        "gain_markers": gain_markers,
        "prior_gain": prior_gain,
        "df_gain_bright": df_gain_bright,
        "df_gain_dim": df_gain_dim,
        "expected": expected,
    }


def verify_phantom_2_phenotyping_evaluation(
    spec: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Verify Phantom 2 evaluation formulas, macro_f1 parity, and kappa warning guard."""
    import warnings

    t0 = time.perf_counter()
    data = spec or build_phantom_2_phenotyping_evaluation()
    exp = data["expected"]
    checks: List[Dict[str, Any]] = []

    try:
        from iris_phenotyper.evaluation import evaluate_predictions
        from iris_phenotyper.hitl_ensemble.evaluation import compute_all_metrics

        c3 = exp["clean_3class"]
        res = evaluate_predictions(
            data["y_true_clean"],
            data["y_pred_clean"],
            labels=c3["labels"],
            zero_division=0,
        )
        cm_vals = res.confusion_matrix_raw.loc[c3["labels"], c3["labels"]].to_numpy(dtype=int)
        clean_ok = (
            res.n_samples == c3["n_samples"]
            and np.array_equal(cm_vals, c3["cm_raw"])
            and _approx_equal(res.accuracy, c3["accuracy"])
            and _approx_equal(res.balanced_accuracy, c3["balanced_accuracy"])
            and _approx_equal(res.macro_f1, c3["macro_f1"])
            and _approx_equal(res.weighted_f1, c3["weighted_f1"])
            and _approx_equal(res.cohens_kappa, c3["cohens_kappa"])
        )
        checks.append(
            _make_check(
                "phantom_2_clean_3class_exact",
                clean_ok,
                f"acc={res.accuracy:.6f}, f1_macro={res.macro_f1:.6f}, kappa={res.cohens_kappa:.6f}",
            )
        )

        # Single-class HITL check: zero RuntimeWarning, kappa==0.0, macro_f1 parity
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            m_single, rep_single = compute_all_metrics(
                data["y_true_single"],
                data["y_pred_single"],
                data["y_prob_single"],
                data["class_names_single"],
            )
        runtime_warns = [w for w in caught if issubclass(w.category, RuntimeWarning)]
        top_f1_single = m_single.get("f1_macro", m_single.get("macro_f1"))
        rep_f1_single = float(rep_single.loc["macro avg", "f1-score"])
        single_ok = (
            len(runtime_warns) == 0
            and _approx_equal(m_single["cohen_kappa"], exp["single_class_cohen_kappa"])
            and _approx_equal(top_f1_single, rep_f1_single)
        )
        checks.append(
            _make_check(
                "phantom_2_hitl_single_class_kappa",
                single_ok,
                f"kappa={m_single['cohen_kappa']}, warns={len(runtime_warns)}, f1={top_f1_single}",
            )
        )

        # Missing-class HITL macro F1 consistency vs classification report
        m_hitl, rep_hitl = compute_all_metrics(
            data["y_true_hitl"],
            data["y_pred_hitl"],
            data["y_prob_hitl"],
            data["class_names_hitl"],
        )
        top_f1_hitl = m_hitl.get("f1_macro", m_hitl.get("macro_f1"))
        rep_f1_hitl = float(rep_hitl.loc["macro avg", "f1-score"])
        hitl_f1_ok = _approx_equal(top_f1_hitl, rep_f1_hitl)
        checks.append(
            _make_check(
                "phantom_2_hitl_macro_f1_parity",
                hitl_f1_ok,
                f"top={top_f1_hitl:.6f}, report_macro={rep_f1_hitl:.6f}",
            )
        )

        # HITL EB linear-photon gain linearity check across dim core intensities
        from iris_phenotyper.hitl_ensemble.stage1_seeds import (
            apply_eb_core_aligner,
            fit_eb_core_aligner,
        )

        aligner = fit_eb_core_aligner(
            data["df_gain_bright"],
            data["prior_gain"],
            group_col="file",
        )
        df_aligned, eb_diag = apply_eb_core_aligner(
            data["df_gain_dim"],
            aligner,
            group_col="file",
        )
        gain_val = float(eb_diag.iloc[0]["gain"])
        cd3_before = data["df_gain_dim"]["CD3"].to_numpy(dtype=float)
        cd3_after = df_aligned["CD3"].to_numpy(dtype=float)
        mod_mask = (cd3_before >= 150.0) & (cd3_before <= 300.0)
        high_mask = cd3_before >= 1000.0
        ratio_mod = float(np.median(cd3_after[mod_mask] / cd3_before[mod_mask]))
        ratio_high = float(np.median(cd3_after[high_mask] / cd3_before[high_mask]))
        lin_gain_ok = (
            gain_val > 1.1
            and _approx_equal(ratio_mod, gain_val, rtol=0.05, atol=0.05)
            and _approx_equal(ratio_high, gain_val, rtol=0.05, atol=0.05)
            and abs(ratio_high / max(ratio_mod, 1e-9) - 1.0) < 0.05
        )
        checks.append(
            _make_check(
                "phantom_2_hitl_linear_photon_gain",
                lin_gain_ok,
                f"gain={gain_val:.4f}, ratio_mod={ratio_mod:.4f}, ratio_high={ratio_high:.4f}",
            )
        )
    except Exception as exc:
        checks.append(_make_check("phantom_2_exception", False, repr(exc)))

    return {
        "name": "phantom_2_phenotyping_evaluation",
        "passed": all(c["passed"] for c in checks),
        "checks": checks,
        "elapsed_s": time.perf_counter() - t0,
    }


def build_phantom_3_density_and_rois(seed: int = 42) -> Dict[str, Any]:
    """Build Phantom 3 for ROI area weighting, exclusion lumens, concave hull, and sparse deserts.

    Part A (ROI Cohort):
    - ``S_uneq`` has ``ROI_small`` (``100x100 um2``, 10 Tumor cells -> 1000/mm2) and
      ``ROI_large`` (``300x300 um2``, 18 Tumor cells -> 200/mm2). Area-weighted sample
      density = ``(10 + 18) / (0.01 + 0.09) = 280.0 cells/mm2`` (``Mean_Count = 28.0``).
    - ``S_lumen`` has ``ROI_lumen`` (``400x400`` outer minus centered ``200x200`` exclusion
      hole -> net ``120,000 um2 = 0.12 mm2``) with 12 valid Tumor cells and 5 excluded cells
      inside the lumen -> density ``12 / 0.12 = 100.0 cells/mm2``.

    Part B (Auto Concave Hull + Empty Image Bounds + Sparse Immune Desert):
    - Four samples in ``Group_A`` / ``Group_B`` placed inside ``1000x1000 um2`` image bounds
      (``100x`` larger than the ``100x100 = 0.01 mm2`` tissue ``3x3`` concave hull).
    - ``S1_dense`` / ``S2_dense``: 9 Tumor cells on ``[100, 200] x [100, 200]`` ->
      hull area ``0.01 mm2`` -> ``900.0 cells/mm2`` under ``auto_concave_hull`` (``9.0``
      under ``image_bounds``).
    - ``S3_desert``: only 2 cells (1 Tumor, 1 T_cell), exercising `<3`-cell sparse fallback
      to ``image_shapes`` (``1.0 cells/mm2``) or cohort median tissue area (``100.0 cells/mm2``)
      with zero ``NaN`` dropouts.
    - ``S4_mod``: 9 cells (5 Tumor, 4 T_cell) -> ``Tumor = 500.0 cells/mm2``.
    """
    _rng = np.random.default_rng(seed)
    _ = float(_rng.random())

    from iris_analyzer.density import ROISpec

    # Part A: Unequal ROIs + interior lumen ROI
    rows_roi: List[Dict[str, Any]] = []
    # S_uneq: ROI_small [0..100, 0..100] -> 10 Tumor cells
    for idx in range(10):
        rows_roi.append(
            {
                "Image": "S_uneq",
                "Group": "Group_U",
                "Pos_X": 10.0 + (idx % 5) * 15.0,
                "Pos_Y": 20.0 + (idx // 5) * 40.0,
                "cell_type": "Tumor",
            }
        )
    # S_uneq: ROI_large [1000..1300, 0..300] -> 18 Tumor cells
    for idx in range(18):
        rows_roi.append(
            {
                "Image": "S_uneq",
                "Group": "Group_U",
                "Pos_X": 1020.0 + (idx % 6) * 40.0,
                "Pos_Y": 30.0 + (idx // 6) * 80.0,
                "cell_type": "Tumor",
            }
        )
    # S_lumen: ROI_lumen [0..400, 0..400] minus hole [100..300, 100..300]
    # Put 12 valid cells in outer ring [10..80, 10..390] and 5 excluded cells at (200, 200)
    for idx in range(12):
        rows_roi.append(
            {
                "Image": "S_lumen",
                "Group": "Group_L",
                "Pos_X": 20.0 + (idx % 6) * 60.0,
                "Pos_Y": 20.0 if idx < 6 else 350.0,
                "cell_type": "Tumor",
            }
        )
    for idx in range(5):
        rows_roi.append(
            {
                "Image": "S_lumen",
                "Group": "Group_L",
                "Pos_X": 180.0 + idx * 10.0,
                "Pos_Y": 200.0,
                "cell_type": "Tumor",
            }
        )

    df_roi = pd.DataFrame(rows_roi)
    rois = [
        ROISpec(
            name="ROI_small",
            sample="S_uneq",
            inclusion_polygons=[np.array([[0.0, 0.0], [100.0, 0.0], [100.0, 100.0], [0.0, 100.0]])],
        ),
        ROISpec(
            name="ROI_large",
            sample="S_uneq",
            inclusion_polygons=[np.array([[0.0, 1000.0], [300.0, 1000.0], [300.0, 1300.0], [0.0, 1300.0]])],
        ),
        ROISpec(
            name="ROI_lumen",
            sample="S_lumen",
            inclusion_polygons=[np.array([[0.0, 0.0], [400.0, 0.0], [400.0, 400.0], [0.0, 400.0]])],
            exclusion_polygons=[np.array([[100.0, 100.0], [300.0, 100.0], [300.0, 300.0], [100.0, 300.0]])],
        ),
    ]

    # Part B: Auto concave hull vs large empty image bounds + 2-cell immune desert
    grid_y, grid_x = np.meshgrid([100.0, 150.0, 200.0], [100.0, 150.0, 200.0], indexing="ij")
    gx = grid_x.ravel()
    gy = grid_y.ravel()

    rows_hull: List[Dict[str, Any]] = []
    for sample, grp, types in (
        ("S1_dense", "Group_A", ["Tumor"] * 9),
        ("S2_dense", "Group_A", ["Tumor"] * 8 + ["T_cell"]),
        ("S4_mod", "Group_B", ["Tumor"] * 5 + ["T_cell"] * 4),
    ):
        for px, py, ct in zip(gx, gy, types):
            rows_hull.append(
                {
                    "Image": sample,
                    "Group": grp,
                    "Pos_X": float(px),
                    "Pos_Y": float(py),
                    "cell_type": ct,
                }
            )
    # 2-cell immune desert replicate S3_desert in Group_B
    rows_hull.append({"Image": "S3_desert", "Group": "Group_B", "Pos_X": 120.0, "Pos_Y": 120.0, "cell_type": "Tumor"})
    rows_hull.append({"Image": "S3_desert", "Group": "Group_B", "Pos_X": 140.0, "Pos_Y": 140.0, "cell_type": "T_cell"})

    df_hull = pd.DataFrame(rows_hull)
    image_shapes = {
        "S1_dense": (1000, 1000),
        "S2_dense": (1000, 1000),
        "S3_desert": (1000, 1000),
        "S4_mod": (1000, 1000),
    }
    group_map_hull = {
        "S1_dense": "Group_A",
        "S2_dense": "Group_A",
        "S3_desert": "Group_B",
        "S4_mod": "Group_B",
    }

    # Single-sample <3 cells standalone control
    df_single_sparse = pd.DataFrame(
        {
            "Image": ["S_solo", "S_solo"],
            "Pos_X": [10.0, 20.0],
            "Pos_Y": [10.0, 20.0],
            "cell_type": ["Tumor", "Tumor"],
        }
    )

    # Part C: Overlapping same-sample ROIs for Shapely unary_union deduplication
    df_overlap = pd.DataFrame(
        [
            {"Image": "S_ov", "Pos_X": 50.0 + i * 20.0, "Pos_Y": 100.0, "cell_type": "Tumor"}
            for i in range(6)
        ]
    )
    rois_overlap = [
        ROISpec(
            name="OV1",
            sample="S_ov",
            inclusion_polygons=[np.array([[0.0, 0.0], [200.0, 0.0], [200.0, 200.0], [0.0, 200.0]])],
        ),
        ROISpec(
            name="OV2",
            sample="S_ov",
            inclusion_polygons=[np.array([[0.0, 100.0], [200.0, 100.0], [200.0, 300.0], [0.0, 300.0]])],
        ),
    ]

    expected = {
        "S_uneq_area_weighted_density_mm2": 280.0,
        "S_uneq_total_count": 28.0,
        "S_lumen_net_area_mm2": 0.12,
        "S_lumen_count": 12.0,
        "S_lumen_density_mm2": 100.0,
        "S1_concave_hull_area_mm2": 0.01,
        "S1_concave_hull_density_mm2": 900.0,
        "S1_buffered_concave_hull_area_mm2": (10000.0 + 2000.0 + 25.0 * math.pi) / 1e6,
        "S1_image_bounds_density_mm2": 9.0,
        "S3_desert_with_shapes_tumor_density_mm2": 1.0,
        "S3_desert_no_shapes_expected_nan": True,
        "overlap_union_area_mm2": 0.06,
        "overlap_union_density_mm2": 100.0,
    }

    return {
        "df_roi": df_roi,
        "rois": rois,
        "group_map_roi": {"S_uneq": "Group_U", "S_lumen": "Group_L"},
        "df_hull": df_hull,
        "image_shapes": image_shapes,
        "group_map_hull": group_map_hull,
        "df_single_sparse": df_single_sparse,
        "df_overlap": df_overlap,
        "rois_overlap": rois_overlap,
        "expected": expected,
    }


def verify_phantom_3_density_and_rois(
    spec: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Verify Phantom 3 area-weighted density, lumen exclusion, concave hull, and sparse deserts."""
    t0 = time.perf_counter()
    data = spec or build_phantom_3_density_and_rois()
    exp = data["expected"]
    checks: List[Dict[str, Any]] = []

    try:
        from iris_analyzer.density import compute_cell_density

        res_roi = compute_cell_density(
            data["df_roi"],
            sample_col="Image",
            scale_factor=1.0,
            rois=data["rois"],
            group_map=data["group_map_roi"],
            unit="mm2",
        )
        sum_u = res_roi.summary_df[
            (res_roi.summary_df["Group"] == "Group_U") & (res_roi.summary_df["cell_type"] == "Tumor")
        ].iloc[0]
        uneq_ok = (
            _approx_equal(sum_u["Mean_Density"], exp["S_uneq_area_weighted_density_mm2"])
            and _approx_equal(sum_u["Mean_Count"], exp["S_uneq_total_count"])
        )
        checks.append(
            _make_check(
                "phantom_3_area_weighted_roi_density",
                uneq_ok,
                f"Mean_Density={sum_u['Mean_Density']:.4f}, Mean_Count={sum_u['Mean_Count']:.4f}",
            )
        )

        rep_l = res_roi.replicates_df[
            (res_roi.replicates_df["Sample"] == "S_lumen") & (res_roi.replicates_df["cell_type"] == "Tumor")
        ].iloc[0]
        lumen_ok = (
            _approx_equal(rep_l["Count"], exp["S_lumen_count"])
            and _approx_equal(rep_l["Area_mm2"], exp["S_lumen_net_area_mm2"])
            and _approx_equal(rep_l["Density"], exp["S_lumen_density_mm2"])
        )
        checks.append(
            _make_check(
                "phantom_3_roi_lumen_subtraction",
                lumen_ok,
                f"Count={rep_l['Count']}, Area={rep_l['Area_mm2']}, Density={rep_l['Density']}",
            )
        )

        # Auto concave hull (cell_radius_um=0 vs default cell_radius_um=5.0) vs image bounds
        res_hull = compute_cell_density(
            data["df_hull"],
            sample_col="Image",
            scale_factor=1.0,
            image_shapes=data["image_shapes"],
            group_map=data["group_map_hull"],
            unit="mm2",
            cell_radius_um=0.0,
        )
        res_hull_buf = compute_cell_density(
            data["df_hull"],
            sample_col="Image",
            scale_factor=1.0,
            image_shapes=data["image_shapes"],
            group_map=data["group_map_hull"],
            unit="mm2",
        )
        rep_s1 = res_hull.replicates_df[
            (res_hull.replicates_df["Image"] == "S1_dense")
            & (res_hull.replicates_df["cell_type"] == "Tumor")
        ].iloc[0]
        rep_s1_buf = res_hull_buf.replicates_df[
            (res_hull_buf.replicates_df["Image"] == "S1_dense")
            & (res_hull_buf.replicates_df["cell_type"] == "Tumor")
        ].iloc[0]
        rep_s3 = res_hull.replicates_df[
            (res_hull.replicates_df["Image"] == "S3_desert")
            & (res_hull.replicates_df["cell_type"] == "Tumor")
        ].iloc[0]
        hull_ok = (
            _approx_equal(rep_s1["Area_mm2"], exp["S1_concave_hull_area_mm2"], rtol=1e-4)
            and _approx_equal(rep_s1["Density"], exp["S1_concave_hull_density_mm2"], rtol=1e-4)
            and _approx_equal(rep_s1_buf["Area_mm2"], exp["S1_buffered_concave_hull_area_mm2"], rtol=1e-3)
            and math.isfinite(float(rep_s3["Density"]))
            and _approx_equal(rep_s3["Density"], exp["S3_desert_with_shapes_tumor_density_mm2"])
        )
        checks.append(
            _make_check(
                "phantom_3_auto_concave_hull_vs_empty_bounds",
                hull_ok,
                f"S1_density={rep_s1['Density']:.4f}, S1_buf_area={rep_s1_buf['Area_mm2']:.6f}, S3_desert={rep_s3['Density']:.4f}",
            )
        )

        # Without image_shapes: sparse <3-cell desert stays NaN with honest unmeasurable Area_Source
        res_no_shapes = compute_cell_density(
            data["df_hull"],
            sample_col="Image",
            scale_factor=1.0,
            image_shapes=None,
            group_map=data["group_map_hull"],
            unit="mm2",
        )
        rep_s3_unm = res_no_shapes.replicates_df[
            (res_no_shapes.replicates_df["Image"] == "S3_desert")
            & (res_no_shapes.replicates_df["cell_type"] == "Tumor")
        ].iloc[0]
        area_s3_row = res_no_shapes.roi_areas_df[
            res_no_shapes.roi_areas_df["Image"] == "S3_desert"
        ].iloc[0]
        unm_ok = (
            bool(np.isnan(float(rep_s3_unm["Area_mm2"])))
            and bool(np.isnan(float(rep_s3_unm["Density"])))
            and bool(np.isnan(float(area_s3_row["Area_mm2"])))
            and str(area_s3_row.get("Area_Source", "")) == "unmeasurable_no_tissue_boundary"
        )
        checks.append(
            _make_check(
                "phantom_3_desert_no_shapes_stays_nan",
                unm_ok,
                f"S3_area={rep_s3_unm['Area_mm2']}, S3_density={rep_s3_unm['Density']}, source={area_s3_row.get('Area_Source')}",
            )
        )

        # Overlapping same-sample ROIs deduplicate via unary_union (unique union area & cells)
        res_ov = compute_cell_density(
            data["df_overlap"],
            sample_col="Image",
            scale_factor=1.0,
            rois=data["rois_overlap"],
            unit="mm2",
        )
        sum_ov = res_ov.summary_df[res_ov.summary_df["cell_type"] == "Tumor"].iloc[0]
        ov_ok = int(sum_ov["Total_Cells"]) == 6 and _approx_equal(
            sum_ov["Mean_Density"], exp["overlap_union_density_mm2"], rtol=1e-4
        )
        checks.append(
            _make_check(
                "phantom_3_overlapping_roi_unary_union",
                ov_ok,
                f"Total_Cells={sum_ov.get('Total_Cells')}, Mean_Density={sum_ov.get('Mean_Density')}",
            )
        )

        # Standalone single <3-cell sample without shapes/ROIs stays NaN
        res_solo = compute_cell_density(data["df_single_sparse"], sample_col="Image", unit="mm2")
        solo_nan_ok = bool(np.all(np.isnan(res_solo.replicates_df["Density"].to_numpy(dtype=float))))
        checks.append(_make_check("phantom_3_standalone_sparse_stays_nan", solo_nan_ok, "standalone <3 cells returns NaN"))

        # Multi-core TMA donor_col summary_df parity: N_Donors=3 ([100, 400, 700]/mm2 -> Mean=400, SD=300, SEM=300/sqrt(3))
        tma_den_rows: List[Dict[str, Any]] = []
        tma_den_shapes: Dict[str, Any] = {}
        tma_den_groups: Dict[str, str] = {}
        for donor_id, grp, n_cores, n_tum in (
            ("D1", "Group_A", 4, 1),
            ("D2", "Group_A", 1, 4),
            ("D3", "Group_A", 1, 7),
            ("D4", "Group_B", 2, 10),
            ("D5", "Group_B", 1, 12),
        ):
            for c_idx in range(n_cores):
                sname = f"{donor_id}_core{c_idx + 1}"
                tma_den_shapes[sname] = (100, 100)
                tma_den_groups[sname] = grp
                for cell_idx in range(n_tum):
                    tma_den_rows.append(
                        {
                            "Image": sname,
                            "Donor": donor_id,
                            "Pos_X": 10.0 + float((cell_idx % 5) * 15),
                            "Pos_Y": 10.0 + float((cell_idx // 5) * 15),
                            "cell_type": "Tumor",
                        }
                    )
        res_tma_den = compute_cell_density(
            pd.DataFrame(tma_den_rows),
            sample_col="Image",
            donor_col="Donor",
            scale_factor=1.0,
            image_shapes=tma_den_shapes,
            area_mode="image_bounds",
            group_map=tma_den_groups,
            unit="mm2",
            stat_test="welch_t",
        )
        sum_ga = res_tma_den.summary_df[
            (res_tma_den.summary_df["Group"] == "Group_A")
            & (res_tma_den.summary_df["cell_type"] == "Tumor")
        ].iloc[0]
        stat_tum = res_tma_den.stats_df[res_tma_den.stats_df["cell_type"] == "Tumor"].iloc[0]
        den_donor_ok = (
            int(sum_ga["N_Samples"]) == 6
            and int(sum_ga["N_Donors"]) == 3
            and _approx_equal(sum_ga["Mean_Density"], 400.0)
            and _approx_equal(sum_ga["Mean_Density"], stat_tum["mean1"])
            and _approx_equal(sum_ga["SD_Density"], 300.0)
            and _approx_equal(sum_ga["SEM_Density"], 300.0 / math.sqrt(3.0))
        )
        checks.append(
            _make_check(
                "phantom_3_donor_col_summary_df_parity",
                den_donor_ok,
                f"N_Samples={sum_ga['N_Samples']}, N_Donors={sum_ga.get('N_Donors')}, Mean={sum_ga['Mean_Density']:.2f}, SEM={sum_ga['SEM_Density']:.4f}",
            )
        )
    except Exception as exc:
        checks.append(_make_check("phantom_3_exception", False, repr(exc)))

    return {
        "name": "phantom_3_density_and_rois",
        "passed": all(c["passed"] for c in checks),
        "checks": checks,
        "elapsed_s": time.perf_counter() - t0,
    }


def build_phantom_4_proportions_clr_diversity(seed: int = 42) -> Dict[str, Any]:
    """Build Phantom 4 for compositional proportions, structural zeros, custom CLR, and diversity.

    Sample ``S1`` (``Group_A``) contains 10 ``CD8_T``, 10 ``CD4_T``, 20 ``Tumor``, 0 ``B_cell``
    (structural zero while ``B_cell`` is present in ``S2..S4``), and 10 ``Unassigned``:

    - Assigned total = 40: ``pct_total`` = {CD8_T: 25%, CD4_T: 25%, Tumor: 50%, B_cell: 0%}.
    - Parent subset ``["CD8_T", "CD4_T", "B_cell"]`` (denom = 20):
      ``pct_parent`` = {CD8_T: 50%, CD4_T: 50%, B_cell: 0%}.
    - Diversity on ``S1`` (assigned): ``H = 1.5 * ln(2)``, ``1 - D = 0.625``, ``J = H / ln(3)``.
    - CLR with ``pseudocount=0.25``: strictly uses ``eps = 0.25`` on Bayesian smoothing
      (differing from legacy hardcoded ``0.5``!).
    - Multi-ROI sample ``S_roi`` with unequal ROIs (``ROI_1``: 1 CD8_T / 10 cells; ``ROI_2``:
      49 CD8_T / 90 cells) checks pooled sample proportion = 50% (not unweighted 32.22%).
    """
    _rng = np.random.default_rng(seed)
    _ = float(_rng.random())

    def _expand(sample: str, grp: str, counts: Dict[str, int], offset_x: float) -> List[Dict[str, Any]]:
        out: List[Dict[str, Any]] = []
        idx = 0
        for ct, n in counts.items():
            for _ in range(n):
                out.append(
                    {
                        "Image": sample,
                        "Group": grp,
                        "Pos_X": offset_x + float(idx % 10),
                        "Pos_Y": float(idx // 10),
                        "cell_type": ct,
                    }
                )
                idx += 1
        return out

    rows = (
        _expand("S1", "Group_A", {"CD8_T": 10, "CD4_T": 10, "Tumor": 20, "B_cell": 0, "Unassigned": 10}, 0.0)
        + _expand("S2", "Group_A", {"CD8_T": 10, "CD4_T": 10, "Tumor": 10, "B_cell": 10}, 50.0)
        + _expand("S3", "Group_B", {"CD8_T": 5, "CD4_T": 15, "Tumor": 15, "B_cell": 5}, 100.0)
        + _expand("S4", "Group_B", {"CD8_T": 5, "CD4_T": 5, "Tumor": 25, "B_cell": 5}, 150.0)
    )
    df = pd.DataFrame(rows)

    # Multi-ROI cohort for PROP-3 pooled sample aggregation
    from iris_analyzer.density import ROISpec

    rows_roi = (
        [{"Image": "S_roi", "Group": "Group_R", "Pos_X": 10.0 + i, "Pos_Y": 10.0, "cell_type": "CD8_T"} for i in range(1)]
        + [{"Image": "S_roi", "Group": "Group_R", "Pos_X": 20.0 + i, "Pos_Y": 10.0, "cell_type": "Tumor"} for i in range(9)]
        + [{"Image": "S_roi", "Group": "Group_R", "Pos_X": 210.0 + i, "Pos_Y": 10.0, "cell_type": "CD8_T"} for i in range(49)]
        + [{"Image": "S_roi", "Group": "Group_R", "Pos_X": 310.0 + i, "Pos_Y": 10.0, "cell_type": "Tumor"} for i in range(41)]
    )
    df_roi = pd.DataFrame(rows_roi)
    rois = [
        ROISpec(name="R1", sample="S_roi", inclusion_polygons=[np.array([[0.0, 0.0], [50.0, 0.0], [50.0, 100.0], [0.0, 100.0]])]),
        ROISpec(name="R2", sample="S_roi", inclusion_polygons=[np.array([[0.0, 200.0], [50.0, 200.0], [50.0, 400.0], [0.0, 400.0]])]),
    ]

    # Monotypic sample (richness=1) verifying Pielou J == NaN
    df_mono = pd.DataFrame(
        [
            {"Image": "S_mono", "Group": "Group_M", "Pos_X": float(i), "Pos_Y": 0.0, "cell_type": "Tumor"}
            for i in range(10)
        ]
    )

    # Exact analytical Martin-Fernandez multiplicative simplex CLR on S1 [0, 10, 10, 20] / 40 with delta=0.25 and 1e-4
    ct_order = ["B_cell", "CD4_T", "CD8_T", "Tumor"]
    p_s1 = np.array([0.0, 0.25, 0.25, 0.50], dtype=np.float64)
    p_mult_025 = np.where(p_s1 <= 0.0, 0.25, p_s1 * (1.0 - 0.25))
    clr_025 = np.log(p_mult_025) - float(np.mean(np.log(p_mult_025)))
    p_mult_1e4 = np.where(p_s1 <= 0.0, 1e-4, p_s1 * (1.0 - 1e-4))
    clr_1e4 = np.log(p_mult_1e4) - float(np.mean(np.log(p_mult_1e4)))

    h_s1 = 1.5 * math.log(2.0)
    # Finite-sample unbiased Simpson: 1 - (10*9 + 10*9 + 20*19) / (40*39) = 25/39
    simpson_s1 = 25.0 / 39.0
    pielou_s1 = h_s1 / math.log(3.0)

    expected = {
        "pct_total_s1": {"CD8_T": 25.0, "CD4_T": 25.0, "Tumor": 50.0, "B_cell": 0.0},
        "pct_total_s1_with_unassigned": {"CD8_T": 20.0, "CD4_T": 20.0, "Tumor": 40.0, "Unassigned": 20.0},
        "pct_parent_s1": {"CD8_T": 50.0, "CD4_T": 50.0, "B_cell": 0.0},
        "s1_diversity": {
            "richness": 3,
            "total_count": 40,
            "shannon_H": h_s1,
            "simpson_1_minus_D": simpson_s1,
            "pielou_J": pielou_s1,
        },
        "s1_clr_eps_025": {ct: float(clr_025[i]) for i, ct in enumerate(ct_order)},
        "s1_clr_mult_1e4": {ct: float(clr_1e4[i]) for i, ct in enumerate(ct_order)},
        "s_roi_r1_cd8_pct": 10.0,
        "s_roi_r2_cd8_pct": 49.0 / 90.0 * 100.0,
    }

    return {
        "df": df,
        "df_mono": df_mono,
        "group_map": {"S1": "Group_A", "S2": "Group_A", "S3": "Group_B", "S4": "Group_B"},
        "parent_subset": ["CD8_T", "CD4_T", "B_cell"],
        "df_roi": df_roi,
        "rois": rois,
        "group_map_roi": {"S_roi": "Group_R"},
        "expected": expected,
    }


def verify_phantom_4_proportions_clr_diversity(
    spec: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Verify Phantom 4 pct_total, pct_parent, custom pseudocount CLR, diversity, and ROI pooling."""
    t0 = time.perf_counter()
    data = spec or build_phantom_4_proportions_clr_diversity()
    exp = data["expected"]
    checks: List[Dict[str, Any]] = []

    try:
        from iris_analyzer.proportion import compute_cell_proportions

        res_total = compute_cell_proportions(
            data["df"],
            sample_col="Image",
            denominator_mode="total",
            group_map=data["group_map"],
            pseudocount=0.25,
            include_unassigned=False,
        )
        s1_rows = res_total.replicates_df[res_total.replicates_df["Image"] == "S1"]
        pct_map = dict(zip(s1_rows["cell_type"].astype(str), s1_rows["percentage"].astype(float)))
        tot_ok = all(_approx_equal(pct_map[k], v) for k, v in exp["pct_total_s1"].items())
        checks.append(_make_check("phantom_4_pct_total_structural_zero", tot_ok, f"pct_map={pct_map}"))

        # Multiplicative simplex zero-replacement CLR + 100x count-scale invariance
        s1_clr = res_total.clr_df[res_total.clr_df["Image"] == "S1"].iloc[0]
        clr_ok = all(
            _approx_equal(s1_clr[ct], val, rtol=1e-7, atol=1e-7)
            for ct, val in exp["s1_clr_eps_025"].items()
        )
        checks.append(
            _make_check(
                "phantom_4_clr_multiplicative_025",
                clr_ok,
                f"B_cell_clr={s1_clr['B_cell']:.6f} (expected {exp['s1_clr_eps_025']['B_cell']:.6f})",
            )
        )

        df_100x = pd.concat([data["df"]] * 100, ignore_index=True)
        res_100x = compute_cell_proportions(
            df_100x,
            sample_col="Image",
            denominator_mode="total",
            group_map=data["group_map"],
            pseudocount=0.25,
            include_unassigned=False,
        )
        ct_cols = list(exp["s1_clr_eps_025"].keys())
        m1 = res_total.clr_df.sort_values("Image")[ct_cols].to_numpy(dtype=float)
        m100 = res_100x.clr_df.sort_values("Image")[ct_cols].to_numpy(dtype=float)
        inv_diff = float(np.max(np.abs(m100 - m1)))
        checks.append(
            _make_check(
                "phantom_4_clr_100x_scale_invariance",
                inv_diff < 1e-10,
                f"max_abs_diff_100x={inv_diff:.3e}",
            )
        )

        # Diversity indices on S1 + Pielou J = NaN when richness S == 1
        s1_div = res_total.diversity_df[res_total.diversity_df["Image"] == "S1"].iloc[0]
        res_mono = compute_cell_proportions(data["df_mono"], sample_col="Image")
        mono_div = res_mono.diversity_df.iloc[0]
        div_exp = exp["s1_diversity"]
        div_ok = (
            int(s1_div["richness"]) == div_exp["richness"]
            and int(s1_div["total_count"]) == div_exp["total_count"]
            and _approx_equal(s1_div["shannon_H"], div_exp["shannon_H"])
            and _approx_equal(s1_div["simpson_1_minus_D"], div_exp["simpson_1_minus_D"])
            and _approx_equal(s1_div["pielou_J"], div_exp["pielou_J"])
            and int(mono_div["richness"]) == 1
            and bool(np.isnan(float(mono_div["pielou_J"])))
        )
        checks.append(
            _make_check(
                "phantom_4_diversity_unbiased_simpson_and_pielou_nan",
                div_ok,
                f"H={s1_div['shannon_H']:.6f}, 1-D={s1_div['simpson_1_minus_D']:.6f}, J={s1_div['pielou_J']:.6f}, mono_J={mono_div['pielou_J']}",
            )
        )

        # Parent lineage proportions
        res_parent = compute_cell_proportions(
            data["df"],
            sample_col="Image",
            denominator_mode="parent_lineage",
            parent_subset=data["parent_subset"],
            group_map=data["group_map"],
            include_unassigned=False,
        )
        s1_par = res_parent.replicates_df[res_parent.replicates_df["Image"] == "S1"]
        par_map = dict(zip(s1_par["cell_type"].astype(str), s1_par["percentage"].astype(float)))
        par_ok = all(_approx_equal(par_map[k], v) for k, v in exp["pct_parent_s1"].items())
        checks.append(_make_check("phantom_4_pct_parent", par_ok, f"par_map={par_map}"))

        # Include Unassigned toggle parity
        res_unass = compute_cell_proportions(
            data["df"],
            sample_col="Image",
            group_map=data["group_map"],
            include_unassigned=True,
        )
        s1_un = res_unass.replicates_df[res_unass.replicates_df["Image"] == "S1"]
        un_map = dict(zip(s1_un["cell_type"].astype(str), s1_un["percentage"].astype(float)))
        un_ok = all(_approx_equal(un_map[k], v) for k, v in exp["pct_total_s1_with_unassigned"].items())
        checks.append(_make_check("phantom_4_include_unassigned", un_ok, f"un_map={un_map}"))

        # Per-compartment ROI stratification (never pool across disjoint compartments)
        res_roi = compute_cell_proportions(
            data["df_roi"],
            sample_col="Image",
            denominator_mode="roi_compartment",
            rois=data["rois"],
            group_map=data["group_map_roi"],
            include_unassigned=False,
        )
        cd8_rows = res_roi.summary_df[res_roi.summary_df["cell_type"] == "CD8_T"]
        r1_pct = float(cd8_rows[cd8_rows["ROI"] == "R1"]["Mean_Percentage"].iloc[0])
        r2_pct = float(cd8_rows[cd8_rows["ROI"] == "R2"]["Mean_Percentage"].iloc[0])
        roi_strat_ok = _approx_equal(r1_pct, exp["s_roi_r1_cd8_pct"]) and _approx_equal(
            r2_pct, exp["s_roi_r2_cd8_pct"]
        )
        checks.append(
            _make_check(
                "phantom_4_roi_compartment_stratified",
                roi_strat_ok,
                f"R1={r1_pct:.4f}%, R2={r2_pct:.4f}%",
            )
        )

        # Multi-core TMA donor_col summary_df parity: N_Donors=3 ([0.10, 0.40, 0.70] -> Mean=0.40, SD=0.30, SEM=0.30/sqrt(3))
        tma_prop_rows: List[Dict[str, Any]] = []
        tma_prop_groups: Dict[str, str] = {}
        for donor_id, grp, n_cores, n_cd8 in (
            ("D1", "Group_A", 4, 1),
            ("D2", "Group_A", 1, 4),
            ("D3", "Group_A", 1, 7),
            ("D4", "Group_B", 2, 8),
            ("D5", "Group_B", 1, 9),
        ):
            for c_idx in range(n_cores):
                sname = f"{donor_id}_core{c_idx + 1}"
                tma_prop_groups[sname] = grp
                for cell_idx in range(10):
                    tma_prop_rows.append(
                        {
                            "Image": sname,
                            "Donor": donor_id,
                            "Pos_X": float(cell_idx * 5),
                            "Pos_Y": 0.0,
                            "cell_type": "CD8_T" if cell_idx < n_cd8 else "Tumor",
                        }
                    )
        res_tma_prop = compute_cell_proportions(
            pd.DataFrame(tma_prop_rows),
            sample_col="Image",
            donor_col="Donor",
            group_map=tma_prop_groups,
            stat_test="welch_t",
        )
        sum_cd8_a = res_tma_prop.summary_df[
            (res_tma_prop.summary_df["Group"] == "Group_A")
            & (res_tma_prop.summary_df["cell_type"] == "CD8_T")
        ].iloc[0]
        stat_cd8 = res_tma_prop.stats_df[res_tma_prop.stats_df["cell_type"] == "CD8_T"].iloc[0]
        prop_donor_ok = (
            int(sum_cd8_a["N_Samples"]) == 6
            and int(sum_cd8_a["N_Donors"]) == 3
            and _approx_equal(sum_cd8_a["Mean_Proportion"], 0.40)
            and _approx_equal(sum_cd8_a["Mean_Proportion"], stat_cd8["mean1"])
            and _approx_equal(sum_cd8_a["SD_Proportion"], 0.30)
            and _approx_equal(sum_cd8_a["SEM_Proportion"], 0.30 / math.sqrt(3.0))
            and _approx_equal(sum_cd8_a["Mean_Percentage"], 40.0)
            and _approx_equal(sum_cd8_a["SEM_Percentage"], 30.0 / math.sqrt(3.0))
        )
        checks.append(
            _make_check(
                "phantom_4_donor_col_summary_df_parity",
                prop_donor_ok,
                f"N_Samples={sum_cd8_a['N_Samples']}, N_Donors={sum_cd8_a.get('N_Donors')}, Mean={sum_cd8_a['Mean_Proportion']:.4f}, SEM={sum_cd8_a['SEM_Proportion']:.4f}",
            )
        )
    except Exception as exc:
        checks.append(_make_check("phantom_4_exception", False, repr(exc)))

    return {
        "name": "phantom_4_proportions_clr_diversity",
        "passed": all(c["passed"] for c in checks),
        "checks": checks,
        "elapsed_s": time.perf_counter() - t0,
    }


def build_phantom_5_spatial_interactions(seed: int = 42) -> Dict[str, Any]:
    """Build Phantom 5 for homotypic diagonal rules, classical log2_fc, shells, and balanced NND.

    Part A (Single-sample / Lattice Graph + Homotypic Edge Rules):
    - ``SingletonA`` ($N_A = 1$ at ``(0, 0)``): zero valid self-pairs, so ``(SingletonA, SingletonA)``
      must be ``NaN`` across ``z_matrix``, ``log2fc_matrix``, ``q_matrix``, ``ccr_matrix`` and
      excluded from BH-FDR multiple-testing count ``m``.
    - ``DimerB`` ($N_B = 4$ as two tight dimers at dist 10): radius-15 graph has ``obs_BB = 4``
      directed edges; ``AnchorC`` at ``(500, 500)`` with concentric Layer-1 ``Shell1`` (2 cells
      at dist 20) and Layer-2 ``Shell2`` (2 cells at dist 40 chained at dist 20 from Layer-1).

    Part B (4-sample Cohort with Skewed Cell Counts for Sample-Balanced NND INT-2):
    - ``S1`` has 100 ``SourceX`` cells at distance ``10.0`` from ``TargetY``.
    - ``S2``, ``S3``, ``S4`` each have 1 ``SourceX`` cell at distance ``90.0`` from ``TargetY``.
    - Cell-pooled mean distance = ``(100*10 + 3*90)/103 = 1270/103``.
    - Sample-balanced NND (``pair_matrix`` & ``sample_mean_distance``) = ``(10 + 90 + 90 + 90)/4 = 70.0``.
    """
    _rng = np.random.default_rng(seed)
    _ = float(_rng.random())

    # Part A lattice across 4 balanced cohorts plus S1 singleton/dimers/shells
    rows_graph: List[Dict[str, Any]] = [
        {"Image": "S1", "Group": "Group_1", "Pos_X": 0.0, "Pos_Y": 0.0, "cell_type": "SingletonA"},
        {"Image": "S1", "Group": "Group_1", "Pos_X": 100.0, "Pos_Y": 0.0, "cell_type": "DimerB"},
        {"Image": "S1", "Group": "Group_1", "Pos_X": 110.0, "Pos_Y": 0.0, "cell_type": "DimerB"},
        {"Image": "S1", "Group": "Group_1", "Pos_X": 200.0, "Pos_Y": 0.0, "cell_type": "DimerB"},
        {"Image": "S1", "Group": "Group_1", "Pos_X": 210.0, "Pos_Y": 0.0, "cell_type": "DimerB"},
        {"Image": "S1", "Group": "Group_1", "Pos_X": 500.0, "Pos_Y": 500.0, "cell_type": "AnchorC"},
        {"Image": "S1", "Group": "Group_1", "Pos_X": 520.0, "Pos_Y": 500.0, "cell_type": "Shell1"},
        {"Image": "S1", "Group": "Group_1", "Pos_X": 480.0, "Pos_Y": 500.0, "cell_type": "Shell1"},
        {"Image": "S1", "Group": "Group_1", "Pos_X": 540.0, "Pos_Y": 500.0, "cell_type": "Shell2"},
        {"Image": "S1", "Group": "Group_1", "Pos_X": 460.0, "Pos_Y": 500.0, "cell_type": "Shell2"},
    ]
    df_lattice = pd.DataFrame(rows_graph)

    # Analytical expected undirected edges and configuration expectation on radius=15 graph of df_lattice:
    # Pairs within r<=15: (1,2) and (3,4) ONLY -> 4 directed edges = 2 undirected DimerB-DimerB edges.
    # S1 total N=10, DimerB N_B=4 -> directed expectation = 4 * (4*3)/(10*9) = 48/90 = 8/15;
    # halved undirected diagonal counts give obs=2.0, exp=4/15 = 0.266667, and log2((obs + 0.5)/(exp + 0.5)).
    obs_bb_directed = 4.0
    exp_bb_directed = 4.0 * (4.0 * 3.0) / (10.0 * 9.0)
    obs_bb_undirected = 0.5 * obs_bb_directed
    exp_bb_undirected = 0.5 * exp_bb_directed
    log2fc_bb_symmetric = math.log2((obs_bb_undirected + 0.5) / (exp_bb_undirected + 0.5))

    # Multi-sample singleton cohort for INT-1 cohort stats & FDR count
    rows_cohort: List[Dict[str, Any]] = []
    for s_idx, (sname, grp) in enumerate([("S1", "G1"), ("S2", "G1"), ("S3", "G2"), ("S4", "G2")]):
        base_x = s_idx * 500.0
        rows_cohort.append({"Image": sname, "Group": grp, "Pos_X": base_x + 0.0, "Pos_Y": 0.0, "cell_type": "SingletonA"})
        rows_cohort.append({"Image": sname, "Group": grp, "Pos_X": base_x + 10.0, "Pos_Y": 0.0, "cell_type": "DimerB"})
        rows_cohort.append({"Image": sname, "Group": grp, "Pos_X": base_x + 20.0, "Pos_Y": 0.0, "cell_type": "DimerB"})
    df_singleton_cohort = pd.DataFrame(rows_cohort)

    # Part B: NND skewed sample sizes (100 cells @ 10um vs 3x1 cell @ 90um)
    rows_nnd: List[Dict[str, Any]] = []
    for k in range(100):
        rows_nnd.append({"Image": "S1", "Group": "G1", "Pos_X": 0.0, "Pos_Y": float(k * 50), "cell_type": "SourceX"})
        rows_nnd.append({"Image": "S1", "Group": "G1", "Pos_X": 10.0, "Pos_Y": float(k * 50), "cell_type": "TargetY"})
    for sname, grp in (("S2", "G1"), ("S3", "G2"), ("S4", "G2")):
        rows_nnd.append({"Image": sname, "Group": grp, "Pos_X": 0.0, "Pos_Y": 0.0, "cell_type": "SourceX"})
        rows_nnd.append({"Image": sname, "Group": grp, "Pos_X": 90.0, "Pos_Y": 0.0, "cell_type": "TargetY"})
    df_nnd = pd.DataFrame(rows_nnd)

    # Cozi continuous-component multi-degree cluster (N=16 -> non-zero sigma_inc and sigma_cond)
    cozi_rows = [
        {
            "Image": "S_cozi",
            "Group": "G1",
            "Pos_X": float((i % 4) * 10.0),
            "Pos_Y": float((i // 4) * 10.0),
            "cell_type": "TypeA" if (i // 2) % 2 == 0 else "TypeB",
        }
        for i in range(16)
    ]
    df_cozi_cont = pd.DataFrame(cozi_rows)

    expected = {
        "dimer_bb_obs_directed": obs_bb_directed,
        "dimer_bb_expected_directed": exp_bb_directed,
        "dimer_bb_obs_undirected": obs_bb_undirected,
        "dimer_bb_expected_undirected": exp_bb_undirected,
        "dimer_bb_symmetric_log2fc": log2fc_bb_symmetric,
        "shell_layer1": {"Shell1": 2},
        "shell_layer2": {"Shell2": 2},
        "nnd_sample_balanced_mean": 70.0,
        "nnd_cell_pooled_mean": 1270.0 / 103.0,
    }

    return {
        "df_lattice": df_lattice,
        "df_singleton_cohort": df_singleton_cohort,
        "df_nnd": df_nnd,
        "df_cozi_cont": df_cozi_cont,
        "expected": expected,
    }


def verify_phantom_5_spatial_interactions(
    spec: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Verify Phantom 5 singleton NaN rules, symmetric diagonal log2_fc, shells, and NND."""
    t0 = time.perf_counter()
    data = spec or build_phantom_5_spatial_interactions()
    exp = data["expected"]
    checks: List[Dict[str, Any]] = []

    try:
        from iris_analyzer.graph import build_spatial_graph, compute_concentric_neighbor_layers
        from iris_analyzer.interactions import (
            compute_nearest_neighbor_distances,
            run_pairwise_interactions,
        )

        # Radius-15 interactions on lattice
        res_r15 = run_pairwise_interactions(
            data["df_lattice"],
            sample_col="Image",
            mode="radius",
            radius_um=15.0,
            microns_per_pixel=1.0,
            n_permutations=200,
            method="classical",
            random_state=42,
        )
        sing_nan_ok = (
            bool(np.isnan(res_r15.z_matrix.loc["SingletonA", "SingletonA"]))
            and bool(np.isnan(res_r15.log2fc_matrix.loc["SingletonA", "SingletonA"]))
            and bool(np.isnan(res_r15.q_matrix.loc["SingletonA", "SingletonA"]))
            and (
                res_r15.ccr_matrix is None
                or bool(np.isnan(res_r15.ccr_matrix.loc["SingletonA", "SingletonA"]))
            )
        )
        checks.append(
            _make_check(
                "phantom_5_singleton_diagonal_nan",
                sing_nan_ok,
                f"z={res_r15.z_matrix.loc['SingletonA', 'SingletonA']}, q={res_r15.q_matrix.loc['SingletonA', 'SingletonA']}",
            )
        )

        # Exact symmetric classical diagonal log2_fc on DimerB-DimerB (INT-4)
        bb_row = res_r15.pairwise_df[
            (res_r15.pairwise_df["source_type"] == "DimerB")
            & (res_r15.pairwise_df["target_type"] == "DimerB")
        ].iloc[0]
        obs_bb_actual = float(bb_row["observed_count"])
        exp_bb_actual = float(bb_row["expected_count"])
        bb_lfc = float(res_r15.log2fc_matrix.loc["DimerB", "DimerB"])
        expected_sym_lfc = math.log2((obs_bb_actual + 0.5) / (exp_bb_actual + 0.5))
        diag_ok = (
            _approx_equal(obs_bb_actual, exp["dimer_bb_obs_undirected"])
            and abs(exp_bb_actual - exp["dimer_bb_expected_undirected"]) < 0.15
            and _approx_equal(bb_lfc, expected_sym_lfc, rtol=1e-9, atol=1e-9)
            and abs(bb_lfc - exp["dimer_bb_symmetric_log2fc"]) < 0.15
        )
        checks.append(
            _make_check(
                "phantom_5_symmetric_diagonal_log2fc",
                diag_ok,
                f"log2fc(B,B)={bb_lfc:.6f} vs sym_formula={expected_sym_lfc:.6f} (obs={obs_bb_actual}, exp={exp_bb_actual:.4f})",
            )
        )

        # Cohort-level singleton exclusion from cohort_stats_df (INT-1)
        res_coh = run_pairwise_interactions(
            data["df_singleton_cohort"],
            sample_col="Image",
            mode="radius",
            radius_um=25.0,
            microns_per_pixel=1.0,
            n_permutations=50,
            group_map={"S1": "G1", "S2": "G1", "S3": "G2", "S4": "G2"},
            method="classical",
            random_state=42,
        )
        aa_stats = res_coh.cohort_stats_df[
            (res_coh.cohort_stats_df["source_type"] == "SingletonA")
            & (res_coh.cohort_stats_df["target_type"] == "SingletonA")
        ]
        fdr_excl_ok = len(aa_stats) == 0
        checks.append(
            _make_check(
                "phantom_5_singleton_excluded_from_fdr_m",
                fdr_excl_ok,
                f"SingletonA-SingletonA stats rows={len(aa_stats)}",
            )
        )

        # Concentric shell layers on radius=25 graph around AnchorC
        g25 = build_spatial_graph(
            data["df_lattice"],
            mode="radius",
            radius_um=25.0,
            microns_per_pixel=1.0,
            sample_col="Image",
        )
        layers = compute_concentric_neighbor_layers(
            g25,
            data["df_lattice"]["cell_type"].to_numpy(),
            ["AnchorC"],
            max_layers=2,
        )
        ldf = layers.layer_summary_df
        l1 = ldf[(ldf["layer"] == 1) & (ldf["count"] > 0)]
        l2 = ldf[(ldf["layer"] == 2) & (ldf["count"] > 0)]
        l1_map = dict(zip(l1["cell_type"].astype(str), l1["count"].astype(int)))
        l2_map = dict(zip(l2["cell_type"].astype(str), l2["count"].astype(int)))
        shell_ok = l1_map == exp["shell_layer1"] and l2_map == exp["shell_layer2"]
        checks.append(_make_check("phantom_5_concentric_shells", shell_ok, f"L1={l1_map}, L2={l2_map}"))

        # Sample-balanced NND pair_matrix vs skewed cell-pooled mean (INT-2)
        nnd = compute_nearest_neighbor_distances(
            data["df_nnd"],
            cell_type_col="cell_type",
            sample_col="Image",
            scale_factor=1.0,
            calibrated=True,
        )
        pm_val = float(nnd.pair_matrix.loc["SourceX", "TargetY"])
        sum_row = nnd.summary_df[
            (nnd.summary_df["source_type"] == "SourceX")
            & (nnd.summary_df["target_type"] == "TargetY")
        ].iloc[0]
        pooled_mat = getattr(nnd, "pooled_pair_matrix", None)
        pooled_val = (
            float(pooled_mat.loc["SourceX", "TargetY"])
            if pooled_mat is not None
            else float(sum_row["mean_distance"])
        )
        nnd_ok = (
            _approx_equal(pm_val, exp["nnd_sample_balanced_mean"])
            and _approx_equal(sum_row["sample_mean_distance"], exp["nnd_sample_balanced_mean"])
            and _approx_equal(sum_row["mean_distance"], exp["nnd_cell_pooled_mean"])
            and _approx_equal(pooled_val, exp["nnd_cell_pooled_mean"])
        )
        checks.append(
            _make_check(
                "phantom_5_nnd_sample_balanced",
                nnd_ok,
                f"pair_matrix={pm_val:.4f} (expected 70.0), pooled={pooled_val:.4f}",
            )
        )

        # Continuous COZI split (cozi_incidence_z + cozi_conditional_z) and NND scale_factor
        res_cozi_15 = run_pairwise_interactions(
            data["df_lattice"],
            sample_col="Image",
            mode="radius",
            radius_um=15.0,
            microns_per_pixel=1.0,
            n_permutations=100,
            method="cozi",
            random_state=42,
        )
        cozi15_df = res_cozi_15.pairwise_df
        cozi_has_cols = (
            "cozi_incidence_z" in cozi15_df.columns
            and "cozi_conditional_z" in cozi15_df.columns
            and "cozi_zscore" in cozi15_df.columns
        )
        aa_cozi = cozi15_df[
            (cozi15_df["source_type"] == "SingletonA") & (cozi15_df["target_type"] == "SingletonA")
        ].iloc[0]
        bb_cozi = cozi15_df[
            (cozi15_df["source_type"] == "DimerB") & (cozi15_df["target_type"] == "DimerB")
        ].iloc[0]

        res_cozi_cont = run_pairwise_interactions(
            data["df_cozi_cont"],
            sample_col="Image",
            mode="radius",
            radius_um=15.0,
            microns_per_pixel=1.0,
            n_permutations=120,
            method="cozi",
            random_state=42,
        )
        ab_cozi = res_cozi_cont.pairwise_df[
            (res_cozi_cont.pairwise_df["source_type"] == "TypeA")
            & (res_cozi_cont.pairwise_df["target_type"] == "TypeB")
        ].iloc[0]
        cozi_ok = (
            cozi_has_cols
            and bool(np.isnan(float(aa_cozi["cozi_incidence_z"])))
            and bool(np.isnan(float(aa_cozi["cozi_conditional_z"])))
            and bool(np.isfinite(float(bb_cozi["cozi_incidence_z"])))
            and bool(np.isnan(float(bb_cozi["cozi_conditional_z"])))
            and bool(np.isfinite(float(ab_cozi["cozi_incidence_z"])))
            and bool(np.isfinite(float(ab_cozi["cozi_conditional_z"])))
        )
        checks.append(
            _make_check(
                "phantom_5_cozi_continuous_components",
                cozi_ok,
                f"bb_inc={bb_cozi.get('cozi_incidence_z')}, ab_inc={ab_cozi.get('cozi_incidence_z')}, ab_cond={ab_cozi.get('cozi_conditional_z')}",
            )
        )

        nnd_scaled = compute_nearest_neighbor_distances(
            data["df_nnd"],
            cell_type_col="cell_type",
            sample_col="Image",
            scale_factor=0.5,
            calibrated=True,
        )
        scaled_ok = nnd_scaled.unit_label == "um" and _approx_equal(
            float(nnd_scaled.pair_matrix.loc["SourceX", "TargetY"]),
            0.5 * exp["nnd_sample_balanced_mean"],
        )
        checks.append(
            _make_check(
                "phantom_5_nnd_scale_factor",
                scaled_ok,
                f"unit={nnd_scaled.unit_label}, val={nnd_scaled.pair_matrix.loc['SourceX', 'TargetY']}",
            )
        )

        # Two-stage TMA donor Stouffer Meta-Z (1/sqrt(c_d) within donor -> Var_H0 == 1) + calibrated=False forwarding
        from iris_analyzer.interactions import _nanmean_unit_stack, _stouffer_unit_stack
        from iris_analyzer.neighborhoods import compute_inter_cn_coordination

        tma_inter_rows: List[Dict[str, Any]] = []
        for donor_id, n_cores in (("D1", 4), ("D2", 2)):
            for c_idx in range(n_cores):
                sname = f"{donor_id}_core{c_idx + 1}"
                for p_idx in range(6):
                    bx = float(p_idx * 40)
                    tma_inter_rows.append(
                        {"Image": sname, "Donor": donor_id, "Pos_X": bx, "Pos_Y": 0.0, "cell_type": "TypeA", "CN_ID": 0}
                    )
                    tma_inter_rows.append(
                        {"Image": sname, "Donor": donor_id, "Pos_X": bx + 4.0, "Pos_Y": 0.0, "cell_type": "TypeB", "CN_ID": 1}
                    )
                for p_idx in range(6):
                    tma_inter_rows.append(
                        {
                            "Image": sname,
                            "Donor": donor_id,
                            "Pos_X": float(p_idx * 40),
                            "Pos_Y": 120.0,
                            "cell_type": "TypeC",
                            "CN_ID": 2,
                        }
                    )
        df_tma_inter = pd.DataFrame(tma_inter_rows)
        res_tma_inter = run_pairwise_interactions(
            df_tma_inter,
            sample_col="Image",
            donor_col="Donor",
            mode="delaunay",
            microns_per_pixel=1.0,
            calibrated=False,
            n_permutations=120,
            method="classical",
            random_state=42,
        )
        rep_ab = res_tma_inter.replicates_df[
            (res_tma_inter.replicates_df["source_type"] == "TypeA")
            & (res_tma_inter.replicates_df["target_type"] == "TypeB")
        ]
        z_d1_cores = rep_ab[rep_ab["Donor"] == "D1"]["z_score"].to_numpy(dtype=float)
        z_d2_cores = rep_ab[rep_ab["Donor"] == "D2"]["z_score"].to_numpy(dtype=float)
        z_d1_stouffer = float(np.sum(z_d1_cores) / math.sqrt(len(z_d1_cores)))
        z_d2_stouffer = float(np.sum(z_d2_cores) / math.sqrt(len(z_d2_cores)))
        expected_two_stage_z = (z_d1_stouffer + z_d2_stouffer) / math.sqrt(2.0)
        shrunk_mean_z = (float(np.mean(z_d1_cores)) + float(np.mean(z_d2_cores))) / math.sqrt(2.0)
        actual_meta_z = float(res_tma_inter.z_matrix.loc["TypeA", "TypeB"])

        # Deterministic null variance verification across unequal core counts (c = 4, 2, 9)
        rng_null = np.random.default_rng(42)
        n_trials = 6000
        d1_null = _stouffer_unit_stack([rng_null.standard_normal((n_trials, 1)) for _ in range(4)])
        d2_null = _stouffer_unit_stack([rng_null.standard_normal((n_trials, 1)) for _ in range(2)])
        d3_null = _stouffer_unit_stack([rng_null.standard_normal((n_trials, 1)) for _ in range(9)])
        meta_null = _stouffer_unit_stack([d1_null, d2_null, d3_null])
        null_var = float(np.var(meta_null, ddof=1))
        rate_mean = _nanmean_unit_stack(
            [
                np.array([[10.0]], dtype=float),
                np.array([[14.0]], dtype=float),
            ]
        )
        cn_coord_df = compute_inter_cn_coordination(
            df_tma_inter,
            cn_col="CN_ID",
            sample_col="Image",
            donor_col="Donor",
            calibrated=False,
            n_permutations=120,
            method="classical",
            random_state=42,
            cn_names=["CN 0", "CN 1", "CN 2"],
        )
        stouffer_ok = (
            _approx_equal(actual_meta_z, expected_two_stage_z, rtol=1e-9, atol=1e-9)
            and abs(actual_meta_z - shrunk_mean_z) > 0.25
            and abs(null_var - 1.0) < 0.04
            and _approx_equal(float(rate_mean[0, 0]), 12.0)
            and res_tma_inter.metadata.get("calibrated") is False
            and _approx_equal(res_tma_inter.graph_result.params.get("max_edge_um"), 150.0)
            and _approx_equal(float(cn_coord_df.loc["CN 0", "CN 1"]), expected_two_stage_z, rtol=1e-9, atol=1e-9)
        )
        checks.append(
            _make_check(
                "phantom_5_donor_two_stage_stouffer_meta_z",
                stouffer_ok,
                f"meta_z={actual_meta_z:.4f} (expected {expected_two_stage_z:.4f}, shrunk={shrunk_mean_z:.4f}), null_var={null_var:.4f}",
            )
        )
    except Exception as exc:
        checks.append(_make_check("phantom_5_exception", False, repr(exc)))

    return {
        "name": "phantom_5_spatial_interactions",
        "passed": all(c["passed"] for c in checks),
        "checks": checks,
        "elapsed_s": time.perf_counter() - t0,
    }


def build_phantom_6_cellular_neighborhoods(seed: int = 42) -> Dict[str, Any]:
    """Build Phantom 6 with disjoint composition blocks for CN enrichment and rename propagation.

    Four samples (``S1, S2`` in ``Group_A``; ``S3, S4`` in ``Group_B``) each contain:
    - Immune compartment (``x in [0, 60]``): 20 ``B_cell`` + 20 ``CD4_T`` interleaved.
    - Tumor compartment (``x in [1000, 1060]``): 40 ``Tumor`` cells.

    With ``k=6`` and ``n_niches=2``, clustering yields clean separation between the immune
    niche (~50% ``B_cell``, ~50% ``CD4_T``) and the tumor core (100% ``Tumor``).
    """
    _rng = np.random.default_rng(seed)
    _ = float(_rng.random())

    rows: List[Dict[str, Any]] = []
    for s_idx, (sname, grp) in enumerate([("S1", "Group_A"), ("S2", "Group_A"), ("S3", "Group_B"), ("S4", "Group_B")]):
        # Immune compartment: 5x8 grid of alternating B_cell / CD4_T
        for k in range(40):
            gx = float((k % 8) * 8)
            gy = float((k // 8) * 8 + s_idx * 500)
            ct = "B_cell" if (k % 2 == 0) else "CD4_T"
            rows.append({"Image": sname, "Group": grp, "Pos_X": gx, "Pos_Y": gy, "cell_type": ct})
        # Tumor compartment shifted 1000 um away
        for k in range(40):
            gx = float(1000 + (k % 8) * 8)
            gy = float((k // 8) * 8 + s_idx * 500)
            rows.append({"Image": sname, "Group": grp, "Pos_X": gx, "Pos_Y": gy, "cell_type": "Tumor"})

    df = pd.DataFrame(rows)
    # Realistic mixed boundary + isolated + NaN-coord fixture for Spatial-LDA ELBO convergence and -1 Unassigned
    rng_lda = np.random.default_rng(seed + 20)
    lda_base = df[df["Image"] == "S1"].copy().reset_index(drop=True)
    for row_i in range(len(lda_base)):
        if float(rng_lda.random()) < 0.15:
            cur_ct = str(lda_base.at[row_i, "cell_type"])
            lda_base.at[row_i, "cell_type"] = "Tumor" if cur_ct != "Tumor" else "CD4_T"
    df_lda_iso = pd.concat(
        [
            lda_base,
            pd.DataFrame(
                [
                    {"Image": "S1", "Group": "Group_A", "Pos_X": 5000.0, "Pos_Y": 5000.0, "cell_type": "Tumor"},
                    {"Image": "S1", "Group": "Group_A", "Pos_X": float("nan"), "Pos_Y": 10.0, "cell_type": "B_cell"},
                ]
            ),
        ],
        ignore_index=True,
    )
    return {
        "df": df,
        "df_lda_iso": df_lda_iso,
        "group_map": {"S1": "Group_A", "S2": "Group_A", "S3": "Group_B", "S4": "Group_B"},
        "target_names": ("TLS Niche", "Tumor Core"),
        "expected": {
            "expected_baseline": {"B_cell": 0.25, "CD4_T": 0.25, "Tumor": 0.50},
            "expected_tls_niche_tumor_negative_enrichment": True,
            "expected_tumor_core_tumor_positive_enrichment": True,
        },
    }


def verify_phantom_6_cellular_neighborhoods(
    spec: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Verify Phantom 6 CN enrichment separation and 100% post-hoc rename propagation."""
    t0 = time.perf_counter()
    data = spec or build_phantom_6_cellular_neighborhoods()
    checks: List[Dict[str, Any]] = []

    try:
        import anndata as ad

        import iris_analyzer.neighborhoods as cn_mod

        res = cn_mod.run_moving_window_cn(
            data["df"],
            sample_col="Image",
            window_mode="knn",
            k_neighbors=6,
            n_niches=2,
            cluster_method="kmeans",
            compute_coordination=True,
            n_permutations=30,
            random_state=42,
        )

        # Identify which CN is Tumor-dominated vs immune-dominated
        l2 = res.log2_enrichment_df
        tumor_cn = str(l2["Tumor"].idxmax())
        immune_cn = [str(idx) for idx in l2.index if str(idx) != tumor_cn][0]

        enrich_ok = (
            float(l2.loc[tumor_cn, "Tumor"]) > 0.5
            and float(l2.loc[immune_cn, "B_cell"]) > 0.5
            and float(l2.loc[immune_cn, "CD4_T"]) > 0.5
            and float(l2.loc[immune_cn, "Tumor"]) < -2.0
        )
        checks.append(
            _make_check(
                "phantom_6_niche_enrichment_separation",
                enrich_ok,
                f"immune={immune_cn} (Tumor={l2.loc[immune_cn, 'Tumor']:.2f}), tumor={tumor_cn} (Tumor={l2.loc[tumor_cn, 'Tumor']:.2f})",
            )
        )

        # Post-hoc rename propagation across every table + metadata + AnnData uns (CN-1)
        rename_fn = getattr(cn_mod, "rename_cellular_neighborhood_result", None)
        if rename_fn is None:
            checks.append(
                _make_check(
                    "phantom_6_cn1_rename_propagation",
                    False,
                    "rename_cellular_neighborhood_result not found in iris_analyzer.neighborhoods",
                )
            )
        else:
            rename_map = {immune_cn: "TLS Niche", tumor_cn: "Tumor Core"}
            stats_before = cn_mod.compute_cn_cohort_stats(res.replicates_df, data["group_map"])
            setattr(res, "stats_df", stats_before)

            renamed = rename_fn(res, rename_map)
            if renamed is None:
                renamed = res

            adata = ad.AnnData(X=np.zeros((len(renamed.updated_df), 1), dtype=np.float32))
            adata.obs["Image"] = renamed.updated_df["Image"].astype(str).to_numpy()
            renamed.write_to_anndata(adata)

            target_set = {"TLS Niche", "Tumor Core"}
            stale_set = {immune_cn, tumor_cn}

            df_names = set(renamed.updated_df["Cellular_Neighborhood"].astype(str).unique())
            l2_names = set(str(x) for x in renamed.log2_enrichment_df.index)
            rep_names = set(renamed.replicates_df["Cellular_Neighborhood"].astype(str).unique())
            meta_names = set(str(x) for x in renamed.metadata.get("cn_names", []))

            comp_df = getattr(renamed, "composition_df", None)
            comp_ok = comp_df is None or (
                set(str(x) for x in comp_df.index) == target_set
                and not (set(str(x) for x in comp_df.index) & stale_set)
            )

            stats_after = getattr(renamed, "stats_df", None)
            if stats_after is None:
                stats_after = cn_mod.compute_cn_cohort_stats(renamed.replicates_df, data["group_map"])
            cn_col_stats = "Cellular_Neighborhood" if "Cellular_Neighborhood" in stats_after.columns else (
                "cell_type" if "cell_type" in stats_after.columns else None
            )
            stats_ok = cn_col_stats is not None and set(stats_after[cn_col_stats].astype(str).unique()) == target_set

            coord_ok = renamed.inter_cn_coordination is None or (
                set(str(x) for x in renamed.inter_cn_coordination.index) == target_set
                and set(str(x) for x in renamed.inter_cn_coordination.columns) == target_set
            )
            ccr_ok = renamed.inter_cn_ccr is None or (
                set(str(x) for x in renamed.inter_cn_ccr.index) == target_set
                and set(str(x) for x in renamed.inter_cn_ccr.columns) == target_set
            )

            uns = adata.uns.get("iris_neighborhoods", {})
            uns_obs = set(adata.obs["Cellular_Neighborhood"].astype(str).unique())
            uns_meta_names = set(str(x) for x in uns.get("metadata", {}).get("cn_names", []))
            uns_rep = uns.get("replicates")
            uns_rep_ok = isinstance(uns_rep, pd.DataFrame) and set(uns_rep["Cellular_Neighborhood"].astype(str).unique()) == target_set
            uns_coord = uns.get("inter_cn_coordination")
            uns_coord_ok = (
                not isinstance(uns_coord, pd.DataFrame)
                or uns_coord.empty
                or set(str(x) for x in uns_coord.index) == target_set
            )

            prop_ok = (
                df_names == target_set
                and l2_names == target_set
                and rep_names == target_set
                and meta_names == target_set
                and uns_obs == target_set
                and uns_meta_names == target_set
                and comp_ok
                and stats_ok
                and coord_ok
                and ccr_ok
                and uns_rep_ok
                and uns_coord_ok
            )
            checks.append(
                _make_check(
                    "phantom_6_cn1_rename_propagation",
                    prop_ok,
                    f"updated_df={sorted(df_names)}, uns_meta={sorted(uns_meta_names)}, comp_ok={comp_ok}, coord_ok={coord_ok}",
                )
            )

        # Spatial-LDA ELBO convergence + isolated/NaN-coord -1 Unassigned check
        res_lda = cn_mod.run_spatial_lda(
            data["df_lda_iso"],
            sample_col="Image",
            n_topics=2,
            difference_penalty=0.25,
            radius_um=25.0,
            max_iters=35,
            random_state=42,
        )
        iso_rows = res_lda.updated_df.iloc[-2:]
        lda_conv_ok = (
            bool(res_lda.metadata.get("converged", False))
            and 1 <= len(res_lda.elbo_history) <= 35
            and int(res_lda.metadata.get("n_unassigned", -1)) == 2
            and all(int(v) == -1 for v in iso_rows["Cellular_Neighborhood_ID"].tolist())
            and all(str(v) == "Unassigned" for v in iso_rows["Cellular_Neighborhood"].tolist())
        )
        checks.append(
            _make_check(
                "phantom_6_spatial_lda_elbo_and_unassigned",
                lda_conv_ok,
                f"converged={res_lda.metadata.get('converged')}, iters={len(res_lda.elbo_history)}, n_unassigned={res_lda.metadata.get('n_unassigned')}",
            )
        )

        # Strict ' + ' splitting preserves '+' inside renamed CNs like 'CD4+ T Niche'
        if rename_fn is not None:
            res_plus = cn_mod.run_moving_window_cn(
                data["df"],
                sample_col="Image",
                window_mode="knn",
                k_neighbors=6,
                n_niches=2,
                cluster_method="kmeans",
                compute_coordination=False,
                compute_spatial_contexts=True,
                random_state=42,
            )
            renamed_plus = rename_fn(res_plus, {"CN 0": "CD4+ T Niche", "CN 1": "Tumor Core"})
            ctx_vals = set(renamed_plus.updated_df["Spatial_Context"].astype(str).tolist())
            plus_ok = any("CD4+ T Niche" in v for v in ctx_vals) and not any(
                "CD4 + T Niche" in v for v in ctx_vals
            )
            checks.append(
                _make_check(
                    "phantom_6_spatial_context_plus_in_name",
                    plus_ok,
                    f"ctx_samples={sorted(ctx_vals)[:3]}",
                )
            )
    except Exception as exc:
        checks.append(_make_check("phantom_6_exception", False, repr(exc)))

    return {
        "name": "phantom_6_cellular_neighborhoods",
        "passed": all(c["passed"] for c in checks),
        "checks": checks,
        "elapsed_s": time.perf_counter() - t0,
    }


def build_phantom_7_cohort_statistics_and_fdr(seed: int = 42) -> Dict[str, Any]:
    """Build Phantom 7 for BH-FDR significance flips, parametric/nonparametric tests, and pairing.

    Four balanced groups (``n=8`` samples each, 3 cells per sample, paired ``Patient`` IDs):
    - ``Group_A`` vs ``Group_B``: large separation -> BH-FDR ``q < 0.001`` (``***`` / ``****``).
    - ``Group_A`` vs ``Group_C``: exact raw ``0.01 < p < 0.05`` (Mann-Whitney ``0.037918``,
      Welch/Student ``~0.0361``), yet after BH-FDR correction ``q > 0.05`` (``~0.054-0.057``,
      ``"ns"``)!
    """
    _rng = np.random.default_rng(seed)
    _ = float(_rng.random())

    series_by_group = {
        "Group_A": np.array([10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0, 17.0], dtype=float),
        "Group_B": np.array([40.0, 41.0, 42.0, 43.0, 44.0, 45.0, 46.0, 47.0], dtype=float),
        "Group_C": np.array([12.4, 13.7, 15.1, 16.1, 17.1, 18.1, 19.1, 20.1], dtype=float),
        "Group_D": np.array([11.8, 13.2, 14.5, 15.5, 16.5, 17.5, 18.5, 19.5], dtype=float),
    }

    rows: List[Dict[str, Any]] = []
    group_map: Dict[str, str] = {}
    for grp, arr in series_by_group.items():
        for i, val in enumerate(arr):
            sname = f"{grp}_S{i}"
            group_map[sname] = grp
            for c_idx in range(3):
                rows.append(
                    {
                        "Image": sname,
                        "Group": grp,
                        "Patient": f"Patient_{i}",
                        "Pos_X": float(i * 20 + c_idx),
                        "Pos_Y": 10.0,
                        "cell_type": "Tumor",
                        "metric": float(val),
                    }
                )
    df = pd.DataFrame(rows)

    # Exact closed-form SciPy baselines for comparisons against Group_A
    mw_ab = scipy_stats.mannwhitneyu(series_by_group["Group_A"], series_by_group["Group_B"], alternative="two-sided")
    mw_ac = scipy_stats.mannwhitneyu(series_by_group["Group_A"], series_by_group["Group_C"], alternative="two-sided")
    mw_ad = scipy_stats.mannwhitneyu(series_by_group["Group_A"], series_by_group["Group_D"], alternative="two-sided")
    wt_ac = scipy_stats.ttest_ind(series_by_group["Group_A"], series_by_group["Group_C"], equal_var=False)
    st_ac = scipy_stats.ttest_ind(series_by_group["Group_A"], series_by_group["Group_C"], equal_var=True)
    kw_all = scipy_stats.kruskal(*series_by_group.values())
    f_all = scipy_stats.f_oneway(*series_by_group.values())
    # Paired Wilcoxon on 8 constant +30.0 diffs: exact two-sided p = 2 * 2^(-8) = 1/128 = 0.0078125
    wilcox_p_exact = 2.0 ** (-7)

    # Two-stage TMA donor aggregation fixture: Donor D1 (10 cores @ 10.0) & D2 (1 core @ 12.0) in GX
    # vs Donor D3 (10 cores @ 50.0) & D4 (1 core @ 52.0) in GY -> exact donor N=(2, 2), NOT (11, 11)
    tma_rows: List[Dict[str, Any]] = []
    for donor_id, grp, n_cores, val in (
        ("D1", "Group_X", 10, 10.0),
        ("D2", "Group_X", 1, 12.0),
        ("D3", "Group_Y", 10, 50.0),
        ("D4", "Group_Y", 1, 52.0),
    ):
        for c_i in range(n_cores):
            sname = f"{donor_id}_core{c_i + 1}"
            for cell_i in range(4):
                tma_rows.append(
                    {
                        "Sample": sname,
                        "Donor": donor_id,
                        "Group": grp,
                        "Pos_X": float(c_i * 10 + cell_i),
                        "Pos_Y": 0.0,
                        "cell_type": "Tumor",
                        "metric": float(val),
                    }
                )
    df_tma = pd.DataFrame(tma_rows)
    donor_t = scipy_stats.ttest_ind([10.0, 12.0], [50.0, 52.0], equal_var=False)

    expected = {
        "group_map": group_map,
        "mw_ab_p": float(mw_ab.pvalue),
        "mw_ac_p": float(mw_ac.pvalue),
        "mw_ad_p": float(mw_ad.pvalue),
        "wt_ac_p": float(wt_ac.pvalue),
        "st_ac_p": float(st_ac.pvalue),
        "kw_p": float(kw_all.pvalue),
        "anova_p": float(f_all.pvalue),
        "wilcoxon_ab_p": wilcox_p_exact,
        "pairs_vs_a": [("Group_A", "Group_B"), ("Group_A", "Group_C"), ("Group_A", "Group_D")],
        "tma_donor_wt_p": float(donor_t.pvalue),
    }

    return {
        "df": df,
        "df_tma": df_tma,
        "series_by_group": series_by_group,
        "expected": expected,
    }


def verify_phantom_7_cohort_statistics_and_fdr(
    spec: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Verify Phantom 7 FDR q-value reversals, statistical test parity, and infer_sample_group_map."""
    t0 = time.perf_counter()
    data = spec or build_phantom_7_cohort_statistics_and_fdr()
    exp = data["expected"]
    checks: List[Dict[str, Any]] = []

    try:
        import iris_common.engine.statistics as stat_mod
        from iris_common.engine.statistics import run_group_comparison

        # Mann-Whitney BH-FDR flip check (A vs C raw p < 0.05 yet q > 0.05 -> ns) + Kruskal omnibus
        mw_res = run_group_comparison(
            data["df"],
            "metric",
            "Group",
            test="mann_whitney",
            correction="fdr_bh",
            pairs=exp["pairs_vs_a"],
        )
        kw_res = run_group_comparison(
            data["df"],
            "metric",
            "Group",
            test="kruskal",
            correction="fdr_bh",
        )
        mw_by_pair = {frozenset((r.group1, r.group2)): r for r in mw_res}
        ab_mw = mw_by_pair[frozenset(("Group_A", "Group_B"))]
        ac_mw = mw_by_pair[frozenset(("Group_A", "Group_C"))]
        mw_ok = (
            _approx_equal(ab_mw.p_value, exp["mw_ab_p"])
            and ab_mw.q_value < 0.01
            and ab_mw.significant is True
            and _approx_equal(ac_mw.p_value, exp["mw_ac_p"])
            and 0.01 < ac_mw.p_value < 0.05
            and ac_mw.q_value > 0.05
            and ac_mw.significant is False
            and ac_mw.significance_label == "ns"
            and _approx_equal(kw_res[0].omnibus_p_value, exp["kw_p"])
        )
        checks.append(
            _make_check(
                "phantom_7_mw_fdr_flip_and_kruskal",
                mw_ok,
                f"AB q={ab_mw.q_value:.6f} ({ab_mw.significance_label}), AC p={ac_mw.p_value:.6f}->q={ac_mw.q_value:.6f} ({ac_mw.significance_label}), kw_p={kw_res[0].omnibus_p_value:.6f}",
            )
        )

        # Welch t + Student t + ANOVA omnibus check
        wt_res = run_group_comparison(
            data["df"],
            "metric",
            "Group",
            test="welch_t",
            correction="fdr_bh",
            pairs=exp["pairs_vs_a"],
        )
        st_res = run_group_comparison(
            data["df"],
            "metric",
            "Group",
            test="student_t",
            correction="fdr_bh",
            pairs=exp["pairs_vs_a"],
        )
        anova_res = run_group_comparison(
            data["df"],
            "metric",
            "Group",
            test="anova",
            correction="fdr_bh",
        )
        ac_wt = {frozenset((r.group1, r.group2)): r for r in wt_res}[frozenset(("Group_A", "Group_C"))]
        ac_st = {frozenset((r.group1, r.group2)): r for r in st_res}[frozenset(("Group_A", "Group_C"))]
        t_ok = (
            _approx_equal(ac_wt.p_value, exp["wt_ac_p"])
            and ac_wt.q_value > 0.05
            and _approx_equal(ac_st.p_value, exp["st_ac_p"])
            and ac_st.q_value > 0.05
            and _approx_equal(anova_res[0].omnibus_p_value, exp["anova_p"])
        )
        checks.append(
            _make_check(
                "phantom_7_welch_student_anova",
                t_ok,
                f"welch AC p={ac_wt.p_value:.6f} q={ac_wt.q_value:.6f}, student AC p={ac_st.p_value:.6f} q={ac_st.q_value:.6f}, anova_p={anova_res[0].omnibus_p_value:.3e}",
            )
        )

        # Paired Wilcoxon exact 2^-7 check
        df_ab = data["df"][data["df"]["Group"].isin(["Group_A", "Group_B"])]
        w_res = run_group_comparison(
            df_ab,
            "metric",
            "Group",
            test="wilcoxon",
            paired_by="Patient",
        )
        wil_ok = _approx_equal(w_res[0].p_value, exp["wilcoxon_ab_p"])
        checks.append(
            _make_check(
                "phantom_7_paired_wilcoxon",
                wil_ok,
                f"wilcoxon p={w_res[0].p_value:.7f} (expected {exp['wilcoxon_ab_p']:.7f})",
            )
        )

        # infer_sample_group_map check (VIS-2)
        infer_fn = getattr(stat_mod, "infer_sample_group_map", None)
        if infer_fn is None:
            checks.append(
                _make_check(
                    "phantom_7_infer_sample_group_map",
                    False,
                    "infer_sample_group_map not found in iris_common.engine.statistics",
                )
            )
        else:
            inferred = infer_fn(data["df"], sample_col="Image")
            infer_ok = inferred == exp["group_map"]
            checks.append(
                _make_check(
                    "phantom_7_infer_sample_group_map",
                    infer_ok,
                    f"inferred_count={len(inferred) if isinstance(inferred, dict) else None}",
                )
            )

        # TMA two-stage donor_col aggregation (cell -> sample -> donor -> n=(2, 2), NOT (11, 11))
        tma_res = run_group_comparison(
            data["df_tma"],
            "metric",
            "Group",
            sample_col="Sample",
            donor_col="Donor",
            test="welch_t",
        )
        tma_row = tma_res[0]
        donor_ok = (
            tma_row.n1 == 2
            and tma_row.n2 == 2
            and tma_row.aggregation_level == "donor"
            and _approx_equal(tma_row.p_value, exp["tma_donor_wt_p"], rtol=1e-6, atol=1e-6)
        )
        checks.append(
            _make_check(
                "phantom_7_tma_donor_col_aggregation",
                donor_ok,
                f"n=({tma_row.n1}, {tma_row.n2}), level={tma_row.aggregation_level}, p={tma_row.p_value:.6f}",
            )
        )

        # NaN p-values preserve NaN q_value and 'N/A' star label (never coerced to 1.0/'ns')
        q_nan_arr = stat_mod.adjust_pvalues(np.array([0.002, float("nan")], dtype=float), method="fdr_bh")
        nan_q_ok = (
            math.isfinite(float(q_nan_arr[0]))
            and _approx_equal(float(q_nan_arr[0]), 0.002)
            and bool(np.isnan(float(q_nan_arr[1])))
            and stat_mod.format_significance_stars(float(q_nan_arr[1])) == "N/A"
        )
        checks.append(
            _make_check(
                "phantom_7_nan_pvalue_preserves_nan_qvalue",
                nan_q_ok,
                f"q={q_nan_arr.tolist()}, star={stat_mod.format_significance_stars(float(q_nan_arr[1]))}",
            )
        )

        # Ban silent cell-level fallback & positional unpaired Wilcoxon slicing
        banned_fallback_raised = False
        try:
            run_group_comparison(
                data["df_tma"].drop(columns=["Sample"]),
                "metric",
                "Group",
                sample_col=None,
                aggregate_by_sample=True,
                test="mann_whitney",
            )
        except ValueError:
            banned_fallback_raised = True

        unpaired_wilcoxon_raised = False
        try:
            df_ab_bad = df_ab.copy()
            df_ab_bad.loc[df_ab_bad["Group"] == "Group_B", "Patient"] = [
                f"Other_{i}" for i in range(int((df_ab_bad["Group"] == "Group_B").sum()))
            ]
            run_group_comparison(df_ab_bad, "metric", "Group", test="wilcoxon", paired_by="Patient")
        except ValueError:
            unpaired_wilcoxon_raised = True

        guards_ok = banned_fallback_raised and unpaired_wilcoxon_raised
        checks.append(
            _make_check(
                "phantom_7_strict_sample_and_paired_guards",
                guards_ok,
                f"fallback_err={banned_fallback_raised}, wilcoxon_err={unpaired_wilcoxon_raised}",
            )
        )

        # Omnibus post-hoc gate, joint-rank Dunn mean_rank_diff_norm sign parity, and overlap/unmatched notes
        # 1) Non-significant 4-group omnibus (p_omnibus > 0.05) gates unadjusted pairwise star claims
        null_omn_rows: List[Dict[str, Any]] = []
        for grp_name, vals_g in (
            ("G1", [10.0, 11.0, 12.0, 13.0, 14.0]),
            ("G2", [13.2, 14.2, 15.2, 16.2, 17.2]),
            ("G3", [11.5, 12.5, 13.5, 14.5, 15.5]),
            ("G4", [11.8, 12.8, 13.8, 14.8, 15.8]),
        ):
            for idx_v, v_num in enumerate(vals_g):
                null_omn_rows.append(
                    {"Image": f"{grp_name}_{idx_v}", "Group": grp_name, "metric": v_num}
                )
        df_null_omn = pd.DataFrame(null_omn_rows)
        kw_gated = run_group_comparison(
            df_null_omn, "metric", "Group", test="kruskal", correction="none"
        )
        g12_kw = [r for r in kw_gated if {r.group1, r.group2} == {"G1", "G2"}][0]
        omn_gate_ok = (
            g12_kw.omnibus_p_value is not None
            and g12_kw.omnibus_p_value >= 0.05
            and g12_kw.q_value < 0.05
            and g12_kw.significant is False
            and g12_kw.significance_label == "ns"
        )

        # 2) Skewed 3-group cohort where joint-rank Dunn Z > 0 (+7/48) while pairwise MWU rank-biserial < 0 (-1/3)
        dunn_sign_rows: List[Dict[str, Any]] = []
        for grp_name, vals_g in (
            ("GA", [1.0, 2.0, 100.0]),
            ("GB", [3.0, 4.0, 5.0]),
            ("GC", [6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0, 13.0, 14.0, 15.0]),
        ):
            for idx_v, v_num in enumerate(vals_g):
                dunn_sign_rows.append(
                    {"Image": f"{grp_name}_{idx_v}", "Group": grp_name, "metric": v_num}
                )
        dunn_res = run_group_comparison(
            pd.DataFrame(dunn_sign_rows), "metric", "Group", test="kruskal"
        )
        ab_dunn = [r for r in dunn_res if r.group1 == "GA" and r.group2 == "GB"][0]
        dunn_eff_ok = (
            ab_dunn.effect_size_name == "mean_rank_diff_norm"
            and ab_dunn.statistic > 0.0
            and ab_dunn.effect_size is not None
            and _approx_equal(ab_dunn.effect_size, 7.0 / 48.0)
        )

        # 3) Unpaired overlapping donor_col warning + paired dropped unmatched subject note
        ov_unpaired = run_group_comparison(
            df_ab,
            "metric",
            "Group",
            sample_col="Image",
            donor_col="Patient",
            test="mann_whitney",
        )
        df_partial_pair = pd.concat(
            [
                df_ab,
                pd.DataFrame(
                    [
                        {
                            "Image": "Extra_A",
                            "Group": "Group_A",
                            "Patient": "Patient_Unmatched",
                            "Pos_X": 0.0,
                            "Pos_Y": 0.0,
                            "cell_type": "Tumor",
                            "metric": 99.0,
                        }
                    ]
                ),
            ],
            ignore_index=True,
        )
        w_partial = run_group_comparison(
            df_partial_pair, "metric", "Group", test="wilcoxon_paired", paired_by="Patient"
        )
        tp_partial = run_group_comparison(
            df_partial_pair, "metric", "Group", test="ttest_paired", paired_by="Patient"
        )
        notes_ok = (
            "paired" in ov_unpaired[0].note.lower()
            and "unmatched" in w_partial[0].note.lower()
            and w_partial[0].n1 == 8
            and "unmatched" in tp_partial[0].note.lower()
            and tp_partial[0].n1 == 8
        )
        checks.append(
            _make_check(
                "phantom_7_omnibus_gate_dunn_eff_and_overlap_notes",
                bool(omn_gate_ok and dunn_eff_ok and notes_ok),
                f"omn_gate={omn_gate_ok}, dunn_eff={ab_dunn.effect_size:.6f}, notes_ok={notes_ok}",
            )
        )
    except Exception as exc:
        checks.append(_make_check("phantom_7_exception", False, repr(exc)))

    return {
        "name": "phantom_7_cohort_statistics_and_fdr",
        "passed": all(c["passed"] for c in checks),
        "checks": checks,
        "elapsed_s": time.perf_counter() - t0,
    }


def verify_h5ad_roundtrip_and_batch_export(seed: int = 42) -> Dict[str, Any]:
    """Verify headless .h5ad round-trip fidelity and run_spatial_batch_export coherence."""
    t0 = time.perf_counter()
    checks: List[Dict[str, Any]] = []

    try:
        from iris_analyzer.batch_export import SpatialBatchExportConfig, run_spatial_batch_export
        from iris_analyzer.density import compute_cell_density
        from iris_common.anndata_io import (
            anndata_to_dataframe,
            read_spatial_anndata,
            write_spatial_anndata,
        )

        p3 = build_phantom_3_density_and_rois(seed=seed)
        df_in = p3["df_hull"].copy()
        df_in["Sample"] = df_in["Image"]
        # Add an unannotated row per group carrying categorical empty string ""
        extra = pd.DataFrame(
            [
                {"Image": "S1_dense", "Sample": "S1_dense", "Group": "Group_A", "Pos_X": 130.0, "Pos_Y": 130.0, "cell_type": ""},
                {"Image": "S4_mod", "Sample": "S4_mod", "Group": "Group_B", "Pos_X": 130.0, "Pos_Y": 130.0, "cell_type": ""},
            ]
        )
        df_rt_in = pd.concat([df_in, extra], ignore_index=True)
        df_rt_in["cell_type"] = pd.Categorical(
            df_rt_in["cell_type"],
            categories=["Tumor", "T_cell", ""],
        )

        with tempfile.TemporaryDirectory(prefix="iris_gt_roundtrip_") as tmpdir:
            tmp_path = Path(tmpdir)
            h5ad_path = tmp_path / "phantom_cohort.h5ad"
            write_spatial_anndata(df_rt_in, h5ad_path)
            adata_loaded = read_spatial_anndata(h5ad_path)
            df_loaded = anndata_to_dataframe(adata_loaded)

            has_cols = all(c in adata_loaded.obs.columns for c in ("Image", "Sample", "Group", "cell_type"))
            empty_count_in = int((df_rt_in["cell_type"].astype(str) == "").sum())
            empty_count_out = int((adata_loaded.obs["cell_type"].astype(str) == "").sum())
            nan_str_out = int((adata_loaded.obs["cell_type"].astype(str) == "nan").sum())
            rt_ok = (
                has_cols
                and len(df_loaded) == len(df_rt_in)
                and empty_count_out == empty_count_in
                and nan_str_out == 0
                and list(df_loaded["Group"].astype(str)) == list(df_rt_in["Group"].astype(str))
            )
            checks.append(
                _make_check(
                    "h5ad_roundtrip_group_sample_empty_cat",
                    rt_ok,
                    f"n_obs={adata_loaded.n_obs}, empty_in={empty_count_in}, empty_out={empty_count_out}, nan_str={nan_str_out}",
                )
            )

            out_dir = tmp_path / "batch_export"
            cfg = SpatialBatchExportConfig(
                output_dir=out_dir,
                export_mode="results_only",
                run_density=True,
                run_proportions=True,
                run_interactions=True,
                run_neighborhoods=True,
                sample_col="Image",
                cell_type_col="cell_type",
                scale_factor=1.0,
                scale_calibrated=True,
                image_shapes=p3["image_shapes"],
                group_map=p3["group_map_hull"],
                density_unit="mm2",
                alpha_ratio=0.5,
                n_permutations=20,
                cn_k=3,
                cn_n_niches=2,
            )
            bres = run_spatial_batch_export(adata_loaded, cfg)
            no_errors = len(bres.errors) == 0
            has_artifacts = (
                bres.report_xlsx_path is not None
                and bres.report_xlsx_path.exists()
                and bres.manifest_path is not None
                and bres.manifest_path.exists()
                and len(bres.written_tables) >= 15
            )
            # Compare Batch Export density directly against compute_cell_density (auto_concave_hull >> 9.0 rectangular fallback)
            eng_den = compute_cell_density(
                adata_loaded,
                sample_col="Image",
                scale_factor=1.0,
                image_shapes=p3["image_shapes"],
                group_map=p3["group_map_hull"],
                unit="mm2",
                alpha_ratio=cfg.alpha_ratio,
                area_mode=cfg.area_mode,
            )
            eng_s1 = eng_den.replicates_df[
                (eng_den.replicates_df["Image"] == "S1_dense")
                & (eng_den.replicates_df["cell_type"] == "Tumor")
            ].iloc[0]
            s1_tum = bres.density_result.replicates_df[
                (bres.density_result.replicates_df["Image"] == "S1_dense")
                & (bres.density_result.replicates_df["cell_type"] == "Tumor")
            ].iloc[0]
            batch_ok = (
                no_errors
                and has_artifacts
                and _approx_equal(s1_tum["Density"], eng_s1["Density"], rtol=1e-9, atol=1e-9)
                and float(s1_tum["Density"]) > 100.0
            )
            checks.append(
                _make_check(
                    "spatial_batch_export_h5ad_pipeline",
                    batch_ok,
                    f"errors={bres.errors}, tables={len(bres.written_tables)}, S1_density={s1_tum['Density']:.4f}, eng={eng_s1['Density']:.4f}",
                )
            )

            # Verify donor_col propagation + NaN unmeasurable area inside batch export
            p7 = build_phantom_7_cohort_statistics_and_fdr(seed=seed)
            tma_in = p7["df_tma"].copy()
            tma_in["cell_type"] = np.where(
                np.arange(len(tma_in)) % 2 == 0, "Tumor", "CD8_T"
            )
            donor_out_dir = tmp_path / "batch_export_donor"
            cfg_donor = SpatialBatchExportConfig(
                output_dir=donor_out_dir,
                export_mode="results_only",
                sample_col="Sample",
                donor_col="Donor",
                cell_type_col="cell_type",
                scale_factor=1.0,
                scale_calibrated=True,
                n_permutations=10,
                cn_k=2,
                cn_n_niches=2,
            )
            bres_donor = run_spatial_batch_export(tma_in, cfg_donor)
            import json

            manifest_data = json.loads(bres_donor.manifest_path.read_text(encoding="utf-8"))
            donor_prop_stats = bres_donor.proportion_result.stats_df
            donor_ok = (
                len(bres_donor.errors) == 0
                and manifest_data["parameters"].get("donor_col") == "Donor"
                and not donor_prop_stats.empty
                and (donor_prop_stats["aggregation_level"] == "donor").all()
                and (donor_prop_stats["n1"] == 2).all()
                and (donor_prop_stats["n2"] == 2).all()
            )
            checks.append(
                _make_check(
                    "spatial_batch_export_donor_col_tma",
                    donor_ok,
                    f"manifest_donor={manifest_data['parameters'].get('donor_col')}, prop_rows={len(donor_prop_stats)}",
                )
            )
    except Exception as exc:
        checks.append(_make_check("h5ad_batch_exception", False, repr(exc)))

    return {
        "name": "h5ad_roundtrip_and_batch_export",
        "passed": all(c["passed"] for c in checks),
        "checks": checks,
        "elapsed_s": time.perf_counter() - t0,
    }


def verify_all_synthetic_ground_truth(verbose: bool = False) -> Dict[str, Any]:
    """Run all 7 analytical ground-truth phantoms plus AnnData round-trip and batch export.

    Returns a dictionary ``{"all_passed", "passed_count", "total_count", "checks", "elapsed_s"}``
    suitable for both programmatic inspection and ``iris verify-ground-truth --json``.
    """
    t0 = time.perf_counter()
    suites = (
        verify_phantom_1_subcellular_compartments,
        verify_phantom_2_phenotyping_evaluation,
        verify_phantom_3_density_and_rois,
        verify_phantom_4_proportions_clr_diversity,
        verify_phantom_5_spatial_interactions,
        verify_phantom_6_cellular_neighborhoods,
        verify_phantom_7_cohort_statistics_and_fdr,
        verify_h5ad_roundtrip_and_batch_export,
    )

    flat_checks: List[Dict[str, Any]] = []
    suite_summaries: List[Dict[str, Any]] = []
    for runner in suites:
        result = runner()
        suite_summaries.append(
            {
                "name": result["name"],
                "passed": bool(result["passed"]),
                "elapsed_s": float(result["elapsed_s"]),
            }
        )
        for item in result["checks"]:
            flat_checks.append(
                {
                    "suite": result["name"],
                    "name": item["name"],
                    "passed": bool(item["passed"]),
                    "detail": item["detail"],
                }
            )
        if verbose:
            status = "PASS" if result["passed"] else "FAIL"
            log_info(
                "IRIS-Analyzer",
                "GroundTruth",
                f"[{status}] {result['name']} ({len(result['checks'])} checks, {result['elapsed_s']:.3f}s)",
            )

    passed_count = sum(1 for c in flat_checks if c["passed"])
    total_count = len(flat_checks)
    all_passed = passed_count == total_count and total_count > 0

    return {
        "all_passed": bool(all_passed),
        "passed_count": int(passed_count),
        "total_count": int(total_count),
        "suites": suite_summaries,
        "checks": flat_checks,
        "elapsed_s": float(time.perf_counter() - t0),
    }
