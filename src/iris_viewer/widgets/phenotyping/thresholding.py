"""Mathematical transformations and automated cutoff thresholding algorithms.

- Arcsinh transformation with configurable cofactors.
- Otsu inter-class variance maximization and smoothed bimodal valley detection.
- Non-parametric Median Absolute Deviation (MAD) cutoffs and bimodal separation scoring.
"""
from __future__ import annotations

from typing import Optional, Tuple

import numpy as np
import pandas as pd

from iris_common.schema import find_sample_column as _schema_find_sample_column
from iris_common.widgets.theme import (
    COLOR_MUTED,
    CONFIDENCE_HIGH_COLOR,
    CONFIDENCE_LOW_COLOR,
    CONFIDENCE_MEDIUM_COLOR,
)


def arcsinh_transform(arr: np.ndarray, cofactor: float = 5.0) -> np.ndarray:
    """Apply ``arcsinh(max(x, 0) / cofactor)`` variance-stabilizing transform.

    Args:
        arr: Raw non-negative or signed intensity array.
        cofactor: Arcsinh scaling cofactor (clamped below at ``1e-4``).

    Returns:
        Transformed float array matching the shape of *arr*.
    """
    arr_clean = np.asarray(arr, dtype=float)
    return np.arcsinh(np.maximum(arr_clean, 0.0) / max(cofactor, 1e-4))


def log10_transform(arr: np.ndarray) -> np.ndarray:
    """Apply ``log10(max(x, 0) + 1.0)`` transformation to expression intensities.

    Args:
        arr: Input intensity array.

    Returns:
        Log-transformed float array.
    """
    arr_clean = np.asarray(arr, dtype=float)
    return np.log10(np.maximum(arr_clean, 0.0) + 1.0)


def transform_values(arr: np.ndarray, scale_mode: str) -> np.ndarray:
    """Transform intensity values according to the selected scale mode.

    Args:
        arr: Raw intensity vector or array.
        scale_mode: Display scale identifier (``"Arcsinh (Cofactor = 5)"``,
            ``"Log10(1 + x)"``, ``"Linear (Raw)"``, or ``"Min-Max Normalized"``).

    Returns:
        Scaled float array.
    """
    arr_clean = np.asarray(arr, dtype=float)
    mode = (scale_mode or "").lower()
    if "arcsinh" in mode:
        return arcsinh_transform(arr_clean, cofactor=5.0)
    if "log10" in mode:
        return log10_transform(arr_clean)
    if "min-max" in mode or "minmax" in mode:
        finite = arr_clean[np.isfinite(arr_clean)]
        if finite.size == 0:
            return arr_clean
        mn = float(np.min(finite))
        mx = float(np.max(finite))
        denom = mx - mn
        if denom <= 0.0:
            out = np.zeros_like(arr_clean, dtype=float)
            out[~np.isfinite(arr_clean)] = np.nan
            return out
        return (arr_clean - mn) / denom
    return arr_clean


def resolve_marker_col(
    df: Optional[pd.DataFrame],
    marker: str,
    preferred_stat: str = "mean",
) -> Optional[str]:
    """Resolve a marker name to an existing column in *df*.

    Checks exact match, ``{marker}_{preferred_stat}``, and case-insensitive
    matches for both forms.

    Args:
        df: Cell feature table.
        marker: Marker name to resolve.
        preferred_stat: Summary statistic suffix to check after exact match.

    Returns:
        Resolved column name in *df*, or ``None`` if unavailable.
    """
    if df is None or not marker:
        return None
    if marker in df.columns:
        return marker
    suffixed = f"{marker}_{preferred_stat}"
    if suffixed in df.columns:
        return suffixed

    lower_map = {str(c).lower(): c for c in df.columns}
    m_low = marker.lower()
    if m_low in lower_map:
        return lower_map[m_low]
    s_low = f"{m_low}_{preferred_stat.lower()}"
    if s_low in lower_map:
        return lower_map[s_low]
    return None


def compute_optimal_threshold(arr: np.ndarray, method: str = "otsu") -> float:
    """Compute an automated positivity cutoff for a 1D intensity vector.

    Args:
        arr: Transformed or raw 1D intensity values.
        method: Thresholding strategy among ``'otsu'``, ``'valley'``,
            ``'percentile95'``, ``'percentile98'``, ``'mad'``, and ``'median'``.

    Returns:
        Scalar cutoff value in the units of *arr*.
    """
    valid = arr[np.isfinite(arr)]
    if len(valid) == 0:
        return 0.0
    mn, mx = float(np.min(valid)), float(np.max(valid))
    if mn == mx:
        return mn

    if method == "percentile95":
        return float(np.percentile(valid, 95))
    elif method == "percentile98":
        return float(np.percentile(valid, 98))
    elif method == "mad":
        med = float(np.median(valid))
        mad = float(np.median(np.abs(valid - med)))
        return float(med + 2.5 * 1.4826 * mad)
    elif method == "median":
        return float(np.median(valid))
    elif method == "valley":
        hist, bin_edges = np.histogram(valid, bins=128)
        window = np.array([1, 4, 6, 4, 1], dtype=float) / 16.0
        smoothed = np.convolve(hist, window, mode="same")
        peaks = []
        for i in range(1, len(smoothed) - 1):
            if smoothed[i] > smoothed[i - 1] and smoothed[i] > smoothed[i + 1]:
                peaks.append(i)
        if len(peaks) >= 2:
            sorted_peaks = sorted(peaks, key=lambda p: smoothed[p], reverse=True)[:2]
            p1, p2 = min(sorted_peaks), max(sorted_peaks)
            if p2 - p1 > 2:
                valley_idx = p1 + int(np.argmin(smoothed[p1:p2 + 1]))
                return float((bin_edges[valley_idx] + bin_edges[valley_idx + 1]) / 2.0)
        method = "otsu"

    if method == "otsu":
        hist, bin_edges = np.histogram(valid, bins=256)
        bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2.0
        hist = hist.astype(float)
        weight1 = np.cumsum(hist)
        weight2 = np.cumsum(hist[::-1])[::-1]
        mean1 = np.cumsum(hist * bin_centers) / np.maximum(weight1, 1e-12)
        mean2 = (np.cumsum((hist * bin_centers)[::-1]) / np.maximum(weight2[::-1], 1e-12))[::-1]
        variance = weight1[:-1] * weight2[1:] * (mean1[:-1] - mean2[1:]) ** 2
        variance = np.nan_to_num(variance, nan=0.0)
        max_var = float(np.max(variance))
        best_idxs = np.where(np.isclose(variance, max_var, rtol=1e-12, atol=1e-12))[0]
        if best_idxs.size > 0:
            return float(np.mean(bin_centers[best_idxs]))
        return float(bin_centers[int(np.argmax(variance))])

    return float(np.median(valid))


def assess_gating_quality(vx: np.ndarray, tx: float) -> Tuple[str, str, float]:
    """Evaluate how cleanly *tx* separates negative and positive expression peaks.

    Uses exact medians for ``<= 20,000`` finite cells and a deterministic strided
    subsample (``<= 25,000`` samples) for larger cohorts so readout stays fast.

    Args:
        vx: Marker expression vector.
        tx: Candidate threshold cutoff.

    Returns:
        Tuple ``(quality_label, badge_hex_color, separation_score)``.
    """
    clean_vx = vx[np.isfinite(vx)]
    if len(clean_vx) > 20_000:
        step = max(2, (len(clean_vx) + 24_999) // 25_000)
        clean_vx = clean_vx[::step]
    v_neg = clean_vx[clean_vx < tx]
    v_pos = clean_vx[clean_vx >= tx]
    if len(v_neg) < 5 or len(v_pos) < 5:
        return "Skewed / Extreme Cutoff", COLOR_MUTED, 0.0

    med_neg = float(np.median(v_neg))
    med_pos = float(np.median(v_pos))
    mad_neg = float(np.median(np.abs(v_neg - med_neg)))
    mad_pos = float(np.median(np.abs(v_pos - med_pos)))
    spread = max(mad_neg + mad_pos, 1e-4)
    sep = (med_pos - med_neg) / spread

    if sep >= 2.4:
        return "Clean Bimodal Separation", CONFIDENCE_HIGH_COLOR, sep
    if sep >= 1.4:
        return "Moderate Peak Overlap", CONFIDENCE_MEDIUM_COLOR, sep
    return "Continuous / Unimodal Expression", CONFIDENCE_LOW_COLOR, sep


def find_sample_column(df: Optional[pd.DataFrame]) -> Optional[str]:
    """Identify the column representing sample, FOV, or TMA core identity."""
    return _schema_find_sample_column(df)
