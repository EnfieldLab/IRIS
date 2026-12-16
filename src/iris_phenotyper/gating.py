"""Headless, Qt-free automated thresholding and hierarchical boolean gating engine.

- Robust 1D automated thresholding (``otsu``, ``gmm``, ``mad``, ``quantile``) with
  zero-inflated MAD protection and exact Otsu bin-boundary midpoint estimation.
- Dynamic tree-structured boolean ``GateDefinition`` and ``GatingHierarchyEngine``
  supporting parent-to-child mask evaluation and JSON/dict serialization.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

_STRICT_ABOVE_OPS = {">", "gt", "strict_above"}
_ABOVE_OPS = {"above", ">=", "ge", "pos", "positive", "high", *_STRICT_ABOVE_OPS}
_STRICT_BELOW_OPS = {"<", "lt", "strict_below"}
_BELOW_OPS = {"below", "<=", "le", "neg", "negative", "low", *_STRICT_BELOW_OPS}
_RANGE_OPS = {"range", "between", "band"}


def _resolve_marker_column(df: pd.DataFrame, marker: str) -> Optional[str]:
    """Resolve *marker* in *df* checking exact, common suffixed, and case-insensitive names."""
    if not marker or df is None:
        return None
    if marker in df.columns:
        return marker
    for candidate in (f"{marker}_mean", f"raw::{marker}"):
        if candidate in df.columns:
            return candidate
    lower_map = {str(col).lower(): str(col) for col in df.columns}
    m_low = marker.lower()
    if m_low in lower_map:
        return lower_map[m_low]
    if f"{m_low}_mean" in lower_map:
        return lower_map[f"{m_low}_mean"]
    return None


def _compute_otsu_threshold(valid: np.ndarray, bins: int = 256) -> float:
    """Compute Otsu threshold at the exact midpoint separating foreground and background bins."""
    mn = float(np.min(valid))
    mx = float(np.max(valid))
    if mn == mx:
        return mn

    n_bins = max(2, int(bins))
    hist, bin_edges = np.histogram(valid, bins=n_bins)
    bin_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
    hist_f = hist.astype(np.float64)

    weight1 = np.cumsum(hist_f)
    weight2 = np.cumsum(hist_f[::-1])[::-1]
    mean1 = np.cumsum(hist_f * bin_centers) / np.maximum(weight1, 1e-12)
    mean2 = (np.cumsum((hist_f * bin_centers)[::-1]) / np.maximum(weight2[::-1], 1e-12))[::-1]

    w1_left = weight1[:-1]
    w2_right = weight2[1:]
    valid_splits = np.flatnonzero((w1_left > 0.0) & (w2_right > 0.0))
    if valid_splits.size == 0:
        return float(0.5 * (mn + mx))

    variance = w1_left * w2_right * (mean1[:-1] - mean2[1:]) ** 2
    variance = np.nan_to_num(variance, nan=0.0)
    max_var = float(np.max(variance[valid_splits]))
    best_idxs = valid_splits[np.isclose(variance[valid_splits], max_var, rtol=1e-12, atol=1e-12)]
    # Boundary separating bin k and bin k+1 equals 0.5 * (bin_centers[k] + bin_centers[k+1]).
    split_boundaries = 0.5 * (bin_centers[best_idxs] + bin_centers[best_idxs + 1])
    return float(np.mean(split_boundaries))


def _compute_mad_threshold(valid: np.ndarray, mad_k: float = 3.0) -> float:
    """Compute a MAD cutoff guarded against zero-inflated ``median == 0, MAD == 0`` collapse."""
    mn = float(np.min(valid))
    mx = float(np.max(valid))
    if mn == mx:
        return mn

    med = float(np.median(valid))
    mad = float(np.median(np.abs(valid - med)))
    k_val = float(mad_k)

    if med <= 1e-12 and mad <= 1e-12:
        pos = valid[valid > 0.0]
        if pos.size == 0:
            return 0.0
        pos_med = float(np.median(pos))
        pos_mad = float(np.median(np.abs(pos - pos_med)))
        min_pos = float(np.min(pos))
        if pos_mad <= 1e-12:
            return float(0.5 * min_pos)

        low_pos = pos[pos <= pos_med]
        low_med = float(np.median(low_pos))
        low_mad = float(np.median(np.abs(low_pos - low_med)))
        if low_mad > 1e-12:
            cand = float(low_med + k_val * 1.4826 * low_mad)
            pos_q90 = float(np.quantile(pos, 0.90))
            if 0.0 < cand < pos_q90:
                return cand

        otsu_thr = _compute_otsu_threshold(valid)
        if 0.0 < otsu_thr < float(np.quantile(pos, 0.95)):
            return otsu_thr
        return float(max(0.5 * min_pos, 1e-9))

    if mad <= 1e-12:
        upper = valid[valid > med]
        if upper.size == 0:
            return med
        otsu_thr = _compute_otsu_threshold(valid)
        if otsu_thr > med:
            return otsu_thr
        return float(0.5 * (med + float(np.min(upper))))

    return float(med + k_val * 1.4826 * mad)


def _solve_2component_gmm_1d(sample: np.ndarray, random_state: int = 42) -> Optional[Tuple[Tuple[float, float, float], Tuple[float, float, float]]]:
    """Fit a 2-component 1D Gaussian mixture via sklearn with a NumPy EM fallback."""
    try:
        from sklearn.mixture import GaussianMixture

        gmm = GaussianMixture(n_components=2, n_init=2, max_iter=150, random_state=int(random_state))
        gmm.fit(sample.reshape(-1, 1))
        means = gmm.means_.ravel()
        covs = gmm.covariances_.ravel()
        weights = gmm.weights_.ravel()
        order = np.argsort(means)
        i0, i1 = int(order[0]), int(order[1])
        return (
            (float(means[i0]), max(float(covs[i0]), 1e-12), max(float(weights[i0]), 1e-6)),
            (float(means[i1]), max(float(covs[i1]), 1e-12), max(float(weights[i1]), 1e-6)),
        )
    except Exception:
        pass

    q25, q75 = np.quantile(sample, [0.25, 0.75])
    mu1, mu2 = float(q25), float(q75)
    if mu2 <= mu1:
        return None
    var_all = max(float(np.var(sample)), 1e-6)
    var1, var2 = 0.5 * var_all, 0.5 * var_all
    w1, w2 = 0.5, 0.5

    for _ in range(100):
        lp1 = math.log(max(w1, 1e-8)) - 0.5 * math.log(2.0 * math.pi * var1) - 0.5 * ((sample - mu1) ** 2) / var1
        lp2 = math.log(max(w2, 1e-8)) - 0.5 * math.log(2.0 * math.pi * var2) - 0.5 * ((sample - mu2) ** 2) / var2
        m = np.maximum(lp1, lp2)
        e1 = np.exp(lp1 - m)
        e2 = np.exp(lp2 - m)
        r1 = e1 / np.maximum(e1 + e2, 1e-12)
        r2 = 1.0 - r1
        n1 = float(np.sum(r1))
        n2 = float(np.sum(r2))
        if n1 < 2.0 or n2 < 2.0:
            return None
        new_mu1 = float(np.sum(r1 * sample) / n1)
        new_mu2 = float(np.sum(r2 * sample) / n2)
        var1 = max(float(np.sum(r1 * (sample - new_mu1) ** 2) / n1), 1e-8)
        var2 = max(float(np.sum(r2 * (sample - new_mu2) ** 2) / n2), 1e-8)
        w1 = max(n1 / len(sample), 1e-6)
        w2 = max(n2 / len(sample), 1e-6)
        if abs(new_mu1 - mu1) + abs(new_mu2 - mu2) < 1e-6:
            mu1, mu2 = new_mu1, new_mu2
            break
        mu1, mu2 = new_mu1, new_mu2

    if mu1 > mu2:
        return (mu2, var2, w2), (mu1, var1, w1)
    return (mu1, var1, w1), (mu2, var2, w2)


def _compute_gmm_threshold(valid: np.ndarray, random_state: int = 42) -> float:
    """Compute the equal-posterior decision threshold from a 2-component 1D GMM."""
    mn = float(np.min(valid))
    mx = float(np.max(valid))
    if mn == mx:
        return mn

    sample = valid
    if len(sample) > 25_000:
        step = max(2, (len(sample) + 24_999) // 25_000)
        sample = sample[::step]

    fitted = _solve_2component_gmm_1d(sample, random_state=random_state)
    if fitted is None:
        return _compute_otsu_threshold(valid)

    (mu1, var1, w1), (mu2, var2, w2) = fitted
    scale = max(1.0, abs(mu1) + abs(mu2))
    if abs(mu2 - mu1) <= 1e-6 * scale or min(w1, w2) < 1e-3:
        return _compute_otsu_threshold(valid)

    a = 1.0 / (2.0 * var1) - 1.0 / (2.0 * var2)
    b = mu2 / var2 - mu1 / var1
    c = (
        (mu1 * mu1) / (2.0 * var1)
        - (mu2 * mu2) / (2.0 * var2)
        + math.log((w2 / w1) * math.sqrt(var1 / var2))
    )
    mid = 0.5 * (mu1 + mu2)

    roots: List[float] = []
    if abs(a) < 1e-10:
        if abs(b) > 1e-12:
            roots.append(-c / b)
    else:
        disc = b * b - 4.0 * a * c
        if disc >= 0.0:
            sq = math.sqrt(disc)
            roots.extend([(-b - sq) / (2.0 * a), (-b + sq) / (2.0 * a)])

    in_between = [r for r in roots if mu1 <= r <= mu2]
    if in_between:
        return float(min(in_between, key=lambda r: abs(r - mid)))
    return float(np.clip(mid, mn, mx))


def compute_auto_threshold(
    values: Any,
    method: str = "otsu",
    cofactor: float = 5.0,
    quantile: float = 0.75,
    mad_k: float = 3.0,
    *,
    arcsinh_cofactor: Optional[float] = None,
    apply_arcsinh: bool = False,
    bins: int = 256,
    random_state: int = 42,
    seed: Optional[int] = None,
) -> float:
    """Compute a headless 1D automated positivity threshold on marker intensities.

    Args:
        values: 1D intensity values (``np.ndarray``, ``pd.Series``, or sequence).
        method: Thresholding method among ``"otsu"``, ``"gmm"``, ``"mad"``,
            ``"quantile"`` (plus aliases ``"valley"``, ``"percentile95"``, ``"percentile98"``).
        cofactor: Arcsinh cofactor used when *apply_arcsinh* is enabled.
        quantile: Target quantile in ``[0, 1]`` for ``method="quantile"``.
        mad_k: MAD multiplier for ``method="mad"``.
        arcsinh_cofactor: Optional alias for *cofactor*.
        apply_arcsinh: If ``True``, apply ``arcsinh(max(x, 0) / cofactor)`` before fitting.
        bins: Histogram bin count for ``method="otsu"``.
        random_state: Random seed for stochastic GMM fitting.
        seed: Optional alias for *random_state*.

    Returns:
        Scalar cutoff value in the thresholded domain.
    """
    arr = np.asarray(values, dtype=np.float64).ravel()
    valid = arr[np.isfinite(arr)]
    if valid.size == 0:
        return 0.0

    eff_cofactor = max(float(arcsinh_cofactor if arcsinh_cofactor is not None else cofactor), 1e-4)
    eff_seed = int(random_state if seed is None else seed)
    if apply_arcsinh:
        valid = np.arcsinh(np.maximum(valid, 0.0) / eff_cofactor)

    mode = str(method or "otsu").strip().lower()
    if mode in ("otsu", "otsu_midpoint"):
        return _compute_otsu_threshold(valid, bins=bins)
    if mode == "gmm":
        return _compute_gmm_threshold(valid, random_state=eff_seed)
    if mode == "mad":
        return _compute_mad_threshold(valid, mad_k=mad_k)
    if mode in ("quantile", "percentile"):
        q = float(np.clip(float(quantile), 0.0, 1.0))
        return float(np.quantile(valid, q))
    if mode == "percentile95":
        return float(np.quantile(valid, 0.95))
    if mode == "percentile98":
        return float(np.quantile(valid, 0.98))
    if mode == "median":
        return float(np.median(valid))
    if mode == "valley":
        hist, bin_edges = np.histogram(valid, bins=max(32, min(int(bins), 128)))
        window = np.array([1.0, 4.0, 6.0, 4.0, 1.0], dtype=np.float64) / 16.0
        smoothed = np.convolve(hist.astype(np.float64), window, mode="same")
        peaks = [
            i
            for i in range(1, len(smoothed) - 1)
            if smoothed[i] > smoothed[i - 1] and smoothed[i] > smoothed[i + 1]
        ]
        if len(peaks) >= 2:
            top2 = sorted(peaks, key=lambda idx: smoothed[idx], reverse=True)[:2]
            p1, p2 = min(top2), max(top2)
            if p2 - p1 > 2:
                v_idx = p1 + int(np.argmin(smoothed[p1 : p2 + 1]))
                return float(0.5 * (bin_edges[v_idx] + bin_edges[v_idx + 1]))
        return _compute_otsu_threshold(valid, bins=bins)

    raise ValueError(
        f"Unknown auto-threshold method {method!r}; expected one of "
        "'otsu', 'gmm', 'mad', 'quantile'."
    )


def _eval_1d_comparison(
    vals: np.ndarray,
    threshold: Optional[float],
    direction: str,
    upper_threshold: Optional[float] = None,
) -> np.ndarray:
    """Evaluate a 1D comparison rule returning a boolean mask."""
    op = str(direction or "above").strip().lower()
    finite = np.isfinite(vals)
    if threshold is None:
        return finite

    thr = float(threshold)
    if op in _STRICT_ABOVE_OPS:
        return finite & (vals > thr)
    if op in _ABOVE_OPS:
        return finite & (vals >= thr)
    if op in _STRICT_BELOW_OPS:
        return finite & (vals < thr)
    if op in _BELOW_OPS:
        return finite & (vals <= thr)
    if op in _RANGE_OPS:
        hi = float(upper_threshold) if upper_threshold is not None else np.inf
        lo, hi = min(thr, hi), max(thr, hi)
        return finite & (vals >= lo) & (vals <= hi)
    raise ValueError(f"Unsupported gate direction {direction!r}.")


def _points_in_polygon(
    px: np.ndarray,
    py: np.ndarray,
    vertices: Sequence[Tuple[float, float]],
) -> np.ndarray:
    """Vectorized ray-casting point-in-polygon membership check."""
    verts = np.asarray(vertices, dtype=np.float64)
    if verts.ndim != 2 or verts.shape[0] < 3 or verts.shape[1] != 2:
        raise ValueError("Polygon vertices must have shape (N >= 3, 2).")

    inside = np.zeros(len(px), dtype=bool)
    finite = np.isfinite(px) & np.isfinite(py)
    if not np.any(finite):
        return inside

    x = px[finite]
    y = py[finite]
    res = np.zeros(len(x), dtype=bool)
    n_v = len(verts)
    j = n_v - 1
    for i in range(n_v):
        xi, yi = float(verts[i, 0]), float(verts[i, 1])
        xj, yj = float(verts[j, 0]), float(verts[j, 1])
        cross_y = (yi > y) != (yj > y)
        denom = (yj - yi) if abs(yj - yi) > 1e-15 else 1e-15
        x_int = (xj - xi) * (y - yi) / denom + xi
        res ^= cross_y & (x < x_int)
        j = i
    inside[finite] = res
    return inside


def _normalize_gate_scale_key(scale_mode: Any) -> str:
    """Normalize a display or serialized scale mode string to a canonical transform key."""
    mode = str(scale_mode or "").strip().lower()
    if not mode or "linear" in mode or mode in ("raw", "raw_linear"):
        return "linear"
    if "arcsinh" in mode or "asinh" in mode:
        return "arcsinh"
    if "log10" in mode:
        return "log10"
    if "min-max" in mode or "minmax" in mode:
        return "minmax"
    return "linear"


def _should_transform_gate_frame(
    df: pd.DataFrame,
    meta: Mapping[str, Any],
    scale_key: str,
    already_transformed: Optional[bool] = None,
) -> bool:
    """Return True when *df* is raw and requires *scale_key* transformation before gating."""
    if scale_key == "linear":
        return False
    if already_transformed is not None:
        return not bool(already_transformed)
    if bool(meta.get("input_already_transformed", False)):
        return False

    attrs = getattr(df, "attrs", None) or {}
    gate_flag = attrs.get("_gate_scale_transformed")
    if gate_flag is True:
        return False
    if isinstance(gate_flag, str) and _normalize_gate_scale_key(gate_flag) == scale_key:
        return False
    if bool(attrs.get("input_already_transformed", False)):
        return False
    df_scale = attrs.get("intensity_scale")
    if df_scale is not None and _normalize_gate_scale_key(df_scale) == scale_key:
        return False
    return True


def _coerce_bounds_pair(raw_bounds: Any) -> Optional[Tuple[float, float]]:
    """Coerce a 2-element sequence or min/max mapping into finite ``(norm_min, norm_max)``."""
    if isinstance(raw_bounds, Mapping):
        lo = raw_bounds.get("norm_min", raw_bounds.get("min"))
        hi = raw_bounds.get("norm_max", raw_bounds.get("max"))
    elif isinstance(raw_bounds, (list, tuple)) and len(raw_bounds) == 2:
        lo, hi = raw_bounds[0], raw_bounds[1]
    else:
        return None
    if lo is None or hi is None:
        return None
    try:
        lo_f, hi_f = float(lo), float(hi)
    except (TypeError, ValueError):
        return None
    if not (math.isfinite(lo_f) and math.isfinite(hi_f)):
        return None
    return (lo_f, hi_f)


def _resolve_axis_norm_bounds(
    meta: Mapping[str, Any],
    marker: str,
    col_name: str,
    axis: str,
    rule: Optional[Mapping[str, Any]] = None,
) -> Optional[Tuple[float, float]]:
    """Resolve persisted ``(norm_min, norm_max)`` affine bounds for *marker* on *axis*."""
    if rule is not None:
        from_rule = _coerce_bounds_pair(rule)
        if from_rule is not None:
            return from_rule

    nb_map = meta.get("norm_bounds")
    if isinstance(nb_map, Mapping):
        for candidate in (marker, col_name):
            if candidate and candidate in nb_map:
                pair = _coerce_bounds_pair(nb_map[candidate])
                if pair is not None:
                    return pair
        lower_targets = {s.lower() for s in (marker, col_name) if s}
        for k, v in nb_map.items():
            if str(k).lower() in lower_targets:
                pair = _coerce_bounds_pair(v)
                if pair is not None:
                    return pair

    key_pairs: List[Tuple[str, str]] = []
    if axis == "x":
        key_pairs.extend([("norm_min_x", "norm_max_x"), ("norm_min", "norm_max")])
    elif axis == "y":
        key_pairs.append(("norm_min_y", "norm_max_y"))
    elif axis == "z":
        key_pairs.append(("norm_min_z", "norm_max_z"))

    for k_lo, k_hi in key_pairs:
        if k_lo in meta and k_hi in meta:
            pair = _coerce_bounds_pair((meta.get(k_lo), meta.get(k_hi)))
            if pair is not None:
                return pair
    return None


def _transform_gate_axis(
    vals: np.ndarray,
    scale_key: str,
    cofactor: float = 5.0,
    norm_bounds: Optional[Tuple[float, float]] = None,
) -> np.ndarray:
    """Transform 1D marker values into the gate's evaluation domain."""
    if scale_key == "arcsinh":
        return np.arcsinh(np.maximum(vals, 0.0) / max(float(cofactor), 1e-4))
    if scale_key == "log10":
        return np.log10(np.maximum(vals, 0.0) + 1.0)
    if scale_key == "minmax":
        if norm_bounds is not None:
            mn, mx = norm_bounds
        else:
            finite = vals[np.isfinite(vals)]
            if finite.size == 0:
                return vals
            mn, mx = float(np.min(finite)), float(np.max(finite))
        denom = mx - mn
        if denom <= 0.0:
            out = np.zeros_like(vals, dtype=np.float64)
            out[~np.isfinite(vals)] = np.nan
            return out
        return (vals - mn) / denom
    return vals


@dataclass
class GateDefinition:
    """Declarative single-marker, 2D-quadrant, 2D-polygon, or N-D boolean gate definition."""

    name: str
    marker: str = ""
    threshold: Optional[float] = None
    direction: str = "above"
    upper_threshold: Optional[float] = None
    marker_y: Optional[str] = None
    threshold_y: Optional[float] = None
    direction_y: str = "above"
    upper_threshold_y: Optional[float] = None
    polygon: Optional[List[Tuple[float, float]]] = None
    parent_name: Optional[str] = None
    color: str = "#00E5FF"
    metadata: Dict[str, Any] = field(default_factory=dict)

    def evaluate(
        self,
        df: pd.DataFrame,
        *,
        already_transformed: Optional[bool] = None,
    ) -> np.ndarray:
        """Evaluate this gate's local boolean predicate on *df* (excluding ancestor masks)."""
        n_rows = len(df)
        if n_rows == 0:
            return np.zeros(0, dtype=bool)

        op = str(self.direction or "above").strip().lower()
        if op == "root" or (not self.marker and self.polygon is None):
            return np.ones(n_rows, dtype=bool)

        meta = self.metadata if isinstance(self.metadata, Mapping) else {}
        scale_key = _normalize_gate_scale_key(meta.get("scale_mode"))
        cofactor = float(meta.get("cofactor", 5.0) or 5.0)
        do_transform = _should_transform_gate_frame(
            df, meta, scale_key, already_transformed=already_transformed
        )

        col_x = _resolve_marker_column(df, self.marker)
        if col_x is None:
            raise KeyError(f"Marker {self.marker!r} for gate {self.name!r} not found in table.")
        vx = pd.to_numeric(df[col_x], errors="coerce").to_numpy(dtype=np.float64)
        if do_transform:
            vx = _transform_gate_axis(
                vx,
                scale_key,
                cofactor=cofactor,
                norm_bounds=_resolve_axis_norm_bounds(meta, self.marker, col_x, "x"),
            )

        if self.polygon is not None:
            if not self.marker_y:
                raise ValueError(f"Polygon gate {self.name!r} requires 'marker_y'.")
            col_y = _resolve_marker_column(df, self.marker_y)
            if col_y is None:
                raise KeyError(f"Marker {self.marker_y!r} for gate {self.name!r} not found.")
            vy = pd.to_numeric(df[col_y], errors="coerce").to_numpy(dtype=np.float64)
            if do_transform:
                vy = _transform_gate_axis(
                    vy,
                    scale_key,
                    cofactor=cofactor,
                    norm_bounds=_resolve_axis_norm_bounds(meta, self.marker_y, col_y, "y"),
                )
            mask = _points_in_polygon(vx, vy, self.polygon)
        else:
            mask = _eval_1d_comparison(vx, self.threshold, self.direction, self.upper_threshold)
            if self.marker_y and self.threshold_y is not None:
                col_y = _resolve_marker_column(df, self.marker_y)
                if col_y is None:
                    raise KeyError(f"Marker {self.marker_y!r} for gate {self.name!r} not found.")
                vy = pd.to_numeric(df[col_y], errors="coerce").to_numpy(dtype=np.float64)
                if do_transform:
                    vy = _transform_gate_axis(
                        vy,
                        scale_key,
                        cofactor=cofactor,
                        norm_bounds=_resolve_axis_norm_bounds(meta, self.marker_y, col_y, "y"),
                    )
                mask = mask & _eval_1d_comparison(
                    vy, self.threshold_y, self.direction_y, self.upper_threshold_y
                )

        extra_rules = meta.get("extra_rules")
        if isinstance(extra_rules, Sequence) and not isinstance(extra_rules, (str, bytes)):
            for idx_r, rule in enumerate(extra_rules):
                if not isinstance(rule, Mapping):
                    continue
                m_extra = str(rule.get("marker") or "").strip()
                thr_extra = rule.get("threshold")
                dir_extra = str(rule.get("direction") or "above")
                upper_extra = rule.get("upper_threshold")
                if not m_extra or thr_extra is None:
                    continue
                col_extra = _resolve_marker_column(df, m_extra)
                if col_extra is None:
                    raise KeyError(f"Marker {m_extra!r} for gate {self.name!r} not found.")
                vals_extra = pd.to_numeric(df[col_extra], errors="coerce").to_numpy(
                    dtype=np.float64
                )
                if do_transform:
                    axis_tag = "z" if idx_r == 0 else f"extra_{idx_r}"
                    vals_extra = _transform_gate_axis(
                        vals_extra,
                        scale_key,
                        cofactor=cofactor,
                        norm_bounds=_resolve_axis_norm_bounds(
                            meta, m_extra, col_extra, axis_tag, rule=rule
                        ),
                    )
                mask = mask & _eval_1d_comparison(
                    vals_extra,
                    float(thr_extra),
                    dir_extra,
                    None if upper_extra is None else float(upper_extra),
                )
        return mask

    def to_dict(self) -> Dict[str, Any]:
        """Serialize this gate definition to a JSON-compatible dictionary."""
        meta_copy = json.loads(json.dumps(dict(self.metadata))) if self.metadata else {}
        return {
            "name": str(self.name),
            "marker": str(self.marker),
            "threshold": None if self.threshold is None else float(self.threshold),
            "direction": str(self.direction),
            "upper_threshold": None if self.upper_threshold is None else float(self.upper_threshold),
            "marker_y": self.marker_y,
            "threshold_y": None if self.threshold_y is None else float(self.threshold_y),
            "direction_y": str(self.direction_y),
            "upper_threshold_y": (
                None if self.upper_threshold_y is None else float(self.upper_threshold_y)
            ),
            "polygon": (
                [[float(pt[0]), float(pt[1])] for pt in self.polygon]
                if self.polygon is not None
                else None
            ),
            "parent_name": self.parent_name,
            "color": str(self.color),
            "metadata": meta_copy,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "GateDefinition":
        """Reconstruct a ``GateDefinition`` from a dictionary payload."""
        raw_poly = data.get("polygon")
        polygon = (
            [(float(pt[0]), float(pt[1])) for pt in raw_poly]
            if raw_poly is not None
            else None
        )
        raw_meta = data.get("metadata")
        meta_copy = json.loads(json.dumps(dict(raw_meta))) if raw_meta else {}
        return cls(
            name=str(data["name"]),
            marker=str(data.get("marker", "")),
            threshold=None if data.get("threshold") is None else float(data["threshold"]),
            direction=str(data.get("direction", "above")),
            upper_threshold=(
                None if data.get("upper_threshold") is None else float(data["upper_threshold"])
            ),
            marker_y=data.get("marker_y"),
            threshold_y=(
                None if data.get("threshold_y") is None else float(data["threshold_y"])
            ),
            direction_y=str(data.get("direction_y", "above")),
            upper_threshold_y=(
                None
                if data.get("upper_threshold_y") is None
                else float(data["upper_threshold_y"])
            ),
            polygon=polygon,
            parent_name=data.get("parent_name"),
            color=str(data.get("color", "#00E5FF")),
            metadata=meta_copy,
        )


class _HierarchyNode:
    """Internal tree node holding one ``GateDefinition`` and child pointers."""

    def __init__(
        self,
        definition: GateDefinition,
        parent: Optional["_HierarchyNode"] = None,
    ) -> None:
        self.definition = definition
        self.parent = parent
        self.children: List["_HierarchyNode"] = []
        if parent is not None:
            parent.children.append(self)

    @property
    def name(self) -> str:
        return self.definition.name

    def get_path(self) -> str:
        parts: List[str] = []
        curr: Optional["_HierarchyNode"] = self
        while curr is not None and curr.parent is not None:
            parts.append(curr.name)
            curr = curr.parent
        parts.reverse()
        return " / ".join(parts) if parts else self.name

    def iter_dfs(self) -> List["_HierarchyNode"]:
        out = [self]
        for child in self.children:
            out.extend(child.iter_dfs())
        return out


class GatingHierarchyEngine:
    """Headless hierarchical boolean gating engine with tree evaluation and JSON serialization."""

    def __init__(self, root_name: str = "All Cells") -> None:
        """Initialize a gating tree rooted at *root_name*."""
        self.root_name = str(root_name or "All Cells")
        self._root = _HierarchyNode(
            GateDefinition(name=self.root_name, direction="root", color="#FFFFFF")
        )

    def _find_node(self, target: Optional[str]) -> Optional[_HierarchyNode]:
        if target is None or str(target).strip() in ("", self.root_name):
            return self._root
        key = str(target).strip()
        all_nodes = self._root.iter_dfs()
        for node in all_nodes:
            if node.get_path() == key:
                return node
        matches = [node for node in all_nodes if node.name == key]
        if len(matches) == 1:
            return matches[0]
        if len(matches) > 1:
            raise ValueError(
                f"Ambiguous gate name {key!r} ({len(matches)} matches); specify full path."
            )
        return None

    def add_gate(
        self,
        gate: Union[GateDefinition, Mapping[str, Any]],
        *,
        parent: Optional[str] = None,
        overwrite: bool = False,
    ) -> GateDefinition:
        """Attach a ``GateDefinition`` under *parent* (or ``gate.parent_name``).

        Args:
            gate: ``GateDefinition`` instance or dictionary payload.
            parent: Optional parent node name or full breadcrumb path.
            overwrite: Replace an existing gate under the same parent if present.

        Returns:
            Stored ``GateDefinition`` instance with resolved ``parent_name``.
        """
        defn = gate if isinstance(gate, GateDefinition) else GateDefinition.from_dict(gate)
        parent_key = parent if parent is not None else defn.parent_name
        parent_node = self._find_node(parent_key)
        if parent_node is None:
            raise KeyError(f"Parent gate {parent_key!r} does not exist in hierarchy.")

        resolved_parent = None if parent_node is self._root else parent_node.get_path()
        stored = GateDefinition.from_dict({**defn.to_dict(), "parent_name": resolved_parent})

        for idx, child in enumerate(parent_node.children):
            if child.name == stored.name:
                if not overwrite:
                    raise ValueError(
                        f"Gate {stored.name!r} already exists under parent {parent_node.name!r}."
                    )
                child.definition = stored
                return stored

        _HierarchyNode(stored, parent=parent_node)
        return stored

    def remove_gate(self, name_or_path: str) -> bool:
        """Remove a gate (and its subtree) by full path or unique name."""
        node = self._find_node(name_or_path)
        if node is None or node is self._root or node.parent is None:
            return False
        node.parent.children = [c for c in node.parent.children if c is not node]
        node.parent = None
        return True

    def get_gate(self, name_or_path: str) -> Optional[GateDefinition]:
        """Look up a ``GateDefinition`` by full path or unique name."""
        node = self._find_node(name_or_path)
        return None if node is None else node.definition

    def get_path(self, name_or_path: str) -> Optional[str]:
        """Return canonical breadcrumb path for *name_or_path*, or ``None`` if missing."""
        node = self._find_node(name_or_path)
        return None if node is None else node.get_path()

    def list_gates(self, include_root: bool = False) -> List[GateDefinition]:
        """Return gates in depth-first pre-order traversal."""
        nodes = self._root.iter_dfs()
        if not include_root:
            nodes = [n for n in nodes if n is not self._root]
        return [n.definition for n in nodes]

    def evaluate(
        self,
        df: pd.DataFrame,
        *,
        include_root: bool = False,
        key_by: str = "path",
    ) -> Dict[str, np.ndarray]:
        """Evaluate all gates top-down on *df* enforcing strict parent -> child intersections.

        Args:
            df: Single-cell DataFrame with marker intensity columns.
            include_root: Whether to include the root ``All Cells`` mask.
            key_by: Dictionary key format: ``"path"`` (full hierarchy path), ``"name"``
                (short gate name; later nodes overwrite duplicates), or ``"unique_name"``.

        Returns:
            Dictionary mapping each gate key to its cumulative boolean mask of length ``len(df)``.
        """
        n_rows = len(df)
        masks: Dict[str, np.ndarray] = {}
        node_masks: Dict[int, np.ndarray] = {id(self._root): np.ones(n_rows, dtype=bool)}

        def _walk(node: _HierarchyNode, parent_mask: np.ndarray) -> None:
            if node is self._root:
                cur_mask = parent_mask
            else:
                local_mask = node.definition.evaluate(df)
                cur_mask = parent_mask & local_mask
            node_masks[id(node)] = cur_mask
            if node is not self._root or include_root:
                if key_by == "name":
                    key = node.name
                elif key_by == "unique_name":
                    key = node.name if node.name not in masks else node.get_path()
                else:
                    key = node.get_path()
                masks[key] = cur_mask
            for child in node.children:
                _walk(child, cur_mask)

        _walk(self._root, node_masks[id(self._root)])
        return masks

    def assign_labels(
        self,
        df: pd.DataFrame,
        *,
        unlabeled_label: str = "Unassigned",
        prefer_deepest: bool = True,
    ) -> pd.Series:
        """Assign each cell in *df* to its deepest matching population gate.

        Args:
            df: Single-cell DataFrame.
            unlabeled_label: Label for cells matching no non-root gate.
            prefer_deepest: If ``True``, assign deeper descendant gates with precedence
                over shallower ancestor gates.

        Returns:
            ``pd.Series`` of string population labels indexed identically to *df*.
        """
        labels = np.full(len(df), str(unlabeled_label), dtype=object)
        node_masks: Dict[int, np.ndarray] = {id(self._root): np.ones(len(df), dtype=bool)}
        ordered_nodes: List[Tuple[int, _HierarchyNode]] = []

        def _collect(node: _HierarchyNode, parent_mask: np.ndarray, depth: int) -> None:
            cur_mask = parent_mask if node is self._root else (parent_mask & node.definition.evaluate(df))
            node_masks[id(node)] = cur_mask
            if node is not self._root:
                ordered_nodes.append((depth, node))
            for child in node.children:
                _collect(child, cur_mask, depth + 1)

        _collect(self._root, node_masks[id(self._root)], 0)

        if prefer_deepest:
            ordered_nodes.sort(key=lambda item: item[0])
        for _, node in ordered_nodes:
            mask = node_masks[id(node)]
            if np.any(mask):
                labels[mask] = node.name

        return pd.Series(labels, index=df.index, name="cell_type", dtype=object)

    def summary_table(self, df: pd.DataFrame) -> pd.DataFrame:
        """Return a summary DataFrame with cell counts, parent %, and total % per gate."""
        n_total = len(df)
        rows: List[Dict[str, Any]] = []
        node_masks: Dict[int, np.ndarray] = {id(self._root): np.ones(n_total, dtype=bool)}

        def _walk(node: _HierarchyNode, parent_mask: np.ndarray) -> None:
            cur_mask = parent_mask if node is self._root else (parent_mask & node.definition.evaluate(df))
            node_masks[id(node)] = cur_mask
            cnt = int(np.sum(cur_mask))
            p_cnt = int(np.sum(parent_mask)) if node.parent is not None else max(n_total, 1)
            rows.append(
                {
                    "name": node.name,
                    "path": node.get_path(),
                    "parent": None if node.parent is None else node.parent.get_path(),
                    "count": cnt,
                    "parent_pct": (100.0 * cnt / p_cnt) if p_cnt > 0 else 0.0,
                    "total_pct": (100.0 * cnt / n_total) if n_total > 0 else 0.0,
                }
            )
            for child in node.children:
                _walk(child, cur_mask)

        _walk(self._root, node_masks[id(self._root)])
        return pd.DataFrame(rows)

    def to_dict(self) -> Dict[str, Any]:
        """Serialize the full gating hierarchy to a JSON-compatible dictionary."""
        return {
            "root_name": self.root_name,
            "gates": [g.to_dict() for g in self.list_gates(include_root=False)],
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "GatingHierarchyEngine":
        """Reconstruct a ``GatingHierarchyEngine`` from ``to_dict()`` output."""
        engine = cls(root_name=str(data.get("root_name", "All Cells")))
        for item in data.get("gates", []):
            engine.add_gate(item)
        return engine

    def to_json(self, path: Optional[Union[str, Path]] = None, *, indent: int = 2) -> str:
        """Serialize hierarchy to JSON string and optionally write to *path* (UTF-8)."""
        payload = json.dumps(self.to_dict(), indent=int(indent))
        if path is not None:
            Path(path).write_text(payload, encoding="utf-8")
        return payload

    @classmethod
    def from_json(cls, source: Union[str, Path]) -> "GatingHierarchyEngine":
        """Load hierarchy from a JSON file path or raw JSON string (UTF-8)."""
        if isinstance(source, Path):
            raw = source.read_text(encoding="utf-8")
        else:
            s = str(source).strip()
            if s.startswith("{"):
                raw = s
            else:
                p = Path(s)
                raw = p.read_text(encoding="utf-8")
        data = json.loads(raw)
        if not isinstance(data, dict):
            raise ValueError("Expected JSON object describing gating hierarchy.")
        return cls.from_dict(data)


__all__ = [
    "GateDefinition",
    "GatingHierarchyEngine",
    "compute_auto_threshold",
]
