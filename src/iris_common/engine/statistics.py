"""IRIS sample-aware hypothesis testing and multiple-testing adjustment engine.

- ``run_group_comparison``: sample-aggregated Mann-Whitney, Welch/Student t, paired Wilcoxon, Kruskal-Wallis, and one-way ANOVA + Tukey HSD
- ``adjust_p_values``: pure-NumPy BH FDR, Bonferroni, and Holm adjustment preserving NaNs
- ``format_significance``: star (``****``..``ns``) and numeric ``p``/``q`` labels
"""
from __future__ import annotations

import itertools
import re
import warnings
from dataclasses import asdict, dataclass
from typing import Any, Dict, Iterable, List, Literal, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy import stats

from iris_common.logging import log_warn
from iris_common.schema import COL_SAMPLE, find_sample_column, resolve_marker_column

VALID_TESTS = (
    "mann_whitney",
    "welch_t",
    "student_t",
    "wilcoxon_paired",
    "ttest_paired",
    "kruskal",
    "anova_oneway",
)

VALID_CORRECTIONS = ("fdr_bh", "bonferroni", "holm", "none", "tukey")


@dataclass
class StatTestResult:
    """Result for a single pairwise group comparison."""

    group1: str
    group2: str
    test_name: str
    statistic: float
    p_value: float
    q_value: float
    n1: int
    n2: int
    aggregation_level: str = "sample"
    correction_method: str = "fdr_bh"
    effect_size: Optional[float] = None
    effect_size_name: Optional[str] = None
    mean1: Optional[float] = None
    mean2: Optional[float] = None
    median1: Optional[float] = None
    median2: Optional[float] = None
    significant: bool = False
    significance_label: str = "N/A"
    omnibus_test: Optional[str] = None
    omnibus_statistic: Optional[float] = None
    omnibus_p_value: Optional[float] = None
    notes: str = ""

    @property
    def note(self) -> str:
        """Alias for ``notes``."""
        return self.notes

    @note.setter
    def note(self, value: str) -> None:
        self.notes = str(value)

    def to_dict(self) -> Dict[str, Any]:
        """Serialize this comparison result to a plain dictionary."""
        return asdict(self)


class ComparisonResultList(list):
    """List of ``StatTestResult`` with attached omnibus metadata and DataFrame export."""

    def __init__(
        self,
        items: Sequence[StatTestResult] = (),
        *,
        aggregation_level: str = "sample",
        correction: str = "fdr_bh",
        omnibus_test: Optional[str] = None,
        omnibus_statistic: Optional[float] = None,
        omnibus_p_value: Optional[float] = None,
        sample_summary_df: Optional[pd.DataFrame] = None,
    ) -> None:
        super().__init__(items)
        self.aggregation_level = aggregation_level
        self.correction = correction
        self.omnibus_test = omnibus_test
        self.omnibus_statistic = omnibus_statistic
        self.omnibus_p_value = omnibus_p_value
        self.sample_summary_df = sample_summary_df

    def to_dataframe(self) -> pd.DataFrame:
        """Convert comparison results to a tidy DataFrame."""
        return results_to_dataframe(self)


def results_to_dataframe(results: Sequence[StatTestResult]) -> pd.DataFrame:
    """Convert a sequence of ``StatTestResult`` objects into a pandas DataFrame."""
    if not results:
        return pd.DataFrame(
            columns=[f for f in StatTestResult.__dataclass_fields__]
        )
    return pd.DataFrame([r.to_dict() for r in results])


def adjust_p_values(
    p_values: Sequence[float] | np.ndarray,
    method: str = "fdr_bh",
) -> np.ndarray:
    """Adjust p-values for multiple testing (``fdr_bh``, ``bonferroni``, ``holm``, ``none``), preserving NaNs."""
    arr = np.asarray(p_values, dtype=float)
    if arr.size == 0:
        return arr.copy()

    norm_method = method.lower().strip()
    if norm_method == "none":
        return np.where(np.isfinite(arr), np.clip(arr, 0.0, 1.0), np.nan)

    out = np.full(arr.shape, np.nan, dtype=float)
    valid_mask = np.isfinite(arr)
    valid_p = np.clip(arr[valid_mask], 0.0, 1.0)
    m = valid_p.size
    if m == 0:
        return out

    if norm_method == "bonferroni":
        adj = np.minimum(1.0, valid_p * m)
    elif norm_method == "holm":
        order = np.argsort(valid_p, kind="mergesort")
        sorted_p = valid_p[order]
        multipliers = np.arange(m, 0, -1, dtype=float)
        scaled = sorted_p * multipliers
        monotonic = np.minimum(1.0, np.maximum.accumulate(scaled))
        adj = np.empty(m, dtype=float)
        adj[order] = monotonic
    elif norm_method in ("fdr_bh", "bh", "fdr"):
        order = np.argsort(valid_p, kind="mergesort")
        sorted_p = valid_p[order]
        ranks = np.arange(1, m + 1, dtype=float)
        scaled = (sorted_p * m) / ranks
        monotonic = np.minimum(1.0, np.minimum.accumulate(scaled[::-1])[::-1])
        adj = np.empty(m, dtype=float)
        adj[order] = monotonic
    else:
        raise ValueError(
            f"Unsupported multiple-testing correction {method!r}. "
            f"Expected one of {VALID_CORRECTIONS}."
        )

    out[valid_mask] = adj
    return out


adjust_pvalues = adjust_p_values


def format_significance(p_or_q: Optional[float], mode: str = "stars") -> str:
    """Format a p-value or q-value into stars or numeric text (``stars``, ``p_value``, ``q_value``, ``stars_and_p``)."""
    m = mode.lower().strip()
    if p_or_q is None or not np.isfinite(p_or_q):
        return "N/A"

    val = float(p_or_q)
    if val < 1e-4:
        stars = "****"
    elif val < 1e-3:
        stars = "***"
    elif val < 1e-2:
        stars = "**"
    elif val < 0.05:
        stars = "*"
    else:
        stars = "ns"

    if m == "stars":
        return stars
    if m in ("p_value", "p", "value"):
        return f"p = {val:.2e}" if val < 1e-3 else f"p = {val:.3f}"
    if m in ("q_value", "q"):
        return f"q = {val:.2e}" if val < 1e-3 else f"q = {val:.3f}"
    if m in ("stars_and_p", "combined"):
        p_txt = f"{val:.2e}" if val < 1e-3 else f"{val:.3f}"
        return f"{stars} (p = {p_txt})"
    raise ValueError(f"Unsupported significance format mode: {mode!r}")


def format_significance_stars(p_or_q: Optional[float]) -> str:
    """Format a p-value or q-value into significance stars (returning ``'N/A'`` for non-finite values)."""
    return format_significance(p_or_q, mode="stars")


def _normalize_test_name(test: str) -> str:
    mapping = {
        "mann_whitney": "mann_whitney",
        "mann-whitney": "mann_whitney",
        "mannwhitney": "mann_whitney",
        "mwu": "mann_whitney",
        "welch_t": "welch_t",
        "welch": "welch_t",
        "student_t": "student_t",
        "t_test": "student_t",
        "ttest": "student_t",
        "wilcoxon_paired": "wilcoxon_paired",
        "wilcoxon": "wilcoxon_paired",
        "ttest_paired": "ttest_paired",
        "paired_t": "ttest_paired",
        "t_paired": "ttest_paired",
        "ttest_rel": "ttest_paired",
        "kruskal": "kruskal",
        "kruskal_wallis": "kruskal",
        "anova_oneway": "anova_oneway",
        "anova": "anova_oneway",
        "oneway_anova": "anova_oneway",
    }
    key = test.lower().strip()
    if key not in mapping:
        raise ValueError(f"Unsupported statistical test {test!r}. Expected one of {VALID_TESTS}.")
    return mapping[key]


def _array_scale(v1: np.ndarray, v2: Optional[np.ndarray] = None) -> float:
    """Return the maximum absolute magnitude across one or two finite numeric arrays."""
    s1 = float(np.max(np.abs(v1))) if v1.size > 0 else 0.0
    s2 = float(np.max(np.abs(v2))) if (v2 is not None and v2.size > 0) else 0.0
    return max(s1, s2, 0.0)


def _is_effectively_constant(arr: np.ndarray, scale: float) -> bool:
    """Return True when *arr* has <= 1 value or spread within ``1e-13 * scale``."""
    if arr.size <= 1:
        return True
    ptp = float(np.ptp(arr))
    if scale <= 0.0:
        return ptp <= 0.0
    return ptp <= 1e-13 * scale


def _means_effectively_equal(m1: float, m2: float, scale: float) -> bool:
    """Return True when *m1* and *m2* agree within ``1e-12 * scale``."""
    if scale <= 0.0:
        return m1 == m2
    return abs(m1 - m2) <= 1e-12 * scale


def _cohens_d(v1: np.ndarray, v2: np.ndarray, *, welch: bool = False) -> Optional[float]:
    if v1.size < 2 or v2.size < 2:
        return None
    m1, m2 = float(np.mean(v1)), float(np.mean(v2))
    scale = _array_scale(v1, v2)
    if _is_effectively_constant(v1, scale) and _is_effectively_constant(v2, scale):
        return 0.0 if _means_effectively_equal(m1, m2, scale) else float(np.sign(m1 - m2) * np.inf)
    s1 = float(np.var(v1, ddof=1))
    s2 = float(np.var(v2, ddof=1))
    if welch:
        denom = float(np.sqrt(0.5 * (s1 + s2)))
    else:
        n1, n2 = v1.size, v2.size
        pooled = ((n1 - 1) * s1 + (n2 - 1) * s2) / max(n1 + n2 - 2, 1)
        denom = float(np.sqrt(pooled))
    denom_tol = 1e-13 * scale if scale > 0.0 else 0.0
    if denom <= denom_tol:
        return 0.0 if _means_effectively_equal(m1, m2, scale) else float(np.sign(m1 - m2) * np.inf)
    return (m1 - m2) / denom


def _append_note(existing: str, extra: str) -> str:
    """Append a non-duplicate diagnostic note fragment separated by ``'; '``."""
    if not extra:
        return existing
    if not existing:
        return extra
    if extra in existing:
        return existing
    return f"{existing}; {extra}"


def _align_paired_vectors(
    g1_df: pd.DataFrame,
    g2_df: pd.DataFrame,
    value_col: str,
    group1: str,
    group2: str,
    pair_key: Optional[str],
) -> Tuple[np.ndarray, np.ndarray, str]:
    """Align observations strictly by ``pair_key`` intersection; raise on unpaired inputs."""
    if pair_key is None or pair_key not in g1_df.columns or pair_key not in g2_df.columns:
        raise ValueError(
            f"Paired test between {group1!r} and {group2!r} requires an explicit 'paired_by' column "
            "present in both groups; positional pairing is disabled."
        )

    n_null1 = int(g1_df[pair_key].isna().sum())
    n_null2 = int(g2_df[pair_key].isna().sum())
    sub1 = g1_df.dropna(subset=[pair_key])
    sub2 = g2_df.dropna(subset=[pair_key])
    if sub1.empty or sub2.empty:
        raise ValueError(
            f"Paired test between {group1!r} and {group2!r} has no non-null {pair_key!r} identifiers."
        )

    s1 = sub1.groupby(pair_key, observed=True)[value_col].mean()
    s2 = sub2.groupby(pair_key, observed=True)[value_col].mean()
    common = s1.index.intersection(s2.index)
    if len(common) == 0:
        raise ValueError(
            f"Unpaired inputs between {group1!r} and {group2!r}: zero intersecting {pair_key!r} identifiers."
        )
    dropped_1 = int(len(s1) - len(common)) + n_null1
    dropped_2 = int(len(s2) - len(common)) + n_null2
    dropped_total = dropped_1 + dropped_2
    drop_note = (
        f"Dropped {dropped_total} unmatched {pair_key!r} subject(s) "
        f"({dropped_1} in {group1!r}, {dropped_2} in {group2!r}); "
        f"analyzed {len(common)} matched pair(s)"
        if dropped_total > 0
        else ""
    )
    return s1.loc[common].to_numpy(dtype=float), s2.loc[common].to_numpy(dtype=float), drop_note


_TMA_CORE_SUFFIX_RE = re.compile(
    r"^(.+?)(?:[_-](?:core|roi|fov|tma|spot|punch)[A-Za-z0-9_-]*|[_-]c\d+)$",
    re.IGNORECASE,
)
_TMA_PREFIX_CORE_RE = re.compile(
    r"^((?:patient|donor|case|pt)[_-]?\d+)[_-].+$",
    re.IGNORECASE,
)
_TMA_SHORT_P_RE = re.compile(r"^(p\d+)[_-][A-Za-z0-9]+$", re.IGNORECASE)


def warn_missing_donor_col(
    sample_values: Iterable[Any],
    donor_col: Optional[str],
    *,
    context: str = "statistics",
) -> bool:
    """Emit a warning when multiple TMA-core-like samples share prefixes without ``donor_col``."""
    if donor_col is not None:
        return False
    prefix_to_samples: Dict[str, List[str]] = {}
    seen_samples: set[str] = set()
    for raw in sample_values:
        if raw is None:
            continue
        try:
            if pd.isna(raw):
                continue
        except (TypeError, ValueError):
            pass
        name = str(raw).strip()
        if not name or name in seen_samples:
            continue
        seen_samples.add(name)
        prefix: Optional[str] = None
        for pattern in (_TMA_CORE_SUFFIX_RE, _TMA_PREFIX_CORE_RE, _TMA_SHORT_P_RE):
            m = pattern.match(name)
            if m:
                prefix = m.group(1)
                break
        if prefix:
            prefix_to_samples.setdefault(prefix, []).append(name)

    multi_core = {p: names for p, names in prefix_to_samples.items() if len(names) >= 2}
    if not multi_core:
        return False

    examples = ", ".join(
        f"{p}: {names[:3]}" for p, names in list(sorted(multi_core.items()))[:3]
    )
    log_warn(
        "ANALYZER",
        context,
        f"Detected samples sharing TMA core/ROI prefixes ({examples}) without donor_col; "
        "treating cores as independent replicates may introduce multi-core pseudoreplication. "
        "Pass donor_col=... for two-stage (sample -> donor) aggregation.",
    )
    return True


def _run_pairwise_stat(
    g1_df: pd.DataFrame,
    g2_df: pd.DataFrame,
    value_col: str,
    group1: str,
    group2: str,
    pair_test: str,
    pair_key: Optional[str],
) -> Tuple[float, float, Optional[float], Optional[str], int, int, str, np.ndarray, np.ndarray]:
    """Execute a single pairwise test returning ``(stat, p, eff, eff_name, n1, n2, notes, v1, v2)``."""
    if pair_test == "wilcoxon_paired":
        v1, v2, drop_note = _align_paired_vectors(g1_df, g2_df, value_col, group1, group2, pair_key)
        n1, n2 = int(v1.size), int(v2.size)
        if n1 == 0:
            return (
                np.nan,
                np.nan,
                None,
                None,
                0,
                0,
                _append_note(drop_note, "No matched pairs available"),
                v1,
                v2,
            )
        diffs = v1 - v2
        scale = _array_scale(v1, v2)
        tol = 1e-12 * scale if scale > 0.0 else 0.0
        nz_mask = np.abs(diffs) > tol
        nz = diffs[nz_mask]
        if nz.size == 0:
            return (
                0.0,
                1.0,
                0.0,
                "matched_rank_biserial",
                n1,
                n2,
                _append_note(drop_note, "All paired differences are zero"),
                v1,
                v2,
            )
        clean_diffs = np.where(nz_mask, diffs, 0.0)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = stats.wilcoxon(clean_diffs, alternative="two-sided", zero_method="wilcox")
        ranks = stats.rankdata(np.abs(nz))
        w_plus = float(np.sum(ranks[nz > 0]))
        w_minus = float(np.sum(ranks[nz < 0]))
        total_rank_sum = float(nz.size * (nz.size + 1) / 2.0)
        eff = (w_plus - w_minus) / total_rank_sum if total_rank_sum > 0.0 else 0.0
        return float(res.statistic), float(res.pvalue), eff, "matched_rank_biserial", n1, n2, drop_note, v1, v2

    if pair_test == "ttest_paired":
        v1, v2, drop_note = _align_paired_vectors(g1_df, g2_df, value_col, group1, group2, pair_key)
        n1, n2 = int(v1.size), int(v2.size)
        if n1 < 2:
            return (
                np.nan,
                np.nan,
                None,
                None,
                n1,
                n2,
                _append_note(drop_note, "Paired t-test requires >= 2 matched pairs"),
                v1,
                v2,
            )
        diffs = v1 - v2
        scale = _array_scale(v1, v2)
        if _is_effectively_constant(diffs, scale):
            md = float(np.mean(diffs))
            if _means_effectively_equal(md, 0.0, scale):
                return (
                    0.0,
                    1.0,
                    0.0,
                    "cohens_dz",
                    n1,
                    n2,
                    _append_note(drop_note, "Zero variance in paired differences"),
                    v1,
                    v2,
                )
            sgn = float(np.sign(md))
            return (
                sgn * np.inf,
                0.0,
                sgn * np.inf,
                "cohens_dz",
                n1,
                n2,
                _append_note(drop_note, "Zero variance in paired differences with non-zero shift"),
                v1,
                v2,
            )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = stats.ttest_rel(v1, v2)
        sd_diff = float(np.std(diffs, ddof=1))
        eff = float(np.mean(diffs) / sd_diff) if sd_diff > 0.0 else None
        return (
            float(res.statistic),
            float(res.pvalue),
            eff,
            "cohens_dz" if eff is not None else None,
            n1,
            n2,
            drop_note,
            v1,
            v2,
        )

    v1 = g1_df[value_col].to_numpy(dtype=float)
    v2 = g2_df[value_col].to_numpy(dtype=float)
    n1, n2 = int(v1.size), int(v2.size)

    if n1 == 0 or n2 == 0:
        return np.nan, np.nan, None, None, n1, n2, "Insufficient sample size", v1, v2

    if pair_test == "mann_whitney":
        res = stats.mannwhitneyu(v1, v2, alternative="two-sided")
        eff = (2.0 * float(res.statistic)) / (n1 * n2) - 1.0
        return float(res.statistic), float(res.pvalue), eff, "rank_biserial", n1, n2, "", v1, v2

    if pair_test in ("welch_t", "student_t"):
        if n1 < 2 or n2 < 2:
            return (
                np.nan,
                np.nan,
                None,
                None,
                n1,
                n2,
                "t-test requires >= 2 observations per group",
                v1,
                v2,
            )
        equal_var = pair_test == "student_t"
        scale = _array_scale(v1, v2)
        if _is_effectively_constant(v1, scale) and _is_effectively_constant(v2, scale):
            m1, m2 = float(np.mean(v1)), float(np.mean(v2))
            if _means_effectively_equal(m1, m2, scale):
                return 0.0, 1.0, 0.0, "cohens_d", n1, n2, "Zero variance in both groups", v1, v2
            sgn = float(np.sign(m1 - m2))
            return (
                sgn * np.inf,
                0.0,
                sgn * np.inf,
                "cohens_d",
                n1,
                n2,
                "Zero variance in both groups with distinct means",
                v1,
                v2,
            )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = stats.ttest_ind(v1, v2, equal_var=equal_var)
        eff = _cohens_d(v1, v2, welch=not equal_var)
        return float(res.statistic), float(res.pvalue), eff, "cohens_d", n1, n2, "", v1, v2

    raise ValueError(f"Unsupported pairwise test: {pair_test!r}")


def _run_dunn_posthoc_table(
    group_frames: Dict[str, pd.DataFrame],
    groups: List[str],
    pair_list: List[Tuple[str, str]],
    value_col: str,
) -> Dict[Tuple[str, str], Tuple[float, float, Optional[float], Optional[str], int, int, str, np.ndarray, np.ndarray]]:
    """Compute Dunn's rank-sum post-hoc z/p using full cohort ranks and tie correction."""
    arrays_by_group: Dict[str, np.ndarray] = {}
    ordered_nonempty: List[str] = []
    for g in groups:
        arr = (
            group_frames[g][value_col].to_numpy(dtype=float)
            if g in group_frames
            else np.empty(0, dtype=float)
        )
        arrays_by_group[g] = arr
        if arr.size > 0:
            ordered_nonempty.append(g)

    mean_ranks: Dict[str, float] = {}
    n_total = 0
    tie_term = 0.0
    if ordered_nonempty:
        all_vals = np.concatenate([arrays_by_group[g] for g in ordered_nonempty])
        n_total = int(all_vals.size)
        full_ranks = stats.rankdata(all_vals, method="average")
        _, tie_counts = np.unique(all_vals, return_counts=True)
        tie_term = float(np.sum(tie_counts.astype(float) ** 3 - tie_counts.astype(float)))
        offset = 0
        for g in ordered_nonempty:
            cnt = int(arrays_by_group[g].size)
            mean_ranks[g] = float(np.mean(full_ranks[offset : offset + cnt]))
            offset += cnt

    out: Dict[Tuple[str, str], Tuple[float, float, Optional[float], Optional[str], int, int, str, np.ndarray, np.ndarray]] = {}
    for g1, g2 in pair_list:
        v1 = arrays_by_group.get(g1, np.empty(0, dtype=float))
        v2 = arrays_by_group.get(g2, np.empty(0, dtype=float))
        n1, n2 = int(v1.size), int(v2.size)
        if n1 == 0 or n2 == 0 or n_total < 2:
            out[(g1, g2)] = (np.nan, np.nan, None, None, n1, n2, "Insufficient sample size", v1, v2)
            continue

        rank_var_factor = (n_total * (n_total + 1.0) / 12.0) - (
            tie_term / (12.0 * float(n_total - 1))
        )
        se = float(np.sqrt(max(rank_var_factor, 0.0) * (1.0 / float(n1) + 1.0 / float(n2))))
        if se <= 0.0:
            z_stat, p_val = 0.0, 1.0
            note = "All observations tied across cohort"
        else:
            z_stat = float((mean_ranks[g1] - mean_ranks[g2]) / se)
            p_val = float(2.0 * stats.norm.sf(abs(z_stat)))
            note = ""
        eff = float((mean_ranks[g1] - mean_ranks[g2]) / float(n_total))
        out[(g1, g2)] = (z_stat, p_val, eff, "mean_rank_diff_norm", n1, n2, note, v1, v2)
    return out


def _run_pooled_mse_t_posthoc_table(
    group_frames: Dict[str, pd.DataFrame],
    groups: List[str],
    pair_list: List[Tuple[str, str]],
    value_col: str,
) -> Dict[Tuple[str, str], Tuple[float, float, Optional[float], Optional[str], int, int, str, np.ndarray, np.ndarray]]:
    """Compute pairwise post-hoc t-tests using the full-cohort one-way ANOVA pooled MSE."""
    arrays_by_group: Dict[str, np.ndarray] = {}
    nonempty_arrays: List[np.ndarray] = []
    for g in groups:
        arr = (
            group_frames[g][value_col].to_numpy(dtype=float)
            if g in group_frames
            else np.empty(0, dtype=float)
        )
        arrays_by_group[g] = arr
        if arr.size > 0:
            nonempty_arrays.append(arr)

    k_groups = len(nonempty_arrays)
    n_total = sum(int(a.size) for a in nonempty_arrays)
    error_df = n_total - k_groups
    all_vals = np.concatenate(nonempty_arrays) if nonempty_arrays else np.empty(0, dtype=float)
    all_scale = float(np.max(np.abs(all_vals))) if all_vals.size > 0 else 0.0

    mse: Optional[float] = None
    if error_df >= 1:
        ss_within = sum(float(np.sum(np.square(a - float(np.mean(a))))) for a in nonempty_arrays)
        mse = ss_within / float(error_df)

    mse_tol = 1e-26 * (all_scale * all_scale) if all_scale > 0.0 else 0.0
    out: Dict[Tuple[str, str], Tuple[float, float, Optional[float], Optional[str], int, int, str, np.ndarray, np.ndarray]] = {}
    for g1, g2 in pair_list:
        v1 = arrays_by_group.get(g1, np.empty(0, dtype=float))
        v2 = arrays_by_group.get(g2, np.empty(0, dtype=float))
        n1, n2 = int(v1.size), int(v2.size)
        if n1 == 0 or n2 == 0:
            out[(g1, g2)] = (np.nan, np.nan, None, None, n1, n2, "Insufficient sample size", v1, v2)
            continue
        if mse is None or error_df < 1:
            out[(g1, g2)] = (
                np.nan,
                np.nan,
                None,
                None,
                n1,
                n2,
                "Pooled-MSE t-test requires error df >= 1",
                v1,
                v2,
            )
            continue

        m1, m2 = float(np.mean(v1)), float(np.mean(v2))
        eff = _cohens_d(v1, v2, welch=False)
        if mse <= mse_tol:
            if _means_effectively_equal(m1, m2, all_scale):
                out[(g1, g2)] = (0.0, 1.0, eff, "cohens_d" if eff is not None else None, n1, n2, "Zero pooled within-group variance", v1, v2)
            else:
                sgn = float(np.sign(m1 - m2))
                out[(g1, g2)] = (sgn * np.inf, 0.0, eff, "cohens_d" if eff is not None else None, n1, n2, "Zero pooled within-group variance with distinct means", v1, v2)
            continue

        se = float(np.sqrt(mse * (1.0 / float(n1) + 1.0 / float(n2))))
        t_stat = float((m1 - m2) / se)
        p_val = float(2.0 * stats.t.sf(abs(t_stat), df=error_df))
        out[(g1, g2)] = (t_stat, p_val, eff, "cohens_d" if eff is not None else None, n1, n2, "", v1, v2)
    return out


def run_group_comparison(
    df: pd.DataFrame,
    value_col: str,
    group_col: str,
    sample_col: Optional[str] = COL_SAMPLE,
    aggregate_by_sample: bool = True,
    test: str = "mann_whitney",
    correction: str = "fdr_bh",
    pairs: Optional[Sequence[Tuple[str, str]]] = None,
    paired_by: Optional[str] = None,
    *,
    donor_col: Optional[str] = None,
    aggregation_level: Optional[Literal["sample", "donor", "cell"]] = None,
    sample_agg_func: Literal["mean", "median"] = "mean",
    alpha: float = 0.05,
    p_adjust: Optional[str] = None,
    _warn_donor: bool = True,
) -> ComparisonResultList:
    """Compare a numeric readout across groups with sample- or donor-level aggregation."""
    if p_adjust is not None:
        correction = p_adjust

    resolved_val_col = value_col if value_col in df.columns else resolve_marker_column(df, value_col)
    if resolved_val_col is None:
        raise KeyError(f"Value column {value_col!r} not found in DataFrame.")
    if group_col not in df.columns:
        raise KeyError(f"Group column {group_col!r} not found in DataFrame.")

    norm_test = _normalize_test_name(test)
    norm_corr = correction.lower().strip()
    if norm_corr not in VALID_CORRECTIONS:
        raise ValueError(
            f"Unsupported correction {correction!r}. Expected one of {VALID_CORRECTIONS}."
        )
    if norm_corr == "tukey" and norm_test != "anova_oneway":
        raise ValueError("correction='tukey' is only supported with test='anova_oneway'.")
    if norm_test in ("wilcoxon_paired", "ttest_paired") and (
        not paired_by or paired_by not in df.columns
    ):
        raise ValueError(
            f"test={norm_test!r} requires an explicit 'paired_by' column present in the DataFrame."
        )
    if donor_col is not None and donor_col not in df.columns:
        raise KeyError(f"Donor column {donor_col!r} not found in DataFrame.")

    if aggregation_level is not None and aggregation_level not in ("sample", "donor", "cell"):
        raise ValueError(
            f"aggregation_level must be 'sample', 'donor', or 'cell', got {aggregation_level!r}."
        )
    if aggregation_level == "donor" and donor_col is None:
        raise ValueError("aggregation_level='donor' requires a valid 'donor_col'.")

    wants_cell = aggregation_level == "cell" or (
        aggregation_level is None and not aggregate_by_sample and donor_col is None
    )
    resolved_sample_col: Optional[str] = None
    if wants_cell:
        use_sample_agg = False
        use_donor_agg = False
        effective_level = "cell"
    else:
        need_sample_col = bool(aggregate_by_sample or aggregation_level == "sample")
        if need_sample_col:
            if sample_col is None:
                raise ValueError(
                    "Sample aggregation requested (aggregate_by_sample=True), but sample_col is None. "
                    "Pass aggregate_by_sample=False or aggregation_level='cell' for cell-level testing."
                )
            if sample_col in df.columns:
                resolved_sample_col = sample_col
            elif sample_col == COL_SAMPLE:
                resolved_sample_col = find_sample_column(df)
                if resolved_sample_col is None:
                    raise ValueError(
                        "Sample aggregation requested (aggregate_by_sample=True), but no valid "
                        "sample column was found in DataFrame. Pass aggregate_by_sample=False or "
                        "aggregation_level='cell' for cell-level testing."
                    )
            else:
                raise ValueError(
                    f"Sample column {sample_col!r} not found in DataFrame for sample aggregation."
                )
        elif sample_col is not None:
            resolved_sample_col = (
                sample_col if sample_col in df.columns else find_sample_column(df)
            )

        use_donor_agg = donor_col is not None and (aggregation_level in (None, "donor"))
        use_sample_agg = bool(resolved_sample_col is not None and not wants_cell)
        if use_donor_agg:
            effective_level = "donor"
        elif use_sample_agg:
            effective_level = "sample"
        else:
            effective_level = "cell"

        if donor_col is None and _warn_donor and resolved_sample_col is not None:
            warn_missing_donor_col(
                df[resolved_sample_col].dropna().unique(),
                donor_col,
                context="run_group_comparison",
            )

    keep_cols = [group_col, resolved_val_col]
    if (
        resolved_sample_col is not None
        and resolved_sample_col in df.columns
        and resolved_sample_col not in keep_cols
    ):
        keep_cols.append(resolved_sample_col)
    if donor_col is not None and donor_col in df.columns and donor_col not in keep_cols:
        keep_cols.append(donor_col)
    if paired_by and paired_by in df.columns and paired_by not in keep_cols:
        keep_cols.append(paired_by)

    work = df[keep_cols].copy()
    work[resolved_val_col] = pd.to_numeric(work[resolved_val_col], errors="coerce")
    drop_cols = [group_col, resolved_val_col]
    if use_donor_agg and donor_col is not None:
        drop_cols.append(donor_col)
    work = work.dropna(subset=drop_cols)
    work = work[np.isfinite(work[resolved_val_col].to_numpy(dtype=float))]
    if work.empty:
        return ComparisonResultList([], aggregation_level=effective_level, correction=norm_corr)

    # Preserve categorical group order when present; otherwise sort alphabetically
    if isinstance(df[group_col].dtype, pd.CategoricalDtype):
        present_set = {str(v) for v in work[group_col].unique()}
        groups = [str(c) for c in df[group_col].cat.categories if str(c) in present_set]
    else:
        groups = sorted({str(v) for v in work[group_col].unique()})
    work["_group_str"] = work[group_col].astype(str)

    agg_fn = "median" if sample_agg_func == "median" else "mean"
    if use_donor_agg and donor_col is not None:
        if use_sample_agg and resolved_sample_col is not None:
            stage1_cols: List[str] = ["_group_str", resolved_sample_col]
            if donor_col not in stage1_cols:
                stage1_cols.append(donor_col)
            if paired_by and paired_by in work.columns and paired_by not in stage1_cols:
                stage1_cols.append(paired_by)
            stage1 = getattr(
                work.groupby(stage1_cols, observed=True, as_index=False)[resolved_val_col],
                agg_fn,
            )()
        else:
            stage1 = work
        stage2_cols: List[str] = ["_group_str", donor_col]
        if paired_by and paired_by in stage1.columns and paired_by not in stage2_cols:
            stage2_cols.append(paired_by)
        work_eval = getattr(
            stage1.groupby(stage2_cols, observed=True, as_index=False)[resolved_val_col],
            agg_fn,
        )()
    elif use_sample_agg and resolved_sample_col is not None:
        agg_cols = ["_group_str", resolved_sample_col]
        if (
            paired_by
            and paired_by in work.columns
            and paired_by not in (group_col, resolved_sample_col)
        ):
            agg_cols.append(paired_by)
        work_eval = getattr(
            work.groupby(agg_cols, observed=True, as_index=False)[resolved_val_col],
            agg_fn,
        )()
    else:
        work_eval = work

    group_frames: Dict[str, pd.DataFrame] = {
        g: work_eval[work_eval["_group_str"] == g].copy() for g in groups
    }

    is_paired_test = norm_test in ("wilcoxon_paired", "ttest_paired")
    rep_id_col: Optional[str] = None
    if not is_paired_test:
        if donor_col is not None and donor_col in work_eval.columns:
            rep_id_col = donor_col
        elif resolved_sample_col is not None and resolved_sample_col in work_eval.columns:
            rep_id_col = resolved_sample_col

    def _check_unpaired_overlap_note(g1_name: str, g2_name: str) -> str:
        if rep_id_col is None:
            return ""
        f1 = group_frames.get(g1_name)
        f2 = group_frames.get(g2_name)
        if f1 is None or f2 is None or f1.empty or f2.empty:
            return ""
        ids1 = {str(v).strip() for v in f1[rep_id_col].dropna().tolist() if str(v).strip()}
        ids2 = {str(v).strip() for v in f2[rep_id_col].dropna().tolist() if str(v).strip()}
        overlap = ids1 & ids2
        if not overlap:
            return ""
        return (
            f"Warning: {len(overlap)} overlapping {rep_id_col!r} replicate ID(s) across "
            f"{g1_name!r} and {g2_name!r}; consider paired testing "
            f"(wilcoxon_paired or ttest_paired with paired_by={rep_id_col!r})"
        )

    if pairs is None:
        pair_list: List[Tuple[str, str]] = list(itertools.combinations(groups, 2))
    else:
        pair_list = [(str(g1), str(g2)) for g1, g2 in pairs]

    if not pair_list:
        return ComparisonResultList(
            [],
            aggregation_level=effective_level,
            correction=norm_corr,
            sample_summary_df=work_eval if use_sample_agg else None,
        )

    # Omnibus step for multi-group tests
    omnibus_test: Optional[str] = None
    omnibus_stat: Optional[float] = None
    omnibus_p: Optional[float] = None
    nonempty_arrays = [
        group_frames[g][resolved_val_col].to_numpy(dtype=float)
        for g in groups
        if g in group_frames and len(group_frames[g]) > 0
    ]

    if norm_test == "kruskal" and len(nonempty_arrays) >= 2:
        omnibus_test = "kruskal"
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                k_res = stats.kruskal(*nonempty_arrays)
            omnibus_stat = float(k_res.statistic) if np.isfinite(k_res.statistic) else 0.0
            omnibus_p = float(k_res.pvalue) if np.isfinite(k_res.pvalue) else 1.0
        except ValueError:
            omnibus_stat, omnibus_p = 0.0, 1.0
    elif norm_test == "anova_oneway" and len(nonempty_arrays) >= 2:
        omnibus_test = "anova_oneway"
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                f_res = stats.f_oneway(*nonempty_arrays)
            omnibus_stat = float(f_res.statistic) if np.isfinite(f_res.statistic) else 0.0
            omnibus_p = float(f_res.pvalue) if np.isfinite(f_res.pvalue) else 1.0
        except ValueError:
            omnibus_stat, omnibus_p = 0.0, 1.0

    # Handle Tukey-Kramer HSD post-hoc for one-way ANOVA when requested
    if norm_test == "anova_oneway" and norm_corr == "tukey":
        group_arrays = [group_frames[g][resolved_val_col].to_numpy(dtype=float) for g in groups]
        all_vals = np.concatenate(group_arrays) if group_arrays else np.empty(0, dtype=float)
        all_scale = float(np.max(np.abs(all_vals))) if all_vals.size > 0 else 0.0
        error_df = sum(int(arr.size) for arr in group_arrays) - len(group_arrays)
        tukey_stat_mat: Optional[np.ndarray] = None
        tukey_pval_mat: Optional[np.ndarray] = None
        fallback_note = ""
        if len(group_arrays) < 2 or any(arr.size < 1 for arr in group_arrays):
            fallback_note = "Tukey-Kramer HSD requires >= 1 observation per group"
        elif error_df < 1:
            fallback_note = "Tukey-Kramer HSD requires error df >= 1"
        elif all_vals.size == 0 or _is_effectively_constant(all_vals, all_scale):
            fallback_note = "Zero total variance across groups"
        else:
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    if all(arr.size >= 2 for arr in group_arrays):
                        tukey_res = stats.tukey_hsd(*group_arrays)
                        tukey_stat_mat = np.asarray(tukey_res.statistic, dtype=float)
                        tukey_pval_mat = np.asarray(tukey_res.pvalue, dtype=float)
                    else:
                        k_groups = len(group_arrays)
                        ss_within = sum(
                            float(np.sum(np.square(arr - float(np.mean(arr)))))
                            for arr in group_arrays
                        )
                        mse = ss_within / float(error_df)
                        means = np.array([float(np.mean(arr)) for arr in group_arrays], dtype=float)
                        ns = np.array([arr.size for arr in group_arrays], dtype=float)
                        tukey_stat_mat = means[:, None] - means[None, :]
                        mse_tol = 1e-26 * (all_scale * all_scale) if all_scale > 0.0 else 0.0
                        if mse <= mse_tol:
                            diff_tol = 1e-12 * all_scale if all_scale > 0.0 else 0.0
                            tukey_pval_mat = np.where(
                                np.abs(tukey_stat_mat) > diff_tol, 0.0, 1.0
                            )
                        else:
                            se_mat = np.sqrt(0.5 * mse * (1.0 / ns[:, None] + 1.0 / ns[None, :]))
                            q_mat = np.abs(tukey_stat_mat) / se_mat
                            tukey_pval_mat = np.asarray(
                                stats.distributions.studentized_range.sf(
                                    q_mat, k_groups, error_df
                                ),
                                dtype=float,
                            )
                        np.fill_diagonal(tukey_pval_mat, 1.0)
            except Exception as exc:
                fallback_note = f"Tukey HSD fallback: {exc}"

        group_idx = {g: idx for idx, g in enumerate(groups)}
        results: List[StatTestResult] = []
        for g1, g2 in pair_list:
            df1 = group_frames.get(g1, work_eval.iloc[0:0])
            df2 = group_frames.get(g2, work_eval.iloc[0:0])
            v1 = df1[resolved_val_col].to_numpy(dtype=float)
            v2 = df2[resolved_val_col].to_numpy(dtype=float)
            note = fallback_note
            if (
                tukey_stat_mat is not None
                and tukey_pval_mat is not None
                and g1 in group_idx
                and g2 in group_idx
            ):
                i, j = group_idx[g1], group_idx[g2]
                stat_val = float(tukey_stat_mat[i, j])
                p_val = float(tukey_pval_mat[i, j])
                if not np.isfinite(stat_val) or not np.isfinite(p_val):
                    stat_val = 0.0 if not np.isfinite(stat_val) else stat_val
                    p_val = 1.0 if not np.isfinite(p_val) else p_val
                    note = note or "Non-finite Tukey HSD result; defaulted to p=1.0"
            else:
                stat_val = 0.0
                p_val = 1.0
                if not note:
                    note = "Group missing from Tukey HSD comparison"
            q_val = p_val
            q_float = float(q_val) if np.isfinite(q_val) else float(np.nan)
            omnibus_ok = omnibus_p is None or (np.isfinite(omnibus_p) and omnibus_p < alpha)
            is_sig = bool(
                np.isfinite(q_float)
                and q_float < alpha
                and (omnibus_p is None or (np.isfinite(omnibus_p) and omnibus_p < alpha))
            )
            sig_lbl = (
                format_significance(q_float, mode="stars")
                if (not np.isfinite(q_float) or omnibus_ok)
                else "ns"
            )
            note = _append_note(note, _check_unpaired_overlap_note(g1, g2))
            if np.isfinite(q_float) and q_float < alpha and not omnibus_ok:
                note = _append_note(
                    note,
                    "Omnibus test non-significant; post-hoc significance gated",
                )
            eff = _cohens_d(v1, v2, welch=False)
            results.append(
                StatTestResult(
                    group1=g1,
                    group2=g2,
                    test_name="anova_oneway_tukey",
                    statistic=stat_val,
                    p_value=p_val,
                    q_value=q_float,
                    n1=int(v1.size),
                    n2=int(v2.size),
                    aggregation_level=effective_level,
                    correction_method="tukey",
                    effect_size=eff,
                    effect_size_name="cohens_d" if eff is not None else None,
                    mean1=float(np.mean(v1)) if v1.size else None,
                    mean2=float(np.mean(v2)) if v2.size else None,
                    median1=float(np.median(v1)) if v1.size else None,
                    median2=float(np.median(v2)) if v2.size else None,
                    significant=is_sig,
                    significance_label=sig_lbl,
                    omnibus_test=omnibus_test,
                    omnibus_statistic=omnibus_stat,
                    omnibus_p_value=omnibus_p,
                    notes=note,
                )
            )
        return ComparisonResultList(
            results,
            aggregation_level=effective_level,
            correction="tukey",
            omnibus_test=omnibus_test,
            omnibus_statistic=omnibus_stat,
            omnibus_p_value=omnibus_p,
            sample_summary_df=work_eval if (use_sample_agg or use_donor_agg) else None,
        )

    # Determine pairwise / post-hoc test
    posthoc_table: Optional[
        Dict[Tuple[str, str], Tuple[float, float, Optional[float], Optional[str], int, int, str, np.ndarray, np.ndarray]]
    ] = None
    if norm_test == "kruskal":
        pair_test = "dunn"
        reported_name = "kruskal_dunn"
        posthoc_table = _run_dunn_posthoc_table(
            group_frames, groups, pair_list, resolved_val_col
        )
    elif norm_test == "anova_oneway":
        pair_test = "pooled_t"
        reported_name = "anova_oneway_pairwise_t"
        posthoc_table = _run_pooled_mse_t_posthoc_table(
            group_frames, groups, pair_list, resolved_val_col
        )
    else:
        pair_test = norm_test
        reported_name = norm_test

    pair_key = paired_by

    raw_records: List[Dict[str, Any]] = []
    raw_p_values: List[float] = []
    for g1, g2 in pair_list:
        if posthoc_table is not None:
            stat_val, p_val, eff, eff_name, n1, n2, notes, v1_eval, v2_eval = posthoc_table[(g1, g2)]
        else:
            df1 = group_frames.get(g1, work_eval.iloc[0:0])
            df2 = group_frames.get(g2, work_eval.iloc[0:0])
            stat_val, p_val, eff, eff_name, n1, n2, notes, v1_eval, v2_eval = _run_pairwise_stat(
                df1, df2, resolved_val_col, g1, g2, pair_test, pair_key
            )
        notes = _append_note(notes, _check_unpaired_overlap_note(g1, g2))
        raw_p_values.append(p_val)
        raw_records.append(
            {
                "group1": g1,
                "group2": g2,
                "statistic": stat_val,
                "p_value": p_val,
                "n1": n1,
                "n2": n2,
                "effect_size": eff,
                "effect_size_name": eff_name,
                "mean1": float(np.mean(v1_eval)) if v1_eval.size else None,
                "mean2": float(np.mean(v2_eval)) if v2_eval.size else None,
                "median1": float(np.median(v1_eval)) if v1_eval.size else None,
                "median2": float(np.median(v2_eval)) if v2_eval.size else None,
                "notes": notes,
            }
        )

    q_values = adjust_p_values(raw_p_values, method=norm_corr)
    results = []
    for rec, q_val in zip(raw_records, q_values):
        q_float = float(q_val) if np.isfinite(q_val) else float(np.nan)
        omnibus_ok = omnibus_p is None or (np.isfinite(omnibus_p) and omnibus_p < alpha)
        is_sig = bool(
            np.isfinite(q_float)
            and q_float < alpha
            and (omnibus_p is None or (np.isfinite(omnibus_p) and omnibus_p < alpha))
        )
        sig_lbl = (
            format_significance(q_float, mode="stars")
            if (not np.isfinite(q_float) or omnibus_ok)
            else "ns"
        )
        rec_notes = rec["notes"]
        if np.isfinite(q_float) and q_float < alpha and not omnibus_ok:
            rec_notes = _append_note(
                rec_notes,
                "Omnibus test non-significant; post-hoc significance gated",
            )
        results.append(
            StatTestResult(
                group1=rec["group1"],
                group2=rec["group2"],
                test_name=reported_name,
                statistic=rec["statistic"],
                p_value=rec["p_value"],
                q_value=q_float,
                n1=rec["n1"],
                n2=rec["n2"],
                aggregation_level=effective_level,
                correction_method=norm_corr,
                effect_size=rec["effect_size"],
                effect_size_name=rec["effect_size_name"],
                mean1=rec["mean1"],
                mean2=rec["mean2"],
                median1=rec["median1"],
                median2=rec["median2"],
                significant=is_sig,
                significance_label=sig_lbl,
                omnibus_test=omnibus_test,
                omnibus_statistic=omnibus_stat,
                omnibus_p_value=omnibus_p,
                notes=rec_notes,
            )
        )

    return ComparisonResultList(
        results,
        aggregation_level=effective_level,
        correction=norm_corr,
        omnibus_test=omnibus_test,
        omnibus_statistic=omnibus_stat,
        omnibus_p_value=omnibus_p,
        sample_summary_df=work_eval if (use_sample_agg or use_donor_agg) else None,
    )


_GROUP_COLUMN_CANDIDATES: Tuple[str, ...] = (
    "Group",
    "group",
    "Condition",
    "condition",
    "Cohort",
    "cohort",
    "Treatment",
    "treatment",
    "Arm",
    "arm",
    "Clinical_Group",
    "clinical_group",
    "Patient_Group",
    "patient_group",
    "Response",
    "response",
    "Subtype",
    "subtype",
    "Group_ID",
    "group_id",
)

_MISSING_GROUP_STRINGS = {"", "nan", "none", "<na>", "nat"}


def infer_sample_group_map(
    df: Optional[Any],
    sample_col: Optional[str] = None,
    group_col: Optional[str] = None,
    cell_type_col: Optional[str] = None,
) -> Optional[Dict[str, str]]:
    """Infer a sample-to-group mapping when a consistent sample-level group column exists.

    Scans *group_col* (or standard cohort group column aliases such as ``Group``,
    ``condition``, ``cohort``, ``treatment``, ``arm``) and returns a mapping when
    every valid sample maps consistently to one non-empty label and at least two
    distinct groups are represented. Returns ``None`` otherwise.
    """
    if df is None:
        return None
    work = df if isinstance(df, pd.DataFrame) else getattr(df, "obs", None)
    if work is None or not isinstance(work, pd.DataFrame) or work.empty:
        return None

    s_col = sample_col if (sample_col is not None and sample_col in work.columns) else None
    if s_col is None:
        s_col = find_sample_column(work)
    if s_col is None or s_col not in work.columns:
        return None

    cols = list(work.columns)
    candidates: List[str] = []
    if group_col is not None:
        if group_col in work.columns:
            candidates.append(group_col)
        else:
            lower_col = {str(c).strip().lower(): str(c) for c in cols}
            matched = lower_col.get(str(group_col).strip().lower())
            if matched is not None:
                candidates.append(matched)
    else:
        for cand in _GROUP_COLUMN_CANDIDATES:
            if cand in cols and cand not in candidates:
                candidates.append(cand)
        lower_col = {str(c).strip().lower(): str(c) for c in cols}
        for cand in _GROUP_COLUMN_CANDIDATES:
            matched = lower_col.get(cand.lower())
            if matched is not None and matched not in candidates:
                candidates.append(matched)

    if not candidates:
        return None

    s_raw = work[s_col]
    s_clean = s_raw.where(s_raw.notna(), "").astype(str).str.strip()
    s_valid = ~s_clean.str.lower().isin(_MISSING_GROUP_STRINGS)

    for cand in candidates:
        if cand == s_col:
            continue
        if cell_type_col is not None and cand == cell_type_col:
            continue

        g_raw = work[cand]
        g_clean = g_raw.where(g_raw.notna(), "").astype(str).str.strip()
        g_valid = ~g_clean.str.lower().isin(_MISSING_GROUP_STRINGS)
        both_valid = s_valid & g_valid
        if not bool(both_valid.any()):
            continue

        pair_df = pd.DataFrame({"sample": s_clean[both_valid], "group": g_clean[both_valid]})
        per_sample_n = pair_df.groupby("sample", observed=True, sort=False)["group"].nunique()
        if per_sample_n.empty or int(per_sample_n.max()) > 1:
            continue

        mapping: Dict[str, str] = {}
        for s_val, grp_val in zip(pair_df["sample"].tolist(), pair_df["group"].tolist()):
            if s_val not in mapping:
                mapping[s_val] = grp_val

        if len(set(mapping.values())) >= 2:
            return mapping

    return None


__all__ = [
    "StatTestResult",
    "ComparisonResultList",
    "VALID_TESTS",
    "VALID_CORRECTIONS",
    "adjust_p_values",
    "adjust_pvalues",
    "format_significance",
    "format_significance_stars",
    "infer_sample_group_map",
    "results_to_dataframe",
    "run_group_comparison",
    "warn_missing_donor_col",
]
