"""Statistical aggregation and significance testing utilities for CanineLang v3-research."""

from __future__ import annotations

from typing import Callable, Dict, Mapping, Sequence

import numpy as np
from scipy import stats


def aggregate_seed_metrics(
    metric_dicts: Sequence[Mapping[str, float]],
) -> Dict[str, Dict[str, float]]:
    """Aggregate scalar metrics across random seeds into mean, std, n, min, max."""
    if not metric_dicts:
        return {}
    keys = sorted({k for d in metric_dicts for k, v in d.items() if isinstance(v, (int, float))})
    out: Dict[str, Dict[str, float]] = {}
    for k in keys:
        vals = [float(d[k]) for d in metric_dicts if k in d and isinstance(d[k], (int, float)) and np.isfinite(float(d[k]))]
        if not vals:
            continue
        arr = np.array(vals, dtype=np.float64)
        std = float(np.std(arr, ddof=1)) if arr.size >= 2 else 0.0
        out[k] = {
            "mean": round(float(np.mean(arr)), 4),
            "std": round(std, 4),
            "n": float(arr.size),
            "min": round(float(np.min(arr)), 4),
            "max": round(float(np.max(arr)), 4),
        }
    return out


def paired_bootstrap_test(
    y_true: Sequence[int],
    pred_a: Sequence[int],
    pred_b: Sequence[int],
    metric_fn: Callable[[np.ndarray, np.ndarray], float],
    n_boot: int = 2000,
    seed: int = 42,
) -> Dict[str, float]:
    """Two-sided paired bootstrap test comparing `metric(y, pred_b) - metric(y, pred_a)`."""
    yt = np.asarray(y_true)
    pa = np.asarray(pred_a)
    pb = np.asarray(pred_b)
    if not (yt.shape == pa.shape == pb.shape) or yt.size == 0:
        raise ValueError("y_true, pred_a, and pred_b must be non-empty arrays of identical shape.")

    rng = np.random.default_rng(seed)
    n = yt.size
    diffs = np.empty(int(n_boot), dtype=np.float64)
    for b in range(int(n_boot)):
        idx = rng.integers(0, n, size=n)
        diffs[b] = float(metric_fn(yt[idx], pb[idx])) - float(metric_fn(yt[idx], pa[idx]))

    diff_mean = float(np.mean(diffs))
    ci_low, ci_high = np.percentile(diffs, [2.5, 97.5])
    # Two-sided bootstrap p-value relative to zero difference
    p_pos = float(np.mean(diffs <= 0.0))
    p_neg = float(np.mean(diffs >= 0.0))
    p_val = float(min(1.0, 2.0 * min(p_pos, p_neg)))
    return {
        "diff_mean": round(diff_mean, 5),
        "ci_low": round(float(ci_low), 5),
        "ci_high": round(float(ci_high), 5),
        "p_value": round(p_val, 5),
    }


def paired_seed_ttest(
    values_a: Sequence[float],
    values_b: Sequence[float],
) -> Dict[str, float]:
    """Paired two-sided t-test on matching seeds (`values_b - values_a`)."""
    a = np.asarray(values_a, dtype=np.float64)
    b = np.asarray(values_b, dtype=np.float64)
    if a.shape != b.shape or a.size < 2:
        return {"diff_mean": 0.0, "t_stat": 0.0, "p_value": 1.0}
    diff = b - a
    diff_mean = float(np.mean(diff))
    if np.allclose(diff, diff[0]):
        return {"diff_mean": round(diff_mean, 5), "t_stat": 0.0, "p_value": 1.0 if diff_mean == 0.0 else 0.0}
    res = stats.ttest_rel(b, a)
    t_stat = float(res.statistic) if np.isfinite(res.statistic) else 0.0
    p_val = float(res.pvalue) if np.isfinite(res.pvalue) else 1.0
    return {
        "diff_mean": round(diff_mean, 5),
        "t_stat": round(t_stat, 4),
        "p_value": round(p_val, 5),
    }
