"""95% bootstrap CIs by resampling items, not calls (design doc section 5)."""
from __future__ import annotations

from typing import Callable

import numpy as np

N_RESAMPLES = 10_000
SEED = 20261214


def ci_mean(per_item: np.ndarray, n: int = N_RESAMPLES, seed: int = SEED) -> tuple[float, float, float]:
    """Estimate and 95% CI of the mean of a per-item metric."""
    v = np.asarray(per_item, dtype=float)
    v = v[~np.isnan(v)]
    if len(v) == 0:
        return (np.nan, np.nan, np.nan)
    rng = np.random.default_rng(seed)
    means = np.empty(n)
    for start in range(0, n, 1000):
        idx = rng.integers(0, len(v), size=(min(1000, n - start), len(v)))
        means[start:start + len(idx)] = v[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(v.mean()), float(lo), float(hi)


def ci_stat(n_items: int, fn: Callable[[np.ndarray], float], n: int = N_RESAMPLES,
            seed: int = SEED) -> tuple[float, float, float]:
    """Estimate and 95% CI of any statistic; fn takes an array of resampled item indices."""
    if n_items == 0:
        return (np.nan, np.nan, np.nan)
    rng = np.random.default_rng(seed)
    stats = np.array([fn(rng.integers(0, n_items, n_items)) for _ in range(n)], dtype=float)
    if np.isnan(stats).all():
        return float(fn(np.arange(n_items))), np.nan, np.nan
    lo, hi = np.nanpercentile(stats, [2.5, 97.5])
    return float(fn(np.arange(n_items))), float(lo), float(hi)


def fmt(est_lo_hi: tuple[float, float, float], pct: bool = True) -> str:
    est, lo, hi = est_lo_hi
    if pct:
        return f"{100 * est:.1f}% [{100 * lo:.1f}, {100 * hi:.1f}]"
    return f"{est:.4g} [{lo:.4g}, {hi:.4g}]"
