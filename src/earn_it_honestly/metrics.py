"""IQM and bootstrap confidence intervals, matching the convention used in the
sibling social-dilemma-rl repo."""
from __future__ import annotations

from typing import Callable, Sequence, Tuple

import numpy as np


def iqm(values: Sequence[float]) -> float:
    arr = np.sort(np.asarray(values, dtype=float))
    n = len(arr)
    lo, hi = n // 4, n - n // 4
    middle = arr[lo:hi] if hi > lo else arr
    return float(np.mean(middle))


def bootstrap_ci(
    values: Sequence[float],
    statistic: Callable[[Sequence[float]], float] = iqm,
    n_resamples: int = 2000,
    confidence: float = 0.95,
    seed: int = 0,
) -> Tuple[float, float]:
    arr = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    n = len(arr)
    stats = np.empty(n_resamples)
    for i in range(n_resamples):
        sample = arr[rng.integers(0, n, size=n)]
        stats[i] = statistic(sample)
    alpha = (1 - confidence) / 2
    lo = float(np.quantile(stats, alpha))
    hi = float(np.quantile(stats, 1 - alpha))
    return lo, hi
