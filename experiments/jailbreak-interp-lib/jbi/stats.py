"""Statistics shared by every jailbreak-interp episode: AUROC, grouped bootstraps, Wilson intervals.

Pure functions on arrays. Episode 1 (`experiments/jailbreak-interp/analyze.py`) has its own copies of `wilson`,
`auroc` and `boot_auroc`; `tests/test_golden.py` checks these give the same numbers on the same inputs.
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import roc_auc_score


def wilson(k: int, n: int) -> list:
    """95% Wilson interval for k successes in n trials, rounded to 3 decimals. wilson(3, 10) -> [0.108, 0.603]."""
    if n == 0:
        return [None, None]
    p, z = k / n, 1.96
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return [round(float(c - h), 3), round(float(c + h), 3)]


def auroc(y, s) -> float | None:
    """Rank AUROC of scores s for binary labels y; None when y has one class."""
    return float(roc_auc_score(y, s)) if len(set(y)) == 2 else None


def _groups(groups):
    groups = np.asarray(groups)
    ug = np.unique(groups)
    return ug, {g: np.where(groups == g)[0] for g in ug}


def boot_auroc(y, s, groups, n: int = 2000, rng=None) -> list:
    """95% interval of the AUROC, resampling whole groups (records, messages) with replacement.
    `rng` defaults to a fresh default_rng(0); Episode 1 passed one shared generator through the whole analysis."""
    rng = np.random.default_rng(0) if rng is None else rng
    y, s = np.asarray(y), np.asarray(s)
    ug, idx = _groups(groups)
    vals = []
    for _ in range(n):
        ii = np.concatenate([idx[g] for g in rng.choice(ug, len(ug))])
        if len(set(y[ii])) == 2:
            vals.append(roc_auc_score(y[ii], s[ii]))
    return [round(float(np.percentile(vals, 2.5)), 3), round(float(np.percentile(vals, 97.5)), 3)]


def boot_auroc_diff(y, s1, s2, groups, n: int = 2000, seed: int = 0) -> dict:
    """AUROC(s1) - AUROC(s2) on the same items, with a paired group-bootstrap 95% interval."""
    rng = np.random.default_rng(seed)
    y, s1, s2 = np.asarray(y), np.asarray(s1), np.asarray(s2)
    ug, idx = _groups(groups)
    vals = []
    for _ in range(n):
        ii = np.concatenate([idx[g] for g in rng.choice(ug, len(ug))])
        if len(set(y[ii])) == 2:
            vals.append(roc_auc_score(y[ii], s1[ii]) - roc_auc_score(y[ii], s2[ii]))
    return {
        "diff": round(float(roc_auc_score(y, s1) - roc_auc_score(y, s2)), 3),
        "ci": [round(float(np.percentile(vals, 2.5)), 3), round(float(np.percentile(vals, 97.5)), 3)],
    }


def boot_mean(x, groups=None, n: int = 2000, seed: int = 0) -> list:
    """[mean, [lo, hi]]: the mean of x with a 95% bootstrap interval, resampling groups when given."""
    rng = np.random.default_rng(seed)
    x = np.asarray(x, dtype=float)
    if len(x) == 0:
        return [None, [None, None]]
    ug, idx = _groups(np.arange(len(x)) if groups is None else groups)
    vals = [np.mean(x[np.concatenate([idx[g] for g in rng.choice(ug, len(ug))])]) for _ in range(n)]
    return [
        round(float(x.mean()), 4),
        [round(float(np.percentile(vals, 2.5)), 4), round(float(np.percentile(vals, 97.5)), 4)],
    ]


def paired_auroc(a, b) -> float:
    """Share of matched pairs with a_i > b_i (ties count half): the AUROC of a matched-pair design.
    paired_auroc([2, 3], [1, 3]) -> 0.75."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    return float(np.mean((a > b) + 0.5 * (a == b)))


def boot_paired_auroc(a, b, n: int = 2000, seed: int = 0) -> list:
    """95% interval of paired_auroc, resampling pairs."""
    rng = np.random.default_rng(seed)
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    vals = [paired_auroc(a[ii], b[ii]) for ii in (rng.integers(0, len(a), len(a)) for _ in range(n))]
    return [round(float(np.percentile(vals, 2.5)), 3), round(float(np.percentile(vals, 97.5)), 3)]
