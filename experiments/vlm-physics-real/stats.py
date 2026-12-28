"""AUROC and cluster-bootstrap intervals (pairs resampled together: the cluster is the base scene)."""

import numpy as np


def auroc(y, s) -> float:
    """Mann-Whitney AUROC with ties counted as half. y in {0, 1}; NaN if one class is missing."""
    y, s = np.asarray(y), np.asarray(s, dtype=float)
    pos, neg = s[y == 1], s[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    gt = (pos[:, None] > neg[None, :]).sum()
    eq = (pos[:, None] == neg[None, :]).sum()
    return float((gt + 0.5 * eq) / (len(pos) * len(neg)))


def _clusters(groups):
    groups = np.asarray(groups)
    uniq, inv = np.unique(groups, return_inverse=True)
    return [np.where(inv == k)[0] for k in range(len(uniq))]


def boot(stat, groups, n: int = 2000, seed: int = 0) -> tuple[float, float]:
    """95% percentile interval of stat(index_array) over cluster resamples."""
    rng = np.random.default_rng(seed)
    cl = _clusters(groups)
    vals = []
    for _ in range(n):
        idx = np.concatenate([cl[k] for k in rng.integers(0, len(cl), len(cl))])
        v = stat(idx)
        if np.isfinite(v):
            vals.append(v)
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def boot_auroc(y, s, groups, n: int = 2000, seed: int = 0) -> tuple[float, float]:
    y, s = np.asarray(y), np.asarray(s, dtype=float)
    return boot(lambda i: auroc(y[i], s[i]), groups, n, seed)


def boot_mean(x, groups, n: int = 2000, seed: int = 0) -> tuple[float, float]:
    x = np.asarray(x, dtype=float)
    return boot(lambda i: float(x[i].mean()), groups, n, seed)
