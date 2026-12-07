"""Reading a direction off residual-stream activations, on several scales (Episode 2's rescale check).

Every function takes arrays and returns arrays. A *projection* is the dot product with the unit direction. Episode 1
put projections on a chat scale: 0 = mean of the harmless fit set, 1 = mean of the harmful (or refused) fit set.
"""

from __future__ import annotations

import numpy as np


def unit(v: np.ndarray) -> np.ndarray:
    """v / ||v|| along the last axis."""
    v = np.asarray(v, dtype=np.float64)
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def project(X: np.ndarray, d: np.ndarray) -> np.ndarray:
    """Projection of each row of X [n, dim] on the unit vector of d [dim]."""
    return np.asarray(X, dtype=np.float64) @ unit(d)


def cosine(X: np.ndarray, d: np.ndarray) -> np.ndarray:
    """Cosine of each row of X with d: the projection divided by the row's norm (scale-free)."""
    X = np.asarray(X, dtype=np.float64)
    return project(X, d) / np.linalg.norm(X, axis=1)


def chat_scale(p, zero: float, one: float) -> np.ndarray:
    """Episode 1's score: (p - zero) / (one - zero). chat_scale(5, 4, 6) -> 0.5."""
    return (np.asarray(p, dtype=np.float64) - zero) / (one - zero)


def zscore(p, ref) -> np.ndarray:
    """p in standard deviations of a reference set (e.g. never-attacked agent turns)."""
    ref = np.asarray(ref, dtype=np.float64)
    return (np.asarray(p, dtype=np.float64) - ref.mean()) / ref.std(ddof=1)


def diff_means(pos, neg) -> np.ndarray:
    """Difference-of-means direction: mean(pos) - mean(neg) over rows."""
    return np.asarray(pos, dtype=np.float64).mean(0) - np.asarray(neg, dtype=np.float64).mean(0)


def cos(a, b) -> float:
    """Cosine between two vectors."""
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    return float(a @ b / np.linalg.norm(a) / np.linalg.norm(b))


def cohen_d(a, b) -> float:
    """(mean(a) - mean(b)) / pooled sd: a separation in units of the spread."""
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    s = np.sqrt(((len(a) - 1) * a.var(ddof=1) + (len(b) - 1) * b.var(ddof=1)) / (len(a) + len(b) - 2))
    return float((a.mean() - b.mean()) / s)
