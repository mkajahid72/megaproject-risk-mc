"""Small rank-statistics helpers implemented with numpy only."""

from __future__ import annotations

import numpy as np

__all__ = ["rankdata", "spearman"]


def rankdata(values: np.ndarray) -> np.ndarray:
    """Return 1-based ranks of ``values`` with ties given their average rank."""
    x = np.asarray(values, dtype=float).ravel()
    if x.size == 0:
        return np.empty(0, dtype=float)
    _, inverse, counts = np.unique(x, return_inverse=True, return_counts=True)
    last_rank = np.cumsum(counts)  # highest rank within each tie group
    average = last_rank - (counts - 1) / 2.0
    return average[inverse]


def spearman(x: np.ndarray, y: np.ndarray) -> float:
    """Spearman rank correlation of two equal-length samples.

    Computed as the Pearson correlation of average ranks. Returns ``nan`` when
    either sample is constant (the coefficient is undefined).
    """
    x = np.asarray(x, dtype=float).ravel()
    y = np.asarray(y, dtype=float).ravel()
    if x.shape != y.shape:
        raise ValueError(f"spearman: samples must have equal length ({x.size} != {y.size})")
    if x.size < 2:
        return float("nan")
    rx, ry = rankdata(x), rankdata(y)
    rx -= rx.mean()
    ry -= ry.mean()
    denom = float(np.sqrt((rx * rx).sum() * (ry * ry).sum()))
    if denom == 0.0:
        return float("nan")
    return float((rx * ry).sum() / denom)
