"""Small-sample paired analyses for revision evaluations."""

from __future__ import annotations

import numpy as np


def exact_sign_flip_mean_pvalue(differences: np.ndarray, chunk_size: int = 65536) -> float:
    """Two-sided exact sign-flip p-value for a mean paired difference.

    Enumerates all 2^n sign assignments and compares absolute permutation means
    with the absolute observed mean. Zero differences are retained. This is a
    conditional paired randomization test and requires sign symmetry under the
    null; it does not make dependent training folds independent.
    """
    values = np.asarray(differences, dtype=np.float64)
    if values.ndim != 1 or len(values) == 0:
        raise ValueError("differences must be a non-empty one-dimensional array")
    if not np.isfinite(values).all():
        raise ValueError("differences must be finite")
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    n = len(values)
    observed = abs(float(values.mean()))
    total = 1 << n
    extreme = 0
    bits = np.arange(n, dtype=np.uint64)
    for start in range(0, total, chunk_size):
        integers = np.arange(start, min(start + chunk_size, total), dtype=np.uint64)
        signs = 1 - 2 * ((integers[:, None] >> bits[None, :]) & 1).astype(np.float64)
        statistics = np.abs(signs @ values / n)
        extreme += int(np.count_nonzero(statistics >= observed - 1e-15))
    return extreme / total


def holm_adjust(pvalues: np.ndarray) -> np.ndarray:
    """Holm step-down adjusted p-values, preserving the original order."""
    values = np.asarray(pvalues, dtype=np.float64)
    if values.ndim != 1 or len(values) == 0 or not np.isfinite(values).all():
        raise ValueError("pvalues must be a non-empty finite one-dimensional array")
    if np.any((values < 0) | (values > 1)):
        raise ValueError("pvalues must lie in [0, 1]")
    order = np.argsort(values, kind="stable")
    adjusted_sorted = np.empty(len(values), dtype=np.float64)
    running = 0.0
    for rank, index in enumerate(order):
        candidate = (len(values) - rank) * values[index]
        running = max(running, candidate)
        adjusted_sorted[rank] = min(1.0, running)
    adjusted = np.empty(len(values), dtype=np.float64)
    adjusted[order] = adjusted_sorted
    return adjusted
