"""Parameter-free reference detectors for benchmarks (never shipped).

A detector is only worth its complexity if it beats what a careful analyst
could do with a spreadsheet. Two references, both fitted on the training rows
only and with no hyper-parameters, so they cannot be tuned toward a result:

* ``robust_z_max`` -- for each row, the largest robust z-score over columns,
  ``|x - median| / (1.4826 * MAD)``. The "one variable is crazy" rule; it is
  the natural detector for *global* anomalies.
* ``ecod_scores`` -- ECOD (Li, Zhao, Hu, Botta, Ionescu & Chen, *ECOD:
  Unsupervised Outlier Detection Using Empirical Cumulative Distribution
  Functions*, IEEE TKDE 2022). Sum over columns of the tail surprisal of each
  value under the column's empirical CDF, using the left, right or
  skewness-chosen tail, and the maximum of the three totals. In ADBench (Han et
  al., NeurIPS 2022) it is among the strongest parameter-free detectors.

Columns with zero spread on the fitting rows (constant one-hot levels) carry no
information there; robust z falls back to the standard deviation and then to
1, so a value never divides by zero.
"""
from __future__ import annotations

import numpy as np
from scipy import stats

__all__ = ["robust_z_max", "ecod_scores"]


def _fit_rows(X, fit_mask):
    X = np.asarray(X, dtype=float)
    mask = np.asarray(fit_mask, dtype=bool)
    if X.ndim != 2 or mask.shape != (X.shape[0],):
        raise ValueError(f"X must be 2-D and fit_mask one flag per row; got {X.shape} and {mask.shape}")
    if mask.sum() < 2:
        raise ValueError("need at least 2 fitting rows")
    if not np.isfinite(X).all():
        raise ValueError("X contains non-finite values; impute before scoring")
    return X, X[mask]


def robust_z_max(X, fit_mask) -> np.ndarray:
    """Largest robust |z| per row; centre and scale from ``fit_mask`` rows only."""
    X, ref = _fit_rows(X, fit_mask)
    med = np.median(ref, axis=0)
    scale = 1.4826 * np.median(np.abs(ref - med), axis=0)
    sd = ref.std(axis=0)
    scale = np.where(scale > 1e-12, scale, np.where(sd > 1e-12, sd, 1.0))
    return np.max(np.abs(X - med) / scale, axis=1)


def _tail_surprisal(ref_sorted: np.ndarray, x: np.ndarray) -> tuple:
    n = ref_sorted.size
    left = np.searchsorted(ref_sorted, x, side="right") / n          # P(X <= x)
    right = 1.0 - np.searchsorted(ref_sorted, x, side="left") / n    # P(X >= x)
    floor = 1.0 / (n + 1.0)
    return -np.log(np.maximum(left, floor)), -np.log(np.maximum(right, floor))


def ecod_scores(X, fit_mask) -> np.ndarray:
    """ECOD outlier score (higher = more anomalous), ECDFs fitted on ``fit_mask`` rows."""
    X, ref = _fit_rows(X, fit_mask)
    o_left = np.zeros(X.shape[0])
    o_right = np.zeros(X.shape[0])
    o_auto = np.zeros(X.shape[0])
    skew = np.nan_to_num(stats.skew(ref, axis=0), nan=0.0)
    for j in range(X.shape[1]):
        sl, sr = _tail_surprisal(np.sort(ref[:, j]), X[:, j])
        o_left += sl
        o_right += sr
        o_auto += sl if skew[j] < 0 else sr
    return np.maximum.reduce([o_left, o_right, o_auto])
