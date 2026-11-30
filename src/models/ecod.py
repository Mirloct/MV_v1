"""ECOD: Empirical-Cumulative-distribution-based Outlier Detection.

Data sources / inputs: the Isolation Forest's matrix (numeric, cyclical, boolean
columns; one-hot withheld), fitted on the training rows only.
Created: 2026-11-30
Last modified: 2026-11-30
Changelog: 2026-11-30 — added as the VAE's parallel challenger (compared every run).

Reference: Z. Li, Y. Zhao, X. Hu, N. Botta, C. Ionescu, G. H. Chen, "ECOD:
Unsupervised Outlier Detection Using Empirical Cumulative Distribution
Functions", IEEE TKDE 35(12), 2023 (arXiv:2201.00382). Algorithm 1:

* per column j, left tail ``F_j(x) = P(X_j <= x)`` and right tail
  ``1 - F_j(x-) = P(X_j >= x)`` from the TRAINING sample;
* ``O_left = -sum_j log F_left``, ``O_right = -sum_j log F_right``,
  ``O_auto = -sum_j log(F_left if skew_j < 0 else F_right)``;
* score = max(O_left, O_right, O_auto); higher = more anomalous.

Properties that matter here: no hyperparameters (nothing to tune, nothing to
over-fit on label-free selection), tail probabilities invariant to any
increasing per-column transform (only the skew-based side choice of O_auto
depends on scale), linear time, and an exact
per-column explanation (each column's tail term). It assumes columns are
independent, so it does not see dependency or contextual anomalies.
"""
from __future__ import annotations

import warnings

import numpy as np
import scipy.sparse as sp
from scipy.stats import skew


class ECODDetector:
    """Parameter-free tail-probability detector; ``score_samples`` grows with anomaly."""

    def fit(self, X) -> "ECODDetector":
        X = _dense(X)
        if X.ndim != 2 or X.shape[0] < 2:
            raise ValueError(f"ECOD needs a 2-D matrix with at least 2 rows, got shape {X.shape}.")
        if not np.isfinite(X).all():
            raise ValueError("ECOD: the fit matrix contains NaN/inf; impute before fitting.")
        self.sorted_ = np.sort(X, axis=0)
        self.n_ = X.shape[0]
        with np.errstate(invalid="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)   # constant column: skew undefined -> 0
            self.skew_negative_ = np.nan_to_num(skew(X, axis=0), nan=0.0) < 0
        return self

    def column_tail_scores(self, X) -> np.ndarray:
        """Per-row, per-column ``-log`` tail terms of the aggregate that set the row's score.

        The score is max(O_left, O_right, O_auto); the explanation uses the terms of
        whichever of the three won for that row, so it names the column that
        actually drove the score.
        """
        terms = self._term_sets(_dense(X))
        winner = np.argmax(np.vstack([t.sum(1) for t in terms]), axis=0)
        return np.stack(terms)[winner, np.arange(winner.size)]

    def score_samples(self, X) -> np.ndarray:
        return np.max(np.vstack([t.sum(1) for t in self._term_sets(_dense(X))]), axis=0)

    def _term_sets(self, X):
        left, right = self._tails(X)
        return left, right, np.where(self.skew_negative_, left, right)

    def _tails(self, X):
        if X.shape[1] != self.sorted_.shape[1]:
            raise ValueError(f"ECOD fitted on {self.sorted_.shape[1]} columns, got {X.shape[1]}.")
        # Counts include the point's own value (<= / >=); the +1/(n+1) smoothing keeps
        # a value beyond the training range finite and still more extreme than any seen.
        n = self.n_
        le = np.column_stack([np.searchsorted(self.sorted_[:, j], X[:, j], side="right")
                              for j in range(X.shape[1])])
        ge = n - np.column_stack([np.searchsorted(self.sorted_[:, j], X[:, j], side="left")
                                  for j in range(X.shape[1])])
        return -np.log((le + 1) / (n + 1)), -np.log((ge + 1) / (n + 1))


def _dense(X) -> np.ndarray:
    return X.toarray().astype(float) if sp.issparse(X) else np.asarray(X, dtype=float)
