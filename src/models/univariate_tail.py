"""Univariate-tail detector: the most extreme single variable of each row.

Data sources / inputs: the Isolation Forest's own matrix (numeric view); median and
robust scale per column are fitted on the train rows only.
Created: 2026-12-27
Last modified: 2026-12-27
Changelog: 2026-12-27 — first version (ledger 21.3: optional fused score, off by default).

Why: a forest splits on columns picked at random, so with about 100 inputs an extreme
in ONE column is almost never isolated early. On the 100-variable benchmark 4% of such
extremes reached the queue, against 49% with 20 inputs (a random entity gets in 5% of the time) (docs/panel_100_variables.md).
The score is the largest ``|x - median| / (1.4826 MAD)`` over columns, so width does not
dilute it. Limit: it only sees one variable at a time, and a heavy-tailed column can
own the queue; the planted re-check compares the queue with and without it every run.
"""
from __future__ import annotations

from collections.abc import Sequence

import numpy as np

__all__ = ["UnivariateTailDetector"]

_MAD_TO_SD = 1.4826


def _dense(X) -> np.ndarray:
    return np.asarray(X.toarray() if hasattr(X, "toarray") else X, dtype=float)


class UnivariateTailDetector:
    """Largest robust deviation of a row from the training centre, over columns."""

    def __init__(self, feature_names: Sequence[str]):
        self.feature_names = list(feature_names)

    def fit(self, X) -> "UnivariateTailDetector":
        X = _dense(X)
        if X.shape[1] != len(self.feature_names):
            raise ValueError(f"univariate tail: {X.shape[1]} columns but {len(self.feature_names)} names")
        self.center_ = np.median(X, axis=0)
        mad = _MAD_TO_SD * np.median(np.abs(X - self.center_), axis=0)
        sd = X.std(axis=0)
        self.scale_ = np.where(mad > 1e-12, mad, np.where(sd > 1e-12, sd, 1.0))
        return self

    def column_z(self, X) -> np.ndarray:
        return (_dense(X) - self.center_) / self.scale_

    def score_samples(self, X) -> np.ndarray:
        """Higher = further out in its most extreme variable."""
        return np.abs(self.column_z(X)).max(axis=1)

    def explain(self, X, rows, top: int = 3) -> list:
        """Top-``top`` variables by |z| for the rows flagged in ``rows``, as analyst-readable text."""
        z = self.column_z(_dense(X)[np.asarray(rows, dtype=bool)])
        order = np.argsort(-np.abs(z), axis=1, kind="stable")[:, :top]
        return ["; ".join(f"{self.feature_names[j]}: z={row[j]:+.1f} vs population" for j in best)
                for row, best in zip(z, order)]

    def params(self) -> dict:
        return {"columns": len(self.feature_names), "scale": "1.4826 MAD (train rows)"}
