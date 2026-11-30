"""The Isolation Forest's own numeric view: imputed values without the VAE's transform.

Data sources / inputs: the fitted preprocessing pipeline and a raw panel frame
(or the already-transformed matrix for the shared view).
Created: 2026-11-30
Last modified: 2026-11-30
Changelog: 2026-11-30 — IF no longer inherits the VAE's Yeo-Johnson numeric
transform by default (statistical audit, 20 seeds: OOT P95 entity recall
0.17 -> 0.41 with the untransformed view).

Why the two detectors need different numeric scales
---------------------------------------------------
Yeo-Johnson (and any Gaussianising transform) is fitted to pull long tails
toward the bulk, which is what a VAE with a Gaussian/Huber reconstruction loss
needs. An Isolation Forest picks each split uniformly in ``[min, max]`` of one
column, so the depth at which an extreme row is isolated depends on the *gap*
between it and the bulk. Compressing the tail shrinks exactly that gap. The
forest is invariant to per-column increasing affine maps (standard or robust
scaling give identical trees given the same random draws), so the natural
input is the imputed value itself: no transform is learned for IF at all.
Ref.: Liu, Ting & Zhou (2008) "Isolation Forest", ICDM, sec. 3-4 (path length
and split selection); Hariri et al. (2021) "Extended Isolation Forest", IEEE
TKDE (axis-parallel split bias).

Views
-----
* ``"untransformed"`` (default): numeric columns are the imputed source values
  (same imputer, same panel features, fitted on the same rows); cyclical and
  boolean columns are as in the shared matrix; one-hot columns are withheld.
* ``"shared"``: the previous behaviour, the VAE's matrix minus one-hot columns.

The choice is re-checked on every run by :func:`view_diagnostics`, which
reports how strongly the shared transform compresses each column's upper tail
on the fit rows, so a real-data run can justify switching back.
"""
from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd
import scipy.sparse as sp

IFOREST_NUMERIC_VIEWS = ("untransformed", "shared")
NUMERIC_PREFIX = "num__"
CATEGORICAL_PREFIX = "cat__"


def _drop_categorical(X, names: Sequence[str]):
    keep = np.array([not str(n).startswith(CATEGORICAL_PREFIX) for n in names], dtype=bool)
    kept = [n for n, k in zip(names, keep) if k]
    if keep.all():
        return X, kept
    return (X.tocsc()[:, keep].tocsr() if sp.issparse(X) else X[:, keep]), kept


def _numeric_branch(preprocessor):
    column_transform = preprocessor.named_steps["column_transform"]
    for name, transformer, columns in column_transform.transformers_:
        if name == "num":
            return transformer, list(columns)
    raise ValueError("The fitted preprocessor has no 'num' branch; cannot build the IF view.")


class IForestView:
    """Fitted mapping from a raw panel frame (plus its shared matrix) to the IF matrix."""

    def __init__(self, view: str = "untransformed"):
        if view not in IFOREST_NUMERIC_VIEWS:
            raise ValueError(f"iforest_numeric_view must be one of {IFOREST_NUMERIC_VIEWS}, got {view!r}")
        self.view = view

    def fit(self, preprocessor, feature_names: Sequence[str]) -> "IForestView":
        self.preprocessor_ = preprocessor
        self.feature_names_in_ = [str(n) for n in feature_names]
        _, self.feature_names_ = _drop_categorical(np.empty((0, len(feature_names))), self.feature_names_in_)
        self.numeric_positions_ = [i for i, n in enumerate(self.feature_names_) if n.startswith(NUMERIC_PREFIX)]
        if self.view == "untransformed":
            numeric_pipe, columns = _numeric_branch(preprocessor)
            self.imputer_ = numeric_pipe.named_steps["impute"]
            self.numeric_columns_ = columns
            if len(columns) != len(self.numeric_positions_):
                raise ValueError(
                    f"IF view: the numeric branch has {len(columns)} input column(s) but the matrix "
                    f"has {len(self.numeric_positions_)} '{NUMERIC_PREFIX}' column(s); the 1:1 mapping "
                    "the untransformed view relies on does not hold. Use iforest_numeric_view='shared'.")
        return self

    def raw_numeric(self, frame: pd.DataFrame) -> np.ndarray:
        """Imputed, untransformed numeric block for ``frame`` (fit-row imputer)."""
        features = self.preprocessor_.named_steps["panel_features"].transform(frame)
        block = np.asarray(self.imputer_.transform(features[self.numeric_columns_]), dtype=np.float64)
        if not np.isfinite(block).all():
            bad = [c for c, ok in zip(self.numeric_columns_, np.isfinite(block).all(axis=0)) if not ok]
            raise ValueError(f"IF view: non-finite values after imputation in {bad}; fix the source "
                             "data or the imputer before fitting the Isolation Forest.")
        return block

    def transform(self, frame: pd.DataFrame, X_shared):
        """IF matrix aligned row-for-row with ``frame`` and ``X_shared``."""
        X_if, names = _drop_categorical(X_shared, self.feature_names_in_)
        if names != self.feature_names_:
            raise ValueError("IF view: feature names differ from the ones the view was fitted on.")
        if self.view == "shared" or not self.numeric_positions_:
            return X_if
        dense = X_if.toarray() if sp.issparse(X_if) else np.array(X_if, dtype=np.float64, copy=True)
        dense = dense.astype(np.float64, copy=False)
        dense[:, self.numeric_positions_] = self.raw_numeric(frame)
        return dense


def view_diagnostics(X_shared_fit, X_view_fit, feature_names: Sequence[str]) -> dict:
    """How much the shared transform compresses each numeric column's upper tail.

    Tail stretch = (max - p99) / (p99 - p50), computed on the fit rows in each
    view. A ratio shared/untransformed far below 1 means the transform pulls the
    extremes toward the bulk, which is what hurts the forest. Reported per run
    so a real-data run can confirm or overturn the default.
    """
    shared, view = _dense_float(X_shared_fit), _dense_float(X_view_fit)
    rows = [(str(name), _tail_stretch(shared[:, j]), _tail_stretch(view[:, j]))
            for j, name in enumerate(feature_names) if str(name).startswith(NUMERIC_PREFIX)]
    ratios = [s / v for _, s, v in rows if np.isfinite(s) and np.isfinite(v) and v > 0]
    return {
        "columns": [{"feature": n, "tail_stretch_shared": s, "tail_stretch_untransformed": v} for n, s, v in rows],
        "median_compression_ratio": float(np.median(ratios)) if ratios else float("nan"),
        "n_numeric": len(rows),
    }


def _dense_float(X) -> np.ndarray:
    return X.toarray() if sp.issparse(X) else np.asarray(X, dtype=float)


def _tail_stretch(values: np.ndarray) -> float:
    p50, p99, top = np.percentile(values, [50, 99, 100])
    spread = p99 - p50
    return float((top - p99) / spread) if spread > 0 else float("nan")
