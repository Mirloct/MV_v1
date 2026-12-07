"""Own-history detector: how far each row is from its entity's own past.

Data sources / inputs: the run's panel (entity, period and numeric columns);
the only fitted statistic is a per-column scale floor taken from the fit rows.
Created: 2026-12-07
Last modified: 2026-12-07
Changelog: 2026-12-07 — first version (ledger 11.10: optional third fused
           score, off by default; docs/panel_features.md, "Own-history detector").

Why a separate detector
-----------------------
PR #18 measured that the forest dilutes within-entity evidence: the same
``own_z`` columns that rank planted local anomalies at AUC 0.93 on their own
are at chance once the forest receives them among ~70 columns. Scored on their
own (``own_z_max``) they took local recall from 0.061 to 0.313 on the
pre-registered seeds 501-520. This module makes that score a first-class
detector, so it can join the shipped fusion as a third member.

Score
-----
For each configured numeric column, on a chosen scale:

* ``scale="raw"``: the value itself;
* ``scale="log"``: ``sign(x) * log1p(|x|)``. Money is multiplicative, so a
  balance that fell to a third of its usual level is as surprising as one that
  tripled. On the raw scale only upward moves look large next to the MAD
  (dev seeds 901-905: local entity AUC 0.73 raw vs 0.94 log).

then, with ``context="period"``, minus the median of that period's
cross-section (periods with fewer than ``MIN_CELL`` values give no score).
That removes common shocks such as a December spike, which every entity has
and which would otherwise look like an own-history anomaly.

The per-column z is the causal robust z of ``src/preprocessing/pipeline.py``
(``_expanding_robust_z``): ``(v - median(prior)) / max(1.4826 MAD(prior), floor)``
over strictly-prior periods, only from ``min_history`` (3) prior values; the
floor is ``floor_fraction`` x the column's robust scale on the fit rows. The
row score is the largest ``|z|`` over columns (anomalies of a single column are
not averaged away). Rows with too little history score 0 (neutral).

Limits (stated, not hidden): a row is compared with its own entity only, so an
entity that is anomalous from its first period on is invisible here (the forest
covers that). Multivariate anomalies whose columns each stay in their own
range are invisible too. With ``scale="log"`` an upward spike scores lower
than on the raw scale; the planted-anomaly check on the real data decides.
"""
from __future__ import annotations

import warnings
from collections.abc import Sequence
from typing import Optional

import numpy as np
import pandas as pd

__all__ = ["CONTEXTS", "MIN_CELL", "OwnHistoryDetector", "SCALES"]

SCALES = ("raw", "log")
CONTEXTS = ("none", "period")
MIN_CELL = 20          # a period median from fewer values is noise (same rule as ctx_z)
_MAD_TO_SD = 1.4826


class OwnHistoryDetector:
    """Largest robust deviation of a row from its entity's strictly-prior history."""

    def __init__(self, entity_col: str, time_col: str, columns: Optional[Sequence[str]] = None,
                 scale: str = "log", context: str = "period", min_history: int = 3,
                 floor_fraction: float = 0.01):
        if scale not in SCALES:
            raise ValueError(f"scale={scale!r}; valid: {list(SCALES)}")
        if context not in CONTEXTS:
            raise ValueError(f"context={context!r}; valid: {list(CONTEXTS)}")
        if int(min_history) < 2:
            raise ValueError("min_history must be >= 2 (a scale needs two prior values)")
        if not float(floor_fraction) > 0:
            raise ValueError("floor_fraction must be > 0 (a zero floor divides by a zero MAD)")
        self.entity_col, self.time_col = entity_col, time_col
        self.columns, self.scale, self.context = columns, scale, context
        self.min_history, self.floor_fraction = int(min_history), float(floor_fraction)

    # -- fit ---------------------------------------------------------------- #
    def fit(self, df: pd.DataFrame, fit_mask) -> "OwnHistoryDetector":
        """Resolve the columns and fit one scale floor per column on ``fit_mask`` rows."""
        from src.preprocessing.pipeline import _DEFAULT_PANEL_FEATURE_COLS

        for key in (self.entity_col, self.time_col):
            if key not in df.columns:
                raise KeyError(f"own-history detector: key column {key!r} is not in the panel")
        cols = self._resolve_columns(df, list(self.columns) if self.columns else list(_DEFAULT_PANEL_FEATURE_COLS))
        mask = np.asarray(fit_mask, dtype=bool)
        if mask.shape[0] != len(df) or not mask.any():
            raise ValueError("own-history detector: fit_mask must flag at least one panel row")
        values = self._values(df, cols)
        self.columns_ = cols
        self.floor_ = {c: self._floor(values[c][mask]) for c in cols}
        return self

    @staticmethod
    def _resolve_columns(df: pd.DataFrame, wanted: list) -> list:
        """The wanted columns that are numeric (not boolean) in this panel; none is an error."""
        cols = [c for c in wanted if c in df.columns and pd.api.types.is_numeric_dtype(df[c])
                and not pd.api.types.is_bool_dtype(df[c])]
        if not cols:
            raise ValueError(f"own-history detector: none of {wanted} is a numeric panel column; "
                             "set features.panel_columns to the panel's monetary columns")
        return cols

    def _floor(self, v: np.ndarray) -> float:
        v = v[np.isfinite(v)]
        if v.size == 0:
            return 1.0
        scale = _MAD_TO_SD * float(np.median(np.abs(v - np.median(v))))
        if not scale > 0:
            scale = float(np.std(v))
        return self.floor_fraction * scale if scale > 0 else 1.0

    # -- transform ---------------------------------------------------------- #
    def _values(self, df: pd.DataFrame, cols: Sequence[str]) -> dict:
        """Per column: the value on the chosen scale, centred on its period when asked."""
        period = pd.to_datetime(df[self.time_col], errors="coerce").to_numpy()
        out = {}
        for c in cols:
            v = pd.to_numeric(df[c], errors="coerce").to_numpy(dtype="float64")
            if self.scale == "log":
                v = np.sign(v) * np.log1p(np.abs(v))
            if self.context == "period":
                s = pd.Series(v)
                grp = s.groupby(period)
                med, n = grp.transform("median").to_numpy(), grp.transform("count").to_numpy()
                v = np.where(n >= MIN_CELL, v - med, np.nan)
            out[c] = v
        return out

    def column_z(self, df: pd.DataFrame) -> pd.DataFrame:
        """Signed causal robust z per column (0 where history or the period cell is too thin)."""
        from src.preprocessing.pipeline import _expanding_robust_z

        if not hasattr(self, "columns_"):
            raise RuntimeError("OwnHistoryDetector is not fitted")
        frame = df.reset_index(drop=True)
        order = pd.DataFrame({"g": frame[self.entity_col].astype(str).to_numpy(),
                              "t": pd.to_datetime(frame[self.time_col], errors="coerce").to_numpy()})
        group = order.groupby("g", sort=False).ngroup().to_numpy()
        rank = order.groupby("g", sort=False)["t"].rank(method="first").to_numpy()
        rank = np.nan_to_num(rank, nan=0.0).astype(int) - 1
        rank = np.maximum(rank, 0)
        values = self._values(frame, self.columns_)
        out = {}
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            for c in self.columns_:
                z = _expanding_robust_z(values[c], rank, group, self.min_history, self.floor_[c])
                out[c] = np.nan_to_num(z, nan=0.0, posinf=0.0, neginf=0.0)
        return pd.DataFrame(out)

    def score_samples(self, df: pd.DataFrame) -> np.ndarray:
        """Higher = further from the entity's own history (largest |z| over columns)."""
        return np.abs(self.column_z(df).to_numpy()).max(axis=1)

    def explain(self, df: pd.DataFrame, rows, top: int = 3) -> list:
        """Top-``top`` columns by |z| for each row in ``rows``, as analyst-readable text."""
        z = self.column_z(df)
        idx = np.flatnonzero(np.asarray(rows, dtype=bool)) if np.asarray(rows).dtype == bool \
            else np.asarray(rows, dtype=int)
        texts = []
        for r in idx:
            row = z.iloc[int(r)]
            best = row.abs().sort_values(ascending=False, kind="stable").head(top)
            parts = [f"{c}: z={row[c]:+.1f} vs own history" for c in best.index if best[c] > 0]
            texts.append("; ".join(parts) or "no own-history evidence (short history)")
        return texts

    def params(self) -> dict:
        return {"scale": self.scale, "context": self.context, "min_history": self.min_history,
                "floor_fraction": self.floor_fraction, "columns": list(getattr(self, "columns_", []))}
