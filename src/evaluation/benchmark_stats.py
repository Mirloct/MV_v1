"""Statistics for comparing detector arms across seeds (benchmarks only).

Why this module exists
----------------------
The score-fusion benchmark picked a default out of eleven arms by the mean over
ten seeds and reported "8/10 wins" with no interval. That is three problems at
once (statistical audit 2026-11-30, STAT-001):

* **No uncertainty.** Ten paired differences need a confidence interval, not a
  mean. Per-type recalls are computed on 10-30 entities per seed; their seed-
  to-seed spread is as large as the gaps the docs interpreted.
* **Multiplicity.** Comparing k arms with the reference is a family of k tests.
  Holm (1979) controls the family-wise error without assuming independence.
* **Selection on the reporting seeds.** The arm with the best mean over the
  same seeds is biased upward (winner's curse). A default must be confirmed on
  seeds that played no part in choosing it (``--seed-start`` in the benchmark).

Also here: the chance level of the queue metrics, so every number can be read
against what a random queue would get (Campos et al. 2016, *On the evaluation
of unsupervised outlier detection*, DMKD 30: report metrics against their
expected value under random ranking).

Nothing in the pipeline imports this; benchmarks and tests do.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Mapping, Sequence

import numpy as np
from scipy import stats

__all__ = ["PairedComparison", "paired_comparison", "holm_adjust", "compare_family",
           "chance_recall", "exceedance_false_alarm_rate", "exceedance_alarm_cut"]


@dataclass(frozen=True)
class PairedComparison:
    """Paired difference ``arm - reference`` over seeds."""

    n: int
    mean_diff: float
    ci_low: float
    ci_high: float
    wins: int
    ties: int
    losses: int
    p_sign: float
    p_wilcoxon: float
    p_holm: float = float("nan")

    @property
    def ci_excludes_zero(self) -> bool:
        return self.ci_low > 0 or self.ci_high < 0

    def as_dict(self) -> dict:
        return {**asdict(self), "ci_excludes_zero": self.ci_excludes_zero}


def paired_comparison(arm: Sequence[float], reference: Sequence[float], confidence: float = 0.95) -> PairedComparison:
    """t interval on the paired differences plus exact sign and Wilcoxon tests.

    Ties (difference exactly 0) are counted separately and dropped from the sign
    test, as in the standard sign test; they are not counted as losses.
    """
    a, r = np.asarray(arm, dtype=float), np.asarray(reference, dtype=float)
    if a.shape != r.shape or a.ndim != 1:
        raise ValueError(f"paired arrays must be 1-D and the same length, got {a.shape} and {r.shape}")
    keep = np.isfinite(a) & np.isfinite(r)
    d = a[keep] - r[keep]
    n = int(d.size)
    if n < 2:
        raise ValueError(f"need at least 2 finite paired seeds, got {n}")
    wins, losses = int(np.sum(d > 0)), int(np.sum(d < 0))
    mean, se = float(d.mean()), float(d.std(ddof=1) / np.sqrt(n))
    half = float(stats.t.ppf(0.5 + confidence / 2, n - 1) * se)
    p_sign = float(stats.binomtest(wins, wins + losses, 0.5).pvalue) if wins + losses else 1.0
    p_wil = _wilcoxon_p(d)
    return PairedComparison(n, mean, mean - half, mean + half, wins, n - wins - losses, losses, p_sign, p_wil)


def _wilcoxon_p(d: np.ndarray) -> float:
    nonzero = d[d != 0]
    if nonzero.size == 0:
        return 1.0
    return float(stats.wilcoxon(nonzero).pvalue)


def holm_adjust(pvalues: Sequence[float]) -> np.ndarray:
    """Holm step-down adjusted p-values (monotone, capped at 1). NaN stays NaN."""
    p = np.asarray(pvalues, dtype=float)
    out = np.full_like(p, np.nan)
    idx = np.flatnonzero(np.isfinite(p))
    m = idx.size
    running = 0.0
    for rank, i in enumerate(idx[np.argsort(p[idx], kind="stable")]):
        running = max(running, min(1.0, (m - rank) * p[i]))
        out[i] = running
    return out


def compare_family(per_seed: Mapping[str, Sequence[float]], reference: str, confidence: float = 0.95) -> dict:
    """Every arm against ``reference``; Wilcoxon p-values Holm-adjusted over the family."""
    if reference not in per_seed:
        raise KeyError(f"reference arm {reference!r} not in {sorted(per_seed)}")
    arms = [a for a in per_seed if a != reference]
    results = {a: paired_comparison(per_seed[a], per_seed[reference], confidence) for a in arms}
    adjusted = holm_adjust([results[a].p_wilcoxon for a in arms])
    return {a: PairedComparison(**{**asdict(results[a]), "p_holm": float(p)}) for a, p in zip(arms, adjusted)}


def chance_recall(queue_size: int, n_entities: int) -> float:
    """Expected entity recall of a queue of ``queue_size`` drawn uniformly at random.

    Each anomalous entity is in a random queue with probability k/N, so the
    expected recall of every anomaly type is k/N whatever its size.
    """
    if n_entities <= 0 or not 0 <= queue_size <= n_entities:
        raise ValueError(f"need 0 <= queue_size <= n_entities and n_entities > 0, got {queue_size}, {n_entities}")
    return queue_size / n_entities


def exceedance_false_alarm_rate(n_rows: int, level: float = 0.95, alarm_share: float = 0.15,
                                design_effect: float = 1.0) -> float:
    """P(share of rows above the reference ``level`` quantile > ``alarm_share``) with no drift.

    Without drift each row exceeds the quantile with probability ``1 - level``.
    Rows of the same entity are correlated; ``design_effect`` (>= 1) shrinks the
    effective sample size to ``n_rows / design_effect`` (Kish 1965).
    """
    if n_rows <= 0 or design_effect < 1:
        raise ValueError("n_rows must be > 0 and design_effect >= 1")
    n_eff = max(1, int(np.floor(n_rows / design_effect)))
    return float(stats.binom.sf(np.floor(alarm_share * n_eff), n_eff, 1 - level))


def exceedance_alarm_cut(n_rows: int, level: float = 0.95, false_alarm: float = 0.001,
                         design_effect: float = 1.0) -> float:
    """Smallest exceedance share whose no-drift probability is below ``false_alarm``."""
    if n_rows <= 0 or design_effect < 1 or not 0 < false_alarm < 1:
        raise ValueError("n_rows > 0, design_effect >= 1 and 0 < false_alarm < 1 are required")
    n_eff = max(1, int(np.floor(n_rows / design_effect)))
    return float((stats.binom.isf(false_alarm, n_eff, 1 - level) + 1) / n_eff)
