"""Tail-exceedance drift alarm with a stated null and false-alarm rate.

Question it answers: does a detector put a different share of the scored block
above its own validation P95 than the 5% expected with no drift?

The first version (PR #7) warned when the share exceeded a fixed 15%. A
statistician rejects that rule for three reasons (audit STAT-004):

* it has no stated false-alarm rate, and the rate depends on the block size
  (50 rows: fires on chance alone far more often than with 6,000);
* at production sizes it is blind to material drift: 12% of rows above P95 is
  2.4 times the expected alert volume and still passes;
* it is one-sided: a detector whose OOT scores collapse toward the bulk (a
  broken feature, a constant column) puts *fewer* rows in its tail, stops
  contributing to the fused queue, and was never flagged.

Rule here: Wilson score interval for the share, with the effective sample size
reduced by the design effect (rows of the same entity are correlated; Kish
1965). ``high`` when the lower bound exceeds ``tolerance`` times the expected
share, ``low`` when the upper bound is below the expected share divided by
``tolerance``. Tolerance encodes *practical* significance (a 2x change in alert
volume), the interval encodes *statistical* significance, so the alarm does
not fire on trivially small but significant drift at large n.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
from scipy import stats

__all__ = ["ExceedanceVerdict", "exceedance_verdict", "wilson_interval"]


@dataclass(frozen=True)
class ExceedanceVerdict:
    status: str            # "ok" | "high" | "low" | "insufficient"
    share: float
    expected: float
    ci_low: float
    ci_high: float
    n_effective: int

    def as_dict(self) -> dict:
        return asdict(self)


def wilson_interval(share: float, n: int, confidence: float) -> tuple:
    """Two-sided Wilson score interval for a binomial proportion."""
    if n <= 0:
        return 0.0, 1.0
    z = float(stats.norm.ppf(0.5 + confidence / 2))
    denom = 1 + z * z / n
    centre = (share + z * z / (2 * n)) / denom
    half = z * np.sqrt(share * (1 - share) / n + z * z / (4 * n * n)) / denom
    return float(max(0.0, centre - half)), float(min(1.0, centre + half))


def exceedance_verdict(share: float, n_rows: int, level: float = 0.95, design_effect: float = 1.0,
                       tolerance: float = 2.0, confidence: float = 0.998, min_effective: int = 30) -> ExceedanceVerdict:
    """Classify an observed exceedance share; see the module docstring for the rule.

    ``confidence=0.998`` gives about 0.1% false alarms per side under no drift.
    """
    if not 0 < level < 1 or tolerance <= 1 or design_effect < 1:
        raise ValueError("need 0 < level < 1, tolerance > 1 and design_effect >= 1")
    expected = 1 - level
    n_eff = int(np.floor(n_rows / design_effect)) if n_rows > 0 else 0
    if n_eff < min_effective or not np.isfinite(share):
        return ExceedanceVerdict("insufficient", float(share), expected, 0.0, 1.0, n_eff)
    lo, hi = wilson_interval(float(share), n_eff, confidence)
    status = "high" if lo > tolerance * expected else "low" if hi < expected / tolerance else "ok"
    return ExceedanceVerdict(status, float(share), expected, lo, hi, n_eff)
