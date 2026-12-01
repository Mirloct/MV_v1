"""Minimum detectable differences: is this run able to see the margin we act on?

A "keep" verdict from a comparison that could not have detected the practical
margin is not evidence for keeping; it is absence of evidence. Every per-run
re-check therefore prints the smallest difference it had an 80% chance to
detect (the minimum detectable difference, MDD) and says ``underpowered`` when
the practical margin (0.02 macro recall / recall) is below it.

This is a design (sensitivity) calculation, not "observed power": it uses the
run's sample size and the observed spread, never the observed effect, so it
does not inherit the circularity of post-hoc power (Hoenig & Heisey 2001,
*The abuse of power*, Am. Stat. 55). Holm's first step tests at alpha/m, so
the MDD for a family of m comparisons is computed at alpha/m (conservative).
"""
from __future__ import annotations

import numpy as np
from scipy import stats

__all__ = ["mdd_paired_mean", "mdd_two_proportions", "power_verdict", "PRACTICAL_MARGIN"]

PRACTICAL_MARGIN = 0.02


def mdd_paired_mean(sd_diff: float, n: int, alpha: float = 0.05, power: float = 0.8, m: int = 1) -> float:
    """Smallest mean paired difference a two-sided paired t test detects with ``power``.

    ``(t_{1-a/2, n-1} + t_{power, n-1}) * sd / sqrt(n)`` with ``a = alpha / m``.
    """
    if n < 2 or not np.isfinite(sd_diff) or sd_diff < 0 or m < 1:
        return float("nan")
    df = n - 1
    return float((stats.t.ppf(1 - alpha / (2 * m), df) + stats.t.ppf(power, df)) * sd_diff / np.sqrt(n))


def mdd_two_proportions(p: float, n: int, alpha: float = 0.05, power: float = 0.8, m: int = 1) -> float:
    """Smallest recall difference detectable between two arms scored on ``n`` positives.

    Conservative: treats the arms as independent samples, each with variance
    ``p(1-p)/n``. Paired arms on the same positives can only do better.
    """
    if n < 1 or not 0 <= p <= 1 or m < 1:
        return float("nan")
    p = min(max(p, 1.0 / (2 * n)), 1 - 1.0 / (2 * n))   # keep the variance away from 0
    z = stats.norm.ppf(1 - alpha / (2 * m)) + stats.norm.ppf(power)
    return float(z * np.sqrt(2 * p * (1 - p) / n))


def power_verdict(mdd: float, margin: float = PRACTICAL_MARGIN, n: int | None = None) -> dict:
    """``underpowered`` when the margin we would act on is below what the run can detect."""
    status = "unknown" if not np.isfinite(mdd) else ("underpowered" if mdd > margin else "adequate")
    out = {"mdd_at_80_power": None if not np.isfinite(mdd) else round(float(mdd), 4),
           "practical_margin": margin, "status": status}
    if n is not None:
        out["n"] = int(n)
    if status == "underpowered":
        out["note"] = (f"With this n, only differences of about {mdd:.3f} or more are detectable at 80% power; "
                       f"a real gain of {margin} could go unseen, so 'keep' here means 'not enough evidence'.")
    return out
