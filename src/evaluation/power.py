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

from typing import Optional

import numpy as np
from scipy import stats

__all__ = ["mdd_paired_mean", "mdd_two_proportions", "power_verdict", "PRACTICAL_MARGIN",
           "n_two_proportions", "n_paired_proportions", "sample_size_plan", "PLANNING_DISCORDANCE"]

PRACTICAL_MARGIN = 0.02
#: Discordance grid for planning when no labels exist yet: the share of true
#: positives that one arm queues and the other does not. Two fusion rules over
#: the same two detectors mostly agree, so small values are the realistic range.
PLANNING_DISCORDANCE = (0.05, 0.10, 0.20)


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


def _z(alpha: float, power: float, m: int) -> tuple:
    return float(stats.norm.ppf(1 - alpha / (2 * m))), float(stats.norm.ppf(power))


def n_two_proportions(p: float, delta: float = PRACTICAL_MARGIN, alpha: float = 0.05, power: float = 0.8,
                      m: int = 1) -> float:
    """Positives needed so independent arms with recall ``p`` detect a recall gap ``delta``.

    Inverse of :func:`mdd_two_proportions`: ``n = (z_a + z_b)^2 * 2p(1-p) / delta^2``,
    rounded up. Conservative for paired arms (see :func:`n_paired_proportions`).
    """
    if not 0 < p < 1 or not delta > 0 or m < 1:
        return float("nan")
    za, zb = _z(alpha, power, m)
    return float(np.ceil((za + zb) ** 2 * 2 * p * (1 - p) / delta ** 2))


def n_paired_proportions(discordance: float, delta: float = PRACTICAL_MARGIN, alpha: float = 0.05,
                         power: float = 0.8, m: int = 1) -> float:
    """Positives needed for McNemar's test when both arms rank the *same* positives.

    Connor (1987), *Sample size for testing differences in proportions for the
    paired-sample design*, Biometrics 43: ``n = (z_a sqrt(psi) + z_b sqrt(psi - delta^2))^2 / delta^2``
    with ``psi`` the discordance (share of positives caught by exactly one arm).
    ``psi`` must be at least ``delta``: a 0.02 recall gap needs at least 2% discordant positives.
    """
    if not delta > 0 or not delta <= discordance <= 1 or m < 1:
        return float("nan")
    za, zb = _z(alpha, power, m)
    return float(np.ceil((za * np.sqrt(discordance) + zb * np.sqrt(discordance - delta ** 2)) ** 2 / delta ** 2))


def _reviewed(n_pos: float, prevalence: Optional[float]) -> Optional[int]:
    if prevalence is None or not np.isfinite(n_pos) or not 0 < prevalence <= 1:
        return None
    return int(np.ceil(n_pos / prevalence))


def sample_size_plan(*, recall: Optional[float], m: int, n_positives: int = 0, prevalence: Optional[float] = None,
                     discordance: Optional[float] = None, delta: float = PRACTICAL_MARGIN, alpha: float = 0.05,
                     power: float = 0.8) -> dict:
    """How many reviewed positives (and reviewed cases) a run needs to see a ``delta`` recall gain.

    A planning (design) calculation: it never uses an observed effect. Without
    labels ``recall`` is unknown and 0.5 is used (the largest binomial variance,
    so the count is an upper bound for independent arms); the paired count is
    given for a grid of discordances, plus the observed one when labels exist.
    Reviewed cases = positives / prevalence, only when the prevalence among
    reviewed cases is known: the formula needs positives, analysts review cases.
    """
    p = 0.5 if recall is None or not 0 < recall < 1 else float(recall)
    grid = sorted({*PLANNING_DISCORDANCE, *([round(float(discordance), 4)] if discordance is not None
                                           and discordance >= delta else [])})
    paired = [{"discordance": d, "positives_needed": n_paired_proportions(d, delta, alpha, power, max(1, m)),
               "observed": discordance is not None and d == round(float(discordance), 4)} for d in grid]
    for row in paired:
        row["reviewed_cases_needed"] = _reviewed(row["positives_needed"], prevalence)
    indep = n_two_proportions(p, delta, alpha, power, max(1, m))
    return {"delta": delta, "alpha": alpha, "power": power, "m": int(max(1, m)), "alpha_per_test": alpha / max(1, m),
            "recall_assumed": p, "recall_source": "observed" if p == recall else "assumed (max variance)",
            "prevalence": prevalence, "n_positives_now": int(n_positives),
            "independent": {"positives_needed": indep, "reviewed_cases_needed": _reviewed(indep, prevalence)},
            "paired": paired}
