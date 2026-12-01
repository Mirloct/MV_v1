"""Static decision figures written beside each per-run JSON (PNG, matplotlib Agg).

Each figure answers one question a reviewer of a default or a queue asks:

* ``recall_capacity_curve``: how much of the planted (or labelled) anomaly mass
  does each arm put in the queue at each capacity, with a bootstrap 95% band
  over plantings? The P95 queue is one point on this curve.
* ``forest_plot``: paired differences against the current default with 95% CIs
  and Holm-adjusted p-values, the dashed lines at +-practical margin.
* ``conformal_qq``: OOT conformal p-values (upper tail, ``exp(-surprisal)``)
  against Uniform(0,1) on log-log axes, with a 95% simultaneous DKW band.
  Points below the band mean OOT has more extreme rows than validation (drift
  or anomalies); above it, fewer (a detector gone blind). Rows of the same
  entity are correlated, so the band is optimistic: read it as a guide.
* ``alert_rate_by_month``: realised share of rows above the calibrated
  threshold per month, with Wilson 95% intervals, against the target rate
  (review item R-08).

Every function returns the written path, or ``None`` with nothing written when
the input cannot support the figure (never an empty or misleading plot).
"""
from __future__ import annotations

import os
from typing import Mapping, Optional, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from src.evaluation.exceedance_alarm import wilson_interval  # noqa: E402

__all__ = ["recall_capacity_curve", "forest_plot", "conformal_qq", "alert_rate_by_month", "bootstrap_band",
           "monthly_alert_rates"]

_COLORS = ("#2f6db5", "#d1495b", "#3c9d5d", "#e09f3e", "#6c5b7b", "#4a4a4a")


def _save(fig, path: str) -> str:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path


def bootstrap_band(curves: np.ndarray, n_boot: int = 2000, seed: int = 0) -> tuple:
    """Mean curve and percentile-bootstrap 95% band of the mean over rows (replicates)."""
    c = np.asarray(curves, float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, c.shape[0], size=(n_boot, c.shape[0]))
    means = np.nanmean(c[idx], axis=1)
    return np.nanmean(c, axis=0), np.nanpercentile(means, 2.5, axis=0), np.nanpercentile(means, 97.5, axis=0)


def recall_capacity_curve(capacities: Sequence[float], curves: Mapping[str, np.ndarray], path: str,
                          chance: bool = True, title: str = "Recall at queue capacity") -> Optional[str]:
    """``curves[arm]``: (replicates, len(capacities)) recall values."""
    caps = np.asarray(capacities, float)
    usable = {a: np.asarray(c, float) for a, c in curves.items() if np.asarray(c).ndim == 2 and len(c) >= 2}
    if not usable or caps.size < 2:
        return None
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    for i, (arm, c) in enumerate(usable.items()):
        mean, lo, hi = bootstrap_band(c)
        color = _COLORS[i % len(_COLORS)]
        ax.plot(100 * caps, mean, marker="o", color=color, label=arm)
        ax.fill_between(100 * caps, lo, hi, color=color, alpha=0.18, linewidth=0)
    if chance:
        ax.plot(100 * caps, caps, linestyle=":", color="#777", label="random queue")
    ax.axvline(5, color="#999", linewidth=0.8)
    ax.set(xlabel="Queue capacity (% of entities)", ylabel="Recall", ylim=(0, 1.02), title=title)
    ax.legend(frameon=False, fontsize=8)
    return _save(fig, path)


def forest_plot(comparisons: Mapping[str, Mapping[str, float]], reference: str, path: str,
                margin: float = 0.02, metric: str = "macro recall") -> Optional[str]:
    """One row per arm: paired difference vs ``reference`` with its 95% CI and Holm p."""
    rows = [(a, c) for a, c in comparisons.items() if np.isfinite(c.get("ci_low", np.nan))]
    if not rows:
        return None
    fig, ax = plt.subplots(figsize=(6.4, 0.55 * len(rows) + 1.4))
    for i, (arm, c) in enumerate(rows):
        y = len(rows) - 1 - i
        color = "#3c9d5d" if c["ci_low"] > 0 else "#d1495b" if c["ci_high"] < 0 else "#555"
        ax.plot([c["ci_low"], c["ci_high"]], [y, y], color=color, linewidth=2)
        ax.plot(c["mean_diff"], y, "o", color=color)
        ax.text(1.02, y, f"p_Holm={c.get('p_holm', float('nan')):.3g}", transform=ax.get_yaxis_transform(),
                va="center", fontsize=8)
    ax.axvline(0, color="#333", linewidth=0.8)
    for m in (-margin, margin):
        ax.axvline(m, color="#999", linestyle="--", linewidth=0.8)
    ax.set_yticks(range(len(rows)), [a for a, _ in reversed(rows)])
    ax.set(xlabel=f"Difference in {metric} vs {reference} (95% CI)", title=f"Paired contrasts vs {reference}")
    return _save(fig, path)


def conformal_qq(surprisals: Mapping[str, np.ndarray], mask: np.ndarray, path: str) -> Optional[str]:
    """QQ of OOT conformal p-values (``exp(-z)``) vs Uniform(0,1), log-log, with a DKW band."""
    rows = np.asarray(mask, bool)
    n = int(rows.sum())
    if n < 20:
        return None
    fig, ax = plt.subplots(figsize=(5.2, 5.0))
    expected = (np.arange(1, n + 1) - 0.5) / n
    eps = np.sqrt(np.log(2 / 0.05) / (2 * n))
    ax.fill_between(expected, np.clip(expected - eps, 1e-6, 1), np.clip(expected + eps, 0, 1),
                    color="#ccc", alpha=0.5, label="95% DKW band (independent rows)")
    for i, (name, z) in enumerate(surprisals.items()):
        p = np.sort(np.exp(-np.asarray(z, float)[rows]))
        ax.plot(expected, np.clip(p, 1e-6, 1), color=_COLORS[i % len(_COLORS)], label=name, linewidth=1.4)
    ax.plot([1e-4, 1], [1e-4, 1], color="#333", linewidth=0.8)
    ax.set(xscale="log", yscale="log", xlim=(max(0.5 / n, 1e-4), 1), ylim=(1e-6, 1.05),
           xlabel="Expected p (uniform)", ylabel="Observed OOT conformal p",
           title="Calibration of OOT p-values")
    ax.legend(frameon=False, fontsize=8)
    return _save(fig, path)


def monthly_alert_rates(months: Sequence, flagged: np.ndarray, confidence: float = 0.95) -> list:
    """``[(month, n_rows, rate, ci_low, ci_high)]`` sorted by month; Wilson intervals."""
    m = np.asarray([str(x)[:7] for x in months], dtype=object)
    f = np.asarray(flagged, bool)
    out = []
    for lab in sorted(set(m)):
        sel = m == lab
        rate = float(f[sel].mean())
        lo, hi = wilson_interval(rate, int(sel.sum()), confidence)
        out.append((lab, int(sel.sum()), rate, lo, hi))
    return out


def alert_rate_by_month(months: Sequence, flagged: np.ndarray, target_rate: float, path: str,
                        title: str = "Realised vs target alert rate") -> Optional[str]:
    """Share of rows at or above the threshold per month, Wilson 95% intervals, target line."""
    table = monthly_alert_rates(months, flagged)
    if not table or not np.isfinite(target_rate):
        return None
    labels = [t[0] for t in table]
    rates = [t[2] for t in table]
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    # max(0, .): Wilson bounds can sit a rounding error past the estimate at 0% or 100%.
    ax.errorbar(range(len(labels)), rates, yerr=[[max(0.0, r - t[3]) for r, t in zip(rates, table)],
                                                  [max(0.0, t[4] - r) for r, t in zip(rates, table)]],
                fmt="o", color="#2f6db5", capsize=3, label="realised (95% CI)")
    ax.axhline(target_rate, color="#d1495b", linestyle="--", label=f"target {target_rate:.3%}")
    ax.set_xticks(range(len(labels)), labels, rotation=45, ha="right")
    ax.set(ylabel="Share of rows alerted", title=title)
    ax.legend(frameon=False, fontsize=8)
    return _save(fig, path)


def figure_links_md(links: Sequence) -> str:
    """Markdown list of ``(title, relative_path)`` figure links; empty string when there are none."""
    if not links:
        return ""
    return "\n## Figures\n\n" + "".join(f"- [{t}]({p})\n" for t, p in links)


def append_figure_links(md_path: str, figures) -> None:
    """Append ``(title, path)`` figure links, relative to the Markdown file, to ``md_path`` if it exists."""
    if not figures or not os.path.isfile(md_path):
        return
    base = os.path.dirname(md_path)
    links = [(t, os.path.relpath(p, base).replace(os.sep, "/")) for t, p in figures]
    with open(md_path, "a", encoding="utf-8") as fh:
        fh.write(figure_links_md(links))
