"""Score-level fusion of the Isolation Forest and the VAE.

Why score fusion and not feature stacking
-----------------------------------------
Stacking appends the forest's score to the VAE's input. The VAE's anomaly
score is a reconstruction error summed over every column, so a row the forest
finds extremely isolated contributes one unusual value out of ~130: the
forest's *ranking* does not survive (measured: PR-AUC -12%, top-50 overlap with
the forest unchanged; ``docs/leakage_free_pipeline.md``, appendix).
Score-level combination keeps each detector's ranking intact and combines the
rankings (Aggarwal & Sathe 2017, *Outlier Ensembles*, ch. 5; Zimek, Campello &
Sander 2014, SIGKDD Explorations; Kriegel, Kröger, Schubert & Zimek 2011,
*Interpreting and unifying outlier scores*).

Common scale
------------
Raw scores are not comparable (path length vs reconstruction error, different
tails). Each model's score is mapped to its **empirical CDF on the validation
rows** -- a tail probability ``p`` in (0, 1) that answers "what share of
validation rows score below this one". Validation is the block the thresholds
are already calibrated on; no label, test or OOT row enters the scale. Scores
beyond the validation range get an exponential tail so ``p`` stays strictly
inside (0, 1) and strictly monotone (no ties among the most extreme rows,
which are exactly the ones the queue is made of).

Rules (chosen by ``tools/score_fusion_benchmark.py``; see docs/score_fusion.md).
All work on the surprisal ``z = -log(1 - p)`` and return a surprisal, so the
most extreme rows never tie through float saturation of ``p``:
* ``mean``   -- ``-log(mean(1 - p))``: same order as ``(p_if + p_vae) / 2``;
  consensus, a row needs both models.
* ``max``    -- ``max(z)``: same order as ``max(p_if, p_vae)``; union, either
  model alone can queue a row.
* ``fisher`` -- ``z_if + z_vae = -log(1 - p_if) - log(1 - p_vae)``: Fisher's
  combination of tail probabilities; a very extreme score from one model counts
  more than in the mean, while agreement still adds up.

Optional third member (ledger 11.10)
------------------------------------
With ``fusion.own_history: true`` the run also fuses ``own_history``
(``src/models/own_history.py``): each row's largest robust deviation from its
entity's own past. Every rule here takes any number of members; the
calibration, the driver and the per-run re-checks name it like the other two.
Off by default until the planted-anomaly check on the real panel supports it.

Reserved own-history lane (ledger 13.4)
---------------------------------------
``own_history_lane`` is a queue policy, not a detector: the fused score fills
``k - q`` places of the P95 entity queue and the own-history detector's best
entities that are not already queued fill the other ``q = round(share * k)``.
Round 2 (docs/panel_features.md, F5, seeds 701-720) measured it at
``share=0.25``: local recall 0.05 -> 0.17, collective 0.95 -> 0.88. Off by
default (``fusion.own_history_lane_share: 0``); every run's planted-anomaly
re-check reports the queue with and without it (decision
``own_history_lane``).
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Mapping, Sequence

import numpy as np
import pandas as pd

__all__ = ["FUSION_RULES", "FusionError", "FusedScorer", "LANE_MAX_SHARE", "ScoreCalibrator", "fuse_detectors",
           "fuse_scores", "fuse_surprisals", "own_history_lane", "round_robin_order", "tail_exceedance"]

FUSION_RULES = ("mean", "max", "fisher", "cauchy")
_MIN_REFERENCE = 50
#: Largest reservable share of the queue: beyond half, the lane would be the queue.
LANE_MAX_SHARE = 0.5


class FusionError(ValueError):
    """Fusion inputs are unusable (message names the model and the fix)."""


def _tail_scale(ref: np.ndarray, upper: bool) -> float:
    """Spread of the outer 1% of the reference, with fallbacks so it is never 0."""
    q_hi, q_lo = (np.percentile(ref, [100.0, 99.0]) if upper else np.percentile(ref, [1.0, 0.0]))
    for value in (q_hi - q_lo, float(np.subtract(*np.percentile(ref, [75, 25]))), float(np.std(ref))):
        if value > 1e-12:
            return float(value)
    return 1.0


@dataclass
class _Reference:
    sorted_scores: np.ndarray
    upper_scale: float
    lower_scale: float

    def surprisal(self, s: np.ndarray) -> np.ndarray:
        """``-log(1 - p)``: the upper-tail probability on a log scale.

        Computed directly, never as ``-log(1 - cdf)``: above the reference
        maximum ``1 - p`` underflows to 0 in float64 once a score is ~37 tail
        scales out, so every extreme row would tie at ``p = 1.0`` -- and the
        extreme rows are the top of the queue. Here the upper tail is exactly
        ``(s - max) / scale + log(n + 1)``: unbounded and strictly increasing.
        """
        ref, n = self.sorted_scores, len(self.sorted_scores)
        below = np.searchsorted(ref, s, side="left")
        at_or_below = np.searchsorted(ref, s, side="right")
        p = (below + 0.5 * (at_or_below - below) + 0.5) / (n + 1.0)   # mid-rank, in (0, 1)
        z = -np.log1p(-p)
        hi, lo = s > ref[-1], s < ref[0]
        z[hi] = (s[hi] - ref[-1]) / self.upper_scale + np.log(n + 1.0)
        z[lo] = -np.log1p(-np.exp(-(ref[0] - s[lo]) / self.lower_scale) / (n + 1.0))
        return z

    def cdf(self, s: np.ndarray) -> np.ndarray:
        """Calibrated probability ``p`` in (0, 1]; saturates to 1.0 far out -- rank with ``surprisal``."""
        return -np.expm1(-self.surprisal(s))


@dataclass
class ScoreCalibrator:
    """Per-model empirical CDF fitted on reference (validation) scores."""

    references: dict = field(default_factory=dict)

    @classmethod
    def fit(cls, reference_scores: Mapping[str, Sequence[float]]) -> "ScoreCalibrator":
        refs = {}
        for name, raw in reference_scores.items():
            arr = np.asarray(raw, dtype=float)
            arr = arr[np.isfinite(arr)]
            if arr.size < _MIN_REFERENCE:
                raise FusionError(f"[{name}] only {arr.size} finite reference scores; need >= {_MIN_REFERENCE} "
                                  "validation rows to build a calibrated scale")
            refs[name] = _Reference(np.sort(arr), _tail_scale(arr, True), _tail_scale(arr, False))
        if len(refs) < 2:
            raise FusionError(f"fusion needs two models, got {sorted(refs)}")
        return cls(refs)

    def transform(self, scores: Mapping[str, Sequence[float]]) -> dict:
        """Calibrated probabilities ``p`` per model (for reading; may saturate at 1.0)."""
        return {name: -np.expm1(-z) for name, z in self.transform_surprisal(scores).items()}

    def transform_surprisal(self, scores: Mapping[str, Sequence[float]]) -> dict:
        """Per model ``-log(1 - p)``: same order as ``p`` without float saturation."""
        out = {}
        for name, raw in scores.items():
            if name not in self.references:
                raise FusionError(f"no calibration for model {name!r}; calibrated: {sorted(self.references)}")
            arr = np.asarray(raw, dtype=float)
            if not np.isfinite(arr).all():
                raise FusionError(f"[{name}] {int((~np.isfinite(arr)).sum())} non-finite scores; fusion would "
                                  "silently rank them -- fix the detector output first")
            out[name] = self.references[name].surprisal(arr)
        return out

    def summary(self) -> dict:
        return {n: {"n_reference": int(r.sorted_scores.size), "reference_min": float(r.sorted_scores[0]),
                    "reference_max": float(r.sorted_scores[-1]), "upper_tail_scale": r.upper_scale}
                for n, r in self.references.items()}

    def to_json(self) -> str:
        return json.dumps(self.summary(), indent=2)


def fuse_surprisals(surprisals: Mapping[str, np.ndarray], rule: str) -> np.ndarray:
    """Combine per-model ``z = -log(1 - p)`` with ``rule``; higher = more anomalous.

    Output is on the surprisal scale (natural log units):
    * ``mean``   -- ``-log(mean(1 - p))``: orders rows exactly as ``mean(p)``
      does, computed with log-sum-exp so extreme rows never tie;
    * ``max``    -- ``max(z)``: orders rows exactly as ``max(p)``;
    * ``fisher`` -- ``sum(z) = -sum(log(1 - p))``;
    * ``cauchy`` -- Cauchy combination test; the only rule here whose output
      tail stays calibrated when the detectors are correlated.

    Only ``cauchy`` keeps "4.6 = a 1% tail" under dependence. Measured on
    uniform tail p-values (400k rows, correlation 0 / 0.5 / 0.9), the share
    above 4.6 is mean 0.02% / 0.2% / 0.7%, max 2.0% / 1.9% / 1.4%, and fisher
    5.6% / 8.0% / 9.6%. For those rules the scale is for ranking; the alert
    threshold gets its meaning from the validation calibration downstream.
    """
    if rule not in FUSION_RULES:
        raise FusionError(f"unknown fusion rule {rule!r}; choose from {FUSION_RULES}")
    Z = np.vstack([np.asarray(v, dtype=float) for v in surprisals.values()])
    if Z.shape[0] < 2:
        raise FusionError("fusion needs at least two models")
    if not np.isfinite(Z).all():
        raise FusionError("non-finite surprisal: a calibrated probability reached exactly 1; "
                          "pass surprisals from ScoreCalibrator.transform_surprisal")
    if rule == "mean":
        m = Z.min(axis=0)                                   # log-sum-exp of -z, stabilised
        return m - np.log(np.exp(-(Z - m)).mean(axis=0))
    if rule == "max":
        return Z.max(axis=0)
    if rule == "cauchy":
        return _cauchy_surprisal(Z)
    return Z.sum(axis=0)


_CAUCHY_LOG_SWITCH = 30.0      # above this surprisal, cot(pi*q) = 1/(pi*q) to < 1e-25 relative error


def _cauchy_surprisal(Z: np.ndarray) -> np.ndarray:
    """Cauchy combination (Liu & Xie 2020, JASA) of tail p-values ``q = exp(-z)``.

    ``T = mean(cot(pi*q))``, combined ``q = 1/2 - arctan(T)/pi``. Its tail is
    calibrated under arbitrary dependence between the detectors, so the result
    is a real surprisal (4.6 ~ a 1% tail) whether IF and VAE agree or not.
    Computed in log space when any ``z`` is large, so rows far beyond the
    reference keep their order (``1/(pi*q)`` would overflow at z ~ 709)."""
    k = Z.shape[0]
    out = np.empty(Z.shape[1])
    big = Z.max(axis=0) > _CAUCHY_LOG_SWITCH
    if big.any():
        # T ~ sum(exp(z))/(k*pi); the other terms are O(1) next to exp(30)
        zb = Z[:, big]
        m = zb.max(axis=0)
        log_t = m + np.log(np.exp(zb - m).sum(axis=0)) - np.log(k * np.pi)
        out[big] = np.log(np.pi) + log_t                      # q ~ 1/(pi*T)
    if (~big).any():
        q = np.exp(-Z[:, ~big])
        t = (1.0 / np.tan(np.pi * q)).mean(axis=0)
        large = t > 1e8
        z_small = np.empty(t.shape)
        z_small[large] = np.log(np.pi * t[large])
        z_small[~large] = -np.log(0.5 - np.arctan(t[~large]) / np.pi)
        out[~big] = z_small
    return out


def fuse_scores(probabilities: Mapping[str, np.ndarray], rule: str) -> np.ndarray:
    """``fuse_surprisals`` on probabilities ``p`` (``p`` must be < 1; prefer surprisals)."""
    return fuse_surprisals({n: -np.log1p(-np.clip(np.asarray(v, dtype=float), 0.0, 1.0 - 1e-16))
                            for n, v in probabilities.items()}, rule)


def tail_exceedance(surprisals: Mapping[str, np.ndarray], mask: np.ndarray, level: float = 0.95) -> dict:
    """Share of ``mask`` rows above each model's own validation ``level`` quantile.

    Without drift it is about ``1 - level`` (5%). A model far above that is
    calling most of the block extreme -- its calibrated tail has saturated, the
    mean rule then ranks by the OTHER model, and "driver" attributions name the
    saturated one. That is drift (new category, scale shift), not signal.
    """
    rows = np.asarray(mask, dtype=bool)
    cut = -np.log1p(-level)
    return {n: (float(np.mean(np.asarray(z)[rows] > cut)) if rows.any() else float("nan"))
            for n, z in surprisals.items()}


def round_robin_order(*queues: Sequence) -> list:
    """Interleave ranked queues (first of each, then second of each, ...), dropping repeats."""
    seen, out = set(), []
    for tier in range(max((len(q) for q in queues), default=0)):
        for q in queues:
            if tier < len(q) and q[tier] not in seen:
                seen.add(q[tier])
                out.append(q[tier])
    return out


@dataclass
class FusedScorer:
    """The fused 'model' the pipeline ships: both detectors, their calibration, the rule.

    Holds references (not copies) so per-row explanations can ask the detector
    that drove each row (``driver``: the model with the larger tail probability).
    """

    rule: str
    calibrator: ScoreCalibrator
    probabilities: dict
    surprisals: dict
    detectors: dict
    matrices: dict
    feature_names: dict
    layout: None = None   # read by main._metric_matrix; the fused view is numeric

    def driver(self) -> np.ndarray:
        """Per row, the name of the model whose calibrated tail probability is larger."""
        names = list(self.surprisals)
        P = np.vstack([self.surprisals[n] for n in names])
        return np.asarray(names, dtype=object)[np.argmax(P, axis=0)]

    def params(self) -> dict:
        return {"rule": self.rule, "calibration": "empirical CDF on validation rows",
                "score_unit": "surprisal -log(tail probability), natural log",
                "references": self.calibrator.summary()}


def fuse_detectors(rule: str, scores: Mapping[str, np.ndarray], reference_mask: np.ndarray,
                   detectors: Mapping, matrices: Mapping, feature_names: Mapping) -> tuple:
    """Calibrate each model on ``reference_mask`` rows, fuse with ``rule``; returns ``(fused, FusedScorer)``."""
    mask = np.asarray(reference_mask, dtype=bool)
    if not mask.any():
        raise FusionError("empty reference (validation) block: cannot calibrate the fused scale")
    cal = ScoreCalibrator.fit({n: np.asarray(s, dtype=float)[mask] for n, s in scores.items()})
    z = cal.transform_surprisal(scores)
    fused = fuse_surprisals(z, rule)
    probs = {n: -np.expm1(-v) for n, v in z.items()}
    return fused, FusedScorer(rule, cal, probs, z, dict(detectors), dict(matrices), dict(feature_names))


def _best_row_per_entity(rows: np.ndarray, entities: np.ndarray, score: np.ndarray) -> pd.DataFrame:
    """Each entity's highest-scoring row (ties: lowest row index), entities ordered by that score."""
    f = pd.DataFrame({"row": rows, "entity": entities[rows], "score": score[rows]})
    f = f.sort_values(["score", "row"], ascending=[False, True], kind="stable")
    return f.drop_duplicates("entity").reset_index(drop=True)


def own_history_lane(primary, lane, entities, rows, share: float, queue_pct: float = 95.0) -> tuple:
    """Reserve ``share`` of the P``queue_pct`` entity queue for the ``lane`` detector (ledger 13.4).

    The queue holds ``k = ceil(n_entities * (100 - queue_pct) / 100)`` entities
    of ``rows``, one per entity (its highest-scoring row), as the OOT export
    and the planted re-check build it. The first ``k - q`` places go to the
    best entities by ``primary``; the ``q = round(share * k)`` reserved places
    go to the best entities by ``lane`` that are not already among them and
    have lane evidence (score > 0; the own-history detector scores 0 when it
    abstains). Each picked entity's highest-``lane`` row gets a score between
    the last place the primary earned and the best entity left out, in lane
    order. The reserved places therefore come last in the queue, and any
    queue cut on the returned score holds exactly these entities. Other rows keep their
    primary score (and its unit), so bands, drivers and explanations still
    read the fused score. With fewer than ``q`` lane candidates, the unused
    places stay with ``primary``.

    Returns ``(scores, picked_rows)``. ``share == 0`` returns ``primary`` unchanged.
    """
    primary = np.asarray(primary, dtype=float)
    lane = np.asarray(lane, dtype=float)
    entities = np.asarray(entities)
    if not 0.0 <= float(share) <= LANE_MAX_SHARE:
        raise FusionError(f"own_history_lane share={share!r}: expected 0 <= share <= {LANE_MAX_SHARE}")
    if not (primary.shape == lane.shape == entities.shape):
        raise FusionError(f"own_history_lane: primary {primary.shape}, lane {lane.shape} and entities "
                          f"{entities.shape} must have the same length")
    idx = np.flatnonzero(np.asarray(rows, dtype=bool)) if np.asarray(rows).dtype == bool \
        else np.asarray(rows, dtype=int)
    out = primary.copy()
    if share == 0 or idx.size == 0:
        return out, np.zeros(0, dtype=int)
    if not np.all(np.isfinite(primary[idx])):
        raise FusionError("own_history_lane: the primary score has non-finite values in the queue rows")
    best = _best_row_per_entity(idx, entities, primary)
    k = int(np.ceil(len(best) * (100.0 - float(queue_pct)) / 100.0))
    q = int(round(float(share) * k))
    taken = set(best["entity"].iloc[:k - q])
    cand = _best_row_per_entity(idx, entities, np.nan_to_num(lane, nan=0.0, posinf=0.0, neginf=0.0))
    cand = cand.loc[~cand["entity"].isin(taken) & (cand["score"] > 0)].iloc[:q]
    picked = cand["row"].to_numpy(dtype=int)
    out[picked] = _reserved_values(best["score"].to_numpy(dtype=float), k - q, len(picked))
    return out, picked


def _reserved_values(ranked: np.ndarray, n_first: int, n_picked: int) -> np.ndarray:
    """Scores strictly between the last primary place (``ranked[n_first - 1]``) and the best
    entity left out (``ranked[n_first]``), descending: the reserved places sit at the end of the
    queue, after every place the primary earned, and above every entity left out."""
    if n_picked == 0:
        return np.zeros(0)
    top = float(ranked[0])
    hi = float(ranked[n_first - 1]) if n_first > 0 else top + max(abs(top), 1.0)
    lo = float(ranked[n_first]) if n_first < len(ranked) else hi - max(abs(hi), 1.0)
    if not hi > lo:   # a tie at the boundary: no room between them, so go above the top instead
        lo, hi = top, top + max(abs(top), 1.0) * 1e-6 * (n_picked + 1)
    return lo + (hi - lo) * np.arange(n_picked, 0, -1) / (n_picked + 1)
