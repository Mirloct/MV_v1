"""Random audit of cases below the queue cut (review item R-07).

Why
---
Reviewed labels come from the alert queue. A model tuned or compared on them
learns to reproduce the past queue: everything below the cut is "unreviewed",
so the misses (false negatives) are invisible and recall cannot be estimated.
This is verification bias (Begg & Greenes 1983; in fraud, Dal Pozzolo et al.
2018, "Credit card fraud detection: a realistic modeling and a novel learning
strategy", IEEE TNNLS). The standard remedy is a *random, logged* audit sample
from below the cut, reviewed like queue cases, with a known inclusion
probability so the population below the cut can be estimated
(Horvitz & Thompson 1952).

Design
------
* ``draw_audit_sample``: simple random sample without replacement of the
  entities strictly below the cut, from a seeded RNG. Each draw is appended to
  a JSONL log (default ``artifacts/audit_samples.jsonl``) with its seed,
  population size and inclusion probability, so anyone can re-draw it and
  verify that the analyst did not choose the cases.
* ``audited_rows``: which labelled panel rows belong to a logged draw. The
  selection comes from the log, never from a column analysts can edit.
* ``audit_summary``: counts, AP on audited rows (ranking quality below the
  cut, reported separately from queue AP), and the Horvitz–Thompson estimate
  of positives below the cut, hence recall at capacity including the misses,
  with a Wilson interval on the audited positive rate.

Labels may tune a detector or switch a default only when at least
``min_audited_entities`` audited entities carry a usable label
(``audit_requirement``).
"""
from __future__ import annotations

import json
import os
import uuid
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from typing import Optional, Sequence

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from src.evaluation.exceedance_alarm import wilson_interval
from src.utils import paths

__all__ = ["AuditDraw", "draw_audit_sample", "load_audit_draws", "audited_rows", "audit_summary",
           "audit_requirement", "DEFAULT_AUDIT_LOG", "MIN_AUDITED_ENTITIES"]

DEFAULT_AUDIT_LOG = os.path.join(paths.ARTIFACTS_DIR, "audit_samples.jsonl")
MIN_AUDITED_ENTITIES = 30


@dataclass(frozen=True)
class AuditDraw:
    draw_id: str
    run_id: str
    queue: str
    period: str               # month the scored rows belong to, "YYYY-MM"
    drawn_at: str
    seed: int
    cut: float
    n_population: int
    n_drawn: int
    inclusion_probability: float
    entity_ids: tuple

    def as_dict(self) -> dict:
        return {**asdict(self), "entity_ids": list(self.entity_ids)}


def draw_audit_sample(entity_scores: pd.Series, cut: float, n: int, seed: int, *, run_id: str, queue: str,
                      period: str, log_path: Optional[str] = DEFAULT_AUDIT_LOG) -> AuditDraw:
    """Simple random sample of ``n`` entities with score strictly below ``cut``; logged when ``log_path``."""
    scores = pd.Series(entity_scores, dtype=float)
    if scores.index.has_duplicates:
        raise ValueError("entity_scores must have one score per entity (deduplicate first)")
    below = scores.index[scores.to_numpy() < cut]
    if n < 1 or below.size == 0:
        raise ValueError(f"need n >= 1 and a non-empty population below the cut; got n={n}, "
                         f"population={below.size}")
    rng = np.random.default_rng(seed)
    k = min(n, below.size)
    chosen = tuple(str(e) for e in rng.choice(np.asarray(below, dtype=object), size=k, replace=False))
    draw = AuditDraw(draw_id=uuid.uuid4().hex[:12], run_id=run_id, queue=queue, period=str(period)[:7],
                     drawn_at=datetime.now(timezone.utc).isoformat(timespec="seconds"), seed=int(seed),
                     cut=float(cut), n_population=int(below.size), n_drawn=int(k),
                     inclusion_probability=k / below.size, entity_ids=chosen)
    if log_path:
        os.makedirs(os.path.dirname(log_path) or ".", exist_ok=True)
        with open(log_path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(draw.as_dict()) + "\n")
    return draw


def load_audit_draws(path: Optional[str] = DEFAULT_AUDIT_LOG) -> list:
    """Logged draws, oldest first; a missing log means no audit (an empty list, never an error)."""
    if not path or not os.path.isfile(path):
        return []
    draws = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                rec = json.loads(line)
                draws.append(AuditDraw(**{**rec, "entity_ids": tuple(rec["entity_ids"])}))
    return draws


def _month_index(period: str) -> int:
    ts = pd.Timestamp(str(period)[:7] + "-01")
    return int(ts.year * 12 + ts.month - 1)


def audited_rows(entity: np.ndarray, month: np.ndarray, draws: Sequence[AuditDraw]) -> np.ndarray:
    """Bool per row: the (entity, month) was drawn by a logged audit."""
    keys = {(str(e), _month_index(d.period)) for d in draws for e in d.entity_ids}
    ent = np.asarray(entity, dtype=object)
    mon = np.asarray(month, dtype=np.int64)
    return np.fromiter(((str(e), int(m)) in keys for e, m in zip(ent, mon)), dtype=bool, count=len(ent))


def audit_summary(y: np.ndarray, scores: np.ndarray, audited: np.ndarray, in_queue: np.ndarray,
                  draws: Sequence[AuditDraw], confidence: float = 0.95) -> dict:
    """Below-cut evidence from the audited rows; all inputs are per labelled row (NaN y = unknown).

    Horvitz–Thompson: positives below the cut ≈ (audited positive rate) × (population
    below the cut), summed over draws. Recall at capacity = queue positives /
    (queue positives + estimated positives below the cut).
    """
    y = np.asarray(y, float)
    known = ~np.isnan(y)
    aud = np.asarray(audited, bool) & known
    q = np.asarray(in_queue, bool) & known
    n_aud, pos_aud = int(aud.sum()), int((y[aud] == 1).sum())
    out = {"n_draws": len(draws), "n_audited_rows": n_aud, "n_audited_positives": pos_aud,
           "n_population_below_cut": int(sum(d.n_population for d in draws)),
           "audited_ap": None, "estimated_positives_below_cut": None, "recall_at_capacity": None}
    if n_aud == 0 or not draws:
        return out
    if 0 < pos_aud < n_aud:
        out["audited_ap"] = round(float(average_precision_score(y[aud], np.asarray(scores, float)[aud])), 4)
    rate = pos_aud / n_aud
    lo, hi = wilson_interval(rate, n_aud, confidence)
    pop = out["n_population_below_cut"]
    tp_queue = int((y[q] == 1).sum())
    out["audited_positive_rate"] = {"estimate": rate, "ci_low": lo, "ci_high": hi}
    out["estimated_positives_below_cut"] = {"estimate": rate * pop, "ci_low": lo * pop, "ci_high": hi * pop}
    out["queue_positives"] = tp_queue
    out["recall_at_capacity"] = {"estimate": _recall(tp_queue, rate * pop),
                                 "ci_low": _recall(tp_queue, hi * pop), "ci_high": _recall(tp_queue, lo * pop)}
    return out


def _recall(tp: int, missed: float) -> Optional[float]:
    total = tp + missed
    return round(tp / total, 4) if total > 0 else None


def audit_requirement(n_audited_entities: int, min_entities: int = MIN_AUDITED_ENTITIES) -> dict:
    """May labels tune or switch a default? Only with a random audit sample below the cut."""
    ok = n_audited_entities >= min_entities
    reason = ("random audit sample below the cut present" if ok else
              f"only {n_audited_entities} randomly audited entities below the queue cut (need >= "
              f"{min_entities}); queue-only labels would teach the model to reproduce the past queue "
              "(verification bias, R-07)")
    return {"sufficient": ok, "n_audited_entities": int(n_audited_entities), "min_entities": int(min_entities),
            "reason": reason}
