"""How each expert behaved in one run: what it puts on top, whom it repeats and what it changes.

Inputs: the opinions of every expert on the queue, the readings of the owner's variables and past reviews.
Created: 2026-12-22

There are no labels in a real run, so most indicators compare each expert with the owner's list. Hits against
confirmed and discarded cases appear only when the queue holds reviewed people.
"""
from __future__ import annotations

from agentic.experts import STRONG, is_priority, strength
from agentic.gate import CONFIRMED, points

LABELS = {"nivel": "Nivel frente a la cola", "cambio": "Cambio frente a su historia", "iforest": "Isolation Forest (score)",
          "vae": "VAE (score)", "combined": "IF + VAE (score)"}
DETECTORS = ("iforest", "vae", "combined")
DISCARDED = "previamente_descartado"
SAME = 0.8         # shared part of two tops from which both experts tell the same


def _only_low(readings: list[dict], variables: list[dict]) -> bool:
    low = any(v["importancia"] == "baja" and strength(r) >= STRONG for v, r in zip(variables, readings))
    return low and not is_priority(readings, variables)


def _top(scores: dict, size: int) -> list[str]:
    known = [key for key, value in scores.items() if value]
    return sorted(known, key=lambda key: (-scores[key], key))[:size]


def _auc(scores: dict, good: list, bad: list) -> float | None:
    """Chance that a confirmed case is placed above a discarded one; ties count half."""
    pairs = [(scores[g], scores[b]) for g in good for b in bad if scores[g] is not None and scores[b] is not None]
    return round(sum((g > b) + 0.5 * (g == b) for g, b in pairs) / len(pairs), 3) if pairs else None


def _without(name: str, opinions: dict, weights: dict, size: int) -> int:
    """Cases of the month's top that would leave it if this expert stopped voting."""
    full = {key: points(o, weights) for key, o in opinions.items()}
    less = {key: points(o, {**weights, name: 0}) for key, o in opinions.items()}
    return len(set(_top(full, size)) - set(_top(less, size)))


def _kind(name: str) -> str:
    return "detector" if name in DETECTORS else "variables" if name in LABELS else "lenguaje"


def overlap(tops: dict[str, list]) -> dict[str, dict[str, float]]:
    """Share of one expert's top that is also in the other's."""
    return {a: {b: round(len(set(tops[a]) & set(tops[b])) / max(len(tops[a]), 1), 3) for b in tops} for a in tops}


def summarize(queue: list[dict], variables: list[dict], weights: dict, size: int, seconds: dict) -> dict:
    """One row per expert and per detector score alone, and how much their tops repeat each other."""
    opinions = {item["case_id"]: item["opinions"] for item in queue}
    readings = {item["case_id"]: item["readings"] for item in queue}
    states = {item["case_id"]: item["review_state"] for item in queue}
    good = [k for k, s in states.items() if s in CONFIRMED]
    bad = [k for k, s in states.items() if s == DISCARDED]
    size = min(size, max(len(queue) // 3, 1))
    scores = {name: {key: o[name] for key, o in opinions.items()} for name in weights}
    for detector in DETECTORS:
        scores[detector] = {item["case_id"]: item["detectors"].get(detector) for item in queue}
    tops = {name: _top(values, size) for name, values in scores.items()}
    rows = []
    for name, top in tops.items():
        others = {key for other, keys in tops.items() if other != name and other not in DETECTORS for key in keys}
        votes = weights.get(name, 0) > 0
        rows.append({"expert": name, "label": LABELS.get(name, name), "kind": _kind(name), "votes": votes, "seconds_per_case": seconds.get(name),
                     "priority_in_top": sum(is_priority(readings[k], variables) for k in top),
                     "only_low_in_top": sum(_only_low(readings[k], variables) for k in top),
                     "only_this_expert": len(set(top) - others),
                     "changes_the_queue": _without(name, opinions, weights, size) if votes else None,
                     "auc_reviewed": _auc(scores[name], good, bad)})
    shared = overlap(tops)
    return {"top_size": size, "cases": len(queue), "priority_cases": sum(is_priority(r, variables) for r in readings.values()),
            "confirmed": len(good), "discarded": len(bad), "experts": rows, "overlap": shared,
            "repeated_pairs": sorted([a, b] for a in shared for b in shared if a < b and min(shared[a][b], shared[b][a]) >= SAME)}
