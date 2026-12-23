"""Filtering of the top 5%: the experts vote on which cases leave the month's queue, by the owner's own criterion.

Inputs: the judged queue of ``agentic.run``, the readings of ``experts.measure``, the depuracion block of
agentic/config/prioridades.yaml and the owner's criterion (.md with rules numbered 1 to 9).
Created: 2026-12-23

Owner decision (2026-12-23): the models must not hand back the same 5% reordered; they must clear the alerts he
does not care about. Each expert votes from 0 (investigate) to 1 (filter) and the weighted vote decides against
``umbral``. Some cases are never filtered, a model that cites no rule does not vote, and a few filtered cases go
back to the queue every month so that the filter can be checked.
"""
from __future__ import annotations

import random
import re
from collections import Counter
from pathlib import Path

from agentic.experts import STRONG, is_priority

ROOT = Path(__file__).resolve().parent
RULE = re.compile(r"^\s*(\d+)[.)]\s+\S", re.MULTILINE)
CONTROL_MARK = "control de depuración"


def load_criterion(relative: str) -> tuple[str, set[int]]:
    """The criterion's text and the numbers of its rules. A model answers with one digit, so rules go from 1 to 9."""
    path = ROOT / relative
    text = path.read_text(encoding="utf-8")
    rules = {int(n) for n in RULE.findall(text)}
    if not rules or not rules <= set(range(1, 10)):
        raise ValueError(f"{path.name}: number each filtering rule from 1 to 9 at the start of its line; found {sorted(rules)}")
    return text, rules


def expert_vote(readings: list[dict], variables: list[dict], expert: str) -> float | None:
    """1 when no variable of high or medium importance is clearly out of the ordinary for this expert, 0 when one is."""
    known = [r[expert] for v, r in zip(variables, readings) if v["importancia"] != "baja" and r[expert] is not None]
    if not known:
        return None
    return 0.0 if max(known) >= STRONG else 1.0


def protection(item: dict) -> str | None:
    """Why a case can never be filtered, or None."""
    if item["criticality"] == "critica":
        return "siempre arriba"
    if item["confirmed"]:
        return "confirmado antes"
    if item["selected_by"] == "pattern_lane":
        return "patrón confirmado"
    if item["criticality"] == "abstencion":
        return "sin datos suficientes"
    return None


def share(votes: dict[str, float | None], weights: dict[str, float]) -> float | None:
    """Weighted mean of the votes that exist; an expert without a vote or with weight 0 does not count."""
    cast = [(weights[name], vote) for name, vote in votes.items() if vote is not None and weights.get(name, 0) > 0]
    total = sum(weight for weight, _ in cast)
    return round(sum(weight * vote for weight, vote in cast) / total, 4) if total else None


def judge(item: dict, votes: dict, rule: int | None, weights: dict, models: set[str], setting: dict) -> dict:
    """The filtering verdict of one case: its vote, who voted and whether it leaves the queue."""
    reason, weighted = protection(item), share(votes, weights)
    model_voted = any(votes.get(name) is not None and weights.get(name, 0) > 0 for name in models)
    filtered = (reason is None and weighted is not None and weighted >= setting["umbral"]
                and (model_voted or not setting["requiere_modelo"]))
    return {"share": weighted, "votes": votes, "protected": reason, "filtered": filtered, "control": False,
            "rule": rule}


def controls(filtered: list[dict], size: int, seed: str) -> set[str]:
    """Filtered cases that go back to the queue: the same draw for the same run, so a rerun does not change them."""
    keys = sorted(item["case_id"] for item in filtered)
    return set(random.Random(seed).sample(keys, min(size, len(keys))))


def _expert_row(name: str, judged: list[dict], variables: list[dict], weights: dict) -> dict:
    wants = [j for j in judged if (j["filter"]["votes"].get(name) or 0) >= 0.5]
    return {"expert": name, "votes": weights[name] > 0, "would_filter": len(wants),
            "priority_would_filter": sum(is_priority(j["readings"], variables) for j in wants),
            "confirmed_would_filter": sum(j["confirmed"] for j in wants)}


def summary(judged: list[dict], variables: list[dict], weights: dict, setting: dict, version: str) -> dict:
    """What the filter did and what each expert would have filtered on its own, for the report."""
    out = [j["filter"] for j in judged if j["filter"]["filtered"]]
    protected = Counter(j["filter"]["protected"] for j in judged if j["filter"]["protected"])
    return {"umbral": setting["umbral"], "requiere_modelo": setting["requiere_modelo"], "criterio": version,
            "cases": len(judged), "filtered": len(out), "controls": sum(f["control"] for f in out), "protected": dict(protected),
            "rules": dict(Counter(str(f["rule"]) for f in out if f["rule"])),
            "experts": [_expert_row(name, judged, variables, weights) for name in weights]}
