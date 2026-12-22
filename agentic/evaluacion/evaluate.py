"""Leave-one-out rounds that decide which experts stay in the mixture.

Inputs: synthetic banks of ``world`` (one per iteration) and agentic/config/prioridades.yaml.
Created: 2026-12-22

Rule: an expert is removed when taking it out lowers NDCG@20 by MIN_GAIN or less on average over ten
iterations. The weakest goes first and the rest are measured again. Untouched banks then compare the
full and the reduced mixture. A trial on banks 1201 to 1215 also asked for a gain in four of five
iterations; that dropped experts with a clear average gain, so the rule was relaxed and every bank renewed.

    python -m agentic.evaluacion.evaluate --out agentic/evaluacion/resultados.json
"""
from __future__ import annotations

import argparse
import copy
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import yaml

from agentic.evaluacion import world
from agentic.experts import EXPERTS, consult
from agentic.gate import judge, order

CONFIG = Path(__file__).parents[1] / "config" / "prioridades.yaml"
ITERATIONS, CONFIRMATION = range(1221, 1231), range(1241, 1251)
# Detector signals also compete. The other catalogue rules (review memory, data quality, season) stay: they are
# owner decisions, and these banks hold no past reviews or nulls to measure them with.
# Negative lists stay whatever the synthetic gain: another rule (AG-05) also counts them, so the banks see the
# expert as redundant, but without it a person with many listed depositors and no excess inflow would rank low.
PROTECTED = ("listas",)
CONTEXT = ("atipicidad", "AG-02", "AG-03")
MIN_GAIN, TOP = 0.005, 20


def ndcg(relevance: list, k: int = TOP) -> float:
    """1 when the most relevant cases are first; 0 when none of the first ``k`` matters."""
    gain = lambda values: sum((2 ** r - 1) / np.log2(i + 2) for i, r in enumerate(values[:k]))  # noqa: E731
    best = gain(sorted(relevance, reverse=True))
    return float(gain(relevance) / best) if best else 0.0


def everything_on(config: dict) -> dict:
    """The mixture before any removal, whatever the shipped priorities have switched off."""
    out = copy.deepcopy(config)
    for setting in out["expertos"].values():
        setting["activo"] = True
    out["puntos_extra"]["atipicidad"] = 0.5
    out["agravantes"].update({"AG-02": 1, "AG-03": 1})
    return out


def without(config: dict, expert: str) -> dict:
    """The same mixture with one expert switched off everywhere it counts."""
    out = copy.deepcopy(config)
    if expert in out["expertos"]:
        out["expertos"][expert]["activo"] = False
    if expert in out["puntos_extra"]:
        out["puntos_extra"][expert] = 0
    if expert in out["agravantes"]:
        out["agravantes"][expert] = 0
    return out


def _opinions(case: dict, language: dict) -> dict:
    found = consult(case, world.COLUMNS, world.SEASONAL, EXPERTS)
    return {**found, "modelo_lenguaje": language[case["case_id"]]} if language else found


def queue(cases: list, config: dict, language: dict | None = None) -> list[dict]:
    """Cases in queue order. ``language`` holds the opinion of a language model per case_id."""
    by_id = {c["case_id"]: c for c in cases}
    judged = [judge(c, _opinions(c, language or {}), config, world.SEASONAL) for c in cases]
    return [by_id[j["case_id"]] for j in order(judged)]


def quality(cases: list, config: dict, language: dict | None = None, k: int = TOP) -> float:
    return ndcg([c["relevance"] for c in queue(cases, config, language)], k)


def baseline(cases: list) -> float:
    """The statistical order: combined percentile only."""
    return ndcg([c["relevance"] for c in sorted(cases, key=lambda c: (-c["scores"]["combined"]["percentile"], c["case_id"]))])


def stays(gains: list) -> bool:
    return float(np.mean(gains)) > MIN_GAIN


def prune(banks: list, config: dict) -> tuple[dict, list[dict]]:
    """Remove the weakest failing expert, measure again, until every one left earns its place."""
    current, history = config, []
    left = [e for e, s in config["expertos"].items() if s["activo"]] + list(CONTEXT)
    while True:
        full = [quality(b, current) for b in banks]
        gains = {e: [round(f - quality(b, without(current, e)), 4) for f, b in zip(full, banks)] for e in left}
        failing = sorted((float(np.mean(g)), e) for e, g in gains.items() if e not in PROTECTED and not stays(g))
        history.append({"ndcg": [round(f, 4) for f in full], "gains": gains, "removed": failing[0][1] if failing else None})
        if not failing:
            return current, history
        current = without(current, failing[0][1])
        left.remove(failing[0][1])


def paired(first: list, second: list) -> dict:
    """Mean difference with a 95% bootstrap interval over banks."""
    gap = np.array(first) - np.array(second)
    draws = np.random.default_rng(0).choice(gap, size=(5000, len(gap))).mean(axis=1)
    return {"mean": round(float(gap.mean()), 4), "low": round(float(np.quantile(draws, 0.025)), 4),
            "high": round(float(np.quantile(draws, 0.975)), 4)}


def run(config: dict, people: int = 1000) -> dict:
    with ProcessPoolExecutor(2) as pool:
        banks = list(pool.map(world.cases, [*ITERATIONS, *CONFIRMATION], [people] * (len(ITERATIONS) + len(CONFIRMATION))))
    config = everything_on(config)
    tuning, fresh = banks[:len(ITERATIONS)], banks[len(ITERATIONS):]
    reduced, history = prune(tuning, config)
    scores = {"mezcla_completa": [quality(b, config) for b in fresh], "mezcla_reducida": [quality(b, reduced) for b in fresh],
              "solo_percentil": [baseline(b) for b in fresh]}
    return {"iterations": list(ITERATIONS), "confirmation": list(CONFIRMATION), "rounds": history,
            "removed": [h["removed"] for h in history if h["removed"]],
            "fresh_ndcg": {k: round(float(np.mean(v)), 4) for k, v in scores.items()},
            "reduced_vs_full": paired(scores["mezcla_reducida"], scores["mezcla_completa"]),
            "reduced_vs_percentile": paired(scores["mezcla_reducida"], scores["solo_percentil"])}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="agentic/evaluacion/resultados.json")
    args = parser.parse_args()
    result = run(yaml.safe_load(CONFIG.read_text(encoding="utf-8")))
    Path(args.out).write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k != "rounds"}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
