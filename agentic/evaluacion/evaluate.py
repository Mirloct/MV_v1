"""Which experts help to put the owner's important cases first, and which only repeat another one.

Inputs: synthetic banks of ``world`` (five distributions, five iterations each) and the digits the language
models gave to those same cases (respuestas_llm.json, written by ``ask``). Created: 2026-12-22

Hit: NDCG@5 of a queue of 16 cases, with the "siempre arriba" cases first, as in a real run. 1 means the most
important cases open the queue. Contribution: how much the hit of the group grows when the expert joins it. An
expert that repeats what the group already says contributes zero, however good it is alone. The group starts
with the two experts that read the owner's list, which cost nothing and need no download, and takes the language
model that contributes most while that is above MIN_GAIN. Untouched banks then repeat each step, and who adds nothing there leaves.

    python -m agentic.evaluacion.evaluate --out agentic/evaluacion/resultados.json
    python -m agentic.evaluacion.evaluate --ask gemma4-e2b=C:/modelos/gemma.gguf     (one model, minutes to an hour)
"""
from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import yaml

from agentic.evaluacion import world
from agentic.experts import measure, opinion
from agentic.priorities import PRIORITIES

HERE = Path(__file__).parent
ANSWERS = HERE / "respuestas_llm.json"
ITERATIONS, CONFIRMATION = range(5), range(5, 10)
SHOWN, TOP, MIN_GAIN = 16, 5, 0.005
BASE = ("nivel", "cambio")
LOW_STORIES = ("deuda", "sobregiros")


def ndcg(importance: list, k: int = TOP) -> float:
    """1 when the most important cases are first; 0 when none of the first ``k`` matters."""
    gain = lambda values: sum((2 ** r - 1) / np.log2(i + 2) for i, r in enumerate(values[:k]))  # noqa: E731
    best = gain(sorted(importance, reverse=True))
    return float(gain(importance) / best) if best else 0.0


def seed_of(iteration: int, distribution: str) -> int:
    return 1301 + 10 * iteration + list(world.DISTRIBUTIONS).index(distribution)


def shown_cases(cases: list[dict], seed: int) -> list[dict]:
    """A random part of the top 5% with 3 to 8 important cases and at least one that is only about debt."""
    rng = np.random.default_rng(seed)
    while True:
        chosen = [cases[i] for i in sorted(rng.choice(len(cases), SHOWN, replace=False))]
        important = sum(c["importance"] >= 2 for c in chosen)
        if 3 <= important <= 8 and any(c["story"] in LOW_STORIES for c in chosen):
            return chosen


def _bank(key: tuple[int, str]) -> dict:
    iteration, distribution = key
    seed = seed_of(iteration, distribution)
    config = yaml.safe_load(PRIORITIES.read_text(encoding="utf-8"))
    cases = world.cases(seed, distribution=distribution)
    readings = measure(cases, world.PRIORITIES, world.SEASONAL)
    chosen = shown_cases(cases, seed)
    ids = [c["case_id"] for c in chosen]
    views = {name: [opinion(readings[i], world.PRIORITIES, config["importancia"], name) or 0.0 for i in ids] for name in ("nivel", "cambio")}
    return {"seed": seed, "distribution": distribution, "ids": ids, "importance": [c["importance"] for c in chosen],
            "stories": [c["story"] for c in chosen], "pinned": [any(r["siempre_arriba"] for r in readings[i]) for i in ids],
            "views": {**views, "score IF + VAE": [c["scores"]["combined"]["percentile"] for c in chosen]}}


def banks(iterations) -> list[dict]:
    keys = [(i, d) for i in iterations for d in world.DISTRIBUTIONS]
    with ProcessPoolExecutor(4) as pool:
        return list(pool.map(_bank, keys))


def add_answers(found: list[dict], answers: dict) -> None:
    """Each model's digits as the share of the shown cases it finds less urgent, as agentic/run.py does."""
    for bank in found:
        for name, by_seed in answers.items():
            digits = by_seed.get(str(bank["seed"]))
            if digits:
                values = np.array([digits["digits"][i] for i in bank["ids"]])
                bank["views"][name] = [float((values < v).mean()) for v in values]


def ranking(bank: dict, group: tuple) -> list[int]:
    """Positions of the bank's cases in the queue of this group; the anomaly score breaks ties."""
    total = np.mean([bank["views"][name] for name in group], axis=0)
    return sorted(range(len(total)), key=lambda i: (not bank["pinned"][i], -total[i], -bank["views"]["score IF + VAE"][i], i))


def hits(found: list[dict], group: tuple) -> np.ndarray:
    return np.array([ndcg([bank["importance"][i] for i in ranking(bank, group)]) for bank in found])


def paired(new: np.ndarray, old: np.ndarray) -> dict:
    """Mean difference per bank with its 95% bootstrap interval."""
    change, rng = new - old, np.random.default_rng(0)
    means = change[rng.integers(0, len(change), (5000, len(change)))].mean(axis=1)
    return {"mean": round(float(change.mean()), 4), "low": round(float(np.quantile(means, 0.025)), 4), "high": round(float(np.quantile(means, 0.975)), 4)}


def select(found: list[dict], names: list[str], start: tuple = BASE) -> list[dict]:
    """The steps of the group: who joined, the hit after it and what it contributed."""
    steps, group = [{"entra": " + ".join(start), "acierto": round(float(hits(found, start).mean()), 4), "aporte": None}], start
    while len(group) < len(names):
        gains = {n: hits(found, (*group, n)).mean() - hits(found, group).mean() for n in names if n not in group}
        best = max(gains, key=gains.get)
        if gains[best] <= MIN_GAIN:
            return steps
        steps.append({"entra": best, "acierto": round(float(hits(found, (*group, best)).mean()), 4), "aporte": round(float(gains[best]), 4),
                      "intervalo": paired(hits(found, (*group, best)), hits(found, group))})
        group = (*group, best)
    return steps


def _first(bank: dict, name: str) -> set:
    """The expert's own first cases, without the ones that go first for everybody."""
    free = [i for i in ranking(bank, (name,)) if not bank["pinned"][i]]
    return set(free[:TOP])


def repeats(found: list[dict], names: list[str]) -> dict:
    """Share of the first cases two experts have in common, averaged over the banks."""
    return {a: {b: round(float(np.mean([len(_first(k, a) & _first(k, b)) / TOP for k in found])), 3) for b in names} for a in names}


def _behaviour(found: list[dict], name: str, group: tuple, seconds: float | None) -> dict:
    alone = hits(found, (name,))
    where = np.array([bank["distribution"] for bank in found])
    inside = name in group
    rest = tuple(n for n in group if n != name)
    contribution = paired(hits(found, (*rest, name)), hits(found, rest)) if rest else None
    debt = np.mean([sum(bank["stories"][i] in LOW_STORIES for i in _first(bank, name)) for bank in found])
    return {"nombre": name, "promedio": round(float(alone.mean()), 4), "por_distribucion": {d: round(float(alone[where == d].mean()), 4) for d in world.DISTRIBUTIONS},
            "aporte_al_grupo": contribution, "deuda_en_primeros": round(float(debt), 2), "segundos_por_caso": seconds,
            "decision": "Se queda" if inside else "Referencia" if name == "score IF + VAE" else "Sale"}


def evaluate(answers: dict) -> dict:
    found = banks(ITERATIONS)
    add_answers(found, answers)
    names = [*BASE, *answers]
    steps = select(found, names)
    chosen = tuple(step["entra"] for step in steps[1:])
    check = confirm(answers, chosen) if chosen else None
    group = tuple(check["grupo"]) if check else BASE
    seconds = {n: round(float(np.mean([b["seconds"] for b in answers[n].values()])), 2) for n in answers}
    return {"metrica": "Acierto de 0 a 1 (NDCG@5): vale 1 cuando los casos más importantes abren la cola.",
            "distribuciones": list(world.DISTRIBUTIONS), "bancos": len(found), "casos_por_banco": SHOWN, "pasos": steps, "grupo": list(group),
            "confirmacion": check, "acierto_grupo": round(float(hits(found, group).mean()), 4),
            "acierto_todos": round(float(hits(found, tuple(names)).mean()), 4),
            "modelos": sorted((_behaviour(found, n, group, seconds.get(n)) for n in [*names, "score IF + VAE"]), key=lambda m: -m["promedio"]),
            "repeticion": repeats(found, names)}


def confirm(answers: dict, chosen: tuple) -> dict | None:
    """Every step of the group again, on banks nobody used to choose. A model that adds MIN_GAIN or less here leaves."""
    found = banks(CONFIRMATION)
    add_answers(found, answers)
    if not all(name in bank["views"] for bank in found for name in chosen):
        return None
    group, steps = BASE, []
    for name in chosen:
        gain = paired(hits(found, (*group, name)), hits(found, group))
        steps.append({"entra": name, "aporte": gain, "queda": gain["mean"] > MIN_GAIN})
        group = (*group, name) if steps[-1]["queda"] else group
    return {"bancos": len(found), "pasos": steps, "grupo": list(group), "acierto_grupo": round(float(hits(found, group).mean()), 4),
            "acierto_variables": round(float(hits(found, BASE).mean()), 4),
            "acierto_score": round(float(hits(found, ("score IF + VAE",)).mean()), 4), "contra_variables": paired(hits(found, group), hits(found, BASE))}


def ask(name: str, path: str, iterations) -> dict:
    """The model's digit for every shown case of every bank."""
    from agentic.llm_expert import PROMPT, LocalModel, case_tables, instructions

    model, text = LocalModel(path), instructions(PROMPT.read_text(encoding="utf-8"), world.PRIORITIES)
    out = {}
    for iteration in iterations:
        for distribution in world.DISTRIBUTIONS:
            seed = seed_of(iteration, distribution)
            cases = world.cases(seed, distribution=distribution)
            chosen, tables, start = shown_cases(cases, seed), case_tables(cases, world.PRIORITIES), time.perf_counter()
            digits = {c["case_id"]: round(model.intensity(text, tables[c["case_id"]])[0], 4) for c in chosen}
            out[str(seed)] = {"digits": digits, "seconds": round((time.perf_counter() - start) / len(chosen), 3)}
    return out


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", default=str(HERE / "resultados.json"))
    parser.add_argument("--ask", help="nombre=ruta.gguf: ask one model first and store its answers")
    args = parser.parse_args(argv)
    answers = json.loads(ANSWERS.read_text(encoding="utf-8")) if ANSWERS.exists() else {}
    if args.ask:
        name, path = args.ask.split("=", 1)
        answers[name] = ask(name, path, [*ITERATIONS, *CONFIRMATION])
        ANSWERS.write_text(json.dumps(answers, indent=0), encoding="utf-8")
    result = evaluate(answers)
    Path(args.out).write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({k: result[k] for k in ("grupo", "pasos", "acierto_grupo", "acierto_todos", "confirmacion")}, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
