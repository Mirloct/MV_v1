"""Turn rankings into contract-valid decisions, or abstain with the reason.

Inputs: evidence read by ``experts``, acceptability from ``ranking`` and the frozen policy.
Created: 2026-12-22

``draft`` policies always abstain (triage/AGENT.md). An approved policy selects only when it states the
capacity, the selection rule and the high/medium cuts; nothing here supplies a missing criterion.
"""
from __future__ import annotations

import numpy as np

from src.triage_agent.experts import CONCEPT_LABELS, CONTEXT_EXPERTS, read_case, relative_position
from src.triage_agent.ranking import acceptability

SELECTION_RULE = "top_k_by_acceptability"
_PRIORITY_TEXT = {"high": "alta", "medium": "media", "low": "baja"}


def approved_criteria(policy: dict) -> dict | None:
    """Capacity and cuts when the policy is approved and complete; ``None`` means the agent must abstain."""
    draft = policy.get("symbolic_ranking_draft") or {}
    cuts, capacity = draft.get("approved_high_medium_low_criteria"), policy.get("review_capacity")
    if policy.get("status") != "approved" or draft.get("approved_capacity_selection_rule") != SELECTION_RULE:
        return None
    if not isinstance(cuts, dict) or type(capacity) is not int or capacity < 1:
        return None
    high, medium = cuts.get("high_min_acceptability"), cuts.get("medium_min_acceptability")
    if not all(isinstance(v, (int, float)) for v in (high, medium)) or not 0 <= medium < high <= 1:
        raise ValueError("approved_high_medium_low_criteria needs 0 <= medium_min_acceptability < "
                         "high_min_acceptability <= 1")
    return {"capacity": capacity, "high": high, "medium": medium}


def _add_positions(evidence: list, group: str) -> None:
    for column in range(len(evidence[0][group]) if evidence else 0):
        signals = [case[group][column] for case in evidence]
        for signal, position in zip(signals, relative_position([s["oriented"] for s in signals])):
            signal["position"] = None if np.isnan(position) else float(position)


def _axis_positions(case: dict, group: str) -> dict:
    """One position per expert; a concept with several columns takes its strongest one."""
    axes: dict = {}
    for signal in case[group]:
        known = [v for v in (axes.get(signal["expert"]), signal["position"]) if v is not None]
        axes[signal["expert"]] = max(known) if known else None
    return axes


def _context_position(case: dict) -> float:
    return next((s["position"] or 0.0 for s in case["context"] if s["expert"] == "atypicality"), 0.0)


def _gather(package_cases: list, manifest: dict, policy: dict, mappings: list) -> list[dict]:
    """Evidence per case with the position of every signal, the ranked axes and the axes without data."""
    cutoff, time_col = policy.get("decision_cutoff"), manifest["panel_schema"]["time_col"]
    evidence = [read_case(case, mappings, time_col, cutoff) for case in package_cases]
    _add_positions(evidence, "business")
    _add_positions(evidence, "context")
    for case in evidence:
        case["axes"] = _axis_positions(case, "business" if mappings else "context")
        case["missing"] = [name for name, value in case["axes"].items() if value is None]
    return evidence


def _attach_ranks(cases: list, capacity: int | None, seed: int) -> list[dict]:
    matrix = np.array([list(case["axes"].values()) for case in cases]).reshape(len(cases), -1)
    result = acceptability(matrix, capacity, seed)
    for i, case in enumerate(cases):
        case["rank"] = {key: None if np.isnan(values[i]) else float(values[i]) for key, values in result.items()}
    cases.sort(key=_order)
    for position, case in enumerate(cases, 1):
        case["rank"]["position"] = position
    return cases


def rank_cases(package_cases: list, manifest: dict, policy: dict, mappings: list, seed: int) -> dict:
    """Evidence and rank per case. ``basis`` is ``business`` with mapped columns, else ``technical`` (context only)."""
    evidence = _gather(package_cases, manifest, policy, mappings)
    capacity = policy.get("review_capacity") if type(policy.get("review_capacity")) is int else None
    return {"basis": "business" if mappings else "technical",
            "ranked": _attach_ranks([case for case in evidence if not case["missing"]], capacity, seed),
            "abstained": [case for case in evidence if case["missing"]]}


def _order(case: dict) -> tuple:
    rank = case["rank"]
    return (-(rank["acceptability"] or 0.0), rank["mean_rank"], -_context_position(case), case["case_id"])


def _label(expert: str) -> str:
    return CONCEPT_LABELS.get(expert) or CONTEXT_EXPERTS.get(expert, expert)


def _fact(signal: dict) -> str:
    return (f"{_label(signal['expert'])}: {signal['column']} = {signal['value']:g} ({signal['unit']}) en "
            f"{signal['month']}, más extremo que el {signal['position']:.0%} de los demás candidatos")


def _uncertainties(case: dict) -> list[str]:
    notes = [f"{s['column']}: sin dato en {', '.join(s['null_months'])}" for s in case["business"] if s["null_months"]]
    notes += [f"Falta evidencia de {_label(name)}" for name in case["missing"]]
    share = (case.get("rank") or {}).get("acceptability")
    if share is not None and 0 < share < 1:
        notes.append(f"La selección depende del peso de cada señal: entra con el {share:.0%} de las ponderaciones")
    return notes


def _paths(case: dict) -> list[str]:
    paths = [p for signal in case["business"] + case["context"] for p in signal["paths"]]
    return list(dict.fromkeys(paths))


def abstention(case: dict, codes: list, reason: str) -> dict:
    return {"case_id": case["case_id"], "priority": "needs_review", "selected_for_review": False,
            "justification": reason, "reason_codes": codes, "evidence_paths": _paths(case),
            "uncertainties": _uncertainties(case), "proposed_action": "request_information"}


def _priority(share: float, criteria: dict) -> str:
    return "high" if share >= criteria["high"] else "medium" if share >= criteria["medium"] else "low"


def _ranked_decision(case: dict, criteria: dict, total: int) -> dict:
    rank, facts = case["rank"], [_fact(s) for s in case["business"] if s["value"] is not None]
    selected = rank["position"] <= criteria["capacity"]
    priority = _priority(rank["acceptability"], criteria)
    text = (f"{'Seleccionado' if selected else 'No seleccionado'}, prioridad {_PRIORITY_TEXT[priority]}. "
            f"Puesto {rank['position']} de {total}; entra en la capacidad de {criteria['capacity']} con el "
            f"{rank['acceptability']:.0%} de las ponderaciones posibles. {'. '.join(facts)}.")
    codes = [f"{name}_evidence" for name, value in case["axes"].items() if value > 0]
    return {"case_id": case["case_id"], "priority": priority, "selected_for_review": selected, "justification": text,
            "reason_codes": codes or ["no_relative_signal"], "evidence_paths": _paths(case),
            "uncertainties": _uncertainties(case),
            "proposed_action": "human_review" if selected else "keep_in_candidate_package"}


def _rankable(ranking: dict, policy: dict) -> bool:
    """Every business priority has a mapped column."""
    mapped = {name for case in ranking["ranked"] + ranking["abstained"] for name in case["axes"]}
    return ranking["basis"] == "business" and mapped >= set(policy["business_priorities"])


def decide(ranking: dict, policy: dict) -> list[dict]:
    """One decision per case: ranked cases in order, then the abstentions."""
    ranked, missing = ranking["ranked"], ranking["abstained"]
    if policy.get("status") != "approved":
        reason = "Política en borrador: faltan criterios aprobados para seleccionar. El orden es solo una simulación."
        return [abstention(c, ["policy_incomplete"], reason) for c in ranked + missing]
    criteria = approved_criteria(policy)
    if criteria is None or not _rankable(ranking, policy):
        reason = "La política aprobada no define columnas de negocio, capacidad, regla de selección o cortes de prioridad."
        return [abstention(c, ["policy_criteria_missing"], reason) for c in ranked + missing]
    lost = "Falta evidencia decisiva dentro de la ventana de decisión; no se interpreta como cero."
    return ([_ranked_decision(c, criteria, len(ranked)) for c in ranked]
            + [abstention(c, ["decisive_evidence_missing"], lost) for c in missing])


__all__ = ["SELECTION_RULE", "approved_criteria", "rank_cases", "decide"]
