"""Validate dashboard selections: statistical P95 queue, agent selection, legacy technical view.

Data sources / inputs: P95 candidate IDs, review-memory labels, validated agent decisions and
legacy score maps.
Created: 2026-11-29
Last modified: 2026-12-14
Changelog: 2026-11-29 — separate exact agent queues from legacy technical rendering.
2026-12-14 — "statistical" selection: the P95 union without any agent, with review marks (ADR-002).
"""
from __future__ import annotations

import html

from src.evaluation.review_policy import review_ids


def _ids(values, label: str) -> list[str]:
    if not isinstance(values, (list, tuple, set)):
        raise ValueError(f"agent_selection {label} must be an ID collection")
    if any(not isinstance(value, str) or not value for value in values):
        raise ValueError(f"agent_selection {label} requires nonempty string IDs")
    result = list(values)
    if len(result) != len(set(result)):
        raise ValueError(f"agent_selection {label} contains duplicate IDs")
    return result


def _decision(decision: dict) -> dict:
    if not isinstance(decision, dict):
        raise ValueError("selected agent decision must be an object")
    justification = decision.get("justification")
    if not isinstance(justification, str) or not justification.strip():
        raise ValueError("selected agent decision requires a nonempty justification")
    if decision.get("priority") not in {"high", "medium", "low", "needs_review"}:
        raise ValueError("selected agent decision requires a valid priority")
    return {"priority": decision["priority"], "justification": justification,
            **{key: _text_list(decision.get(key, []), key)
               for key in ("evidence_paths", "reason_codes", "uncertainties")}}


def _text_list(value, label: str) -> list[str]:
    if not isinstance(value, list) or any(not isinstance(item, str) for item in value):
        raise ValueError(f"agent decision {label} must be a list of strings")
    return list(value)


def _agent_selection(selection: dict) -> dict:
    if not isinstance(selection, dict) or selection.get("status") not in {"ready", "pending"}:
        raise ValueError("agent_selection status must be ready or pending")
    ordered = selection.get("ordered_entity_ids", [])
    if not isinstance(ordered, list):
        raise ValueError("ordered_entity_ids must be an ordered list")
    ordered = _ids(ordered, "ordered_entity_ids")
    if_ids = set(_ids(selection.get("if_candidate_ids", []), "if_candidate_ids"))
    vae_ids = set(_ids(selection.get("vae_candidate_ids", []), "vae_candidate_ids"))
    # Score-fusion runs ship the fused P95 queue; an individual can be in it
    # without being in either detector's own P95, so it is a candidate too.
    fusion_ids = set(_ids(selection.get("fusion_candidate_ids", []), "fusion_candidate_ids"))
    decisions = selection.get("decisions_by_entity", {})
    _validate_queue(selection, ordered, if_ids | vae_ids | fusion_ids, decisions)
    return {"ordered_entity_ids": ordered, "if_candidate_ids": if_ids,
            "vae_candidate_ids": vae_ids, "fusion_candidate_ids": fusion_ids, "status": selection["status"],
            "run_id": selection.get("run_id"), "policy_version": selection.get("policy_version"),
            "decisions_by_entity": {key: _decision(decisions[key]) for key in ordered}}


def _validate_queue(selection: dict, ordered: list, candidates: set, decisions) -> None:
    if not isinstance(decisions, dict):
        raise ValueError("decisions_by_entity must be an object")
    if not set(ordered).issubset(candidates & decisions.keys()):
        raise ValueError("selected IDs must belong to P95 candidates (IF, VAE or fused queue) "
                         "and decisions_by_entity")
    if selection["status"] == "pending" and ordered:
        raise ValueError("pending agent_selection must have zero selected IDs")
    if selection["status"] == "ready":
        _provenance(selection)


def _provenance(selection: dict) -> None:
    for key in ("run_id", "policy_version"):
        if not isinstance(selection.get(key), str) or not selection[key].strip():
            raise ValueError(f"ready agent_selection requires {key}")


def _legacy_ids(scores: dict, percentiles: dict, percentile: float) -> set[str]:
    if scores:
        return review_ids(scores, percentile)
    return {key for key, value in percentiles.items() if float(value) >= percentile}


def _statistical_selection(selection: dict) -> dict:
    ordered = _ids(selection.get("ordered_entity_ids", []), "ordered_entity_ids")
    candidates = {key: set(_ids(selection.get(f"{key}_candidate_ids", []), f"{key}_candidate_ids"))
                  for key in ("if", "vae", "fusion")}
    if not set(ordered).issubset(set().union(*candidates.values())):
        raise ValueError("statistical selection IDs must belong to the P95 candidates")
    labels = selection.get("review_labels", {})
    if not isinstance(labels, dict) or any(not isinstance(v, str) for v in labels.values()):
        raise ValueError("review_labels must map entity IDs to text")
    notes = selection.get("agent_notes", {})
    if notes and set(notes) != set(ordered):
        raise ValueError("agent_notes must describe every listed case")
    return {"ordered_entity_ids": ordered, **{f"{k}_candidate_ids": v for k, v in candidates.items()},
            "status": "statistical", "run_id": selection.get("run_id"), "policy_version": None,
            "decisions_by_entity": {}, "review_labels": labels, "agent_notes": notes,
            "ranked_by_agent": bool(selection.get("ranked_by_agent"))}


def resolve_dashboard_selection(selection, if_scores: dict, vae_scores: dict,
                                if_percentiles: dict, vae_percentiles: dict,
                                percentile: float, technical_legacy: bool = False) -> dict:
    if isinstance(selection, dict) and selection.get("status") == "statistical":
        return _statistical_selection(selection)
    if selection is not None:
        return _agent_selection(selection)
    if not technical_legacy:
        return _agent_selection({"status": "pending"})
    percentile = float(percentile)
    if not 0 < percentile < 100:
        raise ValueError("review_percentile must be strictly between 0 and 100")
    if_ids = _legacy_ids(if_scores, if_percentiles, percentile)
    vae_ids = _legacy_ids(vae_scores, vae_percentiles, percentile)
    ordered = sorted(if_ids | vae_ids, key=lambda key: (
        -max(float(if_percentiles.get(key, -1)), float(vae_percentiles.get(key, -1))), key))
    return {"ordered_entity_ids": ordered, "if_candidate_ids": if_ids,
            "vae_candidate_ids": vae_ids, "fusion_candidate_ids": set(), "status": "legacy", "run_id": None,
            "policy_version": None, "decisions_by_entity": {}}


def selection_banner(selection: dict) -> str:
    messages = {"pending": "Pendiente de resultado del agente: 0 casos seleccionados; sin selección automática por percentil.",
                "statistical": (f"Cola estadística P95, sin agente: {len(selection['ordered_entity_ids']):,} casos. "
                                "Los casos ya revisados llevan su marca en la columna Revisión previa."),
                "ready": "Selección del agente validada", "legacy": "Vista técnica legacy no operativa"}
    text = messages[selection["status"]]
    if selection.get("ranked_by_agent"):
        text = (f"Cola del top 5% priorizada por el agente local: {len(selection['ordered_entity_ids']):,} casos. "
                "El orden es una propuesta; no es un veredicto.")
        if not selection["ordered_entity_ids"]:
            text = "Sin casos nuevos: todo el top 5% ya se alertó en corridas anteriores o está oculto por la memoria de revisión."
    if selection["status"] == "ready" and not selection["ordered_entity_ids"]:
        text += ": 0 casos seleccionados (resultado completo vacío)."
    return f'<div id="agentSelectionStatus" role="status">{html.escape(text)}</div>'


def selection_presentation(selection: dict, percentile: float) -> tuple[str, str, str]:
    if selection["status"] == "legacy":
        label = f"P{float(percentile):g}"
        return label, "", f" (≥ {label})"
    if selection.get("ranked_by_agent"):
        return ("P95 priorizado", "<th>Criticidad</th><th>Por qué</th><th>Revisión previa</th>", " (P95, orden del agente)")
    if selection["status"] == "statistical":
        return "P95 estadístico", "<th>Revisión previa</th>", " (P95, sin agente)"
    return ("Agente / candidatos P95", "<th>Prioridad del agente</th><th>Justificación</th>",
            " (selección del agente)")


def whole_queue_tab(selection: dict, counts: dict, recurrent_counts: dict) -> dict:
    """The "Cola completa" tab, open by default when the agent ordered the queue; adds its totals to the counts."""
    if not selection.get("ranked_by_agent"):
        return {"button": "", "first": "intersection", "intersection_class": "tabbtn active"}
    counts["all"], recurrent_counts["all"] = sum(counts.values()), sum(recurrent_counts.values())
    return {"first": "all", "intersection_class": "tabbtn", "button": (
        '<button class="tabbtn active" role="tab" data-tab-target="all" onclick="setActiveTab(\'all\')" '
        f'title="Todos los casos en el orden del agente">Cola completa <span>{counts["all"]:,}</span></button>')}


def selection_chrome(selection: dict, row_count: int, population_count: int) -> dict:
    if selection["status"] not in ("legacy", "statistical"):
        return {"hint": "", "badge": '<span class="badge" id="rowCountBadge" hidden></span>',
                "count_prefix": ""}
    return {"hint": '<span class="hint">clic en una fila &rarr; perfil completo</span>',
            "badge": f'<span class="badge" id="rowCountBadge">mostrando {row_count:,} de {population_count:,}</span>',
            "count_prefix": "mostrando "}


PRIORITY_LABELS = {"high": "Alta", "medium": "Media", "low": "Baja", "needs_review": "Requiere revisión"}


def decision_cells(decision: dict | None) -> str:
    if decision is None:
        return ""
    label = PRIORITY_LABELS.get(decision["priority"], decision["priority"])
    return (f'<td class="agent-priority" data-priority="{html.escape(decision["priority"], quote=True)}">'
            f'{html.escape(label, quote=True)}</td>'
            f'<td class="agent-justification">{html.escape(decision["justification"], quote=True)}</td>')


def review_cell(selection: dict, entity_id: str) -> str:
    """Agent criticality and reason when present, then "Revisión previa"; nothing in the other modes."""
    if selection["status"] != "statistical":
        return ""
    label = selection["review_labels"].get(entity_id, "Caso nuevo")
    state = "nuevo" if label == "Caso nuevo" else "revisado"
    note = selection["agent_notes"].get(entity_id)
    prefix = (f'<td class="agent-priority" data-priority="{html.escape(note["criticality"], quote=True)}">'
              f'{html.escape(note["label"])}</td><td class="agent-justification">{html.escape(note["why"])}</td>') if note else ""
    return f'{prefix}<td class="review-label" data-review="{state}">{html.escape(label, quote=True)}</td>'
