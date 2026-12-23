"""Gate of the mixture: the experts' opinions become points, criticality and the queue order.

Inputs: the readings of ``experts.measure``, the opinion of each expert and agentic/config/prioridades.yaml.
Created: 2026-12-22

Order (owner decision, 2026-12-22): "siempre arriba" cases first, then criticality, points, confirmed before,
combined percentile and case_id. The anomaly score only breaks ties: it already chose the top 5%.
"""
from __future__ import annotations

from agentic.experts import is_priority

LEVELS = ("critica", "alta", "media", "baja", "abstencion")
ACTIONS = {"critica": "investigar_prioritario", "alta": "investigar", "media": "monitorear",
           "baja": "descarte_sugerido", "abstencion": "solicitar_informacion"}
CONFIRMED = ("previamente_confirmado", "descartado_y_confirmado")


def points(opinions: dict[str, float | None], weights: dict[str, float]) -> float:
    """Weighted mean of the opinions that exist, from 0 to 10. An expert without data does not vote."""
    votes = [(weights[name], value) for name, value in opinions.items() if value is not None and weights.get(name, 0) > 0]
    total = sum(weight for weight, _ in votes)
    return round(10 * sum(weight * value for weight, value in votes) / total, 2) if total else 0.0


def _blind(readings: list[dict], variables: list[dict]) -> bool:
    """No variable of high importance has data: the case cannot be ranked by what the owner looks at."""
    return all(r["nivel"] is None for v, r in zip(variables, readings) if v["importancia"] == "alta")


def level(readings: list[dict], variables: list[dict], total: float, cuts: dict) -> str:
    """Points choose between "alta" and "media"; without an important variable out of the ordinary they cannot raise a case."""
    if any(r["siempre_arriba"] for r in readings):
        return "critica"
    if _blind(readings, variables):
        return "abstencion"
    if not is_priority(readings, variables):
        return "baja"
    return "alta" if total >= cuts["alta"] else "media"


def order(judged: list[dict]) -> list[dict]:
    """The queue, with its position from 1; cases without data go last.

    Points with and without a language model are not comparable, so within a criticality the cases it read go first.
    They are the ones the owner's variables had already put first.
    """
    ranked = sorted(judged, key=lambda j: (LEVELS.index(j["criticality"]), not j["read_by_models"], -j["points"], not j["confirmed"],
                                           -j["combined_percentile"], j["case_id"]))
    return [{**j, "position": i} for i, j in enumerate(ranked, 1)]
