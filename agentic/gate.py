"""Gate of the mixture: experts' opinions become catalogue points, criticality and the queue order.

Inputs: a v3 case, the opinions of ``experts.consult`` and agentic/config/prioridades.yaml.
Created: 2026-12-22

Order (owner decision, 2026-12-22): criticality, points, confirmed before, combined percentile, case_id.
"""
from __future__ import annotations

LEVELS = ("critica", "alta", "media", "baja", "abstencion")
ACTIONS = {"critica": "investigar_prioritario", "alta": "investigar", "media": "monitorear",
           "baja": "descarte_sugerido", "abstencion": "solicitar_informacion"}
FITS = ("fuerte", "moderado", "debil")
CONFIRMED = ("previamente_confirmado", "descartado_y_confirmado")


def _fit(intensity: float, config: dict) -> str | None:
    return next((name for name in FITS if intensity >= config["ajuste"][name]["desde"]), None)


def typologies(opinions: dict, config: dict) -> list[dict]:
    """Strongest weighted opinion of each typology, best first; the ones without a fit are left out.

    The maximum, not the mean: one clear signal must not be diluted by another expert that sees nothing.
    """
    groups: dict = {}
    for name, setting in config["expertos"].items():
        if setting["activo"] and opinions[name]["intensity"] is not None and setting["peso"] > 0:
            groups.setdefault(setting["tipologia"], []).append((setting["peso"], opinions[name]))
    found = []
    for code, members in groups.items():
        intensity = min(1.0, max(w * o["intensity"] for w, o in members))
        fit = _fit(intensity, config)
        if fit:
            evidence = [p for _, o in members if o["intensity"] > 0 for p in o["evidence"]]
            found.append({"code": code, "fit": fit, "intensity": round(intensity, 4), "evidence": list(dict.fromkeys(evidence)),
                          "points": config["severidad"][code] * config["ajuste"][fit]["factor"]})
    return sorted(found, key=lambda t: (-t["points"], -t["intensity"], t["code"]))


def aggravating(case: dict, found: list) -> list[str]:
    review, detectors = case["review"], case["detectors"]
    checks = {"AG-01": review["state"] in CONFIRMED, "AG-02": len(case["flagged_periods"]) >= 2,
              "AG-03": detectors["in_if_top"] and detectors["in_vae_top"],
              "AG-04": sum(t["fit"] != "debil" for t in found) >= 2,
              "AG-05": any(c["id"] == "CR-02" and c["status"] == "met" for c in case["criteria"]),
              "AG-07": bool(review.get("material_change"))}
    return [code for code, holds in checks.items() if holds]


def mitigating(case: dict, seasonal: set) -> list[str]:
    detectors = case["detectors"]
    month = case["representative_period"]
    checks = {"AT-01": case["review"]["state"] == "previamente_descartado" and not case["review"].get("material_change"),
              "AT-02": int(month[4:]) in seasonal,
              "AT-03": any(month in note for note in case["data_quality"]),
              "AT-04": detectors["in_if_top"] != detectors["in_vae_top"] and len(case["flagged_periods"]) == 1}
    return [code for code, holds in checks.items() if holds]


def _level(points: float, config: dict) -> str:
    return next((name for name in LEVELS[:3] if points >= config["criticidad"][name]), "baja")


def judge(case: dict, opinions: dict, config: dict, seasonal: set) -> dict:
    """Points and criticality of one case. It abstains when the focus has no data and no other typology fits."""
    found = typologies(opinions, config)
    plus, minus = aggravating(case, found), mitigating(case, seasonal)
    extra = {name: round(top * opinions[name]["intensity"], 4) for name, top in config["puntos_extra"].items()
             if top and opinions[name]["intensity"] is not None}
    if "modelo_lenguaje" in opinions:
        extra["modelo_lenguaje"] = round(config["modelo_lenguaje"]["puntos"] * opinions["modelo_lenguaje"]["intensity"], 4)
    points = (found[0]["points"] if found else 0.0) + sum(extra.values())
    points += sum(config["agravantes"].get(c, 0) for c in plus) - sum(config["atenuantes"].get(c, 0) for c in minus)
    blind = not found and any(opinions[name]["intensity"] is None for name in config["puntos_extra"])
    level = "abstencion" if blind else _level(max(points, 0.0), config)
    return {"case_id": case["case_id"], "criticality": level, "points": round(max(points, 0.0), 4), "extra": extra,
            "typologies": found, "aggravating": plus, "mitigating": minus, "recommended_action": ACTIONS[level],
            "confirmed": case["review"]["state"] in CONFIRMED,
            "combined_percentile": case["scores"]["combined"]["percentile"]}


def order(judged: list[dict]) -> list[dict]:
    """The queue, with its position from 1; abstentions go last."""
    ranked = sorted(judged, key=lambda j: (LEVELS.index(j["criticality"]), -j["points"], not j["confirmed"],
                                           -j["combined_percentile"], j["case_id"]))
    return [{**j, "position": i} for i, j in enumerate(ranked, 1)]
