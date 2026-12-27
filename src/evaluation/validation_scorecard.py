"""One table with every validation control of a complete run: value, threshold, status, action.

Data sources / inputs: results the run has already computed (planted-anomaly
re-check, seeded refits, latent diagnostics, exceedance verdicts, out-of-sample
fused scores, variable contribution, label gate). Writes
``validation_scorecard.{json,md}``, which ``produccion.py --promover`` reads.
Created: 2026-12-27
Last modified: 2026-12-27
Changelog: 2026-12-27 — first version.

Status: ``verde`` meets the threshold; ``amarillo`` needs follow-up and does not
block; ``rojo`` and ``no medido`` block promotion unless a person writes why. A
control that did not run is never shown as met. Each threshold says whether it is a
statistical test or a judgement, so nobody mistakes a convention for a proof.
"""
from __future__ import annotations

import itertools
import json
import os
from collections.abc import Mapping, Sequence
from typing import Optional

import numpy as np
import pandas as pd

BLOCKING = ("rojo", "no medido")
JACCARD_GREEN, JACCARD_RED = 0.80, 0.50
QUEUE_PCT = 95.0
_JUDGEMENT, _TEST = "criterio", "prueba estadística"


def control(name: str, question: str, value: str, threshold: str, basis: str, status: str, action: str) -> dict:
    return {"control": name, "question": question, "value": value, "threshold": threshold, "basis": basis,
            "status": status, "action": action}


def _missing(name: str, question: str, threshold: str, basis: str) -> dict:
    return control(name, question, "no se midió en esta corrida", threshold, basis, "no medido",
                   "Correr la suite completa sin omitir fases: python main.py.")


# --------------------------------------------------------------------------- #
# Controls                                                                    #
# --------------------------------------------------------------------------- #
def planted_detection(check: Optional[Mapping], arm: str) -> dict:
    """Does the shipped arm find planted anomalies more often than a random queue of the same size?"""
    head = ("Detección de anomalías plantadas", "¿La cola encuentra más que una cola al azar?")
    rule = "IC 95% de (recall − azar) sobre cero en cada tipo"
    from src.reporting.model_card import recall_intervals

    cells = recall_intervals(check).get(arm) if check else None
    if not cells:
        return _missing(*head, rule, _TEST)
    blind = sorted(t for t, c in cells.items() if not c["above_chance"])
    status = "rojo" if len(blind) == len(cells) else "amarillo" if blind else "verde"
    value = "; ".join(f"{t} {c['mean']:.2f}" for t, c in sorted(cells.items()) if c["mean"] is not None)
    action = {"verde": "Ninguna.",
              "amarillo": f"Declarar punto ciego: {', '.join(blind)}. Cubrirlo con un detector o una regla aparte.",
              "rojo": "No promover: la cola no se distingue del azar."}[status]
    return control(*head, value, rule, _TEST, status, action)


def _decision_control(check: Optional[Mapping], name: str, head: tuple, ok: str, on_switch: str = "rojo") -> dict:
    rule = "ningún rival gana 0.02 de recall con IC sobre cero y Holm p < 0.05"
    decision = ((check or {}).get("decisions") or {}).get(name)
    if not decision:
        return _missing(*head, rule, _TEST)
    verdict = decision["verdict"]
    status = {"keep": "verde", "switch": on_switch}.get(verdict, "amarillo")
    action = {"keep": ok, "switch": f"Evaluar el cambio a {decision.get('recommend')} en una corrida confirmatoria.",
              }.get(verdict, "La prueba no alcanza para decidir: subir default_check_plantings y repetir.")
    return control(*head, str(decision.get("why", verdict)), rule, _TEST, status, action)


def queue_jaccard(score_runs, entities: Sequence) -> Optional[float]:
    """Mean pairwise Jaccard of the P95 entity queue over seeded refits (ties at the cut are kept)."""
    if score_runs is None or len(score_runs) < 2:
        return None
    frame = pd.DataFrame(np.asarray(score_runs, dtype=float).T).groupby(np.asarray(entities).astype(str)).max()
    queues = [set(frame.index[frame[c] >= np.percentile(frame[c], QUEUE_PCT)]) for c in frame.columns]
    return float(np.mean([len(a & b) / len(a | b) for a, b in itertools.combinations(queues, 2)]))


def seed_stability(name: str, block: Optional[Mapping], entities: Sequence) -> dict:
    head = (f"Estabilidad entre semillas: {name}", "¿La cola es la misma si solo cambia la semilla?")
    rule = f"Jaccard de la cola P95: verde desde {JACCARD_GREEN:.2f}, rojo bajo {JACCARD_RED:.2f}"
    value = queue_jaccard((block or {}).get("score_runs"), entities)
    if value is None:
        return _missing(*head, rule, _JUDGEMENT)
    status = "verde" if value >= JACCARD_GREEN else "rojo" if value < JACCARD_RED else "amarillo"
    action = {"verde": "Ninguna.",
              "amarillo": "Mostrar al analista la estabilidad por caso y tratar con cautela los casos frontera.",
              "rojo": "No reentrenar cada mes; congelar el modelo y evaluar promediar 5 semillas."}[status]
    return control(*head, f"{value:.2f} con {len(block['score_runs'])} semillas", rule, _JUDGEMENT, status, action)


def monthly_alert_rate(scores, periods, reference_mask, later_mask) -> list:
    """Per month after training: share of rows above the reference block's P95, with its verdict."""
    from src.evaluation.exceedance_alarm import exceedance_verdict

    scores, periods = np.asarray(scores, dtype=float), pd.to_datetime(pd.Series(np.asarray(periods)))
    cut = np.percentile(scores[np.asarray(reference_mask, dtype=bool)], QUEUE_PCT)
    out = []
    for month, idx in periods[np.asarray(later_mask, dtype=bool)].groupby(periods).groups.items():
        share = float(np.mean(scores[np.asarray(idx)] > cut))
        out.append({"month": str(pd.Timestamp(month).date())[:7],
                    **exceedance_verdict(share, len(idx), QUEUE_PCT / 100).as_dict()})
    return out


def temporal_stability(months: Optional[Sequence[Mapping]]) -> dict:
    head = ("Estabilidad en el tiempo, fuera de muestra", "¿Los meses posteriores al entrenamiento se comportan igual?")
    rule = "cada mes dentro del intervalo de no alarma (99.8%) alrededor de 5%"
    if not months:
        return _missing(*head, rule, _TEST)
    off = [m for m in months if m["status"] in ("high", "low")]
    status = "verde" if not off else "rojo" if len(off) > len(months) / 2 else "amarillo"
    shares = [m["share"] for m in months]
    action = {"verde": "Ninguna.",
              "amarillo": f"Revisar {', '.join(m['month'] for m in off)}: estacionalidad o cambio de fuente.",
              "rojo": "El umbral no se sostiene: recalibrar cada mes y revisar la deriva antes de promover."}[status]
    return control(*head, f"entre {min(shares):.1%} y {max(shares):.1%} en {len(months)} meses", rule, _TEST, status, action)


def latent_health(verdict: Optional[Mapping]) -> dict:
    head = ("Salud del espacio latente del VAE", "¿El VAE usa sus dimensiones latentes o colapsó?")
    rule = "sin colapso (unidades activas, Burda et al. 2016)"
    status = {"critical": "rojo", "warning": "amarillo", "ok": "verde"}.get((verdict or {}).get("severity"))
    if status is None:
        return _missing(*head, rule, _JUDGEMENT)
    action = {"verde": "Ninguna.", "amarillo": "Probar una dimensión latente menor en la próxima iteración.",
              "rojo": "No promover: bajar beta o la dimensión latente y repetir."}[status]
    return control(*head, str(verdict.get("reason", "")), rule, _JUDGEMENT, status, action)


def variable_dependence(study: Optional[Mapping]) -> dict:
    head = ("Contribución de variables", "¿Alguna variable manda en la cola o queda invisible?")
    rule = "ninguna variable dominante; visibilidad media de un extremo de 50% o más"
    if not study:
        return _missing(*head, rule, _JUDGEMENT)
    dominant = [r["variable"] for r in study["rows"] if r["action"] == "Revisar dominancia"]
    visibility = float(study["mean_visibility"])
    status = "amarillo" if dominant or visibility < 0.5 else "verde"
    action = []
    if dominant:
        action.append(f"Confirmar con negocio que {', '.join(dominant[:3])} es el riesgo buscado.")
    if visibility < 0.5:
        action.append("Vigilar aparte los extremos de una sola variable: el bosque no los ve entre tantas columnas.")
    return control(*head, f"{study['n_variables']} variables, {study['n_clusters']} grupos no redundantes; un extremo "
                   f"aislado llega a la cola {visibility:.0%} de las veces", rule, _JUDGEMENT, status,
                   " ".join(action) or "Ninguna.")


def label_evidence(authorised: bool, note: str) -> dict:
    return control("Resultado con casos revisados", "¿Los casos que el analista confirma están arriba en la cola?",
                   "autorizado por la compuerta 4.5" if authorised else note, "compuerta 4.5 autorizada", _TEST,
                   "verde" if authorised else "amarillo",
                   "Leer precisión en la cola con su IC." if authorised else
                   "Revisar la cola y una muestra al azar de igual tamaño; registrar el resultado de cada caso.")


def build(run_id: str, synthetic: bool, evidence: Mapping) -> dict:
    """Assemble the card. ``evidence`` keys are optional: what is absent is shown as not measured."""
    check, arm = evidence.get("default_check"), evidence.get("arm", "fusion_cauchy")
    stability, entities = evidence.get("stability") or {}, evidence.get("oot_entities", ())
    controls = [
        planted_detection(check, arm),
        _decision_control(check, "fusion_vs_single_detector",
                          ("Combinación frente a un solo detector", "¿Combinar detectores se justifica?"),
                          "Mantener la combinación."),
        _decision_control(check, "second_detector",
                          ("Modelo retador (benchmark)", "¿Un método más simple gana al VAE?"), "Mantener el VAE."),
        _decision_control(check, "fusion_univariate_tail",
                          ("Cobertura de extremos en una sola variable", "¿Falta el detector de cola por variable?"),
                          "Mantener la configuración actual.", on_switch="amarillo"),
        seed_stability("Isolation Forest", stability.get("iforest"), entities),
        seed_stability("VAE", stability.get("vae"), entities),
        temporal_stability(evidence.get("months")),
        latent_health(evidence.get("latent")),
        variable_dependence(evidence.get("variables")),
        label_evidence(bool(evidence.get("labels_authorised")), str(evidence.get("labels_note", "sin casos revisados"))),
    ]
    statuses = [c["status"] for c in controls]
    overall = next((s for s in ("rojo", "no medido", "amarillo") if s in statuses), "verde")
    return {"run_id": run_id, "synthetic": bool(synthetic), "status": overall, "controls": controls,
            "months": list(evidence.get("months") or [])}


def to_markdown(card: Mapping) -> str:
    origin = "sintéticos: mide el mecanismo, no el desempeño en el banco" if card["synthetic"] else "reales"
    lines = [f"# Tablero de validación: {card['status']}", "", f"Corrida `{card['run_id']}`. Datos {origin}.", "",
             "| Control | Pregunta | Valor | Umbral | Base del umbral | Estado | Acción |", "|---|---|---|---|---|---|---|"]
    keys = ("control", "question", "value", "threshold", "basis", "status", "action")
    lines += ["| " + " | ".join(str(c[k]).replace("|", "/") for k in keys) + " |" for c in card["controls"]]
    lines += ["", "Rojo y no medido bloquean la promoción a producción, salvo excepción escrita. Las bases "
              "\"criterio\" son convenciones declaradas, no pruebas."]
    return "\n".join(lines) + "\n"


def write(card: Mapping, out_dir: str) -> dict:
    os.makedirs(out_dir, exist_ok=True)
    out = {"json": os.path.join(out_dir, "validation_scorecard.json"),
           "md": os.path.join(out_dir, "validation_scorecard.md")}
    with open(out["json"], "w", encoding="utf-8") as fh:
        json.dump(card, fh, indent=2, ensure_ascii=False, default=str)
    with open(out["md"], "w", encoding="utf-8") as fh:
        fh.write(to_markdown(card))
    return out
