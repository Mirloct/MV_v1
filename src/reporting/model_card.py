"""Per-run model card (Mitchell et al., "Model Cards for Model Reporting", FAT* 2019).

Data sources / inputs: the Phase 11 report context built in ``main.run_pipeline``
and the per-run JSON evidence already written to the reports directory
(``real_data_default_check.json``, ``detector_comparison.json``,
``fusion_rule_review.json``, ``pattern_dominance_<model>.json``).
Created: 2026-11-30
Last modified: 2026-11-30
Changelog: 2026-11-30 — first version (architecture thread, gap analysis item 1).

The existing "model cards" in ``report.py`` are metric tiles. This module writes
the documentation artifact: what the queue is for, what it must not be used for,
which data and split produced it, how well it does next to chance, where it is
blind, whether its scores drifted, where its labels came from, and whether the
evidence-backed defaults still held on this run's data (AGENTS.md rule 9).

Nothing here is computed afresh: every number is read from an artifact the run
already wrote, and a missing artifact is reported as missing, never filled in.
A run without ``model_card.md`` is not reportable (AGENTS.md, "Project contracts").
"""
from __future__ import annotations

import json
import os
from typing import Any, Optional

MODEL_CARD_NAME = "model_card.md"

#: Sections every card must contain, in order (Mitchell et al. 2019 plus the
#: project-specific evidence the gap analysis asked for). Tests pin this list.
REQUIRED_SECTIONS = (
    "Detalles del modelo",
    "Uso previsto",
    "Usos fuera de alcance",
    "Datos y partición",
    "Métricas frente al azar y a una línea base",
    "Puntos ciegos conocidos",
    "Deriva (drift)",
    "Procedencia de etiquetas",
    "Estado de la verificación de defaults",
    "Consideraciones éticas y advertencias",
)

#: A planted type whose recall is at most this multiple of chance is reported as
#: a blind spot. Two is a conservative "not distinguishable from a random queue"
#: line at the plantings' sample size; the exact CIs are in the default check.
BLIND_SPOT_CHANCE_FACTOR = 2.0

_MISSING = "No disponible en esta corrida: falta `{name}`."

_EVIDENCE_FILES = {
    "default_check": "real_data_default_check.json",
    "detector_comparison": "detector_comparison.json",
    "fusion_review": "fusion_rule_review.json",
}


def _read_json(path: str) -> Optional[dict]:
    try:
        with open(path, encoding="utf-8") as fh:
            value = json.load(fh)
    except (OSError, ValueError):
        return None
    return value if isinstance(value, dict) else None


def collect_evidence(reports_dir: str, deliverable: str) -> dict:
    """Load each evidence file the card cites; a missing or unreadable file is None."""
    evidence = {key: _read_json(os.path.join(reports_dir, name)) for key, name in _EVIDENCE_FILES.items()}
    evidence["dominance"] = _read_json(os.path.join(reports_dir, f"pattern_dominance_{deliverable}.json"))
    return evidence


def blind_spots(summary: Optional[dict], factor: float = BLIND_SPOT_CHANCE_FACTOR) -> dict:
    """``{arm: [anomaly types whose planted recall <= factor x chance]}`` from the default check."""
    spots: dict = {}
    for arm, metrics in (summary or {}).items():
        chance = metrics.get("chance_recall")
        if not chance:
            continue
        spots[arm] = sorted(key[len("recall_"):] for key, value in metrics.items()
                            if key.startswith("recall_") and value <= factor * chance)
    return spots


def _fmt(value: Any) -> str:
    if isinstance(value, float):
        return f"{value:.3f}"
    return "—" if value is None else str(value)


def _section(title: str, lines: list) -> str:
    return f"## {title}\n\n" + "\n".join(lines) + "\n"


def _details(context: dict, deliverable: str, run_id: str) -> list:
    pre = context.get("preprocessing", {})
    return [f"- Corrida: `{run_id}`, generada {context.get('generated_at', '—')}.",
            f"- Entregable: cola P95 por persona del modelo `{deliverable}` sobre el bloque OOT.",
            f"- Modelos: {', '.join(sorted(context.get('models', {}))) or '—'}.",
            f"- Preprocesamiento: transformación `{_fmt(pre.get('numeric_transform'))}`, vista IF "
            f"`{_fmt(pre.get('iforest_numeric_view'))}`, umbral `{_fmt(pre.get('threshold_method'))}`."]


_INTENDED = ["- Priorizar personas para revisión humana (cola de triaje) dentro de la capacidad P95.",
             "- Una puntuación alta significa *inusual frente a la historia y a la población*, "
             "no *fraude*: la decisión es siempre del analista."]

_OUT_OF_SCOPE = ["- Usarlo como veredicto de fraude, sanción, bloqueo automático o calificación de personas.",
                 "- Comparar percentiles entre corridas con distinta población OOT (segunda pasada, otro mart).",
                 "- Aplicarlo a datos fuera de la ventana y del esquema descritos abajo sin reentrenar.",
                 "- Leer las anomalías sintéticas plantadas como tasa operativa de detección de fraude real."]


def _data(context: dict, synthetic: bool) -> list:
    data = context.get("dataset", {})
    origin = "sintéticos (generador del proyecto)" if synthetic else "reales (mart de entrada)"
    return [f"- Datos {origin}: {_fmt(data.get('rows'))} filas, {_fmt(data.get('entities'))} personas, "
            f"{_fmt(data.get('periods'))} periodos, {_fmt(data.get('features'))} variables de modelo.",
            f"- Partición cronológica: {_fmt(data.get('split'))}.",
            f"- Filas: entrenamiento {_fmt(data.get('train_rows'))}, validación {_fmt(data.get('val_rows'))}, "
            f"prueba {_fmt(data.get('test_rows'))}, OOT {_fmt(data.get('oot_rows'))} "
            f"(periodo OOT {_fmt(data.get('oot_period'))}).",
            "- Ficha de datos: `docs/datasheets/` (plantilla del mart real y ficha del generador sintético)."]


def _metrics(evidence: dict) -> list:
    check = evidence.get("default_check")
    if not check:
        return [_MISSING.format(name=_EVIDENCE_FILES["default_check"])]
    lines = ["Recall por tipo de anomalía plantada (cola P95), azar = cuota de la cola. "
             f"{_fmt(check.get('n_plantings'))} plantaciones; IC en `real_data_default_check.json`.", "",
             "| Brazo | Azar | " + " | ".join(_types(check)) + " | PR-AUC entidad |",
             "|---|---|" + "---|" * (len(_types(check)) + 1)]
    for arm, m in check.get("summary", {}).items():
        cells = " | ".join(_fmt(m.get(f"recall_{t}")) for t in _types(check))
        lines.append(f"| {arm} | {_fmt(m.get('chance_recall'))} | {cells} | {_fmt(m.get('entity_pr_auc'))} |")
    lines.extend(_comparison_lines(evidence.get("detector_comparison")))
    return lines


def _types(check: dict) -> list:
    first = next(iter(check.get("summary", {}).values()), {})
    return [key[len("recall_"):] for key in first if key.startswith("recall_")]


def _comparison_lines(comparison: Optional[dict]) -> list:
    if not comparison:
        return ["", _MISSING.format(name=_EVIDENCE_FILES["detector_comparison"])]
    rec = comparison.get("recommendation", {})
    return ["", f"Comparación de detectores (base: {_fmt(rec.get('basis'))}): "
                f"recomienda `{_fmt(rec.get('choice'))}`. {_fmt(rec.get('why'))}"]


def _blind_spot_lines(evidence: dict) -> list:
    check = evidence.get("default_check")
    if not check:
        return [_MISSING.format(name=_EVIDENCE_FILES["default_check"])]
    lines = [f"Tipos con recall <= {BLIND_SPOT_CHANCE_FACTOR:g}x el azar (indistinguibles de una cola aleatoria):"]
    for arm, types in blind_spots(check.get("summary")).items():
        lines.append(f"- `{arm}`: {', '.join(types) if types else 'ninguno'}")
    if check.get("contextual"):
        lines.append(f"- Contextual: {check['contextual']}.")
    lines.append(f"- Límite: {_fmt(check.get('limit'))}")
    return lines


def _drift_lines(context: dict, deliverable: str, evidence: dict) -> list:
    params = context.get("models", {}).get(deliverable, {}).get("best_params", {}) or {}
    verdicts = params.get("oot_exceedance_verdict")
    lines = []
    if verdicts:
        for name, v in verdicts.items():
            lines.append(f"- `{name}`: {_fmt(v.get('status'))} (cuota OOT sobre P95 de validación "
                         f"{_fmt(v.get('share'))}, esperado {_fmt(v.get('expected'))}, intervalo de "
                         f"no-alarma {_fmt(v.get('ci_low'))}–{_fmt(v.get('ci_high'))}, "
                         f"{_fmt(v.get('n_effective'))} filas efectivas).")
    else:
        lines.append("- Veredicto de excedencia OOT: no disponible (sin fusión o sin bloque OOT).")
    dominance = evidence.get("dominance")
    lines.append(f"- Dominancia de patrón en la cola: {_fmt((dominance or {}).get('status'))}. "
                 f"{_fmt((dominance or {}).get('reason'))}")
    return lines


def _label_lines(context: dict, synthetic: bool) -> list:
    supervision = context.get("event_supervision") or {}
    lines = [f"- Etiquetas revisadas: {_fmt(supervision.get('status', 'no ejecutado'))}; "
             f"fuente {_fmt(supervision.get('source_path'))}."]
    gate = supervision.get("gate") or {}
    if gate:
        lines.append(f"- Compuerta 4.5: {_fmt(gate.get('decision', gate.get('status')))}.")
    if synthetic:
        lines.append("- Verdad de terreno sintética: solo para evaluación del mecanismo, nunca para tuning.")
    return lines


def _default_lines(evidence: dict) -> list:
    lines = []
    for key, decision in ((evidence.get("default_check") or {}).get("decisions") or {}).items():
        lines.append(f"- `{key}`: {_fmt(decision.get('verdict'))} (referencia `{_fmt(decision.get('reference'))}`). "
                     f"{_fmt(decision.get('why'))}")
    review = (evidence.get("fusion_review") or {}).get("recommendation")
    if review:
        lines.append(f"- Regla de fusión: {_fmt(review.get('action'))} `{_fmt(review.get('recommended'))}` "
                     f"(evidencia {_fmt(review.get('evidence'))}). {_fmt(review.get('why'))}")
    return lines or [_MISSING.format(name=", ".join(_EVIDENCE_FILES.values()))]


_ETHICS = ["- La cola concentra atención humana: un patrón dominante puede ocultar otros (ver dominancia).",
           "- Un falso positivo expone a una persona a revisión; la justificación del analista es obligatoria.",
           "- Ningún default se cambia automáticamente: un cambio es una recomendación con su evidencia."]


def render_model_card(context: dict, evidence: dict, *, deliverable: str, run_id: str,
                      synthetic: bool) -> str:
    """The card as Markdown; every section of ``REQUIRED_SECTIONS`` appears, in order."""
    bodies = (_details(context, deliverable, run_id), _INTENDED, _OUT_OF_SCOPE, _data(context, synthetic),
              _metrics(evidence), _blind_spot_lines(evidence), _drift_lines(context, deliverable, evidence),
              _label_lines(context, synthetic), _default_lines(evidence), _ETHICS)
    header = (f"# Model card — corrida `{run_id}`\n\nFormato: Mitchell et al., *Model Cards for Model "
              "Reporting*, FAT* 2019. Todos los valores provienen de artefactos de esta corrida.\n")
    return header + "\n" + "\n".join(_section(t, b) for t, b in zip(REQUIRED_SECTIONS, bodies))


def write_model_card(context: dict, reports_dir: str, *, deliverable: str, run_id: str,
                     synthetic: bool) -> str:
    """Write ``model_card.md`` into ``reports_dir`` and return its absolute path."""
    evidence = collect_evidence(reports_dir, deliverable)
    text = render_model_card(context, evidence, deliverable=deliverable, run_id=run_id, synthetic=synthetic)
    path = os.path.join(reports_dir, MODEL_CARD_NAME)
    os.makedirs(reports_dir, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(text)
    return os.path.abspath(path)
