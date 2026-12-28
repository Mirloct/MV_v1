"""Per-run model card (Mitchell et al., "Model Cards for Model Reporting", FAT* 2019).

Data sources / inputs: the Phase 11 report context built in ``main.run_pipeline``
and the per-run JSON evidence already written to the reports directory
(``real_data_default_check.json``, ``detector_comparison.json``,
``fusion_rule_review.json``, ``pattern_dominance_<model>.json``).
Created: 2026-11-30
Last modified: 2026-12-07
Changelog: 2026-11-30 — first version (architecture thread, gap analysis item 1).
2026-12-07 — 95% CIs over plantings next to chance; evidence older than this run is
ignored and named; links the run's generated ``datasheet.md``; new section
"Estado de la evidencia" marks real-data evidence that does not exist yet as pending
(ledger 9.8, 10.4, gate 4.5) instead of letting synthetic numbers stand in for it.

The existing "model cards" in ``report.py`` are metric tiles. This module writes
the documentation artifact: what the queue is for, what it must not be used for,
which data and split produced it, how well it does next to chance, where it is
blind, whether its scores drifted, where its labels came from, and whether the
evidence-backed defaults still held on this run's data (AGENTS.md rule 9).

Nothing here is measured afresh: every number is read from an artifact the run
already wrote (the CIs are t-intervals over the per-planting recalls stored in
``real_data_default_check.json``), and a missing or stale artifact is reported as
such, never filled in.
A run without ``model_card.md`` is not reportable (AGENTS.md, "Project contracts").
"""
from __future__ import annotations

import json
import os
from datetime import datetime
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
    "Estado de la evidencia",
    "Consideraciones éticas y advertencias",
)

#: Confidence level of the per-type recall intervals (t-interval over plantings).
CI_LEVEL = 0.95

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


def _parse_time(value: Any) -> Optional[datetime]:
    try:
        return datetime.fromisoformat(str(value))
    except ValueError:
        return None


def _is_stale(path: str, since: Optional[datetime]) -> bool:
    """True when ``path`` exists but was written before this run started.

    The reports directory is shared across runs, so a run that skipped a phase
    would otherwise cite the previous run's file as its own.
    """
    if since is None or not os.path.exists(path):
        return False
    return datetime.fromtimestamp(os.path.getmtime(path)) < since.replace(microsecond=0)


def collect_evidence(reports_dir: str, deliverable: str, since: Any = None) -> dict:
    """Load each evidence file the card cites; a missing, unreadable or stale file is None.

    ``since`` is the run's start time (ISO string or datetime); files older than it
    are listed under ``"_stale"`` and not read.
    """
    started = since if isinstance(since, datetime) else _parse_time(since) if since else None
    names = {**_EVIDENCE_FILES, "dominance": f"pattern_dominance_{deliverable}.json"}
    evidence: dict = {"_stale": []}
    for key, name in names.items():
        path = os.path.join(reports_dir, name)
        if _is_stale(path, started):
            evidence["_stale"].append(name)
            evidence[key] = None
        else:
            evidence[key] = _read_json(path)
    return evidence


def recall_intervals(check: Optional[dict], confidence: float = CI_LEVEL) -> dict:
    """``{arm: {type: {mean, ci_low, ci_high, n, above_chance}}}`` over the stored plantings.

    ``above_chance`` is True when the paired t-interval of (recall - chance) lies
    above zero, None when fewer than two finite plantings exist (no interval).
    """
    from src.evaluation.benchmark_stats import paired_comparison

    out: dict = {}
    for arm, per_type in _per_planting(check).items():
        for kind, pairs in per_type.items():
            values = [v for v, _ in pairs]
            chance = [c for _, c in pairs]
            try:
                level = paired_comparison(values, [0.0] * len(values), confidence)
                lift = paired_comparison(values, chance, confidence)
                cell = {"mean": level.mean_diff, "ci_low": level.ci_low, "ci_high": level.ci_high,
                        "n": level.n, "above_chance": bool(lift.ci_low > 0)}
            except ValueError:  # fewer than two finite plantings: no interval
                finite = [v for v in values if v == v]
                cell = {"mean": sum(finite) / len(finite) if finite else None, "ci_low": None,
                        "ci_high": None, "n": len(finite), "above_chance": None}
            out.setdefault(arm, {})[kind] = cell
    return out


def _per_planting(check: Optional[dict]) -> dict:
    """``{arm: {type: [(recall, chance), ...]}}`` from the check's ``runs``."""
    out: dict = {}
    for run in (check or {}).get("runs") or []:
        for arm, metrics in (run.get("arms") or {}).items():
            chance = metrics.get("chance_recall")
            for key, value in metrics.items():
                if key.startswith("recall_") and key != "recall_curve" and chance is not None:
                    out.setdefault(arm, {}).setdefault(key[len("recall_"):], []).append((value, chance))
    return out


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


def population_line(group: dict | None) -> str:
    """Who this run modelled: everyone, or one group of the ``groups:`` block."""
    if not group:
        return "todo el panel, sin separar por grupos."
    return (f"solo el grupo `{group['name']}` ({group['people']:,} de {group['people_total']:,} personas), por la "
            f"columna `{group['column']}`. Sus percentiles no se comparan con los de otro grupo.")


def _details(context: dict, deliverable: str, run_id: str) -> list:
    pre = context.get("preprocessing", {})
    return [f"- Corrida: `{run_id}`, generada {context.get('generated_at', '—')}.",
            f"- Población: {population_line(context.get('model_group'))}",
            f"- Entregable: cola P95 por persona del modelo `{deliverable}` sobre el bloque OOT.",
            f"- Modelos: {', '.join(sorted(context.get('models', {}))) or '—'}.",
            f"- Preprocesamiento: transformación `{_fmt(pre.get('numeric_transform'))}`, vista IF "
            f"`{_fmt(pre.get('iforest_numeric_view'))}`, umbral `{_fmt(pre.get('threshold_method'))}`."]


def _stale_lines(evidence: dict) -> list:
    stale = evidence.get("_stale") or []
    if not stale:
        return []
    return [f"- Evidencia ignorada por ser anterior a esta corrida (de otra corrida): "
            f"{', '.join(f'`{n}`' for n in stale)}."]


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
            f"- Ficha de datos de esta corrida (Gebru et al. 2021): {_datasheet_ref(context)}. "
            "Diseño: `docs/datasheets/`."]


def _datasheet_ref(context: dict) -> str:
    path = context.get("datasheet")
    return f"`{os.path.basename(path)}`" if path else "**no escrita** (ver `run_events.jsonl`)"


def _metrics(evidence: dict) -> list:
    check = evidence.get("default_check")
    if not check:
        return [_MISSING.format(name=_EVIDENCE_FILES["default_check"])]
    intervals = recall_intervals(check)
    lines = ["Recall por tipo de anomalía plantada (cola P95), azar = cuota de la cola. "
             f"{_fmt(check.get('n_plantings'))} plantaciones. Celdas: media e IC {CI_LEVEL:.0%} "
             "(t sobre plantaciones, sin ajuste por multiplicidad); `*` = el IC de (recall − azar) "
             "queda por encima de cero.", "",
             "| Brazo | Azar | " + " | ".join(_types(check)) + " | PR-AUC entidad |",
             "|---|---|" + "---|" * (len(_types(check)) + 1)]
    for arm, m in check.get("summary", {}).items():
        cells = " | ".join(_cell(m.get(f"recall_{t}"), intervals.get(arm, {}).get(t)) for t in _types(check))
        lines.append(f"| {arm} | {_fmt(m.get('chance_recall'))} | {cells} | {_fmt(m.get('entity_pr_auc'))} |")
    lines.extend(_comparison_lines(evidence.get("detector_comparison")))
    return lines


def _cell(mean: Any, interval: Optional[dict]) -> str:
    if not interval or interval.get("ci_low") is None:
        return _fmt(mean)
    star = "*" if interval["above_chance"] else ""
    return f"{_fmt(mean)}{star} [{interval['ci_low']:.3f}, {interval['ci_high']:.3f}]"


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
        lines.append(f"- Compuerta 4.5: {_fmt(gate.get('decision', gate.get('status')))}"
                     f" (nivel {_fmt(gate.get('level'))}; autoriza retadores supervisados: "
                     f"{_fmt(gate.get('supervised_challengers_allowed'))}).")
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


def _real_check_status(evidence: dict, synthetic: bool) -> str:
    if synthetic:
        return "pendiente: esta corrida es sintética (ledger 9.8 sigue abierto)"
    return "hecho en esta corrida" if evidence.get("default_check") else "pendiente: falta en esta corrida"


def _label_status(context: dict) -> str:
    supervision = context.get("event_supervision") or {}
    gate = supervision.get("gate") or {}
    if gate.get("supervised_challengers_allowed"):
        return "hecho: la compuerta 4.5 autoriza las etiquetas revisadas"
    return f"pendiente: etiquetas `{_fmt(supervision.get('status', 'no ejecutado'))}`, la compuerta 4.5 no autoriza"


def _owner_sheet_status(context: dict, synthetic: bool) -> str:
    if synthetic:
        return "no aplica (panel sintético; ficha del generador en `docs/datasheets/`)"
    sheet = context.get("owner_datasheet")
    return f"hecho: `{sheet}`" if sheet else "pendiente: ficha sin llenar (ledger 10.4)"


def evidence_status(context: dict, evidence: dict, synthetic: bool) -> dict:
    """What deployment evidence this run has; anything not measured on real data is pending."""
    return {"Chequeo plantado en datos reales (9.8)": _real_check_status(evidence, synthetic),
            "Resultado con etiquetas revisadas (compuerta 4.5)": _label_status(context),
            "Datasheet de esta corrida": "hecho" if context.get("datasheet") else "pendiente: no se escribió",
            "Ficha del mart llenada por su dueño (10.4)": _owner_sheet_status(context, synthetic)}


def _status_lines(context: dict, evidence: dict, synthetic: bool) -> list:
    status = evidence_status(context, evidence, synthetic)
    pending = [k for k, v in status.items() if v.startswith("pendiente")]
    head = ("**Evidencia de despliegue: PENDIENTE.** Las métricas de esta tarjeta no describen el "
            "desempeño en el mart real hasta que estos puntos estén hechos." if pending else
            "Evidencia de despliegue completa para esta corrida.")
    return [head, "", "| Evidencia | Estado |", "|---|---|"] + [f"| {k} | {v} |" for k, v in status.items()]


_ETHICS = ["- La cola concentra atención humana: un patrón dominante puede ocultar otros (ver dominancia).",
           "- Un falso positivo expone a una persona a revisión; la justificación del analista es obligatoria.",
           "- Ningún default se cambia automáticamente: un cambio es una recomendación con su evidencia."]


def render_model_card(context: dict, evidence: dict, *, deliverable: str, run_id: str,
                      synthetic: bool) -> str:
    """The card as Markdown; every section of ``REQUIRED_SECTIONS`` appears, in order."""
    bodies = (_details(context, deliverable, run_id) + _stale_lines(evidence), _INTENDED, _OUT_OF_SCOPE,
              _data(context, synthetic), _metrics(evidence), _blind_spot_lines(evidence),
              _drift_lines(context, deliverable, evidence), _label_lines(context, synthetic),
              _default_lines(evidence), _status_lines(context, evidence, synthetic), _ETHICS)
    header = (f"# Model card — corrida `{run_id}`\n\nFormato: Mitchell et al., *Model Cards for Model "
              "Reporting*, FAT* 2019. Todos los valores provienen de artefactos de esta corrida.\n")
    return header + "\n" + "\n".join(_section(t, b) for t, b in zip(REQUIRED_SECTIONS, bodies))


def write_model_card(context: dict, reports_dir: str, *, deliverable: str, run_id: str,
                     synthetic: bool) -> str:
    """Write ``model_card.md`` into ``reports_dir`` and return its absolute path."""
    evidence = collect_evidence(reports_dir, deliverable, since=context.get("generated_at"))
    text = render_model_card(context, evidence, deliverable=deliverable, run_id=run_id, synthetic=synthetic)
    path = os.path.join(reports_dir, MODEL_CARD_NAME)
    os.makedirs(reports_dir, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(text)
    return os.path.abspath(path)
