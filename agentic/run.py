"""Prioritize the top 5% with the mixture of experts, on this machine only.

Inputs: top5_investigation.json (contract v3), agentic/config/prioridades.yaml and
configs/investigation_criteria.yaml (months with a legal bonus).
Created: 2026-12-22

Writes decisiones.json, cola_priorizada.csv and decisiones.html to a new attempt folder and adds one line
to the hash-chained log. main.py calls it before the dashboards; to repeat it with other weights:

    python -m agentic.run --top5 artifacts/reports/top5_investigation/<run_id>/top5_investigation.json
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import os
import platform
import tempfile
from pathlib import Path

import jsonschema
import numpy as np
import yaml

from agentic import audit
from agentic.experts import STRONG, measure, opinion, strength
from agentic.gate import ACTIONS, CONFIRMED, LEVELS, level, order, points
from agentic.indicators import summarize
from agentic.local_guard import LocalOnly
from agentic.priorities import PRIORITIES, ROOT, load_priorities, missing_columns, variables_for
from agentic.trace_view import LABELS, render
from src.evaluation.triage_results import read_strict_json
from src.utils.atomic_io import atomic_replace

CRITERIA = ROOT / "configs" / "investigation_criteria.yaml"
OUT = ROOT / "artifacts" / "reports" / "agent_decisions"
LOG = ROOT / "artifacts" / "agent_audit.jsonl"
STAGES = ("Verificar el top 5%", "Leer tus variables y consultar a los expertos", "Ordenar la cola", "Validar y guardar", "Registrar la corrida")
QUEUE_COLUMNS = ("posicion", "marca", "case_id", "persona", "criticidad", "puntos", "accion", "revision_previa",
                 "motivo")


def _write(path: Path, text: str) -> None:
    handle, temporary = tempfile.mkstemp(prefix=".agent-", dir=path.parent)
    with os.fdopen(handle, "w", encoding="utf-8", newline="") as stream:
        stream.write(text)
    atomic_replace(temporary, str(path))


def _attempt_dir(out_root: Path, run_id: str) -> Path:
    base = out_root / run_id
    base.mkdir(parents=True, exist_ok=True)
    target = base / f"attempt_{1 + max([int(p.name[8:]) for p in base.glob('attempt_[0-9]*')], default=0):04d}"
    target.mkdir()
    return target


def _amount(value: float) -> str:
    return f"{value:,.0f}" if abs(value) >= 100 or value == int(value) else f"{value:.1f}" if abs(value) >= 1 else f"{value:.2g}"


def _fact(variable: dict, reading: dict) -> str:
    if reading["siempre_arriba"]:
        return f"{variable['nombre']} en {', '.join(reading['meses_arriba'][-3:])}: siempre arriba"
    before = "" if reading["antes"] is None else f", antes {_amount(reading['antes'])}"
    return f"{variable['nombre']}: {_amount(reading['ahora'])}{before}"


def _narrative(readings: list[dict], variables: list[dict], level: str) -> str:
    """The owner's variables that moved, most important first, in one line."""
    if level == "abstencion":
        return "Faltan datos en tus variables de importancia alta; no se interpreta como cero."
    moved = [(v, r) for v, r in zip(variables, readings) if r["siempre_arriba"] or strength(r) >= STRONG]
    strong = [_fact(v, r) for v, r in moved if v["importancia"] != "baja" or r["siempre_arriba"]]
    low = [_fact(v, r) for v, r in moved if v["importancia"] == "baja" and not r["siempre_arriba"]]
    if strong:
        return ("; ".join(strong) + ".")[:850]
    if low:
        return ("Solo se mueven variables de importancia baja. " + "; ".join(low) + ".")[:850]
    return "Atípico para el modelo, pero ninguna de tus variables se sale de lo normal."


def _decision(case_id: str, level: str, narrative: str, unknown: list) -> dict:
    return {"case_id": case_id, "typologies": [], "aggravating": [], "mitigating": [], "criticality": level,
            "recommended_action": ACTIONS[level], "missing_information": unknown, "narrative": narrative}


def _ask_models(cases: list[dict], chosen: list[str], variables: list[dict], config: dict, tell) -> tuple[dict, dict, list]:
    """Urgency of the chosen cases from each language model on this machine; one that cannot load is reported, not fatal."""
    if not config["modelos_lenguaje"] or not chosen:
        return {}, {}, []
    from agentic.llm_expert import PROMPT, LocalModel, case_tables, instructions, urgency

    whole = case_tables(cases, variables)
    tables, text = {key: whole[key] for key in chosen}, instructions(PROMPT.read_text(encoding="utf-8"), variables)
    answers, seconds, absent = {}, {}, []
    for setting in config["modelos_lenguaje"]:
        try:
            model = LocalModel(ROOT / "agentic" / "modelos" / setting["archivo"])
        except (ValueError, ImportError) as error:
            absent.append(f"{setting['nombre']}: {error}")
            continue
        answers[setting["nombre"]], seconds[setting["nombre"]] = urgency(
            tables, model, text, lambda n, name=setting["nombre"]: tell(f"{name}: {n} de {len(tables)} casos leídos"))
        del model
    return answers, seconds, absent


def _judge(case: dict, readings: list, variables: list, weights: dict, config: dict, answers: dict) -> dict:
    opinions = {name: opinion(readings, variables, config["importancia"], name) for name in config["expertos"]}
    opinions.update({name: values.get(case["case_id"]) for name, values in answers.items()})
    total = points(opinions, weights)
    grade = level(readings, variables, total, config["criticidad"])
    unknown = [f"{v['nombre']}: sin dato" for v, r in zip(variables, readings) if r["nivel"] is None]
    return {"case_id": case["case_id"], "entity_ref": case["entity_ref"], "criticality": grade, "points": total, "opinions": opinions,
            "read_by_models": any(case["case_id"] in values for values in answers.values()), "readings": readings, "confirmed": case["review"]["state"] in CONFIRMED, "review_state": case["review"]["state"],
            "review": case["review"]["label"], "detectors": {k: s["percentile"] for k, s in case["scores"].items() if s},
            "combined_percentile": case["scores"]["combined"]["percentile"],
            "decision": _decision(case["case_id"], grade, _narrative(readings, variables, grade), unknown)}


def _mark(item: dict, size: int) -> str:
    return "investigar este mes" if item["position"] <= size or item["criticality"] == "critica" else "en reserva"


def decide(document: dict, config: dict, seasonal: set, tell=lambda text: None) -> dict:
    """The ordered queue with every opinion, and how each expert behaved.

    The owner's variables order the whole queue first; the language models, far slower, read only its first cases.
    """
    cases, variables = document["cases"], variables_for(config, document["run"]["data_origin"])
    absent_columns = missing_columns(cases, variables)
    readings = measure(cases, variables, seasonal)
    first = order([_judge(case, readings[case["case_id"]], variables, config["expertos"], config, {}) for case in cases])
    chosen = [item["case_id"] for item in first[:config["casos_por_modelo"]]]
    answers, seconds, absent_models = _ask_models(cases, chosen, variables, config, tell)
    weights = {**config["expertos"], **{m["nombre"]: m["peso"] for m in config["modelos_lenguaje"] if m["nombre"] in answers}}
    queue = order([_judge(case, readings[case["case_id"]], variables, weights, config, answers) for case in cases])
    queue = [{**item, "mark": _mark(item, config["tamano_cola"])} for item in queue]
    return {"queue": queue, "variables": variables, "weights": weights, "missing_columns": absent_columns, "missing_models": absent_models,
            "indicators": summarize(queue, variables, weights, config["tamano_cola"], seconds)}


def _queue_csv(queue: list[dict], names: list[str]) -> str:
    stream = io.StringIO()
    writer = csv.writer(stream)
    writer.writerow([*QUEUE_COLUMNS, *names])
    for item in queue:
        opinions = ["" if item["opinions"][n] is None else round(item["opinions"][n], 3) for n in names]
        writer.writerow([item["position"], item["mark"], item["case_id"], item["entity_ref"], item["criticality"], item["points"],
                         item["decision"]["recommended_action"], item["review"], item["decision"]["narrative"], *opinions])
    return "\ufeff" + stream.getvalue()


class _Progress:
    """The page, rewritten at every stage so an open browser follows the run."""

    def __init__(self, page: Path, trace: dict):
        self.page, self.trace = page, trace
        trace["stages"] = [{"name": n, "state": "pending", "detail": ""} for n in STAGES]
        trace["stages"][0]["state"] = "running"
        self.save()

    def done(self, index: int, detail: str) -> None:
        self.trace["stages"][index].update(state="done", detail=detail)
        if index + 1 < len(STAGES):
            self.trace["stages"][index + 1]["state"] = "running"
        self.save()

    def tell(self, detail: str) -> None:
        """What the running stage is doing, for the stages that take minutes."""
        next(stage for stage in self.trace["stages"] if stage["state"] == "running")["detail"] = detail
        self.save()

    def fail(self, error: Exception) -> None:
        for stage in self.trace["stages"]:
            if stage["state"] == "running":
                stage.update(state="failed", detail=f"{type(error).__name__}: {error}")
        self.trace["status"] = "failed"
        self.save()

    def save(self) -> None:
        _write(self.page, render(self.trace))


def _verified(top5: Path) -> dict:
    document = read_strict_json(top5)
    jsonschema.validate(document, read_strict_json(ROOT / "schemas" / "top5_investigation.schema.json"))
    return document


def _store(folder: Path, document: dict, result: dict, config: dict) -> dict:
    models = [name for name in result["weights"] if name not in config["expertos"]]
    prompt = f"experto_llm {audit.file_digest(ROOT / 'agentic/prompts/experto_llm.md')[:12]}" if models else "sin modelo de lenguaje"
    response = {"run_id": document["run"]["run_id"], "batch_id": folder.name, "prompt_version": prompt,
                "patterns_version": f"prioridades {config['version']}", "model": " + ".join(result["weights"]),
                "decisions": [item["decision"] for item in result["queue"]]}
    jsonschema.validate(response, read_strict_json(ROOT / "schemas" / "agent_decision.schema.json"))
    texts = {"decisiones.json": response, "indicadores.json": {**result["indicators"], "missing_models": result["missing_models"]}}
    for name, content in texts.items():
        _write(folder / name, json.dumps(content, ensure_ascii=False, allow_nan=False, indent=1))
    _write(folder / "cola_priorizada.csv", _queue_csv(result["queue"], list(result["weights"])))
    return {name: audit.file_digest(folder / name) for name in (*texts, "cola_priorizada.csv")}


def _work(paths: dict, trace: dict, progress: _Progress, guard: LocalOnly) -> dict:
    document = _verified(paths["top5"])
    config = load_priorities(paths["priorities"])
    seasonal = set(yaml.safe_load(paths["criteria"].read_text(encoding="utf-8")).get("seasonal_months", []))
    trace.update(run_id=document["run"]["run_id"], origin=document["run"]["data_origin"], config=config,
                 already_alerted=document["selection"].get("already_alerted_entities", 0))
    progress.done(0, f"{len(document['cases'])} casos")
    result = decide(document, config, seasonal, progress.tell)
    trace.update(result)
    progress.done(1, f"{len(result['variables'])} variables, {len(result['weights'])} expertos")
    counts = {name: sum(item["criticality"] == name for item in result["queue"]) for name in LEVELS}
    progress.done(2, f"{counts['critica']} siempre arriba, {counts['alta']} de criticidad alta")
    digests = _store(paths["folder"], document, result, config)
    progress.done(3, "Contrato válido")
    guard.assert_clean()
    trace["network"] = guard.summary()
    trace["record"] = audit.append_run(paths["log"], {
        "run_id": trace["run_id"], "attempt": paths["folder"].name, "top5_sha256": audit.file_digest(paths["top5"]),
        "priorities_sha256": audit.file_digest(paths["priorities"]), "criteria_sha256": audit.file_digest(paths["criteria"]),
        "agent_code_sha256": audit.code_digest(), "outputs_sha256": digests, "counts": counts, "network": trace["network"],
        "versions": {"python": platform.python_version(), "numpy": np.__version__}})
    trace["status"] = "done"
    progress.done(4, f"Registro n.º {trace['record']['seq']}")
    return result


def prioritize(*, top5_path: str, priorities_path: str | Path = PRIORITIES, criteria_path: str | Path = CRITERIA,
               out_root: str | Path = OUT, log_path: str | Path = LOG) -> dict:
    """Order the cases of one run. Any contract, configuration or network problem raises and is shown on the page."""
    top5 = Path(top5_path)
    run_id = read_strict_json(top5)["run"]["run_id"]
    folder = _attempt_dir(Path(out_root), run_id)
    trace = {"run_id": run_id, "attempt": folder.name, "status": "running", "queue": []}
    progress = _Progress(folder / "decisiones.html", trace)
    paths = {"top5": top5, "priorities": Path(priorities_path), "criteria": Path(criteria_path), "folder": folder,
             "log": Path(log_path)}
    with LocalOnly() as guard:
        try:
            result = _work(paths, trace, progress, guard)
        except Exception as error:
            progress.fail(error)
            raise
    queue = result["queue"]
    return {"decisions": str(folder / "decisiones.json"), "queue_csv": str(folder / "cola_priorizada.csv"),
            "page": str(folder / "decisiones.html"), "indicators": str(folder / "indicadores.json"), "cases": len(queue),
            "this_month": sum(i["mark"] == "investigar este mes" for i in queue), "audit_seq": trace["record"]["seq"],
            "missing_models": result["missing_models"],
            "queue": [{"case_id": i["case_id"], "note": {"criticality": i["criticality"], "why": i["decision"]["narrative"],
                                                          "label": f"{LABELS[i['criticality']]}, {i['mark']}"}} for i in queue]}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--top5", required=True)
    parser.add_argument("--priorities", default=str(PRIORITIES))
    args = parser.parse_args(argv)
    result = prioritize(top5_path=args.top5, priorities_path=args.priorities)
    print(json.dumps({k: v for k, v in result.items() if k != "queue"}, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
