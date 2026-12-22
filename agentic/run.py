"""Prioritize the top 5% with the mixture of experts, on this machine only.

Inputs: top5_investigation.json (contract v3), agentic/config/prioridades.yaml and
configs/investigation_criteria.yaml (concept-to-column map).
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
from agentic.experts import EXPERTS, consult
from agentic.gate import FITS, LEVELS, judge, order
from agentic.local_guard import LocalOnly
from agentic.trace_view import LABELS, render
from src.evaluation.triage_results import read_strict_json
from src.utils.atomic_io import atomic_replace

ROOT = Path(__file__).resolve().parents[1]
PRIORITIES = ROOT / "agentic" / "config" / "prioridades.yaml"
CRITERIA = ROOT / "configs" / "investigation_criteria.yaml"
OUT = ROOT / "artifacts" / "reports" / "agent_decisions"
LOG = ROOT / "artifacts" / "agent_audit.jsonl"
STAGES = ("Verificar el top 5%", "Consultar a los expertos", "Ordenar la cola", "Validar y guardar", "Registrar la corrida")
QUEUE_COLUMNS = ("posicion", "marca", "case_id", "persona", "criticidad", "puntos", "accion", "tipologias", "agravantes",
                 "atenuantes", "revision_previa", "motivo")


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


def _check_experts(config: dict) -> None:
    named = set(config["expertos"]) | set(config["puntos_extra"])
    if named - set(EXPERTS):
        raise ValueError(f"unknown experts {sorted(named - set(EXPERTS))}; available: {sorted(EXPERTS)}")
    missing = {s["tipologia"] for s in config["expertos"].values()} - set(config["severidad"])
    if missing:
        raise ValueError(f"severidad has no value for {sorted(missing)}")


def _check_numbers(config: dict) -> None:
    cuts = [config["criticidad"][name] for name in LEVELS[:3]]
    fits = [config["ajuste"][name]["desde"] for name in FITS]
    if cuts != sorted(cuts, reverse=True) or fits != sorted(fits, reverse=True):
        raise ValueError("criticidad and ajuste cuts must go from the highest level to the lowest")
    weights = [s["peso"] for s in config["expertos"].values()] + list(config["puntos_extra"].values()) + [config["modelo_lenguaje"]["puntos"]]
    if type(config["tamano_cola"]) is not int or config["tamano_cola"] < 1 or min(weights) < 0:
        raise ValueError("tamano_cola must be a whole number from 1, and no weight may be negative")


def load_priorities(path: str | Path) -> dict:
    """The owner's priorities; a mistake stops the agent with the reason instead of changing the order silently."""
    config = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    try:
        _check_experts(config)
        _check_numbers(config)
    except (KeyError, TypeError) as error:
        raise ValueError(f"{Path(path).name}: missing or malformed setting ({error})") from error
    return config


def _narrative(judged: dict, opinions: dict, config: dict) -> str:
    """Facts of the experts that support the case, strongest first, in one line."""
    active = [n for n, s in config["expertos"].items() if s["activo"] and (opinions[n]["intensity"] or 0) >= config["ajuste"]["debil"]["desde"]]
    facts = [f"{LABELS[n]}: {opinions[n]['detail']}" for n in sorted(active, key=lambda n: -opinions[n]["intensity"])]
    if judged["criticality"] == "abstencion":
        return "Faltan abonos o haber en la ventana; no se interpreta como cero."
    return "; ".join(facts)[:850] + "." if facts else "Atípico para el modelo, sin señal de negocio."


def _decision(judged: dict, narrative: str, unknown: list) -> dict:
    kinds = [{"code": t["code"], "fit": t["fit"], "evidence": t["evidence"], "counter_evidence": []} for t in judged["typologies"][:3]]
    return {"case_id": judged["case_id"], "typologies": kinds, "aggravating": judged["aggravating"],
            "mitigating": judged["mitigating"], "criticality": judged["criticality"],
            "recommended_action": judged["recommended_action"], "missing_information": unknown, "narrative": narrative}


def _language_opinions(document: dict, config: dict, criteria: dict) -> dict:
    setting = config["modelo_lenguaje"]
    if not setting["activo"]:
        return {}
    from agentic.llm_expert import PROMPT, LocalModel, opinions

    return opinions(document, criteria["columns"], LocalModel(setting["archivo"]), PROMPT.read_text(encoding="utf-8"))


def decide(document: dict, config: dict, criteria: dict) -> list[dict]:
    """Every case in queue order with its opinions, points and contract-valid decision."""
    seasonal, by_id = set(criteria.get("seasonal_months", [])), {c["case_id"]: c for c in document["cases"]}
    opinions = {key: consult(case, criteria["columns"], seasonal, EXPERTS) for key, case in by_id.items()}
    for key, opinion in _language_opinions(document, config, criteria).items():
        opinions[key]["modelo_lenguaje"] = opinion
    queue = order([judge(case, opinions[key], config, seasonal) for key, case in by_id.items()])
    active = [name for name, setting in config["expertos"].items() if setting["activo"]]
    out = []
    for judged in queue:
        case, opinion = by_id[judged["case_id"]], opinions[judged["case_id"]]
        unknown = [f"{LABELS[n]}: {opinion[n]['detail']}" for n in active if opinion[n]["intensity"] is None]
        mark = "investigar este mes" if judged["position"] <= config["tamano_cola"] else "en reserva"
        out.append({**judged, "mark": mark, "entity_ref": case["entity_ref"], "review": case["review"]["label"],
                    "opinions": opinion, "decision": _decision(judged, _narrative(judged, opinion, config), unknown)})
    return out


def _queue_csv(queue: list[dict]) -> str:
    stream = io.StringIO()
    writer = csv.writer(stream)
    writer.writerow(QUEUE_COLUMNS)
    for item in queue:
        kinds = ", ".join(f"{t['code']} {t['fit']}" for t in item["typologies"])
        writer.writerow([item["position"], item["mark"], item["case_id"], item["entity_ref"], item["criticality"],
                         item["points"], item["recommended_action"], kinds, ", ".join(item["aggravating"]),
                         ", ".join(item["mitigating"]), item["review"], item["decision"]["narrative"]])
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


def _prompt_version(config: dict) -> str:
    if not config["modelo_lenguaje"]["activo"]:
        return "sin modelo de lenguaje"
    return f"experto_llm {audit.file_digest(ROOT / 'agentic/prompts/experto_llm.md')[:12]}"


def _store(folder: Path, document: dict, queue: list, config: dict) -> dict:
    response = {"run_id": document["run"]["run_id"], "batch_id": folder.name, "prompt_version": _prompt_version(config),
                "patterns_version": "patrones-0.1.0", "model": " + ".join([f"mezcla de expertos {config['version']}"]
                                     + [Path(config["modelo_lenguaje"]["archivo"]).name] * config["modelo_lenguaje"]["activo"]),
                "decisions": [item["decision"] for item in queue]}
    jsonschema.validate(response, read_strict_json(ROOT / "schemas" / "agent_decision.schema.json"))
    _write(folder / "decisiones.json", json.dumps(response, ensure_ascii=False, allow_nan=False, indent=1))
    _write(folder / "cola_priorizada.csv", _queue_csv(queue))
    return {name: audit.file_digest(folder / name) for name in ("decisiones.json", "cola_priorizada.csv")}


def _work(paths: dict, trace: dict, progress: _Progress, guard: LocalOnly) -> list[dict]:
    document = _verified(paths["top5"])
    config = load_priorities(paths["priorities"])
    criteria = yaml.safe_load(paths["criteria"].read_text(encoding="utf-8"))
    trace.update(run_id=document["run"]["run_id"], origin=document["run"]["data_origin"], config=config,
                 already_alerted=document["selection"].get("already_alerted_entities", 0))
    progress.done(0, f"{len(document['cases'])} casos")
    queue = decide(document, config, criteria)
    progress.done(1, f"{sum(s['activo'] for s in config['expertos'].values())} expertos activos")
    trace["queue"] = queue
    counts = {level: sum(item["criticality"] == level for item in queue) for level in LEVELS}
    progress.done(2, f"{counts['critica']} críticos, {counts['alta']} altos")
    digests = _store(paths["folder"], document, queue, config)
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
    return queue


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
            queue = _work(paths, trace, progress, guard)
        except Exception as error:
            progress.fail(error)
            raise
    return {"decisions": str(folder / "decisiones.json"), "queue_csv": str(folder / "cola_priorizada.csv"),
            "page": str(folder / "decisiones.html"), "cases": len(queue),
            "this_month": min(len(queue), trace["config"]["tamano_cola"]), "audit_seq": trace["record"]["seq"],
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
