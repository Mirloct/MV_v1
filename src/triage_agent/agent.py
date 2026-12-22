"""Run the local triage agent: verify, gather, rank, decide, word, validate, record.

Inputs: frozen P95 package (cases.json beside its manifest), policy JSON, field dictionary JSON.
Created: 2026-12-22

Writes ``decisions.json`` (the contract scripts/build_triaged_dashboard.py reads), ``trace.json`` and
``decision_trace.html`` to a new attempt folder. It never publishes the operational dashboard.
"""
from __future__ import annotations

import json
import os
import platform
import tempfile
from pathlib import Path

import numpy as np

from src.evaluation.triage_results import read_strict_json, validate_decisions, verified_package
from src.triage_agent import audit
from src.triage_agent.decide import decide, rank_cases
from src.triage_agent.experts import business_mappings
from src.triage_agent.local_guard import LocalOnly
from src.triage_agent.narrator import LocalNarrator
from src.triage_agent.ranking import DRAWS
from src.triage_agent.trace_view import render
from src.utils.atomic_io import atomic_replace

ROOT = Path(__file__).resolve().parents[2]
STAGES = ("Verificar el paquete", "Reunir evidencia y ordenar", "Decidir según la política",
          "Redactar justificaciones", "Validar el contrato", "Registrar la corrida")
NARRATION_REFRESH = 5  # narrated cases between two page updates
VALIDATION_TEXT = {"validated_shadow": "Contrato válido, sin publicar", "validated_review": "Contrato válido, listo para publicar"}
DISCLAIMER = " No es un veredicto; decide una persona."


def _write(path: Path, text: str) -> None:
    handle, temporary = tempfile.mkstemp(prefix=".agent-", dir=path.parent)
    with os.fdopen(handle, "w", encoding="utf-8") as stream:
        stream.write(text)
    atomic_replace(temporary, str(path))


def _attempt_dir(out_root: Path, run_id: str) -> Path:
    base = out_root / run_id
    base.mkdir(parents=True, exist_ok=True)
    number = 1 + max([int(p.name[8:]) for p in base.glob("attempt_[0-9]*")], default=0)
    target = base / f"attempt_{number:04d}"
    target.mkdir()
    return target


class Progress:
    """The trace page, rewritten at every step so an open browser follows the run."""

    def __init__(self, page: Path, trace: dict):
        self.page, self.trace = page, trace
        trace["stages"] = [{"name": name, "state": "pending", "detail": ""} for name in STAGES]

    def step(self, index: int, detail: str = "", state: str = "done") -> None:
        self.trace["stages"][index].update(state=state, detail=detail)
        following = index + 1
        if state == "done" and following < len(STAGES):
            self.trace["stages"][following]["state"] = "running"
        self.save()

    def fail(self, error: Exception) -> None:
        for stage in self.trace["stages"]:
            if stage["state"] == "running":
                stage.update(state="failed", detail=f"{type(error).__name__}: {error}")
        self.trace["status"] = "failed"
        self.save()

    def save(self) -> None:
        _write(self.page, render(self.trace))


def _narrate(decisions: list, narrator: LocalNarrator | None, progress: Progress) -> dict:
    """Word the selected cases with the local model when there is one; count what each guardrail did."""
    counts: dict = {}
    targets = [d for d in decisions if d["selected_for_review"]]
    for done, decision in enumerate(targets, 1):
        if narrator is not None:
            decision["justification"], status = narrator.rewrite(decision["justification"])
            counts[status] = counts.get(status, 0) + 1
            if done % NARRATION_REFRESH == 0:
                progress.step(3, f"{done} de {len(targets)}", state="running")
        decision["justification"] += DISCLAIMER
    return counts


def _narration_detail(narrator, counts: dict) -> str:
    if narrator is None:
        return "Texto determinista, sin modelo de lenguaje"
    kept = sum(n for status, n in counts.items() if status != "model")
    return f"{narrator.model}: {counts.get('model', 0)} redactadas, {kept} con texto determinista"


def _record(paths: dict, policy: dict, dictionary: dict, response: dict, trace: dict, narrator, seed: int) -> dict:
    return {"run_id": response["run_id"], "attempt": paths["dir"].name, "policy_version": policy["policy_version"],
            "policy_status": f"{policy['status']}/{policy['mode']}",
            "manifest_sha256": audit.file_digest(paths["manifest"]), "policy_sha256": audit.digest(policy),
            "dictionary_sha256": audit.digest(dictionary), "agent_code_sha256": audit.code_digest(),
            "decisions_sha256": audit.file_digest(paths["decisions"]), "trace_sha256": audit.file_digest(paths["trace"]),
            "seed": seed, "weightings": DRAWS, "basis": trace["basis"], "counts": trace["counts"],
            "narrator": narrator.model if narrator else None, "narration": trace["narration"],
            "network": trace["network"], "versions": {"python": platform.python_version(), "numpy": np.__version__}}


def _counts(decisions: list, ranking: dict) -> dict:
    return {"cases": len(decisions), "ranked": len(ranking["ranked"]), "missing_evidence": len(ranking["abstained"]),
            "selected": sum(d["selected_for_review"] for d in decisions)}


def _run(paths: dict, policy: dict, dictionary: dict, narrator, seed: int, trace: dict, progress: Progress,
         guard: LocalOnly) -> dict:
    progress.trace["stages"][0]["state"] = "running"
    progress.save()
    package = verified_package(paths["cases"])
    manifest = read_strict_json(paths["manifest"])
    progress.step(0, f"{len(package['cases'])} candidatos P95; hashes correctos")
    mappings = business_mappings(policy, dictionary, manifest["source_columns"])
    ranking = rank_cases(package["cases"], manifest, policy, mappings, seed)
    progress.step(1, f"{len(ranking['ranked'])} ordenados, {len(ranking['abstained'])} sin evidencia decisiva")
    decisions = decide(ranking, policy)
    entities = {case["case_id"]: str(case["entity_id"]) for case in package["cases"]}
    trace.update(basis=ranking["basis"], cases=ranking["ranked"] + ranking["abstained"], entities=entities,
                 decisions={d["case_id"]: d for d in decisions}, counts=_counts(decisions, ranking))
    progress.step(2, f"{trace['counts']['selected']} seleccionados")
    trace["narration"] = _narrate(decisions, narrator, progress)
    guard.assert_clean()
    progress.step(3, _narration_detail(narrator, trace["narration"]))
    response = {"run_id": package["run_id"], "policy_version": policy["policy_version"], "decisions": decisions}
    trace["validation"] = validate_decisions(cases=package, response=response, policy=policy,
                                             schema=read_strict_json(ROOT / "triage/decision.schema.json"))
    _write(paths["decisions"], json.dumps(response, ensure_ascii=False, allow_nan=False, indent=1))
    progress.step(4, VALIDATION_TEXT[trace["validation"]["status"]])
    trace["network"] = guard.summary()
    kept = {key: value for key, value in trace.items() if key not in ("stages", "status")}
    _write(paths["trace"], json.dumps(kept, ensure_ascii=False, allow_nan=False, indent=1))
    record = audit.append_run(paths["log"], _record(paths, policy, dictionary, response, trace, narrator, seed))
    trace["status"], trace["record"] = "done", {"seq": record["seq"], "sha256": record["sha256"]}
    progress.step(5, f"Registro n.º {record['seq']}")
    return record


def run_agent(*, cases_path: str, policy_path: str, dictionary_path: str, out_root: str, log_path: str,
              narrator: LocalNarrator | None = None, seed: int = 0) -> dict:
    """Decide every case of one package. Raises on any contract, integrity or network violation."""
    cases = Path(cases_path).resolve()
    policy, dictionary = read_strict_json(policy_path), read_strict_json(dictionary_path)
    run_id = read_strict_json(cases.parent / "manifest.json")["run_id"]
    if Path(out_root).resolve().is_relative_to(cases.parent):
        raise ValueError("write the agent's output outside the immutable package")
    folder = _attempt_dir(Path(out_root).resolve(), run_id)
    paths = {"dir": folder, "cases": cases, "manifest": cases.parent / "manifest.json", "log": Path(log_path),
             "decisions": folder / "decisions.json", "trace": folder / "trace.json", "page": folder / "decision_trace.html"}
    trace = {"run_id": run_id, "attempt": folder.name, "status": "running", "cases": [], "decisions": {}, "counts": {},
             "policy": {key: policy.get(key) for key in ("policy_version", "status", "mode", "review_capacity", "decision_cutoff")},
             "basis": None, "narration": {}, "network": {}}
    progress = Progress(paths["page"], trace)
    with LocalOnly() as guard:
        try:
            record = _run(paths, policy, dictionary, narrator, seed, trace, progress, guard)
        except Exception as error:
            progress.fail(error)
            raise
    return {"decisions": str(paths["decisions"]), "page": str(paths["page"]), "trace": str(paths["trace"]),
            "audit_seq": record["seq"], "basis": trace["basis"], "validation": trace["validation"]["status"],
            **trace["counts"], **trace["network"]}
