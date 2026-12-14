"""Publish only validated agent-selected P95 cases and their justifications.

Inputs: immutable local agent package, full response, approved review policy.
Created: 2026-11-29
Last modified: 2026-12-14
Changelog: 2026-11-29 — gated second execution stage, no percentile fallback.
2026-12-14 — rendering takes an explicit selection so stage A can reuse it (ADR-002).
2026-11-30 — pass package creation time so re-selected managed cases are flagged.
2026-11-29 — reject stale canonical replays before mutating the current page.
"""
from __future__ import annotations

import html
import os
import tempfile
from pathlib import Path

import pandas as pd

from src.data.loader import PanelSchema
from src.evaluation.refit_stability import load_queue_stability
from src.evaluation.triage_results import read_strict_json, validate_decisions, verified_package
from src.utils import paths
from src.utils.atomic_io import atomic_replace
from src.utils.run_lock import artifact_lock
from src.reporting.publication_state import require_current_package, StalePublicationError


ROOT = Path(__file__).resolve().parents[2]


def _publish_text(destination: Path, content: str) -> str:
    destination.parent.mkdir(parents=True, exist_ok=True)
    handle, name = tempfile.mkstemp(prefix=".analyst-", suffix=".html", dir=destination.parent)
    try:
        with os.fdopen(handle, "w", encoding="utf-8") as stream:
            stream.write(content)
        atomic_replace(name, str(destination))
    finally:
        Path(name).unlink(missing_ok=True)
    return str(destination.resolve())


def write_pending_dashboard(cases_path: str, out_path: str | None = None) -> str:
    """Replace a stale operational page with a data-free pending notice."""
    run = html.escape(Path(cases_path).parent.name)
    return _publish_text(Path(out_path or paths.ANALYST_DASHBOARD_DEFAULT),
                         '<!doctype html><html lang="es"><meta charset="utf-8">'
                         '<meta name="viewport" content="width=device-width,initial-scale=1">'
                         '<title>Dashboard pendiente del agente</title><body>'
                         '<h1>Pendiente de selección del agente</h1>'
                         f'<p>Corrida: {run}. No hay casos publicados.</p>'
                         '<p>Importa una respuesta completa y validada con sus justificaciones.</p>'
                         '<p>Los candidatos P95 permanecen en el paquete de control.</p></body></html>')


def _selection(cases: dict, response: dict, policy: dict) -> dict:
    by_id = {case["case_id"]: case for case in cases["cases"]}
    selected = [item for item in response["decisions"] if item["selected_for_review"]]
    return {"status": "ready", "run_id": cases["run_id"], "policy_version": policy["policy_version"],
            "ordered_entity_ids": [str(by_id[item["case_id"]]["entity_id"]) for item in selected],
            "decisions_by_entity": {str(by_id[item["case_id"]]["entity_id"]): item for item in selected},
            **{f"{short}_candidate_ids": _candidate_ids(cases, name)
               for short, name in (("if", "iforest"), ("vae", "vae"), ("fusion", "fusion"))}}


def _candidate_ids(cases: dict, detector: str) -> list:
    """Entities a detector put in its P95; ``fusion`` is absent from non-fusion packages."""
    return [str(c["entity_id"]) for c in cases["cases"] if c["detectors"].get(detector, {}).get("selected")]


def _detector_inputs(cases: dict, name: str, time_col: str) -> dict:
    scores, percentiles, tables, months = {}, {}, [], {}
    oot = {str(p)[:10] for p in cases["oot_periods"]}
    for case in cases["cases"]:
        key = str(case["entity_id"])
        detector = case["detectors"][name]
        if detector["score"] is not None:
            scores[key] = detector["score"]
        if detector["percentile"] is not None:
            percentiles[key] = detector["percentile"]
        months[key] = _months(detector, oot)
        if detector["explanation"] is not None:
            tables.append(detector["explanation"])
    return {"scores": scores, "percentiles": percentiles, "table": pd.DataFrame(tables), "months": months}


def _months(detector: dict, oot: set) -> list:
    if detector["score"] is not None and not detector["score_history"]:
        raise ValueError("detector score history missing; regenerate the package through main.py")
    cutoff = detector["cutoff"]
    return sorted({str(row["period"])[:10] for row in detector["score_history"]
                   if str(row["period"])[:10] in oot and row["score"] is not None and row["score"] >= cutoff})


def render_from_package(cases: dict, manifest: dict, selection: dict, output: str, identity_columns,
                        case_stability: dict | None = None) -> str:
    """Render the analyst dashboard from a verified P95 package and an explicit selection."""
    from src.reporting.analyst_dashboard import build_analyst_dashboard

    columns = manifest["panel_schema"]
    schema = PanelSchema(time_col=columns["time_col"], entity_col=columns["entity_col"], target_col=None)
    forest = _detector_inputs(cases, "iforest", schema.time_col)
    vae = _detector_inputs(cases, "vae", schema.time_col)
    fused = (_detector_inputs(cases, "fusion", schema.time_col)
             if all("fusion" in c["detectors"] for c in cases["cases"]) and cases["cases"] else None)
    history = pd.DataFrame([row for case in cases["cases"] for row in case["history"]])
    return build_analyst_dashboard(
        table=vae["table"], schema=schema, base_model_name="vae", oot_periods=cases["oot_periods"],
        if_percentile_by_entity=forest["percentiles"], vae_percentile_by_entity=vae["percentiles"],
        if_score_by_entity=forest["scores"], vae_score_by_entity=vae["scores"],
        months_present=vae["months"], n_total_oot=manifest["oot_population_count"], out_path=output,
        model_tables={"iforest": forest["table"], "vae": vae["table"]},
        months_present_by_model={"iforest": forest["months"], "vae": vae["months"]},
        entity_records=history, identity_columns=(manifest.get("identity_columns", [])
                                                 if identity_columns is None else identity_columns),
        review_percentile=95,
        agent_selection=selection,
        selection_created_at=manifest.get("created"),
        vae_label=vae_display_label(manifest.get("vae_input", "stacked")),
        fusion=fused, case_stability=case_stability)


def vae_display_label(vae_input: str) -> str:
    """How analysts see the VAE: "IF+VAE" only when it really carried the forest's score."""
    if vae_input not in ("stacked", "standalone"):
        raise ValueError(f"manifest vae_input {vae_input!r} must be 'stacked' or 'standalone'; "
                         "regenerate the package through main.py")
    return "IF+VAE" if vae_input == "stacked" else "VAE"


def _output_path(cases_path: str, response_path: str, policy_path: str, out_path) -> Path:
    destination = Path(out_path or paths.ANALYST_DASHBOARD_DEFAULT).resolve()
    sources = {Path(value).resolve() for value in (cases_path, response_path, policy_path)}
    if destination.suffix.lower() != ".html" or destination in sources:
        raise ValueError("dashboard output must be a separate .html file; preserve source evidence")
    if destination.is_relative_to(Path(cases_path).resolve().parent):
        raise ValueError("dashboard output must be outside the immutable agent package")
    return destination


def _publication_owner(cases_path: str, destination: Path) -> str | None:
    try:
        return require_current_package(cases_path, destination)
    except StalePublicationError:
        raise
    except ValueError:
        write_pending_dashboard("unknown_run/cases.json", str(destination))
        raise


def _build_triaged_dashboard(*, cases_path: str, response_path: str, policy_path: str,
                            out_path: str | None = None, identity_columns=None) -> dict:
    destination = _output_path(cases_path, response_path, policy_path, out_path)
    owner = _publication_owner(cases_path, destination)
    # Invalidate first: malformed or incomplete responses must never leave a stale queue.
    write_pending_dashboard(cases_path, str(destination))
    cases = verified_package(cases_path)
    if owner is not None and cases["run_id"] != owner:
        raise ValueError("package run_id differs from the registered active run; restore the package")
    policy = read_strict_json(policy_path)
    response = read_strict_json(response_path)
    schema = read_strict_json(ROOT / "triage/decision.schema.json")
    result = validate_decisions(cases=cases, response=response, policy=policy, schema=schema)
    if policy["mode"] != "review" or policy["status"] != "approved":
        raise ValueError("dashboard requires an approved review-mode policy; shadow results cannot publish")
    manifest = read_strict_json(Path(cases_path).parent / "manifest.json")
    handle, temporary = tempfile.mkstemp(suffix=".html", dir=destination.parent)
    os.close(handle)
    try:
        # Per-case refit stability: a sidecar bound to this package's manifest hash, never part of it.
        render_from_package(cases, manifest, _selection(cases, response, policy), temporary, identity_columns,
                            load_queue_stability(cases_path))
        atomic_replace(temporary, str(destination))
    finally:
        Path(temporary).unlink(missing_ok=True)
    return {**result, "dashboard_changed": True, "dashboard": str(destination.resolve()),
            "selected_count": sum(item["selected_for_review"] for item in response["decisions"])}


def build_triaged_dashboard(*, cases_path: str, response_path: str, policy_path: str,
                           out_path: str | None = None, identity_columns=None) -> dict:
    """Serialize shared artifact writers, then validate and publish the exact selection."""
    destination = _output_path(cases_path, response_path, policy_path, out_path)
    lock = Path(paths.ARTIFACTS_DIR) / ".pipeline.lock"
    if not destination.is_relative_to(Path(paths.ARTIFACTS_DIR).resolve()):
        lock = destination.parent / ".analyst.lock"
    with artifact_lock(lock):
        return _build_triaged_dashboard(cases_path=cases_path, response_path=response_path,
                                       policy_path=policy_path, out_path=str(destination),
                                       identity_columns=identity_columns)
