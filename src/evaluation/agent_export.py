"""Export local P95 evidence packages without invoking external services.

Data sources / inputs: full IF/VAE OOT entity-score maps, representative
explanation tables, supplied retained panel history, panel schema and OOT periods.
Created: 2026-11-29
Last modified: 2026-11-30
Changelog: 2026-11-29 — added strict JSON evidence, bounded batches, hashes and
atomic run-scoped publication with explicit evidence availability.
2026-11-30 — package versioned agent instructions and response contracts locally.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import tempfile
import uuid
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from src.data.loader import PanelSchema
from src.evaluation.review_policy import review_ids


SCHEMA_VERSION = "2.0"
METADATA_DATE = "2026-11-29"
TRIAGE_ROOT = Path(__file__).resolve().parents[2] / "triage"


def _records(frame: pd.DataFrame) -> list[dict]:
    if not frame.columns.is_unique or any(not isinstance(c, str) for c in frame.columns):
        raise ValueError("source columns must be unique strings; repair source schema")
    return json.loads(frame.to_json(
        orient="records", date_format="iso", date_unit="ns", force_ascii=False,
        double_precision=15,
    ))


def _destination(out_dir: str, run_id: str, batch_size: int) -> Path:
    if not isinstance(run_id, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,127}", run_id):
        raise ValueError("run_id must be one safe ASCII path component (letters, digits, _ or -)")
    reserved = {"CON", "PRN", "AUX", "NUL", *(f"COM{i}" for i in range(1, 10)),
                *(f"LPT{i}" for i in range(1, 10))}
    if run_id.upper() in reserved:
        raise ValueError("run_id is a reserved path component; choose another run_id")
    if type(batch_size) is not int or not 1 <= batch_size <= 25:
        raise ValueError("batch_size must be an integer from 1 to 25")
    target = Path(out_dir).resolve() / run_id
    if target.exists() or target.is_symlink():
        raise ValueError("run directory already exists; retry with a new run_id or out_dir")
    return target


def _check_vae_input(vae_input: str) -> None:
    if vae_input not in ("stacked", "standalone"):
        raise ValueError(f"vae_input {vae_input!r} must be 'stacked' or 'standalone'")


def _detectors(model_scores: dict[str, dict]) -> tuple[dict, dict, dict]:
    missing = {"iforest", "vae"} - model_scores.keys()
    if missing:
        raise ValueError(f"missing required detector score maps: {sorted(missing)}; supply full iforest and vae scores")
    unknown = set(model_scores) - {"iforest", "vae", "fusion"}
    if unknown:
        raise ValueError(f"unknown detector score maps {sorted(unknown)}; allowed: iforest, vae, fusion")
    scores, selected, cutoffs = {}, {}, {}
    for name, source in sorted(model_scores.items()):
        chosen = review_ids(source, 95.0)
        normalized = {str(key): float(value) for key, value in source.items()}
        if len(normalized) != len(source) or any(pd.isna(key) for key in source):
            raise ValueError("score entity IDs must be non-null and distinct after string conversion")
        scores[name] = normalized
        selected[name] = chosen
        cutoffs[name] = float(np.percentile(list(normalized.values()), 95, method="linear")) if source else None
    return scores, selected, cutoffs


def _history(entity_records: pd.DataFrame, entity_col: str, wanted: set[str]) -> dict:
    if entity_col not in entity_records.columns:
        raise ValueError(f"history missing entity column {entity_col!r}; provide original panel records")
    if entity_records[entity_col].isna().any():
        raise ValueError("history has null entity IDs; repair original identifiers")
    rows = entity_records.loc[entity_records[entity_col].astype(str).isin(wanted)]
    histories = {}
    for key, row in zip(rows[entity_col].astype(str), _records(rows)):
        if key in histories and row[entity_col] != histories[key][0][entity_col]:
            raise ValueError("selected history has ambiguous entity IDs; repair original identifiers")
        histories.setdefault(key, []).append(row)
    missing = sorted(wanted - histories.keys())
    if missing:
        raise ValueError(f"selected entities lack original history: {missing!r}; restore source records")
    return histories


def _explanations(model_tables: dict[str, pd.DataFrame], entity_col: str, wanted: set[str]) -> dict:
    explanations = {}
    for name, frame in model_tables.items():
        if frame is None or frame.empty:
            explanations[name] = {}
            continue
        if entity_col not in frame.columns:
            raise ValueError(f"explanation table {name!r} missing {entity_col!r}; repair representative table")
        rows = frame.loc[frame[entity_col].astype(str).isin(wanted)]
        keys = rows[entity_col].astype(str)
        if keys.duplicated().any():
            raise ValueError(f"ambiguous representative explanations for {name!r}; supply one row per entity")
        explanations[name] = dict(zip(keys, _records(rows)))
    return explanations


def _detector_evidence(score, cutoff, selected: bool, row: dict | None, percentile, score_history) -> dict:
    top5 = row.get("top_5_variables") if row is not None else None
    top5_present = isinstance(top5, str) and bool(top5.strip())
    return {"score": score, "percentile": percentile, "score_history": score_history,
            "cutoff": cutoff, "selected": selected,
            "explanation_status": "row_present" if row is not None else "unavailable",
            "top_5_variables_status": "available" if top5_present else "unavailable",
            "explanation": row}


def _case(key: str, run_id: str, history: list, periods: list, scores: dict,
          selected: dict, cutoffs: dict, explanations: dict, entity_col: str,
          percentiles: dict, score_histories: dict) -> dict:
    return {
        "case_id": str(uuid.uuid5(uuid.NAMESPACE_URL, json.dumps([run_id, key], ensure_ascii=False))),
        "entity_id": history[0][entity_col],
        "oot_periods": periods,
        "history_scope": "retained_panel",
        "workflow_state": "unavailable",
        "detectors": {
            name: _detector_evidence(values.get(key), cutoffs[name], key in selected[name],
                                     explanations.get(name, {}).get(key), percentiles[name].get(key),
                                     score_histories.get(name, {}).get(key, []))
            for name, values in scores.items()
        },
        "history": history,
    }


def _envelope_schema() -> dict:
    detector = {"type": "object", "additionalProperties": False,
                "required": ["score", "percentile", "score_history", "cutoff", "selected", "explanation_status", "top_5_variables_status", "explanation"],
                "properties": {"score": {"type": ["number", "null"]},
                               "percentile": {"type": ["number", "null"]},
                               "score_history": {"type": "array"},
                               "cutoff": {"type": ["number", "null"]},
                               "selected": {"type": "boolean"},
                               "explanation_status": {"enum": ["row_present", "unavailable"]},
                               "top_5_variables_status": {"enum": ["available", "unavailable"]},
                               "explanation": {"type": ["object", "null"]}}}
    case = {"type": "object", "additionalProperties": False,
            "required": ["case_id", "entity_id", "oot_periods", "detectors", "history", "history_scope", "workflow_state"],
            "properties": {"case_id": {"type": "string", "format": "uuid"},
                           "entity_id": {"type": ["string", "number", "boolean"]},
                           "oot_periods": {"type": "array"},
                           "history_scope": {"const": "retained_panel"},
                           "workflow_state": {"const": "unavailable"},
                           "detectors": {"type": "object", "required": ["iforest", "vae"],
                                         "additionalProperties": detector},
                           "history": {"type": "array", "minItems": 1, "items": {"type": "object"}}}}
    return {"$schema": "https://json-schema.org/draft/2020-12/schema",
            "title": "Local P95 agent case envelope", "type": "object", "additionalProperties": False,
            "required": ["schema_version", "run_id", "selection", "oot_periods", "cases"],
            "properties": {"schema_version": {"const": SCHEMA_VERSION},
                           "run_id": {"type": "string"}, "selection": {"type": "object"},
                           "oot_periods": {"type": "array"}, "batch_id": {"type": "integer", "minimum": 1},
                           "cases": {"type": "array", "items": case}}}


def _write_json(path: Path, value) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False, sort_keys=True,
                               separators=(",", ":")) + "\n", encoding="utf-8")


def _instruction_bundle(run_id: str) -> dict:
    """Freeze the repository-controlled instructions used with every exported batch."""
    return {
        "schema_version": SCHEMA_VERSION,
        "run_id": run_id,
        "execution_contract": {
            "agent_response_blocks_pipeline": False,
            "operational_dashboard_requires_validated_selection": True,
            "unfiltered_candidate_fallback": False,
        },
        "agent_instructions": (TRIAGE_ROOT / "AGENT.md").read_text(encoding="utf-8"),
        "operational_context": (TRIAGE_ROOT / "CONTEXT.md").read_text(encoding="utf-8"),
        "dictionary_template": json.loads(
            (TRIAGE_ROOT / "dictionary.template.json").read_text(encoding="utf-8")
        ),
        "policy_template": json.loads(
            (TRIAGE_ROOT / "policy.template.json").read_text(encoding="utf-8")
        ),
        "decision_schema": json.loads(
            (TRIAGE_ROOT / "decision.schema.json").read_text(encoding="utf-8")
        ),
    }


def _write_package(stage: Path, envelope: dict, batch_size: int, columns: list, panel_schema: dict, population: int,
                   identity_columns, vae_input: str = "stacked") -> list[str]:
    cases = envelope["cases"]
    _write_json(stage / "cases.json", envelope)
    with (stage / "cases.jsonl").open("w", encoding="utf-8", newline="\n") as stream:
        for case in cases:
            stream.write(json.dumps(case, ensure_ascii=False, allow_nan=False, sort_keys=True) + "\n")
    _write_json(stage / "schema.json", _envelope_schema())
    _write_json(stage / "instructions.json", _instruction_bundle(envelope["run_id"]))
    (stage / "batches").mkdir()
    batches = []
    for start in range(0, len(cases), batch_size):
        number = start // batch_size + 1
        relative = f"batches/batch_{number:05d}.json"
        _write_json(stage / relative, {**envelope, "batch_id": number, "cases": cases[start:start + batch_size]})
        batches.append(relative)
    files = {}
    for path in sorted(stage.rglob("*.json*")):
        content = path.read_bytes()
        files[path.relative_to(stage).as_posix()] = {
            "sha256": hashlib.sha256(content).hexdigest(), "bytes": len(content),
        }
    _write_json(stage / "manifest.json", {
        "schema_version": SCHEMA_VERSION, "created": datetime.now(timezone.utc).isoformat(), "run_id": envelope["run_id"],
        "selection": envelope["selection"], "oot_periods": envelope["oot_periods"],
        "case_count": len(cases), "history_record_count": sum(len(c["history"]) for c in cases),
        "batch_count": len(batches), "batch_size": batch_size, "batches": batches,
        "ordered_case_ids": [c["case_id"] for c in cases], "source_columns": columns,
        "panel_schema": panel_schema, "oot_population_count": population,
        "identity_columns": list(identity_columns), "vae_input": vae_input,
        "instructions": "instructions.json",
        "history_scope": "retained_panel", "workflow_state": "unavailable",
        "hash_algorithm": "SHA256", "files": files,
    })
    return batches


def _score_histories(score_records, schema: PanelSchema, wanted: set) -> dict:
    result = {}
    for name, frame in (score_records or {}).items():
        histories = {}
        selected = frame.loc[frame[schema.entity_col].astype(str).isin(wanted)]
        for row in _records(selected):
            histories.setdefault(str(row[schema.entity_col]), []).append(
                {"period": row[schema.time_col], "score": row["anomaly_score"]})
        result[name] = histories
    return result


def _population_metrics(scores: dict) -> tuple[dict, int]:
    percentiles = {name: (pd.Series(values, dtype=float).rank(pct=True) * 100).to_dict()
                   for name, values in scores.items()}
    population = len(set().union(*(set(values) for values in scores.values())))
    return percentiles, population


def export_agent_package(*, entity_records: pd.DataFrame, schema: PanelSchema,
                         model_scores: dict[str, dict], model_tables: dict[str, pd.DataFrame],
                         oot_periods, run_id: str, out_dir: str, batch_size: int = 25,
                         score_records: dict[str, pd.DataFrame] | None = None,
                         identity_columns=(), vae_input: str = "stacked") -> dict:
    """``vae_input`` says whether the VAE carried the forest's score ("stacked")
    or not ("standalone"); the dashboard labels the VAE from it. An optional
    third score map ``fusion`` adds the fused P95 queue to the candidate union."""
    try:
        _check_vae_input(vae_input)
        target = _destination(out_dir, run_id, batch_size)
        scores, selected, cutoffs = _detectors(model_scores)
        wanted = set().union(*selected.values())
        percentiles, population = _population_metrics(scores)
        score_histories = _score_histories(score_records, schema, wanted)
        entity_col = schema.entity_col or "entity_id"
        histories = _history(entity_records, entity_col, wanted)
        explanations = _explanations(model_tables, entity_col, wanted)
        periods = _records(pd.DataFrame({"period": list(oot_periods)}))
        periods = [row["period"] for row in periods]
        cases = [_case(key, run_id, histories[key], periods, scores, selected, cutoffs,
                       explanations, entity_col, percentiles, score_histories) for key in sorted(wanted)]
        envelope = {"schema_version": SCHEMA_VERSION, "run_id": run_id,
                    "selection": {"percentile": 95, "method": "linear", "comparison": ">=",
                                  "policy": "union", "cutoffs": cutoffs},
                    "oot_periods": periods, "cases": cases}
    except (ValueError, TypeError, OverflowError) as error:
        raise ValueError(f"agent export validation: {error}; correct inputs and retry") from error
    stage = None
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        stage = Path(tempfile.mkdtemp(prefix=f".{run_id}-", dir=target.parent))
        batches = _write_package(stage, envelope, batch_size, list(entity_records.columns),
                                 {"entity_col": entity_col, "time_col": schema.time_col},
                                 population, identity_columns, vae_input)
        if target.exists() or target.is_symlink():
            raise FileExistsError("run directory appeared during staging")
        os.rename(stage, target)
    except Exception as error:
        if stage is not None:
            shutil.rmtree(stage, ignore_errors=True)
        raise RuntimeError(f"agent export publication: {error}; retry with a new run_id or out_dir") from error
    return {"package_dir": str(target), "cases_json": str(target / "cases.json"),
            "cases_jsonl": str(target / "cases.jsonl"), "schema": str(target / "schema.json"),
            "instructions": str(target / "instructions.json"),
            "manifest": str(target / "manifest.json"),
            "batches": [str(target / name) for name in batches]}
