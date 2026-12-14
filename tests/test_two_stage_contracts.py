"""Stage A -> stage B contracts: the top-5% JSON and the agent decision schemas.

Data sources / inputs: schemas/*.json and docs/examples/top5_investigation.example.json.
Created: 2026-12-14
Last modified: 2026-12-14
Changelog: 2026-12-14 — both schemas are valid Draft 2020-12, the example validates,
and known-bad payloads are rejected (ADR-002).
"""
from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest
from jsonschema import Draft202012Validator

ROOT = Path(__file__).resolve().parents[1]


def _validator(name: str) -> Draft202012Validator:
    schema = json.loads((ROOT / "schemas" / name).read_text(encoding="utf-8"))
    Draft202012Validator.check_schema(schema)
    return Draft202012Validator(schema)


def _errors(validator: Draft202012Validator, payload) -> list[str]:
    return [e.message for e in validator.iter_errors(payload)]


def _decision() -> dict:
    return {"run_id": "r1", "batch_id": "001", "prompt_version": "prompt-triaje-0.1.0",
            "patterns_version": "patrones-0.1.0", "model": "test", "decisions": [{
                "case_id": "C-1", "aggravating": ["AG-01"], "mitigating": [],
                "typologies": [{"code": "AML-01", "fit": "fuerte",
                                "evidence": ["/criteria/0"], "counter_evidence": []}],
                "criticality": "alta", "recommended_action": "investigar",
                "missing_information": [], "narrative": "Abonos 4,2 veces el haber."}]}


def test_example_top5_validates():
    example = json.loads((ROOT / "docs/examples/top5_investigation.example.json").read_text(encoding="utf-8"))
    assert _errors(_validator("top5_investigation.schema.json"), example) == []


@pytest.mark.parametrize("break_it", [
    lambda d: d["cases"][0].pop("case_id"),
    lambda d: d["cases"][0]["review"].update(state="revisado"),
    lambda d: d["run"].update(data_origin="mixto"),
])
def test_top5_rejects_broken_case(break_it):
    example = json.loads((ROOT / "docs/examples/top5_investigation.example.json").read_text(encoding="utf-8"))
    bad = copy.deepcopy(example)
    break_it(bad)
    assert _errors(_validator("top5_investigation.schema.json"), bad)


def test_agent_decision_accepts_valid_and_rejects_unknown_codes():
    validator = _validator("agent_decision.schema.json")
    assert _errors(validator, _decision()) == []
    bad = _decision()
    bad["decisions"][0]["typologies"][0]["code"] = "FRAUDE-1"
    bad["decisions"][0]["criticality"] = "urgente"
    assert len(_errors(validator, bad)) == 2
