"""Independent counterexamples for shadow decision ingestion.

Inputs: synthetic cases and checked-in decision schema; no real personal data.
Created: 2026-11-29
Last modified: 2026-11-30
Changelog: 2026-11-29 — coverage, drift, strict JSON and evidence-path checks.
2026-11-30 — approved review requires a verified non-draft dictionary.
"""
import copy
import json
from pathlib import Path

import pytest
from jsonschema import ValidationError
import pandas as pd

from src.data.loader import PanelSchema
from src.evaluation.agent_export import export_agent_package
from src.evaluation.triage_results import read_strict_json, validate_decisions, verified_package


ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def contract():
    cases = {"run_id": "test_run", "cases": [
        {"case_id": "001", "history": [{"amount": 4000, "unknown": None}]},
        {"case_id": "002", "history": [{"amount": 10}]},
    ]}
    decisions = [{"case_id": key, "priority": "high", "reason_codes": ["PATRIMONIAL_IMBALANCE"],
                  "selected_for_review": False, "justification": "Señal sintética para validar contrato",
                  "evidence_paths": ["/history/0/amount"], "uncertainties": [],
                  "proposed_action": "Verificar origen de fondos"} for key in ("001", "002")]
    return {"cases": cases, "response": {"run_id": "test_run", "policy_version": "draft-test",
                                         "decisions": decisions},
            "policy": {"policy_version": "draft-test", "mode": "shadow", "status": "approved",
                       "approved_by": "synthetic-investigator", "approved_at": "2026-11-29T12:00:00Z",
                       "decision_cutoff": "2026-11-28T23:59:59Z"},
            "schema": json.loads((ROOT / "triage/decision.schema.json").read_text(encoding="utf-8"))}


def test_accept_complete_shadow_without_approving_business_findings(contract):
    result = validate_decisions(**contract)
    assert result["status"] == "validated_shadow"
    assert result["case_count"] == 2
    assert result["dashboard_changed"] is False
    assert result["business_correctness"] == "requires_investigator_review"


@pytest.mark.parametrize("mutation", ["missing", "duplicate", "foreign", "empty"])
def test_reject_incomplete_or_cross_batch_results(contract, mutation):
    decisions = contract["response"]["decisions"]
    if mutation == "missing":
        decisions.pop()
    elif mutation == "duplicate":
        decisions.append(copy.deepcopy(decisions[0]))
    elif mutation == "foreign":
        decisions[0]["case_id"] = "OTHER_PERSON"
    else:
        decisions.clear()
    with pytest.raises(ValueError, match="coverage mismatch"):
        validate_decisions(**contract)


@pytest.mark.parametrize("field", ["run_id", "policy_version"])
def test_reject_stale_run_or_policy(contract, field):
    contract["response"][field] = "stale"
    with pytest.raises(ValueError, match=f"{field} mismatch"):
        validate_decisions(**contract)


@pytest.mark.parametrize("pointer", ["/history/0/absent", "/history/-1/amount", "/history/00/amount",
                                     "/history/0/unknown", "history/0/amount", "/history/0/~2"])
def test_reject_missing_null_or_invalid_evidence(contract, pointer):
    contract["response"]["decisions"][0]["evidence_paths"] = [pointer]
    with pytest.raises(ValueError, match="evidence"):
        validate_decisions(**contract)


def test_schema_rejects_unsupported_verdict_field(contract):
    contract["response"]["decisions"][0]["fraud_confirmed"] = True
    with pytest.raises(ValidationError):
        validate_decisions(**contract)


def test_schema_rejects_invented_priority(contract):
    contract["response"]["decisions"][0]["priority"] = "guilty"
    with pytest.raises(ValidationError):
        validate_decisions(**contract)


def test_abstention_does_not_require_invented_evidence(contract):
    decision = contract["response"]["decisions"][0]
    decision.update(priority="needs_review", evidence_paths=[], uncertainties=["Falta diccionario"])
    assert validate_decisions(**contract)["case_count"] == 2


def test_no_evidence_is_not_low_priority(contract):
    contract["response"]["decisions"][0].update(priority="low", evidence_paths=[])
    with pytest.raises(ValueError, match="require evidence"):
        validate_decisions(**contract)


@pytest.mark.parametrize("text", ['{"x": 1, "x": 2}', '{"x": NaN}', '{"x": Infinity}', '{"x": 1e999}'])
def test_strict_parser_rejects_ambiguous_or_nonfinite_json(tmp_path, text):
    source = tmp_path / "response.json"
    source.write_text(text, encoding="utf-8")
    with pytest.raises(ValueError):
        read_strict_json(source)


def test_draft_policy_cannot_produce_business_priorities(contract):
    contract["policy"]["status"] = "draft"
    with pytest.raises(ValueError, match="draft policy requires"):
        validate_decisions(**contract)


def test_draft_policy_requires_explicit_abstention(contract):
    contract["policy"]["status"] = "draft"
    for decision in contract["response"]["decisions"]:
        decision.update(priority="needs_review", reason_codes=["policy_incomplete"], evidence_paths=[],
                        proposed_action="request_information")
    assert validate_decisions(**contract)["case_count"] == 2


def test_draft_policy_cannot_select_cases(contract):
    contract["policy"]["status"] = "draft"
    for decision in contract["response"]["decisions"]:
        decision.update(priority="needs_review", reason_codes=["policy_incomplete"],
                        proposed_action="request_information", selected_for_review=True)
    with pytest.raises(ValueError, match="cannot select"):
        validate_decisions(**contract)


def test_selected_uncertain_case_still_requires_evidence(contract):
    contract["response"]["decisions"][0].update(priority="needs_review", selected_for_review=True,
                                               evidence_paths=[])
    with pytest.raises(ValueError, match="require evidence"):
        validate_decisions(**contract)


@pytest.mark.parametrize("field", ["status", "mode", "approved_by", "approved_at", "decision_cutoff"])
def test_missing_policy_authorization_fails_closed(contract, field):
    del contract["policy"][field]
    with pytest.raises(ValueError, match="policy"):
        validate_decisions(**contract)


def test_draft_cannot_close_case_even_when_abstaining(contract):
    contract["policy"]["status"] = "draft"
    for decision in contract["response"]["decisions"]:
        decision.update(priority="needs_review", reason_codes=["policy_incomplete"],
                        proposed_action="close_case")
    with pytest.raises(ValueError, match="request_information"):
        validate_decisions(**contract)


@pytest.mark.parametrize("field", ["approved_at", "decision_cutoff"])
@pytest.mark.parametrize("value", ["not-a-date", "2026-11-29", "2026-11-29T12:00:00"])
def test_approval_dates_require_real_timestamps_and_timezone(contract, field, value):
    contract["policy"][field] = value
    with pytest.raises(ValueError, match="policy"):
        validate_decisions(**contract)


def test_synthetic_counterexample_to_anomaly_only_priority():
    # These are investigator-reviewed synthetic labels, not model-quality evidence.
    examples = [{"score": 999, "negative_list_verified": False, "actionable": False},
                {"score": 200, "negative_list_verified": True, "actionable": True}]
    anomaly_first = max(examples, key=lambda case: case["score"])
    policy_first = max(examples, key=lambda case: case["negative_list_verified"])
    assert anomaly_first["actionable"] is False
    assert policy_first["actionable"] is True


@pytest.fixture
def package(tmp_path):
    return export_agent_package(entity_records=pd.DataFrame({"id": ["001"], "month": [202611],
                                                           "abonos": [123.45], "list_depositors": [0]}),
                                schema=PanelSchema("month", "id", None),
                                model_scores={"iforest": {"001": 1}, "vae": {"001": 2}},
                                model_tables={}, oot_periods=[202611], run_id="integrity", out_dir=str(tmp_path))


def test_verify_original_package_preserves_continuous_values_and_zero(package):
    case = verified_package(package["cases_json"])["cases"][0]
    assert case["history"][0]["abonos"] == 123.45
    assert case["history"][0]["list_depositors"] == 0


def test_reject_altered_case_payload(package):
    path = Path(package["cases_json"])
    path.write_text(path.read_text(encoding="utf-8").replace("123.45", "999.99"), encoding="utf-8")
    with pytest.raises(ValueError, match="integrity mismatch"):
        verified_package(path)


def test_declared_batch_cannot_lose_digest_coverage(package):
    manifest = read_strict_json(package["manifest"])
    batch = manifest["batches"][0]
    del manifest["files"][batch]
    Path(package["batches"][0]).write_text("corrupted", encoding="utf-8")
    Path(package["manifest"]).write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="manifest omits"):
        verified_package(package["cases_json"])


def test_nonempty_package_cannot_claim_zero_batches(package):
    manifest = read_strict_json(package["manifest"])
    manifest.update(batches=[], batch_count=0)
    Path(package["manifest"]).write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="batch coverage/count"):
        verified_package(package["cases_json"])


@pytest.mark.parametrize("mutation", ["run", "count", "ids", "omitted", "escape"])
def test_reject_manifest_drift(package, mutation):
    manifest = read_strict_json(package["manifest"])
    if mutation == "run":
        manifest["run_id"] = "another_run"
    elif mutation == "count":
        manifest["case_count"] = 8
    elif mutation == "ids":
        manifest["ordered_case_ids"] = ["invented"]
    elif mutation == "omitted":
        del manifest["files"]["cases.json"]
    else:
        manifest["files"]["../../outside.json"] = {"bytes": 0, "sha256": "fake"}
    Path(package["manifest"]).write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="manifest"):
        verified_package(package["cases_json"])


@pytest.mark.parametrize("dictionary", [None, {}, {"dictionary_version": "v1", "verified_complete": False},
                                        {"dictionary_version": "DRAFT_REPLACE_WITH_APPROVED_VERSION",
                                         "verified_complete": True},
                                        {"dictionary_version": "  ", "verified_complete": True},
                                        {"dictionary_version": "v1", "verified_complete": "true"}])
def test_approved_review_requires_verified_dictionary(contract, dictionary):
    contract["policy"]["mode"] = "review"
    if dictionary is not None:
        contract["policy"]["variable_dictionary"] = dictionary
    with pytest.raises(ValueError, match="variable_dictionary"):
        validate_decisions(**contract)


def test_approved_review_with_verified_dictionary_validates_and_shadow_does_not_need_it(contract):
    shadow = validate_decisions(**copy.deepcopy(contract))
    assert shadow["status"] == "validated_shadow"
    contract["policy"]["mode"] = "review"
    contract["policy"]["variable_dictionary"] = {"dictionary_version": "dict-2026-11", "verified_complete": True}
    assert validate_decisions(**contract)["status"] == "validated_review"
