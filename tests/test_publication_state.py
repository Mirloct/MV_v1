"""Independent run-freshness characterization and operational replay regressions.

Data sources / inputs: synthetic package/response/policy and canonical dashboard in a temp workspace.
Created: 2026-11-29
Last modified: 2026-11-30
Changelog: 2026-11-29 — detect old-run publication replacing a newer pending page.
2026-11-30 — verify package-unavailable blocks operational publication.
"""
import json
from pathlib import Path

import pandas as pd
import pytest

from src.data.loader import PanelSchema
from src.evaluation.agent_export import export_agent_package
from src.reporting.triaged_dashboard import build_triaged_dashboard, write_pending_dashboard
from src.reporting.publication_state import (
    begin_publication_run,
    register_agent_package,
    register_agent_package_unavailable,
)


@pytest.fixture
def old_run(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    frame = pd.DataFrame({"id": ["OLD_CASE"], "month": [202611], "abonos": [3000]})
    score_rows = frame[["id", "month"]].assign(anomaly_score=2)
    package = export_agent_package(entity_records=frame, schema=PanelSchema("month", "id", None),
                                   model_scores={"iforest": {"OLD_CASE": 2}, "vae": {"OLD_CASE": 2}},
                                   score_records={"iforest": score_rows, "vae": score_rows},
                                   model_tables={}, oot_periods=[202611], run_id="old_run",
                                   out_dir="artifacts/reports/agent_triage")
    envelope = json.loads(Path(package["cases_json"]).read_text(encoding="utf-8"))
    policy = {"mode": "review", "status": "approved", "policy_version": "test-policy",
              "approved_by": "synthetic-owner", "approved_at": "2026-11-29T12:00:00Z",
              "decision_cutoff": "2026-11-28T23:59:59Z", "variable_dictionary": {"dictionary_version": "synthetic-dict-1", "verified_complete": True}}
    response = {"run_id": "old_run", "policy_version": "test-policy", "decisions": [
        {"case_id": envelope["cases"][0]["case_id"], "priority": "high", "selected_for_review": True,
         "justification": "Synthetic monthly evidence", "reason_codes": ["test"],
         "evidence_paths": ["/history/0/abonos"], "uncertainties": [], "proposed_action": "review"}]}
    Path("response.json").write_text(json.dumps(response), encoding="utf-8")
    Path("policy.json").write_text(json.dumps(policy), encoding="utf-8")
    return {"cases_path": package["cases_json"], "response_path": "response.json", "policy_path": "policy.json"}


def test_old_valid_response_cannot_replace_new_run_pending_page(old_run):
    begin_publication_run("old_run")
    register_agent_package(old_run["cases_path"])
    build_triaged_dashboard(**old_run)
    begin_publication_run("new_run")
    write_pending_dashboard("artifacts/reports/agent_triage/new_run/cases.json")
    destination = Path("artifacts/reports/analyst_dashboard.html")
    before = destination.read_bytes()
    with pytest.raises(ValueError, match="active|current|registered"):
        build_triaged_dashboard(**old_run)
    assert destination.read_bytes() == before
    assert "OLD_CASE" not in destination.read_text(encoding="utf-8")


def test_first_setup_requires_current_registration_before_canonical_publication(old_run):
    with pytest.raises(ValueError, match="registered"):
        build_triaged_dashboard(**old_run)
    page = Path("artifacts/reports/analyst_dashboard.html").read_text(encoding="utf-8")
    assert "Pendiente" in page
    assert "OLD_CASE" not in page


def test_preparing_run_cannot_accept_agent_result_until_package_registered(old_run):
    begin_publication_run("old_run")
    write_pending_dashboard(old_run["cases_path"])
    with pytest.raises(ValueError, match="still preparing"):
        build_triaged_dashboard(**old_run)
    register_agent_package(old_run["cases_path"])
    result = build_triaged_dashboard(**old_run)
    assert result["selected_count"] == 1
    assert 'data-id="OLD_CASE"' in Path(result["dashboard"]).read_text(encoding="utf-8")


def test_historical_replay_with_explicit_separate_output_does_not_replace_current(old_run):
    begin_publication_run("new_run")
    write_pending_dashboard("artifacts/reports/agent_triage/new_run/cases.json")
    canonical = Path("artifacts/reports/analyst_dashboard.html")
    before = canonical.read_bytes()
    result = build_triaged_dashboard(**old_run, out_path="artifacts/reports/historical_replay.html")
    assert result["selected_count"] == 1
    assert canonical.read_bytes() == before


def test_registering_foreign_package_does_not_change_owner(old_run):
    begin_publication_run("new_run")
    with pytest.raises(ValueError, match="active run"):
        register_agent_package(old_run["cases_path"])
    state = json.loads(Path("artifacts/reports/agent_triage/active_run.json").read_text())
    assert state["run_id"] == "new_run"
    assert state["status"] == "preparing"


@pytest.mark.parametrize("contents", ["{", "[]", '{"schema_version":1,"status":"ready"}'])
def test_corrupt_or_contradictory_registry_fails_closed(old_run, contents):
    marker = Path("artifacts/reports/agent_triage/active_run.json")
    marker.write_text(contents, encoding="utf-8")
    with pytest.raises(ValueError, match="active run|registry"):
        build_triaged_dashboard(**old_run)


@pytest.mark.parametrize("damage", ["identity", "unreadable", "deleted"])
def test_current_package_corruption_removes_previously_ready_cases(old_run, damage):
    begin_publication_run("old_run")
    register_agent_package(old_run["cases_path"])
    build_triaged_dashboard(**old_run)
    path = Path(old_run["cases_path"])
    if damage == "deleted":
        path.unlink()
    elif damage == "unreadable":
        path.write_text("{", encoding="utf-8")
    else:
        envelope = json.loads(path.read_text(encoding="utf-8"))
        envelope["run_id"] = "corrupted_owner"
        path.write_text(json.dumps(envelope), encoding="utf-8")
    with pytest.raises(FileNotFoundError if damage == "deleted" else ValueError):
        build_triaged_dashboard(**old_run)
    page = Path("artifacts/reports/analyst_dashboard.html").read_text(encoding="utf-8")
    assert "OLD_CASE" not in page
    assert "Pendiente" in page


def test_invalid_registry_does_not_leave_a_ready_page_looking_current(old_run):
    begin_publication_run("old_run")
    register_agent_package(old_run["cases_path"])
    build_triaged_dashboard(**old_run)
    Path("artifacts/reports/agent_triage/active_run.json").write_text("{", encoding="utf-8")
    with pytest.raises(ValueError, match="active run"):
        build_triaged_dashboard(**old_run)
    assert "OLD_CASE" not in Path("artifacts/reports/analyst_dashboard.html").read_text(encoding="utf-8")


def test_successful_pipeline_can_register_package_unavailable_without_authorizing_dashboard(old_run):
    begin_publication_run("new_run")
    write_pending_dashboard("artifacts/reports/agent_triage/new_run/cases.json")
    register_agent_package_unavailable()
    state = json.loads(Path("artifacts/reports/agent_triage/active_run.json").read_text())
    assert state["status"] == "package_unavailable"
    assert state["cases_path"] is None
    with pytest.raises(ValueError, match="unavailable"):
        build_triaged_dashboard(**old_run)
    page = Path("artifacts/reports/analyst_dashboard.html").read_text(encoding="utf-8")
    assert "Pendiente" in page
    assert "OLD_CASE" not in page
