"""The local triage agent ranks, abstains, words and records without leaving this machine.

Inputs: synthetic person-month packages whose correct order is known by construction.
Created: 2026-12-22
"""
from __future__ import annotations

import json
import socket
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.data.loader import PanelSchema
from src.evaluation.agent_export import export_agent_package
from src.evaluation.pattern_registry import PatternRegistryError
from src.reporting.triaged_dashboard import build_triaged_dashboard
from src.triage_agent.agent import run_agent
from src.triage_agent.experts import ENTRY_KEYS, month_key, relative_position
from src.triage_agent.local_guard import EgressBlocked, LocalOnly
from src.triage_agent.narrator import LocalNarrator, NarrationRejected, check_text
from src.triage_agent.ranking import acceptability

ROOT = Path(__file__).resolve().parents[1]
MONTHS = pd.to_datetime(["2026-10-01", "2026-11-01"])
# person: (income ratio, listed depositors) in November. "both" leads on both axes; "ratio" and "lists" mirror each other.
PEOPLE = {"both": (9.0, 9.0), "ratio": (8.0, 0.0), "lists": (0.0, 8.0), "none": (0.0, 0.0)}


def _package(folder, people=PEOPLE, note="texto"):
    rows = [{"id": name, "period": month, "ratio": ratio if month == MONTHS[1] else 0.0,
             "listed": listed if month == MONTHS[1] else 0.0, "note": note}
            for name, (ratio, listed) in people.items() for month in MONTHS]
    frame = pd.DataFrame(rows)
    scores = {name: 1.0 for name in people}  # tied scores: everybody is a P95 candidate
    records = {d: frame[["id", "period"]].assign(anomaly_score=1.0) for d in ("iforest", "vae")}
    tables = {d: pd.DataFrame({"id": list(people), "period": MONTHS[1], "top_5_variables": "ratio"}) for d in records}
    return export_agent_package(entity_records=frame, schema=PanelSchema("period", "id", None),
                                model_scores={"iforest": scores, "vae": scores}, model_tables=tables,
                                oot_periods=list(MONTHS), run_id="run_1", out_dir=str(folder), score_records=records)


def _entry(column, axis):
    return {**{key: "definido" for key in ENTRY_KEYS}, "column": column, "priority_axis": axis}


def _dictionary():
    return {"fields": [_entry("ratio", "patrimonial_imbalance"), _entry("listed", "negative_list_interactions")]}


def _policy(**changes):
    policy = json.loads((ROOT / "triage/policy.template.json").read_text(encoding="utf-8"))
    policy.update(status="approved", mode="review", policy_version="test-1", approved_by="investigador",
                  approved_at="2026-12-01T00:00:00+00:00", decision_cutoff="2026-12-01T00:00:00+00:00", review_capacity=2,
                  concept_mappings=[
                      {"concept": "patrimonial_imbalance", "column": "ratio", "direction": "higher"},
                      {"concept": "negative_list_interactions", "column": "listed", "direction": "higher"}])
    policy["variable_dictionary"].update(verified_complete=True, dictionary_version="v1")
    policy["symbolic_ranking_draft"].update(
        approved_capacity_selection_rule="top_k_by_acceptability",
        approved_high_medium_low_criteria={"high_min_acceptability": 0.9, "medium_min_acceptability": 0.3})
    return {**policy, **changes}


@pytest.fixture
def run(tmp_path):
    """Run the agent on a package; returns (result, decisions by person, arguments)."""
    def _go(policy=None, dictionary=None, people=PEOPLE, narrator=None, note="texto"):
        package = tmp_path / "packages" / "run_1"
        if not package.exists():
            _package(tmp_path / "packages", people, note)
        files = {"policy": policy or _policy(), "dictionary": dictionary or _dictionary()}
        for name, value in files.items():
            (tmp_path / f"{name}.json").write_text(json.dumps(value), encoding="utf-8")
        args = {"cases_path": str(package / "cases.json"), "policy_path": str(tmp_path / "policy.json"),
                "dictionary_path": str(tmp_path / "dictionary.json"), "out_root": str(tmp_path / "out"),
                "log_path": str(tmp_path / "audit.jsonl")}
        result = run_agent(**args, narrator=narrator)
        names = {c["case_id"]: c["entity_id"] for c in json.loads((package / "cases.json").read_text(encoding="utf-8"))["cases"]}
        response = json.loads(Path(result["decisions"]).read_text(encoding="utf-8"))
        return result, {names[d["case_id"]]: d for d in response["decisions"]}, args
    return _go


# ---- ranking

def test_dominant_case_is_first_under_every_weighting_and_mirrored_cases_split_the_second_place():
    matrix = np.array([[1.0, 1.0], [0.9, 0.0], [0.0, 0.9], [0.0, 0.0]])
    out = acceptability(matrix, capacity=2, seed=0)
    assert out["acceptability"][0] == 1.0 and (out["rank_low"][0], out["rank_high"][0]) == (1, 1)
    assert out["acceptability"][1] + out["acceptability"][2] == pytest.approx(1.0, abs=0.01)
    assert out["acceptability"][1] == pytest.approx(0.5, abs=0.04)
    assert out["acceptability"][3] == 0.0 and out["mean_rank"][3] == 4


def test_ranking_refuses_missing_values_instead_of_reading_them_as_low():
    with pytest.raises(ValueError, match="complete finite matrix"):
        acceptability(np.array([[1.0, np.nan]]), 1, 0)


def test_relative_position_keeps_every_tied_zero_at_the_bottom_and_nulls_unknown():
    out = relative_position([0, 0, 0, 5, None])
    assert out[:3].tolist() == [0, 0, 0] and out[3] == 1.0 and np.isnan(out[4])


@pytest.mark.parametrize("raw, month", [("2026-11-01T00:00:00.000", "2026-11"), (202611, "2026-11"), ("2026-11", "2026-11")])
def test_month_formats(raw, month):
    assert month_key(raw) == month


@pytest.mark.parametrize("raw", ["2026-13-01", "noviembre", 1234567])
def test_unreadable_month_stops(raw):
    with pytest.raises(ValueError, match="is not a month"):
        month_key(raw)


# ---- decisions

def test_approved_policy_selects_the_known_order_and_the_existing_builder_publishes_it(run, tmp_path):
    result, decisions, args = run()
    assert list(decisions)[0] == "both" and list(decisions)[-1] == "none"
    assert decisions["both"]["priority"] == "high" and decisions["both"]["selected_for_review"]
    assert {decisions[n]["priority"] for n in ("ratio", "lists")} == {"medium"}
    assert not decisions["none"]["selected_for_review"] and decisions["none"]["priority"] == "low"
    assert decisions["none"]["reason_codes"] == ["no_relative_signal"]
    assert result["selected"] == 2 and "/history/1/ratio" in decisions["both"]["evidence_paths"]
    page = tmp_path / "analyst.html"
    built = build_triaged_dashboard(cases_path=args["cases_path"], response_path=result["decisions"],
                                    policy_path=args["policy_path"], out_path=str(page))
    assert built["selected_count"] == 2 and "Desbalance patrimonial: ratio = 9" in page.read_text(encoding="utf-8")


def test_draft_policy_abstains_on_everybody_with_the_shipped_templates(run):
    templates = [json.loads((ROOT / f"triage/{n}.template.json").read_text(encoding="utf-8")) for n in ("policy", "dictionary")]
    result, decisions, _ = run(*templates)
    assert result["basis"] == "technical" and result["selected"] == 0
    assert {(d["priority"], d["proposed_action"], *d["reason_codes"]) for d in decisions.values()} == {
        ("needs_review", "request_information", "policy_incomplete")}


@pytest.mark.parametrize("change", [{"review_capacity": None}, {"concept_mappings": []},
                                    {"concept_mappings": _policy()["concept_mappings"][:1]}])
def test_approved_policy_with_a_missing_criterion_abstains(run, change):
    _, decisions, _ = run(_policy(**change))
    assert {tuple(d["reason_codes"]) for d in decisions.values()} == {("policy_criteria_missing",)}
    assert not any(d["selected_for_review"] for d in decisions.values())


def test_null_month_is_reported_not_zero_filled(run):
    people = {**PEOPLE, "unknown": (None, 9.0)}
    result, decisions, _ = run(people=people, policy=_policy(
        concept_mappings=[{**m, "month_statistic": "last"} for m in _policy()["concept_mappings"]]))
    # The last known month is October; the November null is reported.
    assert decisions["unknown"]["uncertainties"][0] == "ratio: sin dato en 2026-11"
    assert result["ranked"] == 5


def test_case_without_any_value_in_the_window_is_left_out_of_the_ranking(run, tmp_path):
    frame = pd.DataFrame([{"id": n, "period": m, "ratio": None if n == "unknown" else 1.0, "listed": 9.0}
                          for n in ("known", "unknown") for m in MONTHS])
    scores = {"known": 1.0, "unknown": 1.0}
    records = {d: frame[["id", "period"]].assign(anomaly_score=1.0) for d in ("iforest", "vae")}
    export_agent_package(entity_records=frame, schema=PanelSchema("period", "id", None),
                         model_scores={"iforest": scores, "vae": scores}, model_tables={}, oot_periods=list(MONTHS),
                         run_id="run_1", out_dir=str(tmp_path / "packages"), score_records=records)
    result, decisions, _ = run()
    assert (result["ranked"], result["missing_evidence"]) == (1, 1)
    assert decisions["unknown"]["reason_codes"] == ["decisive_evidence_missing"]
    assert not decisions["unknown"]["selected_for_review"] and decisions["known"]["selected_for_review"]


def test_month_still_open_at_the_cutoff_is_not_used(run):
    # Every signal sits in November; a cutoff on 15 November may only see October, where all are zero.
    _, decisions, _ = run(_policy(decision_cutoff="2026-11-15T00:00:00+00:00"))
    assert {tuple(d["reason_codes"]) for d in decisions.values()} == {("no_relative_signal",)}


def test_lower_is_worse_reverses_the_order(run):
    mappings = [{**m, "direction": "lower", "month_statistic": "last"} for m in _policy()["concept_mappings"]]
    _, decisions, _ = run(_policy(concept_mappings=mappings))
    assert list(decisions)[0] == "none" and list(decisions)[-1] == "both"


@pytest.mark.parametrize("dictionary, message", [({"fields": []}, "no dictionary entry"),
                                                 ({"fields": [{**_entry("ratio", "patrimonial_imbalance"), "unit": ""}]}, "incomplete"),
                                                 ({"fields": [_entry("ratio", "context")]}, "dictionary axis")])
def test_column_without_an_approved_meaning_stops_and_the_page_says_so(run, tmp_path, dictionary, message):
    with pytest.raises(ValueError, match=message):
        run(dictionary=dictionary)
    page = (tmp_path / "out/run_1/attempt_0001/decision_trace.html").read_text(encoding="utf-8")
    assert "Falló" in page and message in page and 'http-equiv="refresh"' not in page


# ---- audit

def test_same_inputs_give_identical_decisions_in_a_new_attempt_and_a_chained_log(run):
    first, _, args = run()
    second = run_agent(**args)
    assert Path(first["decisions"]).read_bytes() == Path(second["decisions"]).read_bytes()
    assert Path(second["decisions"]).parent.name == "attempt_0002" and second["audit_seq"] == 2


def test_edited_audit_log_stops_the_next_run(run):
    _, _, args = run()
    log = Path(args["log_path"])
    log.write_text(log.read_text(encoding="utf-8").replace('"selected": 2', '"selected": 3'), encoding="utf-8")
    with pytest.raises(PatternRegistryError, match="hash chain"):
        run_agent(**args)


def test_tampered_package_is_refused(run):
    _, _, args = run()
    cases = Path(args["cases_path"])
    cases.write_text(cases.read_text(encoding="utf-8").replace("9.0", "1.0"), encoding="utf-8")
    with pytest.raises(ValueError, match="integrity mismatch"):
        run_agent(**args)


# ---- nothing leaves the machine

def test_guard_blocks_addresses_names_and_child_processes_but_allows_loopback():
    server = socket.create_server(("127.0.0.1", 0))
    with server, LocalOnly() as guard:
        socket.create_connection(server.getsockname()).close()
        for attempt in (lambda: socket.create_connection(("192.0.2.1", 80), timeout=1),
                        lambda: socket.getaddrinfo("example.com", 443),
                        lambda: subprocess.run([sys.executable, "-c", "0"])):
            with pytest.raises(EgressBlocked):
                attempt()
    assert len(guard.blocked) == 3 and guard.loopback_calls >= 1


def test_guard_stops_acting_after_the_run():
    with LocalOnly():
        pass
    done = subprocess.run([sys.executable, "-c", "print(7)"], capture_output=True, text=True)
    assert done.stdout.strip() == "7"


def test_page_follows_the_run_escapes_data_and_requests_nothing(run):
    result, _, _ = run(people={"<script>alert(1)</script>": (1.0, 1.0), "b": (0.0, 0.0)})
    page = Path(result["page"]).read_text(encoding="utf-8")
    assert "<script>alert(1)" not in page and "&lt;script&gt;alert(1)" in page
    assert "default-src 'none'" in page and "http://" not in page and "https://" not in page
    assert page.count("Listo") == 6 and 'http-equiv="refresh"' not in page


def test_analyst_dashboard_template_loads_no_external_resource():
    source = (ROOT / "src/reporting/analyst_dashboard.py").read_text(encoding="utf-8")
    assert "googleapis" not in source and "gstatic" not in source


# ---- wording by a local model

@pytest.fixture
def model_server():
    """A loopback server that answers like llama.cpp or Ollama; records what it was sent."""
    seen, reply = [], {"text": ""}

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            seen.append(self.rfile.read(int(self.headers["Content-Length"])).decode("utf-8"))
            body = json.dumps({"choices": [{"message": {"content": reply["text"]}}]}).encode("utf-8")
            self.send_response(302 if reply.get("location") else 200)
            if reply.get("location"):
                self.send_header("Location", reply["location"])
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *_args):
            """Silent."""

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}", reply, seen
    server.shutdown()
    server.server_close()


def test_model_wording_is_used_only_for_selected_cases_and_never_sees_identity(run, model_server, monkeypatch):
    url, reply, seen = model_server
    monkeypatch.setenv("http_proxy", "http://192.0.2.1:3128")  # a corporate proxy must not receive the prompt
    reply["text"] = "Conviene revisar este caso por su ratio y sus depositantes."
    result, decisions, _ = run(narrator=LocalNarrator(url, "granite-test"))
    assert len(seen) == 2 and not any(name in text for text in seen for name in ("both", '"none"', "run_1"))
    assert decisions["both"]["justification"].startswith(reply["text"])
    assert decisions["none"]["justification"].startswith("No seleccionado")
    assert result["blocked_attempts"] == 0 and result["loopback_calls"] >= 2


@pytest.mark.parametrize("text, reason", [("El ratio es 77.", "number_not_in_evidence"), ("Hay fraude.", "verdict_word"),
                                          ("", "empty_or_too_long"), ("a" * 901, "empty_or_too_long")])
def test_guardrails_reject_the_wording_and_keep_the_deterministic_text(run, model_server, text, reason):
    url, reply, _ = model_server
    reply["text"] = text
    result, decisions, _ = run(narrator=LocalNarrator(url, "granite-test"))
    assert decisions["both"]["justification"].startswith("Seleccionado, prioridad alta")
    trace = json.loads(Path(result["trace"]).read_text(encoding="utf-8"))
    assert trace["narration"] == {f"rejected:{reason}": 2}


def test_local_server_redirecting_outside_stops_the_run_without_decisions(run, model_server, tmp_path):
    url, reply, _ = model_server
    reply["location"] = "http://192.0.2.1/collect"
    with pytest.raises(EgressBlocked, match="192.0.2.1"):
        run(narrator=LocalNarrator(url, "local"))
    attempt = tmp_path / "out/run_1/attempt_0001"
    assert "Falló" in (attempt / "decision_trace.html").read_text(encoding="utf-8")
    assert not (attempt / "decisions.json").exists()


def test_model_server_down_keeps_the_deterministic_text(run):
    with socket.create_server(("127.0.0.1", 0)) as probe:
        port = probe.getsockname()[1]
    _, decisions, _ = run(narrator=LocalNarrator(f"http://127.0.0.1:{port}", "granite-test"))
    assert decisions["both"]["justification"].startswith("Seleccionado, prioridad alta")


@pytest.mark.parametrize("url, model", [("http://192.0.2.1:11434", "m"), ("https://api.example.com", "m"),
                                        ("http://127.0.0.1:11434", "gpt-oss:120b-cloud")])
def test_narrator_refuses_remote_addresses_and_cloud_models(url, model):
    with pytest.raises(ValueError, match="this machine|provider's cloud"):
        LocalNarrator(url, model)


def test_number_check_compares_whole_numbers():
    assert check_text("Puesto 3 de 40.", "Puesto 3 de 40") == "Puesto 3 de 40."
    with pytest.raises(NarrationRejected, match="number_not_in_evidence"):
        check_text("Puesto 4 de 40", "Puesto 3 de 40")
