"""The mixture of experts orders the top 5% by business priorities, locally and with editable weights.

Inputs: synthetic v3 cases whose right order is known by construction.
Created: 2026-12-22
"""
from __future__ import annotations

import copy
import csv
import json
import socket
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from agentic.experts import consult
from agentic.local_guard import EgressBlocked, LocalOnly
from agentic.run import PRIORITIES, load_priorities, prioritize
from src.evaluation.pattern_registry import PatternRegistryError

ROOT = Path(__file__).resolve().parents[1]
MONTHS = [f"2025{m:02d}" for m in range(1, 13)] + [f"2026{m:02d}" for m in range(1, 11)]  # ends in October, not seasonal
COLUMNS = {"abonos_mes": "abonos", "haber_mensual": "haber", "cargos_mes": "cargos", "saldo_medio": "saldo",
           "n_depositantes_lista_negativa": "listas"}
SEASONAL = {3, 4, 5, 7, 11, 12}
SHARED = yaml.safe_load((ROOT / "configs/investigation_criteria.yaml").read_text(encoding="utf-8"))


def _history(**changes):
    """Salary 1000, inflow 1000, spends most of it. Each change is ``f(month index) -> value``."""
    plain = {"abonos": lambda i: 1000.0, "haber": lambda i: 1000.0, "cargos": lambda i: 950.0, "saldo": lambda i: 500.0,
             "listas": lambda i: 0}
    return [{"period": m, **{k: f(i) for k, f in {**plain, **changes}.items()}} for i, m in enumerate(MONTHS)]


def _case(name, percentile=96.0, state="nuevo", flagged=("202610",), history=None, **changes):
    score = {"raw": 1.0, "percentile": percentile, "p_value": None}
    return {"case_id": "CASO_" + "".join(filter(str.isalnum, name)), "entity_ref": name, "rank": 1, "flagged_periods": list(flagged),
            "representative_period": flagged[-1], "scores": {k: score for k in ("iforest", "vae", "combined")},
            "detectors": {"in_if_top": True, "in_vae_top": True, "selected_by": "combined"}, "drivers": [],
            "history": history or _history(**changes), "criteria": [],
            "review": {"state": state, "discarded_periods": [], "confirmed_periods": [], "last_review_date": None,
                       "in_grace": False, "material_change": None, "hidden_in_dashboard": False, "label": "Caso nuevo"},
            "data_quality": []}


def _late(value, start=16, plain=1000.0):
    return lambda i: value if i >= start else plain


@pytest.fixture
def run(tmp_path):
    def _go(cases, **settings):
        document = {"schema_version": "3.0.0", "cases": cases, "criteria_catalog": [],
                    "run": {"run_id": "r1", "created_at": "2026-12-01T00:00:00+00:00", "data_origin": "synthetic",
                            "entity_ref_method": "plain", "models": {"combiner": "stacked"}, "config_sha256": None, "code_version": None,
                            "periods": {"panel_start": MONTHS[0], "panel_end": MONTHS[-1], "scored_periods": [MONTHS[-1]]}},
                    "selection": {"percentile": 95, "unit": "entity", "entity_aggregation": "max", "population_entities": 100,
                                  "selected_entities": len(cases), "tie_rule": "include_ties"},
                    "review_memory": {"applied": False, "grace_months": 0, "discarded_action": "flag", "files": []}}
        config = {**yaml.safe_load(PRIORITIES.read_text(encoding="utf-8")), **settings}
        (tmp_path / "top5.json").write_text(json.dumps(document), encoding="utf-8")
        (tmp_path / "prioridades.yaml").write_text(yaml.safe_dump(config), encoding="utf-8")
        (tmp_path / "criteria.yaml").write_text(yaml.safe_dump({**SHARED, "columns": COLUMNS}), encoding="utf-8")
        return prioritize(top5_path=tmp_path / "top5.json", priorities_path=tmp_path / "prioridades.yaml",
                          criteria_path=tmp_path / "criteria.yaml", out_root=tmp_path / "out", log_path=tmp_path / "log.jsonl")
    return _go


def _names(result):
    return [item["case_id"][5:] for item in result["queue"]]


def _opinion(expert, **changes):
    return consult(_case("x", **changes), COLUMNS, SEASONAL, [expert])[expert]["intensity"]


# ---- experts: suspicious stories against innocent look-alikes

def test_sustained_inflow_over_salary_is_an_imbalance_and_a_single_sale_or_bonus_is_not():
    assert _opinion("patrimonial", abonos=_late(10000.0)) == 1.0
    assert _opinion("patrimonial", abonos=lambda i: 30000.0 if i == len(MONTHS) - 1 else 1000.0) == 0.0
    assert _opinion("patrimonial", abonos=lambda i: 9000.0 if int(MONTHS[i][4:]) in SEASONAL else 1000.0) == 0.0


def test_one_misloaded_salary_month_does_not_create_an_imbalance():
    assert _opinion("patrimonial", haber=lambda i: 10.0 if i == len(MONTHS) - 1 else 1000.0) == 0.0


def test_promotion_is_not_a_change_but_new_unexplained_money_is():
    assert _opinion("cambio", abonos=_late(2500.0, 19), haber=_late(2500.0, 19)) == 0.0
    assert _opinion("cambio", abonos=_late(2500.0, 19)) == 1.0


def test_balance_growth_is_measured_against_the_salary_received():
    assert _opinion("acumulacion", saldo=lambda i: 1000.0 * i) == pytest.approx(9 / 12, abs=0.01)
    assert _opinion("acumulacion", saldo=lambda i: 5000.0) == 0.0


def test_missing_salary_or_inflow_is_unknown_not_zero():
    assert _opinion("patrimonial", haber=lambda i: None) is None
    assert _opinion("patrimonial", abonos=lambda i: None) is None


# ---- queue

def test_business_priority_beats_the_most_anomalous_percentile(run):
    result = run([_case("raro", percentile=100.0), _case("patrimonio", percentile=95.1, abonos=_late(8000.0))])
    assert _names(result) == ["patrimonio", "raro"]


def test_ties_follow_confirmed_before_then_percentile(run):
    settings = {"agravantes": {}}
    result = run([_case("bajo", 95.5), _case("alto", 99.0), _case("confirmado", 95.1, state="previamente_confirmado")], **settings)
    assert _names(result) == ["confirmado", "alto", "bajo"]


def test_owner_weights_change_the_order(run):
    cases = [_case("patrimonio", abonos=lambda i: 3500.0), _case("listas", listas=_late(3, plain=0))]
    config = yaml.safe_load(PRIORITIES.read_text(encoding="utf-8"))
    lists_off = copy.deepcopy(config["expertos"])
    lists_off["listas"]["activo"] = False
    lists_first = {**config["puntos_extra"], "patrimonial": 0}
    assert _names(run(cases, puntos_extra=lists_first)) == ["listas", "patrimonio"]
    assert _names(run(cases, expertos=lists_off)) == ["patrimonio", "listas"]


def test_case_without_data_for_the_focus_abstains_and_goes_last(run):
    result = run([_case("ciego", 100.0, abonos=lambda i: None), _case("normal")])
    assert _names(result) == ["normal", "ciego"]
    decision = json.loads(Path(result["decisions"]).read_text(encoding="utf-8"))["decisions"][-1]
    assert decision["criticality"] == "abstencion" and decision["recommended_action"] == "solicitar_informacion"
    assert any("Desbalance patrimonial" in text for text in decision["missing_information"])


def test_queue_size_marks_rows_without_cutting_them(run):
    result = run([_case(f"p{i}", 95 + i) for i in range(3)], tamano_cola=1)
    with open(result["queue_csv"], encoding="utf-8-sig") as stream:
        assert [row["marca"] for row in csv.DictReader(stream)] == ["investigar este mes", "en reserva", "en reserva"]


def test_points_shown_on_the_page_add_up_to_the_total(run, tmp_path):
    result = run([_case("p", state="previamente_confirmado", abonos=lambda i: 10000.0)])
    page = Path(result["page"]).read_text(encoding="utf-8")
    assert "3 por FI-01 con ajuste fuerte; 2 por desbalance patrimonial; +1 por confirmado antes" in page
    with open(result["queue_csv"], encoding="utf-8-sig") as stream:
        assert float(next(csv.DictReader(stream))["puntos"]) == 6.0


@pytest.mark.parametrize("change, message", [
    ({"tamano_cola": 0}, "tamano_cola"),
    ({"criticidad": {"critica": 1, "alta": 3, "media": 2}}, "highest level"),
    ({"puntos_extra": {"inventado": 1}}, "unknown experts"),
    ({"severidad": {"FI-01": 3}}, "severidad has no value"),
])
def test_mistake_in_the_priorities_stops_with_its_reason_on_the_page(run, tmp_path, change, message):
    with pytest.raises(ValueError, match=message):
        run([_case("p")], **change)
    folder = tmp_path / "out/r1/attempt_0001"
    assert "Falló" in (folder / "decisiones.html").read_text(encoding="utf-8")
    assert not (folder / "decisiones.json").exists()


def test_shipped_priorities_are_valid():
    assert load_priorities(PRIORITIES)["expertos"]["patrimonial"]["activo"]


# ---- optional language model

class _Stub:
    """Finds urgent whoever has the highest ratio in the last row; keeps what it was shown."""
    seen: list = []

    def __init__(self, path):
        assert path == "modelo.gguf"

    def intensity(self, instructions, table):
        self.seen.append(table)
        return float(table.splitlines()[-1].split(" | ")[1]) / 100, 1.0


def test_language_model_adds_points_by_relative_urgency_and_never_sees_the_person(run, monkeypatch):
    monkeypatch.setattr("agentic.llm_expert.LocalModel", _Stub)
    cases = [_case("PERSONA1", 99.0, abonos=lambda i: 1000.0), _case("PERSONA2", 95.5, abonos=lambda i: 1010.0 if i < 21 else 1300.0)]
    setting = {"activo": True, "archivo": "modelo.gguf", "puntos": 1.0}
    assert _names(run(cases, puntos_extra={"patrimonial": 0})) == ["PERSONA1", "PERSONA2"]
    result = run(cases, puntos_extra={"patrimonial": 0}, modelo_lenguaje=setting)
    assert _names(result) == ["PERSONA2", "PERSONA1"]
    assert _Stub.seen and not any("PERSONA" in table for table in _Stub.seen)
    assert json.loads(Path(result["decisions"]).read_text(encoding="utf-8"))["model"].endswith("modelo.gguf")


def test_active_language_model_without_its_file_stops_with_the_path(run):
    with pytest.raises(ValueError, match="no_existe.gguf"):
        run([_case("p")], modelo_lenguaje={"activo": True, "archivo": "no_existe.gguf", "puntos": 1.0})


# ---- evidence

def test_pruning_drops_an_expert_that_hurts_and_keeps_the_one_that_orders_the_queue():
    from agentic.evaluacion.evaluate import CONFIG, everything_on, prune

    bank = [{**_case(f"imp{i}", 95.5, abonos=_late(3000.0 + 400 * i)), "relevance": 3} for i in range(3)]
    bank += [{**_case(f"raro{i}", 99.9, flagged=("202608", "202610")), "relevance": 0} for i in range(30)]
    reduced, rounds = prune([bank], everything_on(yaml.safe_load(CONFIG.read_text(encoding="utf-8"))))
    assert rounds[-1]["removed"] is None and reduced["expertos"]["listas"]["activo"]
    assert reduced["puntos_extra"]["atipicidad"] == 0
    assert reduced["expertos"]["patrimonial"]["activo"] or reduced["expertos"]["cambio"]["activo"]


# ---- audit, page and network

def test_repeating_gives_the_same_decisions_and_extends_the_log(run, tmp_path):
    cases = [_case("a", abonos=_late(4000.0)), _case("b")]
    first, second = run(cases), run(cases)
    assert first["queue"] == second["queue"] and (first["audit_seq"], second["audit_seq"]) == (1, 2)
    lines = [json.loads(line) for line in (tmp_path / "log.jsonl").read_text(encoding="utf-8").splitlines()]
    assert lines[1]["prev_sha256"] == lines[0]["sha256"]


def test_edited_log_stops_the_next_run(run, tmp_path):
    run([_case("a")])
    log = tmp_path / "log.jsonl"
    log.write_text(log.read_text(encoding="utf-8").replace('"baja": 1', '"baja": 0'), encoding="utf-8")
    with pytest.raises(PatternRegistryError):
        run([_case("a")])


def test_page_escapes_data_and_asks_for_nothing_outside(run):
    page = Path(run([_case("<script>alert(1)</script>")])["page"]).read_text(encoding="utf-8")
    assert "<script>alert(1)" not in page and "&lt;script&gt;alert(1)" in page
    assert "default-src 'none'" in page and "http-equiv=\"refresh\"" not in page
    assert "http://" not in page and "https://" not in page


def test_guard_blocks_addresses_names_and_child_processes_but_allows_loopback():
    with socket.socket() as server:
        server.bind(("127.0.0.1", 0))
        server.listen()
        with LocalOnly() as guard:
            with socket.create_connection(server.getsockname(), timeout=5):
                pass
            for attempt in (lambda: socket.create_connection(("192.0.2.1", 80), timeout=1),
                            lambda: socket.getaddrinfo("example.com", 80), lambda: subprocess.run([sys.executable, "-V"])):
                with pytest.raises(EgressBlocked):
                    attempt()
            assert guard.summary()["blocked_attempts"] == 3
            with pytest.raises(EgressBlocked):  # a library that swallowed the refusal still stops the run
                guard.assert_clean()
    assert subprocess.run([sys.executable, "-V"], capture_output=True).returncode == 0  # the guard ends with the run


def test_analyst_dashboard_template_loads_no_external_resource():
    text = (ROOT / "src/reporting/analyst_dashboard.py").read_text(encoding="utf-8")
    assert "fonts.googleapis.com" not in text.split('"""', 2)[2]
