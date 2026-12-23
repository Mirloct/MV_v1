"""The agent orders the top 5% by the owner's list of variables, on this machine and with editable weights.

Inputs: synthetic v3 cases whose right order is known by construction.
Created: 2026-12-22
"""
from __future__ import annotations

import csv
import hashlib
import json
import socket
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

from agentic.indicators import summarize
from agentic.local_guard import EgressBlocked, LocalOnly
from agentic.priorities import PRIORITIES, columns_for, load_priorities
from agentic.run import prioritize
from src.evaluation.pattern_registry import PatternRegistryError

ROOT = Path(__file__).resolve().parents[1]
MONTHS = [f"2025{m:02d}" for m in range(1, 13)] + [f"2026{m:02d}" for m in range(1, 11)]  # ends in October, not seasonal
SEASONAL = {3, 4, 5, 7, 11, 12}
LISTED = {"nombre": "Listas negativas", "columna": "listas", "importancia": "alta", "siempre_arriba_desde": 1}
WEALTH = {"nombre": "Desbalance patrimonial", "columna": "abonos", "entre": "haber", "importancia": "alta"}
DEBT = {"nombre": "Endeudamiento", "columna": "deuda", "importancia": "baja"}


def _history(**changes):
    """Salary 1000 and inflow 1000, no lists, small debt. Each change is ``f(month index) -> value``."""
    plain = {"abonos": lambda i: 1000.0, "haber": lambda i: 1000.0, "deuda": lambda i: 500.0, "listas": lambda i: 0}
    return [{"period": m, **{k: f(i) for k, f in {**plain, **changes}.items()}} for i, m in enumerate(MONTHS)]


def _case(name, percentile=96.0, state="nuevo", **changes):
    score = {"raw": 1.0, "percentile": percentile, "p_value": None}
    return {"case_id": "CASO_" + "".join(filter(str.isalnum, name)), "entity_ref": name, "rank": 1, "flagged_periods": [MONTHS[-1]],
            "representative_period": MONTHS[-1], "scores": {k: score for k in ("iforest", "vae", "combined")},
            "detectors": {"in_if_top": True, "in_vae_top": True, "selected_by": "combined"}, "drivers": [],
            "history": _history(**changes), "criteria": [],
            "review": {"state": state, "discarded_periods": [], "confirmed_periods": [], "last_review_date": None,
                       "in_grace": False, "material_change": None, "hidden_in_dashboard": False, "label": "Caso nuevo"},
            "data_quality": []}


def _plain(count=12):
    return [_case(f"normal{i}", 95.0 + i / 100) for i in range(count)]


def _late(value, start=16, plain=1000.0):
    return lambda i: value if i >= start else plain


@pytest.fixture
def run(tmp_path):
    def _go(cases, origin="synthetic", variables=(LISTED, WEALTH, DEBT), real=(), **settings):
        document = {"schema_version": "3.0.0", "cases": cases, "criteria_catalog": [],
                    "run": {"run_id": "r1", "created_at": "2026-12-01T00:00:00+00:00", "data_origin": origin,
                            "entity_ref_method": "plain", "models": {"combiner": "stacked"}, "config_sha256": None, "code_version": None,
                            "periods": {"panel_start": MONTHS[0], "panel_end": MONTHS[-1], "scored_periods": [MONTHS[-1]]}},
                    "selection": {"percentile": 95, "unit": "entity", "entity_aggregation": "max", "population_entities": 100,
                                  "selected_entities": len(cases), "tie_rule": "include_ties"},
                    "review_memory": {"applied": False, "grace_months": 0, "discarded_action": "flag", "files": []}}
        config = {**yaml.safe_load(PRIORITIES.read_text(encoding="utf-8")), "modelos_lenguaje": [], **settings}
        config["variables"] = {"sintetica": list(variables), "real": list(real)}
        (tmp_path / "top5.json").write_text(json.dumps(document), encoding="utf-8")
        (tmp_path / "prioridades.yaml").write_text(yaml.safe_dump(config), encoding="utf-8")
        return prioritize(top5_path=tmp_path / "top5.json", priorities_path=tmp_path / "prioridades.yaml",
                          out_root=tmp_path / "out", log_path=tmp_path / "log.jsonl")
    return _go


def _names(result):
    return [item["case_id"][5:] for item in result["queue"]]


def _rows(result):
    with open(result["queue_csv"], encoding="utf-8-sig") as stream:
        return {row["persona"]: row for row in csv.DictReader(stream)}


# ---- what the owner asked for

def test_dealings_with_listed_people_open_the_queue_whatever_the_score(run):
    listed = _case("listado", 95.0, listas=lambda i: 1 if i == len(MONTHS) - 6 else 0)
    result = run([_case("patrimonio", 100.0, abonos=_late(20000.0)), listed, *_plain()], tamano_cola=1)
    assert _names(result)[:2] == ["listado", "patrimonio"]
    assert _rows(result)["listado"]["criticidad"] == "critica"


@pytest.mark.parametrize("flag", [True, 1, "1"])
def test_a_listed_dealing_counts_as_a_flag_or_text_and_after_the_month_the_model_marked(run, flag):
    listed = _case("listada", 95.0, listas=lambda i: flag if i == len(MONTHS) - 1 else type(flag)(0))
    listed.update(representative_period=MONTHS[-3], flagged_periods=[MONTHS[-3]])
    result = run([_case("otra", 99.9, abonos=_late(6000.0)), listed])
    assert _names(result)[0] == "listada" and MONTHS[-1] in _rows(result)["listada"]["motivo"]


def test_a_listed_column_without_numbers_stops_the_agent_naming_it(run):
    with pytest.raises(ValueError, match="listas.*'SI'"):
        run([_case("a", listas=lambda i: "SI")])


def test_every_listed_case_is_for_this_month_even_beyond_the_queue_size(run):
    cases = [_case(f"listado{i}", listas=_late(2, plain=0)) for i in range(3)]
    marks = _rows(run([*cases, *_plain()], tamano_cola=1))
    assert [marks[f"listado{i}"]["marca"] for i in range(3)] == ["investigar este mes"] * 3
    assert marks["normal0"]["marca"] == "en reserva"


def test_debt_alone_does_not_take_the_top_but_does_not_hide_an_important_case(run):
    debt = _late(60000.0, plain=500.0)
    result = run([_case("deuda", 100.0, deuda=debt), _case("ambos", 95.0, abonos=_late(6000.0), deuda=debt), *_plain()])
    assert _names(result)[0] == "ambos"
    rows = _rows(result)
    assert rows["deuda"]["criticidad"] == "baja" and "importancia baja" in rows["deuda"]["motivo"]


def test_changing_the_importance_in_the_list_changes_the_order(run):
    cases = [_case("deuda", deuda=_late(60000.0, plain=500.0)), _case("patrimonio", abonos=_late(6000.0)), *_plain()]
    assert _names(run(cases))[0] == "patrimonio"
    swapped = (LISTED, {**WEALTH, "importancia": "baja"}, {**DEBT, "importancia": "alta"})
    assert _names(run(cases, variables=swapped))[0] == "deuda"

    def first(wealth, debt):
        return _names(run(cases, variables=(LISTED, {**WEALTH, "importancia": wealth}, {**DEBT, "importancia": debt})))[0]
    assert (first("alta", "media"), first("media", "alta")) == ("patrimonio", "deuda")


def test_a_variable_that_worries_when_it_falls(run):
    cases = [_case("cae", saldo=_late(100.0, plain=5000.0)), _case("sube", saldo=_late(90000.0, plain=5000.0))]
    cases += [_case(f"normal{i}", saldo=lambda i: 5000.0 + i) for i in range(12)]
    falls = {"nombre": "Saldo", "columna": "saldo", "importancia": "alta", "sentido": "baja"}
    assert _names(run(cases, variables=[falls]))[0] == "cae"
    assert _names(run(cases, variables=[{**falls, "sentido": "sube"}]))[0] == "sube"


def test_one_sale_a_bonus_or_a_misloaded_salary_is_not_a_sustained_imbalance(run):
    last = len(MONTHS) - 1
    cases = [_case("sostenido", 95.0, abonos=_late(6000.0)), _case("venta", 99.0, abonos=lambda i: 30000.0 if i == last else 1000.0),
             _case("bono", 99.0, abonos=lambda i: 9000.0 if int(MONTHS[i][4:]) in SEASONAL else 1000.0),
             _case("haber", 99.0, haber=lambda i: 10.0 if i == last else 1000.0), *_plain()]
    rows = _rows(run(cases))
    assert rows["sostenido"]["posicion"] == "1"
    assert [rows[name]["puntos"] for name in ("venta", "bono", "haber")] == ["0.0"] * 3


def test_real_run_uses_only_the_real_list(run):
    cases = [_case("deuda", deuda=_late(60000.0, plain=500.0)), _case("listado", listas=_late(3, plain=0)), *_plain()]
    assert _names(run(cases, origin="real", real=[{**DEBT, "importancia": "alta"}]))[0] == "deuda"
    with pytest.raises(ValueError, match="variables.real is empty"):
        run(cases, origin="real")


def test_missing_data_is_not_zero_and_a_missing_column_is_named(run):
    result = run([_case("ciego", 100.0, abonos=lambda i: None, listas=lambda i: None), *_plain()])
    assert _names(result)[-1] == "ciego" and _rows(result)["ciego"]["criticidad"] == "abstencion"
    absent = {"nombre": "Otra", "columna": "no_existe", "importancia": "alta"}
    page = Path(run(_plain(), variables=[WEALTH, absent])["page"]).read_text(encoding="utf-8")
    assert "Columnas de tu lista que no están en la base: no_existe" in page
    with pytest.raises(ValueError, match="no_existe"):
        run(_plain(), variables=[absent])


def test_ties_follow_confirmed_before_then_percentile(run):
    result = run([_case("bajo", 95.5), _case("alto", 99.0), _case("confirmado", 95.1, state="previamente_confirmado")])
    assert _names(result) == ["confirmado", "alto", "bajo"]


@pytest.mark.parametrize("change, message", [
    ({"tamano_cola": 0}, "tamano_cola"),
    ({"variables": [{**DEBT, "importancia": "enorme"}]}, "importancia must be one of"),
    ({"variables": [{**DEBT, "sentdo": "baja"}]}, "unknown fields"),
    ({"variables": [{"nombre": "Sin columna", "importancia": "alta"}]}, "needs nombre and columna"),
    ({"criticidad": {"alta": 50}}, "criticidad"),
    ({"importancia": {"alta": -1, "media": 1, "baja": 0}}, "negative"),
])
def test_mistake_in_the_priorities_stops_with_its_reason_on_the_page(run, tmp_path, change, message):
    with pytest.raises(ValueError, match=message):
        run([_case("p")], **change)
    folder = tmp_path / "out/r1/attempt_0001"
    assert "Falló" in (folder / "decisiones.html").read_text(encoding="utf-8")
    assert not (folder / "decisiones.json").exists()


def test_shipped_file_has_the_synthetic_list_and_waits_for_the_real_one():
    pinned = [v["columna"] for v in load_priorities()["variables"]["sintetica"] if "siempre_arriba_desde" in v]
    assert pinned == ["depositantes_lista"]
    assert {"depositantes_lista", "income", "deuda_total"} <= columns_for(PRIORITIES, "synthetic")


# ---- language models

class _Stub:
    """Finds urgent whoever has no debt data, which the other experts ignore; keeps what it was shown."""
    seen: list = []

    def __init__(self, path):
        if path.name == "falta.gguf":
            raise ValueError(f"the file {path.name} does not exist")

    def intensity(self, instructions, table):
        self.seen.append(instructions + table)
        return float("sin dato" in table.splitlines()[-1]), 1.0

    def shares(self, instructions, table):
        """Always "investigate": filtering is tested with ``_Filter``."""
        return np.eye(10)[0], 1.0


def test_language_model_votes_with_its_weight_and_never_sees_the_person(run, monkeypatch):
    monkeypatch.setattr("agentic.llm_expert.LocalModel", _Stub)
    cases = [_case("PERSONA1", 99.0), _case("PERSONA2", 95.5, deuda=lambda i: None)]
    model = {"nombre": "uno", "archivo": "uno.gguf", "peso": 0}
    silent = run(cases, modelos_lenguaje=[model])
    assert _names(silent) == ["PERSONA1", "PERSONA2"] and _rows(silent)["PERSONA2"]["uno"] == "0.5"
    assert _names(run(cases, modelos_lenguaje=[{**model, "peso": 1}])) == ["PERSONA2", "PERSONA1"]
    assert "Endeudamiento (importancia baja)" in _Stub.seen[0] and not any("PERSONA" in text for text in _Stub.seen)


def test_a_model_alone_cannot_raise_a_case_in_which_no_important_variable_moved(run, monkeypatch):
    monkeypatch.setattr("agentic.llm_expert.LocalModel", _Stub)
    cases = [_case("ruido", 99.9, deuda=lambda i: None), _case("abonos", 95.1, abonos=lambda i: 4000.0 if i >= 20 else 1000.0)]
    result = run(cases, modelos_lenguaje=[{"nombre": "uno", "archivo": "uno.gguf", "peso": 9}])
    assert _names(result) == ["abonos", "ruido"]
    assert float(_rows(result)["ruido"]["puntos"]) > 2 and _rows(result)["ruido"]["criticidad"] == "baja"


def test_language_model_reads_only_the_first_cases_and_the_rest_stay_behind_them(run, monkeypatch):
    monkeypatch.setattr("agentic.llm_expert.LocalModel", _Stub)
    monkeypatch.setattr(_Stub, "seen", [])
    cases = [_case(f"n{i}", 99.0 - i, deuda=lambda i: None) for i in range(4)]
    result = run(cases, modelos_lenguaje=[{"nombre": "uno", "archivo": "uno.gguf", "peso": 1}], casos_por_modelo=2)
    assert len(_Stub.seen) == 2 and _names(result) == ["n0", "n1", "n2", "n3"]
    assert [_rows(result)[n]["uno"] for n in ("n1", "n2")] == ["0.0", ""]


def test_language_model_reads_the_unusual_months_in_words():
    from agentic.llm_expert import case_tables

    variables = [{**WEALTH, "nombre": "Abonos entre haber"}, DEBT, {**DEBT, "nombre": "Saldo", "columna": "saldo"}]
    table = case_tables([_case("a", abonos=lambda i: 9000.0 if i >= 20 else 1000.0), _case("b")], variables)["CASO_a"]
    assert table.splitlines() == [
        "- Abonos entre haber (importancia alta): FUERA DE LO NORMAL 2 de 5 meses (sep 9, oct 9); antes 1",
        "- Endeudamiento (importancia baja): normal", "- Saldo (importancia baja): sin dato"]


def test_a_model_that_is_not_installed_is_reported_and_the_rest_still_order(run, monkeypatch):
    monkeypatch.setattr("agentic.llm_expert.LocalModel", _Stub)
    models = [{"nombre": "falta", "archivo": "falta.gguf", "peso": 1}, {"nombre": "uno", "archivo": "uno.gguf", "peso": 1}]
    result = run([_case("a"), _case("b", deuda=lambda i: None)], modelos_lenguaje=models)
    assert _names(result) == ["b", "a"] and "falta.gguf" in result["missing_models"][0]
    assert "falta.gguf" in Path(result["page"]).read_text(encoding="utf-8")


# ---- filtering by the owner's criterion

class _Filter(_Stub):
    """Cites ``rule`` for every case it reads; keeps the filtering prompts it was shown."""
    rule, ruled = 1, []

    def shares(self, instructions, table):
        self.ruled.append(instructions + table)
        return np.eye(10)[self.rule], 1.0


def _filtered(result):
    with open(result["filtered_csv"], encoding="utf-8-sig") as stream:
        return {row["persona"]: row for row in csv.DictReader(stream)}


QWEN = {"nombre": "qwen", "archivo": "q.gguf", "peso": 1}
NO_CONTROLS = {"activa": True, "criterio": "prompts/criterio_depuracion.md", "umbral": 0.83, "requiere_modelo": True,
               "muestra_control": 0}


def test_owner_criterion_clears_quiet_cases_and_never_the_protected_ones(run, monkeypatch, tmp_path):
    monkeypatch.setattr("agentic.llm_expert.LocalModel", _Filter)
    monkeypatch.setattr(_Filter, "ruled", [])
    cases = [_case("quieto", 99.9), _case("patrimonio", abonos=_late(6000.0)), _case("lista", listas=_late(1, 20, 0)),
             _case("confirmado", state="previamente_confirmado"), *_plain(3)]
    result = run(cases, modelos_lenguaje=[QWEN], depuracion=NO_CONTROLS)
    gone = _filtered(result)
    assert {"patrimonio", "lista", "confirmado"} <= set(_names(result)) and "quieto" not in _names(result)
    assert gone["quieto"]["regla"] == "1" and gone["quieto"]["voto_ponderado"] == "1.0" and len(gone) == 4
    assert set(result["filtered"]) == {c["case_id"] for c in cases if c["entity_ref"] in gone}
    assert len(json.loads(Path(result["decisions"]).read_text(encoding="utf-8"))["decisions"]) == len(cases)
    assert "1. Solo están fuera de lo normal" in _Filter.ruled[0] and not any("PERSONA" in t or "quieto" in t for t in _Filter.ruled)
    data = json.loads(Path(result["indicators"]).read_text(encoding="utf-8"))["depuracion"]
    rows = {row["expert"]: row for row in data["experts"]}
    assert (rows["qwen"]["priority_would_filter"], rows["qwen"]["confirmed_would_filter"]) == (2, 1)
    assert data["protected"] == {"siempre arriba": 1, "confirmado antes": 1}
    assert "Casos depurados" in Path(result["page"]).read_text(encoding="utf-8")


def test_nothing_is_filtered_without_a_language_model_that_reads_the_criterion(run):
    result = run([_case("quieto", 99.9), *_plain(3)], depuracion=NO_CONTROLS)
    assert result["filtered"] == [] and len(result["queue"]) == 4
    assert "no hubo uno cargado" in Path(result["page"]).read_text(encoding="utf-8")


def test_with_more_weight_the_model_decides_alone_and_a_rule_outside_the_criterion_does_not_count(run, monkeypatch):
    monkeypatch.setattr("agentic.llm_expert.LocalModel", _Filter)
    cases = [_case("patrimonio", abonos=_late(6000.0)), *_plain(3)]
    assert "patrimonio" in _names(run(cases, modelos_lenguaje=[QWEN], depuracion=NO_CONTROLS))
    assert "patrimonio" not in _names(run(cases, modelos_lenguaje=[{**QWEN, "peso": 30}], depuracion=NO_CONTROLS))
    monkeypatch.setattr(_Filter, "rule", 7)
    assert run(cases, modelos_lenguaje=[{**QWEN, "peso": 30}], depuracion=NO_CONTROLS)["filtered"] == []


def test_a_few_filtered_cases_come_back_every_month_and_the_draw_repeats(run, monkeypatch):
    monkeypatch.setattr("agentic.llm_expert.LocalModel", _Filter)
    cases = [_case(f"quieto{i}", 99.0 - i) for i in range(8)]
    first = run(cases, modelos_lenguaje=[QWEN], depuracion={**NO_CONTROLS, "muestra_control": 3})
    back = {name for name, row in _rows(first).items() if row["control_depuracion"] == "sí"}
    assert len(back) == 3 and len(first["filtered"]) == 5 and {_rows(first)[n]["marca"] for n in back} == {"investigar este mes"}
    assert {name for name, row in _filtered(first).items() if row["control_depuracion"] == "sí"} == back
    again = run(cases, modelos_lenguaje=[QWEN], depuracion={**NO_CONTROLS, "muestra_control": 3})
    assert {name for name, row in _rows(again).items() if row["control_depuracion"] == "sí"} == back
    assert all("control" not in item["note"]["label"] for item in first["queue"])


def test_a_criterion_without_numbered_rules_stops_with_its_reason(run, tmp_path):
    loose = tmp_path / "criterio.md"
    loose.write_text("Saca lo que no importe.", encoding="utf-8")
    with pytest.raises(ValueError, match="from 1 to 9"):
        run([_case("p")], depuracion={**NO_CONTROLS, "criterio": str(loose)})


# ---- how each expert behaves

def _judged(key, opinions, strong=None, state="nuevo", percentile=96.0):
    readings = [{"nivel": float(name == strong), "cambio": 0.0, "siempre_arriba": False} for name in ("alta", "baja")]
    return {"case_id": key, "opinions": opinions, "readings": readings, "review_state": state, "detectors": {"combined": percentile}}


def test_indicators_tell_who_repeats_who_adds_and_who_agrees_with_past_reviews():
    variables = [{"importancia": "alta"}, {"importancia": "baja"}]
    queue = [_judged("a", {"x": 0.9, "copia": 0.9, "otro": 0.1}, "alta", "previamente_confirmado"),
             _judged("b", {"x": 0.8, "copia": 0.8, "otro": 0.2}, "alta"),
             _judged("c", {"x": 0.1, "copia": 0.1, "otro": 0.9}, "baja", "previamente_descartado"),
             *[_judged(f"z{i}", {"x": 0.0, "copia": 0.0, "otro": 0.3 * (i == 0)}, percentile=99.0) for i in range(3)]]
    data = summarize(queue, variables, {"x": 1.0, "copia": 1.0, "otro": 1.0}, 20, {"x": 1.5})
    rows = {row["expert"]: row for row in data["experts"]}
    assert data["top_size"] == 2 and data["repeated_pairs"] == [["copia", "x"]]
    assert (rows["x"]["priority_in_top"], rows["x"]["only_this_expert"], rows["x"]["auc_reviewed"]) == (2, 0, 1.0)
    assert (rows["otro"]["only_low_in_top"], rows["otro"]["only_this_expert"], rows["otro"]["auc_reviewed"]) == (1, 2, 0.0)
    assert rows["x"]["seconds_per_case"] == 1.5 and rows["combined"]["changes_the_queue"] is None


def test_selection_rejects_an_expert_that_repeats_and_keeps_one_that_adds():
    from agentic.evaluacion.evaluate import select

    def bank(seed):
        importance = [3, 3, 3, 0, 0, 0, 0, 0]
        half, rest = [1, 1, 0, 0.5, 0.5, 0, 0, 0], [0, 0, 1, 0.4, 0, 0.4, 0, 0]
        return {"seed": seed, "importance": importance, "pinned": [False] * 8,
                "views": {"a": half, "copia_de_a": half, "distinto": rest, "score IF + VAE": [96.0] * 8}}

    steps = select([bank(i) for i in range(4)], ["a", "copia_de_a", "distinto"], ("a",))
    assert [step["entra"] for step in steps] == ["a", "distinto"] and steps[1]["aporte"] > 0


def test_report_chapter_shows_the_indicators_in_both_formats_and_says_when_the_agent_failed(run):
    from src.reporting.agent_section import agent_html, agent_markdown

    result = run([_case("patrimonio", abonos=_late(6000.0)), *_plain()])
    context = {"agent_indicators": {"status": "executed", **json.loads(Path(result["indicators"]).read_text(encoding="utf-8"))}}
    for text in (agent_markdown(context), agent_html(context)):
        assert "Isolation Forest (score)" in text and "Cambio frente a su historia" in text and "1 de 4" in text
    assert "orden estadístico" in agent_html({"agent_indicators": {"status": "failed"}}) and agent_html({}) == ""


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


def test_installer_joins_the_parts_and_rejects_a_file_that_is_not_the_evaluated_one(tmp_path):
    from agentic.instalar import fetch

    source, target = tmp_path / "release", tmp_path / "modelos"
    source.mkdir(), target.mkdir()
    (source / "m.parte0").write_bytes(b"primera ")
    (source / "m.parte1").write_bytes(b"segunda")
    item = {"archivo": "m.gguf", "partes": ["m.parte0", "m.parte1"],
            "sha256": hashlib.sha256(b"primera segunda").hexdigest()}
    assert fetch(source.as_uri(), item, target).read_bytes() == b"primera segunda"

    (target / "m.gguf").unlink()
    (source / "m.parte1").write_bytes(b"cortada")
    with pytest.raises(SystemExit):
        fetch(source.as_uri(), item, target)
    assert list(target.iterdir()) == []


def test_every_model_that_votes_can_be_installed_from_the_repository():
    catalogue = json.loads((ROOT / "agentic" / "config" / "descargas.json").read_text(encoding="utf-8"))
    settings = yaml.safe_load((ROOT / "agentic" / "config" / "prioridades.yaml").read_text(encoding="utf-8"))
    assert {m["archivo"] for m in settings["modelos_lenguaje"]} <= {m["archivo"] for m in catalogue["modelos"]}
