"""Person-months already alerted do not come out again, and only those.

Inputs: a synthetic P95 package exported with src/evaluation/agent_export.py.
Created: 2026-12-22
"""
from __future__ import annotations

import json
import logging
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from src.data.loader import PanelSchema
from src.evaluation.agent_export import export_agent_package
from src.evaluation.investigation_export import build_top5_export
from src.evaluation.past_alerts import alerted_months, alerts_file, read_alerts, record_alerts
from src.reporting.statistical_dashboard import build_statistical_dashboard
from tests.test_analyst_dashboard import CaseStateTests

MONTHS = ["2026-10", "2026-11"]


@pytest.fixture
def package(tmp_path):
    """100 people; the five highest are over the cut in both months, P094 only in November."""
    ids = [f"0{i:03d}" for i in range(100)]
    frame = pd.DataFrame([{"id": e, "month": m, "abonos": 1.0} for e in ids for m in MONTHS])
    score = [float(int(e)) - (50 if e == "0094" and m == "2026-10" else 0) for e, m in zip(frame["id"], frame["month"])]
    records = frame[["id", "month"]].assign(anomaly_score=score)
    result = export_agent_package(entity_records=frame, schema=PanelSchema("month", "id", None),
                                  model_scores={d: {e: float(int(e)) for e in ids} for d in ("iforest", "vae")}, model_tables={},
                                  score_records={d: records for d in ("iforest", "vae")}, oot_periods=MONTHS, run_id="r2",
                                  out_dir=str(tmp_path))
    return result["cases_json"]


def _export(package, tmp_path, alerted=None):
    built = build_top5_export(cases_path=package, review_path=None, out_dir=str(tmp_path / "o"), synthetic=True, alerted=alerted)
    document = json.loads(Path(built["json"]).read_text(encoding="utf-8"))
    return document, {c["entity_ref"]: c["flagged_periods"] for c in document["cases"]}


def test_people_alerted_in_all_their_months_are_left_out_and_a_new_month_brings_them_back(package, tmp_path):
    _, everyone = _export(package, tmp_path)
    assert everyone["0099"] == ["202610", "202611"]
    document, left = _export(package, tmp_path, {"0099": {"202610", "202611"}, "0098": {"202610"}})
    assert set(everyone) - set(left) == {"0099"} and left["0098"] == ["202611"]
    assert document["selection"]["already_alerted_entities"] == 1


def test_a_person_only_one_detector_marks_is_alerted_only_in_that_month(tmp_path):
    """The forest alone marks 0050 in October. Fusion never does, so November was stored as alerted too and stayed hidden."""
    frame = pd.MultiIndex.from_product([[f"0{i:03d}" for i in range(100)], MONTHS], names=["id", "month"]).to_frame(index=False)
    frame["abonos"] = 1.0
    quiet = frame[["id", "month"]].assign(anomaly_score=frame["id"].astype(float))
    forest = quiet.copy()
    forest.loc[(frame["id"] == "0050") & (frame["month"] == "2026-10"), "anomaly_score"] = 500.0
    records = {"iforest": forest, "vae": quiet, "fusion": quiet}
    top = {d: r.groupby("id")["anomaly_score"].max().to_dict() for d, r in records.items()}
    cases = export_agent_package(entity_records=frame, schema=PanelSchema("month", "id", None), model_scores=top, model_tables={},
                                 score_records=records, oot_periods=MONTHS, run_id="r3", out_dir=str(tmp_path))["cases_json"]
    document, alerted = _export(cases, tmp_path)
    assert alerted["0050"] == ["202610"] and alerted["0099"] == ["202610", "202611"]
    assert {c["entity_ref"]: c["representative_period"] for c in document["cases"]}["0050"] == "202610"


def test_second_run_repeats_nothing_and_repeating_a_run_keeps_its_own_cases(package, tmp_path):
    path = alerts_file(tmp_path / "alertas", synthetic=True)
    _, first = _export(package, tmp_path)
    assert record_alerts(path, "r1", first) == sum(map(len, first.values()))
    _, second = _export(package, tmp_path, alerted_months(path, "r2"))
    assert second == {}
    assert alerted_months(path, "r1") == {}
    assert record_alerts(path, "r2", first) == 0


def test_ids_keep_their_leading_zeros_and_a_spanish_excel_copy_is_read(tmp_path):
    path = tmp_path / "alertas_pasadas.csv"
    record_alerts(path, "r1", {"0012": ["202611"]})
    path.write_text(path.read_text(encoding="utf-8-sig").replace(",", ";"), encoding="utf-8-sig")
    assert alerted_months(path, "r2") == {"0012": {"202611"}}


def test_the_panel_keeps_the_declared_id_as_the_alerts_file_writes_it(tmp_path):
    from src.data.loader import load_or_generate_panel

    path = tmp_path / "data.csv"
    path.write_text("codclavepartycli,codmes,abonos\n0012,202611,5\n9007199254740993,202611,7\n", encoding="utf-8")
    frame, _ = load_or_generate_panel(str(path), time_column="codmes", entity_column="codclavepartycli")
    assert frame["codclavepartycli"].tolist() == ["0012", "9007199254740993"]


@pytest.mark.parametrize("month", ["202613", "2026-11", ""])
def test_unreadable_month_stops_naming_the_line(tmp_path, month):
    path = tmp_path / "a.csv"
    path.write_text(f"codclavepartycli,codmes\nA,202611\nB,{month}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="line 3"):
        read_alerts(path)


def test_synthetic_and_real_runs_do_not_share_the_file(tmp_path):
    assert alerts_file(tmp_path, True) != alerts_file(tmp_path, False)


def test_dashboard_follows_the_agent_queue_with_criticality_and_reason(package, tmp_path):
    note = {"criticality": "alta", "label": "Alta, investigar este mes", "why": "abonos 4 veces el haber"}
    out = tmp_path / "d.html"
    built = build_statistical_dashboard(cases_path=package, out_path=str(out), queue=[
        {"entity_id": "0096", "note": note}, {"entity_id": "0099", "note": note}])
    page = out.read_text(encoding="utf-8")
    assert built["shown"] == 2 and "0098" not in page.split("<tbody", 1)[1].split("</tbody>", 1)[0]
    assert page.index('data-id="0096"') < page.index('data-id="0099"')
    assert "Alta, investigar este mes" in page and "abonos 4 veces el haber" in page and "priorizada por el agente local" in page
    CaseStateTests()._run("""
        check.equal(ACTIVE_TAB, 'all'); check.equal(rows.filter(r => !r.hidden).length, 2);
        check.equal(String(get('queueKpiValue').textContent), '2');
        setActiveTab('intersection'); flush();
        check.equal(rows.filter(r => !r.hidden).length, COUNTS.intersection);
    """, html=page)


def test_run_without_new_cases_says_so_instead_of_an_unexplained_empty_page(package, tmp_path):
    out = tmp_path / "d.html"
    assert build_statistical_dashboard(cases_path=package, out_path=str(out), queue=[])["shown"] == 0
    assert "Sin casos nuevos" in out.read_text(encoding="utf-8")


def test_pipeline_shows_the_agent_order_and_stores_alerts_only_when_the_dashboard_was_published(package, tmp_path):
    import main

    built = build_top5_export(cases_path=package, review_path=None, out_dir=str(tmp_path / "o"), synthetic=True)
    cases = json.loads(Path(built["json"]).read_text(encoding="utf-8"))["cases"]
    export, top5 = {"value": {"cases_json": package}}, {"value": built}
    ranked = [{"case_id": c["case_id"], "note": {"label": "x"}} for c in reversed(cases)]
    shown = main._dashboard_queue(export, top5, {"value": {"queue": ranked}})
    assert [i["entity_id"] for i in shown] == [c["entity_ref"] for c in reversed(cases)]
    fallback = main._dashboard_queue(export, top5, {"value": None})
    assert [(i["entity_id"], i["note"]) for i in fallback] == [(c["entity_ref"], None) for c in cases]

    config = SimpleNamespace(past_alerts_enabled=True, past_alerts_dir=str(tmp_path / "alertas"))
    stored = alerts_file(config.past_alerts_dir, synthetic=True)
    main._record_alerts_phase(config, export, top5, None, "r2", True, logging.getLogger("t"))
    assert not stored.exists()
    main._record_alerts_phase(config, export, top5, "d.html", "r2", True, logging.getLogger("t"), [cases[0]["case_id"]])
    assert alerted_months(stored, "r3") == {c["entity_ref"]: set(c["flagged_periods"]) for c in cases[1:]}
