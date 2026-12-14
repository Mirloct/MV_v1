"""Stage A analyst dashboard: full P95 union, no agent, with review marks (ADR-002).

Data sources / inputs: synthetic person-month panel exported as a P95 package; synthetic review memory.
Created: 2026-12-14
Last modified: 2026-12-14
Changelog: 2026-12-14 — first version.
"""
import json
from pathlib import Path

import pandas as pd
import pytest

from src.data.loader import PanelSchema
from src.evaluation.agent_export import export_agent_package
from src.reporting.report import _hero_html
from src.reporting.statistical_dashboard import build_statistical_dashboard, statistical_selection


@pytest.fixture
def package(tmp_path):
    ids = [f"PERSON_{i:03d}" for i in range(100)]
    frame = pd.DataFrame({"id": ids, "month": ["2026-11"] * 100, "abonos": list(range(100)),
                          "despuestocolaborador": ["Analista"] * 100})
    scores = dict(zip(ids, range(100)))
    records = frame[["id", "month"]].assign(anomaly_score=list(range(100)))
    result = export_agent_package(entity_records=frame, schema=PanelSchema("month", "id", None),
                                  model_scores={"iforest": scores, "vae": scores}, model_tables={},
                                  score_records={"iforest": records, "vae": records},
                                  identity_columns=["despuestocolaborador"],
                                  oot_periods=["2026-11"], run_id="stat", out_dir=str(tmp_path))
    return Path(result["cases_json"])


def _review(tmp_path, marks):
    path = tmp_path / "review_memory.json"
    path.write_text(json.dumps({"cases": [
        {"entity_id": eid, "review_state": state, "review_label": f"etiqueta {eid}",
         "review_hidden_in_dashboard": hidden} for eid, state, hidden in marks]}), encoding="utf-8")
    return str(path)


def test_selection_is_the_whole_p95_union_highest_percentile_first(package):
    cases = json.loads(package.read_text(encoding="utf-8"))
    selection = statistical_selection(cases, None)
    assert selection["status"] == "statistical"
    assert selection["ordered_entity_ids"][0] == "PERSON_099"
    assert set(selection["ordered_entity_ids"]) == {str(c["entity_id"]) for c in cases["cases"]}
    assert selection["review_labels"] == {}


def test_review_marks_label_reviewed_cases_and_hide_only_hidden_ones(package, tmp_path):
    cases = json.loads(package.read_text(encoding="utf-8"))
    review = json.loads(Path(_review(tmp_path, [("PERSON_099", "previamente_descartado", True),
                                                 ("PERSON_098", "previamente_confirmado", False),
                                                 ("PERSON_097", "nuevo", False)])).read_text())
    selection = statistical_selection(cases, review)
    assert "PERSON_099" not in selection["ordered_entity_ids"]
    assert selection["ordered_entity_ids"][0] == "PERSON_098"
    assert selection["review_labels"] == {"PERSON_099": "etiqueta PERSON_099",
                                          "PERSON_098": "etiqueta PERSON_098"}


def test_dashboard_shows_candidates_without_agent_and_prints_review_column(package, tmp_path):
    out = tmp_path / "dashboard.html"
    built = build_statistical_dashboard(
        cases_path=str(package), out_path=str(out),
        review_path=_review(tmp_path, [("PERSON_098", "previamente_descartado", False)]))
    page = out.read_text(encoding="utf-8")
    assert built["shown"] == built["candidates"] > 0
    assert built["population"] == 100
    assert 'data-id="PERSON_099"' in page
    assert "Revisión previa" in page and "etiqueta PERSON_098" in page
    assert "Cola estadística P95, sin agente" in page
    assert "Pendiente de resultado del agente" not in page


def test_report_leads_with_the_statistical_queue_size():
    import main
    assert main._report_headline_counts("statistical_p95", 7, 0.07, 0, 0.0) == {
        "anomaly_rate": 0.07, "n_anomalies": 7}
    assert ">7<" in _hero_html({"analyst_queue_status": "statistical_p95", "n_anomalies": 7, "anomaly_rate": 0.07})
