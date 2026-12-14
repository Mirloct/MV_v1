"""Top 5% export (contract v3): schema, pseudonyms, review marks and deterministic criteria.

Data sources / inputs: synthetic 4-month person panel exported as a P95 package; synthetic
review memory and criteria configuration.
Created: 2026-12-14
Last modified: 2026-12-14
Changelog: 2026-12-14 — first version.
"""
import hashlib
import json
from pathlib import Path

import pandas as pd
import pytest
import yaml

from src.data.loader import PanelSchema
from src.evaluation.agent_export import export_agent_package
from src.evaluation.investigation_export import build_top5_export, evaluate_criteria

MONTHS = ["2026-08", "2026-09", "2026-10", "2026-11"]


def _package(tmp_path, run_id):
    ids = [f"PERSON_{i:03d}" for i in range(40)]
    rows = [{"id": e, "month": m, "abonos": 100.0 + i + (900 if (i == 39 and m >= "2026-10") else 0),
             "haber": 100.0, "salidas": 50.0, "saldo": 40.0}
            for i, e in enumerate(ids) for m in MONTHS]
    frame = pd.DataFrame(rows)
    scores = {e: float(i) for i, e in enumerate(ids)}
    records = frame[["id", "month"]].assign(anomaly_score=[scores[e] for e in frame["id"]])
    table = pd.DataFrame({"id": ids, "top_5_variables": ["num__abonos, num__haber"] * 40})
    result = export_agent_package(entity_records=frame, schema=PanelSchema("month", "id", None),
                                  model_scores={"iforest": scores, "vae": scores},
                                  model_tables={"iforest": table},
                                  score_records={"iforest": records, "vae": records},
                                  oot_periods=["2026-11"], run_id=run_id, out_dir=str(tmp_path / run_id))
    return result["cases_json"]


@pytest.fixture
def criteria(tmp_path):
    path = tmp_path / "criteria.yaml"
    config = yaml.safe_load(Path("configs/investigation_criteria.yaml").read_text(encoding="utf-8"))
    config["columns"] = {**config["columns"], "abonos_mes": "abonos", "haber_mensual": "haber",
                         "cargos_mes": "salidas", "saldo_medio": "saldo"}
    path.write_text(yaml.safe_dump(config, allow_unicode=True), encoding="utf-8")
    return path


def _build(tmp_path, criteria, run_id="r1", review=None):
    result = build_top5_export(cases_path=_package(tmp_path, run_id), review_path=review,
                               out_dir=str(tmp_path / f"out_{run_id}"), synthetic=True, criteria_path=criteria)
    return result, json.loads(Path(result["json"]).read_text(encoding="utf-8"))


def test_export_follows_v3_contract_highest_first(tmp_path, criteria, monkeypatch):
    monkeypatch.delenv("MV_PSEUDONYM_KEY", raising=False)
    result, doc = _build(tmp_path, criteria)  # build_top5_export validates against the schema
    assert doc["schema_version"] == "3.0.0" and doc["run"]["data_origin"] == "synthetic"
    assert doc["run"]["entity_ref_method"] == "plain"
    assert doc["cases"][0]["entity_ref"] == "PERSON_039" and doc["cases"][0]["rank"] == 1
    assert doc["selection"]["selected_entities"] == len(doc["cases"]) == result["cases"]
    assert doc["review_memory"]["applied"] is False
    assert doc["cases"][0]["drivers"][0]["feature"] == "abonos"


def test_pseudonym_key_hides_ids_and_keeps_case_ids_stable(tmp_path, criteria, monkeypatch):
    monkeypatch.setenv("MV_PSEUDONYM_KEY", "clave-de-prueba")
    _, first = _build(tmp_path, criteria, "r1")
    _, second = _build(tmp_path, criteria, "r2")
    text = json.dumps(first)
    assert "PERSON_" not in text and first["run"]["entity_ref_method"] == "hmac_sha256"
    assert [c["case_id"] for c in first["cases"]] == [c["case_id"] for c in second["cases"]]


def test_review_marks_travel_with_the_case_and_package_is_untouched(tmp_path, criteria):
    cases_path = _package(tmp_path, "r3")
    before = hashlib.sha256(Path(cases_path).read_bytes()).hexdigest()
    review = tmp_path / "review_memory.json"
    review.write_text(json.dumps({"grace_months": 1, "in_grace_action": "flag", "files": [], "cases": [
        {"entity_id": "PERSON_039", "review_state": "previamente_descartado",
         "review_discarded_periods": ["202609"], "review_confirmed_periods": [],
         "review_last_date": "2026-10-05", "review_in_grace": True,
         "review_hidden_in_dashboard": False, "review_label": "Caso revisado y descartado en 202609"}]}))
    result = build_top5_export(cases_path=cases_path, review_path=str(review), out_dir=str(tmp_path / "o"),
                               synthetic=True, criteria_path=criteria)
    doc = json.loads(Path(result["json"]).read_text(encoding="utf-8"))
    mark = doc["cases"][0]["review"]
    assert mark["state"] == "previamente_descartado" and mark["in_grace"] and not mark["hidden_in_dashboard"]
    assert doc["review_memory"]["applied"] is True
    assert hashlib.sha256(Path(cases_path).read_bytes()).hexdigest() == before


def _rows(abonos, haber=100.0):
    return [{"period": p, "abonos": a, "haber": haber, "salidas": 95.0, "saldo": 5.0}
            for p, a in zip(["202608", "202609", "202610", "202611"], abonos)]


def _rule(config, rule_id):
    return {**config, "criteria": [r for r in config["criteria"] if r["id"] == rule_id]}


@pytest.mark.parametrize("abonos, status", [
    ([100, 100, 400, 400], "met"),          # 2 of 3 months over 3x
    ([100, 100, 100, 400], "not_met"),      # only 1 month
    ([100, None, 400, 400], "not_evaluable"),  # a null never reads as not_met
])
def test_ratio_criterion_counts_months_and_never_turns_nulls_into_not_met(criteria, abonos, status):
    config = _rule(yaml.safe_load(criteria.read_text(encoding="utf-8")), "CR-01")
    config["seasonal_months"] = []
    [result] = evaluate_criteria({"detectors": {}}, _rows(abonos), "202611", config)
    assert result["status"] == status


def test_seasonal_month_alone_does_not_meet_the_ratio_criterion(criteria):
    config = _rule(yaml.safe_load(criteria.read_text(encoding="utf-8")), "CR-01")
    config["seasonal_months"] = [11]
    [result] = evaluate_criteria({"detectors": {}}, _rows([100, 100, 400, 400]), "202611", config)
    assert result["status"] == "not_met" and result["value"] == 1


def test_flow_through_and_unmapped_columns(criteria):
    config = yaml.safe_load(criteria.read_text(encoding="utf-8"))
    results = {r["id"]: r for r in evaluate_criteria(
        {"detectors": {"vae": {"cutoff": 1.0, "score_history": []}}}, _rows([100] * 4), "202611", config)}
    assert results["CR-05"]["status"] == "met"
    assert results["CR-02"]["status"] == "not_evaluable"  # column not in this panel
    assert results["CR-04"]["reason_not_evaluable"].startswith("necesita la población")
