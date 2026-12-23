"""Review memory: discarded/confirmed flags, grace period and file intake.

Data sources / inputs: review CSVs written to tmp_path by each test.
Created: 2026-12-14
Last modified: 2026-12-14
Changelog: 2026-12-14 — first version (ADR-002).
"""
from __future__ import annotations

import pandas as pd
import pytest

from src.evaluation.review_memory import annotate_cases, load_review_memory


def _write(root, folder, name, rows, header="id_entidad,periodo,fecha_revision"):
    (root / folder).mkdir(parents=True, exist_ok=True)
    (root / folder / name).write_text("\n".join([header, *rows]) + "\n", encoding="utf-8")


@pytest.fixture
def memory(tmp_path):
    # Person A shows up in Feb-Apr and is discarded on 10 May; person B is confirmed on 20 June.
    _write(tmp_path, "descartados", "mayo.csv",
           ["A,202602,2026-05-10", "A,202603,2026-05-10", "A,2026-04,2026-05-10"])
    _write(tmp_path, "confirmados", "junio.csv", ["B,202605,2026-06-20"])
    _write(tmp_path, "descartados", "plantilla_descartados.csv", ["A,202601,2020-01-01"])
    return load_review_memory(tmp_path)


def test_discarded_case_is_flagged_with_its_months(memory):
    reviews, files = memory
    out = annotate_cases(["A", "B", "C"], reviews, "202605").set_index("entity_id")
    assert out.loc["A", "review_state"] == "previamente_descartado"
    assert out.loc["A", "review_discarded_periods"] == ["202602", "202603", "202604"]
    assert out.loc["A", "review_label"] == "Caso revisado y descartado en 202602, 202603, 202604 (revisión del 2026-05-10)"
    assert out.loc["B", "review_state"] == "previamente_confirmado"
    assert out.loc["C", "review_state"] == "nuevo"
    assert [f["name"] for f in files] == ["mayo.csv", "junio.csv"]  # the template is skipped


@pytest.mark.parametrize("run_period, in_grace, hidden", [
    ("202605", True, True), ("202606", True, True), ("202607", False, False)])
def test_hide_only_inside_one_month_of_grace(memory, run_period, in_grace, hidden):
    out = annotate_cases(["A"], memory[0], run_period, grace_months=1, in_grace_action="hide")
    assert (bool(out.at[0, "review_in_grace"]), bool(out.at[0, "review_hidden_in_dashboard"])) == (in_grace, hidden)


def test_flag_never_hides_and_confirmed_is_never_hidden(memory):
    flagged = annotate_cases(["A"], memory[0], "202606", in_grace_action="flag")
    assert not flagged.at[0, "review_hidden_in_dashboard"]
    confirmed = annotate_cases(["B"], memory[0], "202606", in_grace_action="hide")
    assert not confirmed.at[0, "review_hidden_in_dashboard"]


def test_order_and_count_of_cases_are_unchanged(memory):
    ids = ["C", 7, "A", "B"]
    out = annotate_cases(ids, memory[0], "202605")
    assert out["entity_id"].tolist() == ["C", "7", "A", "B"]


def test_same_id_in_both_folders(tmp_path):
    _write(tmp_path, "descartados", "d.csv", ["A,202601,2026-02-01"])
    _write(tmp_path, "confirmados", "c.csv", ["A,202604,2026-05-01"])
    out = annotate_cases(["A"], load_review_memory(tmp_path)[0], "202605", in_grace_action="hide")
    assert out.at[0, "review_state"] == "descartado_y_confirmado"
    assert out.at[0, "review_last_date"] == "2026-05-01"
    assert not out.at[0, "review_hidden_in_dashboard"]


@pytest.mark.parametrize("rows, header, message", [
    (["A,202602"], "id_entidad,periodo", "missing columns"),
    (["A,202613,2026-05-10"], "id_entidad,periodo,fecha_revision", "not AAAAMM"),
])
def test_bad_files_stop_with_the_cause(tmp_path, rows, header, message):
    _write(tmp_path, "descartados", "x.csv", rows, header)
    with pytest.raises(ValueError, match=message):
        load_review_memory(tmp_path)


def test_a_csv_saved_by_excel_in_spanish_keeps_its_ids(tmp_path):
    _write(tmp_path, "confirmados", "excel.CSV", ["0012;202605;2026-06-20"], header="\ufeffid_entidad;periodo;fecha_revision")
    reviews, _ = load_review_memory(tmp_path)
    assert annotate_cases(["0012"], reviews, "202606")["review_state"].tolist() == ["previamente_confirmado"]


def test_no_folders_means_every_case_is_new(tmp_path):
    reviews, files = load_review_memory(tmp_path)
    assert files == [] and annotate_cases(["A"], reviews, "202605").at[0, "review_state"] == "nuevo"


def test_unknown_action_is_rejected():
    with pytest.raises(ValueError, match="flag"):
        annotate_cases(["A"], pd.DataFrame(), "202605", in_grace_action="ocultar")


def test_phase_writer_annotates_the_package_cases(memory, tmp_path):
    import json

    from src.evaluation.review_memory import write_review_annotations

    review_root = tmp_path  # the fixture wrote the folders here
    cases_json = tmp_path / "cases.json"
    cases_json.write_text(json.dumps({"cases": [{"entity_id": "C"}, {"entity_id": "A"}]}), encoding="utf-8")
    periods = pd.to_datetime(["2026-04-01", "2026-06-01", "2026-05-01"])
    out = write_review_annotations(cases_json=str(cases_json), oot_periods=periods, folder=str(review_root),
                                   grace_months=1, in_grace_action="hide", out_dir=str(tmp_path / "out"))
    summary = json.loads((tmp_path / "out" / "review_memory.json").read_text(encoding="utf-8"))
    assert summary["run_period"] == "202606"
    assert [c["entity_id"] for c in summary["cases"]] == ["C", "A"]
    assert summary["hidden_in_dashboard"] == 1 and out["counts"] == {"nuevo": 1, "previamente_descartado": 1}


def test_phase_writer_stops_without_a_package(tmp_path):
    from src.evaluation.review_memory import write_review_annotations

    with pytest.raises(ValueError, match="Phase 9a"):
        write_review_annotations(cases_json="", oot_periods=["2026-06-01"], folder=str(tmp_path),
                                 grace_months=1, in_grace_action="flag", out_dir=str(tmp_path / "out"))
