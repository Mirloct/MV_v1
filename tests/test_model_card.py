"""Model card per run: sections, evidence-only values, missing evidence, reportability."""
from __future__ import annotations

import json
from unittest import mock

import pytest

from src.reporting import model_card as mc
from src.reporting.report import _model_card_section_html, _model_card_section_md

CONTEXT = {
    "generated_at": "2026-11-30 22:00",
    "models": {"fusion": {"best_params": {"oot_exceedance_verdict": {
        "vae": {"status": "high", "share": 0.31, "expected": 0.05, "ci_low": 0.02, "ci_high": 0.09,
                "n_effective": 400}}}}, "iforest": {}, "vae": {}},
    "preprocessing": {"numeric_transform": "yeo-johnson", "iforest_numeric_view": "untransformed",
                      "threshold_method": "pot"},
    "dataset": {"rows": 1200, "entities": 100, "periods": 12, "features": 20, "split": "8/2/1/1",
                "train_rows": 800, "val_rows": 200, "test_rows": 100, "oot_rows": 100, "oot_period": "2024-12"},
    "event_supervision": {"status": "executed", "source_path": "labels.csv", "gate": {"decision": "insufficient"}},
}

DEFAULT_CHECK = {
    "limit": "Planted anomalies test sensitivity only.", "n_plantings": 10, "contextual": "not tested",
    "summary": {"iforest_untransformed": {"recall_global": 0.30, "chance_recall": 0.05, "recall_local": 0.075,
                                          "recall_dependency": 0.10, "recall_clustered": 0.11,
                                          "entity_pr_auc": 0.08}},
    "decisions": {"iforest_numeric_view": {"verdict": "keep", "reference": "iforest_untransformed",
                                           "why": "No arm beats the reference."}},
}


def _write(directory, name, payload):
    (directory / name).write_text(json.dumps(payload), encoding="utf-8")


def test_blind_spots_are_types_at_or_below_twice_chance():
    # chance 0.05 -> line at 0.10: local (0.075) and dependency (0.10) are blind,
    # clustered (0.11) and global (0.30) are not. Known by construction.
    assert mc.blind_spots(DEFAULT_CHECK["summary"]) == {"iforest_untransformed": ["dependency", "local"]}


def test_blind_spots_skip_arms_without_a_chance_level():
    assert mc.blind_spots({"arm": {"recall_global": 0.0}}) == {}


def _full_card(tmp_path) -> str:
    _write(tmp_path, "real_data_default_check.json", DEFAULT_CHECK)
    _write(tmp_path, "pattern_dominance_fusion.json", {"status": "dominated", "reason": "one pattern holds 96%"})
    path = mc.write_model_card(CONTEXT, str(tmp_path), deliverable="fusion", run_id="run42", synthetic=True)
    assert path.endswith(mc.MODEL_CARD_NAME)
    return (tmp_path / mc.MODEL_CARD_NAME).read_text(encoding="utf-8")


def test_card_has_every_required_section_in_order(tmp_path):
    text = _full_card(tmp_path)
    positions = [text.index(f"## {title}\n") for title in mc.REQUIRED_SECTIONS]
    assert positions == sorted(positions)
    assert "corrida `run42`" in text


def test_card_cites_the_evidence(tmp_path):
    text = _full_card(tmp_path)
    assert "| iforest_untransformed | 0.050 | 0.300 | 0.075 | 0.100 | 0.110 | 0.080 |" in text
    assert "- `iforest_untransformed`: dependency, local" in text
    assert "- `vae`: high (cuota OOT sobre P95 de validación 0.310, esperado 0.050" in text
    assert "Dominancia de patrón en la cola: dominated." in text
    assert "Compuerta 4.5: insufficient (nivel" in text
    assert "- `iforest_numeric_view`: keep (referencia `iforest_untransformed`)" in text
    assert "Datos sintéticos" in text


def test_missing_evidence_is_named_and_no_numbers_are_invented(tmp_path):
    text = mc.render_model_card({}, mc.collect_evidence(str(tmp_path), "fusion"),
                                deliverable="fusion", run_id="r", synthetic=False)
    for title in mc.REQUIRED_SECTIONS:
        assert f"## {title}\n" in text
    assert "falta `real_data_default_check.json`" in text
    assert "falta `detector_comparison.json`" not in text  # only cited when the metrics table exists
    assert "| Brazo |" not in text
    assert "Datos reales" in text


def test_unreadable_evidence_counts_as_missing(tmp_path):
    (tmp_path / "real_data_default_check.json").write_text("{broken", encoding="utf-8")
    assert mc.collect_evidence(str(tmp_path), "fusion")["default_check"] is None


def test_report_links_the_card_or_says_the_run_is_not_reportable():
    assert "[model_card.md](model_card.md)" in _model_card_section_md({"model_card": "/x/model_card.md"})
    assert "<a href='model_card.md'>" in _model_card_section_html({"model_card": "/x/model_card.md"})
    assert "NO reportable" in _model_card_section_md({})
    assert "NO reportable" in _model_card_section_html({"model_card": None})


def test_pipeline_hook_records_an_error_check_when_the_card_cannot_be_written():
    import logging

    import main

    recorded = []
    real_check = main.observability.check

    def record(**kw):  # call the real check so an invalid severity fails here, not in a run
        recorded.append(kw)
        return real_check(**kw)

    config = main.PipelineConfig()
    with mock.patch("src.reporting.model_card.write_model_card", side_effect=OSError("disk full")), \
            mock.patch.object(main.observability, "check", side_effect=record):
        path = main._model_card_phase({}, config, "r1", False, logging.getLogger("t"))
    assert path is None
    assert [(c["name"], c["severity"], c["passed"]) for c in recorded] == \
        [("artifact.model_card_written", "critical", False)]
    assert recorded[0]["observed"] == {"error": "OSError: disk full"}


@pytest.mark.parametrize("fusion, expected", [(True, "fusion"), (False, "vae")])
def test_pipeline_hook_documents_the_shipped_deliverable(tmp_path, fusion, expected):
    import logging

    import main

    config = main.PipelineConfig(score_fusion=fusion)
    with mock.patch.object(main, "REPORTS_DIR", str(tmp_path)):
        path = main._model_card_phase(CONTEXT, config, "r2", True, logging.getLogger("t"))
    assert f"modelo `{expected}`" in open(path, encoding="utf-8").read()


def test_new_arms_and_decisions_render_without_code_changes(tmp_path):
    # PR #15 adds fusion_<rule> arms and two decisions; the card must list them as data.
    check = json.loads(json.dumps(DEFAULT_CHECK))
    check["summary"]["fusion_cauchy"] = {"recall_global": 0.4, "chance_recall": 0.05, "recall_local": 0.2,
                                         "recall_dependency": 0.06, "recall_clustered": 0.3,
                                         "entity_pr_auc": 0.12}
    check["decisions"]["fusion_vs_single_detector"] = {"verdict": "switch", "reference": "fusion_cauchy",
                                                       "why": "Fused beats both."}
    _write(tmp_path, "real_data_default_check.json", check)
    text = mc.render_model_card(CONTEXT, mc.collect_evidence(str(tmp_path), "fusion"),
                                deliverable="fusion", run_id="r", synthetic=False)
    assert "| fusion_cauchy | 0.050 | 0.400 | 0.200 | 0.060 | 0.300 | 0.120 |" in text
    assert "- `fusion_cauchy`: dependency" in text
    assert "- `fusion_vs_single_detector`: switch (referencia `fusion_cauchy`). Fused beats both." in text


def _check_with_runs(recalls_by_type: dict, chance: float = 0.05) -> dict:
    """A default check whose per-planting recalls are known; summary = their means."""
    n = len(next(iter(recalls_by_type.values())))
    runs = [{"seed": i, "arms": {"if": {**{f"recall_{t}": v[i] for t, v in recalls_by_type.items()},
                                         "chance_recall": chance, "entity_pr_auc": 0.1}}} for i in range(n)]
    summary = {"if": {**{f"recall_{t}": sum(v) / n for t, v in recalls_by_type.items()},
                      "chance_recall": chance, "entity_pr_auc": 0.1}}
    return {"limit": "x", "n_plantings": n, "runs": runs, "summary": summary, "decisions": {}}


def test_recall_intervals_match_a_hand_computed_t_interval():
    # [0.2, 0.3, 0.4]: mean 0.3, sd 0.1, se 0.1/sqrt(3) = 0.05774, t(0.975, 2) = 4.3027
    # -> half-width 0.2484 -> [0.0516, 0.5484]; vs chance 0.05 the lower bound is 0.0016 > 0.
    # [0.04, 0.06, 0.05] sits on chance: its lift interval straddles zero.
    iv = mc.recall_intervals(_check_with_runs({"global": [0.2, 0.3, 0.4], "local": [0.04, 0.06, 0.05]}))
    g = iv["if"]["global"]
    assert (g["mean"], g["ci_low"], g["ci_high"], g["n"]) == pytest.approx((0.3, 0.0516, 0.5484, 3), abs=1e-3)
    assert g["above_chance"] is True
    assert iv["if"]["local"]["above_chance"] is False


def test_card_prints_intervals_and_the_above_chance_mark(tmp_path):
    _write(tmp_path, "real_data_default_check.json",
           _check_with_runs({"global": [0.2, 0.3, 0.4], "local": [0.04, 0.06, 0.05]}))
    text = mc.render_model_card(CONTEXT, mc.collect_evidence(str(tmp_path), "fusion"),
                                deliverable="fusion", run_id="r", synthetic=True)
    assert "| if | 0.050 | 0.300* [0.052, 0.548] | 0.050 [0.025, 0.075] | 0.100 |" in text


def test_a_single_planting_shows_the_mean_without_an_interval():
    iv = mc.recall_intervals(_check_with_runs({"global": [0.3]}))
    assert iv["if"]["global"] == {"mean": 0.3, "ci_low": None, "ci_high": None, "n": 1, "above_chance": None}


def test_evidence_written_before_this_run_is_ignored_and_named(tmp_path):
    import os

    _write(tmp_path, "real_data_default_check.json", DEFAULT_CHECK)
    os.utime(tmp_path / "real_data_default_check.json", (1_700_000_000, 1_700_000_000))  # Nov 2023
    evidence = mc.collect_evidence(str(tmp_path), "fusion", since="2026-12-07T10:00:00")
    assert evidence["default_check"] is None
    assert evidence["_stale"] == ["real_data_default_check.json"]
    text = mc.render_model_card(CONTEXT, evidence, deliverable="fusion", run_id="r", synthetic=False)
    assert "Evidencia ignorada por ser anterior a esta corrida (de otra corrida): `real_data_default_check.json`" in text
    assert "0.300" not in text  # the old run's numbers are not cited
    # a file written after the run started is read
    assert mc.collect_evidence(str(tmp_path), "fusion", since="2023-01-01T00:00:00")["default_check"]


def test_synthetic_run_marks_deployment_evidence_pending(tmp_path):
    text = _full_card(tmp_path)
    assert "**Evidencia de despliegue: PENDIENTE.**" in text
    assert "| Chequeo plantado en datos reales (9.8) | pendiente: esta corrida es sintética" in text
    assert "| Resultado con etiquetas revisadas (compuerta 4.5) | pendiente:" in text
    assert "| Datasheet de esta corrida | pendiente: no se escribió |" in text
    assert "**no escrita**" in text


def test_real_run_with_all_evidence_is_complete(tmp_path):
    context = {**CONTEXT, "datasheet": "/r/datasheet.md", "owner_datasheet": "docs/datasheets/datasheet_real_mart_202611.md",
               "event_supervision": {"status": "loaded", "gate": {"decision": "ok",
                                                                  "supervised_challengers_allowed": True}}}
    _write(tmp_path, "real_data_default_check.json", DEFAULT_CHECK)
    text = mc.render_model_card(context, mc.collect_evidence(str(tmp_path), "fusion"),
                                deliverable="fusion", run_id="r", synthetic=False)
    assert "Evidencia de despliegue completa para esta corrida." in text
    assert "PENDIENTE" not in text
    assert "Ficha de datos de esta corrida (Gebru et al. 2021): `datasheet.md`" in text


def test_report_links_the_datasheet_next_to_the_card():
    md = _model_card_section_md({"model_card": "/x/model_card.md", "datasheet": "/x/datasheet.md"})
    assert "[datasheet.md](datasheet.md)" in md
    assert "<a href='datasheet.md'>" in _model_card_section_html({"model_card": "/x/model_card.md",
                                                                  "datasheet": "/x/datasheet.md"})
    assert "**no escrita**" in _model_card_section_md({"model_card": "/x/model_card.md"})
