"""Explicit agent queue contracts independent of percentile recalculation.

Data sources / inputs: synthetic P95 memberships, decisions and retained history.
Created: 2026-11-29
Last modified: 2026-11-29
Changelog: 2026-11-29 — selection, pending, coverage and injection regressions.
"""
import copy
import json
import re
import shutil
import subprocess
from pathlib import Path
from unittest.mock import patch

import pandas as pd
import pytest

from src.data.loader import PanelSchema
from src.reporting.analyst_dashboard import build_analyst_dashboard
from src.reporting.analyst_selection import resolve_dashboard_selection


@pytest.fixture
def selection():
    return {"status": "ready", "run_id": "test-run", "policy_version": "policy-v1",
            "if_candidate_ids": ["095", "099"], "vae_candidate_ids": ["096", "099"],
            "ordered_entity_ids": ["096", "095"],
            "decisions_by_entity": {
                "095": {"priority": "high", "justification": "Revisar señal mensual de abonos",
                        "evidence_paths": ["/history/0/abonos"], "reason_codes": ["signal"],
                        "uncertainties": ["Falta contexto"]},
                "096": {"priority": "medium", "justification": "Interacción mensual documentada"},
                "099": {"priority": "low", "justification": "No seleccionado"}}}


def _resolve(selection):
    return resolve_dashboard_selection(selection, {"099": 100}, {"099": 100},
                                       {"099": 100}, {"099": 100}, 99)


def _build(tmp_path, selection, technical_legacy=False):
    history = pd.DataFrame({"id": ["095", "095", "096", "099"],
                            "period": ["2020-01", "2026-11", "2026-11", "2026-11"],
                            "note": ["old095", "new095", "selected096", "SECRET_UNSELECTED_099"]})
    output = tmp_path / "dashboard.html"
    scores = {f"{i:03d}": i for i in range(100)}
    build_analyst_dashboard(
        pd.DataFrame(), PanelSchema("period", "id", None), "vae", ["2026-11"],
        {key: value + 1 for key, value in scores.items()},
        {key: value + 1 for key, value in scores.items()}, scores, scores, {}, 100,
        out_path=str(output), entity_records=history, identity_columns=[],
        agent_selection=selection,
        technical_legacy=technical_legacy,
    )
    return output.read_text(encoding="utf-8")


def _profiles(document):
    return json.loads(re.search(r"var PROFILES = (.*);", document).group(1))


def test_exact_order_and_p95_tabs_without_quantile_calls(selection, tmp_path):
    with patch("src.reporting.analyst_selection.review_ids", side_effect=AssertionError("quantile called")):
        document = _build(tmp_path, selection)
    assert re.findall(r'<tr data-id="([^"]+)"', document) == ["096", "095"]
    assert 'data-id="099"' not in document
    assert 'data-id="096" data-tab="vae_only"' in document
    assert 'data-id="095" data-tab="if_only"' in document
    assert "SECRET_UNSELECTED_099" not in document


def test_only_selected_history_and_decisions_embedded(selection, tmp_path):
    profiles = list(_profiles(_build(tmp_path, selection)).values())
    assert [profile["id"] for profile in profiles] == ["096", "095"]
    assert [row["note"] for row in profiles[1]["records"]] == ["old095", "new095"]
    assert profiles[1]["agent_review"]["evidence_paths"] == ["/history/0/abonos"]
    assert profiles[1]["agent_review"]["uncertainties"] == ["Falta contexto"]
    assert profiles[1]["run_id"] == "test-run"
    assert profiles[1]["policy_version"] == "policy-v1"


def test_pending_zero_rows_profiles_and_no_fallback(selection, tmp_path):
    selection.update(status="pending", ordered_entity_ids=[])
    document = _build(tmp_path, selection)
    assert _profiles(document) == {}
    assert 'data-id="' not in document
    assert "Pendiente de resultado del agente" in document
    assert "var N_ROWS_TOTAL = 0;" in document
    assert "SECRET_UNSELECTED_099" not in document


def test_ready_empty_is_distinct_from_pending(selection, tmp_path):
    selection["ordered_entity_ids"] = []
    document = _build(tmp_path, selection)
    assert _profiles(document) == {}
    assert "resultado completo vacío" in document
    assert "Pendiente de resultado del agente" not in document


def test_agent_mode_omits_old_hint_and_hides_count_badge(selection, tmp_path):
    document = _build(tmp_path, selection)
    assert "clic en una fila" not in document
    assert "mostrando" not in document
    assert 'id="rowCountBadge" hidden' in document
    assert '<th>Justificación</th>' in document
    assert 'id="mAgentJustification"' in document


def test_legacy_technical_mode_preserves_hint_and_counter(tmp_path):
    document = _build(tmp_path, None, technical_legacy=True)
    assert "clic en una fila" in document
    assert "mostrando" in document
    assert 'id="rowCountBadge" hidden' not in document


def test_default_renderer_without_agent_is_pending_and_never_uses_percentile_fallback(tmp_path):
    document = _build(tmp_path, None)
    assert "Pendiente de resultado del agente" in document
    assert _profiles(document) == {}
    assert "SECRET_UNSELECTED_099" not in document


@pytest.mark.parametrize("justification", [None, "", "   ", 3])
def test_missing_justification_fails(selection, justification):
    selection["decisions_by_entity"]["095"]["justification"] = justification
    with pytest.raises(ValueError, match="justification"):
        _resolve(selection)


@pytest.mark.parametrize("ids", [["not-a-candidate"], ["095", "095"], [95]])
def test_invalid_selected_ids_fail(selection, ids):
    selection["ordered_entity_ids"] = ids
    with pytest.raises(ValueError, match="IDs"):
        _resolve(selection)


def test_selected_candidate_without_decision_fails(selection):
    del selection["decisions_by_entity"]["095"]
    with pytest.raises(ValueError, match="decisions_by_entity"):
        _resolve(selection)


def test_pending_cannot_contain_selected_cases(selection):
    selection["status"] = "pending"
    with pytest.raises(ValueError, match="zero selected"):
        _resolve(selection)


def test_injection_escaped_in_table_and_script_payload(selection, tmp_path):
    attack = '</script><script>alert("unsafe")</script><img src=x onerror=alert(1)>'
    selection["decisions_by_entity"]["095"]["justification"] = attack
    selection["decisions_by_entity"]["095"]["uncertainties"] = [attack]
    document = _build(tmp_path, selection)
    assert attack not in document
    assert "&lt;/script&gt;" in document
    assert "\\u003c/script>" in document
    assert list(_profiles(document).values())[1]["agent_review"]["justification"] == attack
    assert 'getElementById("mAgentJustification").textContent' in document


def test_generated_agent_script_compiles(selection, tmp_path):
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node unavailable")
    document = _build(tmp_path, selection)
    script = re.search(r"<script>(.*?)</script>", document, re.S).group(1)
    result = subprocess.run([node, "-e", "new Function(require('fs').readFileSync(0,'utf8'));"],
                            input=script, text=True, capture_output=True)
    assert result.returncode == 0, result.stderr


def test_selection_does_not_mutate_input(selection):
    original = copy.deepcopy(selection)
    result = _resolve(selection)
    assert result["ordered_entity_ids"] == ["096", "095"]
    assert selection == original
