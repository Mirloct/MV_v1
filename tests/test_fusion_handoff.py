"""Score-fusion runs: every individual in the fused P95 queue reaches the agent and the dashboard.

Fixture by construction (100 individuals, P95 = top 5 per detector):
* forest ranks PERSON_000..099 ascending, so its P95 is PERSON_095..099;
* VAE ranks them descending, so its P95 is PERSON_000..004;
* the fused score puts PERSON_050 first -- it is in neither detector's own P95.
Before the fix PERSON_050 was in the shipped Excel but absent from the agent
package, and an agent decision selecting it failed validation.
"""
import json
from pathlib import Path

import pandas as pd
import pytest

from src.data.loader import PanelSchema
from src.evaluation.agent_export import export_agent_package
from src.reporting.analyst_selection import resolve_dashboard_selection
from src.reporting.triaged_dashboard import build_triaged_dashboard, vae_display_label

IDS = [f"PERSON_{i:03d}" for i in range(100)]
FUSION_ONLY = "PERSON_050"


def _package(tmp_path, with_fusion=True, vae_input="standalone", run_id="fus"):
    frame = pd.DataFrame({"id": IDS, "month": ["2026-11"] * 100, "abonos": list(range(100))})
    forest = dict(zip(IDS, range(100)))
    vae = dict(zip(IDS, range(99, -1, -1)))
    fused = {**forest, FUSION_ONLY: 1000.0}
    keys = frame[["id", "month"]]
    scores = {"iforest": forest, "vae": vae, **({"fusion": fused} if with_fusion else {})}
    records = {name: keys.assign(anomaly_score=[values[i] for i in IDS]) for name, values in scores.items()}
    package = export_agent_package(entity_records=frame, schema=PanelSchema("month", "id", None),
                                   model_scores=scores, model_tables={}, score_records=records,
                                   oot_periods=["2026-11"], run_id=run_id, out_dir=str(tmp_path),
                                   vae_input=vae_input)
    return package, json.loads(Path(package["cases_json"]).read_text(encoding="utf-8"))


def _decide(tmp_path, package, cases, chosen):
    policy = {"policy_version": "synthetic-reviewed", "mode": "review", "status": "approved",
              "approved_by": "synthetic-owner", "approved_at": "2026-11-29T12:00:00Z",
              "decision_cutoff": "2026-11-28T23:59:59Z",
              "variable_dictionary": {"dictionary_version": "synthetic-dict-1", "verified_complete": True}}
    decisions = [{"case_id": c["case_id"], "priority": "high", "selected_for_review": c["entity_id"] == chosen,
                  "justification": "Revisar abonos según política sintética", "reason_codes": ["abonos"],
                  "evidence_paths": ["/history/0/abonos"], "uncertainties": [],
                  "proposed_action": "review_evidence"} for c in cases["cases"]]
    response = {"run_id": cases["run_id"], "policy_version": policy["policy_version"], "decisions": decisions}
    (tmp_path / "policy.json").write_text(json.dumps(policy), encoding="utf-8")
    (tmp_path / "response.json").write_text(json.dumps(response), encoding="utf-8")
    return build_triaged_dashboard(cases_path=package["cases_json"], response_path=str(tmp_path / "response.json"),
                                   policy_path=str(tmp_path / "policy.json"),
                                   out_path=str(tmp_path / "dashboard.html"))


def test_fused_queue_member_outside_both_detector_queues_becomes_a_candidate(tmp_path):
    _, cases = _package(tmp_path)
    by_id = {c["entity_id"]: c for c in cases["cases"]}
    assert FUSION_ONLY in by_id
    detectors = by_id[FUSION_ONLY]["detectors"]
    assert detectors["fusion"]["selected"] and not detectors["iforest"]["selected"]
    assert not detectors["vae"]["selected"]
    assert len(by_id) == 11          # 5 forest + 5 VAE + PERSON_050 (fusion's other 4 overlap the forest)


def test_without_fusion_the_union_is_unchanged(tmp_path):
    _, cases = _package(tmp_path, with_fusion=False, vae_input="stacked")
    ids = {c["entity_id"] for c in cases["cases"]}
    assert FUSION_ONLY not in ids and len(ids) == 10


def test_agent_can_select_a_fusion_only_case_and_it_gets_its_own_tab(tmp_path):
    package, cases = _package(tmp_path)
    result = _decide(tmp_path, package, cases, FUSION_ONLY)
    page = Path(result["dashboard"]).read_text(encoding="utf-8")
    assert result["selected_count"] == 1
    assert f'data-id="{FUSION_ONLY}"' in page
    assert 'data-tab="fusion_only"' in page
    assert "Solo fusión <span>1</span>" in page
    assert "Solo VAE" in page and "Solo IF+VAE" not in page     # standalone VAE is not labelled stacked


def test_stacked_package_keeps_its_labels_and_has_no_fusion_tab(tmp_path):
    package, cases = _package(tmp_path, with_fusion=False, vae_input="stacked")
    page = Path(_decide(tmp_path, package, cases, "PERSON_099")["dashboard"]).read_text(encoding="utf-8")
    assert "Solo IF+VAE" in page
    assert "setActiveTab('fusion_only')" not in page


def test_selection_outside_every_candidate_set_is_still_refused():
    with pytest.raises(ValueError, match="P95 candidates"):
        resolve_dashboard_selection({"status": "ready", "run_id": "r", "policy_version": "p",
                                     "ordered_entity_ids": ["X"], "if_candidate_ids": ["A"],
                                     "vae_candidate_ids": [], "fusion_candidate_ids": ["B"],
                                     "decisions_by_entity": {"X": {"priority": "high", "justification": "j"}}},
                                    {}, {}, {}, {}, 95.0)


def test_fusion_only_row_shows_both_detectors_explanations():
    from src.reporting.analyst_dashboard import _shown_top5

    assert _shown_top5("fusion_only", "a, b", "c, d", "VAE") == "IF: a, b · VAE: c, d"
    assert _shown_top5("fusion_only", "a, b", "", "VAE") == "a, b"      # forest drove it, VAE row absent
    assert _shown_top5("vae_only", "a", "c", "IF+VAE") == "c"


def test_package_contract_errors_name_the_fix(tmp_path):
    frame = pd.DataFrame({"id": IDS[:3], "month": ["2026-11"] * 3})
    common = dict(entity_records=frame, schema=PanelSchema("month", "id", None), model_tables={},
                  oot_periods=["2026-11"], out_dir=str(tmp_path))
    scores = dict(zip(IDS[:3], range(3)))
    with pytest.raises(ValueError, match="unknown detector score maps"):
        export_agent_package(model_scores={"iforest": scores, "vae": scores, "stacked": scores}, run_id="a", **common)
    with pytest.raises(ValueError, match="vae_input"):
        export_agent_package(model_scores={"iforest": scores, "vae": scores}, run_id="b", vae_input="raw", **common)
    assert vae_display_label("stacked") == "IF+VAE" and vae_display_label("standalone") == "VAE"
    with pytest.raises(ValueError, match="regenerate the package"):
        vae_display_label("other")
