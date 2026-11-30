"""Operational gating against independent synthetic candidate/decision fixtures.

Data sources / inputs: continuous person-month panel, full OOT scores, synthetic agent response.
Created: 2026-11-29
Last modified: 2026-11-30
Changelog: 2026-11-29 — selected-only flow, justification, failures and zero decisions.
2026-11-30 — disclose package-unavailable state without exposing candidate counts.
"""
import json
import subprocess
from pathlib import Path

import pandas as pd
import pytest
from jsonschema import ValidationError

from src.data.loader import PanelSchema
from src.evaluation.agent_export import export_agent_package
from src.reporting.triaged_dashboard import build_triaged_dashboard, write_pending_dashboard
from src.reporting.report import _hero_html
from src.utils.run_lock import artifact_lock


@pytest.fixture
def flow(tmp_path):
    ids = [f"PERSON_{i:03d}" for i in range(100)]
    frame = pd.DataFrame({"id": ids, "month": ["2026-11"] * 100, "abonos": list(range(100)),
                          "depositantes_lista": [0] * 99 + [3], "despuestocolaborador": ["Analista"] * 100})
    scores = dict(zip(ids, range(100)))
    records = frame[["id", "month"]].assign(anomaly_score=list(range(100)))
    package = export_agent_package(entity_records=frame, schema=PanelSchema("month", "id", None),
                                   model_scores={"iforest": scores, "vae": scores}, model_tables={},
                                   score_records={"iforest": records, "vae": records},
                                   identity_columns=["despuestocolaborador"],
                                   oot_periods=["2026-11"], run_id="flow", out_dir=str(tmp_path))
    cases = json.loads(Path(package["cases_json"]).read_text(encoding="utf-8"))
    policy = {"policy_version": "synthetic-reviewed", "mode": "review", "status": "approved",
              "approved_by": "synthetic-owner", "approved_at": "2026-11-29T12:00:00Z",
              "decision_cutoff": "2026-11-28T23:59:59Z", "variable_dictionary": {"dictionary_version": "synthetic-dict-1", "verified_complete": True}}
    decisions = [{"case_id": c["case_id"], "priority": "high", "selected_for_review": c["entity_id"] == "PERSON_095",
                  "justification": "Revisar abonos según política sintética", "reason_codes": ["abonos"],
                  "evidence_paths": ["/history/0/abonos"], "uncertainties": [],
                  "proposed_action": "review_evidence"} for c in cases["cases"]]
    response = {"run_id": "flow", "policy_version": policy["policy_version"], "decisions": decisions}
    policy_path, response_path = tmp_path / "policy.json", tmp_path / "response.json"
    policy_path.write_text(json.dumps(policy), encoding="utf-8")
    response_path.write_text(json.dumps(response), encoding="utf-8")
    return {"cases_path": package["cases_json"], "response_path": str(response_path),
            "policy_path": str(policy_path), "out_path": str(tmp_path / "dashboard.html")}


def test_only_agent_selected_case_is_published_even_outside_p99(flow):
    result = build_triaged_dashboard(**flow)
    page = Path(flow["out_path"]).read_text(encoding="utf-8")
    assert result["selected_count"] == 1
    assert 'data-id="PERSON_095"' in page  # P95 candidate, outside P99.
    assert "PERSON_099" not in page  # Highest score, explicitly not selected.
    assert "Revisar abonos según política sintética" in page
    assert result["status"] == "validated_review"


def test_pending_page_contains_no_candidate_data_and_replaces_stale_output(flow):
    Path(flow["out_path"]).write_text("PERSON_099 stale queue", encoding="utf-8")
    write_pending_dashboard(flow["cases_path"], flow["out_path"])
    page = Path(flow["out_path"]).read_text(encoding="utf-8")
    assert "Pendiente de selección" in page
    assert "PERSON_" not in page


def test_configured_identity_fields_survive_the_agent_handoff(flow):
    result = build_triaged_dashboard(**flow)
    page = Path(result["dashboard"]).read_text(encoding="utf-8")
    assert "<th>despuestocolaborador</th>" in page
    assert '<td class="identitycell">Analista</td>' in page


def test_explicit_empty_identity_override_is_valid(flow):
    result = build_triaged_dashboard(**flow, identity_columns=[])
    page = Path(result["dashboard"]).read_text(encoding="utf-8")
    assert "<th>despuestocolaborador</th>" not in page


def test_incomplete_agent_response_blocks_and_invalidates_previous_dashboard(flow):
    build_triaged_dashboard(**flow)
    response = json.loads(Path(flow["response_path"]).read_text(encoding="utf-8"))
    response["decisions"].pop()
    Path(flow["response_path"]).write_text(json.dumps(response), encoding="utf-8")
    with pytest.raises(ValueError, match="coverage mismatch"):
        build_triaged_dashboard(**flow)
    page = Path(flow["out_path"]).read_text(encoding="utf-8")
    assert "Pendiente de selección" in page
    assert "PERSON_" not in page


def test_shadow_response_cannot_publish_operational_cases(flow):
    policy = json.loads(Path(flow["policy_path"]).read_text(encoding="utf-8"))
    policy["mode"] = "shadow"
    Path(flow["policy_path"]).write_text(json.dumps(policy), encoding="utf-8")
    with pytest.raises(ValueError, match="shadow results cannot publish"):
        build_triaged_dashboard(**flow)


def test_agent_may_select_zero_cases_without_falling_back_to_scores(flow):
    response = json.loads(Path(flow["response_path"]).read_text(encoding="utf-8"))
    for decision in response["decisions"]:
        decision["selected_for_review"] = False
    Path(flow["response_path"]).write_text(json.dumps(response), encoding="utf-8")
    result = build_triaged_dashboard(**flow)
    page = Path(flow["out_path"]).read_text(encoding="utf-8")
    assert result["selected_count"] == 0
    assert "PERSON_" not in page


def test_whitespace_justification_cannot_populate_dashboard(flow):
    response = json.loads(Path(flow["response_path"]).read_text(encoding="utf-8"))
    response["decisions"][0]["justification"] = "   "
    Path(flow["response_path"]).write_text(json.dumps(response), encoding="utf-8")
    with pytest.raises((ValueError, ValidationError)):
        build_triaged_dashboard(**flow)
    assert "PERSON_" not in Path(flow["out_path"]).read_text(encoding="utf-8")


def test_model_report_does_not_claim_percentile_queue_is_operational():
    hero = _hero_html({"analyst_queue_status": "pending_agent", "n_anomalies": 1234})
    assert "Pendiente" in hero or "pendiente" in hero
    assert "1,234" not in hero
    assert "no constituyen una cola operativa" in hero


def test_model_report_discloses_unavailable_agent_package_and_keeps_report_context():
    hero = _hero_html({"analyst_queue_status": "package_unavailable", "n_anomalies": 1234})
    assert "Paquete del agente no disponible" in hero
    assert "suite y los reportes continuaron" in hero
    assert "1,234" not in hero


def test_render_failure_leaves_pending_page_without_previous_selected_cases(flow, monkeypatch):
    build_triaged_dashboard(**flow)
    from src.reporting import triaged_dashboard

    def failed_render(*args):
        raise OSError("injected render failure")

    monkeypatch.setattr(triaged_dashboard, "_render", failed_render)
    with pytest.raises(OSError, match="render failure"):
        build_triaged_dashboard(**flow)
    page = Path(flow["out_path"]).read_text(encoding="utf-8")
    assert "Pendiente" in page
    assert "PERSON_" not in page


def test_output_cannot_overwrite_input_package(flow):
    original = Path(flow["cases_path"]).read_bytes()
    flow["out_path"] = str(Path(flow["cases_path"]).parent / "dashboard.html")
    with pytest.raises(ValueError, match="outside.*package"):
        build_triaged_dashboard(**flow)
    assert Path(flow["cases_path"]).read_bytes() == original


def test_missing_detector_score_is_unavailable_not_zero_or_crash(tmp_path):
    frame = pd.DataFrame({"id": ["ONLY_VAE"], "month": ["2026-11"], "abonos": [3000]})
    score_frame = frame[["id", "month"]].assign(anomaly_score=2)
    package = export_agent_package(entity_records=frame, schema=PanelSchema("month", "id", None),
                                   model_scores={"iforest": {}, "vae": {"ONLY_VAE": 2}},
                                   model_tables={}, score_records={"vae": score_frame},
                                   oot_periods=["2026-11"], run_id="missing_detector", out_dir=str(tmp_path))
    case = json.loads(Path(package["cases_json"]).read_text(encoding="utf-8"))["cases"][0]
    policy = {"mode": "review", "status": "approved", "policy_version": "test", "approved_by": "test-owner",
              "approved_at": "2026-11-29T12:00:00Z", "decision_cutoff": "2026-11-28T23:59:59Z", "variable_dictionary": {"dictionary_version": "synthetic-dict-1", "verified_complete": True}}
    response = {"run_id": "missing_detector", "policy_version": "test", "decisions": [
        {"case_id": case["case_id"], "priority": "high", "selected_for_review": True,
         "justification": "Revisar abonos observados", "reason_codes": ["abonos"],
         "evidence_paths": ["/history/0/abonos"], "uncertainties": ["Sin score IF"],
         "proposed_action": "review_evidence"}]}
    policy_path, response_path = tmp_path / "policy.json", tmp_path / "response.json"
    policy_path.write_text(json.dumps(policy), encoding="utf-8")
    response_path.write_text(json.dumps(response), encoding="utf-8")
    result = build_triaged_dashboard(cases_path=package["cases_json"], response_path=str(response_path),
                                    policy_path=str(policy_path), out_path=str(tmp_path / "ready.html"))
    page = Path(result["dashboard"]).read_text(encoding="utf-8")
    assert result["selected_count"] == 1
    assert '"if_score": NaN' in page
    assert '"vae_score": 2.0' in page


def test_concurrent_publisher_is_rejected_before_output_mutation(flow):
    destination = Path(flow["out_path"])
    destination.write_text("previous validated queue", encoding="utf-8")
    with artifact_lock(destination.parent / ".analyst.lock"):
        with pytest.raises(RuntimeError, match="Another pipeline run owns"):
            build_triaged_dashboard(**flow)
    assert destination.read_text(encoding="utf-8") == "previous validated queue"


def test_selected_dashboard_browser_profile_tabs_and_mobile_overflow(flow):
    build_triaged_dashboard(**flow)
    browser_script = r"""
const assert = require('node:assert/strict');
const {pathToFileURL} = require('node:url');
const {chromium} = require(process.env.PLAYWRIGHT_MODULE || 'C:/Users/Marco/.cache/codex-runtimes/codex-primary-runtime/dependencies/node/node_modules/playwright');
(async()=>{
  const browser = await chromium.launch({headless:true,
    executablePath:process.env.CHROME_PATH || (process.platform==='win32' ? 'C:/Program Files/Google/Chrome/Application/chrome.exe' : undefined)});
  try {
    for (const width of [1365,390]) {
      const page = await browser.newPage({viewport:{width,height:900}});
      const errors=[]; page.on('pageerror',error=>errors.push(String(error)));
      await page.goto(pathToFileURL(process.argv[1]).href,{waitUntil:'domcontentloaded'});
      assert.equal(await page.locator('tr[data-id]').count(),1);
      assert.equal(await page.locator('tr[data-id="PERSON_099"]').count(),0);
      assert.equal(await page.locator('.agent-justification').innerText(),'Revisar abonos según política sintética');
      await page.locator('tr[data-id="PERSON_095"] .idc').click();
      assert.equal(await page.locator('#mAgentJustification').innerText(),'Revisar abonos según política sintética');
      assert.equal(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth+1),true);
      await page.keyboard.press('Escape');
      for (const tab of ['if_only','vae_only','intersection','reviewed']) {
        await page.locator('[data-tab-target="'+tab+'"]').click();
        const expected = tab==='intersection' ? 1 : 0;
        await page.waitForFunction(count=>Array.from(document.querySelectorAll('tr[data-id]')).filter(row=>!row.hidden).length===count,expected);
        assert.equal(await page.locator('tr[data-id]:visible').count(),expected);
      }
      assert.deepEqual(errors,[]);
      await page.close();
    }
  } finally { await browser.close(); }
})().catch(error=>{console.error(error);process.exit(1);});
"""
    result = subprocess.run(["node", "-e", browser_script, flow["out_path"]],
                            capture_output=True, text=True, encoding="utf-8", timeout=60)
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize("status", ["pending_agent", "package_unavailable"])
def test_report_dataset_table_omits_zero_queue_while_agent_is_pending(status):
    import main
    assert main._report_headline_counts(status, 0, 0.0, 0, 0.0) == {}
    assert main._report_headline_counts("validated_review", 8, 0.016, 0, 0.0) == {
        "anomaly_rate": 0.016, "n_anomalies": 8}
    assert main._report_headline_counts("validated_review", None, None, 3, 0.1) == {
        "anomaly_rate": 0.1, "n_anomalies": 3}


def test_report_cards_state_the_agent_selected_p95_dashboard_contract():
    from src.reporting.percentile_cards import percentile_cards_html, percentile_cards_markdown
    scores = {f"P{i}": float(i) for i in range(100)}
    context = {"chart_data": {"models": {"iforest": {"true_oot_entity_scores": scores},
                                         "vae": {"true_oot_entity_scores": scores}}}}
    for text in (percentile_cards_html(context), percentile_cards_markdown(context)):
        assert "únicamente P99" not in text
        assert "seleccionados por el agente" in text


def test_case_closed_before_this_publication_is_flagged_as_a_new_alert(flow):
    build_triaged_dashboard(**flow)
    browser_script = r"""
const assert = require('node:assert/strict');
const {pathToFileURL} = require('node:url');
const {chromium} = require(process.env.PLAYWRIGHT_MODULE || 'playwright');
(async()=>{
  const browser = await chromium.launch({headless:true,
    executablePath:process.env.CHROME_PATH || (process.platform==='win32' ? 'C:/Program Files/Google/Chrome/Application/chrome.exe' : undefined)});
  try {
    const url = pathToFileURL(process.argv[1]);
    const page = await browser.newPage();
    await page.addInitScript(([key])=>{ if(!sessionStorage.getItem('seeded')){ sessionStorage.setItem('seeded','1');
      localStorage.setItem(key, JSON.stringify({PERSON_095:{status:'cerrado',changed_at:'2020-01-01T00:00:00Z'}})); } },
      ['analyst-case-status:v1:' + url.pathname]);
    await page.goto(url.href);
    const row = page.locator('tr[data-id="PERSON_095"]');
    assert.equal(await row.getAttribute('data-case-status'), 'cerrado');   // state kept
    assert.equal(await row.getAttribute('data-realert'), '1');
    assert.match(await row.locator('.case-date').innerText(), /alerta nueva/);
    await row.locator('select').selectOption('en_revision');                // managed now -> not a re-alert
    assert.equal(await row.getAttribute('data-realert'), '0');
    assert.doesNotMatch(await row.locator('.case-date').innerText(), /alerta nueva/);
  } finally { await browser.close(); }
})().catch(error=>{console.error(error);process.exit(1);});
"""
    result = subprocess.run(["node", "-e", browser_script, flow["out_path"]],
                            capture_output=True, text=True, encoding="utf-8", timeout=60)
    assert result.returncode == 0, result.stderr
