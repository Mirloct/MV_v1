"""Score-fusion runs: every individual in the fused P95 queue reaches the agent and the dashboard.

Fixture by construction (100 individuals, P95 = top 5 per detector):
* forest ranks PERSON_000..099 ascending, so its P95 is PERSON_095..099;
* VAE ranks them descending, so its P95 is PERSON_000..004;
* the fused score puts PERSON_050 first -- it is in neither detector's own P95.
Before the fix PERSON_050 was in the shipped Excel but absent from the agent
package, and an agent decision selecting it failed validation.
"""
import json
import subprocess
from pathlib import Path

import pandas as pd
import pytest

from src.data.loader import PanelSchema
from src.evaluation.agent_export import export_agent_package
from src.reporting.analyst_selection import resolve_dashboard_selection
from src.reporting.triaged_dashboard import build_triaged_dashboard, vae_display_label

IDS = [f"PERSON_{i:03d}" for i in range(100)]
FUSION_ONLY = "PERSON_050"


def _package(tmp_path, with_fusion=True, vae_input="standalone", run_id="fus", model_tables=None):
    frame = pd.DataFrame({"id": IDS, "month": ["2026-11"] * 100, "abonos": list(range(100))})
    forest = dict(zip(IDS, range(100)))
    vae = dict(zip(IDS, range(99, -1, -1)))
    fused = {**forest, FUSION_ONLY: 1000.0}
    keys = frame[["id", "month"]]
    scores = {"iforest": forest, "vae": vae, **({"fusion": fused} if with_fusion else {})}
    records = {name: keys.assign(anomaly_score=[values[i] for i in IDS]) for name, values in scores.items()}
    package = export_agent_package(entity_records=frame, schema=PanelSchema("month", "id", None),
                                   model_scores=scores, model_tables=model_tables or {}, score_records=records,
                                   oot_periods=["2026-11"], run_id=run_id, out_dir=str(tmp_path),
                                   vae_input=vae_input)
    return package, json.loads(Path(package["cases_json"]).read_text(encoding="utf-8"))


def _decide(tmp_path, package, cases, chosen):
    policy = {"policy_version": "synthetic-reviewed", "mode": "review", "status": "approved",
              "approved_by": "synthetic-owner", "approved_at": "2026-11-29T12:00:00Z",
              "decision_cutoff": "2026-11-28T23:59:59Z",
              "variable_dictionary": {"dictionary_version": "synthetic-dict-1", "verified_complete": True}}
    decisions = [{"case_id": c["case_id"], "priority": "high", "selected_for_review": c["entity_id"] in ({chosen} if isinstance(chosen, str) else set(chosen)),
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


def test_fusion_run_dashboard_shows_the_fused_evidence_that_put_a_case_in_the_queue(tmp_path):
    """Fusion runs explain only the fused deliverable (main.py Phase 9), so the
    detector tables are empty. Before the fix every row read "—" and the profile
    showed "No disponible" for both detectors; the fused percentile that put a
    fusion-only case in the queue was nowhere on screen."""
    fused_table = pd.DataFrame({"id": [FUSION_ONLY], "anomaly_score": [1000.0],
                                "top_5_variables": ["num__abonos, cat__canal_web, bool__activo"]})
    package, cases = _package(tmp_path, model_tables={"fusion": fused_table})
    page = Path(_decide(tmp_path, package, cases, FUSION_ONLY)["dashboard"]).read_text(encoding="utf-8")
    row = page[page.index(f'<tr data-id="{FUSION_ONLY}"'):]
    row = row[:row.index("</tr>")]
    assert "Fusión: abonos, canal_web, activo" in row          # analyst-facing names, no num__/cat__ prefix
    assert "Percentil fusión</th>" in page and "pbar-fusion" in row
    assert ">Alta</td>" in row and ">high</td>" not in row      # agent priority in the dashboard's language
    assert 'id="mFusionChips"' in page and "+ fusión de puntajes" in page


def test_non_fusion_dashboard_has_no_fusion_column_and_labels_the_stacked_vae(tmp_path):
    package, cases = _package(tmp_path, with_fusion=False, vae_input="stacked")
    page = Path(_decide(tmp_path, package, cases, "PERSON_099")["dashboard"]).read_text(encoding="utf-8")
    assert "Percentil fusión" not in page and 'id="mFusionScore"' not in page
    assert "<th>Percentil IF+VAE</th>" in page


def test_display_vars_only_drops_known_preprocessing_prefixes():
    from src.reporting.analyst_dashboard import _display_vars

    assert _display_vars("num__a, cyc__mes_sin,  x__y ,") == "a, mes_sin, x__y"
    assert _display_vars(None) == ""


_WALK = r"""
const assert = require('node:assert/strict');
const {pathToFileURL} = require('node:url');
const {chromium} = require(process.env.PLAYWRIGHT_MODULE || 'playwright');
(async () => {
  const browser = await chromium.launch({headless: true, executablePath: process.env.CHROME_PATH || undefined});
  try {
    const page = await (await browser.newContext({acceptDownloads: true})).newPage();
    const errors = [];
    page.on('pageerror', e => errors.push(String(e)));
    page.on('console', m => { if (m.type() === 'error') errors.push(m.text()); });
    await page.goto(pathToFileURL(process.argv[1]).href, {waitUntil: 'domcontentloaded'});
    const visible = () => page.$$eval('#priorityTableBody tr[data-id]', rs => rs.filter(r => !r.hidden).map(r => r.dataset.id));
    // filterTable runs on the next animation frame: wait until the shown rows belong to the active tab
    const settle = n => page.waitForFunction(n => {
      const tab = document.querySelector('.tabbtn.active').dataset.tabTarget;
      const shown = [...document.querySelectorAll('#priorityTableBody tr[data-id]')].filter(r => !r.hidden);
      return shown.length === n && shown.every(r => tab === 'reviewed' ? r.dataset.caseStatus !== 'sin_revision' : r.dataset.tab === tab);
    }, n);
    // 1. every tab's badge equals the rows it shows, and each row lands in exactly one tab
    const seen = [];
    for (const tab of ['if_only', 'vae_only', 'fusion_only', 'intersection']) {
      const badge = Number(await page.locator(`[data-tab-target="${tab}"] span`).innerText());
      await page.locator(`[data-tab-target="${tab}"]`).click(); await settle(badge);
      const ids = await visible(); seen.push(...ids);
      assert.equal(ids.length, badge, tab);
      assert.equal(await page.locator('#queueKpiValue').innerText(), String(badge), tab + ' KPI');
    }
    assert.deepEqual([...seen].sort(), JSON.parse(process.argv[2]).sort());
    // 2. the fusion-only case: one click opens its profile with the fused evidence
    await page.locator('[data-tab-target="fusion_only"]').click(); await settle(1);
    await page.locator('tr[data-id="PERSON_050"] .idc').click();
    assert.equal(await page.locator('#mId').innerText(), 'PERSON_050');
    assert.match(await page.locator('#mFusionPctl').innerText(), /^percentil \d/);
    assert.equal(await page.locator('#mAgentPriority').innerText(), 'Alta');
    // 3. status from the profile (1 action), close with Escape
    await page.selectOption('#mCaseStatus', 'en_revision');
    await page.keyboard.press('Escape');
    assert.equal(await page.locator('#overlay.open').count(), 0);
    // 4. status straight from the table row (1 action, no profile)
    await page.locator('[data-tab-target="if_only"]').click(); await settle(1);
    const ifId = (await visible())[0];
    await page.selectOption(`tr[data-id="${ifId}"] select.case-select`, 'cerrado');
    assert.equal(await page.locator('#overlay.open').count(), 0, 'row select must not open the profile');
    // 5. reviewed tab, badge and export contain exactly the managed cases
    await page.locator('[data-tab-target="reviewed"]').click(); await settle(2);
    assert.equal(await page.locator('#reviewedCount').innerText(), '2');
    const [download] = await Promise.all([page.waitForEvent('download'), page.locator('#exportCasesBtn').click()]);
    const csv = require('node:fs').readFileSync(await download.path(), 'utf8');
    assert.match(csv, /"PERSON_050","En revisión"/); assert.match(csv, new RegExp(`"${ifId}","Cerrado"`));
    // 6. search narrows, explains an empty result, and clears
    await page.fill('#tableSearch', 'PERSON_050'); await settle(1);
    await page.fill('#tableSearch', 'zzz'); await page.waitForSelector('#noMatchRow');
    await page.fill('#tableSearch', ''); await settle(2);
    // 7. state survives a reload; the close button closes the profile
    await page.reload(); assert.equal(await page.locator('#reviewedCount').innerText(), '2');
    await page.locator('[data-tab-target="fusion_only"]').click(); await settle(1);
    await page.locator('tr[data-id="PERSON_050"]').focus(); await page.keyboard.press('Enter');
    await page.locator('.xclose').click();
    assert.equal(await page.locator('#overlay.open').count(), 0);
    assert.deepEqual(errors, []);
  } finally { await browser.close(); }
})().catch(e => { console.error(e); process.exit(1); });
"""


@pytest.mark.browser
def test_live_fusion_dashboard_walk_every_tab_button_and_export(tmp_path):
    """Real browser: badges match rows, the fusion-only case is reachable in one
    click with its fused percentile, status changes from row or profile, the
    reviewed tab/export/search/reload agree. Fails on any console error."""
    chosen = [FUSION_ONLY, "PERSON_099", "PERSON_000"]
    package, cases = _package(tmp_path)
    out = _decide(tmp_path, package, cases, chosen)["dashboard"]
    result = subprocess.run(["node", "-e", _WALK, out, json.dumps(chosen)],
                            capture_output=True, text=True, encoding="utf-8", timeout=90)
    assert result.returncode == 0, result.stderr
