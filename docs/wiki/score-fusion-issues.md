# Score-fusion issue wiki (FUS-###)

Created 2026-11-30 during the review of PR #7. Owner: lead. No personal data.

Every entry uses the same sections, so a recurring problem can be matched and
replayed: **Context**, **Symptom**, **Diagnostics**, **Root cause**, **Fix**,
**Proof** (a test that fails without the fix), **Replay** (commands to reproduce
or re-diagnose) and **Recurrence** (pattern ID in
[recurrence-log.md](recurrence-log.md)). `tests/test_review_ledger.py` fails if
an entry misses a section, names a test that does not exist, or names a pattern
that is not in the recurrence log.

Research behind these fixes is in [score_fusion.md](../score_fusion.md)
(Literature, Trade-offs, Review log). The step-by-step plan and its checks are in
[score_fusion_review_ledger.md](../score_fusion_review_ledger.md).

## FUS-001 Fused-queue members never reached the agent

- **Context:** Score fusion became the default deliverable (PR #7). The agent
  package was still built from the union of the IF and VAE P95 queues.
- **Symptom:** In the e2e run, 19–22 of 75 people in the fused P95 Excel were
  missing from `cases.jsonl`. An agent decision that selected one of them made
  `resolve_dashboard_selection` raise "outside P95 candidates".
- **Diagnostics:** Set difference between the fused Excel IDs and the package
  case IDs. Then call `resolve_dashboard_selection` with one of the missing IDs.
- **Root cause:** `export_agent_package` and `analyst_selection` knew only two
  detectors. A person who is moderately high on both can be top-5% fused while
  being in neither detector's own top 5%.
- **Fix:** Fusion scores/records are passed to the package
  (`_agent_score_maps`, `_agent_score_records`), the candidate set is
  IF ∪ VAE ∪ fusion, and the dashboard has a "Solo fusión" tab.
- **Proof:** `tests/test_fusion_handoff.py::test_fused_queue_member_outside_both_detector_queues_becomes_a_candidate`,
  `tests/test_fusion_handoff.py::test_agent_can_select_a_fusion_only_case_and_it_gets_its_own_tab`
- **Replay:** `python main.py` (synthetic dev run) and then count
  `detectors.fusion.selected and not iforest/vae.selected` in `cases.jsonl`.
  It was 21 in run 10abc241b8ce after the fix.
- **Recurrence:** P-01

## FUS-002 Extreme rows tied at p = 1.0

- **Context:** Fusion first mapped each score to a calibrated tail probability p.
- **Symptom:** All four planted outliers got the same fused score, so the queue
  order among the most anomalous rows was arbitrary.
- **Diagnostics:** `np.unique(fused[top_k])` collapsed to a single value.
  `1 - p` underflowed to 0 in float64 once a score was far above the reference
  maximum.
- **Root cause:** The rows were combined on the probability scale, which
  saturates. The tail information was lost before the rule ran.
- **Fix:** Fusion now works on surprisal z = −ln(1−p), which is computed
  analytically beyond the reference. Mean is applied with a log-sum-exp.
- **Proof:** `tests/test_score_fusion.py::test_rows_far_beyond_the_reference_keep_their_order_instead_of_tying`,
  `tests/test_score_fusion.py::test_surprisal_rules_rank_exactly_like_their_probability_definitions`
- **Replay:** Run `ScoreCalibrator` on a bimodal reference and score
  `[ref.max()+k*scale for k in 1..4]`. Every row must get a distinct surprisal.
- **Recurrence:** P-02

## FUS-003 Drift was credited to the wrong detector

- **Context:** The "driver" is the model with the larger surprisal.
- **Symptom:** With a +8 shift injected into VAE scores, 98% of the queue was
  attributed to the VAE, yet the queue order followed the forest (Spearman 0.98).
- **Diagnostics:** Compare driver shares with the rank correlation of the fused
  score against each detector, with and without the shift.
- **Root cause:** A shifted detector saturates and "drives" every row. It adds
  no ranking information, though, so attribution and ranking disagree.
- **Fix:** `tail_exceedance` and `_fusion_drift_alarm` log a WARNING when a
  model's OOT share above its own validation P95 exceeds 3 × 5%. The share is
  stored in `params["oot_share_above_val_p95"]`.
- **Proof:** `tests/test_score_fusion.py::test_drift_alarm_names_the_saturated_detector_and_stays_quiet_without_drift`
- **Replay:** Shift one detector's OOT scores by +8, rerun `_fusion_entry`,
  and grep the log for `oot_share_above_val_p95`.
- **Recurrence:** P-03

## FUS-004 Browser tests failed outside the author's machine

- **Context:** CI and local runs on Linux.
- **Symptom:** 15 tests failed with `Cannot find module 'C:/Users/Marco/...playwright'`.
- **Diagnostics:** Search the tests for `C:/Users` and for `require('` paths.
- **Root cause:** A Windows-only Playwright path was hardcoded in 6 test files.
- **Fix:** Use `require(process.env.PLAYWRIGHT_MODULE || 'playwright')` everywhere.
- **Proof:** `tests/test_review_ledger.py::test_no_test_hardcodes_a_machine_specific_path`
- **Replay:** `grep -rn "C:/Users" tests/` must print nothing.
- **Recurrence:** P-04

## FUS-005 pandas 3 Arrow strings broke episode IDs

- **Context:** pandas 3 makes string columns Arrow-backed by default.
- **Symptom:** `TypeError` from `_derive_episodes` while concatenating the
  entity and the month (3 tests).
- **Diagnostics:** `pd.__version__` was 3.x. Concatenating an Arrow string
  Series with an int Series fails.
- **Root cause:** The code added mixed-dtype Series with `+`.
- **Fix:** Build the IDs with a list comprehension over plain Python values.
- **Proof:** `tests/test_review_ledger.py::test_episode_ids_survive_arrow_backed_strings`
- **Replay:** `pip install "pandas>=3"` and run `pytest tests -k episode`.
- **Recurrence:** P-05

## FUS-006 Fusion runs shipped no IF/VAE explanations

- **Context:** In fusion mode `config.deliverable_models == ("fusion",)`, so
  Phase 9 explains only the fused queue.
- **Symptom:** The live dashboard walk showed "—" in the Top-5 column and
  "No disponible" for both detectors in every profile. The package had
  `top_5_variables_status = unavailable` for iforest and vae in all 153 cases.
- **Diagnostics:** Count `explanation_status` by detector in `cases.json`, then
  read the Phase 9 log lines. Only `[fusion] per-row top-5` appears.
- **Root cause:** The dashboard read explanations only from the IF and VAE
  tables. The fused table, which holds the driving model's top-5, was ignored.
- **Fix:** `triaged_dashboard` passes the fused inputs. The dashboard shows
  "Fusión: …" when a detector has no explanation, or when the case is
  fusion-only. The profile gets a Fusion score card, months and top-5.
- **Proof:** `tests/test_fusion_handoff.py::test_fusion_run_dashboard_shows_the_fused_evidence_that_put_a_case_in_the_queue`,
  `tests/test_fusion_handoff.py::test_live_fusion_dashboard_walk_every_tab_button_and_export`
- **Replay:** Build the triaged dashboard from an e2e package (see
  `docs/score_fusion_review_ledger.md` step 5.1) and open a fusion-only profile.
- **Recurrence:** P-01

## FUS-007 Labels the analyst cannot act on

- **Context:** UI/UX review during the live Playwright walk.
- **Symptom:** The agent priority showed `high` in an otherwise Spanish UI. The
  column "Banda" held queue names (IF/VAE/AMBOS/FUSIÓN), not a band. The modal
  and legend said "VAE" while the tabs said "IF+VAE" in stacked runs. Variable
  names kept `num__`/`cat__` prefixes. A fusion-only row showed 0/3 months.
- **Diagnostics:** Extract the visible text of the built HTML and compare every
  label with its data source. The Playwright screenshots are in the ledger.
- **Root cause:** Labels were hardcoded in several places, and the new fused
  queue was never wired into them.
- **Fix:** One `PRIORITY_LABELS` map is shared by table and modal. The column is
  renamed "Cola" with a tooltip. `vae_label` is used everywhere. Prefixes are
  stripped for display only. Months count fused-queue presence.
- **Proof:** `tests/test_fusion_handoff.py::test_fusion_run_dashboard_shows_the_fused_evidence_that_put_a_case_in_the_queue`,
  `tests/test_fusion_handoff.py::test_non_fusion_dashboard_has_no_fusion_column_and_labels_the_stacked_vae`,
  `tests/test_fusion_handoff.py::test_display_vars_only_drops_known_preprocessing_prefixes`
- **Replay:** `grep -n ">high<\|Percentil VAE" dashboard.html` must print
  nothing in a standalone fusion run.
- **Recurrence:** P-06

## FUS-008 Complexity gate rejected the review fixes

- **Context:** `scripts/quality_gate.py` ratchets cyclomatic complexity per function.
- **Symptom:** REJECT for `run_pipeline` (193 > 192), `export_agent_package`,
  `_selection` and `build_analyst_dashboard` (41 > 40).
- **Diagnostics:** `python scripts/quality_gate.py | grep REJECT`.
- **Root cause:** New branches were added inline in already-long functions.
- **Fix:** Extract helpers (`_agent_score_maps`, `_fusion_cells`,
  `_fusion_markup`, `_candidate_ids`, …). Never raise a baseline.
- **Proof:** `tests/test_quality_gate.py`
- **Replay:** `python scripts/quality_gate.py` must print `QUALITY PASSED`.
- **Recurrence:** P-07

## FUS-009 Browser test read rows before the filter ran

- **Context:** Writing the live walk.
- **Symptom:** After clicking "Solo fusión", the walk saw the previous tab's rows.
- **Diagnostics:** `filterTable` runs inside `requestAnimationFrame`, so the DOM
  updates one frame after the click.
- **Root cause:** This was a test-harness race, not a product bug. A wait on the
  count alone can be satisfied by the stale tab.
- **Fix:** Wait until every shown row belongs to the active tab.
- **Proof:** `tests/test_fusion_handoff.py::test_live_fusion_dashboard_walk_every_tab_button_and_export`
- **Replay:** Remove the `shown.every(...)` clause. The walk then fails
  intermittently on the tab-membership assertion.
- **Recurrence:** P-08
