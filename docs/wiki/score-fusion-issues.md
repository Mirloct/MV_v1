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

## FUS-010 "4.6 = 1% tail" was false for the fused score

- **Context:** The research red-team checked each claim in `score_fusion.md`,
  the report and the docstrings against the combination literature.
- **Symptom:** The report and the docs said a fused score of 4.6 marks the top
  1%. For the default `mean` rule the real share is 0.02–0.7%, for `max`
  1.4–2.0%, and for `fisher` 5.6–9.6%, depending on how correlated IF and VAE are.
- **Diagnostics:** Simulate uniform tail p-values at correlations 0, 0.5 and
  0.9 (400k rows), fuse them, and count the share above ln(100).
- **Root cause:** Each detector's surprisal is calibrated (a conformal p-value),
  but a function of two dependent p-values is not. Fisher's method assumes
  independence. The arithmetic mean of p-values is valid only after a factor
  of 2 (Vovk & Wang 2020).
- **Fix:** The wording is corrected in the report, docs and docstrings. A new
  `cauchy` rule (Cauchy combination test, Liu & Xie 2020) stays calibrated at
  any correlation (1.01–1.07%). Thresholds were never affected, because they
  are calibrated on the validation fused scores.
- **Proof:** `tests/test_score_fusion.py::test_only_the_cauchy_rule_keeps_its_tail_calibrated_when_detectors_are_correlated`,
  `tests/test_score_fusion.py::test_cauchy_rule_orders_extreme_rows_and_is_continuous_at_its_log_switch`
- **Replay:** The simulation in the test, with `rule` set to each of
  `FUSION_RULES`.
- **Recurrence:** P-09

## FUS-011 Report jump-nav linked to chapters that were not rendered

- **Context:** Live Playwright walk of `anomaly_report.html` from a
  `--no-suite` e2e run (every link, button and `<details>` clicked, at 1366
  and 390 px).
- **Symptom:** "Diagnóstico cruzado", "Interpretación" and "Sensibilidad" in the
  sticky nav pointed at ids that did not exist, so the clicks did nothing.
- **Diagnostics:** Compare every `href="#x"` with `document.getElementById(x)`.
- **Root cause:** The nav was a fixed string, while those chapters render
  only when their phase ran.
- **Fix:** `_prune_jump_nav` drops links whose target id is absent from the
  final page.
- **Proof:** `tests/test_report_layout.py::test_jump_nav_drops_links_to_chapters_that_did_not_render`,
  `tests/test_report_layout.py::test_jump_nav_is_untouched_when_every_chapter_rendered`
- **Replay:** `node pages.cjs anomaly_report.html` (the walk script in the
  ledger, step 5.6) and read `deadAnchors`.
- **Recurrence:** P-06

## FUS-012 Report overflowed a 390 px phone by 50 px

- **Context:** Same walk, narrow viewport.
- **Symptom:** The model cards were 420 px wide on a 390 px screen. After the
  first fix, 8 px of overflow remained, caused by a wide parameter table inside
  a grid item.
- **Diagnostics:** List the elements whose right edge passes the viewport and
  that have no scrolling ancestor.
- **Root cause:** `minmax(420px, 1fr)` has a hard minimum. Grid items default
  to `min-width: auto`, so a table's min-content width pushes the column wider.
- **Fix:** `minmax(min(Npx, 100%), 1fr)` on every report grid, plus
  `min-width: 0` on the grid children. The tables then scroll inside their
  `.table-wrap`.
- **Proof:** `tests/test_report_layout.py::test_report_grids_never_demand_more_than_the_viewport`
- **Replay:** Walk the report at 390 px. `overflow390` must be 0.
- **Recurrence:** P-10

## FUS-013 The default rule depended on which benchmark you trusted

- **Context:** Red team of the research behind #7's default (`mean`).
- **Symptom:** On the synthetic panel `mean` won. On 11 real public datasets
  `mean` was the weakest fusion rule, and the forest alone beat every rule.
  No single default was supported by both sources.
- **Diagnostics:** Paired per-seed comparisons on both benchmarks (Wilcoxon,
  Holm), plus each detector's standalone strength. On the public sets the
  default VAE was far weaker than the forest (shuttle 0.09 vs 0.98 PR-AUC).
- **Root cause:** The best rule depends on whether both detectors are
  competent on the data at hand. `mean` needs both, while `cauchy`/`max` let
  one strong detector carry a row. Benchmarks with different data generators
  reward different rules.
- **Fix:** The default becomes `cauchy` (the user's decision, on the evidence),
  and every run re-checks the rule on its own data. With labels authorised by
  gate 4.5 it can recommend `switch_rule` or `disable_fusion`. It never
  switches silently.
- **Proof:** `tests/test_fusion_review.py::test_a_useless_vae_makes_it_recommend_the_forest_alone`,
  `tests/test_fusion_review.py::test_complementary_detectors_make_it_recommend_a_rule_that_lets_either_one_flag`,
  `tests/test_fusion_review.py::test_too_few_positive_episodes_never_trigger_a_change`
- **Replay:** `python tools/public_dataset_benchmark.py --data-dir <npz> --seeds 3`,
  then read `fusion_rule_review.md` from any real run.
- **Recurrence:** P-11

## FUS-014 `own_z` hid a spike after a flat history and fired on two points

- **Context:** Gap review R-10 of the within-entity panel features.
- **Symptom:** An entity at 10, 10, 10, 10, 10, then 50 got `own_z = 0` on
  the jump. An entity with only two prior months already got a z-score.
- **Diagnostics:** Read the expanding mean/std code. `np.where(std_prev > 0,
  …, 0.0)` maps a zero prior std to 0, and the count guard was `cnt_prev > 1`.
- **Root cause:** A mean/std z with no scale floor and no minimum history.
  "Deviation from the entity's own history" was the documented meaning, but
  the computation does not have it on flat or short histories.
- **Fix:** `own_z_method: robust` (default): median and 1.4826·MAD of at least
  3 strictly-prior values, with a scale floor in the column's own units
  (fitted on the fit window). `classic` is kept for A/B.
- **Proof:** `tests/test_panel_contrast_features.py::test_robust_own_z_sees_a_spike_after_a_flat_history_that_classic_hides`,
  `tests/test_panel_contrast_features.py::test_own_z_is_neutral_until_min_history_prior_periods`,
  `tests/test_panel_contrast_features.py::test_scale_floor_is_in_the_columns_units_and_is_fitted_on_the_fit_window_only`
- **Replay:** `pytest tests/test_panel_contrast_features.py -q`, then the
  benchmark on seeds 401–420 (docs/panel_features.md).
- **Recurrence:** P-09

## FUS-015 Panel features only knew the synthetic column names

- **Context:** Gap review R-11.
- **Symptom:** With `--panel-features` on a real panel, no lag/diff/own_z
  column appeared, and no warning said why.
- **Diagnostics:** `PanelFeatureEngineer.fit` intersects the panel with
  `_DEFAULT_PANEL_FEATURE_COLS`, which lists the generator's names
  (`account_balance`, `income`, …). No config key could override it.
- **Root cause:** A synthetic-data assumption was hard-coded in a production
  path, with a silent skip for absent columns.
- **Fix:** `features.panel_columns` (plus every other panel option) in
  `configs/pipeline.yaml`, carried by `main._panel_feature_kwargs` to the
  pipeline, the section-9 backtests and the run metadata.
- **Proof:** `tests/test_panel_contrast_features.py::test_panel_columns_are_configurable_and_reach_the_engineer`,
  `tests/test_panel_contrast_features.py::test_bad_features_values_in_the_config_file_stop_the_run`
- **Replay:** set `features.panel_columns: [<real columns>]`, run, and check
  `*_own_z` in the feature list of `execution.log`.
- **Recurrence:** P-17

## FUS-016 Docs still said the forest reads the Yeo-Johnson matrix

- **Context:** The course thread reran main after PR #12.
- **Symptom:** `docs/decisiones_de_modelado.md`, `docs/models_isolation_forest.md`
  and the README presented `yeo-johnson` as the forest's input and default.
- **Diagnostics:** `main.PipelineConfig.iforest_numeric_view` is
  `"untransformed"` since PR #12; the docs predate it.
- **Root cause:** A default changed in code; prose describing it was not part
  of the change.
- **Fix:** All three docs now say the Yeo-Johnson matrix is the VAE's and
  cite the 20-seed evidence for the forest's own view. The models doc example
  builds the forest's view.
- **Proof:** `tests/test_docs_forest_view.py::test_docs_name_the_forests_shipped_view_and_never_call_yeo_johnson_its_default`
- **Replay:** `grep -n "yeo-johnson" docs/decisiones_de_modelado.md docs/models_isolation_forest.md README.md`
- **Recurrence:** P-06

## FUS-017 The benchmark cannot see the `own_z` fix

- **Context:** Seeds 401–420, robust vs classic `own_z`.
- **Symptom:** Robust `own_z` vs classic: +0.003 all-types recall [−0.003,
  +0.009], Holm p=0.21. The fix that the unit tests prove made no measurable
  difference.
- **Diagnostics:** The generator plants local anomalies as a 6× jump from the
  entity's mean on noisy histories. It never plants a flat history followed
  by a spike, or a jump at month 2 or 3, which are the two cases the fix
  changes.
- **Root cause:** The test bed does not contain the failure mode being fixed,
  so the benchmark cannot confirm or refute the fix.
- **Fix:** First justified by unit tests only. Closed 2026-12-07: the
  generator now has optional history shapes (flat-history spikes, early jumps,
  late entrants), off by default. Pre-registered F6 on seeds 801–820 confirmed
  all three predictions: flat-spike AUC 0.62 → 0.99, early-jump AUC
  0.96 → 0.74 (abstains at 2 prior values, by design), and short-history false
  alarms 0.44 → 0.19 (all Holm p<0.001).
- **Proof:** `tests/test_panel_contrast_features.py::test_robust_own_z_sees_a_spike_after_a_flat_history_that_classic_hides`,
  `tests/test_history_shapes.py::test_flat_spike_has_a_constant_history_then_one_moderate_oot_jump`
- **Replay:** `python tools/anomaly_coverage_benchmark.py --seed-start 801 --seeds 20 --no-vae --shapes`
- **Recurrence:** P-13

## FUS-018 Panel-feature forests read "no history" as "perfectly normal"

- **Context:** Round 2, seeds 801–820 with late entrants planted (not a
  pre-registered hypothesis; seen while reading F6/F7).
- **Symptom:** Every forest with panel features ranks early jumps *below*
  clean entities (entity AUC 0.21) and almost never queues a clean
  short-history entity (`fpr5_short` 0.001–0.002 against a nominal 0.05). The
  forest without panel features does not (early-jump AUC 0.59).
- **Diagnostics:** Per-type AUC and short-history false-alarm rate per arm
  (`tools/anomaly_coverage_benchmark.py --shapes`). The rows involved have 1–3
  prior periods, so most lag/diff/ratio/own_z columns hold the neutral fill.
- **Root cause:** The neutral fill (0 for diffs and z, 1 for ratios) is the
  most typical value of those columns, so a row with no history sits in the
  densest part of the space and takes long isolation paths. "Unknown" becomes
  "normal".
- **Fix:** Open. Tried and refuted: a capped `history_depth` column
  (missing-indicator method). Pre-registered as F8 and run on seeds 1001–1020,
  it left early-jump AUC at 0.18 → 0.20 (Holm p 0.69) and short-history false
  alarms at 0.3% (docs/panel_features.md, "F8 result"). One column among about
  90 is rarely split on. The option `features.history_depth` stays off. The
  mitigation is still the own-history member (early-jump AUC 0.77) and its
  reserved lane, now a pipeline option (`fusion.own_history_lane_share`,
  ledger 13.4). Next candidate: a depth-stratified scorer for short histories.
- **Proof:** `tests/test_history_shapes.py::test_early_jump_comes_at_the_3rd_or_4th_observed_month_of_a_late_entrant`,
  `tests/test_history_shapes.py::test_short_history_false_alarm_rate_is_the_share_above_the_clean_95th_percentile`
- **Replay:** `python tools/anomaly_coverage_benchmark.py --seed-start 801 --seeds 20 --no-vae --shapes`
  (rows `if_panel_ctx`, `if_panel_classic`; columns `auc_early_jump`, `fpr5_short`);
  F8: `--seed-start 1001` (rows `if_panel_ctx`, `if_panel_ctx_depth`).
- **Recurrence:** P-18

## FUS-019 Reviewed outcomes never reached the model, and no script carried them

- **Context:** Pablo asked whether the model can learn from reviewed cases when
  it keeps finding the same pattern, and whether that is a script.
- **Symptom:** The only way reviews entered the model was a labels file dropped
  in `data/reviewed_labels/` and read by the main run (gate 4.5). Nothing
  produced that file from analysts' work. The dashboard export holds the work
  status (Sin revisión, En revisión, Cerrado) and no outcome, so "Cerrado" could
  be mistaken for "confirmed".
- **Diagnostics:** Read `analyst_dashboard.py::exportReviewedCases` (columns:
  entity, identities, estado, change timestamps), `event_labels.find_labels_file`
  (one file is read, so a second file would shadow the first) and the label
  contract (unlisted is never negative).
- **Root cause:** The label contract was written for a finished labels file, not
  for the step before it. The step between an analyst closing a case and a
  labelled episode had no owner.
- **Fix:** `tools/pattern_memory.py intake` validates a reviewed-cases file
  (required `resultado`: confirmado, descartado, indeterminado), refuses a
  dashboard export without it and says why, refuses conflicts, is idempotent by
  file hash, and merges into the single `reviewed_labels.csv` a run reads
  (a second file beside it would be shadowed by it). What the labels can change
  is unchanged: below 30 mature episodes nothing is trained (gate 4.5). Open
  follow-up: ledger 15.5, the dashboard export still lacks the outcome column.
- **Proof:** `tests/test_pattern_registry.py::test_dashboard_export_without_outcome_is_refused_with_the_reason`,
  `tests/test_pattern_registry.py::test_intake_output_is_read_by_the_run_loader_with_unknown_as_unknown`
- **Replay:** `python tools/pattern_memory.py intake casos.csv --labels-dir /tmp/labels`
- **Recurrence:** P-19

## FUS-020 A pattern analysts confirmed was not remembered by the next run

- **Context:** Same question: how to avoid forgetting patterns found over time.
- **Symptom:** Phase 8d describes the patterns in this run's queue and keeps
  nothing. A pattern confirmed in one window can fall below the cut after a
  retrain (window moved, detector re-tuned, another pattern took the capacity)
  and no run reports it.
- **Diagnostics:** Read `pattern_dominance.py` (per-run, writes
  `pattern_dominance_<model>.json`, no state across runs) and searched the repo
  for any store of decided patterns: none besides second-pass specs, which
  record exclusions, not what was confirmed.
- **Root cause:** The pipeline measured what it found, never what it stopped
  finding. There was no register of decided patterns and no regression check
  against it (Breck et al. 2017; the continual-learning remedy is rehearsal of
  old cases, Kirkpatrick et al. 2017).
- **Fix:** An append-only, hash-chained register of patterns
  (`artifacts/pattern_registry.jsonl`; signatures only, no entity ids) and
  Phase 8e, which reports per pattern how many OOT entities match, how many are
  in the queue, which fell below the cut and whether capture dropped since the
  previous run. It changes no score and no queue. A confirmed pattern that
  leaks is a decision for a person: widen the queue, a lane, or a second pass.
- **Proof:** `tests/test_pattern_registry.py::test_pattern_entities_missing_from_the_queue_are_leaks_and_named`,
  `tests/test_pattern_registry.py::test_editing_a_line_is_detected`
- **Replay:** `python tools/pattern_memory.py register ...` then `python main.py`, and read
  `artifacts/reports/pattern_memory.md`
- **Recurrence:** P-19

## FUS-021 A filled zero in a null-denominator ratio reads as a real zero

- **Context:** The real-mart datasheet (docs/datasheets/datasheet_real_mart_202612.md, section 5) says the only
  nulls are ratios whose denominator is null, that a zero is a real value, and that the pipeline imputes 0 with
  no indicator.
- **Symptom:** For those columns the detectors see 0 for both "the ratio is zero" and "there is no ratio". An
  entity with no data looks like an entity whose ratio is exactly zero.
- **Diagnostics:** `_make_numeric_imputer` fills a constant 0.0 with no indicator, by earlier explicit project
  decision (no statistic is learned, so nothing leaks across the split). Nothing measured how often the two
  zeros coincide on a real panel.
- **Root cause:** The same one as FUS-018: a neutral fill for "not computable" sits where "normal" sits. The
  decision to skip an indicator was made when nulls were assumed rare; the owner's answer shows where they are.
- **Fix:** Measure first. Phase 8g writes `missing_zero_collision.{json,md}`: per column with nulls, nulls,
  real zeros and the ambiguity nulls / (nulls + real zeros), `material` at 20% ambiguity and 1% nulls. No
  indicator is added and no default changes: the previous decision stands until the planted-anomaly re-check on
  the real panel shows an indicator helps (ledger 18.4, open).
- **Proof:** `tests/test_missing_zero_and_seasonality.py::test_ambiguity_is_nulls_over_nulls_plus_real_zeros_and_flags_only_material_columns`
- **Replay:** `python main.py` on the real panel, then read `artifacts/reports/missing_zero_collision.md`
- **Recurrence:** P-18

