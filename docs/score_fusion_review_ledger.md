# Score-fusion review ledger (2026-11-30)

Scope: PR #7 (score fusion), plus the merge chain #5 → #6 → #7. Issues found are
in the [issue wiki](wiki/score-fusion-issues.md) and repeated patterns in the
[recurrence log](wiki/recurrence-log.md).

Every substep has a **definition of done (DoD)** and a **proof** that fails when
the substep is incomplete or wrong:

- `test:<file>::<function>`: a pytest test that fails without the change. Each
  one was checked by reverting the change and watching it fail.
- `test:<file>`: a whole test module.
- `doc:<file>::<regex>`: the evidence document must match the regex.
- `cmd:<shell>`: an external check (CI, GitHub, user). It exits non-zero until
  the step is really done. These need network access, so the suite does not run
  them. A `cmd:` row can only be marked `done — <date, sha or run id>`, with the
  observed result recorded.

`tests/test_review_ledger.py` parses this table. It fails when a row lacks a DoD
or proof, when a status is not `done`/`open`, when a `test:` target does not
exist, or when a `doc:` regex does not match. Because every `test:` target sits
in the suite, CI re-proves each `done` row on every push.

| ID | Substep | Definition of done | Proof | Status |
|---|---|---|---|---|
| 1.1 | Characterise fusion inputs/outputs (types, shapes, units) | Contracts table names dtype, shape, range and unit of every input/output | `doc:docs/score_fusion.md::## Contracts \(inputs, outputs, types\)` | done |
| 1.2 | Reject bad inputs instead of producing a queue | Too-small or non-finite references raise | `test:tests/test_score_fusion.py::test_calibrator_refuses_small_or_non_finite_inputs` | done |
| 1.3 | In-place replacement: default and opt-out modes | Default ships the fused queue; stacking turns fusion off | `test:tests/test_score_fusion.py::test_default_config_ships_the_fused_queue_and_stacking_turns_it_off` | done |
| 1.4 | In-place replacement: no change for non-fusion consumers | Without fusion the agent candidate set is the old IF ∪ VAE union | `test:tests/test_fusion_handoff.py::test_without_fusion_the_union_is_unchanged` | done |
| 1.5 | Calibration uses reference rows only (no leakage) | Fusion is fitted on validation rows and names the driver | `test:tests/test_score_fusion.py::test_fuse_detectors_uses_only_reference_rows_and_names_the_driver` | done |
| 2.1 | Diagram the data/function dependencies | Mermaid flowchart from detectors to Excel, package and dashboard | `doc:docs/score_fusion.md::## Data flow[\s\S]*?flowchart` | done |
| 2.2 | Diagram the implicit ensemble-mode state machine | Mermaid state diagram including the refusal state | `doc:docs/score_fusion.md::## Ensemble-mode state machine[\s\S]*?stateDiagram-v2` | done |
| 2.3 | Add it to the app-wide state-machine inventory | Inventory row M33 cites fusion.py | `doc:docs/state_machine_inventory.md::\| M33 \|.*fusion\.py` | done |
| 3.1 | Red team round 1: fused queue reaches the agent | Fusion-only case is a candidate and can be selected (FUS-001) | `test:tests/test_fusion_handoff.py::test_agent_can_select_a_fusion_only_case_and_it_gets_its_own_tab` | done |
| 3.2 | Red team round 2: numeric saturation | Far-out rows keep a strict order (FUS-002) | `test:tests/test_score_fusion.py::test_rows_far_beyond_the_reference_keep_their_order_instead_of_tying` | done |
| 3.3 | Red team round 3: drift and misattribution | Warning fires at +8 shift, silent at 0 (FUS-003) | `test:tests/test_score_fusion.py::test_drift_alarm_names_the_saturated_detector_and_stays_quiet_without_drift` | done |
| 3.4 | Red team round 4: explanations shown per tab | Fusion-only rows show both detectors' top-5 | `test:tests/test_fusion_handoff.py::test_fusion_only_row_shows_both_detectors_explanations` | done |
| 3.5 | Rules match their definitions | mean/max/fisher on surprisal rank as on probabilities | `test:tests/test_score_fusion.py::test_surprisal_rules_rank_exactly_like_their_probability_definitions` | done |
| 4.1 | Research best practice for score combination | Literature section with sources | `doc:docs/score_fusion.md::## Literature` | done |
| 4.2 | Assess connection pooling, outbox, optimistic locking | Written verdict with reason (no DB/broker/shared record) | `doc:docs/score_fusion.md::outbox` | done |
| 4.3 | Varied synthetic distributions | 10 seeds with contextual, global and local anomaly types | `doc:docs/validation/2026-11-30_score_fusion/score_fusion_benchmark.json::"seeds":10[\s\S]*"contextual"` | done |
| 4.4 | Real public data (ADBench Classical, incl. the Kaggle credit-card fraud set) | 11 labelled datasets × 3 seeds, average ranks and paired Wilcoxon per metric | `doc:docs/validation/2026-11-30_score_fusion/public_dataset_benchmark.json::"13_fraud"[\s\S]*"wilcoxon"` | done |
| 4.5 | Red team the research claims (calibration of the fused scale) | Each rule's tail share measured under correlated detectors; only claims that hold remain (FUS-010) | `test:tests/test_score_fusion.py::test_only_the_cauchy_rule_keeps_its_tail_calibrated_when_detectors_are_correlated` | done |
| 4.6 | State-of-the-art combination under dependence | Cauchy combination rule, overflow-free and continuous | `test:tests/test_score_fusion.py::test_cauchy_rule_orders_extreme_rows_and_is_continuous_at_its_log_switch` | done |
| 4.7 | Literature covers p-value combination, conformal calibration, benchmarks, comparison method | Liu & Xie, Vovk & Wang, Bates et al., ADBench and Demšar cited with their role | `doc:docs/score_fusion.md::Liu, Y\. & Xie[\s\S]*Bates, S\.[\s\S]*Demšar` | done |
| 4.8 | Default rule decided with the user on the evidence | Decision, evidence table and its caveats (exploratory synthetic rerun) documented; default is cauchy | `test:tests/test_score_fusion.py::test_cli_flags_reach_the_config` | done |
| 4.9 | Per-run recheck of the rule on the real data | Recommends forest-alone for a useless VAE, a flag-either rule for complementary detectors, keeps without enough episodes or without authorised labels | `test:tests/test_fusion_review.py::test_a_useless_vae_makes_it_recommend_the_forest_alone` | done |
| 4.10 | Recheck wired into the pipeline, gated by 4.5 | Labels used only when gate 4.5 authorises; non-keep logged as WARNING; artifact written | `test:tests/test_fusion_review.py::test_pipeline_hook_uses_labels_only_when_gate_4_5_authorises_them` | done |
| U.3 | User decision: default fusion rule | Pablo chose cauchy on the decision card (2026-11-30) | `doc:docs/score_fusion.md::Decision \(2026-11-30, Pablo\)` | done |
| 5.1 | Live Playwright walk of the triaged dashboard | Every tab, profile, status control, search, export and reload works with 0 console errors | `test:tests/test_fusion_handoff.py::test_live_fusion_dashboard_walk_every_tab_button_and_export` | done |
| 5.2 | UX: show the evidence that put a case in the queue | Fused percentile column, fused top-5, Spanish priority | `test:tests/test_fusion_handoff.py::test_fusion_run_dashboard_shows_the_fused_evidence_that_put_a_case_in_the_queue` | done |
| 5.3 | UX: no fusion chrome in non-fusion runs; consistent VAE label | Stacked run has no fusion column and says "IF+VAE" | `test:tests/test_fusion_handoff.py::test_non_fusion_dashboard_has_no_fusion_column_and_labels_the_stacked_vae` | done |
| 5.4 | UX: analyst-facing variable names | Only known preprocessing prefixes are dropped | `test:tests/test_fusion_handoff.py::test_display_vars_only_drops_known_preprocessing_prefixes` | done |
| 5.5 | Earlier first-setup / daily / weekly / monthly flow walk | Walk report with cross-tab consistency | `doc:docs/user_flow_review_2026-11-30.md::cross-surface consistency` | done |
| 5.6 | Live walk of the generated report and flow view (all links, buttons, details; 1366 and 390 px) | No dead nav links and no overflow at 390 px (FUS-011, FUS-012) | `test:tests/test_report_layout.py::test_report_grids_never_demand_more_than_the_viewport` | done |
| 5.7 | Reusable live page checker | Fails on dead anchors, overflow, unlabeled buttons and page errors; passes the fusion dashboard | `test:tests/test_report_layout.py::test_live_page_checker_catches_dead_links_overflow_and_errors` | done |
| 6.1 | Tests portable across machines | No test hardcodes a user path (FUS-004) | `test:tests/test_review_ledger.py::test_no_test_hardcodes_a_machine_specific_path` | done |
| 6.2 | pandas 3 compatibility | Episode IDs build with Arrow strings and empty input (FUS-005) | `test:tests/test_review_ledger.py::test_episode_ids_survive_arrow_backed_strings` | done |
| 6.3 | Complexity ratchet respected | Quality gate passes without raising a baseline (FUS-008) | `test:tests/test_quality_gate.py` | done |
| 6.4 | Issue wiki and recurrence log are complete | Every issue has all sections and real proofs; repeated patterns have deep dives | `test:tests/test_review_ledger.py::test_issue_wiki_entries_are_complete_and_cite_real_tests` | done |
| 7.1 | CI green on the PR head | Latest "Quality" run on claude/score-fusion succeeded | `cmd:gh api "repos/Mirloct/MV_v1/actions/runs?branch=claude/score-fusion&per_page=1" --jq '.workflow_runs[0].conclusion' \| grep -qx success` | done — 2026-11-30, runs 46502009188 and 46501991605 green on 68eb8f2 |
| 7.2 | Merge #5 | PR #5 head is an ancestor of main | `cmd:git fetch -q origin main && git merge-base --is-ancestor origin/claude/flow-consistency-fixes origin/main` | done — 2026-11-30, merge commit 8695e0d on main |
| 7.3 | Merge #6 after #5 | PR #6 head is an ancestor of main | `cmd:git fetch -q origin main && git merge-base --is-ancestor origin/claude/second-pass-on-flow-fixes origin/main` | done — 2026-11-30, merge commit 685960d on main (base retargeted to main first) |
| 7.4 | Merge #7 after #6 | PR #7 head is an ancestor of main | `cmd:git fetch -q origin main && git merge-base --is-ancestor origin/claude/score-fusion origin/main` | done — 2026-11-30, merge commit c22c767 on main |
| U.1 | User review: UX changes on the analyst dashboard | Pablo accepts or requests changes on PR #7 | `cmd:gh api repos/Mirloct/MV_v1/pulls/7/reviews --jq '[.[].state] \| index("APPROVED")' \| grep -qv null` | open |
| U.2 | User review: policy for fusion-only cases | Investigator confirms fusion-only cases belong in the agent's candidate set | `cmd:grep -q "fusion-only approved by" triage/CONTEXT.md` | open |
| 9.1 | Stats audit: paired CIs, exact tests and Holm for arm comparisons (STAT-001) | Hand-computed t interval, sign and Holm values reproduced | `test:tests/test_benchmark_stats.py::test_paired_comparison_matches_hand_computed_t_interval` | done |
| 9.2 | Stats audit: confirm the default on fresh seeds | 20-seed confirmatory JSON (seeds 101–120) with paired tests committed | `doc:docs/validation/2026-11-30_statistical_audit/score_fusion_benchmark_seeds101-120.json::"seed_start": 101[\s\S]*"paired_tests"` | done |
| 9.3 | Stats audit: collective anomalies reach OOT (STAT-002) | Generator spreads groups over all periods | `test:tests/test_benchmark_stats.py::test_collective_anomalies_can_land_outside_the_first_periods` | done |
| 9.4 | Stats audit: chance level and naive baselines (STAT-003) | Random-queue recall matches simulation; ECOD and robust z pass known-answer tests | `test:tests/test_benchmark_stats.py::test_chance_recall_agrees_with_simulated_random_queues` | done |
| 9.5 | Stats audit: drift alarm with a stated null (STAT-004) | Moderate shift alarms, collapse alarms, no-drift false-alarm rate < 0.5% | `test:tests/test_benchmark_stats.py::test_alarm_false_alarm_rate_under_no_drift_is_near_its_nominal_level` | done |
| 9.6 | Stats audit: second-pass routes on fresh seeds (STAT-009) | Paired route table in the audit doc | `doc:docs/statistical_audit_2026-11-30.md::## 7\. Second-pass route rerun[\s\S]*Holm` | done |
| 9.7 | Per-model IF transform confirmed on seeds 201–220 (STAT-006) | Benchmark JSON for seeds 201–220 with the option in place | `cmd:test -s docs/validation/2026-11-30_statistical_audit/score_fusion_benchmark_seeds201-220.json` | done — 2026-11-30, seeds 201–220: IF untransformed (if_robust) vs IF on Yeo-Johnson +0.247 all-types recall [95% CI +0.228, +0.267], 20/20 seeds, Holm p<0.001; default set in #12 |
| 9.8 | Semi-synthetic re-check of defaults on each real-data run | Planted-anomaly check runs on the real validation block and reports per-arm recall | `cmd:test -s artifacts/reports/real_data_default_check.json` | open |
| 9.9 | Planted re-check also covers the fusion rule and fusion vs each single detector (audit §6) | Fusion arms calibrated on the clean validation block find what either member sees | `test:tests/test_default_check.py::test_fusion_arms_fuse_the_members_and_find_what_either_member_sees` | done |
| 9.10 | Planted re-check recommends a switch only with Holm p < 0.05 (not only a CI above zero) | Five plantings whose t-interval clears zero but whose exact Wilcoxon p cannot reach 0.05 give `keep` | `test:tests/test_default_check.py::test_decide_does_not_switch_without_a_significant_holm_p` | done |
| 9.11 | Evidence packet for the isolated real-data run: aggregates only, identifiers hashed, leak stops the packet | Allowlist, keyed-hash redaction, whole-packet leak scan, manifest hashes, filled prompt | `test:tests/test_evidence_packet.py` | done |
| 9.12 | Independent review of the real-data packet returned (`results/eval_results.json`, scan clean) | The isolated reviewer's results are back and decided on by Pablo | `cmd:ls artifacts/evidence_packet/*/results/eval_results.json` | open |
| 9.13 | Planted dependency anomalies break the joint structure (ADBench-style), not one column | Every column of a planted row comes from a different donor in the same period; marginals kept | `test:tests/test_default_check.py::test_dependency_plant_keeps_marginals_and_breaks_the_joint_structure` | done |
| 10.1 | Model card per run (Mitchell et al. 2019), linked from the report | `model_card.md` has every required section in order, numbers only from this run's evidence, blind spots derived from planted recall vs chance | `test:tests/test_model_card.py::test_card_cites_the_evidence` | done |
| 10.2 | A run is not reportable without its model card | A failed card is a critical health check and the report shows a "NO reportable" banner | `test:tests/test_model_card.py::test_pipeline_hook_records_an_error_check_when_the_card_cannot_be_written` | done |
| 10.3 | Datasheets (Gebru et al. 2021): real-mart template and filled synthetic sheet | Synthetic sheet states each planted type and where it is visible (DD-05) | `doc:docs/datasheets/datasheet_synthetic_generator.md::## 4\. Planted anomaly types and their visibility \(DD-05\)` | done |
| 10.4 | Real-mart datasheet filled by the mart owner | One filled copy per mart version | `cmd:ls docs/datasheets/datasheet_real_mart_2*.md` | open |
| 10.5 | Datasheet generated per run (Gebru et al. 2021), measured on the panel the run modelled | Counts, window, key integrity, missing and zero shares are measured; owner-only answers print as pending (10.4); synthetic runs cite the marker, ground truth and declared mechanisms; no entity id leaves the run | `test:tests/test_datasheet.py::test_real_mart_sheet_has_every_section_and_marks_owner_answers_pending` | done |
| 10.6 | Model card shows 95% CIs next to chance, ignores evidence from earlier runs, and marks missing deployment evidence as pending | Hand-computed t-interval; a file older than the run is named and not cited; a synthetic run says the real-data check (9.8) is pending | `test:tests/test_model_card.py::test_synthetic_run_marks_deployment_evidence_pending` | done |
| 11.1 | Gap R-11: panel columns configurable | `features.panel_columns` reaches the engineer; bad values stop the run | `test:tests/test_panel_contrast_features.py::test_panel_columns_are_configurable_and_reach_the_engineer` | done |
| 11.2 | Gap R-10: robust own_z with minimum history and scale floor | Spike after a flat history detected; no z before 3 prior periods; floor in column units, fitted on the fit window; causal | `test:tests/test_panel_contrast_features.py::test_own_z_is_causal_future_values_do_not_change_the_past` | done |
| 11.3 | Gap: contextual residual (month / peer), off by default | Month outlier flagged, common shock not; peer outlier flagged; thin cells neutral | `test:tests/test_panel_contrast_features.py::test_peer_residual_flags_a_value_normal_overall_but_extreme_for_its_peer_group` | done |
| 11.4 | Gap: benchmark arms on registered fresh seeds 401–420 | JSON with panel, kNN and LOF arms and paired Holm tests committed | `doc:docs/validation/2026-11-30_gap_review/score_fusion_benchmark_seeds401-420.json::"seed_start": 401[\s\S]*"if_panel_robust_ctx"[\s\S]*"lof"` | done |
| 11.5 | Gap: pre-registered own-history detector on seeds 501–520 | Result (confirmed or refuted) written in docs/panel_features.md | `doc:docs/panel_features.md::Pre-registered follow-up[\s\S]*Result on seeds 501` | done |
| 11.6 | Gap: per-run error taxonomy with the shared R-07 audit draw | Lift exposes an over-represented category; HT estimate unbiased; pipeline calls the shared sampler strictly below the cut | `test:tests/test_error_taxonomy.py::test_pipeline_phase_ships_the_table_and_calls_the_shared_audit_sampler` | done |
| 11.7 | Course finding 1: docs say the forest reads Yeo-Johnson (FUS-016) | Docs name the shipped forest view; never call yeo-johnson its default | `test:tests/test_docs_forest_view.py::test_docs_name_the_forests_shipped_view_and_never_call_yeo_johnson_its_default` | done |
| 11.8 | Course finding 2: detector_comparison and real_data_default_check contradict (owner: ML engineering thread) | Final report shows both and states which governs on real data (PR #16, stacked on #13) | `cmd:gh api repos/Mirloct/MV_v1/pulls/16 --jq .merged \| grep -qx true` | done — 2026-12-01, PR #16 merged (0f48032) |
| 11.9 | Course finding 3: 96% "dominated" queue on a panel with no pattern (owner: ML engineering thread) | "Dominated" must beat a block-permutation null on the model's own view; no-pattern panel reads tail_driven (PR #16) | `cmd:gh api repos/Mirloct/MV_v1/pulls/16 --jq .merged \| grep -qx true` | done — 2026-12-01, PR #16 merged (0f48032) |
| 12.1 | Document-type codes read as categories, never as a quantity | A declared integer code column yields `cat__` features and no `num__` feature | `test:tests/test_document_type.py::test_declared_column_reaches_the_model_as_categories_not_as_a_number` | done |
| 12.2 | Fictitious (7/L) and guardian (a/b) IDs counted and shown in the error taxonomy; unknown codes reported | Groups per codebook; unknown codes warn; taxonomy lift exposes over-representation | `test:tests/test_document_type.py::test_taxonomy_shows_a_queue_that_over_represents_fictitious_ids` | done |
| 12.3 | Real column name declared for the mart | `data.document_type_column` set (uncommented) in configs/pipeline.yaml | `cmd:grep -qE "^  document_type_column: " configs/pipeline.yaml` | open |
| 12.4 | Policy for fictitious and guardian IDs (keep, exclude or score separately) | Pablo's decision recorded in CONTEXT.md with the run's counts | `cmd:grep -q "document-type policy decided" CONTEXT.md` | open |
| 11.10 | Gap follow-up: ship the own-history detector as an optional third fused score, off by default | Option exists and the real-data planted check reports it | `test:tests/test_own_history.py::test_recheck_compares_fusion_with_and_without_own_history_using_the_shipped_members` | done — 2026-12-07; fusion, rule review, dominance null and explanations take the third member (`tests/test_own_history.py`) |
| 11.11 | Gap follow-up: capacity-free per-type metrics, contextual information ceiling, kNN/LOF on the panel view, peer residual; pre-registered F1–F4 on seeds 601–620 | Result per family (supported or not) written in docs/panel_features.md with paired CIs and Holm p | `doc:docs/panel_features.md::Pre-registered: seeds 601[\s\S]*Result on seeds 601` | done — 2026-12-07; F1 primary supported (+0.102 macro recall), F1 local/contextual not supported, F2–F4 as predicted |
| 11.12 | Gap 17: top-k false-positive taxonomy on the benchmark (history depth, driver column, segment, size) | FP share vs clean share per slice with a paired CI over seeds | `doc:docs/panel_features.md::False-positive taxonomy` | done — 2026-12-07; volatile transaction amounts and rare segments (VAE) over-represented |
| 20.1 | Gap 22: reviewed cases needed for a 0.02 recall gain at 80% power, printed in every fusion-rule review | Section present with and without labels; paired McNemar n reaches 80% power by simulation; Holm m used | `test:tests/test_stats_gaps.py::test_n_paired_proportions_reaches_80_percent_power_by_simulation` | done |

Resume point: rows U.x (user reviews).
