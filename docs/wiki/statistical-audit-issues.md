# Statistical audit issue wiki (STAT-###)

Created 2026-11-30 by the statistics-methodology audit of PRs #5–#7. Owner:
statistics auditor. No personal data. Full write-up, tables and seed registry:
[statistical_audit_2026-11-30.md](../statistical_audit_2026-11-30.md).

Same sections as the [score-fusion wiki](score-fusion-issues.md), checked by
`tests/test_review_ledger.py`: **Context**, **Symptom**, **Diagnostics**,
**Root cause**, **Fix**, **Proof**, **Replay**, **Recurrence**.

## STAT-001 The default was chosen and reported on the same ten seeds, without intervals

- **Context:** PR #7 picked `fusion mean, std VAE` out of eleven arms by its mean over seeds 1–10 and reported "+0.045 (8/10)" against stacking and "+2 points" over the forest alone.
- **Symptom:** No confidence interval, no multiplicity control, and the reported seeds were the selection seeds. 8 wins of 10 is a two-sided sign-test p of 0.109.
- **Diagnostics:** Paired differences per seed with a t interval, exact sign and Wilcoxon tests, Holm over the arms; then the same table on 20 fresh seeds (101–120).
- **Root cause:** The benchmark printed means and win counts only, and had no way to run on seeds other than 1..n.
- **Fix:** `src/evaluation/benchmark_stats.py` (paired CI, sign, Wilcoxon, Holm, `compare_family`); the benchmark reports every arm against `stacked_vae`, `if_only` and `ecod` and takes `--seed-start`. Confirmatory result on 20 fresh seeds: fusion beats stacking (macro recall +0.066 [+0.048, +0.083], 19/20, Holm p = 6e-5), but it does **not** beat the forest alone: recall −0.018 [−0.049, +0.014], entity PR-AUC −0.035 [−0.060, −0.010] (14 of 20 seeds worse, Holm p = 0.03). The "+2 points over the forest" claim is refuted.
- **Proof:** `tests/test_benchmark_stats.py::test_eight_of_ten_wins_is_not_significant`, `tests/test_benchmark_stats.py::test_paired_comparison_matches_hand_computed_t_interval`, `tests/test_benchmark_stats.py::test_holm_adjustment_matches_hand_calculation`
- **Replay:** `python tools/score_fusion_benchmark.py --seeds 20 --seed-start 101 --out <dir>`; raw output in `docs/validation/2026-11-30_statistical_audit/`.
- **Recurrence:** P-12

## STAT-002 Collective anomalies never reached validation, test or OOT

- **Context:** The synthetic generator plants four anomaly types. Collective groups are meant to be spread over periods 1..15.
- **Symptom:** Every benchmark table had columns for global, local and contextual only. In all ten seeds of the PR #7 evidence the collective type was absent from OOT.
- **Diagnostics:** `ground_truth.parquet` grouped by period for collective rows: always the 2nd–6th months.
- **Root cause:** `np.tile(candidate_periods, reps)[:n_groups]` truncated to the first `n_groups` periods *before* `rng.shuffle`, so the shuffle only permuted periods 1–5. All collective rows sat in training months: the detectors were trained on them and never evaluated on them.
- **Fix:** Shuffle all candidate periods, then truncate (`src/data/synthetic.py`). Collective groups now reach OOT on 15 of 20 seeds. This changes the generator's random stream: every synthetic number produced before this fix is reproducible only from the older commit.
- **Proof:** `tests/test_benchmark_stats.py::test_collective_anomalies_can_land_outside_the_first_periods` (fails on the old code: every seed puts its group in period 1).
- **Replay:** `generate_synthetic_panel(seed=s)` for several seeds; list the periods of `anomaly_type == "collective"`.
- **Recurrence:** P-13

## STAT-003 No chance level and no naive baseline next to the detector metrics

- **Context:** Recall at the OOT P95 queue and PR-AUC were reported without saying what a random queue or a trivial rule gets.
- **Symptom:** The raw-input VAE (recall 0.042) sits at the chance level of a random queue (k/N = 0.05); contextual and local recall are at chance for **every** arm (e.g. forest contextual 0.036 [0.022, 0.050], fusion local 0.039 [0.025, 0.053]). Two parameter-free baselines beat every shipped arm: ECOD (macro recall 0.231, entity PR-AUC 0.234) and max robust z (finds 100% of global anomalies; the forest finds 24%).
- **Diagnostics:** `chance_recall`, row/entity prevalence and the `ecod` / `robust_z_max` arms in the benchmark JSON.
- **Root cause:** The benchmark compared complex arms with each other only (Campos et al. 2016 and ADBench, Han et al. 2022, both require random and simple baselines).
- **Fix:** `src/evaluation/naive_baselines.py` (ECOD, robust z, fitted on train only) and chance/prevalence columns in every benchmark table.
- **Proof:** `tests/test_benchmark_stats.py::test_chance_recall_agrees_with_simulated_random_queues`, `tests/test_benchmark_stats.py::test_ecod_puts_the_planted_outlier_first_and_is_affine_invariant`, `tests/test_benchmark_stats.py::test_robust_z_max_hand_value_and_fit_rows_only`
- **Replay:** Read `summary[*].chance_recall` and the `ecod` row in `score_fusion_benchmark_seeds101-120.json`.
- **Recurrence:** P-12

## STAT-004 The drift alarm used a fixed 15% with no stated null, and only one side

- **Context:** Phase 7b warns when a detector puts more than 3 × 5% of OOT rows above its validation P95.
- **Symptom:** At 6,000 OOT rows a shift that sends 12.6% of rows above P95 (2.5× the alert volume) was silent; a detector whose OOT scores collapsed to the bulk (0% above P95) was never flagged; on tiny blocks the false-alarm rate was unknown.
- **Diagnostics:** `exceedance_false_alarm_rate` and the no-drift exceedance measured on 30 seeds (OOT 2.8–5.7%, test 3.2–5.3%).
- **Root cause:** A rule of thumb in place of a test: no sampling distribution, no entity correlation, no practical tolerance.
- **Fix:** `src/evaluation/exceedance_alarm.py`: Wilson interval on the share with the effective sample size divided by the OOT rows per entity; `high` when the lower bound exceeds 2× the expected 5%, `low` when the upper bound is below half of it, `insufficient` under 30 effective rows. About 0.1% false alarms per side. Verdicts stored in `params["oot_exceedance_verdict"]`.
- **Proof:** `tests/test_benchmark_stats.py::test_alarm_catches_a_moderate_shift_the_fixed_15_percent_rule_missed`, `tests/test_benchmark_stats.py::test_alarm_flags_a_detector_whose_oot_scores_collapsed`, `tests/test_benchmark_stats.py::test_alarm_false_alarm_rate_under_no_drift_is_near_its_nominal_level`, `tests/test_score_fusion.py::test_drift_alarm_names_the_saturated_detector_and_stays_quiet_without_drift`
- **Replay:** Shift one detector's OOT scores by +0.5 SD and call `_fusion_drift_alarm` with `verdicts_out={}`.
- **Recurrence:** P-15

## STAT-005 Metrics in different units, and a pooled recall whose mix changes by seed

- **Context:** The queue ranks entities; recall was entity-level, PR-AUC row-level. "All types" pooled entities of all types.
- **Symptom:** Row PR-AUC and queue recall can disagree about the order of arms (row PR-AUC rewards scoring every month of an entity). Once collective groups (20–50 entities) reach OOT on some seeds and not others, "all types" is dominated by whichever type happens to be large in that seed.
- **Diagnostics:** `oot_entity_pr_auc` and `macro_types` next to the old columns; per-seed `population.n_anomalous_entities`.
- **Root cause:** Metric definitions were not tied to the decision unit (the analyst works entities) and pooled over a varying mix.
- **Fix:** Entity-level PR-AUC (entity score = max over its OOT rows) and macro recall (equal weight per type) in every run; paired tests on both.
- **Proof:** `tests/test_benchmark_stats.py::test_compare_family_adjusts_across_arms`, `tests/test_benchmark_stats.py::test_chance_recall_agrees_with_simulated_random_queues`
- **Replay:** Compare `all_types` and `macro_types` per seed in the benchmark JSON.
- **Recurrence:** P-12

## STAT-006 Yeo-Johnson in front of the forest hides the anomalies it should find first

- **Context:** One numeric transform (Yeo-Johnson) feeds both detectors (review item R-06).
- **Symptom:** Global anomalies are perfectly separable on `account_balance` after the transform (seed 1: min 6.10 vs max 4.59 for all other rows), yet their median forest rank is 609 of 6,000 OOT rows. On 20 fresh seeds the same forest on linearly scaled numerics gets macro recall 0.408 vs 0.170 and entity PR-AUC 0.392 vs 0.171 (20/20 seeds), and beats ECOD and every fusion rule.
- **Diagnostics:** `if_robust`, `if_standard`, `if_quantile` arms (same columns, same forest, only the numeric transform changes).
- **Root cause:** Yeo-Johnson is fitted to make columns Gaussian, so it pulls the right tail toward the bulk; the forest splits uniformly between a node's min and max, so the gap that isolates an extreme shrinks. The forest is exactly invariant to increasing affine maps, so `robust` and `standard` give identical scores; `quantile` caps everything beyond the training range and is worse still.
- **Fix:** Per-model `iforest_numeric_view` (default `untransformed`, `src/preprocessing/iforest_view.py`): the forest reads the untransformed (linear) view, the VAE keeps Yeo-Johnson. Confirmed on the reserved seeds 201–220 (ledger 9.7): +0.247 all-types recall [95% CI +0.228, +0.267], 20/20 seeds, Holm p<0.001; default set in PR #12.
- **Proof:** `tests/test_benchmark_stats.py::test_isolation_forest_is_invariant_to_per_column_affine_scaling`, `tests/test_benchmark_stats.py::test_yeo_johnson_shrinks_the_gap_that_isolates_a_planted_extreme`
- **Replay:** `python tools/score_fusion_benchmark.py --seeds 20 --seed-start 201`; compare `if_only` with `if_robust` (result committed in `docs/validation/2026-11-30_statistical_audit/score_fusion_benchmark_seeds201-220.json`).
- **Recurrence:** P-14

## STAT-007 The forest's calibration reference is in-sample (measured: negligible)

- **Context:** The forest is refitted on train + validation; fusion calibrates it on validation scores.
- **Symptom:** Hypothesis only: in-sample scores look more normal, so OOT probabilities would come out high and fusion would lean to the forest.
- **Diagnostics:** The `fusion_std_mean_if_train` arm (forest fitted on train only, reference out-of-sample) and the OOT exceedance of both forests.
- **Root cause:** Not a defect on this data: OOT share above validation P95 is 3.94% (in-sample forest) vs 3.67% (train-only); fused macro recall 0.152 vs 0.151, entity PR-AUC 0.136 vs 0.136 over 20 seeds. Agrees with R-08.
- **Fix:** None needed; accepted limitation, now measured in every benchmark run instead of argued.
- **Proof:** `tests/test_score_fusion.py::test_fuse_detectors_uses_only_reference_rows_and_names_the_driver`, `tests/test_benchmark_stats.py::test_alarm_false_alarm_rate_under_no_drift_is_near_its_nominal_level`
- **Replay:** `exceedance_above_val_p95.in_sample_if` vs `.train_only_if` in each run of the benchmark JSON.
- **Recurrence:** P-15

## STAT-008 Per-type differences of one or two entities were read as findings

- **Context:** `docs/score_fusion.md` says contextual anomalies "get slightly worse with mean (0.033 vs 0.053)" and that `max` and round robin "hold them".
- **Symptom:** Each seed has 30–40 contextual entities in OOT; 0.02 is under one entity. Every arm's contextual recall is inside the chance band around 0.05.
- **Diagnostics:** Per-type means with 95% CIs over 20 seeds (audit doc, table 3).
- **Root cause:** Means were interpreted without their sampling error or the chance level.
- **Fix:** The audit doc replaces the statement; the benchmark now prints CIs. Text correction in `docs/score_fusion.md` sent to its owner.
- **Proof:** `tests/test_benchmark_stats.py::test_paired_comparison_matches_hand_computed_t_interval`, `tests/test_benchmark_stats.py::test_chance_recall_agrees_with_simulated_random_queues`
- **Replay:** Contextual column of `score_fusion_benchmark_seeds101-120.json`, all arms.
- **Recurrence:** P-12

## STAT-009 Second-pass routes compared on three seeds, with the old generator

- **Context:** `docs/second_pass.md` ranks routes by mean ± sd over 3 seeds (e.g. B 0.168 ± 0.043 vs D' 0.119 ± 0.017).
- **Symptom:** Three seeds give a t interval about 2.5 SD wide each side; the panel had no collective anomalies outside training months (STAT-002).
- **Diagnostics:** Paired tests of each route against the first pass on 10 fresh seeds (301–310) with the fixed generator.
- **Root cause:** Same as STAT-001 and STAT-002: no uncertainty reporting, and the generator defect.
- **Fix:** `tools/second_pass_route_benchmark.py` now takes `--seed-start` and prints paired CIs with Holm; rerun recorded in the audit doc.
- **Proof:** `tests/test_benchmark_stats.py::test_compare_family_adjusts_across_arms`, `tests/test_benchmark_stats.py::test_collective_anomalies_can_land_outside_the_first_periods`
- **Replay:** `python tools/second_pass_route_benchmark.py --seeds 10 --seed-start 301 --out <dir>`.
- **Recurrence:** P-13

## STAT-010 "Keep" verdicts printed without the run's power

- **Context:** `real_data_default_check.md` and `fusion_rule_review.md` say "keep" when no arm beats the default by 0.02 with a CI above zero.
- **Symptom:** With 10 plantings or a few labelled episodes, a 0.02 gain is often undetectable; "keep" was read as "no difference".
- **Diagnostics:** MDD at 80% power for each run (paired t, Holm's alpha/m), compared with the 0.02 margin.
- **Root cause:** Absence of evidence reported as evidence of absence; no sensitivity calculation.
- **Fix:** `src/evaluation/power.py`; both reports print the MDD and "underpowered" when the margin is below it.
- **Proof:** `tests/test_stats_gaps.py::test_mdd_paired_mean_hand_value_and_simulated_power`, `tests/test_stats_gaps.py::test_default_check_decision_reports_power`
- **Replay:** `power` block of `real_data_default_check.json` and `fusion_rule_review.json` on any run.
- **Recurrence:** P-12

## STAT-011 Labels exist only where the model already looked (R-07)

- **Context:** Gate 4.5 lets reviewed labels tune thresholds and the fusion rule.
- **Symptom:** Every label comes from an alerted case; misses below the cut are never labelled, so recall and tuned rules are biased upward toward the current model.
- **Diagnostics:** Count of labelled entities drawn at random below the queue cut (was always 0).
- **Root cause:** Verification bias: outcome ascertainment depends on the score.
- **Fix:** `src/evaluation/audit_sample.py` (logged simple random sample below the cut); `labels_for_tuning` and the fusion review refuse to tune or switch until 30 audited entities are labelled; audited AP and a Horvitz-Thompson recall at capacity are reported separately.
- **Proof:** `tests/test_event_supervision.py::test_without_a_random_audit_below_the_cut_labels_never_tune`, `tests/test_stats_gaps.py::test_horvitz_thompson_recall_hand_value_and_unbiasedness`
- **Replay:** `random_audit` block in the event-supervision gate; `audited` block in `fusion_rule_review.json`.
- **Recurrence:** P-16

## STAT-012 Calibration and decisions shown only as tables (R-08)

- **Context:** Conformal p-values, alert-rate targets and paired contrasts were reported as numbers only.
- **Symptom:** A month whose realised alert rate drifts from the target, or p-values that are not uniform on OOT, are easy to miss in a table.
- **Diagnostics:** QQ of OOT conformal p-values with a DKW band; realised vs target alert rate per OOT month with Wilson intervals.
- **Root cause:** No visual check of calibration out of sample.
- **Fix:** `src/reporting/decision_visuals.py`; figures linked from the review Markdown files and grouped in the main report.
- **Proof:** `tests/test_stats_gaps.py::test_monthly_alert_rates_hand_values`, `tests/test_stats_gaps.py::test_decision_figures_are_not_filed_as_preprocessing_diagnostics`
- **Replay:** `reports/figures/oot_conformal_qq.png`, `alert_rate_by_month_<detector>.png`.
- **Recurrence:** P-15

## STAT-013 Refit stability only as one aggregate number

- **Context:** The diagnostic suite reports mean and min top-K Jaccard across seeded refits.
- **Symptom:** An analyst cannot tell whether the case in front of them would survive another seed.
- **Diagnostics:** Per-entity share of refits that keep it in the top-K, with a Wilson interval.
- **Root cause:** Unit-level uncertainty summarised away at the population level.
- **Fix:** `src/evaluation/refit_stability.py` writes `reports/refit_stability_by_case.{csv,json}`. Not yet in the sealed agent package or dashboard (handed to the ML-engineering thread; see audit doc section 8).
- **Proof:** `tests/test_stats_gaps.py::test_entity_stability_counts_refits_not_rows`, `tests/test_stats_gaps.py::test_refit_top_k_rows_reproduce_the_reported_jaccard`
- **Replay:** `reports/refit_stability_by_case.csv` on any run with the diagnostic suite.
- **Recurrence:** P-12

