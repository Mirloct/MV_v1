# Statistical methodology audit — 2026-11-30

Scope: the evidence behind PRs #5–#7 (flow fixes, pattern dominance and second
pass, score fusion) on `main` at c22c767. Question asked of every claim: would a
statistician accept it as stated, and if not, what would they require?
Issues with diagnostics and replay steps: [wiki/statistical-audit-issues.md](wiki/statistical-audit-issues.md).
Raw output: `docs/validation/2026-11-30_statistical_audit/`.

## 1. Verdict in one paragraph

Fusion beats the old stacked VAE, and that is now confirmed on 20 fresh seeds.
But the claim that fusion beats the Isolation Forest alone does not hold: on
fresh seeds fusion is no better on recall and is significantly worse on
entity-level PR-AUC. This matches the public-data result of the fusion
thread (ADBench Classical: forest alone beats every fusion rule). Two
parameter-free baselines (ECOD, max robust z) beat every shipped arm on the
synthetic panel. The largest single gain available is not an ensemble rule but
the forest's input transform: the same forest without Yeo-Johnson more than
doubles recall. Contextual and local anomalies are found at chance level by
every arm. One generator bug meant no benchmark ever evaluated collective
anomalies. All of this is synthetic evidence. Section 6 describes how each
default is re-checked on every real-data run.

**Note added on restack:** after this audit Pablo switched the default rule to
`cauchy` (fusion-validation branch, on public-data evidence). The cauchy arm was
not in the 101–120 run; it enters the benchmark through `FUSION_RULES` and is
measured on the reserved seeds 201–220. The forest-vs-fusion conclusion above
applies to the rules measured here.

The per-run rule review (`src/models/fusion_review.py`) is the labelled half of
the re-check in section 6. Its entity-cluster paired bootstrap is the right
resampling unit; Holm should replace Bonferroni there, because Holm controls the
same family-wise error and is never less powerful.

## 2. Method

* **Benchmark.** `tools/score_fusion_benchmark.py`, 2,000 entities × 16 months,
  chronological split (train / 2 val / 3 test / 3 OOT), metrics on the
  entity-deduplicated OOT P95 queue (k = 100 of 2,000 entities).
* **Seeds.** Selection seeds 1–10 (the ones PR #7 chose its default on) were
  rerun with the fixed generator. **Confirmation seeds 101–120** had never been
  used. Seed registry below; a seed block is spent once a decision is read
  from it.
* **Statistics.** `src/evaluation/benchmark_stats.py`. Per-seed paired
  differences, t interval (95%), exact sign test (ties excluded, not counted as
  losses), Wilcoxon signed-rank, Holm across the family of arms compared with
  one reference (Holm 1979). References: `stacked_vae`, `if_only`, `ecod`.
* **Chance and naive baselines.** Random-queue recall = k/N = 0.05 for every
  type. Row prevalence in OOT 2.1%, entity prevalence 6.1%. ECOD (Li et al.,
  TKDE 2022) and max robust z, both fitted on train only with no
  hyper-parameters (`src/evaluation/naive_baselines.py`).
* **Units.** Macro recall (equal weight per anomaly type), pooled recall, and
  PR-AUC at both row and entity level (entity score = max over its OOT rows,
  which is what the queue ranks).

### Seed registry

| Seeds | Used for | Status |
|---|---|---|
| 1–10 | PR #7 choice of the fusion default | spent |
| 101–120 | This audit's confirmation; first sight of the IF-transform result | spent |
| 201–220 | Reserved: confirm any default chosen from 101–120 (IF transform, fusion rule); read once 2026-11-30 for the IF transform (ledger 9.7) | spent |
| 301–310 | Second-pass route benchmark rerun | spent |
| 401–420 | Gap review: panel contrast arms (classic / robust own_z, month residual), kNN, LOF; read once (docs/panel_features.md) | spent |
| 501–520 | Gap review, pre-registered: own-history detector (`own_z_max`, `fusion_if_panel_ownz`) vs `if_panel_robust` on local and all-types recall, Holm (docs/panel_features.md) | spent |
| 901–905 | Gap follow-up (2026-12-07): development of the own-history scale/context and the coverage benchmark; chose `log` + `period` (docs/panel_features.md) | spent |
| 601–620 | Gap follow-up (2026-12-07), pre-registered families F1–F4 of docs/panel_features.md (own history in fusion, scale/context, kNN/LOF on the panel view, peer residual); read once 2026-12-07 | spent |
| 906–908 | Round 2 development (2026-12-07): code checks, lane design and the `h5` arm of F6 (docs/panel_features.md) | spent |
| 701–720 | Round 2, pre-registered F5: reserved own-history lane vs the fusion with own history (docs/panel_features.md), all 20 seeds. Also claimed by the criterion-13 TabPFN-OD PR (#28): 701–705 as ADBench dataset seeds (other data, no overlap) and 711–720 as synthetic-panel seeds (same generator draws as F5). Each family was pre-registered on its own and chose nothing from the other's results, so both readings stand. 706–710 are spent (F5), not fresh. Reserve for the TabPFN-OD rerun: 1101–1110. | spent |
| 801–820 | Round 2, pre-registered F6–F7 with the optional history shapes: robust vs classic own_z (docs/panel_features.md) | spent |
| 909–910 | Ledger 13.5 development (2026-12-07): code check of the `history_depth` arm; no choice made on them (docs/panel_features.md) | spent |
| 1001–1020 | Ledger 13.5, pre-registered F8: `history_depth` missing-history indicator vs `if_panel_ctx` (docs/panel_features.md); read once 2026-12-07 | spent |
| 1101–1110 | Reserved for the full-budget TabPFN-OD rerun (GPU, full context) proposed in docs/tabular_foundation_models.md; replaces 706–710, which F5 read on the panel | fresh |
| 1201–1256, 1301–1395, 1501–1504 | Local triage agent (PR #42), recorded here on 2026-12-27 | spent |
| 1601, 1611–1645 | Retraining analysis (2026-12-23), outside this repository | spent |
| 1701–1708 | 100-variable panel, development: arm selection (docs/panel_100_variables.md) | spent |
| 1711–1730 | 100-variable panel, pre-registered W1–W3 (docs/panel_100_variables.md); read once 2026-12-27 | spent |

## 3. Results on 20 fresh seeds (101–120)

Means over seeds. 95% CIs and Holm-adjusted p-values for every pair are in the JSON.

| Arm | Macro recall | Collective | Contextual | Global | Local | Entity PR-AUC |
|---|---|---|---|---|---|---|
| chance (random queue) | 0.050 | 0.050 | 0.050 | 0.050 | 0.050 | 0.061 |
| stacked_vae (old default) | 0.087 | 0.059 | 0.061 | 0.176 | 0.036 | 0.085 |
| vae_only (raw input) | 0.042 | 0.035 | 0.043 | 0.043 | 0.046 | 0.073 |
| if_only (Yeo-Johnson, shipped) | 0.170 | 0.437 | 0.036 | 0.243 | 0.059 | 0.171 |
| **fusion_std_mean (default when audited)** | 0.152 | 0.146 | 0.050 | 0.366 | 0.039 | 0.136 |
| fusion_std_fisher | 0.154 | 0.214 | 0.035 | 0.334 | 0.049 | 0.145 |
| fusion_std_max | 0.152 | 0.281 | 0.040 | 0.271 | 0.061 | 0.142 |
| robust_z_max (naive) | 0.310 | 0.067 | 0.042 | **1.000** | 0.041 | 0.174 |
| ecod (parameter-free) | 0.231 | 0.851 | 0.064 | 0.176 | 0.050 | 0.234 |
| **if_robust = if_standard** | **0.408** | **0.998** | 0.051 | 0.738 | 0.041 | **0.392** |
| if_quantile | 0.047 | 0.074 | 0.038 | 0.040 | 0.049 | 0.092 |

Key paired contrasts (difference, 95% CI, wins/losses of 20, Holm p):

| Contrast | Macro recall | Entity PR-AUC |
|---|---|---|
| fusion default − stacked_vae | +0.066 [+0.048, +0.083], 19/1, 6e-5 | +0.051 [+0.042, +0.060], 20/0, 3e-5 |
| fusion default − if_only | −0.018 [−0.049, +0.014], 6/14, 0.57 | **−0.035 [−0.060, −0.010], 6/14, 0.03** |
| ecod − if_only | +0.061 [+0.035, +0.086], 15/5, 0.004 | +0.064 [+0.032, +0.095], 18/2, 3e-4 |
| if_robust − if_only | **+0.238 [+0.217, +0.259], 20/0, 3e-5** | **+0.221 [+0.182, +0.261], 20/0, 3e-5** |
| if_robust − ecod | +0.177 [+0.147, +0.207], 20/0, 3e-5 | +0.158 [+0.136, +0.180], 20/0, 3e-5 |

Per-type, 95% CI over seeds: contextual recall is 0.036 [0.022, 0.050] for the
forest, 0.050 [0.036, 0.063] for fusion, 0.064 [0.048, 0.080] for ECOD; local
is 0.04–0.06 for all. **Every arm detects contextual and local anomalies at
the chance level.** That matches R-11 (no within-entity features) and
contextual anomalies need month-aware features. No ensemble rule can fix it.

Selection seeds 1–10 rerun with the fixed generator agree in direction on every
contrast above (same JSON folder).

## 4. Findings

| ID | Finding | Severity | Status |
|---|---|---|---|
| STAT-001 | Default chosen and reported on the same seeds, no CIs, no multiplicity control; "+2 points over the forest" refuted on fresh seeds | High | Fixed (tooling); claim corrected here |
| STAT-002 | Generator bug: collective anomalies only ever in training months | High | Fixed |
| STAT-003 | No chance level or naive baseline; raw VAE at chance; ECOD and robust z beat shipped arms | High | Fixed (tooling) |
| STAT-004 | Drift alarm: fixed 15%, no null, one-sided | Medium | Fixed |
| STAT-005 | Row-level PR-AUC vs entity-level queue; pooled recall with a seed-dependent type mix | Medium | Fixed (tooling) |
| STAT-006 | Yeo-Johnson before the forest hides global and collective anomalies | High | Fixed: per-model `iforest_numeric_view: untransformed`, confirmed on seeds 201–220 (+0.247 all-types recall [+0.228, +0.267], 20/20, Holm p<0.001; ledger 9.7) |
| STAT-007 | Forest calibration reference in-sample | Low | Measured negligible, accepted |
| STAT-008 | Per-type differences under one entity read as findings | Low | Corrected here |
| STAT-009 | Second-pass routes ranked on 3 seeds with the buggy generator | Medium | Rerun below |
| STAT-010 | "Keep" verdicts printed without the run's power, so "no difference found" reads as "no difference" | Medium | Fixed (section 8) |
| STAT-011 | Labels exist only for alerted cases (verification bias, R-07); tuning on them cannot see misses | High | Fixed (section 8): random audit below the cut required |
| STAT-012 | Decisions and calibration shown only as tables; no per-month realised vs target alert rate (R-08) | Low | Fixed (section 8) |
| STAT-014 | MDD printed only when labels exist; nobody can tell how many reviewed cases a 0.02 recall decision needs | Medium | Fixed (section 8, sample-size plan) |
| STAT-015 | R-07 draw logged every run but never handed to analysts; queue precision needs every queue case reviewed | High | Fixed (section 8, R-07 worksheet) |
| STAT-013 | Refit stability reported as one aggregate Jaccard; an analyst cannot tell which case is seed-fragile | Medium | Fixed (section 8): per queued case in a sidecar bound to the sealed package, shown in the dashboard |

## 5. Recommendations, with the trade-off of each

1. **Do not claim fusion beats the forest.** Fusion vs stacking is confirmed;
   fusion vs forest is not, on synthetic or public data. *Recommendation:* make
   the forest (with a linear numeric transform, STAT-006) the primary queue and
   keep fusion as an option, *after* confirming on seeds 201–220 and on the
   public benchmark. *Trade-off:* the VAE stops shaping the default queue; it
   remains available. This changes the deliverable, so it is Pablo's decision.
2. **Per-model numeric transform** (R-06, STAT-006): linear (robust/standard,
   identical for the forest) for the forest, Yeo-Johnson kept for the VAE.
   *Trade-off:* two preprocessing fits and a larger reuse fingerprint.
3. **Report every metric next to chance and a naive baseline**, with CIs and
   Holm (now automatic in the benchmark; rule in AGENTS.md via PR #9).
4. **Within-entity and month-aware features** are the only route to local and
   contextual anomalies (R-11). Fusion rules and transforms do not move them.
5. **Synthetic panel construct validity** (DD-05): every planted type is
   visible on one or two columns, which favours marginal detectors (ECOD,
   robust z). Add a multivariate-only type before ranking multivariate
   detectors on this panel.

## 6. Re-check on every real-data run (standing rule, 2026-11-30)

Pablo's rule: follow the evidence and the state of the art for each default,
then re-check it on each real-data run and recommend a switch, with that run's
numbers, when the data disagree. What this means for the defaults audited here:

| Default | Checked on each real run by | Recommend a switch when |
|---|---|---|
| Drift alarm (`exceedance_alarm`) | Per-detector verdict in `params["oot_exceedance_verdict"]` | `high`/`low` on a detector: recalibrate or retrain before trusting the queue |
| Fusion rule and fusion vs forest alone | With reviewed labels (gate 4.5): paired comparison of the arms' queues on audited cases with `benchmark_stats`. Without labels: semi-synthetic check, i.e. plant known anomalies of each type into a copy of the real validation block (as ADBench does) and measure recall per arm on the real distribution | A different arm wins on that run's data with a CI that excludes zero |
| IF numeric transform | Same semi-synthetic check, plus the share of the forest's queue explained by a single variable (Phase 8d) | The planted-global recall under the chosen transform falls below the alternative's |
| Calibration reference | OOT exceedance of the in-sample vs a train-only forest | The gap exceeds 1 percentage point |

The semi-synthetic real-data check is not built yet: it is the next step and
the place where a recommendation can change with the data's actual structure
and distribution. Until it exists, synthetic and public results are the only
evidence, and they say so.

## 7. Second-pass route rerun (10 fresh seeds, fixed generator)

`python tools/second_pass_route_benchmark.py --seeds 10 --seed-start 301`
(3,000 entities, ruleteo pattern at 6%). Recall of the *other* anomalies,
paired against the first pass; Holm over 11 routes.

| Route | Docs said (3 seeds, old generator) | Now: mean | Paired diff vs A [95% CI], W/L, Holm p |
|---|---|---|---|
| A. first pass | 0.088 | 0.139 | — |
| B. drop the pattern's variables | **0.168, best** | 0.144 | +0.005 [−0.036, +0.046], 6/4, 1.0 |
| C. queue-only, signature rule | — | 0.181 | +0.042 [+0.029, +0.056], 10/0, 0.02 |
| D'. fit and queue, signature rule | 0.119 | 0.174 | +0.035 [+0.017, +0.054], 9/1, 0.05 |
| D''. level (P99) rule | 0.091 | 0.142 | +0.002 [−0.019, +0.024], 6/4, 1.0 |
| E. diversified queue | 0.128 | 0.167 | +0.028 [+0.003, +0.053], 8/2, 0.26 |
| F. B + D' | 0.153 | 0.143 | +0.004 [−0.046, +0.054], 5/5, 1.0 |

**The ranking changed.** Dropping the variables (B), documented as the best
route, gives no measurable gain once collective anomalies reach OOT: they live
on `monthly_transactions_amount`, one of the dropped variables, and their
recall falls from 0.30 to 0.13 while global recall rises. That is exactly the
trade-off `docs/second_pass.md` warned about, now quantified. Excluding
pattern rows with the signature rule (C/D') is the only realistic route that
is confirmed. The diversified queue helps on 8 of 10 seeds but does not
survive Holm. `docs/second_pass.md` should be updated to this table (sent to
its owner); the code needs no change, because the spec already makes the
choice explicit and logged.

## 8. Gap-analysis fixes (stats-owned, 2026-11-30)

No default changed. Each item below adds evidence to a run; the defaults change
only after a real-data run confirms them (standing rule, section 6).

**Power (STAT-010).** `src/evaluation/power.py` prints the minimum detectable
difference (MDD) at 80% power for the run's n, using Holm's first step
(alpha/m), in `real_data_default_check.md` and `fusion_rule_review.md`.
Paired designs use the paired-t formula
MDD = (t_{1-alpha/2m, n-1} + t_{0.8, n-1}) * sd_diff / sqrt(n), with the
largest SD of paired differences across arms (conservative). Binary outcomes
use the two-proportion normal approximation. When the 0.02 practical margin is
below the MDD the verdict says **underpowered**: a "keep" then means "this run
cannot see a 0.02 difference", not "the arms are equal". This is a sensitivity
calculation, not post-hoc "observed power" (which is a function of the p-value
and adds nothing; Hoenig & Heisey 2001). *Trade-off:* the SD is estimated on the
same run, so the MDD is itself noisy at small n; the report gives n beside it.

**Random audit below the cut (STAT-011, R-07).** Reviewed labels come only from
cases the queue already showed, so recall and any rule tuned on them are biased
toward what the model already finds (verification bias; Begg & Greenes 1983).
`src/evaluation/audit_sample.py` draws a simple random sample of entities
strictly below the queue cut, with a logged seed, population size and inclusion
probability (`artifacts/audit_samples.jsonl`). `labels_for_tuning` and the
fusion-rule review now refuse to let labels tune or recommend a switch until at
least 30 audited below-cut entities are labelled (`labels_unaudited` evidence).
The review reports AP on audited rows separately and a Horvitz-Thompson
estimate of positives below the cut, which gives recall at capacity with a
Wilson interval. *Trade-off:* analysts must review about 50 extra low-score
cases per period, and with a low base rate most will be negative; the 30-entity
floor is a pragmatic minimum, not a power calculation, and is configurable
(`EventSupervisionConfig.min_audited_entities`).

**Decision visuals (STAT-012, R-08).** Static PNGs in `reports/figures/`,
linked from the review Markdown files and grouped under "Visuales de decisión"
in the main report: recall at queue capacity with a bootstrap percentile band
over plantings; a forest plot of paired contrasts with Holm p and the 0.02
margin; a QQ plot of OOT conformal p-values against Uniform(0,1) with a DKW
95% band (p-values above the diagonal mean OOT looks more normal than the
reference); realised vs target alert rate per OOT month with Wilson intervals.
*Trade-off:* figures are images, so values must still be read from the JSON for
any downstream check; the bootstrap band ignores between-run variance of the
plantings' generator.

**Per-case refit stability (STAT-013).** `src/evaluation/refit_stability.py`
turns the suite's seeded refits into, per detector and entity, the share of
refits that keep the entity in the top-K, with a Wilson interval, and a flag
(`stable` at >= 80% of refits). Written as `reports/refit_stability_by_case.{csv,json}`.
With the default 3 refits the share can only be 0, 1/3, 2/3 or 1, so `stable`
means "in every refit's top-K" and the interval is wide (2/3 -> 0.21-0.94); more
refits narrow it at the cost of runtime. *Trade-off, stated:* the agent package
is sealed with SHA-256 hashes before the diagnostic suite runs, so the flag is
not yet inside `cases.json` or the dashboard. Adding it there needs either the
refits moved before the package or a second sealed artifact, which is an
architecture change; it is handed to the ML-engineering thread rather than
made by re-hashing a sealed package. The flag measures seed sensitivity only,
not sensitivity to the training window or features.

**Sample size for the 0.02 margin (STAT-014, gap 22).** The MDD answers "what
can this run see?"; the planner needs the inverse, "how many reviewed cases do we
need?", and needs it *before* labels exist. `fusion_rule_review.md` now always
has a section "Potencia y tamaño de muestra (planificación)" built by
`power.sample_size_plan`: positives needed to detect a 0.02 recall-at-capacity
difference at 80% power, with Holm's first step over the m = 5 challengers
(alpha/m = 0.01). Two designs are printed. Independent arms (two-proportion
normal approximation, recall 0.5 when unknown, the largest variance) give an
upper bound: **14,599 positives**. Paired arms, which is the real design because
every arm ranks the same positives, use McNemar's test (Connor 1987, Biometrics
43): n = (z_a sqrt(psi) + z_b sqrt(psi - delta^2))^2 / delta^2, where psi is the
share of positives queued by exactly one arm. At psi = 0.05 / 0.10 / 0.20 that is
**1,457 / 2,917 / 5,837 positives**; with labels the observed psi (largest over
challengers, conservative) is added. Reviewed cases needed = positives /
prevalence among reviewed cases, printed when labels give the prevalence.
*Reading:* the 0.02 margin is a multi-thousand-positive question. With tens of
episodes, the fusion-rule recheck can only catch large differences, which is why
"keep" is labelled "not enough evidence". *Trade-off, stated:* the normal
approximations need tens of discordant pairs (true at these n); psi is unknown
before labels, so the grid is an assumption, not an estimate; recall is counted
per positive row while the episodes are the independent units, so with several
rows per episode the effective n is smaller than the row count. Checked by
simulation: at the computed n (psi 0.10, one test) McNemar's z test reaches
80% power (`tests/test_stats_gaps.py`).
**R-07 worksheet: 50 queue + 50 below the cut per run (STAT-015, gap 11).** A
logged draw that no analyst sees does not remove verification bias. Every run
now writes `audit_worksheet.csv` beside `error_taxonomy.md`
(`src/evaluation/audit_worksheet.py`): a simple random sample of 50 entities from
the shipped queue (the whole queue when smaller) and the run's 50-entity R-07
draw below the cut, in one seeded random order, with no score, rank or stratum,
so a "below the cut" case cannot be tagged negative by expectation (review bias;
STARD 2015 item 15 blinds the reference standard for the same reason). Strata and
inclusion probabilities go to `audit_worksheet_key.csv`. The sheet is already a
labels file (`entity_id, codmes, target`): filled and copied to
`data/reviewed_labels/`, it feeds gate 4.5, and its below-cut rows carry the
draw's logged month, so they count toward the 30-entity R-07 floor. A blank
`target` is unknown, and so is every entity not on the sheet (unlisted is not
negative). `summarise_worksheet` gives queue precision, Horvitz-Thompson
positives below the cut and recall at capacity, from tagged cases only, with
completion per stratum. *Trade-offs, stated:* 100 reviews per run; untagged cases
are assumed missing at random, which fails if analysts skip the hard ones, so
completion is printed beside the estimate; the queue sample estimates precision
with a Wilson half-width of about +-0.14 at 50 cases, enough to see a bad queue,
not to compare two good ones (see STAT-014 for that scale); no `status` column,
because with one the loader keeps only `confirmed` rows and a tag typed without
its status would vanish silently. The sheet lists entity ids, so it stays out of
the evidence packet.
**Per-case stability in the queue and the dashboard (STAT-013 follow-up, gap 18).**
The per-case CSV above uses the suite's top-K rows (K = the largest alert budget,
about 25 rows), which is not the queue an analyst works: the shipped queue is
each detector's P95 of entity maxima, ties included. The suite now also returns
each refit's raw OOT scores, and `refit_stability.queue_inclusion_by_case`
applies the shipped rule to every refit (entity max, `review_policy.review_ids`
at 95): for each queued case and each detector that queued it, the share of
refits whose own P95 queue still holds it, with a Wilson interval. "Estable"
means every measured detector that queued the case kept it in >= 80% of refits
(with 3 refits: all 3). It is written as `agent_triage/<run_id>_case_stability.json`
beside the sealed package, never inside it, carrying the SHA-256 of the
package's `manifest.json`; `build_triaged_dashboard` loads it only when that
hash matches, and shows a column "Estabilidad" (IF k/n, VAE k/n) and a line in
the case profile. With no sidecar or a mismatched one the cell says "No medida"
with the reason: never blank, never a guess. This resolves the architecture
question without moving the refits before the package or re-hashing it.
*Trade-offs, stated:* fusion-only cases read "No medida", because the fused score
is not refit (refitting it needs each refit's validation reference scores,
which the suite does not produce); 3 refits give a coarse 0, 1/3, 2/3, 1 scale
with wide intervals (1/3 -> 0.06-0.79); the sidecar is not inside the sealed
package, so the agent does not see stability, only the analyst does, by design
(the agent's evidence stays immutable); stability measures seed sensitivity only.

