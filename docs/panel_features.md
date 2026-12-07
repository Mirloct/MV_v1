# Within-entity panel features: configuration, robust `own_z`, contextual residual

Gap review of 2026-11-30 (items R-10, R-11, contextual anomalies, local-density
references). Code: `src/preprocessing/pipeline.py::PanelFeatureEngineer`.
Benchmark: `tools/score_fusion_benchmark.py`. Statistics:
`src/evaluation/benchmark_stats.py` (paired t interval, exact sign test,
Wilcoxon, Holm across each family of arms).

## What changed

| Item | Before | Now |
|---|---|---|
| R-11 Columns | Hard-coded synthetic names (`_DEFAULT_PANEL_FEATURE_COLS`); a real panel silently got no panel features | `features.panel_columns` in `configs/pipeline.yaml`. Empty means the built-in list |
| R-10 `own_z` | Mean/std of prior periods. Defined from 2 prior values (the std of two numbers is mostly noise). Returns **0** when the prior std is 0, so a spike after a flat history was invisible | `own_z_method: robust` (default): `(x − median) / max(1.4826·MAD, floor)` over strictly-prior periods, only from `own_z_min_history` (3) prior values. The floor is `scale_floor_fraction` (0.01) × the column's robust scale on the **fit window**. `classic` is kept for A/B |
| Contextual | Only month sin/cos | `contextual_residual: period \| peer` adds `{col}_ctx_z`: robust deviation from the same month's cross-section, or from the entity's peer cell (`peer_group_column`) in that month. Cells with fewer than 20 rows fall back (peer → month → neutral 0). Off by default |

Everything stays **off by default**: `features.panel_features: false`, because
on real data these variables come from an upstream flow. Turning them on is a
per-panel decision; see "Re-check on the real data" below.

Leakage: `own_z` uses only strictly-prior periods. `ctx_z` uses the same
period's cross-section, which is known when that period is scored. The only
estimated statistic, the scale floor, is fitted on `fit_window_mask` rows.

## Measured: seeds 401–420 (registered, read once)

`python tools/score_fusion_benchmark.py --seeds 20 --seed-start 401`. JSON:
`docs/validation/2026-11-30_gap_review/score_fusion_benchmark_seeds401-420.json`.
2,000 entities × 16 months, OOT P95 entity queue (k = 100). Chance recall
0.05. Panel arms use the forest's shipped numeric view (robust scaling equals
the untransformed view up to a per-column affine map, to which the forest is
invariant), so their reference is `if_robust`.

| Arm | All-types recall | Contextual | Local | Global | Entity PR-AUC |
|---|---|---|---|---|---|
| `if_robust` (forest, no panel features) | 0.413 | 0.032 | 0.055 | 0.740 | 0.380 |
| `if_panel_classic` | 0.440 | 0.064 | 0.050 | 0.796 | 0.424 |
| `if_panel_robust` | 0.443 | 0.071 | 0.052 | 0.800 | 0.428 |
| `if_panel_robust_ctx` | **0.451** | **0.080** | 0.054 | **0.816** | **0.433** |
| `knn` (k = 5, PyOD default) | 0.190 | 0.040 | 0.046 | 0.495 | 0.167 |
| `lof` (k = 20) | 0.088 | 0.070 | **0.076** | 0.052 | 0.094 |
| `ecod` | 0.245 | 0.060 | 0.041 | 0.202 | 0.243 |

Paired differences, all-types recall [95% CI], wins/ties/losses, Holm p:

* vs `if_robust`: panel classic +0.028 [+0.011, +0.044] 15/3/2 p=0.002;
  panel robust +0.031 [+0.014, +0.048] 16/2/2 p=0.001; panel robust + month
  residual +0.038 [+0.023, +0.053] 18/0/2 p=0.0003. Entity PR-AUC +0.044 to
  +0.053, 19–20 of 20 seeds.
* Robust vs classic `own_z`: +0.003 [−0.003, +0.009], p=0.21. **Not
  significant on this panel.** Month residual vs classic: +0.011 [−0.001,
  +0.022], p=0.12; on contextual recall +0.016 [+0.000, +0.032], p=0.15.
* kNN and LOF lose to the forest on every metric (20/20 seeds, Holm p<0.001).
  LOF has the best local recall of any arm (0.076) but loses everything else.

**What this says.**

1. Panel contrast features help the forest, and the gain is significant.
2. The robust `own_z` is a **correctness fix**, not a measured accuracy gain
   on the synthetic panel. Its value is in the cases the tests pin down: a
   spike after a flat history (classic gives 0), and no z from 2 prior points.
   The synthetic generator does not plant those cases, so this benchmark could
   not show them. That is a limit of the benchmark, stated rather than hidden.
3. The month residual is the best arm on every headline metric, but its edge
   over the classic features is not significant after Holm on 20 seeds. It
   stays an option, off by default.
4. **Local anomalies stay at chance (≈0.05) for every forest arm.** This is
   not a missing feature. On an unregistered development seed (999),
   `account_balance_own_z` alone ranks the planted local anomalies at AUC 0.93,
   but the forest receives it among ~70 columns and dilutes it. The
   pre-registered follow-up below confirms that a dedicated own-history
   detector fixes this.

## Pre-registered follow-up: seeds 501–520

Hypothesis, fixed before the run: an own-history detector (`own_z_max` =
largest robust |own_z| of the row) and its Cauchy fusion with the panel forest
(`fusion_if_panel_ownz`, both calibrated on validation) raise local recall over
`if_panel_robust`, without losing all-types recall. Holm across the family vs
`if_panel_robust`.

**Result on seeds 501–520: confirmed.** JSON:
`docs/validation/2026-11-30_gap_review/score_fusion_benchmark_seeds501-520.json`.

| Arm | All-types recall | Local | Contextual | Global | Collective | Entity PR-AUC |
|---|---|---|---|---|---|---|
| `if_panel_robust` (reference) | 0.458 | 0.061 | 0.065 | 0.808 | 0.998 | 0.433 |
| `if_panel_robust_ctx` | 0.469 | 0.061 | 0.073 | 0.838 | 0.999 | 0.441 |
| `own_z_max` | **0.570** | **0.313** | **0.139** | **1.000** | 0.943 | **0.610** |
| `fusion_if_panel_ownz` (Cauchy) | 0.531 | 0.185 | 0.101 | 0.942 | 0.988 | 0.545 |

Paired vs `if_panel_robust`, [95% CI], W/T/L, Holm p:

* Local recall: `own_z_max` +0.252 [+0.189, +0.315], 19/1/0, p=0.003;
  fusion +0.124 [+0.072, +0.176], 16/4/0, p<0.001.
* All-types recall: `own_z_max` +0.112 [+0.082, +0.142], 18/0/2, p<0.001;
  fusion +0.073 [+0.053, +0.094], 19/1/0, p<0.001.
* Entity PR-AUC: +0.177 and +0.112, 20/0/0 each, p<0.001.

**Reading.** The local blind spot was dilution, not a missing feature: the
same `own_z` columns the forest already had, scored on their own, take local
recall from chance to 0.31. The only cost is collective recall (0.998 →
0.943), which the fusion mostly keeps (0.988).

**Caveat, and why this is not a new default yet.** Every synthetic anomaly
type is visible on one or two columns, which favours marginal detectors such
as `own_z_max` (DD-05 in `docs/wiki/recurrence-log.md`). Real anomalies may
be multivariate. The next step is to ship the own-history detector as an
optional third score in the fusion, off by default, and turn it on only if
the planted-anomaly check on the real panel agrees.

## Own-history detector as an optional fused score (ledger 11.10)

`src/models/own_history.py::OwnHistoryDetector`. Per configured column
(`features.panel_columns`, else the built-in list if present, else every
numeric non-key column): the causal robust z of the row against the entity's
strictly-prior periods (the R-10 rule: median and 1.4826·MAD, ≥ 3 prior
values, scale floor fitted on train rows). Row score = largest |z|.

| Option | Values | Default | Why |
|---|---|---|---|
| `fusion.own_history` | true / false | **false** | Project rule: no default switch before the real-data run |
| `fusion.own_history_scale` | `log` / `raw` | `log` | `sign(x)·log1p(\|x\|)`: a balance falling to a third scores like one tripling. Raw scale only sees upward moves |
| `fusion.own_history_context` | `period` / `none` | `period` | Subtracts the period median first, so a shock every entity shares (December) is not an own-history anomaly |

When on, it is the third member of the shipped Cauchy fusion: calibrated on
validation rows like the other two, it can drive rows (their explanation names
the columns and their z), and the per-run rule review and pattern-dominance
null fuse the same three members. Every run's planted-anomaly re-check scores
`own_history` alone and adds decision `fusion_own_history`:
`fusion_<rule>_if_vae` vs `fusion_<rule>_own_history`, whatever the run ships.

Development seeds 901–905 (registered as spent): log scale lifts local
entity AUC 0.73 → 0.94 and lowers contextual 0.71 → 0.65. Validation months
are November–December on the synthetic panel, so the validation reference of
any own-history score contains the December spike; the period context removes
it. The scale and context were chosen on these seeds and are re-tested below.

## Pre-registered: seeds 601–620

Written and committed before seeds 601–620 were generated. Tool:
`python tools/anomaly_coverage_benchmark.py --seed-start 601 --seeds 20`.
Paired over seeds, 95% t interval, Wilcoxon p, Holm over the arms × metrics of
each family. A hypothesis is supported only with the predicted sign, a CI that
excludes zero and Holm p < 0.05.

New metrics, because the P95 queue (k = 100 of 2,000 entities) is smaller
than the ~150 planted anomalous entities and ~100 of them are global or
collective: per type, against clean entities only, entity ROC-AUC (`auc_<type>`)
and recall at a 5% false-positive rate (`tpr5_<type>`). The P95 recall stays
in the table; it measures queue competition as well as detection.

| Family | Reference | Arm(s) | Metric(s) | Predicted |
|---|---|---|---|---|
| F1 own history in fusion | `fusion_shipped` (IF + VAE, Cauchy) | `fusion_shipped_own_history` | P95 recall: macro over types (primary), local, contextual | higher |
| F2 scale and context | `own_raw` (raw, no context = PR #18 `own_z_max`) | `own_history` (log, period) | `auc_local`; `auc_contextual` | higher; lower |
| F3 local density on the panel view | `if_panel_ctx` | `knn_panel`, `lof_panel` | `auc_macro`, `auc_local` | lower |
| F4 peer vs month residual | `if_panel_ctx` | `if_panel_peer` (segment) | `auc_contextual` | no difference (segment does not drive withdrawals in the generator) |

Descriptive, no test: each arm's contextual AUC against the information
ceiling `contextual_ceiling()` (Bayes-optimal oracle on the generator's own
constants: entity AUC ≈ 0.86, recall at 5% FPR ≈ 0.55, about 1 in 9 contextual
values below the entity's usual level), and the top-k false-positive taxonomy
(history depth, driver column, segment, size tercile; FP share vs clean share).

### Result on seeds 601–620

JSON: `docs/validation/2026-12-07_coverage/anomaly_coverage_benchmark_seeds601-620.json`.
2,000 entities × 16 months; OOT = 3 months, P95 entity queue k = 100; chance
recall 0.05. Mean anomalous entities per seed in OOT ≈ 33 contextual, 31 local,
35 global, 80 collective. Validation months are November–December on every seed.

| Arm | P95 macro recall | P95 local | P95 contextual | AUC local | AUC contextual | TPR@5% local | TPR@5% contextual | AUC macro |
|---|---|---|---|---|---|---|---|---|
| `fusion_shipped` (IF + VAE) | 0.309 | 0.037 | 0.046 | 0.552 | 0.540 | 0.049 | 0.067 | 0.738 |
| `fusion_shipped_own_history` | **0.411** | 0.045 | 0.047 | 0.773 | 0.584 | 0.125 | 0.086 | 0.819 |
| `if_robust` | 0.382 | 0.041 | 0.045 | 0.586 | 0.566 | 0.077 | 0.077 | 0.761 |
| `vae` | 0.101 | 0.035 | 0.055 | 0.514 | 0.515 | 0.037 | 0.056 | 0.591 |
| `if_panel_ctx` | 0.421 | 0.046 | 0.063 | 0.607 | 0.634 | 0.082 | 0.132 | 0.788 |
| `if_panel_peer` | 0.420 | 0.042 | 0.063 | 0.607 | 0.634 | 0.082 | 0.133 | 0.788 |
| `knn_panel` | 0.365 | 0.041 | 0.079 | 0.522 | **0.641** | 0.061 | 0.119 | 0.761 |
| `lof_panel` | 0.154 | 0.039 | 0.070 | 0.519 | 0.568 | 0.051 | 0.089 | 0.582 |
| `own_raw` (PR #18 `own_z_max`) | **0.532** | 0.235 | **0.109** | 0.713 | **0.688** | 0.369 | **0.238** | 0.834 |
| `own_history` (log, period) | 0.509 | **0.350** | 0.064 | **0.933** | 0.629 | **0.622** | 0.153 | **0.876** |
| Information ceiling (oracle) | | | | | **0.856** | | **0.554** | |

Pre-registered families (paired over 20 seeds, 95% CI, W/T/L, Holm within family):

* **F1, own history in the fusion: primary supported.** P95 macro recall
  +0.102 [+0.080, +0.123], 19/1/0, Holm p = 0.0004. The gain comes from the
  global type (0.43 → 0.79): the shipped IF + VAE fusion loses globals to the
  VAE's noise and the own-history member restores them. Secondary P95 local
  (+0.008 [−0.000, +0.017], p = 0.25) and contextual (+0.002, p = 0.80):
  **not supported.** Capacity-free, the fusion does see more local anomalies
  (AUC 0.55 → 0.77, TPR@5% 0.05 → 0.13) but far fewer than `own_history` alone
  (0.93, 0.62): the calibrated Cauchy combination dilutes it, and in the P95
  queue the globals and collectives come first.
* **F2, log scale + period context vs raw: both directions supported.** Local
  AUC +0.221 [+0.199, +0.242], 20/0/0, p < 0.001. Contextual AUC −0.059
  [−0.077, −0.041], 1/0/19, p < 0.001. The two types want different scales:
  local anomalies move either way (log is symmetric), contextual ones are
  upward spikes (raw scale magnifies them).
* **F3, kNN and LOF on the panel view: supported, they lose.** vs
  `if_panel_ctx`, macro AUC kNN −0.027, LOF −0.206; local AUC kNN −0.086, LOF
  −0.088; every Holm p < 0.001, 18–20 of 20 seeds. Giving them the
  within-entity contrasts does not rescue them on this panel.
* **F4, peer (segment) vs month residual: no difference, as predicted**
  (contextual AUC −0.000 [−0.001, +0.001], p = 0.96). The generator does not tie
  withdrawals to segment, so this says nothing about real peer groups.

**Where the gap stands.**

1. **Local is closed for detection, not for the shipped queue.** `own_history`
   finds local anomalies at AUC 0.93 and 62% recall at a 5% false-positive rate.
   Inside the shared P95 queue of the fusion they stay near chance, because the
   queue is smaller than the planted population and the fusion dilutes the
   member that sees them. A separate own-history queue, or capacity reserved
   per detector, would show them; both are queue-policy changes for the user,
   not made here.
2. **Contextual is not closed.** The best arm (`own_raw`, AUC 0.69, 24% at 5%
   FPR) reaches 80% of the information ceiling's AUC (0.86) and 43% of its
   recall (0.55). The ceiling itself is low because the generator draws the
   December-sized value independently of the entity's level (1 in 9 lands
   below it). The remaining gap is dilution across columns: the same raw
   own-history z on `withdrawal_amount` alone reaches AUC ≈ 0.78 on the dev
   seeds.
3. **No default changes.** `fusion.own_history` stays off until the planted
   check on the real panel (decision `fusion_own_history`) agrees.
4. Synthetic benchmarks establish mechanism, not operational detection rates.

### False-positive taxonomy (gap 17), seeds 601–620

Top-k false positives = clean entities in the P95 queue (53 of 100 per seed
for the shipped fusion). Each is sliced by the column of its largest
own-history move (`driver`, "none" if every |z| < 3), its segment and its
balance-size tercile. Share among false positives vs share among all clean
entities, lift = ratio, 95% CI of the paired difference over seeds. Only
slices whose CI excludes zero are listed.

| Arm | Over-represented among false positives (lift, CI of share difference) |
|---|---|
| `fusion_shipped` | driver `monthly_transactions_amount` 2.47 [+0.060, +0.132]; `avg_transaction_amount` 1.88 [+0.028, +0.080]; segments `private_banking` 1.61 and `corporate` 1.40; size `large` 1.23 |
| `fusion_shipped_own_history` | driver `monthly_transactions_amount` 2.68; `avg_transaction_amount` 1.98; segments `private_banking` 1.46, `corporate` 1.33; size `large` 1.19 |
| `own_history` | every driver column 1.4–3.1 (by construction it queues entities with a large own move); segment and size neutral (lift 0.92–1.12) |
| `if_robust` | driver `monthly_transactions_amount` 3.18, `avg_transaction_amount` 2.66; size `small` 1.77 [+0.210, +0.306] |

Reading:

* The two transaction columns that carry the collective type, and the ratio
  derived from them, are where clean entities most often look anomalous: a
  volatile monthly amount is the commonest false alarm for every arm.
* The shipped fusion over-flags the two rarest segments (`private_banking`,
  `corporate`), and `if_robust` does not: the bias comes from the VAE, whose
  reconstruction error is larger on rare categories. Adding `own_history`
  barely changes it.
* The forest's false positives are small-balance entities (lift 1.77); the
  fusion's are large ones.
* History depth is not informative on this panel: every OOT entity has ≥ 6
  prior periods. On a real panel with new entities it is.

On real data, the per-run taxonomy of PR #18 (`src/evaluation/error_taxonomy.py`,
queue vs the R-07 random audit below the cut) is the version to read; this
table is its synthetic counterpart with known labels.

## Pre-registered round 2: seeds 701–720 (F5) and 801–820 (F6, F7)

Written and committed before either seed block was generated. Development
seeds 906–908 (registered as spent) were used only to make the code run and to
choose the lane design and the extra `h5` arm, as stated below.

**F5, reserved lane for the own-history detector** (default generator,
`python tools/anomaly_coverage_benchmark.py --seed-start 701 --seeds 20`).
F1 showed the Cauchy fusion dilutes `own_history` in the P95 queue (local
0.045 vs `own_history` alone 0.350). A lane reserves q = 10% or 25% of the
k queue slots: the fusion fills k − q, then the q best `own_history` entities
the fusion did not already take. On dev seed 908, a lane that took
`own_history`'s top entities regardless added nothing (they are globals the
fusion already holds), so the lane takes only entities not already queued.

| Arms | Reference | Metric | Predicted |
|---|---|---|---|
| `lane10_own_history`, `lane25_own_history` | `fusion_shipped_own_history` | P95 local recall (primary) | higher |
| same | same | P95 macro recall over types | higher |
| same | same | P95 contextual recall | no prediction (two-sided; reported as the cost or gain) |

**F6, robust vs classic `own_z` (R-10)** and **F7, the same inside the
forest**, on the generator with the optional history shapes (`--shapes`:
flat-history spikes, early jumps at the 3rd–4th observed month, clean late
entrants; `src/data/synthetic.py`), `--seed-start 801 --seeds 20 --no-vae`.
`fpr5_short` = share of clean entities with ≤ 3 prior periods that score
above the clean entities' 95% quantile (0.05 = no bias against short
histories). On dev seeds 906–907, robust `own_z` with 3 prior values still
over-flagged short histories (0.18 vs 0.05), so `own_z_feat_robust_h5`
(minimum 5 prior values) is added as a second F6 arm.

| Family | Arm(s) | Reference | Metric | Predicted |
|---|---|---|---|---|
| F6 | `own_z_feat_robust`, `own_z_feat_robust_h5` | `own_z_feat_classic` | `auc_flat_spike` | higher |
| F6 | same | same | `auc_early_jump` | **lower** (robust abstains at 2 prior values, by design) |
| F6 | same | same | `fpr5_short` | lower |
| F7 | `if_panel_ctx` (robust own_z) | `if_panel_classic` | `auc_flat_spike`, `fpr5_short` | no difference (the forest dilutes own_z, as in F1) |

Amendment before any F6/F7 result was read (2026-12-07): a generator test
showed the early jump was applied to that month's own value, so the move
against the prior months was sometimes small. It now moves to 4–6× (or ¼–⅙)
the median of the prior months. The first F6/F7 run was stopped unread and
restarted on the same seeds with the corrected generator.

Holm within each family (F5: 6 tests, F6: 6, F7: 2). A prediction is supported
only with the predicted sign, a 95% CI excluding zero and Holm p < 0.05.

### Results (read once, 2026-12-07)

JSON: `docs/validation/2026-12-07_round2/anomaly_coverage_benchmark_seeds701-720.json`
and `anomaly_coverage_benchmark_shapes_seeds801-820.json`. Paired over 20
seeds, [95% CI], W/T/L, Holm within family.

**F5, reserved own-history lane: supported (local, macro).** P95 recall:

| Arm | Macro | Local | Contextual | Global | Collective |
|---|---|---|---|---|---|
| `fusion_shipped` (IF + VAE) | 0.343 | 0.039 | 0.027 | 0.508 | 0.984 |
| `fusion_shipped_own_history` (reference) | 0.461 | 0.051 | 0.038 | 0.947 | 0.952 |
| `lane10_own_history` | 0.477 | 0.096 | 0.045 | 0.981 | 0.915 |
| `lane25_own_history` | **0.495** | **0.169** | **0.054** | 0.994 | 0.875 |
| `own_history` alone (descriptive, not tested) | 0.540 | 0.367 | 0.080 | 1.000 | 0.774 |

* Local: lane10 +0.045 [+0.023, +0.067], 14/6/0, p=0.004; lane25 +0.118
  [+0.081, +0.154], 18/2/0, p=0.001.
* Macro: lane10 +0.016 [+0.007, +0.025], p=0.004; lane25 +0.034 [+0.018,
  +0.051], p=0.001.
* Contextual (two-sided): lane10 +0.007, p=0.19; lane25 +0.016 [+0.002,
  +0.029], p=0.04.
* **Cost:** collective recall falls from 0.952 to 0.915 (lane10) and 0.875
  (lane25). Those slots go from the fusion's lowest picks, which on this panel
  are collective-group members, to own-history picks.

**F6, robust vs classic `own_z`: all three predictions supported.** With the
optional history shapes planted:

| Arm | AUC flat spike | AUC early jump | Short-history false alarms (`fpr5_short`, 0.05 = none) |
|---|---|---|---|
| `own_z_feat_classic` (reference) | 0.616 | **0.959** | 0.437 |
| `own_z_feat_robust` (shipped R-10) | 0.989 | 0.744 | 0.190 |
| `own_z_feat_robust_h5` (≥ 5 prior values) | **0.992** | 0.106 | **0.000** |

* Flat spike: robust +0.373 [+0.346, +0.400], 20/0/0, p<0.001 (h5 +0.376).
* Early jump: robust −0.215 [−0.241, −0.189], 0/0/20, p<0.001 (h5 −0.854).
  Lower, as predicted: robust abstains at 2 prior values, by design.
* Short-history false alarms: robust −0.247 [−0.288, −0.207], p<0.001 (h5
  −0.437).
* So the R-10 fix does what it claims, and the benchmark can now see it
  (FUS-017 closed). The minimum history is a real trade-off with no free
  setting. 3 prior values still over-flags short histories at about four times
  the nominal rate (0.19 vs 0.05); 5 removes that and goes blind to jumps in
  an entity's first months. The default stays 3 until the real panel shows
  how many entities have short histories.

**F7, the same inside the forest: no difference, as predicted.** Flat spike
−0.001 [−0.013, +0.011], p=0.91; short-history false alarms −0.001, p=1. The
forest dilutes `own_z` either way (as in F1).

**New finding, not pre-registered (FUS-018).** Every forest with panel
features ranks early jumps *below* clean entities (AUC 0.21) and almost never
flags a short history (`fpr5_short` 0.001–0.002). Rows with little history
get the neutral fill (lag = 0, ratio = 1, own_z = 0), so the forest reads
"unknown" as "perfectly normal". The forest without panel features does not
have this (early-jump AUC 0.59). On a real panel with new entities, the
forest-only queue would hide anomalies in an entity's first months. That is
one more reason the own-history member and its lane exist. A missing-history
indicator column is the obvious fix, to be tested before any change.

**What this means for the queue (user decision, nothing switched).** A
reserved own-history lane is the strongest measured lever for local anomalies
in the shared queue (local 0.05 → 0.17 at 25%), at a measured cost on
collective anomalies. Both are queue-policy options for the real-data run,
not defaults (AGENTS.md rule 9).

## Reserved own-history lane as a pipeline option (ledger 13.4)

`fusion.own_history_lane_share` (CLI `--own-history-lane-share`, 0 to 0.5,
default 0 = off) reserves that share of the P95 entity queue for the
own-history detector, exactly as F5 tested it: the fused score fills k − q
places, then the q = round(share × k) best own-history entities the fusion did
not queue (and on which the detector did not abstain) fill the rest. It needs
`fusion.own_history: true`. Only the OOT fused score changes: each picked
entity's strongest own-history row gets a score between the last place the
fusion earned and the best entity left out. The reserved places therefore come
last in the queue, and the export's P95 cut holds exactly that queue. Every other row keeps its
fused surprisal, so bands, drivers and explanations still read the fusion.
`src/models/fusion.py::own_history_lane` is the single implementation, and the
benchmark's `lane_scores` now calls it. On dev seed 908 it queues the same
100 entities as F5's implementation at both shares.

Every run's planted re-check (Phase 7d) adds the decision `own_history_lane`.
It compares the fused queue with own history, with and without the lane (at
the configured share, or 0.25 when the lane is off). On the real panel it
says keep, switch or inconclusive, with its numbers.

Limits: the pattern-dominance null and the fusion-rule review test the fusion
itself, not the queue policy, so they read the fused score without the lane.
The lane trades collective recall for local recall (F5: 0.952 → 0.875 at 0.25).
Whether that trade is worth it is the user's call on the real data.

## Pre-registered: missing-history indicator, seeds 1001–1020 (F8, ledger 13.5)

Written and committed before seeds 1001–1020 were generated. Block 1001–1020
is used by no other experiment. Block 701–720 is also claimed by an open
foundation-model PR; see the seed registry. Development seeds 909–910
(registered as spent) were used only to make the code run. They showed no
clear effect (2 seeds, nothing tested), which the predictions below take into
account.

**Hypothesis (FUS-018).** Rows with little history carry the neutral fill in
every lag, diff, ratio and `own_z` column, which is the densest point of those
columns. The forest therefore reads "no history yet" as "no change".
`features.history_depth: true` adds one column, `history_depth`: the entity's
strictly-prior periods, capped at the deepest history any panel feature needs
(largest lag horizon or `own_z_min_history`). The cap stops it from being a
tenure clock that always lies outside the training range in OOT. This is the
missing-indicator method (MIM). One column can stand in for the indicators of
every panel feature because, on a contiguous panel, depth decides which of
them hold the fill.

**Design.** `python tools/anomaly_coverage_benchmark.py --seed-start 1001
--seeds 20 --no-vae --shapes`. The arm `if_panel_ctx_depth` is `if_panel_ctx`
plus `history_depth`. Everything else is identical.

| Arm | Reference | Metric | Predicted |
|---|---|---|---|
| `if_panel_ctx_depth` | `if_panel_ctx` | `auc_early_jump` | higher |
| same | same | `fpr5_short_gap` = abs(`fpr5_short` − 0.05) | lower (short histories flagged at about the nominal 5%) |
| same | same | `auc_macro` (four base types) | no loss: lower bound of the 95% CI above −0.01 |

Holm over the 3 tests. A prediction is supported only with the predicted sign,
a 95% CI excluding zero and Holm p < 0.05. The third is a non-inferiority
reading: its CI lower bound must be above −0.01. Competing expectation, stated
before the run: a single column among about 90 is rarely chosen by a random
split (the dilution seen in F1 and F7), so the effect may be small. If F8 is
not supported, the indicator stays off and FUS-018 stays covered by the
own-history member and its lane.

Sources: Van Ness, Bosschieter, Halpin-Gregorio & Udell (2023), *The Missing
Indicator Method: From Low to High Dimensions*, KDD. Josse, Prost, Scornet &
Varoquaux (2019), *On the consistency of supervised learning with missing
values*, arXiv:1902.06931. Both are about supervised learners. Whether the
argument carries over to an isolation forest is what F8 tests.

### F8 result (read once, 2026-12-07)

Seeds 1001–1020, `docs/validation/2026-12-07_round3/anomaly_coverage_benchmark_shapes_seeds1001-1020.json`.
Mean over seeds; paired difference vs `if_panel_ctx` with its 95% CI and Holm p (m = 3).

| Metric | `if_panel_ctx` | `if_panel_ctx_depth` | Difference [95% CI] | Holm p | Prediction |
|---|---|---|---|---|---|
| `auc_early_jump` | 0.184 | 0.195 | +0.011 [−0.003, +0.024] | 0.69 | higher: **not supported** |
| `fpr5_short_gap` | 0.047 | 0.047 | 0.000 [0, 0] (20 ties) | 1 | lower: **not supported** |
| `auc_macro` | 0.801 | 0.802 | 0.000 [−0.004, +0.004] | 1 | no loss: supported (lower bound −0.004 > −0.01) |

**F8, missing-history indicator: not supported.** With `history_depth` the
forest still ranks early jumps far below clean entities (0.20, where 0.5 is
chance). It still flags a clean short-history entity 0.3% of the time against
a nominal 5%. The column costs nothing, but it fixes nothing either. The
competing expectation held: one column among about 90 is rarely split on, so the
forest cannot use it. `features.history_depth` stays off and FUS-018 stays
open. Measured on the same seeds, the own-history detector catches early jumps
at AUC 0.77 (short-history false alarms 0.23). The forest without panel
features reaches 0.59 (0.045). So the working mitigation is still the
own-history member and its reserved lane, not a forest feature.

A by-product, not pre-registered for this block: F6 replicated on these fresh
seeds. Robust vs classic `own_z` gives flat-spike AUC +0.37, early-jump AUC
−0.22 and `fpr5_short` −0.27, all with 20/20 seeds in the same direction and
Holm p ≈ 1e-5.

What a fix would have to do (not tested here): give short-history rows a
model that only sees what is defined for them. One way is to score them with a
forest fitted on the same depth stratum, which is the sense in which the
own-history detector abstains below 3 prior values.

## Re-check on the real data

Per AGENTS.md rule 9 ("default, then re-check on the real data"): before
turning panel features on for a real panel, run the planted-anomaly default
check (`artifacts/real_data_default_check.json`) with `features.panel_features`
on and off, and keep the setting that wins on that panel. The synthetic
numbers above are a prior, not a verdict.

## Observation

With panel features on and a short fit window (8 months), `lag6`/`diff6` hold
real history on only a quarter of the fit rows. Under `robust` scaling their
IQR is 0, so sklearn leaves them in raw units (the run warns: values up to
4.5e8). The forest is invariant to that; the VAE's Yeo-Johnson matrix is not
the forest's input. Logged, not changed.

## References

Breunig, Kriegel, Ng & Sander (2000), LOF, SIGMOD. Ramaswamy, Rastogi & Shim
(2000), kNN distance outliers, SIGMOD. Rousseeuw & Croux (1993), MAD and its
1.4826 consistency constant, JASA. Song, Wu, Jermaine & Ranka (2007),
conditional (contextual) anomaly detection, IEEE TKDE. Han et al. (2022),
ADBench, NeurIPS. Holm (1979). Horvitz & Thompson (1952), JASA (audit
estimator in `src/evaluation/error_taxonomy.py`).
