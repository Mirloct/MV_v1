# Score fusion of Isolation Forest and VAE (default since 2026-11-30)

**Status:** default. `--score-fusion` (auto: on whenever stacking is off),
`--fusion-rule {mean,max,fisher,cauchy}` (default `cauchy` since the real-data review; `mean` before), `--vae-standardize-input`
(default on). `--stack-iforest-into-vae` restores the old arrangement and turns
fusion off; the two are mutually exclusive and the pipeline refuses both at
once with a `ValueError`.

Code: `src/models/fusion.py`, wiring in `main.py` (`_check_ensemble_mode`,
`_standardise_vae_input`, `_fusion_entry`, `_explain_oot_rows`). Benchmark:
`tools/score_fusion_benchmark.py`; raw results:
`docs/validation/2026-11-30_score_fusion/score_fusion_benchmark.json`.

## What changed and why

Until now the forest's score was appended as an extra column to the VAE's
input (`src/models/stacking.py`) and only the VAE shipped a queue. The repo's
own appendix (`docs/leakage_free_pipeline.md`, 2026-08-16) already showed that
this did not carry the forest's ranking into the VAE (16/50 overlap, the same
as with no stacking) and lowered the VAE's PR-AUC by 12%. The modelling review
(`docs/modeling_review_2026-11-30.md`, R-01) recommended score-level fusion
instead; this change implements it.

### The confound found while measuring

`build_stacked_matrix` fits a `StandardScaler` (on train rows) to **every**
column of the VAE input, not only to the appended forest score. The parallel
VAE trained on the unscaled matrix. So "stacked vs parallel" compared two
things at once: the extra column, and standardised vs raw input.

The benchmark separates them with a `vae_std_only` arm (VAE on the
standardised matrix, no forest column):

| Arm | Recall, all anomaly types, at OOT P95 | OOT PR-AUC |
|---|---|---|
| VAE, raw input (`vae_only`) | 0.049 | 0.024 |
| VAE, standardised input (`vae_std_only`) | 0.116 | 0.032 |
| Stacked VAE (`stacked_vae`) | 0.107 | 0.033 |

All of stacking's apparent benefit over the raw parallel VAE comes from the
standardisation; the forest column adds nothing measurable (0.107 vs 0.116,
5/10 seeds either way). Hence `--vae-standardize-input` is a separate,
default-on switch, and fusion uses the standardised VAE.

## How fusion works

1. **Calibrate each detector on validation rows.** Each model's score is mapped
   to its empirical CDF over the validation block (the same rows the POT
   threshold is calibrated on; never test or OOT). Mid-rank:
   `p = (n_below + 0.5·n_ties + 0.5) / (n + 1)`, so `p` is strictly inside
   (0, 1) and ties do not jump.
2. **Tails beyond the reference.** Scores above the validation maximum get
   `1 − exp(−(s − max)/scale)/(n + 1)` (mirror form below the minimum), where
   `scale` is the spread of the top/bottom reference scores. Without this,
   every OOT score above the validation maximum would tie at the same value and
   the extreme end of the queue (the part analysts see first) would be ordered
   arbitrarily.
3. **Combine on the log tail scale.** Everything is computed on the surprisal
   `z = −ln(1 − p)` (a 1% tail is 4.6, 0.1% is 6.9), never on `p` itself:
   above the validation maximum `1 − p` underflows to 0 in float64 once a
   score is ~37 tail scales out, so with `p` the most extreme rows tied at
   1.0 (measured: all four test outliers tied with a bimodal reference). The
   fused score is on the same log scale, but only `cauchy` keeps its tail
   meaning (see "Is the fused scale calibrated?" below). For the other rules
   it orders rows, and the alert threshold, calibrated on validation, gives it
   meaning.
   * `mean` (default until the real-data review): `−ln(mean(1 − p))`, same order as the average of the
     calibrated probabilities. Rewards rows both detectors find unusual; a row
     is ranked by its *weaker* detector, so one model alone cannot lift it.
   * `max`: `max(z)`, same order as the larger probability. Lets either
     detector alone put a row on top.
   * `fisher`: `Σ z = Σ −ln(1 − p)`. Behaves like `max` at the extreme tail and
     like `mean` elsewhere.
   * `cauchy` (default): Cauchy combination test (Liu & Xie 2020) on the tail p-values
     `q = 1 − p`: `T = mean(cot(π q))`, fused `q = ½ − arctan(T)/π`. Like
     `fisher` it lets one extreme detector dominate, but its tail stays
     calibrated however correlated the detectors are. Computed in log space
     beyond z = 30, so it never overflows or ties.
4. **Downstream is unchanged.** The fused score goes through the same POT
   threshold on validation, the same entity-deduplicated OOT P95 queue
   (`oot_p95_fusion.xlsx`), Phase 8d pattern dominance, agent triage evidence
   and the second pass. Each queued row is explained by the detector that
   drove it (`FusedScorer.driver()`: the model with the higher calibrated
   probability), using that model's own explainer (SHAP for the forest,
   reconstruction error by feature for the VAE).

The calibrator refuses fewer than 50 finite reference scores, a single model,
non-finite scores and uncalibrated models, with a `FusionError` that names the
cause. The run log reports the split of rows by driving model
(e.g. `rows driven by {'vae': 0.553, 'iforest': 0.447}`), so a fusion that has
quietly become one detector is visible.

## Is the fused scale calibrated?

Each detector's surprisal is calibrated on validation by construction (it is a
conformal p-value; Bates et al. 2023). The fused score is a different statistic,
and earlier versions of this page and the report said "4.6 = 1% tail" for it.
That claim is false for three of the rules. Measured on 400,000 null rows with
uniform tail p-values at a given correlation between the two detectors
(`tests/test_score_fusion.py`):

| Rule | Share above 4.6, ρ = 0 | ρ = 0.5 | ρ = 0.9 | Reading |
|---|---|---|---|---|
| mean | 0.02% | 0.21% | 0.72% | conservative; depends on ρ |
| max | 2.0% | 1.9% | 1.4% | about 2× too many |
| fisher | 5.6% | 8.0% | 9.6% | assumes independent detectors, which IF and VAE are not |
| **cauchy** | **1.02%** | **1.07%** | **1.05%** | calibrated at any ρ (ρ = 0.99: 1.01%) |

Nothing downstream relied on the absolute value: the POT threshold and the
P95 cutoff are both computed from the fused scores of the validation rows.
The wording is fixed in the report and the docstrings. If a fused score has
to be read as a tail probability (for example "flag below 1 in 1,000"), use
`--fusion-rule cauchy`.

## Contracts (inputs, outputs, types)

| Item | Type / shape | Produced by | Consumed by | Invariant |
|---|---|---|---|---|
| `models["iforest"]`, `models["vae"]` | 5-tuple `(detector, scores: float[n_rows], params, X, feature_names)` | Phases 6–7 | `_fusion_entry`, Phases 8–10 | scores finite, one per panel row |
| `val_mask`, `oot_mask` | `bool[n_rows]`, disjoint | Phase 3 split | calibration / drift alarm | calibration never sees test or OOT |
| `ScoreCalibrator` | per model: sorted validation scores, tail scales | `fuse_detectors` | `transform_surprisal` | ≥ 50 finite reference scores, ≥ 2 models |
| `FusedScorer.surprisals` | `dict[str, float[n_rows]]`, finite, ≥ 0 | `fuse_detectors` | `driver()`, explanations, drift alarm | strictly increasing in each raw score |
| fused score | `float[n_rows]`, surprisal units | `fuse_surprisals` | POT threshold, P95 queue, Excel SCORE, pattern dominance, agent package | ties only where inputs tie |
| `models["fusion"]` | same 5-tuple; `X = X_if`, `detector = FusedScorer` | `_fusion_entry` | Phases 8, 8b, 8d, 9, 9a | excluded from Phase 10 and sensitivity (`_detector_models`) |
| agent package | `model_scores` keys ⊆ {iforest, vae, fusion}; manifest `vae_input` ∈ {stacked, standalone} | Phase 9a | triage import, analyst dashboard | union of the three P95 queues; unknown keys refused |

Drop-in check: every consumer of a `models[name]` tuple was walked
(`grep models\[` in `main.py`). Consumers that need a real detector (Phase 10
interpretability, sensitivity, IF-VAE diagnostic suite, agent explanation
tables) take only `iforest`/`vae`; the rest are name-agnostic. Before this
review two consumers were not: the agent package (fixed: fusion P95 is now in
the candidate union) and the dashboard tabs (fixed: "Solo fusión").

## Data flow

```mermaid
flowchart LR
  X[Panel rows] --> S[Chronological split<br/>train / val / test / OOT]
  S --> IF[Isolation Forest<br/>fit train+val]
  S --> STD[StandardScaler<br/>fit train only] --> VAE[VAE<br/>fit train, early-stop val]
  IF -- scores --> CAL
  VAE -- scores --> CAL[ScoreCalibrator<br/>ECDF on val rows]
  CAL -- surprisal z per model --> FUSE[fuse_surprisals<br/>mean / max / fisher]
  CAL -- z on OOT --> DRIFT[Drift alarm<br/>share above val P95]
  FUSE -- fused score --> THR[POT threshold<br/>on val]
  FUSE --> Q[Entity-dedup OOT P95<br/>oot_p95_fusion.xlsx]
  CAL -- argmax z --> DRV[driver per row] --> EXP[Explanation from<br/>driving detector]
  EXP --> Q
  Q --> DOM[Phase 8d pattern dominance]
  IF & VAE & FUSE --> PKG[Agent package<br/>union of 3 P95 queues]
  PKG --> DASH[Analyst dashboard<br/>Solo IF / Solo VAE / Intersección / Solo fusión]
```

## Ensemble-mode state machine

```mermaid
stateDiagram-v2
  [*] --> Resolve: PipelineConfig
  Resolve --> Refused: stacking and fusion both true
  Resolve --> Stacked: stack_iforest_into_vae
  Resolve --> Parallel: score_fusion false
  Resolve --> Fusion: default (score_fusion None or true)
  Fusion --> Calibrated: >= 50 finite val scores per model
  Fusion --> Failed: FusionError (empty val, non-finite, < 2 models)
  Calibrated --> Fused
  Fused --> DriftAlarm: a detector puts > 15% of OOT above its val P95
  Fused --> Shipped: otherwise
  DriftAlarm --> Shipped: queue ships with WARNING in the log
  Stacked --> Shipped: VAE queue only
  Parallel --> Shipped: one queue per detector
  Refused --> [*]
  Failed --> [*]
  Shipped --> [*]
```

`Failed` is blocking on purpose: in fusion mode the fused queue *is* the
deliverable, so continuing without it would be a silent change of product.

## Measured (10 seeds × 2,000 entities, synthetic panel)

Paired against the stacked VAE on the same seed. "Keeps IF queue" is the share
of the forest-alone P95 queue that the arm's queue also contains.

| Arm | Recall all types | Global | Local | Contextual | OOT PR-AUC | Gain vs stacked (wins) | Keeps IF queue |
|---|---|---|---|---|---|---|---|
| stacked_vae (old default) | 0.107 | 0.214 | 0.060 | 0.053 | 0.033 | — | 0.18 |
| if_only | 0.131 | 0.274 | 0.067 | 0.049 | 0.054 | +0.024 (7/10) | 1.00 |
| vae_only (raw input) | 0.049 | 0.053 | 0.067 | 0.030 | 0.024 | −0.058 (1/10) | 0.31 |
| vae_std_only | 0.116 | 0.233 | 0.069 | 0.057 | 0.032 | +0.009 (5/10) | 0.17 |
| fusion mean, raw VAE | 0.093 | 0.164 | 0.074 | 0.045 | 0.035 | −0.014 (4/10) | 0.59 |
| **fusion mean, std VAE (new default)** | **0.152** | **0.356** | 0.077 | 0.033 | **0.055** | **+0.045 (8/10)** | 0.45 |
| fusion fisher, std VAE | 0.149 | 0.344 | 0.069 | 0.046 | 0.055 | +0.042 (7/10) | 0.57 |
| fusion max, std VAE | 0.132 | 0.283 | 0.053 | 0.068 | 0.044 | +0.025 (6/10) | 0.62 |
| round robin (IF / std VAE queues) | 0.129 | 0.270 | 0.057 | 0.068 | n/a | +0.022 (6/10) | 0.57 |

Reproduce: `python tools/score_fusion_benchmark.py --seeds 10 --n-individuals 2000 --out <dir>`.

**Confirmatory run (statistical audit, `docs/statistical_audit_2026-11-30.md`).**
The table above chose the default from about 11 arms on the same 10 seeds it
reports, with no intervals. The audit reran the panel benchmark on 20 fresh
seeds (101–120), with paired intervals and Holm correction across arms:

* Fusion (mean, standardised VAE) **does beat the stacked VAE**: +0.066 macro
  recall [+0.048, +0.083], 19 of 20 seeds. That claim holds.
* Fusion **does not beat the forest alone**: recall −0.018 [−0.049, +0.014],
  and entity-level PR-AUC is worse, −0.035 [−0.060, −0.010] (Holm p = 0.03).
  This agrees with the public-data result below.
* Contextual and local recall are **at chance for every arm**, so the
  per-type differences in those columns are noise.

## Measured on real public data (ADBench Classical, 11 datasets × 3 seeds)

The synthetic panel plants its own anomaly types, so this section checks
fusion on labelled data nobody designed for it. `tools/public_dataset_benchmark.py`
runs the repo's own `IsolationForestDetector` and `VAEDetector` (default
hyperparameters) on 11 ADBench "Classical" datasets: credit-card fraud (the
Kaggle/ULB set, subsampled to 40k rows), mammography, Pima, annthyroid,
satimage-2, shuttle, thyroid, vowels, Wilt, breastw and cardio. The protocol is
an unsupervised, contaminated, stratified 60/20/20 split, with calibration on
validation and metrics on test only. Raw results:
`docs/validation/2026-11-30_score_fusion/public_dataset_benchmark.json`.

| Arm | PR-AUC | ROC-AUC | P@n | Recall top 5% | Avg rank (PR-AUC) |
|---|---|---|---|---|---|
| **Isolation Forest alone** | **0.494** | **0.847** | **0.488** | **0.413** | **1.61** |
| VAE alone | 0.277 | 0.741 | 0.287 | 0.236 | 5.64 |
| fusion `mean` (current default) | 0.349 | 0.807 | 0.341 | 0.313 | 4.24 |
| fusion `max` | 0.416 | 0.832 | 0.417 | 0.369 | 2.91 |
| fusion `fisher` | 0.389 | 0.823 | 0.384 | 0.351 | 3.36 |
| fusion `cauchy` | 0.410 | 0.821 | 0.407 | 0.367 | 3.24 |

Paired over 33 dataset × seed pairs (Wilcoxon signed-rank, Holm-adjusted over 8
comparisons per metric):

* **Every fusion rule loses to the forest alone** on all four metrics (PR-AUC:
  4 wins and 29 losses for each rule, Holm p ≤ 2e-5). **Every fusion rule beats
  the VAE alone** (PR-AUC 30–32 wins of 33, Holm p < 1e-4).
* **`mean` is the worst fusion rule here.** It needs both detectors to agree, so
  a weak detector pulls every row down. `cauchy` beats `mean` on PR-AUC (22
  wins, 11 losses, p = 3e-4), P@n (p = 0.001) and recall in the top 5%
  (p = 6e-4). The ROC-AUC difference is not significant (p = 0.09).
* **Why:** on these datasets the default VAE is much weaker than the forest
  (shuttle 0.09 vs 0.98 PR-AUC, satimage-2 0.30 vs 0.88). Fusion averages a
  strong signal with a weak one. Where the two are close (Pima, vowels,
  breastw, fraud), fusion is within 0.02 of the forest and sometimes above it
  (vowels).

**What this does and does not show.** These are static tables, not person-month
panels. They have no contextual or temporal anomalies, and the VAE ran with
default settings instead of the Optuna-tuned ones `main.py` uses. So this does
not overturn the panel benchmark. It does show that the fusion gain depends on
both detectors being competent, and that `mean` is the most fragile rule when
one is not. The panel benchmark's "fusion beats the forest by ~2 points" is
therefore specific to that data generator. Before relying on fusion on a new
panel, compare it with the forest alone on reviewed cases (gate 4.5).

## Default rule and the per-run recheck

**Decision (2026-11-30, Pablo):** the default rule is `cauchy`. The evidence:

| Evidence | `mean` | `cauchy` | Verdict |
|---|---|---|---|
| Public data, PR-AUC (33 pairs) | 0.349 | 0.410 | cauchy, 22–11, p = 3e-4 |
| Public data, recall in top 5% | 0.313 | 0.367 | cauchy, 17–3, p = 6e-4 |
| Synthetic panel, recall at P95 (10 seeds) | 0.152 | 0.134 | mean, 7–3, p = 0.29 (not significant) |
| Synthetic panel, OOT PR-AUC | 0.055 | 0.047 | mean, 7–3, p = 0.08 (not significant) |
| Fused tail calibrated under correlation | no (0.02–0.7%) | yes (1.0–1.1%) | cauchy |

The synthetic rerun reused the seeds the earlier arms were selected on, so it is
exploratory, not confirmatory. The statistical audit (separate PR) runs fresh
seeds. The benchmarks disagree, which is the reason for the recheck below: a
fixed default cannot be right for every dataset.

**Per-run recheck (`src/models/fusion_review.py`).** Every fusion run writes
`fusion_rule_review.json` and `fusion_rule_review.md` and logs one line with
the recommendation. It never changes the rule on its own. A person decides
with the evidence in front of them.

1. **Label-free, every run:** IF–VAE rank agreement on OOT; the share of
   validation rows above 4.6 for each rule (about 1% means the scale is
   calibrated on this data); each detector's OOT share above its own
   validation P95 (drift); and how much of each detector's P95 queue every
   rule keeps. These describe the data. They do not choose a rule, because
   detectors agreeing is not detectors being right.
2. **With reviewed labels that gate 4.5 authorises:** every rule and each
   single detector is scored on the labelled test + OOT rows. These rows are
   out of sample for both the detectors and the calibration. The primary
   metric is AP, with recall at 5% capacity alongside. A change is recommended
   only when (a) there are at least 20 independent positive episodes, and (b)
   the best alternative's paired AP gain over the configured rule has a
   Holm-adjusted entity-cluster bootstrap p-value below 0.05 and an interval
   above zero (1,000 resamples of whole entities, because panel rows are not
   independent). Each arm is also compared with a random queue of the same
   capacity (AP = prevalence).
3. **Possible outcomes:** `keep` (the reason is given), `switch_rule` to a
   named rule, `disable_fusion` when one detector alone beats the fused queue
   on this data, or `no_signal` when no arm beats a random queue. In that case
   changing the rule cannot help, and the features, the labels or the
   detectors need review. Any outcome other than `keep` is logged as a WARNING
   with the AP of both arms and the interval.

When real data arrives, read `fusion_rule_review.md` from the first run that
has authorised labels. If it says `switch_rule` or `disable_fusion`, rerun
with the recommended `--fusion-rule` or `--no-score-fusion`, and record the
decision in the ledger.

## Trade-offs and limits (read before relying on this)

* **Drift makes "driver" attributions wrong, so it is alarmed.** Simulated:
  shifting the VAE's OOT scores up by 8 (gamma reference) puts 98% of the fused
  P95 under "driver = VAE" while the fused order follows the forest
  (correlation 0.98), because the saturated VAE no longer discriminates.
  Phase 7b now logs, per detector, the share of OOT rows above its own
  validation P95 (expected ~5%) and raises a WARNING above 15% naming the
  detector. Up to a +4 shift the queue stayed mixed (VAE drove 51–61%).

* **The forest alone is not beaten.** The original 10-seed table showed a +2
  point recall gain for fusion over `if_only`. The confirmatory fresh-seed run
  does not reproduce it (−0.018 [−0.049, +0.014], with PR-AUC significantly
  worse; `docs/statistical_audit_2026-11-30.md`), and on 11 public datasets the
  forest alone wins on every metric. Fusion's case rests on keeping the VAE's
  signal for anomaly kinds the forest misses, which neither benchmark shows
  yet. That is why every run re-checks the rule (and fusion itself) on its
  own labelled data, and why `--no-score-fusion` keeps both single-model
  queues available.
* **On the panel, `mean` and `fisher` are statistically tied** (0.152 vs
  0.149, PR-AUC equal), and `cauchy` is not significantly different (0.134,
  p = 0.29). On public data, `cauchy` beats `mean`. The default is `cauchy`;
  see "Default rule and the per-run recheck".
* **Contextual and local recall are at chance for every arm** (statistical
  audit). The earlier "contextual gets slightly worse with `mean`" was noise
  and is withdrawn.
* **Local (own-history) anomalies stay near-invisible** for every arm
  (0.05–0.08). Fusion does not address R-11; within-entity features do.
* **The forest's validation scores are in-sample; the VAE's are not.** The
  forest refits on train + validation before saving (Phase 5 of
  `docs/leakage_free_pipeline.md`); the VAE trains on train only and uses the
  validation months for early stopping. In-sample scores look slightly more
  normal than unseen ones, so the forest's reference distribution is shifted
  low and its OOT probabilities come out slightly high: if anything, fusion
  leans a little toward the forest. R-08 measured the same effect on the POT
  threshold as negligible next to temporal drift. The per-run "rows driven by"
  log line is the check: on the 1,500-entity end-to-end run it was
  VAE 55% / forest 45%. No test or OOT row is ever used for calibration.
* **Standardising one-hot columns gives rare categories large values** (a
  0/1 column with 1% prevalence becomes about ±10 after scaling). This is
  exactly what makes the standardised VAE more sensitive to rare categories;
  it is also a way for rare-but-legitimate categories to crowd the queue.
  Phase 8d pattern dominance reports it if it happens; the second pass can
  exclude the variable with a written reason.
* **`--reuse-trained` refuses models trained before this change.** The reuse
  fingerprint now includes `vae_standardize_input`, because a VAE trained on
  raw input must not be scored on standardised input. Retrain once.
* **Only the fused queue ships an Excel.** The run log says so for each
  detector, naming `oot_p95_fusion.xlsx`. Pattern dominance still reports each
  detector's own queue as well as the fused one.
* **Evidence is synthetic.** The benchmark uses the repo's synthetic panel and
  its injected anomaly types. It answers "is fusion at least as good as
  stacking under controlled conditions", not "how well does it find fraud".
  The label-based gate 4.5 (Phase 8c) is the place to confirm on reviewed
  cases.

## Review log (2026-11-30, after the PR was opened)

Four red-team rounds on this change found and fixed:

1. **Hand-off gap.** About 27% of the fused P95 (19–22 of 75 individuals over
   3 seeds) was in neither detector's own P95, so it never reached the agent
   package, and an agent selecting such a case failed validation. Fixed in
   `agent_export`, `analyst_selection`, `triaged_dashboard`, `analyst_dashboard`.
2. **Float saturation** of `p` at the top of the queue (above). Fixed by the
   surprisal representation; regression test.
3. **Drift blind spot** (above). Fixed by the alarm; simulation test.
4. **Presentation.** The dashboard labelled the VAE "IF+VAE" even when it was
   not stacked; the report showed the fused model as a bare `fusion`. Fixed.

5. **Live UI walk (Playwright).** Fusion runs explain only the fused queue, so
   the dashboard showed no top-5 for any case; the fused percentile that put a
   fusion-only case in the queue was not on screen; the priority read `high`.
   Fixed: fused column, card and top-5, Spanish labels, "Cola" column; the walk
   is now a test. Clicks per task: open a profile 1, set a status 1 (from the
   row, no profile needed), export 1, switch queue 1.

Every step, its definition of done and its falsifiable proof:
[score_fusion_review_ledger.md](score_fusion_review_ledger.md). Issues with
diagnostics and replay steps: [wiki/score-fusion-issues.md](wiki/score-fusion-issues.md).

Also found while doing this, not caused by fusion: 15 browser tests hardcoded
a Windows path to Playwright (now `PLAYWRIGHT_MODULE` or `playwright`), and an
event-label path failed under pandas 3 when every label row was pending.

Connection pooling, outbox and optimistic locking were re-checked against this
change: fusion adds no database, queue or shared mutable record, so none
applies (see `docs/state_machine_inventory.md`, "Patrones considerados").

## Literature

* Aggarwal, C. C. & Sathe, S. (2017). *Outlier Ensembles: An Introduction.*
  Springer. Score normalisation before combination; average vs maximum
  combination and their bias-variance trade-off.
* Kriegel, H.-P., Kröger, P., Schubert, E. & Zimek, A. (2011). Interpreting and
  unifying outlier scores. *SDM*. Converting heterogeneous outlier scores to
  comparable probabilities before combining them.
* Zimek, A., Campello, R. J. G. B. & Sander, J. (2014). Ensembles for
  unsupervised outlier detection: challenges and research questions.
  *SIGKDD Explorations* 15(1). Diversity of members and the need for
  normalisation; rank-based combination.
* Fisher, R. A. (1932). *Statistical Methods for Research Workers*, 4th ed.
  Combination of independent probabilities (`−2 Σ log p`), used here on the
  upper tail.
* Liu, Y. & Xie, J. (2020). Cauchy combination test: a powerful test with
  analytic p-value calculation under arbitrary dependency structures. *JASA*
  115(529), 393–402. The `cauchy` rule. Its tail is calibrated when the
  combined p-values are dependent, which IF and VAE always are.
* Wilson, D. J. (2019). The harmonic mean p-value for combining dependent
  tests. *PNAS* 116(4), 1195–1200. Alternative with the same goal. Not
  added: it needs a multilevel correction for exact calibration with
  few tests (here k = 2), and Cauchy is closed-form.
* Vovk, V. & Wang, R. (2020). Combining p-values via averaging. *Biometrika*
  107(4), 791–808. The arithmetic mean of p-values is valid only after a
  factor of 2. It explains why `mean` is conservative in the table above.
* Bates, S., Candès, E., Lei, L., Romano, Y. & Sesia, M. (2023). Testing for
  outliers with conformal p-values. *Annals of Statistics* 51(1), 149–178.
  The per-detector calibration is a conformal p-value. It is valid when the
  validation rows are exchangeable with the scored rows. The forest's
  in-sample validation scores break this slightly (see Trade-offs).
* Zhao, Y., Nasrullah, Z. & Li, Z. (2019). PyOD: a Python toolbox for scalable
  outlier detection. *JMLR* 20(96). Standard combination baselines (average,
  maximisation, AOM, MOA). `mean` and `max` here are the first two, after
  calibration instead of z-scoring.
* Han, S., Hu, X., Huang, H., Jiang, M. & Zhao, Y. (2022). ADBench: anomaly
  detection benchmark. *NeurIPS Datasets and Benchmarks*. No unsupervised
  detector dominates across datasets, and Isolation Forest is a strong
  baseline. Its "Classical" datasets are used in
  `tools/public_dataset_benchmark.py`.
* Demšar, J. (2006). Statistical comparisons of classifiers over multiple data
  sets. *JMLR* 7, 1–30. Average ranks and paired Wilcoxon signed-rank tests
  across datasets. This is the protocol of the public-data benchmark.
