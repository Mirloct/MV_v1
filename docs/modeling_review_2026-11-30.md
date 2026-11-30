# Modelling review — 2026-11-30

Scope: the modelling pipeline of `main.py` at `9b5274f` (after PR #4), its docs,
its 58-commit history and PRs #1–#4. Method: read the code path end to end,
check every documented claim against the code, re-run the test suite, run the
pipeline end to end, and run targeted experiments where a claim could be
measured. Each decision is judged against what a domain expert would accept,
with the evidence named. Findings that were measured say so; the rest are
marked as reasoned.

Companion documents: `docs/second_pass.md` (pattern dominance and second pass),
`docs/decisiones_de_modelado.md`, `docs/leakage_free_pipeline.md`.

**Status legend.** ✅ sound · ⚠️ sound with a stated limit · ❌ change recommended ·
🔧 fixed in this PR.

## 1. Workflow

```mermaid
flowchart TD
  P1[Phase 1 env, logging, run lock] --> P2[Phase 2 load or generate panel]
  P2 --> Z[Exact-zero row filter]
  Z --> SP[Second-pass exclusions, only with a validated spec]
  SP --> A3b[Phase 3b assumption gates]
  A3b --> S3a[Phase 3a chronological split train, val, test, OOT]
  S3a --> P4[Phase 4 preprocessing: engineer on full panel, estimate on train]
  P4 --> L3[Phase 3 ground truth join, diagnostics only by default]
  L3 --> V5[Phase 5 split re-verification]
  V5 --> L5b[Phase 5b reviewed labels, gate 4.5 for tuning]
  L5b --> IF6[Phase 6 Isolation Forest: Sobol tuning, 1-SE vs default, refit train+val]
  IF6 --> C6c[Phase 6c P95 checkpoint export, blocking]
  C6c --> ST6b[Phase 6b stacking: train-only IF score appended to VAE input]
  ST6b --> V7[Phase 7 VAE: TPE tuning on beta=1 ELBO, collapse guard, refit train only]
  V7 --> E8[Phase 8 metrics on test block]
  E8 --> T8b[Phase 8b threshold POT on validation]
  T8b --> X9[Phase 9 OOT P95 Excel, entity-deduplicated]
  X9 --> D8d[Phase 8d pattern dominance, new]
  D8d --> L8c[Phase 8c reviewed labels, challengers]
  L8c --> A9a[Phase 9a P95 agent package] --> B9b[Phase 9b pending dashboard]
  B9b --> I10[Phase 10 interpretability SHAP, VAE contributions]
  I10 --> S9c[Phase 9c IF-VAE diagnostic suite, 9d sensitivity]
  S9c --> R11[Phase 11 report, 12 flow visualisation]
```

## 2. Decision map

| # | Decision (where) | Current choice | Expert view and evidence | Verdict |
|---|---|---|---|---|
| D1 | Split (`splits.py`) | Chronological train/val/test/OOT, no shuffling, OOT strictly after test | Matches temporal validation practice for fraud (Dal Pozzolo et al. 2018) and sklearn's leakage guidance | ✅ |
| D2 | Preprocessing fit scope (`pipeline.py`) | Feature engineering on full panel (causal), estimators on train only | Correct "split by stage, not by call". Regression tests had been deleted (c54c4d4) | ✅ 🔧 tests restored (`tests/test_leakage_guarantees.py`) |
| D3 | Numeric transform | Yeo-Johnson shared by both models | Compromise documented: robust is better for IF (PR-AUC 0.272 vs 0.117), breaks VAE. Per-model matrices would remove the compromise | ⚠️ R-06 |
| D4 | Missing values | Zero imputation, no missing indicator (explicit owner decision) | Experts reject zero fill without an indicator when 0 is a real value (MNAR in the synthetic data by design). Decision is the owner's; the cost is stated in the docs | ⚠️ owner decision, cost stated |
| D5 | Categoricals for IF | One-hot columns withheld from the forest | Reasonable for axis-parallel splits, but makes "contextual" anomalies invisible to IF | ⚠️ |
| D6 | Panel features | Off by default (built upstream on real data); column list hard-coded to synthetic names | Local (own-history) anomalies need within-entity contrasts: recall@P95 of `local` was 2–7% in this review's runs | ❌ R-11 |
| D7 | IF search space | ψ absolute 1 024–32 768, max_features 0.5–1, 300 trees, Sobol + anchors | Sound; n_estimators fixed avoids the documented objective drift. Liu et al. 2008 default ψ=256 kept as reference | ✅ |
| D8 | IF label-free objective | `tail_separation` (p95−p50)/IQR | Rewards separation, not correctness; internal measures are near-random for model selection (Ma, Zhao & Akoglu 2023). The 1-SE + "must beat the default" rule is the right defence | ⚠️ R-04 |
| D9 | VAE objective | β=1 negative ELBO on validation months | Consistent yardstick across β; but ELBO measures density fit, not anomaly ranking quality (Nalisnick et al. 2019 on likelihood vs OOD) | ⚠️ R-04 |
| D10 | VAE training | KL ramp 3, patience 3, ≤15 epochs; docs said 10/10 and tuned epochs | Docs were wrong | 🔧 docs corrected |
| D11 | Posterior-collapse guard | Active units (Burda et al. 2016) gate trials and the final model | Strong practice | ✅ |
| D12 | Refit scope | IF on train+val; VAE on train only | Asymmetric; measured effect on threshold negligible (R-08) | ⚠️ documented |
| D13 | Threshold | POT/GPD on validation, target FAR 1e-3, percentile fallback | Correct EVT (Siffer et al. 2017). Rows are autocorrelated (entity panel), so the "1 in 1 000 rows" FAR is not 1 in 1 000 independent events; drift moves the realised rate | ⚠️ R-08 |
| D14 | Stacking IF → VAE | On by default; only the VAE ships a queue | The repo's own measurement: PR-AUC −12%, ranking not transferred (16/50 overlap). Score-level fusion is the evidence-backed alternative (Aggarwal & Sathe 2017; Zimek et al. 2014) | 🔧 R-01 (fusion now default) |
| D15 | Queue | P95 of entity-deduplicated OOT, ties inclusive; P99 for operations | Percentile of the scored population is drift-robust for capacity; good | ✅ |
| D16 | Metric naming | Keys `oot_*` computed on the **test** block; `overall_*` on all rows incl. training | Mislabelled; `overall_*` is in-sample and optimistic | ❌ R-03 |
| D17 | Label-free quality metrics | Silhouette and CH of a top-5% split; jitter "rank_stability" | Not validity measures for anomaly detection (internal criteria near-random: Ma et al. 2023; Campos et al. 2016). Jitter stability measures score spacing, not model stability | ❌ R-05 |
| D18 | Reviewed labels (gate 4.5) | Episode counts, vetoes, unlisted ≠ negative by default, audit of non-alerts required for green | Strong design against verification bias (Dal Pozzolo et al. 2018) | ✅ |
| D19 | Label-based tuning | AP on reviewed validation labels when gate authorises | Reviewed labels come from past alerts: AP rewards reproducing the old ranking unless non-alert audits exist. Gate partly covers it | ⚠️ R-07 |
| D20 | Pattern dominance | None before this PR | Queue saturation by one pattern was undetected | 🔧 Phase 8d + second pass |
| D21 | Synthetic generator | 4 anomaly types, MCAR/MNAR, drift | Good for behaviour tests; not evidence of operational detection | ⚠️ stated everywhere |

## 3. Prioritised findings and recommendations

Severity = expected impact on the correctness of the queue analysts work.

### High

**R-01 — Stacking is on by default although the repo measured it hurts.**
`stack_iforest_into_vae=True` makes the VAE the only deliverable, after the
appendix of `docs/leakage_free_pipeline.md` showed stacking lowers VAE PR-AUC by
12% and does not carry the forest's ranking (16/50 overlap, same as parallel).
*Recommendation:* default to parallel and add score-level fusion (rank average
and rank max with a per-model capacity floor), evaluated on the same split.
This changes the deliverable, so it is **for your decision**; not changed here.
🔧 **Decided and done (score-fusion PR, stacked on the second-pass PR):** fusion
of validation-calibrated scores is the default (`docs/score_fusion.md`); recall
at P95 0.107 → 0.152 (8/10 seeds), PR-AUC 0.033 → 0.055. A per-model capacity
floor was not added: round robin (the strongest floor) scored 0.129 and is kept
in the benchmark as a reference arm.

**R-02 — Queue saturation by a dominant pattern.** 🔧 Fixed in this PR: Phase 8d
diagnostic, diversified queue, second pass with logged human decisions
(`docs/second_pass.md`). Measured recovery of hidden anomalies: 0.088 → 0.119
(row exclusion), 0.168 (variable exclusion), 0.128 (no exclusion, diversified).

**R-11 — Own-history ("local") anomalies are close to invisible.** Panel
features are off by default and `_DEFAULT_PANEL_FEATURE_COLS` names synthetic
columns only, so on real data they do nothing even if enabled. The CHANGELOG
lists `local` as the open problem since 2026-08-01; this review measured
recall 2–7% at P95. *Recommendation:* confirm the upstream mart provides
within-entity contrasts (lags, diffs, own-z) for the real variables; if not,
make the panel-feature columns configurable in `configs/pipeline.yaml` and
switch them on. Owner decision, because the mart is outside this repo.

### Medium

**R-03 — Metric keys say OOT but are the test block; "overall" is in-sample.**
`_model_metrics` names test-block metrics `oot_*` and adds `overall_pr_auc`
over all rows including training rows. Readers will take both at face value.
*Recommendation:* rename to `test_*`, drop or relabel `overall_*` as in-sample,
and add true OOT metrics when labels exist. Touches report consumers, so it is
proposed rather than done here.

**R-04 — Label-free model selection cannot verify correctness.** Both tuners
pick hyper-parameters with internal criteria (tail separation, ELBO). The
literature is clear that these barely beat random selection on average
(Ma, Zhao & Akoglu 2023; ADBench, Han et al. 2022, where default IF is a strong
baseline). The forest's "beat the paper default by more than the noise" rule is
the right guard; the VAE has no equivalent. *Recommendation:* add the same
"must beat the default β-VAE by > 1 paired SE, else keep the default" rule to
the VAE, and track the tuned-vs-default gain over time.

**R-05 — Silhouette/CH and jitter rank-stability are reported as quality.**
They measure geometry of a forced top-5% split and spacing of scores, not
detection validity. *Recommendation:* replace with (a) refit stability across
seeds and adjacent windows (Jaccard of top-k entities), (b) agreement between
detectors at the queue cut, (c) EM/MV curves (Goix 2016) if a label-free curve
is wanted. Keep the old numbers only as diagnostics.

**R-06 — One matrix for two detectors forces a compromise.** Yeo-Johnson is
chosen because `robust` breaks the VAE, although it doubles IF PR-AUC in the
repo's own measurement. *Recommendation:* per-model numeric transform
(`robust` for IF, Yeo-Johnson for VAE); the IF already has its own column view.

**R-07 — Reviewed labels inherit the alert policy that produced them.**
Tuning on AP over reviewed labels favours reproducing past alerts unless
audited non-alerts exist. Gate 4.5 already vetoes some cases.
*Recommendation:* require an audit sample from below the cut (random, logged)
before labels can tune; report AP on audited rows separately.

**R-08 — Threshold transfer under drift.** Tested hypothesis: IF validation
scores are in-sample (forest refit on train+val), biasing the POT threshold.
Measured on the synthetic panel (ψ 256…30 000, 3 seeds): ≤0.15 pp effect,
inconsistent sign — rejected, code not changed. What was found instead: the
validation→test drift alone drops the realised alert rate to 0.6–0.8% for a
1% target. *Recommendation:* report realised vs target alert rate per OOT month
and recalibrate on the most recent months; keep queue capacity percentile-based
(already the case).

### Low

**R-09 — Documentation drift.** 🔧 Corrected: VAE epochs not tuned, KL/patience
3 not 10, `--full` capped at 15 epochs, IF search space and objective, VAE refit
on train only. Root cause: constants changed in code without a doc check.
*Recommendation:* a test that reads the documented defaults table and compares
with the code constants.

**R-10 — `own_z` is unstable with very short history.** With two prior
observations the variance is tiny and z explodes. *Recommendation:* require
≥3 prior months and a floor on the scale (e.g. MAD with a minimum).

**R-12 — Transform diagnostics plots use the full panel** (`plot_transform_diagnostics(df, ...)`).
Evidence only, not load-bearing; switch to `df[train_mask]` for consistency.

**R-13 — Browser tests hard-code a Windows Playwright path.** 15 tests fail
off that workstation (`PLAYWRIGHT_MODULE` default). Make the default
discoverable or skip with a clear reason when absent.

## 4. History and PR red-team (58 commits, PRs #1–#4)

Patterns, with examples:

* **Silent-wrong failures recur.** TPE never guided small budgets (§1.4 of the
  decisions doc), the VAE tuner selected collapsed trials (751f636), the VAE
  validation split leaked across time (12dc73a), the VAE loss was mis-scaled
  (2a9e2a8), and in this review the first dominance verdict was a false
  positive. All produced plausible outputs. *Remedy:* invariants as tests with
  independent oracles (now required by AGENTS.md), and "known-answer" synthetic
  checks for each diagnostic.
* **Regression tests were removed and the guarantees kept being cited.**
  c54c4d4 deleted the suite; `docs/leakage_free_pipeline.md` still names its
  tests. Restored the core leakage checks here; the remaining cited names
  should be either rebuilt or removed from the doc.
* **Recent PRs (#1–#4) focused on publication state and agent handoff**,
  with careful state-machine evidence. The modelling core changed little since
  late September, so the modelling risks above are older than those PRs.
* **Docs grow faster than they are re-verified** (R-09). Several docs carry
  "historical" sections without a dated correction banner.

## 5. State-of-the-art roadmap (ordered by value per effort)

1. Score-level fusion of IF and VAE with per-model capacity floors (R-01).
2. Per-model preprocessing (R-06) and configurable within-entity contrasts (R-11).
3. Analyst-feedback loop: Das et al. active anomaly discovery on the forest
   (weights on leaves/trees from reviewed outcomes), fed by the second-pass and
   case-review records. This is the principled successor of "exclude a known
   pattern".
4. Stronger baselines on the same split: ECOD and COPOD (parameter-free),
   Extended Isolation Forest, and a deep one-class baseline; ADBench shows no
   single detector dominates, so an ensemble with rank fusion is the robust bet.
5. Drift monitoring per variable and per score (PSI/KS by month) with
   recalibration triggers (R-08).
6. Model-faithful explanations for dominance (DIFFI for IF, Carletti et al.
   2023; per-variable reconstruction error for the VAE) as an optional second
   profile.

## 6. What was validated in this review

| Check | Command | Result |
|---|---|---|
| Full test suite before changes | `python -m pytest tests` | 668 passed, 15 failed (all the Windows Playwright path, R-13) |
| New tests | `pytest tests/test_pattern_dominance.py tests/test_second_pass.py tests/test_leakage_guarantees.py` | all pass |
| Route benchmark | `python tools/second_pass_route_benchmark.py --seeds 3` | table in docs/second_pass.md |
| In-sample threshold hypothesis | ad-hoc script (described in R-08) | rejected |
| End-to-end first pass | `python main.py --quick --no-suite --n-individuals 1500` | success; Phase 8d wrote reports (and exposed the false positive, fixed) |
| End-to-end second pass | `python second_pass.py --spec … --quick --no-suite --n-individuals 1500` | see PR body |
| Complexity gate | `python scripts/quality_gate.py --base-ref origin/main` | see PR body |

Limits: synthetic data only; no access to the real mart, the reviewed-labels
file or production runs. Detection rates here establish mechanism and relative
ordering of routes, not operational performance.
