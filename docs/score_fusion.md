# Score fusion of Isolation Forest and VAE (default since 2026-11-30)

**Status:** default. `--score-fusion` (auto: on whenever stacking is off),
`--fusion-rule {mean,max,fisher}` (default `mean`), `--vae-standardize-input`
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
3. **Combine.**
   * `mean` (default): average of the calibrated probabilities. Rewards rows
     both detectors find unusual.
   * `max`: the larger probability. Lets either detector alone put a row on top.
   * `fisher`: `Σ −log(1 − p)`. Behaves like `max` at the extreme tail and like
     `mean` elsewhere.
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

## Trade-offs and limits (read before relying on this)

* **The forest alone is close.** `if_only` reaches 0.131 recall and the same
  PR-AUC as fusion (0.054 vs 0.055). Fusion's gain over the forest alone is
  about +2 points of recall, driven by global anomalies. On real data with a
  different mix the ordering could change; the parallel arrangement
  (`--no-score-fusion`) is kept so both single-model queues remain available.
* **`mean` and `fisher` are statistically tied** (0.152 vs 0.149, PR-AUC
  equal). `mean` is the default because it is the simpler rule to explain;
  `fisher` keeps more of the forest's queue (0.57 vs 0.45) if that matters to
  the business.
* **Contextual anomalies get slightly worse** with `mean` (0.033 vs 0.053
  stacked). `max` and round robin hold them (0.068). Contextual recall is low
  for every arm; it is not a reason to prefer stacking.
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
