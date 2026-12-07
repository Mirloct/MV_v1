# Tabular foundation-model challengers (gap criterion 13)

Created: 2026-12-07. Code: `src/models/tabular_fm.py`, `tools/foundation_model_benchmark.py`,
tests `tests/test_tabular_fm.py`. Evidence: `docs/validation/2026-12-07_foundation_models/`.

## Question

Prior-fitted networks (PFNs) are the current state of the art for zero-shot tabular
outlier detection. OutFormer (Ding et al., ICML 2026, arXiv:2602.03018) reports
average ADBench ranks of 4.02 for OutFormer, 4.74 for TabPFN-OD, 5.05 for kNN,
6.04 for LOF and 8.46 for IForest, and FoMo-0D (Shen et al., ICML 2025) at 6.00.
The shipped queue is an Isolation Forest (fused with the VAE). Does a PFN beat
the classical detectors on this project's own splits?

## What can run on premise, offline (checked 2026-12-07)

| Candidate | Status | Why |
|---|---|---|
| TabPFN-OD on **TabPFN v2** regressor weights | **runs** | `tabpfn` 10.3.0 (Apache 2.0 code); `tabpfn-v2-regressor.ckpt` (Apache 2.0 + attribution, "Built with TabPFN") from Prior Labs' public fallback bucket `storage.googleapis.com/tabpfn-v2-model-files/05152025/`, sha256 `2ab5a07d…0736`, 44.4 MB. Loaded from a local path; tested with every socket connection refused. |
| TabPFN 2.5 / 2.6 / 3 / 3.5 weights | refused by default | Non-commercial licence (pypi.org/project/tabpfn). A bank's own use is commercial; `--allow-noncommercial-weights` exists for research only. |
| OutFormer | not wired | `github.com/psorus/Outformer` has no inference entry point (`eval.py` is empty) and no licence file; checkpoints only on Hugging Face (blocked here). Needs a licence and an inference API first. |
| FoMo-0D | not wired | Superseded by OutFormer in its own authors' comparison (rank 6.00 vs 4.02, p = 0.01); same distribution channel. |
| TabPFN client / API | excluded | Sends data to a remote service. |

## Method

TabPFN-OD as Ding et al. 2026 describe it: each feature in turn is the regression
target, TabPFN predicts it in context from the other features of the reference
rows, and the score is the mean prediction error over features. Here the errors
are squared after every feature is centred and scaled by the reference rows' median and MAD (fallback: SD), so
a feature in large units does not dominate.

Settings and their cost to the challenger (stated, not hidden):

* context = 1,000 rows sampled from train + validation (TabPFN v2 accepts ~10,000);
* at most 10 target features, a seeded random subset when there are more;
* `n_estimators = 2` (package default is larger); CPU only.

All three cut compute so the benchmark fits in a CPU session; each can only make
TabPFN-OD look worse than its best configuration. A negative result is therefore
"not better at this budget", not "never better".

Classical arms on the same rows: `iforest` (repo detector; on the panel it reads
the shipped untransformed/robust view), `ecod`, `knn` (5th-neighbour distance),
`lof` (20 neighbours), plus the naive baseline `robust_z_max`. Everything is fitted
on train + validation and scored on test (public) or OOT (panel) only.

## Pre-registration (written before the seeds were read)

Seeds 701–720 (registry in `docs/statistical_audit_2026-11-30.md`).

* **Public, seeds 701–705**, the eleven ADBench Classical sets of the 2026-11-30 run.
  Unit = dataset (metric averaged over its 5 seeds), n = 11. Primary metric: PR-AUC.
  Scored test rows capped at 4,000 per dataset and seed by a stratified draw
  (prevalence kept); this touches only fraud and shuttle (8,000 test rows each).
  *Amendment, 2026-12-07 15:03 UTC, before any public result was read:* the
  first registration said seeds 701–710 with no cap; the first fraud seed had
  not finished after 12 CPU-minutes, so ten uncapped seeds would not fit the
  session. Seeds 706–710 stay unread, in reserve. (Later the same day: round 2 F5
  had read 706–710 as panel seeds; the reserve moved to 1101–1110, see the registry.)
* **Panel, seeds 711–720**, synthetic panel, 2,000 entities, chronological split
  (2 validation, 3 test, 3 OOT periods). Unit = seed, n = 10. Primary metric:
  entity recall of all planted types in the OOT P95 queue.
* Family per metric: `tabpfn_od` minus each of `iforest`, `ecod`, `knn`, `lof`
  (4 comparisons), paired 95% t interval, Wilcoxon p Holm-adjusted.
* Hypothesis H1: `tabpfn_od` beats `iforest` on the primary metric of both settings
  (CI above zero and Holm p < 0.05). Decision rule: even if H1 holds, nothing
  switches before the real-data run (ledger 9.8); the arm stays opt-in and a
  positive result only nominates it for the real-data planted check.

## Results (read 2026-12-07)

**H1 is not supported in either setting. TabPFN-OD stays opt-in; nothing changes.**
JSON: `docs/validation/2026-12-07_foundation_models/foundation_model_{public_seeds701-705,panel_seeds711-720}.json`.

### Panel, chronological split, seeds 711–720 (unit = seed, n = 10)

Entity-level, OOT block, P95 queue. Chance: random-queue recall 0.050, entity
prevalence 0.063 (the entity PR-AUC baseline).

| Arm | All-types recall | Macro-types recall | Entity PR-AUC |
|---|---|---|---|
| iforest (shipped view) | **0.466** | **0.442** | **0.440** |
| ecod | 0.266 | 0.243 | 0.253 |
| robust_z_max (naive) | 0.265 | 0.290 | 0.350 |
| knn | 0.195 | 0.202 | 0.168 |
| tabpfn_od | 0.090 | 0.103 | 0.117 |
| lof | 0.085 | 0.081 | 0.089 |

TabPFN-OD minus each reference, all-types recall, 95% CI, W/T/L, Wilcoxon p Holm-adjusted over 4:

| Contrast | Difference | W/T/L | Holm p |
|---|---|---|---|
| vs iforest | −0.376 [−0.448, −0.305] | 0/0/10 | 0.008 |
| vs ecod | −0.176 [−0.256, −0.096] | 1/0/9 | 0.012 |
| vs knn | −0.105 [−0.189, −0.021] | 2/0/8 | 0.055 |
| vs lof | +0.005 [−0.057, +0.067] | 3/0/7 | 1 |

The same direction holds for macro recall and entity PR-AUC (vs iforest −0.340 and
−0.323, Holm p 0.008). By type, TabPFN-OD finds 0.32 of global and 0.04 of
collective anomalies against the forest's 0.78 and 1.00, and is at chance on local
and contextual ones, like every arm here. Likely mechanism (a hypothesis, not
tested): a row that is extreme on many columns at once stays *predictable* from
its own other columns, so a prediction-error score misses exactly the anomalies
the forest isolates. Synthetic panels establish mechanism, not operational rates.

### ADBench Classical, seeds 701–705 (unit = dataset, n = 11)

| Arm | PR-AUC | ROC-AUC | Precision@n | Recall top 5% | Avg rank (PR-AUC) |
|---|---|---|---|---|---|
| iforest | **0.499** | **0.859** | **0.498** | **0.431** | **2.36** |
| robust_z_max (naive) | 0.463 | 0.839 | 0.420 | 0.360 | 3.36 |
| ecod | 0.390 | 0.803 | 0.379 | 0.359 | 3.64 |
| tabpfn_od | 0.371 | 0.816 | 0.358 | 0.339 | 3.55 |
| knn | 0.345 | 0.833 | 0.358 | 0.369 | 3.18 |
| lof | 0.177 | 0.635 | 0.171 | 0.160 | 4.91 |

Chance: ROC-AUC 0.5; PR-AUC baseline = test prevalence per dataset (0.002 fraud to
0.35 Pima/breastw; mean 0.099). TabPFN-OD minus each reference, PR-AUC, Holm over 4:

| Contrast | Difference | W/T/L | Holm p |
|---|---|---|---|
| vs iforest | −0.128 [−0.352, +0.095] | 4/0/7 | 1 |
| vs ecod | −0.020 [−0.239, +0.200] | 6/0/5 | 1 |
| vs knn | +0.025 [−0.100, +0.150] | 4/0/7 | 1 |
| vs lof | +0.194 [+0.039, +0.348] | 8/0/3 | 0.074 |

On ROC-AUC only the contrast with LOF is significant (+0.181 [+0.056, +0.306],
Holm p 0.039). TabPFN-OD wins on the sets where the anomaly breaks a dependency
between columns (annthyroid PR-AUC 0.56 vs forest 0.30; vowels 0.42 vs 0.16; Wilt
0.08 vs 0.05) and loses heavily where anomalies are extreme values (satimage-2 0.19
vs 0.95; shuttle 0.36 vs 0.98). With 11 datasets the intervals are wide: the data
cannot exclude a gain of up to +0.10 PR-AUC over the forest either.

### Why this disagrees with the paper, and what would change the verdict

Ding et al. report TabPFN-OD ahead of kNN and IForest on all 57 ADBench sets.
Differences here, each against the challenger: 11 sets, not 57; context 1,000 rows,
2 estimators and 10 targets on CPU (their budget is larger, on GPU); TabPFN v2, not
a newer non-commercial checkpoint. A re-run with context 10,000, all targets and
the package's default estimators on a GPU, on the reserved seeds 1101–1110, is the fair next test.
On the panel the challenger read the Yeo-Johnson view (like kNN and LOF), which the
audit showed hides global anomalies from the forest (STAT-006); TabPFN applies its
own input transforms, but the view may still cost it. Promotion would in any case
require a win on the real-data planted check (ledger 9.8), never on these seeds alone.
