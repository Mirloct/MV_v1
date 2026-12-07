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
  session. Seeds 706–710 stay unread, in reserve.
* **Panel, seeds 711–720**, synthetic panel, 2,000 entities, chronological split
  (2 validation, 3 test, 3 OOT periods). Unit = seed, n = 10. Primary metric:
  entity recall of all planted types in the OOT P95 queue.
* Family per metric: `tabpfn_od` minus each of `iforest`, `ecod`, `knn`, `lof`
  (4 comparisons), paired 95% t interval, Wilcoxon p Holm-adjusted.
* Hypothesis H1: `tabpfn_od` beats `iforest` on the primary metric of both settings
  (CI above zero and Holm p < 0.05). Decision rule: even if H1 holds, nothing
  switches before the real-data run (ledger 9.8); the arm stays opt-in and a
  positive result only nominates it for the real-data planted check.

## Results

Pending: filled in from the JSON files once the runs finish.
