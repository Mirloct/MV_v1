# Feasibility: an offline tabular foundation-model challenger for outlier detection

> **Superseded the same day (2026-12-07).** Marc's PR #28 ran the challenger this note
> plans (TabPFN v2, Apache 2.0 weights, offline, licence gate). Result: H1 not
> supported. On the panel, TabPFN-OD all-types recall 0.090 vs forest 0.466 (Holm
> p 0.008); on ADBench not distinguishable from the forest. See
> [tabular_foundation_models.md](tabular_foundation_models.md) and ledger 14.1–14.4.
> The note stays as the record of the licence and offline analysis.

Criterion 13 of the round-2 review (2026-12-07). Question: can a pretrained
tabular foundation model (TabPFN-style, zero-shot outlier detection) run as an
**on-premises, offline** challenger to the shipped detectors, and should it?

**Verdict: feasible as an offline challenger. Not run yet, and not a default
candidate.** Two things block running it. Downloading the weights requires
accepting a vendor licence, which is the user's decision. And the model is
row-wise, so it does not address the gap this project measured (anomalies
visible only against the entity's own history). The plan below says what to
run once the licence question is settled.

## Candidates (checked 2026-12-07)

| Model | What it is | Licence of the weights | Offline | Notes |
|---|---|---|---|---|
| TabPFN v2 + `tabpfn-extensions` unsupervised (TabPFN-OD) | Prior-fitted transformer; outlier score from its density estimate | v2: "Prior Labs License" (Apache 2.0 plus an attribution requirement). v2.5 and later: **non-commercial**, enterprise licence on request | Yes, once downloaded. The first download needs a Prior Labs login, licence acceptance and `TABPFN_TOKEN` | The vendor says it is slow on CPU and recommends a GPU. Older versions cap CPU runs at 1,000 samples unless overridden ([PyPI: tabpfn](https://pypi.org/project/tabpfn), [tabpfn-extensions](https://pypi.org/project/tabpfn-extensions/)) |
| OutFormer (Ding, Wen, Klütterman & Akoglu, ICML 2026) | Zero-shot outlier detector pretrained on synthetic data; the task's rows are the context; one forward pass | Checkpoints released (GitHub `psorus/Outformer`, Hugging Face `MacrOData-CMU`); **licence not stated in the paper**, must be checked | Yes (weights are a file) | On ADBench: average rank 4.02, ahead of TabPFN-OD 4.74, kNN 5.05, LOF 6.04 and Isolation Forest 8.46 ([arXiv 2602.03018](https://arxiv.org/html/2602.03018)) |
| FoMo-0D (Shen et al., 2025) | Predecessor of OutFormer | Open checkpoints | Yes | Rank 6.00 on the same table ([arXiv 2409.05672](https://arxiv.org/abs/2409.05672v4)) |

## What it would and would not fix

* **Would help:** row-level anomalies (global, multivariate) on i.i.d. rows.
  OutFormer's ADBench rank ahead of Isolation Forest is consistent with this
  project's public benchmark, where the forest won among our arms but no
  zero-shot model was in the pool.
* **Would not help by itself:** local and contextual anomalies on the panel.
  Those are visible only against the entity's own past or its month. F1 and
  the PR #18 results show the binding problem is dilution of within-entity
  evidence, not a weak row model. A row-wise foundation model given the raw
  columns has the same blind spot. Given the `own_z`/`ctx_z` features, it
  might use them better than the forest; that is testable.
* **Scale:** the context is a subsample (thousands of rows). Scoring a
  monthly mart of about 1M rows is a batched forward pass, with GPU strongly
  preferred. The run's isolation rules (no data leaves) are met once the
  weights are on disk.

## Plan once the licence is settled (user decision)

1. **Licence gate.** Use TabPFN v2 weights (attribution licence) or OutFormer
   after checking its licence. v2.5 and later are non-commercial and are not
   usable here without an enterprise licence.
2. **Pre-register**, then run on fresh registered seeds with the coverage
   benchmark (`tools/anomaly_coverage_benchmark.py`):
   * arms `fm_raw` (raw columns) and `fm_panel` (with `own_z`/`ctx_z`);
   * reference `if_panel_ctx`;
   * metrics: entity AUC per type and P95 macro recall;
   * Holm within the family.
   Repeat on the ADBench subset already used by
   `tools/public_dataset_benchmark.py`.
3. **Only if it wins on both:** add it as an optional challenger behind the
   existing challenger interface, off by default. Then let the planted-anomaly
   check on the real panel decide (AGENTS.md rule 9).

## Why nothing was run today

Downloading either set of weights means accepting a vendor licence or
verifying an unstated one. Both are the user's call. No result is claimed
here beyond the published numbers cited above.
