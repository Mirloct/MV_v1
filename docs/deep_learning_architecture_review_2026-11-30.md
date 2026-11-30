# Is the deep-learning architecture right for this use case? (2026-11-30)

Data sources / inputs: `docs/validation/2026-11-30_statistical_audit/score_fusion_benchmark_seeds101-120.json`
(20 seeds, 2,000 entities, OOT P95 entity recall), published benchmarks cited below.
Created: 2026-11-30. Owner: ML engineering review. No personal data.

## Short answer

No, not as it stands. On this project's own benchmark the VAE detects nothing better than
chance, and the published evidence for tabular anomaly detection says that is the expected
outcome for a reconstruction-error deep model, not a tuning accident. Keep it as a
**challenger**, not as half of the production queue, until it beats chance on planted
anomalies in the real panel (ledger row 9.8).

## What our own data says (synthetic panel, 20 fresh seeds, OOT P95 entity recall; chance = 0.05)

| Detector | Macro over types | Collective | Contextual | Global | Local | Entity PR-AUC |
|---|---|---|---|---|---|---|
| VAE alone (current default input) | **0.042** | 0.04 | 0.043 | 0.04 | 0.046 | 0.073 |
| VAE, standardised input | 0.102 | 0.05 | 0.054 | 0.23 | 0.048 | 0.093 |
| IF on Yeo-Johnson (old default) | 0.170 | 0.44 | 0.036 | 0.24 | 0.059 | 0.171 |
| Default fusion (IF + VAE, mean) | 0.098 | 0.16 | 0.043 | 0.14 | 0.059 | 0.103 |
| ECOD (parameter-free) | 0.231 | 0.85 | 0.064 | 0.18 | 0.050 | 0.234 |
| **IF on untransformed values** (this PR) | **0.408** | 1.00 | 0.051 | 0.74 | 0.041 | **0.392** |

Readings:

1. The VAE is at chance on every anomaly type, **including contextual**, the type it was
   chosen for. Fusing it in *halves* the IF's recall (0.17 → 0.10): averaging with a
   near-random score dilutes the signal.
2. Nothing detects contextual or local anomalies (all ≈ 0.05). That is a modelling gap, not
   a detector-choice gap: no global detector in the table conditions on the context.
3. Limits: synthetic generator (with the collective-period fix from #10); real anomalies may
   differ. That is why every default here must be re-checked on each real-data run.

## What the literature says

- **ADBench** (Han et al., NeurIPS 2022 Datasets & Benchmarks, 57 datasets): "none of the
  benchmarked unsupervised algorithms is statistically better than others"; deep
  unsupervised methods (DeepSVDD, DAGMM) are "surprisingly worse than shallow methods";
  performance "highly depends on the alignment of its assumptions and the underlying anomaly
  type" (LOF best for local, kNN for global). [arXiv:2206.09426](https://arxiv.org/abs/2206.09426)
- **Mai, Davies & Griffin (UCL), 2023**: "No self-supervision task exceeds k-NN on the raw
  tabular data"; neural representations add irrelevant features that hurt detectors.
  [arXiv:2309.08374](https://arxiv.org/abs/2309.08374)
- **Angiulli, Fassetti & Ferragina, Machine Learning 112 (2023)**: reconstruction error alone
  "is not sufficient to guarantee a good separation"; autoencoders "can also well
  reconstruct anomalies"; on simple tabular data kNN/IF/LOF often win.
  [doi:10.1007/s10994-022-06153-4](https://link.springer.com/10.1007/s10994-022-06153-4)
- **macrOData** (Ding, Klüttermann, Wen, Chen, Akoglu; CMU/TU Dortmund; KDD '26; 2,446
  datasets): "Deep OD models underperform relative to many classical methods, largely due to
  their hyperparameter sensitivity"; tabular foundation models (OutFormer, TabPFN-OD,
  FoMo-0D) "significantly outperform all classical and deep OD methods, except EGMM", with
  no tuning; IF ranks low on accuracy but is the most hyperparameter-robust.
  [arXiv:2602.09329](https://arxiv.org/abs/2602.09329)
- **OutFormer** (same group, 2026): zero-shot, forward-pass only; ADBench rank 4.0 vs kNN 5.1
  (difference not significant, p = 0.06) vs IF 8.5 (significant).
  [arXiv:2602.03018](https://arxiv.org/abs/2602.03018)

What an expert would reject in the current design: a single reconstruction-error VAE as an
equal partner in the production queue, chosen by architecture appeal rather than by measured
recall, on tabular data where the evidence consistently favours shallow detectors and,
recently, tabular foundation models.

## Recommendation (ordered by evidence and cost)

1. **Done in this PR:** IF on untransformed values (0.17 → 0.41), with a per-run diagnostic.
2. **Demote the VAE to challenger** (still trained, reported and explained, not in the
   fused queue) until the real-data planted-anomaly check (row 9.8) shows it above chance.
   Trade-off: the dashboard loses the "VAE only" population; the agent candidate set shrinks
   to IF (+ any second shallow detector).
3. **Add a second shallow detector with a different assumption** for the fused queue:
   ECOD (parameter-free, 0.23 here) or kNN distance (best for global anomalies in ADBench).
   Fuse on the existing surprisal scale; re-benchmark fusion against IF-alone on fresh seeds
   before switching (fusion must beat its best member, which today it does not).
4. **Model context explicitly** for contextual anomalies: peer-group residuals (amount given
   segment/channel/product, fitted on train) or a conditional density model, then score the
   residual. No unconditional detector can find these.
5. **Evaluate a tabular foundation model (OutFormer / TabPFN-OD) as a challenger**, offline
   and on-premise only (bank data must not leave the environment), within its context-size
   limits (subsample the reference set). Adopt only if it beats the shallow ensemble on the
   real-data planted check.
6. If a deep model is kept, score with more than reconstruction error (latent density plus
   reconstruction, e.g. VAEOut), which is the documented fix for the "reconstructs anomalies
   too" failure.

Each step re-checks on every real-data run, per the project's standing rule: the run reports
per-arm recall on planted anomalies in the real validation block and recommends a switch,
with that run's numbers, when the data disagree with the default.
