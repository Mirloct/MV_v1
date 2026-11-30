# Pattern dominance and the second modelling pass

Created: 2026-11-30. Code: `src/evaluation/pattern_dominance.py` (Phase 8d),
`src/evaluation/second_pass.py`, `second_pass.py`, `configs/second_pass.example.yaml`.
Evidence: `tools/second_pass_route_benchmark.py`, tests `tests/test_pattern_dominance.py`,
`tests/test_second_pass.py`.

## 1. The problem, stated precisely

Analysts reported that one fraud pattern (*ruleteo*: money cycled in and out
of an account, visible on a few transaction variables) fills the top of the
queue, and suspected it hides other patterns. That suspicion is a known
mechanism, worth naming precisely because the remedy depends on it:

* **Queue saturation (what happens here).** Isolation Forest and VAE rank rows
  by *how far* they are from normal. A queue with fixed capacity (P95 of the
  OOT population) goes to the most extreme rows. A frequent, extreme pattern
  takes the capacity; the other anomalies still score above normal rows, they
  just fall below the cut. Nothing is "wrong" with the models.
* **Statistical masking (related, not the same).** One group of outliers
  distorts the estimates used to judge the others (Hadi & Simonoff 1993;
  Ben-Gal 2005). In this pipeline the scalers are robust-ish and fitted on train,
  but the detector itself is fitted on data that contains the pattern, so its
  notion of "normal" is partly shaped by it. Removing pattern rows from the
  *fit* addresses this part; removing them from the *queue* addresses the first.

## 2. Routes considered (pre-execution round)

`tools/second_pass_route_benchmark.py` injects a ruleteo-like pattern (6% of
entities, ~half of their months, x8–15 on `monthly_transactions_amount`,
`monthly_transactions_count`, `withdrawal_amount`, *including train months*)
into the project's synthetic panel, which already carries four labelled anomaly
types. It measures, on the OOT block and at the first pass's P95 capacity, the
entity-level recall of the **other** anomalies. Isolation Forest, the project's
leak-free preprocessing, 3 seeds × 3 000 entities × 16 months.

| Route | Pattern share of queue | Recall of other anomalies (mean ± sd) | Cost / risk |
|---|---:|---:|---|
| A. Baseline (first pass) | 38% | 0.088 ± 0.008 | — |
| B. Drop the pattern's variables, refit | 4% | **0.168 ± 0.043** | Model is blind to those variables: other anomaly kinds that live on them are lost (contextual recall fell where it uses `withdrawal_amount`). |
| C. Remove pattern rows from the queue only (oracle rows) | 1% | 0.114 ± 0.016 | Needs every exporter to know the filter. |
| D. Remove pattern rows from fit **and** queue (oracle rows) | 1% | 0.116 ± 0.015 | Same recovery as C here. |
| D'. Same, rows chosen by the **signature rule** | 2% | 0.119 ± 0.017 | Realistic (no oracle). |
| D''. Same, rows chosen by a **level rule** (both vars > train P99) | 36% | 0.091 ± 0.026 | Useless: caught 1–2% of pattern rows. |
| E. Diversified queue (no exclusion, round-robin across patterns) | 24% | 0.128 ± 0.025 | Non-destructive; pattern still represented. |
| F. B + D' | 2% | 0.153 ± 0.011 | Blind to the variables *and* removes rows. |

Row-rule quality (pattern rows identified): level rule precision 1.0, recall
0.01–0.02; signature rule recall > 0.99, precision 0.51–0.54 (0.78 at 15%
pattern prevalence), plus 73–105 rows of *other* anomalies swept up (collateral,
reported in the decision log as excluded rows).

**Correction (statistical audit, `docs/statistical_audit_2026-11-30.md`).**
Route B's lead in the table above came from a generator bug that kept
collective anomalies out of the OOT block. On 10 fresh seeds with the fixed
generator, route B gives +0.005 [−0.036, +0.046] over the baseline, which is
indistinguishable from zero. The signature-rule row exclusion (C/D') is the
confirmed route. The table is kept as it was measured and is superseded by
the audit.

Hypotheses that failed, kept on purpose:
* "Thresholding the pattern variables at a high level identifies the pattern."
  False: the pattern is relative to each customer's scale.
* "Removing pattern rows from the fit beats removing them from the queue only."
  Not measurably (C ≈ D), so the extra plumbing of a queue-only scope is not
  justified; the spec supports only `fit_and_queue` and says why.
* "IF threshold is biased because validation rows are in-sample." Measured:
  ≤0.15 pp, inconsistent sign; temporal drift dominates (see the review, R-08).

## 3. Chosen design

Three layers, from free to deliberate:

1. **Always on, label-free diagnostic (Phase 8d).** For each model's OOT P95
   queue: robust deviation profile per row (|z| vs train median/MAD, as shares),
   k-means on the Hellinger embedding with k by silhouette, and a verdict.
   A cluster counts as a *pattern* only if it is **crisp**: its top-3 variables
   carry ≥ 50% of its deviation and the strongest is ≥ 2× over-represented
   versus the non-queued population. The queue is *dominated* when the largest
   crisp pattern holds ≥ `--dominance-threshold` (default 0.5).
   *Red-team fix:* the first end-to-end run called a diffuse "everything else"
   cluster (72%, lift ≈ 1) dominant; the crispness guards were added and a
   regression test pins it. On the injected panel the verdict reports the
   ruleteo signature with the correct share (32–45% when the truth was 38%;
   56% → "dominated" at higher prevalence) and reports "balanced" once the
   pattern is removed.
   Outputs: `pattern_dominance_<model>.{md,json}` (verdict, patterns,
   signatures with lift, queue entities), `pattern_dominance_<model>_diversified_queue.csv`
   (route E, same capacity), and when dominated a **suggested** spec
   `second_pass_suggestion_<model>.yaml` whose reasons and `decided_by` are
   placeholders that the validator rejects until a person writes them.
2. **Non-destructive option.** Use the diversified queue CSV next to the
   official Excel: no decision, no exclusion, every pattern gets a turn.
3. **Second pass (human decision, logged).** `python second_pass.py --spec FILE`
   re-runs the whole pipeline without the named variables and/or rows. Every
   output goes to `artifacts/passes/<run_label>/`; the decision is appended to
   `artifacts/modeling_decisions.jsonl` and rendered to
   `artifacts/modeling_decisions.md`; the second pass's dominance report
   compares its queue with the first pass's (overlap, new entities, Jaccard).

```mermaid
flowchart TD
  A[First pass: python main.py] --> B[Phase 8d: dominance per model]
  B -->|balanced| C[Use the official P95 queue as usual]
  B -->|dominated| D[Report + diversified queue + suggested spec]
  D --> E{Analyst decides}
  E -->|no exclusion| F[Work the diversified queue CSV]
  E -->|exclude| G[Write reasons, decided_by in the spec]
  G --> H[python second_pass.py --spec]
  H --> I{Spec valid and safe?}
  I -->|no| J[Stop: names the field and the fix; nothing written]
  I -->|yes| K[Append decision to modeling_decisions.jsonl/.md]
  K --> L[Full pipeline under artifacts/passes/run_label]
  L --> M[Phase 8d again + comparison with the first pass]
```

## 4. Failure behaviour (fail verbose, never half-applied)

| Situation | Behaviour |
|---|---|
| Missing/short/placeholder reason, no `decided_by`, unknown key, wrong version, unsafe `run_label` | Stop before import of the pipeline, naming the field |
| Column not in the panel | Stop, with the three closest column names |
| Row rules remove > `max_excluded_row_share` (default 50%) or empty a period | Stop, with the share or the periods |
| `main.py --second-pass-spec` without the isolated output root | Refused (would overwrite the first pass) |
| `--reuse-trained`/`--best-params` with a second pass | Refused (the data changed; models must refit) |
| Dominance diagnostic error | Logged with type and message; the run continues (diagnostic, not a gate) |
| Queue smaller than 20 rows | Verdict `insufficient`, no clustering |

## 5. Trade-offs, stated

* The deviation profile measures **marginal** unusualness. Interaction-only
  anomalies have flat profiles and land in diffuse clusters, so the diagnostic
  under-reports dominance rather than inventing it. Model-specific attributions
  (SHAP for the forest, per-variable reconstruction error for the VAE) would be
  more faithful to each model but are costlier and detector-specific.
* Excluding variables gave the best recovery but blinds the models to those
  variables for every other pattern. Excluding rows keeps the variables but the
  signature rule sweeps up some other anomalies on the same variables (counted
  in the log). Neither is free; the spec forces the choice to be explicit.
* A second pass changes the OOT population, so its P95/P97/P99 cut-offs,
  report card denominators and agent package are **not comparable** one-to-one
  with the first pass. Compare queues by entity (the comparison block), not by
  percentile.
* The benchmark is synthetic: it establishes that the mechanism and the routes
  behave as designed, not the operational detection rate on real data.

## 6. Literature behind the choices

* Feature bagging and subspace outlier detection: Lazarevic & Kumar, KDD 2005;
  Keller, Müller & Böhm, HiCS, ICDE 2012. Dropping or sub-sampling variables to
  expose anomalies hidden by dominant dimensions.
* Analyst feedback in tree-based detectors: Das, Wong, Dietterich, Fern &
  Emmott, *Incorporating expert feedback into active anomaly discovery*, ICDM
  2016; *Active anomaly detection via ensembles*, 2019. Known/uninteresting
  anomalies are down-weighted after review instead of re-surfacing.
* Conditional anomaly detection: Song, Wu, Jermaine & Ranka, IEEE TKDE 2007.
  Separating "environmental" from "indicator" attributes.
* Diversified ranking: Carbonell & Goldstein, MMR, SIGIR 1998.
* Compositional data geometry (Hellinger/sqrt embedding): Aitchison 1986.
* Unsupervised model selection limits: Ma, Zhao & Akoglu, *The need for
  unsupervised outlier model selection*, SIGKDD Explorations 2023
  (<https://www.andrew.cmu.edu/user/lakoglu/pubs/23-SigKDDExplor-UnsupervisedModelSelection-WhitePaperSurvey.pdf>).
* Fraud-detection realities (feedback loop, verification latency): Dal Pozzolo
  et al., IEEE TNNLS 2018 (<https://boracchi.faculty.polimi.it/docs/2017_FraudsTNNLS.pdf>).
