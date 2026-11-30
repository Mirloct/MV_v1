# Architecture review: data contracts, failure modes and source drift (2026-11-30)

Data sources / inputs: repository at `c22c767` (main after PRs #5, #6, #7),
`main.py`, `src/data/loader.py`, `src/utils/assumptions.py`,
`scripts/quality_gate.py`, the drift probe described in §3.
Created: 2026-11-30. Companion: `docs/modeling_review_2026-11-30.md` (modelling
decisions), `docs/state_machine_review_2026-11-29.md` (run and publication states).

**Status legend.** 🔧 fixed in this PR · ⚠️ accepted limit, stated · ❌ open, recommended.

## 1. Where the risk sits

```mermaid
flowchart LR
  CFG[configs/pipeline.yaml<br/>data.time_column / entity_column] --> L[Phase 2 load<br/>key resolution]
  CSV[(Source panel CSV)] --> L
  L --> G[Phase 3b gates<br/>validate_panel +<br/>validate_key_plausibility]
  G --> S[Chronological split]
  S --> P[Preprocessing<br/>fit on train]
  P --> M[IF + VAE] --> F[Score fusion] --> Q[OOT P95 queue<br/>per entity]
  Q --> A[Agent package] --> D[Dashboard]
  G -. stop: phase, cause, fix .-> X[Run closed as failed]
```

Every downstream contract (chronological split, per-person deduplication,
panel history, the agent package) depends on two columns being the right ones:
the time key and the entity key. Before this review they were chosen by a
substring match in column order with no way to declare them, and no gate checked
that the chosen columns behave like keys. That is the single largest
architectural exposure to source drift, because a wrong key does not crash: it
produces a plausible-looking queue.

## 2. Findings

| # | Finding | Evidence | Status |
|---|---|---|---|
| A-01 | Keys chosen by the first column whose name *contains* a hint. A new upstream column `grace_period_days` placed before `period` became the time key; `paid_amount` (contains "id") became the entity key. Both passed every gate. | Drift probe §3, rows 2–4 | 🔧 Keys can be declared (`data.time_column`, `data.entity_column`); inference ranks exact name > whole token > substring; a tie stops and names both columns |
| A-02 | No gate checked that the resolved keys behave like keys. | Probe §3 | 🔧 `validate_key_plausibility`: null keys stop; a time key that parses outside 1980–2100 stops (a count read as epoch ns lands in 1970); an entity key whose median entity appears in fewer than 2 periods stops; missing months are flagged (warning) |
| A-03 | Misleading diagnostics. Null entity ids were reported as "duplicate keys"; 3 malformed periods were reported as 240/240 unparseable, with no example. | Probe §3 | 🔧 Null keys get their own check; the parse check counts under the best period format and names up to 3 bad values |
| A-04 | Library drift: pandas 4 will read numeric `yyyyMM` given with a format as epochs (`Pandas4Warning` today). `parse_period_column` would turn 202401 into 1970 silently. | Warning raised by the new tests under pandas 3.1.2 | 🔧 Numeric periods go through text before parsing; A-02's calendar check is a second line of defence |
| A-05 | Lint gate blind spots: `tools/` was outside the complexity scope, so two benchmark entry points from PRs #6/#7 reached 11–12; tests with no check at all passed the integrity check. One real test (`test_present_or_disabled_segment_is_silent`) asserted nothing. | `scripts/quality_gate.py` run on main | 🔧 Scope includes `tools/`; assertion-free tests and 9 more tautology shapes are rejected; the weak test now uses `assertNoLogs` and fails on a mutant |
| A-06 | `run_pipeline` has cyclomatic complexity 192 in a 3,761-line `main.py`. The hook pattern (`apply_second_pass_phase`, `dominance_phase`) contains growth, but phase order, phase skipping and resume are still implicit in one function. | `scripts/complexity_baseline.json` | ❌ Recommend a declarative phase registry (name, inputs, outputs, required/optional, failure policy) and moving phases out one PR at a time. Not done here: three other branches edit `main.py` today, and a large move now would conflict with all of them |
| A-07 | A numeric column arriving as text (`"123.4"`) is silently routed as a categorical. | Probe §3 row "amount dtype float->str" | ❌ Handed to the ML-engineering thread (feature-routing rule in AGENTS.md; branch `claude/ml-engineering-review`) |
| A-08 | Scale/unit drift (amounts ×1000, cents vs units) passes every load-time check by design: a scale change is not a schema change. Robust scalers fitted on train then put every OOT row in the tail, which fills the queue with a data error. | Probe §3 last row | ❌ Recommend storing per-feature train reference quantiles in the reuse contract and reporting, on OOT before export: Wasserstein distance scaled by train IQR for continuous features, PSI or chi-square for categoricals, PSI on train-quantile bins with a floor on empty bins (bands 0.1 / 0.25; Yurdakul 2018). Alarm on the effect size with a CI, not on a KS p-value (at production n a p-value flags trivial shifts), and control the FDR across features (Benjamini-Hochberg). Score-level drift is already covered by the exceedance verdict (`src/evaluation/exceedance_alarm.py`, statistical audit), so no second score-drift test. Multivariate shift tests: Rabanser, Günnemann & Lipton, NeurIPS 2019. Refined with the statistical audit thread |
| A-09 | Eight `except Exception` blocks in `main.py` protect optional diagnostics. The contract allows degrading only "with an explicit status". | `grep -n "except Exception" main.py` | ⚠️ Not re-audited one by one in this pass; earlier reviews (#3, #4) checked the publication path. Recommend a test per block that forces the exception and asserts the recorded status |

## 3. Source-drift simulation (pre-execution round)

One drift at a time was injected into a valid 30×6 monthly panel, then the
real load path (`load_or_generate_panel`) and `assumptions.validate_panel` were
run. "Before" is `c22c767`; "after" is this branch. Probe script kept outside
the repo; the same cases are pinned as tests in
`tests/test_source_drift_contracts.py`.

| Drift injected | Before | After |
|---|---|---|
| Baseline (no drift) | passes | passes |
| New constant `grace_period_days` first | wrong time key, stopped as "duplicate keys" (misleading) | correct key, passes |
| New varying `grace_period_days` first | **wrong time key, passes silently** | correct key, passes |
| New `paid_amount` first | **wrong entity key, passes silently** | correct key, passes |
| New `valid_flag` first | wrong entity key, "duplicate keys" | correct key, passes |
| Period renamed to an unknown name, only `grace_period_days` left | **day count used as time, passes silently** | stops: `schema.time_key_is_calendar` (years 1970–1970) |
| Two equally good time candidates | first one wins silently | stops naming both, says how to declare |
| Per-row value as entity | **passes silently** | stops: `schema.entity_key_repeats` |
| Null entity ids | stops as "duplicate keys" | stops: `schema.no_null_keys` with counts |
| 3 malformed periods | "240 of 240 unparseable" | "3 of 240 (e.g. ['2024-13'])" |
| Missing middle month | passes, no signal | passes, warning `schema.no_period_gaps` names the month |
| `+inf` in an amount | stops (unchanged) | stops (unchanged) |
| Duplicated rows | stops (unchanged) | stops (unchanged) |
| Numeric column arrives as text | passes, routed as categorical | unchanged here; A-07 |
| Amounts ×1000 | passes | unchanged; A-08 |

Failed hypothesis, kept: "the duplicate-key check already protects the keys".
It catches a constant hijacker, but a hijacker that varies per row has no
duplicates and passes, which is the dangerous case.

## 4. Trade-offs, stated

* **Ambiguity now stops a run.** A panel with two equally good key candidates
  that used to run (by column order) now stops and asks for one config line.
  This was chosen deliberately: a wrong key is silent and expensive, a stop is
  loud and costs one line. The real panel's keys (`codmes`, `codclavepartycli`)
  are exact-name matches, so they resolve at the strongest tier and are not
  affected. That is reasoned from the names, not measured on the real data,
  which this review could not access. Declaring both keys in
  `configs/pipeline.yaml` removes the question entirely and is recommended.
* **Calendar window 1980–2100** is a sanity guard, not a statistical choice. A panel with real periods
  before 1980 would stop; the message says how to proceed. No such data exists
  in this project's scope.
* **Missing months warn, they do not stop.** A real extract can legitimately
  skip a month (system migration). Stopping would block those runs; the warning
  is recorded in the health checks and names the months.
* **The entity repetition rule uses the median.** A panel where most entities
  are new each month would stop. Such a panel cannot support the per-person
  history this pipeline assumes, so stopping is the correct outcome.
  This is only a precondition. Own-history z-scores need at least 3 prior
  periods per entity (with 2 the variance has 1 degree of freedom and z explodes;
  modelling review R-10); that requirement belongs to the panel-feature code, not
  to this gate.

## 5. Validation record

| Check | Command | Expected | Actual |
|---|---|---|---|
| Drift tests | `python -m pytest tests/test_source_drift_contracts.py` | all pass | 13 passed |
| Mutant: old first-substring key choice | same, with `_single_hint_match` replaced by the old rule | inference tests fail | 3 failed (hijack ×2, ambiguity) |
| Mutant: plausibility gate removed | same, with `validate_key_plausibility` a no-op | gate tests fail | 5 failed |
| Gate tests | `python -m pytest tests/test_quality_gate.py` | all pass | 24 passed, 40 subtests |
| Weak-test repair | mutate `_validate_segment_column` to warn | test fails | 3 subtests failed |
| Complexity and test integrity | `make chore-lint BASE_REF=origin/main` | passed, no new debt | passed; `run_pipeline` unchanged at 192 |
| Full suite | `make test` | no regressions vs main (768 passed) | see PR body |
| End-to-end | `python main.py --quick --no-suite --config <declared keys>` | completes, keys from config | see PR body |

Limitations: the probe is synthetic; it shows the mechanism and the guard, not
the frequency of these drifts in the real source. A-06 to A-09 remain open.
