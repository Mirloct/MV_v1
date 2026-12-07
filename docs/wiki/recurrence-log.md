# Recurrence log

Each problem pattern gets one row. When a new issue matches a pattern, add its
ID to **Occurrences** and bump **Count**. Once **Count** reaches 2 or more, the
pattern needs a **Deep dive** link to a section that names the shared cause and
the systemic fix or research question. `tests/test_review_ledger.py` fails when
Count ≠ the number of listed IDs, when a listed ID is not in a wiki, or when a
repeated pattern has no deep dive.

| Pattern | Description | Occurrences | Count | Deep dive |
|---|---|---|---|---|
| P-01 | A new detector/queue is added but a downstream consumer still enumerates the old ones | FUS-001, FUS-006 | 2 | [DD-01](#dd-01-closed-detector-lists) |
| P-02 | Numeric saturation (probabilities, exp, float limits) erases ranking information | FUS-002 | 1 | — |
| P-03 | An attribution/summary statistic disagrees with what actually drives the ranking | FUS-003 | 1 | — |
| P-04 | Machine-specific paths or tools hardcoded in tests or scripts | FUS-004 | 1 | — |
| P-05 | Dependency major-version behaviour change (pandas 3, Arrow strings) | FUS-005, TRIAGE-013 | 2 | [DD-02](#dd-02-pandas-3-string-semantics) |
| P-06 | User-facing labels drift from the data they describe | FUS-007, FUS-011, FUS-016 | 3 | [DD-03](#dd-03-static-chrome-over-dynamic-content) |
| P-07 | Complexity ratchet rejects inline feature growth | FUS-008 | 1 | — |
| P-08 | Asynchronous UI updates race with browser assertions | FUS-009 | 1 | — |
| P-09 | A documented statistical meaning that the computation does not have | FUS-010, FUS-014 | 2 | [DD-06](#dd-06-meaning-versus-computation) |
| P-10 | Fixed pixel minimums in responsive layouts | FUS-012 | 1 | — |
| P-11 | A default chosen on one benchmark that another benchmark (or the real data) contradicts | FUS-013 | 1 | — |
| P-12 | An evidence claim is stated without its uncertainty, chance level or a naive baseline | STAT-001, STAT-003, STAT-005, STAT-008, STAT-010, STAT-013 | 6 | [DD-04](#dd-04-claims-without-a-null) |
| P-13 | A synthetic generator or benchmark defect silently removes what it claims to test | STAT-002, STAT-009, FUS-017 | 3 | [DD-05](#dd-05-benchmark-construct-validity) |
| P-14 | A preprocessing choice made for one model degrades another that shares it | STAT-006 | 1 | — |
| P-15 | A threshold or calibration reference is set without a stated null or an out-of-sample check | STAT-004, STAT-007, STAT-012 | 3 | [DD-04](#dd-04-claims-without-a-null) |
| P-16 | Labels are collected only where the model already alerted, then used to tune or evaluate it | STAT-011 | 1 | — |
| P-17 | A synthetic-data assumption hard-coded in a production path | FUS-015 | 1 | — |
| P-18 | A neutral fill for "not computable" sits where "normal" sits, so missing evidence reads as evidence of normality | FUS-018, FUS-021 | 2 | [DD-08](#dd-08-unknown-filled-as-normal) |
| P-19 | A human decision (review outcome, pattern verdict) has no owner between the tool that shows it and the pipeline that could use it, so it is lost or misread | FUS-019, FUS-020 | 2 | [DD-07](#dd-07-decisions-without-a-home) |

## DD-01 Closed detector lists

**Shared cause:** The tuple `("iforest", "vae")` is spelled out in `main.py`,
`agent_export._detectors`, `analyst_selection`, `triaged_dashboard` and
`analyst_dashboard`. Each new queue (fusion) has to be threaded through all of
them by hand. FUS-001 missed the package and FUS-006 missed the dashboard.

**Systemic fix applied now:** `agent_export._detectors` rejects unknown names,
and the fused inputs travel as one dict (`fusion=`) instead of new parallel
kwargs. **Research question for the next recurrence:** Should a single detector
registry (name → label, colour, explanation table, candidate flag) replace the
literal tuples? Deciding test: adding a fourth detector would then need edits
in one module only.

## DD-02 pandas 3 string semantics

**Shared cause:** pandas 3 infers Arrow-backed strings. Operators and
`astype(str)` then behave differently on nulls and on mixed dtypes (TRIAGE-013:
null IDs, FUS-005: `+` concatenation).

**Systemic fix applied now:** Validate before converting, and build keys with
plain Python. **Research question for the next recurrence:** Should CI run both
`future.infer_string` modes on every PR (TRIAGE-013 added one pandas 3 job), and
should a lint rule ban `Series + Series` on identifier columns?

## DD-03 Static chrome over dynamic content

**Shared cause:** Labels, headers and nav were written as fixed strings while
the content under them varies by run: which detectors exist, which chapters
rendered, and whether the VAE was stacked. FUS-007 and FUS-011 are the same
mistake in two pages.

**Systemic fix applied now:** Chrome is derived from the content
(`_prune_jump_nav` reads the rendered ids, and `vae_label` and the fusion
markup come from the manifest). A live walk that checks every link target and
every label source runs as a test. **Research question for the next
recurrence:** Should every generated page pass a shared checker (dead
anchors, overflow at 390 px, console errors, unlabeled buttons) in CI? The
walk script in the ledger is that checker.

## DD-04 Claims without a null

**Shared cause:** Benchmarks and alarms printed point values (means, win
counts, a fixed 15%) and the text interpreted them. Nothing said what a random
queue, a trivial rule or no drift would have produced, or how large the
seed-to-seed noise is (STAT-001, -003, -004, -005, -007, -008).

**Systemic fix applied now:** `src/evaluation/benchmark_stats.py` (paired CI,
exact tests, Holm, chance recall, binomial alarm rates) and
`src/evaluation/exceedance_alarm.py`; the AGENTS.md statistical-claims rule
(architecture PR #9) makes CIs, Holm, chance levels, naive baselines and fresh
confirmation seeds mandatory. **Research question for the next recurrence:**
should `tests/test_review_ledger.py` refuse a `doc:` proof whose cited number
has no interval next to it?

## DD-05 Benchmark construct validity

**Shared cause:** The synthetic panel is both the test bed and the evidence. A
defect in it (STAT-002: collective never in OOT) or a benchmark that inherits
it (STAT-009) changes every conclusion, and nothing checks that each planted
type actually reaches the evaluated block.

**Systemic fix applied now:** a generator test that collective groups reach the
last months; every benchmark run records `population.n_anomalous_entities` per
type. **Research question for the next recurrence:** should each benchmark
refuse to report a type with fewer than 20 OOT entities, and should the
synthetic panel add multivariate-only anomalies (today every type is visible on
one or two columns, which favours marginal detectors such as ECOD and robust z)?

## DD-06 Meaning versus computation

**Shared cause:** A score was documented by what it is meant to say ("4.6 is
the 1% tail", "deviation from the entity's own history"), and the code
computed something that says it only in the easy case. FUS-010 failed under
correlation between detectors; FUS-014 failed on flat or short histories.
Both survived because no test checked the stated meaning on the hard case.

**Systemic fix applied now:** each such score has a test that states the
meaning as a measurable property on the hard case (calibrated tail mass under
correlation; a spike after a flat history; no z before 3 prior periods).
**Research question for the next recurrence:** should every docstring that
gives a score a probabilistic or statistical meaning name the test that
checks it, enforced by a lint over `src/`?

## DD-07 Decisions without a home

**Shared cause:** FUS-019 and FUS-020 are one gap seen from two sides. An
analyst decides something (this case is real, this pattern is benign) in the
dashboard or a spreadsheet, and the pipeline has no place that takes the
decision in, validates it and keeps it. The decision either never arrives
(a "Cerrado" status is not an outcome) or arrives once and is forgotten by the
next retrain.

**Systemic fix applied now:** one validated entry point for outcomes
(`tools/pattern_memory.py intake`), one append-only register for pattern
decisions with the reason and the person, and a per-run check against it
(Phase 8e). **Research question for the next recurrence:** should the dashboard
write the outcome and the pattern tag itself (ledger 15.5), so no step depends
on someone editing a spreadsheet by hand?

## DD-08 Unknown filled as normal

**Shared cause:** FUS-018 (no history) and FUS-021 (null denominator) fill "cannot compute" with the most
typical value of the column (0 for diffs, z and ratios), so the detectors read missing evidence as normal
evidence. In both cases the neutral fill was chosen to avoid learning a statistic from the data, which is a
good reason, and the cost was only visible once someone measured where the unknowns are.

**Systemic fix applied now:** measure the collision per run (`missing_zero_collision.md`) and the short-history
false-alarm rate (`--shapes` benchmark), and keep the own-history member as the mitigation for the first.
**Research question for the next recurrence:** does a missing indicator, or a model that handles missing values
natively, beat a neutral fill on the real panel under the planted-anomaly re-check? Until it does, no switch.

