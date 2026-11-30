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
| P-06 | User-facing labels drift from the data they describe | FUS-007, FUS-011 | 2 | [DD-03](#dd-03-static-chrome-over-dynamic-content) |
| P-07 | Complexity ratchet rejects inline feature growth | FUS-008 | 1 | — |
| P-08 | Asynchronous UI updates race with browser assertions | FUS-009 | 1 | — |
| P-09 | A documented statistical meaning that the computation does not have | FUS-010 | 1 | — |
| P-10 | Fixed pixel minimums in responsive layouts | FUS-012 | 1 | — |
| P-11 | A default chosen on one benchmark that another benchmark (or the real data) contradicts | FUS-013 | 1 | — |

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
