# Pattern memory: learning from reviewed cases without forgetting patterns

Created: 2026-12-07. Code: `src/evaluation/pattern_registry.py`, `tools/pattern_memory.py`,
Phase 8e of `main.py`. Tests: `tests/test_pattern_registry.py`. Ledger rows 15.x, issues FUS-019 and FUS-020.

## The two questions

**If the model keeps finding the same pattern, can reviewed cases improve it? Is that a script?**
Two separate things, and only one of them is a script that changes the model.

1. *Labels*. Reviewed cases enter the model through gate 4.5 of the main run (`data/reviewed_labels/`).
   The gate authorises tuning or a supervised challenger only with at least 30 mature positive episodes from
   at least 10 entities and 2 origins. Labels never change a score. Before this work no script produced that
   file; now `python tools/pattern_memory.py intake <file>` does.
2. *Patterns*. A pattern with 3 or 12 confirmed cases is too few to train anything, and that is the common
   case. It can still be remembered and checked. That is the register.

**How do we avoid forgetting patterns found over time?** Software calls it a regression test (Breck et al.
2017, ML Test Score; Ribeiro et al. 2020, CheckList). In continual learning it is rehearsal of old cases
(McCloskey and Cohen 1989; Kirkpatrick et al. 2017). Here each decided pattern is stored as a signature
(variables, minimum share of the deviation, minimum robust z). Every run applies the signature to its own
out-of-time rows and reports whether the queue the agent sees still holds the matching entities.

## Flow

```
analyst closes a case ─► adds `resultado` (confirmado / descartado / indeterminado) and optionally `patron`
        │
        ▼
python tools/pattern_memory.py intake casos.xlsx      → data/reviewed_labels/reviewed_labels.csv (cumulative)
        │                                               + intake_log.jsonl (file hash, counts)
        ▼
python tools/pattern_memory.py candidates             → signatures Phase 8d found in the queue
python tools/pattern_memory.py register --name ... --status confirmed --variables a,b \
        --decided-by "Name" --reason "at least 15 characters of why"
        ▼
next main.py run: Phase 8c reads the labels (gate 4.5) · Phase 8e checks the register
        → reports/pattern_memory.md, pattern_memory.json, pattern_memory_leaks.csv
```

`intake` rules: `resultado` is required. The dashboard export has only the work status, and "Cerrado" means the
analyst finished, not that the case is an anomaly, so it is refused with that explanation. `indeterminado`
becomes an unknown label, never a negative. The same (entity, month) with two outcomes inside one file is
refused; a different outcome for a case already stored needs `--supersede` and is logged. The same file twice
is a no-op. Everything goes into one `reviewed_labels.csv` because a run reads one labels file: a new file
beside it would shadow the old one.

## What the check reports (per registered pattern, out-of-time window)

| Verdict | Meaning |
|---|---|
| held | at least 80% of the matching entities are in the queue |
| leaking | more matching entities fell below the cut; they are listed in `pattern_memory_leaks.csv` |
| absent | no entity matches in this window; says nothing about whether the model still detects it |
| benign | analysts cleared it; the column "in queue" shows how much of the queue it consumes |

Also: Wilson 95% interval on the capture, a "thin" flag under 5 matches, and `REGRESIÓN` when capture fell
by 0.2 or more since the previous run (`artifacts/pattern_memory_history.jsonl`), even above the threshold.
Patterns the dominance step found in the queue that match no registered signature are listed as new.

## The register

`artifacts/pattern_registry.jsonl`, append-only, each record hash-chained to the previous one. Status:
`confirmed`, `benign`, `watch`, `retired`. A change of status is a new record for the same id, with who and why.
An edited, removed or reordered line fails verification (`python tools/pattern_memory.py verify`). Signatures
only: it holds no entity identifier, so it can be shared. Back it up like any decision log
(`modeling_decisions.jsonl` is the sibling).

## Input drift (Phase 8f)

Every run stores 21 quantiles per numeric variable of its train block (`artifacts/drift_history.jsonl`; no rows,
no ids) and measures its own train block against the previous run's: PSI over the previous deciles (0.10
moderate, 0.25 shifted, Siddiqi 2006) and a KS-like distance. Output: `reports/drift_report.md`. Read it next to
`pattern_memory.md`: a pattern that leaks while its variables are `shifted` points at the window, not the
detector. Diagnostic only; it is not a gate. Limit: on discrete or mostly-constant variables (counts) the KS-like
distance is inflated by tied quantiles (a smoke run showed 0.72 next to PSI 0.08), so read PSI first.

## Why rehearsal is not built

In supervised continual learning, rehearsal replays old labelled examples so a new fit keeps them. Here the
detectors are unsupervised and trained on the bulk of the data as "normal". Putting confirmed anomalies back
into the train block would teach the forest and the VAE that they are normal, which is the opposite of the goal.
The right replay for this design is a check, not training data: the register's signatures every run, and once
enough episodes exist, a golden set of confirmed entities that each retrain must still queue (not built; needs
reviewed episodes first).

## What it cannot do

* It does not retrain anything and does not change a score, the queue or a default. Below 30 mature
  episodes the gate stays red and labels change nothing in the model.
* A leaking pattern is reported, not fixed. The remedies (a larger queue, the own-history lane, a second pass
  excluding a dominant pattern) are decisions for a person with a written reason.
* The signature is a marginal-deviation rule (same as Phase 8d). A pattern that only shows in the combination
  of variables has no crisp signature, and `register` takes the variables an analyst names, not a guess.
* Not yet: the dashboard export does not carry `resultado` or `patron` (ledger 15.5), so the analyst adds
  them. An active-learning lane that reorders the queue from feedback (Das et al. 2016) is deliberately not
  built: it would change what analysts see, and the project rule is no default switches before the real-data run.

## References

Breck et al. 2017, *The ML Test Score*. Ribeiro et al. 2020, *Beyond accuracy: behavioral testing of NLP
models with CheckList*. McCloskey and Cohen 1989, catastrophic interference. Kirkpatrick et al. 2017,
*Overcoming catastrophic forgetting in neural networks*. Das et al. 2016, *Incorporating expert feedback into
active anomaly discovery*. Siddiqui et al. 2018, *Feedback-guided anomaly discovery via online optimization*.
