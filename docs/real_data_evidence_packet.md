# Real-data evidence packet (isolated environment)

Created: 2026-11-30. Owner: standards review thread. No personal data.

The real panel lives in an isolated production environment that development cannot
reach. Every default in this repository is a hypothesis to re-check on that data
(AGENTS.md rule 9), so the re-check and its review happen there. This tool runs the
pipeline, gathers the diagnostics, removes identifiers and writes a prompt for an
independent Claude instance in that environment to evaluate the results.

## Use

Operator steps, exit codes and the decision step are in the runbook,
[section 6 of the execution manual](execution_ml_agents_copilot.md). `build` and `scan` also
print them as `next_steps` for the outcome they had.

```
# 1. Run the pipeline on the real panel (artifacts/data/data.csv) and build the packet.
python tools/real_data_evidence_packet.py build --run
#    Extra main.py flags go after --, for example reviewed labels:
python tools/real_data_evidence_packet.py build --run -- --labels-path reviewed.xlsx

# 2. Give artifacts/evidence_packet/<stamp>/PROMPT.md to the Claude instance there.
#    It writes results/EVAL_RESULTS.md and results/eval_results.json.

# 3. Before anything leaves the environment:
python tools/real_data_evidence_packet.py scan artifacts/evidence_packet/<stamp>/results
```

`build` without `--run` packages an existing run. Exit codes: `0` packet built and all
core diagnostics present; `1` built, but the run failed or a core diagnostic is missing
(named in `missing_expected`); `2` refused, an identifier survived redaction.

## What the packet holds

| File | Answers |
|---|---|
| `evidence/reports/real_data_default_check.{json,md}` | Ledger 9.8: planted anomalies in a copy of the real validation block. Decisions: IF numeric view, VAE vs ECOD, and in fusion runs the fusion rule and fusion vs each single detector |
| `evidence/reports/fusion_rule_review.{json,md}` | Fusion rule re-check: label-free diagnostics, and paired bootstrap comparisons when gate 4.5 authorises reviewed labels |
| `evidence/reports/detector_comparison.{json,md}` | VAE vs ECOD vs IF: drift, agreement, queue overlap, labelled metrics when labels exist |
| `evidence/reports/pattern_dominance_*.{json,md}` | Whether one pattern saturates a queue |
| `evidence/reports/anomaly_report.md`, `model_documentation.md`, `model_card.md` (when the run writes one) | Run parameters, including the drift verdict per detector (`oot_exceedance_verdict`) |
| `evidence/reports/datasheet.md`, `datasheet.json` | Measured composition of the mart (rows, persons, months, window, key integrity, per-column type, missing rate, zero share). Aggregates and column names only; the owner uses it to fill ledger 10.4 |
| `evidence/modeling_decisions.{jsonl,md}`, `evidence/logs/run_events.jsonl` | Decisions taken in the run and lifecycle events |
| `evidence/logs/execution_warnings.log` | WARNING, ERROR and CRITICAL lines only |
| `manifest.json` | Commit, dirty flag, versions, config, SHA-256 of every file, redaction counts, leak-scan result |
| `PROMPT.md` | The reviewer's instructions, filled with this packet's facts |

Not copied, by design: spreadsheets, dashboards, figures, diversified-queue CSVs,
models, the agent package and the data. They are row-level or cannot be scanned.

## How identifiers are removed

* The values of the entity column, `data.identification_columns`,
  `dashboard.identity_columns`, `--extra-sensitive-columns`, and any column whose name
  looks like an identifier (nombre, dni, ruc, cuenta, email, ...) are sensitive tokens.
  Purely numeric values shorter than 6 digits are skipped so counts and periods survive.
* Each token found in a copied file, as text or as a JSON number, becomes `ID_<hash>`, a
  SHA-256 keyed with a per-packet secret that is never written. The same entity has the
  same pseudonym within a packet and a different one in the next packet.
* E-mail addresses and home-directory paths are removed.
* The whole packet, manifest included, is scanned again. Any token, e-mail, home path or
  non-text file left makes `build` stop with exit 2 and the packet is not zipped.

Limit: a name typed into a free-text field of a non-identifier column is not a known
token. The prompt therefore forbids row-level content in the results, and `scan` must be
run on whatever leaves.

## Review rules given to the reviewer

The prompt states them in full. In short: change nothing; aggregates only, cells under
10 entities suppressed; every number cites its file; a switch needs a 95% CI above zero,
Holm p < 0.05, a gain of at least 0.02 and an arm above chance; and reviewed labels on
audited cases outrank planted anomalies, which outrank label-free agreement.

## Validation (2026-11-30)

* `tests/test_evidence_packet.py` (13 tests): allowlist, redaction of text, JSON strings
  and JSON numbers, compound identifiers, e-mail and path removal, keyed pseudonyms,
  manifest hashes, a forced leak that stops the packet, the scan CLI, refused flags, and
  a missing panel that stops instead of generating one. Each guard was mutated and a
  test failed.
* End to end on a 1,500-entity synthetic panel: `build --run` ran the pipeline and built
  a 16-file packet. Every entity id was replaced (225 replacements) and the leak scan
  came back clean.
