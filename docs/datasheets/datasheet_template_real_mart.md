# Datasheet — real input mart (template)

Format: Gebru et al., *Datasheets for Datasets*, Communications of the ACM 64(12), 2021.
Data sources / inputs: to be filled by the mart owner. Created: 2026-11-30.
Fill one copy per mart version (`datasheet_real_mart_<yyyymm>.md`) and link it from
the run's `model_card.md` section "Datos y partición". Answer every question. Write
"unknown" rather than leaving a blank, because an unknown is a finding.

## 1. Motivation
- Why was the mart built, and by whom? Who funds/owns it?
- What decision does this pipeline support with it (triage queue, not a fraud verdict)?

## 2. Composition
- What is one row? (Expected: one person × one month.)
- **Keys.** Entity column: ____ (declare as `data.entity_column`). Time column and
  format: ____ (declare as `data.time_column`; e.g. `codmes`, `yyyyMM`).
- Number of persons, months, rows; first and last period.
- Variables: name, type, unit (currency, cents vs units), source system, definition.
  Mark identification-only columns (`data.identification_columns`).
- **Identity-document type.** Column: ____ (declare as `data.document_type_column`).
  Codebook (Pablo, 2026-12-05): 1 DNI, 2 carnet de identidad, 3 carnet de
  extranjería, 4 pasaporte, 5 libreta tributaria, 6 RUC, **7 and L fictitious
  identifiers**, **a and b the CI and DNI of a guardian or representative** (not
  the holder's own document). It is a nominal code, read as text, never a number.
  Record the share of entities with 7/L and with a/b: their monthly history may
  not be one identified person's (`src/data/document_type.py`).
- Is anything in the mart a label or a consequence of a past alert (feedback loop)?
- Known gaps: months missing, systems migrated, products added/removed.

## 3. Collection process
- Source systems and extraction query/version; collection window; refresh cadence.
- Point-in-time correctness: is each month's value what was known *at that month*
  (no back-filled corrections)? If not, which columns are revised later?

## 4. Preprocessing upstream of this repo
- Filters, aggregations, deduplication, currency conversion, winsorisation, imputation
  applied before delivery. Which rows are excluded and why?

## 5. Missingness
- Per variable: missing rate, and the mechanism with evidence: MCAR, MAR (on what), or
  MNAR (e.g. redacted large balances). The pipeline imputes zero without an indicator
  (owner decision, `docs/decisiones_de_modelado.md`), so an MNAR variable needs a
  stated consequence here.
- Is zero a real value, a placeholder for missing, or both?

## 6. Known biases and limits
- Populations under- or over-represented (segments, regions, channels, new customers).
- Variables whose meaning changed over time (definition, product rules, policy).
- Expected seasonality (e.g. December) and how it shows in the data.

## 7. Labels (if any)
- Source of reviewed labels, who adjudicates, delay from event to label, which alerts
  were reviewed (selection by past alert policy, modelling review R-07).

## 8. Uses
- Approved uses; uses that are out of scope (the same list as the model card).
- Personal data: legal basis, retention, who may see row-level outputs. Never commit
  raw rows to GitHub (AGENTS.md).

## 9. Maintenance
- Owner and contact for questions; how schema changes are announced; versioning.
- Drift-relevant changes since the previous version (re-run `tests/test_source_drift_contracts.py`
  scenarios mentally against them: renamed keys, new columns, dtype changes, unit changes).
