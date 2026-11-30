# Datasheet — synthetic banking panel (`src/data/synthetic.py`)

Format: Gebru et al., *Datasheets for Datasets*, CACM 64(12), 2021.
Data sources / inputs: `src/data/synthetic.py` (constants and docstrings quoted below),
`docs/wiki/recurrence-log.md` (DD-05), `docs/statistical_audit_2026-11-30.md` §5.
Created: 2026-11-30. Update this sheet in the same PR as any generator change.

## 1. Motivation
Development and testing panel. It lets the pipeline run end to end without real data,
and it carries hidden ground truth so mechanisms can be measured. It is **not**
evidence of detection quality on real fraud: planted types test sensitivity to the
types defined here only.

## 2. Composition
- One row = one synthetic person (`entity_id`) × one month (`period`, first of month).
- Size: `generate_synthetic_panel(n_individuals=100_000, n_periods=10, seed=42)` by
  default; `main.py --quick` uses 500 × 13 (`_QUICK` in `main.py`).
- Periods end at the fixed anchor `2026-06-01` (not wall-clock), so output is a pure
  function of `(n_individuals, n_periods, seed)` and the anomaly fractions.
- Variables: demographics (`age`, `region`, `segment`, `employment_status`,
  `marital_status`), product (`product_type`, `num_products`, `tenure_months`),
  behaviour (`transaction_channel`, `is_digital_active`, `days_since_last_login`),
  money (`income`, `account_balance`, `monthly_transactions_amount`,
  `monthly_transactions_count`, `withdrawal_amount`), derived (`avg_transaction_amount`,
  `credit_score`, `overdraft_count`, `customer_satisfaction_score`).
- Panel dynamics: each monetary variable splits its dispersion into a persistent
  entity part and a monthly part (e.g. balance σ 0.72 entity / 0.35 month), and channel
  stickiness is 0.75.
- Categorical vocabularies follow a Zipf law (s = 1.3), with an explicit rare tail
  below 0.05% of rows.

## 3. Collection process
Generated, not collected. The labels go to a separate `ground_truth.parquet`/`.csv`.
The panel carries no labels, and a provenance marker keeps synthetic runs out of
official artifacts.

## 4. Planted anomaly types and their visibility (DD-05)

Each type is planted at 0.5% of rows by default (`frac_*`).

| Type | How it is planted | Where it is visible | Detectors expected to see it |
|---|---|---|---|
| global | `account_balance` set to ≥ max(20× p99.9, 1.5× observed max) × U(1, 5) | One column, marginally extreme | Any marginal detector (IF, ECOD, robust z) |
| local | Value ≥ 6× the entity's own mean, drawn inside the population's [p2, p95] band | Only against the entity's own history | Needs within-entity features (off by default, R-11); near chance otherwise |
| contextual | December-sized `withdrawal_amount` in a non-December month | Only given the month | Needs month-aware features; near chance otherwise |
| collective | 20–50 entities post a near-identical `monthly_transactions_amount` spike in the same month | Only as a synchronised set | Not visible row by row; groups spread over all periods (STAT-002 fix) |

Construct-validity limit (DD-05): every type is visible on one or two columns, which
favours marginal detectors. No multivariate-only type exists yet, so this panel cannot
rank multivariate detectors (VAE) fairly against marginal ones.

The per-run default check (`real_data_default_check.json`) plants its own types
(global, local, dependency, clustered) into whichever panel is loaded. Its recall
table, next to chance, is reproduced in each run's `model_card.md`.

## 5. Missingness (planted last; anomalies are never nulled)
- MCAR at 2%: `customer_satisfaction_score`, `days_since_last_login`, `credit_score`
  (stored as nullable integers).
- MNAR: `account_balance`, `income`. Values above the column's 95th percentile go
  missing at `base + 0.15` (simulates redaction of large balances).
- Labelled anomaly rows are protected from both mechanisms, so the oracle stays
  learnable.

## 6. Known biases and limits
- Temporal drift is planted on purpose. A "digital-first" regime starts at month 6:
  `is_digital_active` rises from p 0.30 to 0.65, ramps over 3 months and caps at 85%
  adoption.
- Fat-tail organic shocks exist and are deliberately **unlabelled**. Global anomalies
  are kept above them by the headroom term.
- Results on this panel establish mechanism, never operational rates
  (AGENTS.md, "Statistical claims").

## 7. Labels
Exact ground truth by construction. It is used only for offline evaluation, never for
tuning (CONTEXT.md).

## 8. Uses
Development, tests, benchmarks (`tools/*_benchmark.py`) and examples. Out of scope:
any claim about real fraud rates, and calibrating thresholds for production.

## 9. Maintenance
Owner: this repository. A generator change updates this sheet and re-runs the
benchmarks whose conclusions depend on it (recurrence log P-13).
