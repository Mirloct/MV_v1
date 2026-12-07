# Example: model card and datasheet from a synthetic quick run

**Synthetic data only.** Rendered by `python main.py --quick --no-suite` on 2026-12-07
(generator panel, 500 persons × 13 months, seed 42, run `4ebc112710e2`). It shows what
every run writes to `artifacts/reports/`, so a reader can see the format without running
the pipeline. No number here describes the real mart or real fraud: the real-data run
(ledger 9.8) has not happened, and the card says so in "Estado de la evidencia".

| File | What it is |
|---|---|
| `model_card.md` | Mitchell et al. 2019 card: intended and out-of-scope use, data, recall with 95% CIs next to chance, blind spots, drift, label provenance, default checks, evidence status |
| `datasheet.md` | Gebru et al. 2021 sheet measured on the panel the run modelled |
| `real_data_default_check.md` | The planted-anomaly re-check the card's metrics come from |
| `figures/default_check_recall_capacity.png` | Recall at queue capacity per arm, band over plantings |
| `figures/default_check_forest_*.png` | Forest plots of the paired contrasts behind each default decision (Holm p) |
| `figures/alert_rate_by_month_iforest.png` | Realised vs target alert rate per OOT month |

Regenerate after a change to the card or sheet format: run the command above and copy
those files here. Do not copy outputs of a real-data run into the repository.
