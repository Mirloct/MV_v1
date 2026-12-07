> **EJEMPLO SINTÉTICO.** Generado por `python main.py --quick --no-suite` (500 personas × 13 meses del generador, semilla 42) el 2026-12-07. Ilustra el formato; ningún número describe el mart real ni fraude real.

# Re-check of defaults on this run's data (planted anomalies)

_Planted anomalies test sensitivity to the anomaly types defined here, not detection of real fraud._ 10 plantings, 12 entities per type; contextual: not tested (no seasonal column configured).

**iforest_numeric_view: KEEP** (current: iforest_untransformed). No arm beats iforest_untransformed by >= 0.02 macro recall with a CI above zero and Holm p < 0.05.
Power: smallest detectable macro-recall difference at 80% power = 0.094 (n = 10 plantings; practical margin 0.02). **Underpowered:** With this n, only differences of about 0.094 or more are detectable at 80% power; a real gain of 0.02 could go unseen, so 'keep' here means 'not enough evidence'.

**second_detector: KEEP** (current: vae). No arm beats vae by >= 0.02 macro recall with a CI above zero and Holm p < 0.05.
Power: smallest detectable macro-recall difference at 80% power = 0.073 (n = 10 plantings; practical margin 0.02). **Underpowered:** With this n, only differences of about 0.073 or more are detectable at 80% power; a real gain of 0.02 could go unseen, so 'keep' here means 'not enough evidence'.

**fusion_rule: KEEP** (current: fusion_cauchy). No arm beats fusion_cauchy by >= 0.02 macro recall with a CI above zero and Holm p < 0.05.
Power: smallest detectable macro-recall difference at 80% power = 0.067 (n = 10 plantings; practical margin 0.02). **Underpowered:** With this n, only differences of about 0.067 or more are detectable at 80% power; a real gain of 0.02 could go unseen, so 'keep' here means 'not enough evidence'.

**fusion_vs_single_detector: KEEP** (current: fusion_cauchy). No arm beats fusion_cauchy by >= 0.02 macro recall with a CI above zero and Holm p < 0.05.
Power: smallest detectable macro-recall difference at 80% power = 0.062 (n = 10 plantings; practical margin 0.02). **Underpowered:** With this n, only differences of about 0.062 or more are detectable at 80% power; a real gain of 0.02 could go unseen, so 'keep' here means 'not enough evidence'.

| Arm | Macro recall | global | local | dependency | clustered | Entity PR-AUC | Chance |
|---|---|---|---|---|---|---|---|
| iforest_untransformed | 0.112 | 0.28 | 0.07 | 0.04 | 0.06 | 0.081 | 0.05 |
| iforest_shared | 0.140 | 0.23 | 0.07 | 0.07 | 0.19 | 0.087 | 0.05 |
| ecod | 0.137 | 0.16 | 0.09 | 0.04 | 0.26 | 0.084 | 0.05 |
| vae | 0.142 | 0.34 | 0.08 | 0.07 | 0.07 | 0.066 | 0.05 |
| fusion_mean | 0.156 | 0.38 | 0.08 | 0.07 | 0.10 | 0.096 | 0.05 |
| fusion_max | 0.123 | 0.30 | 0.08 | 0.03 | 0.08 | 0.079 | 0.05 |
| fusion_fisher | 0.158 | 0.41 | 0.09 | 0.05 | 0.08 | 0.093 | 0.05 |
| fusion_cauchy | 0.140 | 0.37 | 0.08 | 0.03 | 0.07 | 0.080 | 0.05 |

## Figures

- [Default re-check: recall at queue capacity (planted anomalies)](figures/default_check_recall_capacity.png)
- [Default re-check: iforest_numeric_view paired contrasts](figures/default_check_forest_iforest_numeric_view.png)
- [Default re-check: second_detector paired contrasts](figures/default_check_forest_second_detector.png)
- [Default re-check: fusion_rule paired contrasts](figures/default_check_forest_fusion_rule.png)
- [Default re-check: fusion_vs_single_detector paired contrasts](figures/default_check_forest_fusion_vs_single_detector.png)
