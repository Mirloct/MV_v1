> **EJEMPLO SINTÉTICO.** Generado por `python main.py --quick --no-suite` (500 personas × 13 meses del generador, semilla 42) el 2026-12-07. Ilustra el formato; ningún número describe el mart real ni fraude real.

# Model card — corrida `4ebc112710e2`

Formato: Mitchell et al., *Model Cards for Model Reporting*, FAT* 2019. Todos los valores provienen de artefactos de esta corrida.

## Detalles del modelo

- Corrida: `4ebc112710e2`, generada 2026-12-07T14:23:07.
- Entregable: cola P95 por persona del modelo `fusion` sobre el bloque OOT.
- Modelos: fusion, iforest, vae.
- Preprocesamiento: transformación `yeo-johnson`, vista IF `untransformed`, umbral `pot`.

## Uso previsto

- Priorizar personas para revisión humana (cola de triaje) dentro de la capacidad P95.
- Una puntuación alta significa *inusual frente a la historia y a la población*, no *fraude*: la decisión es siempre del analista.

## Usos fuera de alcance

- Usarlo como veredicto de fraude, sanción, bloqueo automático o calificación de personas.
- Comparar percentiles entre corridas con distinta población OOT (segunda pasada, otro mart).
- Aplicarlo a datos fuera de la ventana y del esquema descritos abajo sin reentrenar.
- Leer las anomalías sintéticas plantadas como tasa operativa de detección de fraude real.

## Datos y partición

- Datos sintéticos (generador del proyecto): 6500 filas, 500 personas, 13 periodos, 62 variables de modelo.
- Partición cronológica: train=2025-06-01..2025-10-01 (2500 rows) | val=2025-11-01..2025-12-01 (1000 rows) | test=2026-01-01..2026-03-01 (1500 rows) | oot=2026-04-01..2026-06-01 (1500 rows).
- Filas: entrenamiento 2500, validación 1000, prueba 1500, OOT 1500 (periodo OOT 2026-04-01, 2026-05-01, 2026-06-01).
- Ficha de datos de esta corrida (Gebru et al. 2021): `datasheet.md`. Diseño: `docs/datasheets/`.

## Métricas frente al azar y a una línea base

Recall por tipo de anomalía plantada (cola P95), azar = cuota de la cola. 10 plantaciones. Celdas: media e IC 95% (t sobre plantaciones, sin ajuste por multiplicidad); `*` = el IC de (recall − azar) queda por encima de cero.

| Brazo | Azar | global | local | dependency | clustered | PR-AUC entidad |
|---|---|---|---|---|---|---|
| iforest_untransformed | 0.050 | 0.275* [0.177, 0.373] | 0.075 [0.031, 0.119] | 0.042 [0.010, 0.073] | 0.058 [0.018, 0.099] | 0.081 |
| iforest_shared | 0.050 | 0.225* [0.145, 0.305] | 0.075 [0.023, 0.127] | 0.067 [0.012, 0.121] | 0.192* [0.079, 0.304] | 0.087 |
| ecod | 0.050 | 0.158* [0.087, 0.230] | 0.092 [0.039, 0.144] | 0.042 [-0.000, 0.084] | 0.258* [0.187, 0.330] | 0.084 |
| vae | 0.050 | 0.342* [0.260, 0.423] | 0.083 [0.027, 0.140] | 0.075 [0.031, 0.119] | 0.067 [0.005, 0.128] | 0.066 |
| fusion_mean | 0.051 | 0.375* [0.277, 0.473] | 0.083 [0.035, 0.132] | 0.067 [0.012, 0.121] | 0.100 [0.008, 0.192] | 0.096 |
| fusion_max | 0.051 | 0.300* [0.220, 0.380] | 0.083 [0.035, 0.132] | 0.025 [-0.004, 0.054] | 0.083 [0.044, 0.123] | 0.079 |
| fusion_fisher | 0.050 | 0.408* [0.317, 0.499] | 0.092 [0.039, 0.144] | 0.050 [0.008, 0.092] | 0.083 [0.009, 0.158] | 0.093 |
| fusion_cauchy | 0.050 | 0.367* [0.297, 0.437] | 0.083 [0.035, 0.132] | 0.033 [0.003, 0.064] | 0.075 [0.041, 0.109] | 0.080 |

Comparación de detectores (base: this run's labels): recomienda `ecod`. ECOD entity PR-AUC is higher than the VAE's, 95% CI of VAE−ECOD -0.601 to -0.407.

## Puntos ciegos conocidos

Tipos con recall <= 2x el azar (indistinguibles de una cola aleatoria):
- `iforest_untransformed`: clustered, dependency, local
- `iforest_shared`: dependency, local
- `ecod`: dependency, local
- `vae`: clustered, dependency, local
- `fusion_mean`: clustered, dependency, local
- `fusion_max`: clustered, dependency, local
- `fusion_fisher`: clustered, dependency, local
- `fusion_cauchy`: clustered, dependency, local
- Contextual: not tested (no seasonal column configured).
- Límite: Planted anomalies test sensitivity to the anomaly types defined here, not detection of real fraud.

## Deriva (drift)

- `iforest`: ok (cuota OOT sobre P95 de validación 0.071, esperado 0.050, intervalo de no-alarma 0.043–0.116, 500 filas efectivas).
- `vae`: ok (cuota OOT sobre P95 de validación 0.105, esperado 0.050, intervalo de no-alarma 0.070–0.155, 500 filas efectivas).
- Dominancia de patrón en la cola: tail_driven. the largest pattern (96% of the queue) also appears with independent blocks of numeric columns permuted (null max 92%): it is the tail of its signature variables, i.e. global extremes, not a joint pattern. Do not exclude it. (largest crisp pattern holds 96% of the queue (threshold 50%; signature mass 93%); signature: monthly_transactions_amount (x4.0), avg_transaction_amount (x3.7), days_since_last_login (x0.2))

## Procedencia de etiquetas

- Etiquetas revisadas: no_labels_file; fuente —.
- Verdad de terreno sintética: solo para evaluación del mecanismo, nunca para tuning.

## Estado de la verificación de defaults

- `iforest_numeric_view`: keep (referencia `iforest_untransformed`). No arm beats iforest_untransformed by >= 0.02 macro recall with a CI above zero and Holm p < 0.05.
- `second_detector`: keep (referencia `vae`). No arm beats vae by >= 0.02 macro recall with a CI above zero and Holm p < 0.05.
- `fusion_rule`: keep (referencia `fusion_cauchy`). No arm beats fusion_cauchy by >= 0.02 macro recall with a CI above zero and Holm p < 0.05.
- `fusion_vs_single_detector`: keep (referencia `fusion_cauchy`). No arm beats fusion_cauchy by >= 0.02 macro recall with a CI above zero and Holm p < 0.05.
- Regla de fusión: keep `cauchy` (evidencia label_free). esta corrida no tiene etiquetas revisadas (ver Phase 5b / compuerta 4.5)

## Estado de la evidencia

**Evidencia de despliegue: PENDIENTE.** Las métricas de esta tarjeta no describen el desempeño en el mart real hasta que estos puntos estén hechos.

| Evidencia | Estado |
|---|---|
| Chequeo plantado en datos reales (9.8) | pendiente: esta corrida es sintética (ledger 9.8 sigue abierto) |
| Resultado con etiquetas revisadas (compuerta 4.5) | pendiente: etiquetas `no_labels_file`, la compuerta 4.5 no autoriza |
| Datasheet de esta corrida | hecho |
| Ficha del mart llenada por su dueño (10.4) | no aplica (panel sintético; ficha del generador en `docs/datasheets/`) |

## Consideraciones éticas y advertencias

- La cola concentra atención humana: un patrón dominante puede ocultar otros (ver dominancia).
- Un falso positivo expone a una persona a revisión; la justificación del analista es obligatoria.
- Ningún default se cambia automáticamente: un cambio es una recomendación con su evidencia.
