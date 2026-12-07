> **EJEMPLO SINTÉTICO.** Generado por `python main.py --quick --no-suite` (500 personas × 13 meses del generador, semilla 42) el 2026-12-07. Ilustra el formato; ningún número describe el mart real ni fraude real.

# Datasheet — panel sintético, corrida `4ebc112710e2`

Formato: Gebru et al., *Datasheets for Datasets*, CACM 64(12), 2021. Los números se miden sobre el panel que modeló esta corrida; lo que solo el dueño puede responder figura como pendiente.

## Motivación

- Panel sintético del generador del proyecto: ensayo del pipeline y medición de mecanismos con verdad de terreno. **No** es evidencia de detección de fraude real.
- Diseño del generador: `docs/datasheets/datasheet_synthetic_generator.md`.

## Composición (medida en esta corrida)

- Una fila = una persona (`entity_id`) × un periodo (`period`).
- 6500 filas, 22 columnas, 500 personas, 13 periodos.
- Ventana: 2025-06-01 00:00:00 a 2026-06-01 00:00:00.
- Filas por periodo: mín 500, máx 500; claves duplicadas: 0; panel balanceado: sí.

## Proceso de recolección

- Generado por `src.data.synthetic.generate_synthetic_panel` el 2026-12-07T14:23:08: semilla 42, 500 personas × 13 periodos (6500 filas).

## Preprocesamiento antes del modelo

- Filtro de cero exacto: 0 de 6500 filas excluidas (umbral 0.900).
- Columnas fuera del modelo: `entity_id` (clave), `period` (clave).

## Faltantes por variable

El pipeline imputa cero sin indicador; una variable MNAR necesita su consecuencia escrita. Mecanismo declarado por el generador.

| Variable | Tipo | Rol | Faltantes | Ceros (de observados) | Únicos | Mecanismo |
|---|---|---|---|---|---|---|
| `entity_id` | str | clave | 0.00% | — | 500 | sin faltantes |
| `period` | datetime64[us] | clave | 0.00% | — | 13 | sin faltantes |
| `age` | int64 | variable | 0.00% | 0.00% | 67 | sin faltantes |
| `tenure_months` | int64 | variable | 0.00% | 0.00% | 252 | sin faltantes |
| `region` | str | variable | 0.00% | — | 10 | sin faltantes |
| `segment` | str | variable | 0.00% | — | 4 | sin faltantes |
| `employment_status` | str | variable | 0.00% | — | 5 | sin faltantes |
| `marital_status` | str | variable | 0.00% | — | 4 | sin faltantes |
| `product_type` | str | variable | 0.00% | — | 10 | sin faltantes |
| `transaction_channel` | str | variable | 0.00% | — | 11 | sin faltantes |
| `is_digital_active` | bool | variable | 0.00% | — | 2 | sin faltantes |
| `income` | float64 | variable | 1.85% | 0.00% | 6380 | MNAR: 1% base, +15% sobre el p95 de la propia columna |
| `account_balance` | float64 | variable | 1.58% | 0.00% | 6397 | MNAR: 1% base, +15% sobre el p95 de la propia columna |
| `monthly_transactions_amount` | float64 | variable | 0.00% | 0.00% | 6500 | sin faltantes |
| `monthly_transactions_count` | int64 | variable | 0.00% | 0.00% | 41 | sin faltantes |
| `avg_transaction_amount` | float64 | variable | 0.00% | 0.00% | 6500 | sin faltantes |
| `withdrawal_amount` | float64 | variable | 0.00% | 0.00% | 6500 | sin faltantes |
| `credit_score` | float64 | variable | 1.80% | 0.00% | 357 | MCAR 2% |
| `overdraft_count` | int64 | variable | 0.00% | 72.60% | 10 | sin faltantes |
| `num_products` | int64 | variable | 0.00% | 0.00% | 6 | sin faltantes |
| `days_since_last_login` | float64 | variable | 1.66% | 7.71% | 118 | MCAR 2% |
| `customer_satisfaction_score` | float64 | variable | 1.92% | 0.00% | 10 | MCAR 2% |

## Etiquetas y su procedencia

- Etiquetas revisadas: estado `no_labels_file`, fuente `—`. Una persona no listada no es un negativo.
- Verdad de terreno del generador: 146 filas anómalas (collective 50, contextual 32, global 32, local 32). Solo evaluación, nunca tuning.

## Usos

- Previsto: priorizar personas para revisión humana (ver `model_card.md`, mismas listas de uso).
- Fuera de alcance: veredicto de fraude, sanción automática, tasas operativas a partir de anomalías plantadas, publicar filas individuales.

## Mantenimiento

- Dueño: este repositorio. Un cambio del generador actualiza `docs/datasheets/datasheet_synthetic_generator.md`.
