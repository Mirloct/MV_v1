# Plan de actualización: dos etapas, memoria de revisión y capa agéntica

Fecha: 2026-12-14. Base: `main` c8bf1f8 (2026-12-07). Complementa el diagnóstico
"MV_v1: diagnóstico y plan hacia el flujo completo" y su sección de detalle por etapa.
Arquitectura: `docs/arquitectura_dos_etapas.md`.

## Qué cambia

1. **Dos etapas separadas.** La estadística (A) termina con dashboards y JSON sin depender
   de ningún agente. La agéntica (B) corre después, en su propia carpeta, con su propia
   credencial.
2. **El dashboard deja de esperar al agente.** Hoy `main` deja el dashboard "pendiente"
   hasta validar la respuesta del agente (ADR-001, `write_pending_dashboard`). Pasa a
   llenarse con el top 5% en cada corrida.
3. **Memoria de revisión.** Dos carpetas (`review_memory/descartados`,
   `review_memory/confirmados`) marcan los casos que vuelven a salir, con periodo de gracia
   y re-alerta por cambio material. Se aplica después de seleccionar, así no hay fuga hacia
   el modelo.
4. **Contrato JSON v3** con scores, drivers, criterios evaluados y estado de revisión.
5. **Catálogo de patrones y prompt genérico** para probar la etapa B.
6. **Etapa B con verificador determinístico y criticidad por regla**, para pasar de unos
   1000 casos al mes a una cola corta ordenada por lo que le importa al equipo.

## Orden de trabajo (un PR por bloque)

| PR | Bloque | Archivos | Depende de | Tamaño |
|---|---|---|---|---|
| 0 | Documentación y contratos | todo lo preparado en `/mnt/project-files/mv_v1/` (tabla de abajo) + ADR-002 + actualizar `execution_ml_agents_copilot.md` §1, runbook pasos 7 y 8, README "Cómo ejecutarlo", `.gitignore` | — | S |
| 1 | Ingesta y estandarización | lo descrito en el diagnóstico, secciones 1 y 2 | 0 | M |
| 2 | IF, VAE y selección única | combinador `stacked`, `fusion_cauchy`, `cascade`; `src/evaluation/selection.py`; reajuste del IF sin el bloque de calibración | 1 | M |
| 3 | Memoria de revisión | `src/review/memory.py` (listo), pruebas (listas), paso `06_review` en `main.py`, columnas de marca en ambos dashboards | 2 | S |
| 4 | Dashboards sin compuerta | retirar `write_pending_dashboard` de la fase 9b; dashboard analista desde el top 5%; dashboard de reportes nuevo | 3 | M |
| 5 | Export v3 y criterios | `src/evaluation/investigation_criteria.py`, `agent_export.py` a v3, seudónimos con HMAC, prueba del esquema | 3 | M |
| 6 | Etapa B | `agentic/run.py`, `agentic/verify.py`, `agentic/criticality.py`, salidas; mover `triage/*`, `triage_results.py`, `build_triaged_dashboard.py`, `validate_triage_results.py` a `agentic/`; pruebas de frontera en CI | 5 | M |
| 7 | Mes en sombra | correr B en paralelo a la revisión normal; medir precisión en los primeros 10, 50 y 100, pérdidas, abstenciones y estabilidad; calibrar cortes | 6 + un mes de revisiones | — |

## Archivos preparados y su destino en el repo

| Archivo preparado | Destino | Acción |
|---|---|---|
| `docs/arquitectura_dos_etapas.md` | `docs/arquitectura_dos_etapas.md` | nuevo |
| `docs/diagramas/*.svg` (4) | `docs/diagramas/` | nuevo |
| `docs/plan_actualizacion_2026-12.md` | `docs/plan_actualizacion_2026-12.md` | nuevo |
| `schemas/top5_investigation.schema.json` | `schemas/` | nuevo; reemplaza el esquema 2.0 que escribe `agent_export.py` |
| `schemas/agent_decision.schema.json` | `schemas/` | nuevo; reemplaza `triage/decision.schema.json` |
| `examples/top5_investigation.example.json` | `docs/examples/` | nuevo |
| `configs/review_memory.yaml` | `configs/` (o sección en `pipeline.yaml`) | nuevo |
| `configs/investigation_criteria.yaml` | `configs/` | nuevo, provisional |
| `review_memory/README.md` y 2 plantillas | `review_memory/` | nuevo |
| `src/review/memory.py` | `src/review/memory.py` (+ `__init__.py` vacío) | nuevo |
| `tests/test_review_memory.py` | `tests/` | nuevo, 5 pruebas pasan |
| `agentic/README.md` | `agentic/README.md` | nuevo |
| `agentic/prompts/patrones_investigacion.md` | `agentic/prompts/` | nuevo; reemplaza `triage/policy.template.json` como base de criterios |
| `agentic/prompts/prompt_triaje_generico.md` | `agentic/prompts/` | nuevo; reemplaza `triage/AGENT.md` para pruebas |

Archivos del repo que cambian de rol:

| Archivo actual | Cambio |
|---|---|
| `docs/wiki/ADR-001-ai-triage.md` | Queda como histórico; ADR-002 lo reemplaza: el dashboard ya no depende del agente |
| `docs/execution_ml_agents_copilot.md` | Sección 1 y 5 se reescriben con el flujo de dos etapas |
| `docs/runbook_despliegue_paso_a_paso.md` | Pasos 7 y 8 pasan a "Etapa B"; nuevo paso "Registrar revisiones en review_memory" |
| `triage/` | Se mueve a `agentic/legacy/` |
| `src/reporting/triaged_dashboard.py` | `write_pending_dashboard` se retira; `build_triaged_dashboard` pasa a `agentic/` como vista opcional |
| `src/evaluation/review_policy.py` | Se reemplaza por `src/evaluation/selection.py` |
| `.gitignore` | Agregar `review_memory/**` con excepción de `README.md` y `plantilla_*.csv`; agregar `agentic/salidas/` |

## Fuga de datos: qué se garantiza

- La memoria de revisión no entra al ajuste, al tuneo, a la calibración ni al umbral. Se
  aplica después de la selección y solo agrega columnas
  (`test_no_toca_scores_ni_filas`).
- No se sacan del entrenamiento los casos revisados. Sacarlos cambiaría la distribución
  "normal" que aprende el modelo usando información del futuro (el resultado de la
  revisión), que es justo la fuga que quieres evitar.
- `data/reviewed_labels/` y la compuerta 4.5 siguen aparte: son para un posible modelo
  supervisado futuro, con su propio control de madurez temporal. No se mezclan.
- Ocultar un descartado en gracia solo cambia lo que se muestra. El JSON lo conserva con
  `hidden_in_dashboard = true`, y no se reemplaza por el siguiente caso de la cola.

## Pruebas nuevas en CI

1. `main.py` y `src/` no importan `agentic` ni librerías de LLM.
2. El top 5% y los scores son idénticos con y sin `review_memory/`.
3. El JSON exportado valida contra el esquema v3 en una corrida sintética de 500 × 13.
4. El verificador de la etapa B rechaza referencias inexistentes, cifras distintas y casos
   faltantes o extra (con respuestas de prueba, sin llamar a un LLM).

## Decisiones que necesito de ti

1. **Gracia:** 1 mes contado desde la fecha de revisión, ¿o desde el último mes revisado?
2. **Descartados en gracia:** ¿mostrar con marca (lo que recomiendo) u ocultar?
3. **Re-alerta:** ¿un descartado en gracia vuelve a mostrarse si cambia de forma material?
4. **Combinador:** tu flujo es VAE con el indicador del IF (`stacked`). En la validación del
   7 de diciembre, IF solo tuvo más recall que la fusión. ¿Lo dejo como default y reporto
   la comparación en cada corrida?
5. **Carril de patrones** (`pattern_lane_share = 0.1`): ¿queda encendido?
6. **Carpetas:** ¿te sirven CSV o Excel con `id_entidad`, `periodo`, `fecha_revision`? ¿El
   ID es `codclavepartycli`?
7. **Etapa B:** ¿dónde corre (Copilot Studio como hoy, o un script con API key fuera del
   repo)? ¿Cuántos casos al mes pueden revisar los investigadores? Con eso fijo el tamaño
   de la cola depurada.
8. **Columnas reales** para los criterios (abonos, haberes, depositantes en listas, cargos,
   saldo medio), o el datasheet donde están.
