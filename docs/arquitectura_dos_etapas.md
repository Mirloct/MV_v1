# Arquitectura de MV_v1 en dos etapas

Fecha: 2026-12-14. Base: `main` c8bf1f8. Reemplaza el flujo de
`docs/execution_ml_agents_copilot.md` (sección 1) y la decisión de publicación de
`docs/wiki/ADR-001-ai-triage.md`.

## Resumen

El proyecto tiene dos etapas que no se mezclan:

- **Etapa A, estadística y matemática.** Ingesta, estandarización, Isolation Forest, VAE
  sobre el indicador del IF, selección del top 5%, cruce con la memoria de revisión,
  dashboard analista, dashboard de reportes y exportación del JSON. Sin LLM, sin API key,
  sin red. Los dashboards se generan siempre, sin esperar a ningún agente.
- **Etapa B, agéntica.** Corre después, fuera del flujo de modelamiento. Lee el JSON, aplica
  el catálogo de patrones con un LLM y entrega una cola depurada por criticidad.

Lo que cambia frente a hoy: en `main` el dashboard analista queda "pendiente" hasta que el
agente responde (`write_pending_dashboard`, ADR-001). Con esta arquitectura el dashboard se
llena con el top 5% en cada corrida y la decisión del agente pasa a ser una columna opcional.

## Vista general

```mermaid
flowchart LR
    subgraph A[Etapa A: estadística, sin LLM]
        A1[1 Ingesta] --> A2[2 Estandarización]
        A2 --> A3[3 Isolation Forest]
        A3 --> A4[4 VAE con el indicador del IF]
        A4 --> A5["5 Top 5% por entidad"]
        A5 --> A6[6 Memoria de revisión]
        A6 --> A7[7 Dashboard analista]
        A6 --> A8[8 Dashboard de reportes]
        A6 --> A9["9 JSON top 5% + manifiesto"]
    end
    RM[(review_memory/ descartados y confirmados)] --> A6
    A9 ==>|contrato v3| B0
    subgraph B[Etapa B: agéntica, fuera del modelamiento]
        B0[Verificar paquete] --> B2[LLM con catálogo de patrones]
        B2 --> B3[Verificador determinístico]
        B3 --> B4[Criticidad por regla]
        B4 --> B5[Cola depurada]
    end
    B5 --> H[Investigadores]
    H -->|descartado o confirmado| RM
```

## Etapa A en detalle

```mermaid
flowchart TD
    I[(Panel persona-mes CSV o Parquet)] --> S1
    SY[[Generador sintético]] -.si no hay datos.-> S1
    S1[01_ingest: tipos del contrato, manifiesto, origen real o sintético] --> S2
    S2[02_standardized: contrato de datos, columnas de identificación fuera, nulo con indicador] --> S3
    S3[03_if: tuneo, ajuste sin el bloque de calibración, score y percentil] --> S4
    S4[04_vae: VAE recibe las variables + score del IF; percentil y p-valor] --> S5
    S5["05_select: una sola regla de top 5% por entidad, carriles opcionales"] --> S6
    RM[(review_memory/)] --> S6
    S6[06_review: marca nuevo, descartado, confirmado, gracia, re-alerta; no cambia scores] --> D1 & D2 & E
    D1["Dashboard analista: top 5% con drivers, criterios y marca de revisión"]
    D2[Dashboard de reportes: distribución, tasa mensual, acuerdo IF-VAE, deriva, calidad]
    CR[(configs/investigation_criteria.yaml)] --> E
    E[07_export: top5_investigation.json, .jsonl, schema, manifest con SHA-256]
```

Cada paso escribe en `artifacts/runs/<run_id>/<NN_paso>/`, así se pueden ver los
resultados intermedios, también en corridas con datos sintéticos.

### Sobre el paso 4

El flujo que describes (el VAE trabaja con el indicador del IF) corresponde al modo
`--stack-iforest-into-vae` que ya existe en el repo. Hoy el default es otro: IF y VAE en
paralelo y fusión Cauchy (`docs/score_fusion.md`). La validación del 7 de diciembre midió
recall de la cola P95 por entidad de 0.382 para IF solo y 0.309 para la fusión. Propongo
dejar el combinador como parámetro (`stacked`, `fusion_cauchy`, `cascade`), poner `stacked`
como default porque es tu flujo, y reportar en cada corrida la comparación de los tres
contra IF solo. El JSON registra cuál se usó en `run.models.combiner`.

## Contrato entre etapas

`schemas/top5_investigation.schema.json` (v3.0.0). Por caso: `case_id` estable, seudónimo
de la entidad, rango, meses marcados, scores de IF, VAE y combinado (raw, percentil,
p-valor), en qué detector salió, hasta 10 drivers con valor, referencia, z robusta y
contribución con signo, historia mínima, criterios evaluados (cumple, no cumple, no
evaluable, con la evidencia), estado de revisión y calidad de dato. Ejemplo que valida:
`docs/examples/top5_investigation.example.json`.

La respuesta del agente sigue `schemas/agent_decision.schema.json`.

## Ciclo mensual

```mermaid
sequenceDiagram
    participant Op as Operador
    participant A as Etapa A
    participant B as Etapa B
    participant Inv as Investigadores
    participant RM as review_memory
    Op->>A: py main.py (panel del mes)
    RM-->>A: descartados y confirmados
    A->>A: puntúa, selecciona top 5%, marca revisados
    A-->>Op: dashboards + top5_investigation.json
    Op->>B: py agentic/run.py --run <run_id>
    B->>B: verifica, LLM por lote, verificador, criticidad
    B-->>Inv: cola depurada (crítica y alta primero)
    Inv->>RM: agrega filas a descartados o confirmados
    Note over A,RM: La memoria solo marca casos en la siguiente corrida. No entra al ajuste.
```

## Reglas de frontera

1. `main.py` llama al agente local de `agentic/` antes del dashboard ([ADR-003](wiki/ADR-003-local-experts.md)); `src/` no lo
   importa. Ninguno usa un servicio de LLM.
2. La etapa B no escribe en `artifacts/runs/`. Lee el paquete y escribe en `agentic/salidas/`.
3. La memoria de revisión se aplica después de la selección. El top 5% y los scores son
   idénticos con o sin las carpetas. Prueba en CI.
4. Si el agente falla, los dashboards salen con el orden estadístico.
5. El JSON lleva solo seudónimos y las columnas que usan criterios y drivers.

## Qué pasa con lo que ya existe

| Hoy | Con esta arquitectura |
|---|---|
| `triage/AGENT.md`, `CONTEXT.md`, `policy.template.json`, `decision.schema.json` | Pasan a `agentic/legacy/` como referencia. Los reemplazan `agentic/prompts/*` y `schemas/agent_decision.schema.json` |
| `src/evaluation/agent_export.py` (esquema 2.0, unión de P95) | Exporta el contrato v3 con la misma selección del top 5% |
| `src/evaluation/triage_results.py`, `scripts/build_triaged_dashboard.py` | Se mueven a `agentic/` (validar y mostrar la respuesta del agente) |
| `write_pending_dashboard` y la compuerta del ADR-001 | Se retiran: el dashboard se llena siempre |
| `data/reviewed_labels/` y la compuerta 4.5 | Siguen aparte: son etiquetas para un futuro modelo supervisado con su propio control temporal. No se mezclan con `review_memory/` |
| Carril de patrones (`pattern_lane_share = 0.1`) | Se mantiene como opción; usa patrones registrados, no la memoria de revisión. Decisión tuya si queda encendido |
