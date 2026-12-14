# Etapa B: capa agéntica

Fecha: 2026-12-14. Estado: diseño y prompts de prueba; runner por implementar.

La etapa B corre **fuera** del flujo de modelamiento, después de que la etapa A terminó
(modelos, dashboards y exportación). Lee el JSON del top 5%, aplica el catálogo de patrones
con un LLM y devuelve una cola mucho más corta, ordenada por la criticidad que le importa
al equipo. La etapa A no conoce esta carpeta, no tiene API key y no llama a ningún servicio.

## Separación con la etapa A

| | Etapa A (estadística) | Etapa B (agéntica) |
|---|---|---|
| Código | `main.py`, `src/` | `agentic/` (runner propio) |
| Dependencias | `requirements.txt` | `agentic/requirements.txt` (cliente del LLM, jsonschema) |
| Credenciales | ninguna | API key en variable de entorno o bóveda, nunca en el repo |
| Entrada | panel CSV/Parquet + `review_memory/` | `artifacts/runs/<run_id>/07_export/top5_investigation.json` |
| Salida | modelos, dashboards, JSON | `agentic/salidas/<run_id>/` |
| Puede cambiar scores o el top 5% | sí (es quien los calcula) | no, nunca |
| Prueba de frontera | CI falla si `main.py` o `src/` importan `agentic` o una librería de LLM | CI falla si `agentic` escribe en `artifacts/runs/` |

## Flujo

```mermaid
flowchart TD
    J[top5_investigation.json + manifest] --> B0[B0 Verificar paquete: hashes, esquema v3, run_id]
    B0 -->|falla| X[Detener y reportar; no usar corridas viejas]
    B0 --> B1[B1 Preparar lotes de 25; omitir ocultos en gracia sin cambio material]
    P[patrones_investigacion.md + prompt de triaje] --> B2
    B1 --> B2[B2 LLM por lote: tipologías, evidencia, agravantes, atenuantes]
    B2 --> B3{B3 Verificador determinístico}
    B3 -->|referencia inexistente, cifra distinta, caso faltante o extra| R[Reintento del lote con el error, máx. 2]
    R --> B2
    B3 -->|falla tras reintentos| A[Caso en abstención por fallo técnico]
    B3 -->|ok| B4[B4 Criticidad por regla: severidad × ajuste + agravantes − atenuantes]
    A --> B5
    B4 --> B5[B5 Cola priorizada: crítica y alta primero; abstenciones aparte]
    B5 --> O[cola_priorizada.xlsx / .html + decisiones.json + bitácora]
    O --> H[Investigadores revisan]
    H -->|descartado| D[review_memory/descartados]
    H -->|confirmado| C[review_memory/confirmados]
    D -.siguiente corrida de la etapa A.-> J
    C -.siguiente corrida de la etapa A.-> J
```

### B0. Verificar el paquete
Recalcula SHA-256 de cada archivo contra `manifest.json`, valida el JSON contra
`schemas/top5_investigation.schema.json` y comprueba que el `run_id` es el último de la
etapa A. Si algo falla, se detiene. Nunca se procesa una corrida anterior por defecto.

### B1. Lotes
Lotes de 25 casos (el límite que ya usa el repo). Los casos con
`review.hidden_in_dashboard = true` y sin `material_change` no se envían al LLM: ya están
revisados y en gracia. Se registran en la salida como "omitido por memoria de revisión".

### B2. LLM
Una llamada por lote con el prompt y el catálogo. Temperatura 0, salida estructurada
contra `schemas/agent_decision.schema.json`. Se guardan prompt, versión del catálogo,
modelo, tokens y respuesta cruda en la bitácora.

### B3. Verificador determinístico (sin LLM)
Inspirado en los verificadores de los trabajos de triaje con LLM (ver Referencias):
- cada `case_id` del lote aparece una sola vez y no hay extras;
- cada JSON Pointer existe en el caso;
- cada número de la narrativa coincide con un valor citado (tolerancia de redondeo);
- los códigos de tipología, agravante y atenuante existen en el catálogo;
- AG-01 solo si `review` lo respalda; AT-02 solo en meses de gratificación, CTS o utilidades;
- no aparecen términos de atributos protegidos.
Si falla, se reintenta el lote con el error concreto (máximo 2). Si sigue fallando, el caso
queda en abstención por fallo técnico y se muestra en la cola aparte, nunca se pierde.

### B4. Criticidad por regla
El LLM propone; la regla del catálogo (sección 4) decide. Así la misma evidencia produce
siempre la misma criticidad, y los cortes se pueden calibrar sin cambiar el prompt.
Orden de la cola, siempre el mismo para la misma evidencia: criticidad, luego puntos,
luego confirmado antes (AG-01), luego percentil combinado, luego `case_id`.

### B4b. Tamaño de la cola
`tamano_cola` (por defecto 20) es una referencia de cuántos casos al mes puede revisar el
equipo, no un corte duro. La cola completa se entrega ordenada; las primeras `tamano_cola`
filas se marcan "para investigar este mes" y el resto "en reserva". Una crítica o alta que
quede fuera de esas filas se muestra igual arriba de la reserva, con su motivo, para que el
equipo decida si amplía el mes. Cambiar `tamano_cola` no cambia el orden, solo la marca.

### B5. Salida
- `decisiones.json`: respuesta validada de todos los casos.
- `cola_priorizada.xlsx` y `.html`: una fila por caso con criticidad, acción, tipologías,
  marca de revisión previa y narrativa; crítica y alta arriba, abstenciones en su pestaña.
- `bitacora.jsonl`: una línea por lote con hashes, versiones, modelo, tokens y resultado
  del verificador.
- Opcional: el dashboard analista de la etapa A puede leer `decisiones.json` y mostrar la
  criticidad como columna adicional. Si no existe, el dashboard funciona igual.

## Memoria de revisión y fuga de datos

Las carpetas `review_memory/descartados` y `review_memory/confirmados` se cruzan con el
top 5% en la etapa A **después** de puntuar y seleccionar (`src/evaluation/review_memory.py`). Por eso:
- ningún caso revisado se saca del entrenamiento ni se usa para tunear o fijar el umbral;
- el top 5% es el mismo con o sin las carpetas (lo comprueba `test_order_and_count_of_cases_are_unchanged`);
- la etapa B recibe la marca y los meses revisados como contexto, y un confirmado que vuelve
  a salir suma el agravante AG-01.
Esto sigue la práctica de revisión periódica de actividad ya reportada (FinCEN pide revisar
cada 90 días si la actividad continúa) y la idea de Palantir de volver a alertar cuando
aparece evidencia nueva sobre un caso conocido.

## Evaluar si la capa agéntica sirve

Se corre en sombra al menos un mes: los investigadores revisan la cola de la etapa A como
hoy y, en paralelo, se mide la de la etapa B.
- Precisión en los primeros k (`tamano_cola`, 50, 100) frente a los confirmados de ese mes,
  y la misma medida para la cola de la etapa A en su orden estadístico: la etapa B tiene
  que subir confirmados a las primeras filas, no solo reordenar.
- Patrones plantados: en una corrida sintética se plantan casos con cada patrón del
  catálogo (`patrones_investigacion.md`); todos deben quedar dentro de las primeras
  `tamano_cola` filas. Uno fuera es un fallo del prompt o de los puntos.
- Casos ciegos: el equipo revisa también 5 casos al azar de la reserva. Si confirma alguno,
  el corte de `tamano_cola` está dejando fuera casos de interés.
- Cuántos confirmados quedaron en baja o descarte sugerido (lo que se perdería).
- Tasa de abstención y de fallos del verificador.
- Estabilidad: correr dos veces el mismo lote y medir cuántas criticidades cambian.
- Comparación contra una línea base sin LLM: ordenar por criterios cumplidos + percentil.
  Si la línea base iguala al agente, la regla basta y el LLM solo aporta la narrativa.
Con esos números se decide pasar a producción y se calibran los cortes de criticidad.

## Referencias
- Torres, Cheng y Hu, *Explainable AML Triage with LLMs: Evidence Retrieval and Counterfactual Checks*: https://arxiv.org/pdf/2604.19755
- Wei et al., *CORTEX: Collaborative LLM Agents for High-Stakes Alert Triage* (2025): https://arxiv.org/html/2510.00311v1
- FinCEN, *Continuing Activity SARs*: https://www.fincen.gov/resources/sar/continuing-activity-sars/
- Palantir, *AML Transaction Monitoring* (2022): https://www.palantir.com/assets/xrfr7uokpv1b/63826h3ZWtc98u5jy5DZTm/9897a4d80894eeccde0a2e74b624efaa/2022_06_AML_Transaction_Monitoring_WP_Final.pdf
