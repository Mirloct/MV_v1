# Agente local de priorización

Fecha: 2026-12-22. Estado: funcionando dentro de `main.py`; pesos provisionales, sin validar con datos reales.

El agente toma el top 5% de IF + VAE y lo reordena según lo que le importa al negocio, con foco en
desbalance patrimonial. Después salen los dashboards, en ese orden. Todo corre en tu equipo.

```mermaid
flowchart LR
    A[Ingesta] --> B[Estandarización] --> C[IF + VAE] --> D[Top 5%]
    P[(alertas_pasadas)] -->|quita lo ya alertado| D
    D --> E[Mezcla de expertos]
    F[config/prioridades.yaml] --> E
    E --> G[Dashboards]
    G -->|guarda persona y mes| P
```

## Qué puedes cambiar

| Quiero cambiar | Archivo |
|---|---|
| Foco, pesos, expertos encendidos, puntos, cortes y tamaño de la cola | `agentic/config/prioridades.yaml` |
| Qué columna del mart es cada concepto (abonos, haber, saldo, listas) | `configs/investigation_criteria.yaml`, sección `columns` |
| Instrucciones del modelo de lenguaje opcional | `agentic/prompts/experto_llm.md` |
| Catálogo de tipologías, de referencia | `agentic/prompts/patrones_investigacion.md` |

**Antes de usarlo con datos reales** cambia `columns`: hoy tiene los nombres del panel sintético. Una columna que no
existe deja a su experto "sin dato"; si faltan abonos o haber, el caso queda "Sin datos suficientes" al final.

Para probar otros pesos sin volver a entrenar:

```powershell
py -m agentic.run --top5 artifacts/reports/top5_investigation/RUN_ID/top5_investigation.json
```

Eso genera una cola nueva; el dashboard del analista se actualiza en la siguiente corrida de `main.py`.

## Expertos

| Experto | Qué mira | Estado |
|---|---|---|
| Desbalance patrimonial | Abonos recientes frente al haber, sin contar meses de gratificación, CTS o utilidades | Encendido, es el foco |
| Acumulación de saldo | Cuánto creció el saldo frente a los haberes del año | Encendido |
| Cambio frente a su historia | Abonos por unidad de haber frente a sus meses anteriores; un ascenso no cuenta | Encendido |
| Listas negativas | Meses y número de depositantes en listas | Encendido por cautela |
| Cuenta de paso | Dinero que entra y sale en el mismo mes | Apagado: no mejoró la cola |
| Atipicidad IF + VAE | Percentil del modelo | Apagado como puntos; desempata |
| Modelo de lenguaje | Un modelo libre lee la tabla del caso | Opcional |

La evidencia está en [evaluacion/README.md](evaluacion/README.md).

## Cómo se ordena

Los puntos suman la severidad de la tipología principal por su ajuste, los puntos extra del foco y los agravantes,
menos los atenuantes. La cola sale por criticidad, puntos, confirmados antes, percentil combinado y `case_id`.
Los primeros `tamano_cola` casos (20) se marcan "investigar este mes" y el resto queda "en reserva"; nada se corta.

## Salidas

En `artifacts/reports/agent_decisions/<run_id>/attempt_NNNN/`:

- `decisiones.html`: avance, cola, opinión de cada experto y suma de puntos de cada caso.
- `cola_priorizada.csv`: la misma cola para Excel.
- `decisiones.json`: contrato `schemas/agent_decision.schema.json`.

Tienen identificadores de personas, salvo que uses seudónimos con `MV_PSEUDONYM_KEY`. `artifacts/agent_audit.jsonl`
guarda una línea por corrida con los hashes de entradas, pesos, código y salidas. Si alguien edita una línea, el
agente se detiene en la siguiente corrida y el dashboard sale con el orden estadístico.

## Nada sale del equipo

Mientras decide, el agente bloquea conexiones externas, consultas DNS y programas hijos; un intento detiene al agente.
El bloqueo cubre solo esa etapa del proceso, no el resto de `main.py`. No hay API key ni servicio en la nube.

## Modelo de lenguaje opcional

Viene apagado. Se probaron siete modelos libres y ninguno demostró que mejora la mezcla de reglas; el detalle está
en [evaluacion/README.md](evaluacion/README.md#modelos-de-lenguaje). La mezcla funciona sin él.

Si quieres probar uno:

1. Instala el motor, que corre dentro del mismo proceso: `py -m pip install -r agentic/requirements.txt`.
2. Descarga de Hugging Face un modelo en formato `.gguf` y guárdalo en tu equipo. Es el único paso que usa internet.
3. En `config/prioridades.yaml` pon `activo: true` y la ruta en `archivo`.
4. Edita `prompts/experto_llm.md` si quieres cambiar en qué se fija.

El modelo recibe una tabla con meses y proporciones frente al haber, sin identificadores ni montos. Solo puede sumar hasta
`puntos` al caso: no inventa hechos, no cambia puntajes y no escribe texto en el resultado.

## Reentrenamiento

La mezcla no se entrena sola. Cada mes compara las primeras 20 filas con lo que el equipo confirmó o descartó en
`review_memory/`, e incluye 5 casos al azar de la reserva. Cambia los pesos solo si la mejora se repite en meses que no usaste
para ajustarlos, y anota el cambio subiendo `version`. Con 30 casos confirmados o más se puede probar una compuerta entrenada.

## Memoria de revisión y fuga de datos

Las carpetas `review_memory/descartados` y `review_memory/confirmados` se cruzan con el top 5% **después** de puntuar y
seleccionar (`src/evaluation/review_memory.py`). `alertas_pasadas/` se aplica en ese mismo punto. Por eso:
- ningún caso revisado se saca del entrenamiento ni se usa para ajustar el modelo o fijar el corte;
- la selección estadística y el Excel de control son los mismos con o sin esas carpetas;
- un confirmado que vuelve a salir en un mes nuevo suma el agravante AG-01.

## Comprobar que sirve con tus datos

Las pruebas actuales usan historias sintéticas. Durante el primer mes real, mide:
- Confirmados entre las primeras 20 y 50 filas, con el orden del agente y con el orden por percentil.
- Confirmados que quedaron en criticidad baja o descarte sugerido, que son los que se perderían.
- Casos "Sin datos suficientes". Si son muchos, revisa `columns`.
- Lo que confirme el equipo en los 5 casos al azar de la reserva.

## Referencias
- Torres, Cheng y Hu, *Explainable AML Triage with LLMs: Evidence Retrieval and Counterfactual Checks*: https://arxiv.org/pdf/2604.19755
- Wei et al., *CORTEX: Collaborative LLM Agents for High-Stakes Alert Triage* (2025): https://arxiv.org/html/2510.00311v1
- FinCEN, *Continuing Activity SARs*: https://www.fincen.gov/resources/sar/continuing-activity-sars/
- Palantir, *AML Transaction Monitoring* (2022): https://www.palantir.com/assets/xrfr7uokpv1b/63826h3ZWtc98u5jy5DZTm/9897a4d80894eeccde0a2e74b624efaa/2022_06_AML_Transaction_Monitoring_WP_Final.pdf
