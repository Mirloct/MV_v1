# Agente local de priorización

Fuentes/inputs: `src/triage_agent/`, `scripts/run_local_triage_agent.py`, `triage/`,
`tests/test_local_triage_agent.py`. Creado: 2026-12-22.
Estado: implementado en modo sombra; sin validar con datos reales ni con un modelo de lenguaje real.

El agente decide, dentro del equipo, qué candidatos P95 conviene revisar primero y deja
por escrito por qué. Ocupa el lugar que el [manual de ejecución](execution_ml_agents_copilot.md)
daba a Copilot Studio y entrega el mismo `decisions.json`, así que la validación y la
publicación existentes no cambian.

## Uso

Después de `python main.py`, desde la raíz del repositorio:

```powershell
py scripts/run_local_triage_agent.py --policy RUTA_LOCAL/policy.json --dictionary RUTA_LOCAL/dictionary.json
```

Sin `--policy` ni `--dictionary` usa las plantillas en borrador: ordena como simulación y se
abstiene en todos los casos. Cada ejecución crea `artifacts/reports/agent_decisions/<run_id>/attempt_NNNN/`:

| Archivo | Contenido |
|---|---|
| `decision_trace.html` | Avance por etapa y decisión de cada caso. Se puede abrir mientras corre. |
| `decisions.json` | Decisiones en el contrato de `triage/decision.schema.json`. |
| `trace.json` | Los mismos datos de la página, para análisis. |

La página es de auditoría e incluye identificadores y valores de todos los candidatos: debe
tratarse como dato personal. La cola del analista se publica aparte, solo con política aprobada
en modo `review`:

```powershell
py scripts/build_triaged_dashboard.py --cases artifacts/reports/agent_triage/RUN_ID/cases.json --response RUTA/decisions.json --policy RUTA_LOCAL/policy.json
```

## Cómo decide

1. Verifica los hashes del paquete.
2. Lee la evidencia de cada experto. Los de negocio son desbalance patrimonial y listas
   negativas. Los de contexto son atipicidad, persistencia y acuerdo entre detectores.
3. Convierte cada señal en la parte de los demás candidatos con un valor estrictamente menor.
4. Prueba 4,000 ponderaciones de los expertos de negocio (SMAA-2, Dirichlet uniforme) y mide
   en qué proporción cada caso entra en la capacidad de revisión.
5. Selecciona hasta la capacidad y asigna alta, media o baja con los cortes aprobados. La
   atipicidad solo desempata.

Es un conjunto de expertos con reglas, no una red *mixture of experts*: sin etiquetas maduras no
hay con qué entrenar una compuerta. No hay pesos fijos porque el negocio no los ha aprobado. Un
rango de puesto ancho avisa que el lugar del caso depende de cuánto pese cada señal.

Se abstiene cuando la política está en borrador, le falta un criterio o falta evidencia decisiva.
Un nulo se informa y nunca se lee como cero. Un mes cuenta solo si terminó antes de `decision_cutoff`.

## Qué falta completar

En una copia local de `triage/policy.template.json`:

| Clave | Valor |
|---|---|
| `status`, `mode` | `approved` con `shadow` para evaluar; `approved` con `review` para publicar |
| `approved_by`, `approved_at`, `decision_cutoff` | Responsable y fechas |
| `review_capacity` | Casos que se pueden revisar en la corrida |
| `concept_mappings` | Por columna: `concept`, `column`, `direction` (`higher` o `lower`), `month_statistic` (`max` o `last`) |
| `symbolic_ranking_draft.approved_capacity_selection_rule` | `top_k_by_acceptability` |
| `symbolic_ranking_draft.approved_high_medium_low_criteria` | `high_min_acceptability`, `medium_min_acceptability` |

Ejemplo de asignación; el nombre de la columna es ficticio:

```json
{"concept": "patrimonial_imbalance", "column": "MI_COLUMNA", "direction": "higher", "month_statistic": "max"}
```

Cada columna asignada necesita su entrada completa en el diccionario, con el mismo concepto en
`priority_axis`. Si falta, el agente se detiene en vez de adivinar el significado.

## Redacción con un modelo local (opcional)

El modelo de lenguaje solo reescribe la justificación de los casos ya seleccionados. No ve
identificadores y no cambia prioridad ni orden. Propuesta para un equipo con 16 GB de RAM y sin
GPU (supuesto por confirmar): Granite 4.0 H Tiny, *mixture of experts* con licencia Apache 2.0, unos 4 GB.

```powershell
$env:OLLAMA_NO_CLOUD = "1"
$env:OLLAMA_HOST = "127.0.0.1:11434"
ollama serve
```

En otra ventana:

```powershell
py scripts/run_local_triage_agent.py --policy RUTA_LOCAL/policy.json --dictionary RUTA_LOCAL/dictionary.json --narrator-url http://127.0.0.1:11434 --narrator-model ibm/granite4:tiny-h-q4_K_M
```

Descargar el modelo necesita internet una vez. Si el equipo no debe conectarse, se descarga en otro y se copia.

El texto del modelo se descarta, y queda el determinista, si trae un número que no está en la
evidencia, una palabra de veredicto, más de 900 caracteres o si el servidor falla. El control de números
no detecta números escritos con letras ni una frase falsa sin cifras.

## Nada sale del equipo

- El agente bloquea conexiones, consultas DNS y programas hijos que no sean del propio equipo. Un
  intento detiene la corrida antes de escribir decisiones.
- La página prohíbe por política de contenido cualquier recurso externo. El dashboard del analista
  dejó de pedir tipografías a Google.
- El bloqueo cubre el proceso del agente. El servidor del modelo es otro programa: hay que negarle la
  salida en el firewall. En PowerShell como administrador, con la ruta real:

```powershell
New-NetFirewallRule -DisplayName "Ollama sin salida" -Direction Outbound -Program "RUTA\ollama.exe" -Action Block
```

Esta regla también impide descargar modelos, así que va después de la descarga. Si el servidor lanza
otro ejecutable para la inferencia, necesita su propia regla.

## Auditoría

`artifacts/agent_audit.jsonl` recibe una línea por corrida con los hashes de paquete, política,
diccionario, código, decisiones y traza, más semilla, versiones e intentos de red. Cada línea
incluye el hash de la anterior; si alguien edita una, la siguiente corrida se detiene. La cadena no
detecta que se reescriba el archivo completo: conviene guardar el último hash fuera del equipo de trabajo.

Mismas entradas y semilla dan las mismas decisiones sin modelo de lenguaje. Con él, solo puede variar la redacción.

## Reentrenamiento

Hoy no hay nada que entrenar y este PR no lo implementa. Condiciones propuestas para hacerlo:

1. Guardar resultados de revisión con fecha, y no usar los casos aún abiertos como negativos.
2. Revisar también una muestra al azar de casos no seleccionados, sin avisar al analista cuáles son.
   Sin ella, el modelo aprende las decisiones anteriores del agente.
3. Con al menos 30 casos confirmados y cerrados, ajustar un retador en meses antiguos y compararlo
   con la regla vigente en meses posteriores. El 30 es un piso práctico, no una garantía estadística.
4. Cambiar solo con aprobación de una persona, versión nueva de política y vuelta atrás disponible.

## Límites

- La calidad investigativa no está medida. Las pruebas usan datos sintéticos con orden conocido.
- La posición es relativa a los candidatos de la corrida: siempre habrá un primero, aunque el mes sea tranquilo.
- Solo compara columnas asignadas; no concilia moneda, flujos ni saldos.
- `month_statistic: max` toma el mes más extremo y puede favorecer picos aislados frente a niveles sostenidos.
