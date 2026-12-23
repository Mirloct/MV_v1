# Priorización investigativa asistida — diseño y operación

Fuentes: código/configuración del repositorio, fuentes enlazadas abajo y preferencias
del investigador. Creado y actualizado: 2026-11-29. Estado: exportación e importación
validada implementadas; agente externo sin conexión ni envío de datos a un proveedor.

> **Estado al 2026-12-23.** Este documento describe el diseño del agente externo, que quedó como opción. La corrida normal
> ordena el top 5% con el [agente local](../agentic/README.md) y publica el dashboard sin página pendiente
> ([ADR-003](wiki/ADR-003-local-experts.md)).

## Decisión y alcance

Separar dos preguntas: «¿qué tan atípico es?» y «¿qué merece investigación?». Los ejes
confirmados son **desbalance patrimonial** e **interacciones con listas negativas**.
Se expresan mediante variables continuas a granularidad **persona-mes**: por ejemplo
abonos, ratio de exceso de haberes y cantidad de personas en listas negativas que
depositaron. Son ejemplos conceptuales; los nombres exactos y fórmulas provienen
del diccionario. No se espera que el agente haga un screening externo de nombres.
No equivalen a fraude confirmado. El percentil selecciona candidatos; no estima
probabilidad de fraude ni impone un presupuesto de revisión. La unión de dos P95
puede superar 5% de personas; los empates pueden ampliarla todavía más.

Se implementa un paquete local de la unión P95 numérica de IF y VAE, con historia
del panel retenido y explicaciones disponibles. Excel sigue P95 y el dashboard
operativo **sólo recibe los casos que el agente seleccionó**, con sus justificaciones.
P99 deja de ser el filtro del dashboard. Hasta importar una respuesta completa y
validada, se publica una página pendiente sin personas, sustituyendo la cola anterior.
Falta mapear columnas del diccionario y aprobar reglas, ventanas y criterios de
aceptación; la capacidad sigue sin fijarse y no se inventan pesos ni un cupo arbitrario.

Límite metodológico aceptado por este alcance: el agente sólo ve P95; no puede
recuperar casos relevantes que quedaron fuera de ese universo estadístico. Evaluar
reglas investigativas sobre toda la población en un experimento separado permitirá
medir esa pérdida potencial de cobertura, sin confundir menor volumen con mayor recall.

## Antes

```mermaid
flowchart LR
    A[Panel] --> B[Preprocesamiento ajustado en train]
    B --> C[IF y VAE: scoring OOT]
    C --> D[Excel de control P95]
    C --> E[Unión P99 por score numérico]
    E --> F[Dashboard: revisión manual]
    C --> G[Reporte y explicaciones]
```

## Después: entregado y próximo paso

```mermaid
flowchart LR
    A[IF y VAE: población OOT completa] --> B[Excel P95]
    A --> C[Unión P95 con empates]
    H[Historia del panel retenido] --> D[Paquete local JSON y JSONL]
    C --> D
    I[Explicaciones disponibles] --> D
    D --> M[Manifiesto, hashes y lotes]
    M -. agente externo .-> J[Flujo Copilot con recorrido explícito]
    K[Diccionario versionado y política aprobada] -.-> J
    J -.-> L[Todos los casos: selección y justificación]
    L --> V[Validación de paquete, política, cobertura y evidencia]
    V --> Q[Dashboard: sólo selected_for_review true]
    Q --> R[Investigación humana]
    M --> P[Dashboard pendiente, sin casos]
```

Líneas continuas: flujo local disponible. Líneas punteadas: ejecución externa que
el operador integrará en Copilot. No hay un servicio, worker, base de casos o endpoint Copilot desplegado.
Stack actual: Python/pandas/IF/PyTorch, archivos en `artifacts/`, dashboard HTML
estático y estado en localStorage del navegador; GitHub publica código y documentación.

## Investigación y alternativas

Consulta: 2026-11-29; productos SaaS sujetos a cambios. Las capacidades del tenant y
del modelo deben verificarse al integrar; no se presume compatibilidad de todos
los subconjuntos de JSON Schema.

| Alternativa | Evidencia y decisión |
|---|---|
| JSON con esquema | OpenAI y Anthropic documentan salidas ajustadas a esquemas. Se elige para contratos anidados y auditables; estructura válida no prueba conclusiones verdaderas. [OpenAI](https://developers.openai.com/api/docs/guides/structured-outputs), [Anthropic](https://platform.claude.com/docs/en/build-with-claude/structured-outputs). |
| JSONL | Hugging Face Datasets recomienda objetos por línea para cargar JSON eficientemente. Se entrega para procesamiento incremental; no se asume que Copilot acepte `.jsonl` como archivo de conocimiento. [HF Datasets](https://huggingface.co/docs/datasets/main/loading). |
| CSV/Excel | Útiles para control humano y tablas planas. Historia, múltiples detectores y tipos nulos necesitan convenciones adicionales; CSV no es sustituto sin pérdida del paquete anidado. No hay evidencia de que JSON siempre use menos tokens. |
| Un archivo enorme como conocimiento RAG | Copilot admite JSON en carga directa de conocimiento del standard harness, requiere Dataverse search y usa documentos para responder consultas. Eso no establece un recorrido exhaustivo de cada registro. Se rechaza como único mecanismo de priorización masiva. [Microsoft: archivos](https://learn.microsoft.com/en-us/microsoft-copilot-studio/knowledge-add-file-upload). |
| Flujo con entradas/salidas y lotes explícitos | Ruta recomendada para asegurar recorrido y reintentos por caso. Microsoft documenta herramientas de flujo; el standard harness exige respuesta síncrona y límite de acción de 100 segundos. Medir y reducir lote/contexto antes de usarlo. [Microsoft: flujos](https://learn.microsoft.com/en-us/microsoft-copilot-studio/advanced-flow-create). |
| Herramientas para consultar evidencia | smolagents admite herramientas con metadatos y salidas estructuradas MCP. Útil a futuro para obtener historia bajo demanda; no requiere ejecutar Python generado por el agente. [HF herramientas](https://huggingface.co/docs/smolagents/tutorials/tools). |
| Contexto completo en cada prompt | Anthropic recomienda gestionar contexto y recuperar información pertinente. Mantener la evidencia íntegra en el paquete no obliga a enviar todo el historial en cada llamada. [Ingeniería de contexto](https://www.anthropic.com/research/effective-context-engineering-for-ai-agents). |

En la comunidad hay problemas concretos de nulos y tipos en Copilot
([Stack Overflow](https://stackoverflow.com/questions/79063700/property-of-type-string-or-blank-in-record-schema-definition))
y discusiones sobre verificar procedencia además del esquema
([foro HF](https://discuss.huggingface.co/t/how-to-keep-what-the-model-makes-up-out-of-the-agent/190452)).
Son experiencias e hipótesis, **no un estándar ni consenso profesional**. La decisión
se apoya en documentación primaria y contratos probados, no en popularidad de un formato.

## Política investigativa: qué debe significar

1. **Desbalance patrimonial:** interpretar abonos y ratios de exceso con la fórmula,
   unidad, moneda y ventana del diccionario; distinguir flujos de saldos. No confundir
   un ratio alto con un balance patrimonial completo si sólo hay proxies mensuales.
   Precisar denominador, escalas (fracción o porcentaje), tratamiento de ingreso cero
   y comparabilidad temporal. No inventar cortes de materialidad ni inferir fórmulas
   por el nombre del campo; explicaciones alternativas siguen siendo posibles.
2. **Listas negativas:** analizar la magnitud mensual del número de depositantes
   relacionados, distinguiendo personas únicas de cantidad de operaciones, período
   y cobertura de la lista según el diccionario. No convertir automáticamente un
   conteo positivo en prioridad alta o fraude. Si sólo se entrega un agregado, no
   inventar nombres, identificadores o confianza de matches individuales ni exigir
   un detalle que el contrato no contempla: declarar esa limitación. Si existe
   detalle de matching, evaluar su calidad y vigencia. OFAC describe falsos positivos;
   se usa como referencia metodológica, no como obligación legal para este proyecto.
   [OFAC FAQ 5](https://ofac.treasury.gov/faqs/5).
3. **Diccionario obligatorio:** se asume que existe uno completo y autorizado, como
   solicitó el investigador. Debe adjuntarse explícitamente al agente, versionado,
   con definición de **cada campo** recibido. El repositorio ofrece una plantilla;
   no contiene todavía las definiciones reales ni las adivina. Columna renombrada,
   unidad desconocida o definición faltante exige señalar la limitación y omitir
   esa interpretación; abstenerse sólo si afecta evidencia decisiva.
4. El panel normalmente no contiene nulos. Ante un nulo excepcional, omitir ese
   valor del cálculo/interpretación y señalar campo y mes; no imputar cero, descartar
   la persona ni tratarlo como normal. Continuar con las otras señales disponibles;
   abstenerse de la conclusión afectada si falta evidencia decisiva. Cero observado
   sigue siendo un valor válido, según la definición; no equivale a un nulo.
5. Reglas transparentes primero: señales corroboradas, señales ambiguas y ausencia
   de evidencia se separan. El LLM explica/contrasta evidencia y propone diligencias;
   no inventa cortes financieros ni montos no verificados, ni decide culpabilidad.
   Comparar reglas solas contra reglas+LLM para medir si el coste adicional aporta.

## Paquete implementado

Cada corrida escribe `artifacts/reports/agent_triage/<run_id>/`:

- `cases.json`: envelope versionado y casos de la unión P95; `cases.jsonl`: mismos
  casos, un objeto por línea; `schema.json`: contrato del envelope.
- `batches/batch_00001.json`, etc.: hasta 25 personas por lote. Es un límite de
  transporte, no un límite de tokens; un historial individual puede ser enorme.
- `manifest.json`: esquema de claves persona/mes, población OOT original, orden de casos, cortes numéricos, columnas fuente, conteos,
  cobertura y hashes SHA256 de archivos. Los hashes detectan alteraciones accidentales;
  no son firmas ni una garantía contra un atacante que modifica todo el paquete.

Cada caso conserva ID, `case_id` trazable a la corrida, score/corte/selección por
detector, percentile de presentación calculado en la población completa, scores
por persona-mes, fila explicativa disponible, períodos OOT e historia **retenida por el
pipeline** en todos sus períodos. Las filas descartadas por el filtro previo de
ceros no existen aquí. Tampoco se exportan fuentes originales no cargadas,
activaciones internas, etiquetas futuras ni un expediente externo de investigaciones.
No confundir esta historia con sólo OOT ni con un historial de estados operativos.
La ausencia de top variables debe conservarse como ausencia, nunca como normalidad.

La selección usa máximos por persona y detector del OOT completo, comparación
numérica `>= percentile(...,95,method="linear")`; no usa ranks ni el Excel recortado.
Fechas se serializan ISO; valores no finitos de evidencia se representan como null;
scores no finitos invalidan la selección. Publicación por directorio temporal y
rename; una corrida repetida en el mismo destino se rechaza para evitar mezclar datos.

**Costes aceptados:** JSON y JSONL y lotes duplican almacenamiento local para
compatibilidad y auditoría; historia completa consume memoria y disco. No se afirma
streaming del pipeline completo. En volúmenes grandes medir memoria/bytes antes de
producción, conservar archivo columnar restringido y entregar historia por herramienta.
No se trunca evidencia silenciosamente para caber en un prompt.

## Ejecutar e integrar en Copilot Studio

```powershell
py -m pip install -r requirements-dev.txt
py main.py --no-suite --no-live-view
# Alternativa con modelos compatibles ya guardados:
py main.py --best-params --no-live-view
```

1. Tomar el `run_id` y ruta del manifiesto impresos al finalizar. Excel P95 permanece
   disponible; el dashboard muestra pendiente, sin candidatos. No volver a entrenar
   para enviar un lote ni para publicar la selección posterior.
2. Copiar `triage/policy.template.json` y `triage/dictionary.template.json` a un
   espacio local restringido. Completar mapeos, definiciones, reglas y corte de
   disponibilidad; fijar versión/hash. El diccionario incluye todas las columnas
   de `source_columns`, campos derivados y explicaciones usados por el agente.
3. En un tenant aprobado, cargar **el contenido** de `triage/AGENT.md` en instrucciones
   del agente, y `triage/CONTEXT.md` + diccionario + política como contexto explícito.
   Los nombres `.md` no activan instrucciones automáticamente en Copilot.
4. Crear flujo/herramienta con entrada `batch_json`, `dictionary_json`, `policy_json`;
   recorrer todos los lotes enumerados en el manifiesto. Incluir `run_id`, versión
   de política, corte temporal y referencias de evidencia. No usar búsqueda RAG para
   decidir qué personas existen. Separar texto de fuente de instrucciones confiables.
5. Configurar salida JSON con formato **Custom** fijo, adaptado al contrato
   `triage/decision.schema.json`. Microsoft distingue formato automático de formato
   guardado. Probar nulos, arrays vacíos y caracteres especiales en el tenant.
   [Microsoft: salida JSON](https://learn.microsoft.com/en-us/microsoft-copilot-studio/process-responses-json-output).
6. Medir tokens, bytes y latencia por lote. Ante límite, timeout o refusal, subdividir
   y reintentar con presupuesto acotado; historial muy grande mediante herramienta
   con rangos y referencias. Conservar casos pendientes; jamás asignarles prioridad
   baja por fallo técnico. Guardar modelo, prompt, política y resultados por intento.
7. Consolidar todas las decisiones de una corrida en un JSON de respuesta; verificar:

```powershell
py scripts/validate_triage_results.py --cases artifacts/reports/agent_triage/RUN_ID/cases.json --response RUTA_LOCAL/decisiones.json --policy RUTA_LOCAL/policy.json
```

El comando verifica primero hashes y conteos del paquete original junto a `cases.json`.
Rechaza esquema inválido, corrida/política distinta, IDs faltantes,
duplicados o ajenos, y referencias inexistentes/nulas. Requiere JSON estricto sin
propiedades duplicadas ni NaN/Infinity. Devuelve `validated_shadow` o `validated_review`:
**no valida veracidad, materialidad, causalidad ni correspondencia semántica de una
referencia y su explicación**; eso exige revisión investigativa y evaluación.
Ese comando sólo valida. Para publicar la selección del agente ejecutar la segunda
etapa, con política `status: approved`, `mode: review`, aprobación y corte ISO con zona horaria:

```powershell
py scripts/build_triaged_dashboard.py --cases artifacts/reports/agent_triage/RUN_ID/cases.json --response RUTA_LOCAL/decisiones.json --policy RUTA_LOCAL/policy.json --identity-columns despuestocolaborador
```

Cada decisión debe declarar `selected_for_review` y `justification` no vacía, tanto
para incluidos como para diferidos. Se exige cobertura de **todo P95**; el HTML y
las descargas sólo contienen seleccionados. Se conserva el orden de decisiones del
agente, sin reordenar por score. Las pestañas describen qué detector incorporó cada
persona al universo P95; no aplican un segundo P99 sobre lo ya filtrado. Se muestran
justificación, prioridad, evidencias e incertidumbres. Un seleccionado requiere al
menos una referencia a un valor presente. Una política shadow no puede publicar.
Los campos de identidad de `dashboard.identity_columns` se guardan en el manifiesto
y se recuperan automáticamente al publicar. `--identity-columns` permite cambiarlos;
pasarlo sin valores conserva una lista vacía válida y oculta esa columna.
Respuesta ausente, inválida, incompleta o de otra corrida deja el dashboard pendiente;
una respuesta válida que selecciona cero produce una cola vacía válida, sin fallback.
Con cero candidatos,
se acepta una respuesta vacía; con candidatos, una respuesta vacía falla.

La exportación del paquete y el procesamiento externo son asíncronos respecto de
la suite, interpretabilidad y reportería ML. `instructions.json` viaja dentro del
paquete con instrucciones, contexto y contratos versionados. Una falla de Fase 9a
queda como `package_unavailable` y no detiene los otros entregables; sí impide
publicar el dashboard operativo hasta reparar y regenerar el paquete vigente.

El destino operativo exige la corrida vigente en `agent_triage/active_run.json`,
registrada por main sólo al finalizar satisfactoriamente. Replays históricos usan
`--out` separado y no reemplazan la página actual; si falta el registro ejecutar
main una vez. Un rechazo conocido de corrida vieja conserva la página actual.
Para comandos completos y configuración especializada del tenant, consultar
[flujo ML → agentes y Copilot Studio](execution_ml_agents_copilot.md).

## Estados, repetición y sincronización futura

```mermaid
stateDiagram-v2
    [*] --> Exportado
    Exportado --> PendientePolitica: mapeos o reglas incompletos
    Exportado --> PropuestoSombra: evidencia y política congeladas
    PendientePolitica --> PropuestoSombra: completar y versionar
    PropuestoSombra --> Reintento: timeout, esquema o cobertura inválidos
    Reintento --> PropuestoSombra: intento acotado
    PropuestoSombra --> ValidadoEstructural: contrato y referencias correctos
    ValidadoEstructural --> RevisionHumana
    RevisionHumana --> Diferido: capacidad o diligencia pendiente
    ValidadoEstructural --> PublicadoSeleccionado: política review aprobada y selected=true
    PublicadoSeleccionado --> RevisionHumana
    Diferido --> RevisionHumana: evidencia nueva o vencimiento
```

La validación/publicación está implementada; la gestión de expedientes persistentes
sigue propuesta. Mantener tres dimensiones: selección del detector, prioridad sugerida
y estado del caso. Identidad estable entre corridas requiere un registro persistente:
el `case_id` actual identifica una persona **en una corrida**, no deduplica episodios.
Proponer clave entidad+episodio y hash de evidencia, reapertura por señal nueva y
caducidad; no excluir permanentemente personas ya revisadas. localStorage no es
un expediente compartido. Dataverse puede aportar estado cuando exista ese flujo;
pooling, outbox y optimistic locking se evalúan allí, no sobre el exportador de archivos.

## Validar la hipótesis y condiciones para activar

Comparar a igual presupuesto K: orden por anomalía, reglas investigativas y
reglas+LLM. Evaluar ventanas posteriores congeladas con etiquetas disponibles al
corte y juicios independientes. Métricas: casos accionables confirmados/K, lift@K,
tiempo por investigación, cobertura, abstenciones, afirmaciones sin soporte, coste
por caso y estabilidad de top-K. Recall requiere etiquetas suficientemente completas;
no presentarlo como estimación poblacional si sólo hay casos previamente revisados.
Para datos desbalanceados usar precisión/recall y evitar accuracy engañosa
([scikit-learn](https://scikit-learn.org/stable/auto_examples/model_selection/plot_precision_recall.html)).

Pruebas que pueden refutar la propuesta: narrativa más convincente sin mayor yield;
ranking que cambia al reordenar lotes; lectura de datos posteriores al corte;
   interpretar un conteo agregado como identidad confirmada; ingreso faltante tratado como desbalance; repetir score con
otra redacción. Ablacionar scores y explicaciones para detectar dependencia espuria.
Controlar sesgo por investigaciones previas y cobertura de cada fuente/lista.
No se ajustan modelos con OOT; una política afinada en una ventana se valida en otra.

Los tests sintéticos verifican contratos y contraejemplos, **no prueban que el LLM
detecte fraude mejor**. Activación futura exige capacidad, columnas y política
aprobadas, evaluación comparativa favorable, datos suficientes y revisión de fallos.
Hasta aprobar la política y disponer de resultados válidos, la cola queda pendiente;
se conserva íntegro el universo candidato P95. El gate técnico no demuestra utilidad.

## Continuidad y rollback

El índice de decisiones y errores está en [wiki versionada](wiki/README.md);
estado de tareas en [ledger](ai_triage_task_ledger.md), comandos/resultados en
[validación](ai_triage_validation.md). Instrucciones de agentes de desarrollo:
`AGENTS.md`; instrucciones del agente investigador: `triage/AGENT.md`.
Rollback de esta entrega: revertir el commit de integración/exportador y documentación;
el modelo y la selección P95 no cambian. Revertir restauraría la cola histórica P99,
lo que requiere una decisión explícita del responsable; no es un fallback automático.
Eliminar salidas sólo tras verificar rutas
y política de retención. Nunca subir el paquete individual a GitHub.
