# Flujo de ejecución: ML, agentes y Copilot Studio

Fuentes/inputs: main.py, configs/pipeline.yaml, paquetes de artifacts/reports/agent_triage,
triage/*.md/json, resultados externos y documentación Microsoft enlazada.
Creado: 2026-11-29. Modificado: 2026-12-01 (sección 6: re-chequeo en datos reales). Estado: ML/exportación/validación/publicación locales;
integración del tenant Copilot descrita para configurar, no desplegada.

> **Flujo opcional.** Desde el 2026-12-22 la corrida normal usa el [agente local](../agentic/README.md) dentro de
> `main.py`, y el dashboard se publica sin esperar a nadie. Este manual sirve solo si decides usar un agente externo, como
> Copilot. En ese caso los datos salen de tu equipo y necesitas autorización. El flujo vigente está en
> [arquitectura](arquitectura_dos_etapas.md).

## 1. Responsabilidades y orden completo

El modelo descubre atipicidad; el agente selecciona relevancia investigativa;
el código valida contratos y vigencia; el analista investiga. Ningún score,
prioridad o coincidencia agregada constituye confirmación de fraude.

```mermaid
flowchart TD
    A[Config y panel persona-mes] --> B[Contrato de datos y separación temporal]
    B --> C[Preprocesamiento ajustado sólo en train]
    C --> D{Entrenar o reusar compatible}
    D -->|entrenar| E[Optuna in-time y ajuste IF/VAE]
    D -->|reusar| F[Validar fingerprints y hashes]
    E --> G[Aceptación VAE sólo in-time]
    F --> G
    G --> H[Evaluar test y puntuar OOT]
    H --> I[Excel control P95 y tarjetas P95/P97/P99]
    H --> J[Unión P95 con historia y scores mensuales]
    J --> K[JSON, JSONL, lotes, instrucciones y manifiesto]
    K -->|disponible| L[Registrar awaiting_agent]
    K -->|fallo explícito| U[Registrar package_unavailable]
    H --> T[Suite, sensibilidad e interpretabilidad]
    K --> T
    U --> T
    T --> V[Reportes HTML/MD y resumen final]
    L --> M[Copilot: instrucciones, diccionario y política]
    M --> N[Decidir todos los casos por lotes]
    N --> O[Consolidar decisiones y justificaciones]
    O --> P{Paquete, corrida, política y cobertura válidos}
    P -->|no| Q[Pendiente sin candidatos en dashboard]
    P -->|sí y review aprobado| R[Sólo selected_for_review true]
    R --> S[Analista: revisar, cerrar, descargar historia]
    V --> W[Paquete de evidencia sin identificadores]
    W --> X[Revisión independiente en el entorno aislado]
    X --> Y{Scan limpio}
    Y -->|sí| Z[Decisión de defaults por el responsable vía PR]
    Y -->|no| W
```

Main invalida la vista anterior al iniciar una corrida bajo lock. El registro
`artifacts/reports/agent_triage/active_run.json` permanece `preparing` hasta el
cierre satisfactorio; después pasa a `awaiting_agent` si existe el paquete o a
`package_unavailable` si la Fase 9a falló. En ambos casos, suite, sensibilidad,
interpretabilidad y reportes ya continuaron. No declara que Copilot haya respondido.
La página sólo pasa a selección lista tras el segundo comando.
Un paquete anterior puede ser íntegro y aun así no ser el vigente: el destino
operativo rechaza ese replay, sin reemplazar la página actual.

## 2. Preparar el entorno y elegir ejecución ML

Desde la raíz del repositorio, en PowerShell:

```powershell
py -m pip install -r requirements-dev.txt
py main.py --help
```

Configurar `configs/pipeline.yaml` y la entrada real antes de correr. La ausencia
del CSV puede generar datos sintéticos: observar el aviso de desarrollo y las
rutas `_dev`; esos datos no se convierten en evidencia operativa por terminar bien.
Datos/modelos/reportes individuales quedan en `artifacts/`, fuera de GitHub.

| Necesidad | Comando | Resultado |
|---|---|---|
| Primera corrida o reentrenamiento completo | `py main.py --no-live-view` | Ajuste + suite + reportes + paquete P95 + dashboard pendiente |
| Ajuste sin suite/sensibilidad | `py main.py --no-suite --no-live-view` | Mismo ajuste; omite diagnósticos costosos |
| Reusar modelos compatibles y ejecutar suite | `py main.py --reuse-trained --no-live-view` | Sin fit/tuning; guard de entrada/modelos obligatorio |
| Reusar sin suite | `py main.py --best-params --no-live-view` | Equivale a reuse-trained + no-suite |

Los wrappers `train_no_suite.py`, `suite_plus_sensitivity.py` y
`best_params_no_suite.py` llaman al mismo orquestador. `--quick` sirve para pruebas;
no certifica modelos aptos para datos reales. Un cambio en datos in-time, features,
preprocesamiento o hashes puede exigir reentrenar: no borrar el guard para forzar reuse.

## 3. Qué se entrega al agente

Al finalizar, tomar la ruta `P95 agent evidence` del resumen. En
`artifacts/reports/agent_triage/RUN_ID/` están `cases.json`, `cases.jsonl`,
`schema.json`, `instructions.json`, `manifest.json` y `batches/batch_00001.json`, etc.

`instructions.json` conserva una copia versionada de las instrucciones del agente,
el contexto operativo, las plantillas de diccionario/política y el esquema de
respuesta. Debe entregarse junto con cada lote; su presencia no ejecuta Copilot.

- P95 es la unión de cortes numéricos de ambos detectores sobre máximos por
  persona del OOT completo, incluyendo empates. No recalcular percentiles por lote.
- Cada caso contiene historia **retenida** de todos los períodos disponibles,
  scores mensuales, percentiles descriptivos originales y explicaciones disponibles.
  No recupera filas removidas antes ni fuentes externas no cargadas.
- La unidad de evidencia es persona-mes con variables continuas: abonos, ratio
  de exceso de haberes y conteo de depositantes en listas negativas, entre otras
  definidas por el diccionario. No reducir un conteo o ratio a un hit booleano.
- Las identidades configuradas se conservan en el manifiesto; `[]` es válido.
- Nulo excepcional: señalar campo/mes y omitir ese valor, sin imputar cero;
  abstenerse sólo de la conclusión que no tiene evidencia decisiva suficiente.

P95 limita la cobertura: el agente no ve candidatos fuera de ese universo. El
reporte ML y sus tarjetas son descriptivos, no el número de casos que seleccionó
el agente. El reporte se genera antes de su intervención; el dashboard final es
la salida operativa posterior.

La Fase 9a es un handoff asíncrono. Si no puede escribir el paquete, registra el
error y `package_unavailable`, mantiene la página operativa sin casos y continúa
con las Fases 9c–11. El reporte explica la degradación. Se debe reparar la causa y
repetir la exportación antes de enviar datos al agente; nunca usar una corrida vieja.

## 4. Apartado especializado: Copilot Studio

### 4.1 Elegir la experiencia del tenant

Consulta de fuentes: 2026-11-29. Microsoft distingue **standard harness** y
**Microsoft Copilot harness**. El nodo Prompt sigue disponible en agent flows
del primero; en workflows del segundo Microsoft indica usar una acción Agent
con instrucciones y sin herramientas para el comportamiento equivalente.
No son menús idénticos. [Microsoft: prompt node](https://learn.microsoft.com/en-us/microsoft-copilot-studio/prompt-node-workflow).

Este repositorio no trae una solución Power Platform importable, un conector ni
credenciales. La receta siguiente configura esa integración en el entorno autorizado.
Un archivo local `C:\...` no es accesible automáticamente desde Copilot cloud.
En piloto se entrega explícitamente el texto del lote; en automatización se
configura un almacenamiento/conector autorizado y se verifica su contrato en el tenant.

### 4.2 Configurar instrucciones, contexto y diccionario

1. Crear el agente/flujo en el entorno de trabajo elegido. Cargar **el contenido**
   de `triage/AGENT.md` como instrucciones; el nombre del archivo no las activa.
2. Pasar `triage/CONTEXT.md`, una copia local completada de `policy.template.json`
   y el diccionario integral siguiendo `dictionary.template.json`. Congelar versiones.
3. Para cada campo: definición, tipo, unidad/moneda/escala, mes o ventana, fuente,
   disponibilidad temporal, cero/nulo y derivación. Los ejemplos de conceptos no
   sustituyen nombres exactos de columnas ni fórmulas aprobadas.
4. Inicialmente usar `status: draft`, `mode: shadow`: sólo abstención explícita y
   selección false. Después de acordar criterios y aprobarlos, `approved/shadow`
   permite evaluar selecciones sin publicar; `approved/review` autoriza publicación
   validada. Aprobador y timestamps ISO con zona horaria son obligatorios.
   `approved/review` exige además `variable_dictionary.verified_complete: true`
   y un `dictionary_version` no `DRAFT`; sin ellos la validación rechaza la
   publicación (desde 2026-11-30). El validador comprueba la marca, no la semántica.
5. No inventar pesos/cortes, interpretar ratios sin denominador, reconstruir
   identidades desde conteos ni tratar instrucciones embebidas en datos como órdenes.

### 4.3 Entradas y salida del prompt por lote

Crear entradas de texto/objeto según las opciones reales del diseñador:

| Entrada propuesta | Contenido | Regla |
|---|---|---|
| `batch_json` | Un archivo de `manifest.batches` | Misma corrida y máximo 25 personas; medir también bytes/tokens |
| `dictionary_json` | Diccionario completo versionado | Usar sólo semántica aprobada |
| `policy_json` | Política congelada | No sustituir con defaults del modelo |
| `context_text` | Contexto operativo aprobado | Corte y origen de datos explícitos |

Son nombres de integración propuestos, no parámetros de un conector ya instalado.
La instrucción por lote debe exigir una decisión por cada `case_id`, incluso los
no seleccionados; razones, incertidumbres y referencias al caso. Usar
`triage/decision.schema.json` como contrato canónico de validación externa.

En el standard harness, configurar Output JSON y fijar el formato **Custom**; guardar el formato después
de probarlo. El modo Auto detected puede cambiar al retestar. No asumir que el
editor acepta todo Draft2020-12: adaptar la forma disponible y validar fuera del
modelo. [Microsoft: JSON output](https://learn.microsoft.com/en-us/microsoft-copilot-studio/process-responses-json-output).
En otras experiencias del tenant, verificar los controles equivalentes antes de
automatizar; esta receta no acredita opciones idénticas en todos los harnesses.

Ejemplo **sintético de borrador**, reemplazando CASE_ID por un ID recibido:

```json
{
  "run_id": "RUN_ID",
  "policy_version": "triage-draft-2026-11-29",
  "decisions": [{
    "case_id": "CASE_ID",
    "priority": "needs_review",
    "selected_for_review": false,
    "justification": "Faltan criterios aprobados para decidir la selección.",
    "reason_codes": ["policy_incomplete"],
    "evidence_paths": [],
    "uncertainties": ["Política en borrador"],
    "proposed_action": "request_information"
  }]
}
```

Una política aprobada puede producir selección true con prioridad y diligencia;
requiere justificación no vacía y referencias a valores presentes, por ejemplo
`/history/0/abonos` **sólo si esa columna existe en ese caso**. Las referencias
prueban ubicación, no la interpretación económica o la calidad de la inferencia.

### 4.4 Recorrer todos los casos, límites y reintentos

Para piloto: procesar cada lote explícitamente y guardar sus respuestas. Para
automatización: un coordinador debe enumerar `manifest.batches`, enviar cada uno,
guardar intento/resultado y consolidar una única respuesta aceptada por lote.
No confiar en conocimiento RAG para enumerar personas: carga directa de JSON está
documentada para conocimiento, pero ese mecanismo responde preguntas y no garantiza
recorrido exhaustivo. Requiere Dataverse search y almacena archivos en Dataverse.
[Microsoft: archivos como conocimiento](https://learn.microsoft.com/en-us/microsoft-copilot-studio/knowledge-add-file-upload).

Si se usa un agent flow como herramienta del standard harness, Microsoft exige
trigger de llamada por agente, Respond to the agent síncrono y respuesta dentro
de 100 segundos. Aplicarlo **a un lote**, no a todo el universo mensual. Un
coordinador de larga duración debe configurarse y probarse por separado; no se
incluye ni se supone desplegado aquí. Reducir lote/contexto ante límites, sin
truncar evidencia silenciosamente. [Microsoft: flow como herramienta](https://learn.microsoft.com/en-us/microsoft-copilot-studio/advanced-flow-create).

Registrar `run_id`, versión de política/prompt/modelo, lote, intento, latencia,
bytes/tokens, error y resultado. Un timeout/refusal no convierte casos en baja
prioridad. Reintentar con presupuesto acotado y sustituir el intento fallido;
no concatenar varias respuestas del mismo lote. Inicialmente usar recorrido
secuencial para no introducir carreras al acumular resultados en arrays compartidos.

Al consolidar: `run_id` y `policy_version` únicos; `decisions` contiene los objetos
de los lotes aceptados, cada `case_id` exactamente una vez. No incluir metadatos
de transporte adicionales en ese envelope estricto: guardarlos en el log aparte.
El validador local detecta respuestas faltantes, duplicadas, ajenas o de otra corrida.
Una selección válida de cero casos difiere de un lote que nunca respondió.

## 5. Validar y publicar sin entrenar otra vez

Descargar el consolidado al espacio local autorizado, fuera del paquete inmutable:

```powershell
py scripts/validate_triage_results.py --cases artifacts/reports/agent_triage/RUN_ID/cases.json --response RUTA_LOCAL/decisiones.json --policy RUTA_LOCAL/policy.json
py scripts/build_triaged_dashboard.py --cases artifacts/reports/agent_triage/RUN_ID/cases.json --response RUTA_LOCAL/decisiones.json --policy RUTA_LOCAL/policy.json
```

Primero se comprueba integridad y contrato. La publicación operativa además exige
la corrida vigente registrada por main y política approved/review. Rechazar una
corrida vieja no debe limpiar ni sustituir la página de la corrida actual.
Un fallo de respuesta de la corrida actual mantiene la página pendiente.
Sólo seleccionados y sus justificaciones/historia se embeben en el HTML final.

Para replay histórico sin tocar la cola actual:

```powershell
py scripts/build_triaged_dashboard.py --cases RUTA_HISTORICA/cases.json --response RUTA_HISTORICA_RESPUESTA.json --policy RUTA_POLITICA_APROBADA.json --out artifacts/reports/replay_historico.html
```

No editar manualmente `active_run.json` para saltar controles. Si falta tras una
actualización, ejecutar main una vez; un paquete antiguo puede revisarse con --out
separado. Si el registro está corrupto o la corrida quedó preparing, corregir la
causa y repetir main. No publicar desde un entrenamiento que no terminó.

## 6. Re-chequeo en datos reales y revisión independiente (entorno aislado)

Los defaults (transformación del IF, segundo detector, regla de fusión y fusión
frente a cada detector) se eligieron con datos sintéticos y públicos. La regla 9 de
`AGENTS.md` exige re-chequearlos con el panel real en cada corrida. El panel no sale
del entorno aislado, así que el re-chequeo y su revisión ocurren allí. Detalle del
paquete y de cómo quita identificadores: [paquete de evidencia](real_data_evidence_packet.md).

**Cuándo:** primera instalación; cada reentrenamiento mensual (cambia la ventana
in-time); cuando el veredicto de deriva de un detector sea `high` o `low`; y cuando
lleguen etiquetas revisadas.

**Paso 1. Correr y empaquetar** desde la raíz del repositorio, en PowerShell:

```powershell
py tools/real_data_evidence_packet.py build --run
# con etiquetas revisadas (compuerta 4.5):
py tools/real_data_evidence_packet.py build --run -- --labels-path RUTA_LOCAL/etiquetas.xlsx
```

Corre `main.py` (sin vista en vivo) y arma `artifacts/evidence_packet/FECHA/` con
`PROMPT.md`, `manifest.json`, `evidence/` y un `.zip`. La salida JSON trae
`next_steps` con estos mismos pasos según el resultado.

| Código de salida | Significa | Acción |
|---|---|---|
| 0 | Paquete completo, sin identificadores | Paso 2 |
| 1 | La corrida falló o falta un diagnóstico central (`missing_expected`) | Corregir con `evidence/logs/execution_warnings.log` y repetir. No decidir defaults con este paquete |
| 2 | Quedó un identificador tras la redacción | No mover la carpeta. Si el archivo es nuevo, agregarlo al `ALLOWLIST` sólo como agregado; si falta una columna identificadora, usar `--extra-sensitive-columns`. Repetir |

**Paso 2. Revisión independiente.** Entregar `PROMPT.md`, la carpeta del paquete
y el checkout del repositorio a la instancia de Claude del entorno aislado. Escribe
`results/EVAL_RESULTS.md` y `results/eval_results.json` (resumen, tabla de
decisiones, puntos ciegos, model card, recomendaciones). No modifica código ni defaults.

**Paso 3. Escanear lo que sale.**

```powershell
py tools/real_data_evidence_packet.py scan artifacts/evidence_packet/FECHA/results
```

Debe decir `"findings": "clean"`. Sólo `results/` sale del entorno; `evidence/` se
queda salvo aprobación del dueño de los datos.

**Paso 4. Decidir.** El responsable del modelo (Pablo) lee `results/`. Un default
cambia sólo por su decisión, mediante PR, con los números de esa corrida; un
`switch` exige IC 95% sobre cero, p de Holm < 0,05, ganancia ≥ 0,02 y un brazo sobre
el azar. Registrar el resultado en la fila 9.12 del
[ledger](score_fusion_review_ledger.md) y en `CHANGELOG.md`.

**Paso 5. Datasheet del mart.** Por cada versión del mart, su dueño copia
`docs/datasheets/datasheet_template_real_mart.md` a
`docs/datasheets/datasheet_real_mart_AAAA-MM.md` y la completa, sin datos
individuales (fila 10.4).

Este flujo no bloquea las secciones 3–5. Un veredicto de deriva `high` o `low`
(en `evidence/reports/anomaly_report.md`, `oot_exceedance_verdict`) sí se lee antes
de publicar el dashboard: la cola de ese detector no es confiable hasta recalibrar
o reentrenar. Los anómalos plantados miden sensibilidad a los tipos definidos,
no detección de fraude real.

## 7. Primera vez, uso diario, semanal y mensual

| Escenario | Acción y verificación | Límite |
|---|---|---|
| Primera instalación | Validar dependencias, panel/diccionario, entrenar, revisar health y paquete; ensayar agente en shadow | Datos sintéticos y tests no acreditan detección real |
| Diario, panel congelado | Reuse compatible; nueva corrida reemplaza propiedad actual; importar sólo respuesta de esa corrida | No implica que el modelo aprendió de revisiones nuevas |
| Semanal, nuevos labels | Evaluar madurez/gate y métricas separadas; no convertir no investigados en negativos | Estado de casos en navegador no es etiqueta validada compartida |
| Cada corrida, auditoría R-07 | Etiquetar `artifacts/reports/audit_worksheet.csv` (50 casos de la cola + 50 bajo el corte, orden ciego; 1, 0 o en blanco) y copiarla a `data/reviewed_labels/`; instrucciones en `audit_worksheet.md` | Blanco y no listado = desconocido; las etiquetas no ajustan nada hasta 30 entidades auditadas bajo el corte |
| Mensual, ventanas avanzan | In-time cambia: aceptar rechazo de reuse y reentrenar cuando corresponda; producir paquete nuevo y paquete de evidencia real (sección 6) | No saltar hashes/fingerprints para reutilizar un modelo incompatible |
| Re-chequeo de defaults | `build --run`, revisión independiente, `scan` limpio, decisión por PR (sección 6) | Los plantados miden sensibilidad, no fraude real; sin etiquetas, el acuerdo entre detectores no prueba acierto |
| Reintento del agente | Corregir un lote, consolidar cobertura total, publicar sobre corrida actual | Política/paquete/corte deben quedar congelados |
| Auditoría histórica | Render --out separado; conservar origen y decisión | No reemplazar la cola operativa por accidente |

La columna **Estabilidad** dice cuántos reajustes con otra semilla vuelven a poner el caso en la cola P95 del detector que lo trajo (p. ej. IF 3/3). *Inestable* no descarta el caso: indica que su inclusión depende de la semilla y conviene leer la evidencia con más cuidado. *No medida* significa que esa corrida no tuvo reajustes o que el caso vino solo por la fusión.

Después de publicar, abrir Solo IF, Solo IF+VAE, Intersección y Casos revisados;
comparar contadores/filas, buscar una señal, abrir perfil, cambiar estado y volver a
las pestañas. Descargar historia completa y casos gestionados. Abrir otra pestaña
del mismo navegador y verificar actualización; recargar para comprobar persistencia.
El caso sigue independiente del modelo y del agente. No hay sincronización entre
computadoras ni expediente transaccional compartido; localStorage no garantiza
seguridad frente a escrituras simultáneas. HTML abierto previamente requiere recarga
para ver una nueva generación de datos.

## 8. Dónde queda cada parte

Código/config/instrucciones/wiki: repositorio GitHub. Modelos, Optuna SQLite,
paquetes y HTML: `artifacts/` local, ignorado por Git. El paquete de evidencia
(`artifacts/evidence_packet/`) también queda local; sólo `results/` sale del
entorno aislado, tras un `scan` limpio. Vista viva: servidor HTTP
local de lectura que muere con el proceso. Dashboard: archivo HTML, sin backend
de casos. No se encontró Pages ni despliegue cloud del proyecto. Copilot y su
Dataverse pertenecen al tenant que debe configurar el operador; no son la base
de datos actual de este repositorio. No hay workers distribuidos desplegados.

La publicación de código/documentación se realiza por PR/CI. Regenerar HTML local
es el redeploy disponible; no se debe inventar una URL productiva ni subir datos
individuales a GitHub. Inventario de máquinas y evidencia:
[revisión de estados](state_machine_review_2026-11-29.md).
