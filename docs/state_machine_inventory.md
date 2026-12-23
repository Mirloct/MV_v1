# Inventario de máquinas de estado y límites operativos

Fuentes: main.py, src/, scripts/, configs/pipeline.yaml, integración vendorizada
ifvae_diag, tests y GitHub API. Creado: 2026-11-29. Modificado: 2026-12-23 (agente local y alertas pasadas).
Este inventario cubre las familias de estados implementadas encontradas en el
recorrido del código; no afirma haber probado todas sus combinaciones posibles.
Los estados de la aplicación, del modelo, del transporte y del expediente son
dimensiones distintas. Un único enum global mezclaría estados válidos e incompatibles.

## Stack, almacenamiento y despliegue observados

| Componente | Ubicación | Persistencia / autoridad |
|---|---|---|
| CLI/orquestador | main.py y tres wrappers | Un proceso por corrida; lock OS en artifacts/.pipeline.lock |
| Configuración | configs/pipeline.yaml | Defaults < archivo < overrides protegidos/código < CLI; validación antes de usar |
| Panel y labels | artifacts/data; data/reviewed_labels | Panel local; labels humanos sensibles fuera de Git |
| Modelos | src/models; artifacts/models | joblib/PyTorch; sintéticos en _dev; confianza local requerida |
| Tuning | artifacts/tuning; src/models/_optuna_storage.py | SQLite de Optuna; NullPool, no servidor multiusuario |
| Artefactos/exportación | artifacts/reports | Archivos locales; paquetes versionados por run_id |
| Propiedad de publicación | artifacts/reports/agent_triage/active_run.json | Registro requerido separado de logs; actualiza main bajo lock |
| Dashboard analista | artifacts/reports/analyst_dashboard.html | HTML estático; top 5% en el orden del agente local, o en el orden estadístico si el agente falla |
| Agente local | agentic/; artifacts/reports/agent_decisions | Dentro del proceso de main.py; una carpeta por intento; agent_audit.jsonl encadenado por hash |
| Alertas y revisiones | alertas_pasadas/; review_memory/ | CSV/Excel locales fuera de Git; se leen después de puntuar |
| Casos y filtros | navegador | localStorage para estado del caso; memoria DOM para tab/búsqueda/modal |
| Vista viva de ML | src/reporting/flow_visualization.py | HTTP sólo 127.0.0.1, daemon del proceso, lectura de JSONL |
| Documentación | docs/, CONTEXT.md, CHANGELOG.md, triage/ | Markdown versionado + docs/documentation.html generado |
| CI/publicación código | GitHub Actions y PRs | Repo Mirloct/MV_v1; no archivos individuales ni modelos |
| Copilot/Power Platform | Tenant externo por configurar | No está desplegado/conectado por este repositorio |

Inventario remoto inicial: cero PRs abiertas; Pages devolvió 404; deployments=[];
CI del merge anterior pasó 620 tests. No se encontró backend de expedientes,
base compartida de casos ni worker cloud. Los workers de esta revisión son agentes
de ingeniería temporales, no servicios del producto. Regenerar HTML local y publicar
código/docs es el redeploy disponible; no se inventa un sitio productivo.

## Registro de familias de estados

| ID | Máquina y fuente | Estados / transiciones | Invariante y recuperación |
|---|---|---|---|
| M01 | Config/CLI — config_file.py, PipelineConfig | default → archivo → override protegido/CLI; inválido → rechazo | No ignorar claves desconocidas; fuente efectiva registrada |
| M02 | Dependencias — dependency_check.py, ifvae bridge | comprobando → instalado/disponible; falta → instalar o error; paquete opcional unavailable | Fallo de requisito bloquea; diagnóstico opcional declara causa |
| M03 | Exclusión mutua — run_lock.py | libre → adquirido → liberado; contendido → rechazo | OS libera tras cierre/crash; no borrar locks por PID supuesto |
| M04 | Fuente de datos — loader.py | inexistente → sintético+marker; existente → real/sintético según procedencia | Separar _dev; no reinterpretar un sintético como real por terminar bien |
| M05 | Contratos de filas — assumptions/zero filter | cargado → retenido/excluido; claves/tiempos inválidos → error | Historia exportada sólo de filas retenidas; no reconstruye fuentes eliminadas |
| M06 | Partición temporal — splits.py, main | panel válido → train/val/test/OOT disjuntos; ventana corta → reducción validada | Tiempo estrictamente ordenado; no tune en test/OOT |
| M07 | Preprocesador — pipeline.py, mixed_view.py | unfitted → fit train → transform; categoría nueva → token según política | Mismo orden/layout; no ajustar scaler/vocab con holdouts |
| M08 | Modo de ejecución — main/wrappers | tune/no-tune/reuse; best-params → reuse sin suite | Reuse no entrena; no YAML viejo como fallback silencioso |
| M09 | IF — iforest.py | unfitted → estudio → selección → refit → guardado; reuse → cargado | Procedencia de objetivo/semilla incluye identity; ver revisión de entrenamiento |
| M10 | Optuna — ambos tuners | WAITING/RUNNING → COMPLETE/FAIL; RUNNING abandonado se falla al entrar | Sólo propietario de entrenamiento único; no liveness multiworker garantizada |
| M11 | VAE epochs — vae.py/mixed_vae.py | fresh/resume → epoch → mejoría/plateau → stop → mejor peso | Schedule fijo; reanudar restaura estado, no mezcla procedencias |
| M12 | Pareja checkpoints — vae.py | latest compatible → best con digest/config correctos; legacy → quarantine; foreign/corrupt → error | Dos archivos atómicos separados, no transacción conjunta; guardar evidencia y reentrenar |
| M13 | Artefacto reusado — reuse_contract.py | ausente/incompatible → retrain; fingerprint/hash/layout coincidente → load | Dimensión igual no prueba compatibilidad; cambios in-time pueden exigir fit |
| M14 | Salud/aceptación — model_acceptance.py | sin medir → medida in-time → ok/warning o crítico/no disponible → bloqueo | Test/OOT no deciden aceptación; gráficos opcionales no sustituyen salud requerida |
| M15 | Umbral estadístico — thresholds.py | percentil; POT → ajustado o fallback percentil con razón | Calibración en val; extrapolación no es garantía de FPR real sin negativos verificados |
| M16 | Bandas/candidatos — review_policy.py, oot_report.py | scores OOT deduplicados → cortes → unión P95 y empates | Ranks sólo presentación; checkpoint IF P95 in-time no es universo OOT |
| M17 | Explicación — interpretability | disponible/row_present; presupuesto/fallo/ausencia → unavailable | Ausente no significa normal; no causalidad ni fraude probado |
| M18 | Paquete — agent_export.py/agent_handoff.py | validación → staging → rename/publicado; error → unavailable y limpieza | Manifiesto + hashes + instructions.json; no bloquea suite/reportes; paquete publicado es inmutable |
| M19 | Propiedad actual — publication_state.py | preparing → awaiting_agent o package_unavailable al cierre; nueva corrida sustituye propietario | Sólo awaiting_agent puede publicar; antiguo no puede ocupar el destino operativo |
| M20 | Política del agente — triage_results.py/triage | draft/shadow → abstención; approved/shadow → simulación; approved/review → elegible | Aprobación declarada no prueba semántica ni autenticidad; no selection por score automático |
| M21 | Respuesta — triage_results.py | recibida → schema/versión/cobertura/evidencia válidos o rechazo | Cada candidato una vez; nulos/refusal no se convierten en prioridad baja |
| M22 | Publicación — triaged_dashboard.py | pendiente → validando → temporal → ready; error actual → pendiente; replay viejo → rechazo sin mutación | Sólo selected_for_review y motivos; cero válido ≠ falta de respuesta; replay separado con --out |
| M23 | Expediente — analyst_dashboard.py | sin_revision ↔ en_revision ↔ cerrado | Independiente de clasificación/prioridad; reset borra registro local |
| M24 | Vista de casos — analyst_selection/dashboard | pending/ready/technicallegacy; tab × búsqueda × modal | Default pending; técnico explícito; buscar estado actual, no opciones del select |
| M25 | Persistencia del navegador | memoria → JSON localStorage → recarga/evento externo; error → estado explícito | Misma ruta/entidad conserva estado; no DB compartida ni escrituras simultáneas seguras |
| M26 | Corrida observable — observability.py | activo → success/failed/cancelled/stopped_early/skipped | Terminal inmutable, cierre idempotente, contexto liberado; últimos dos reservados sin caller CLI actual |
| M27 | Fases y progreso — logging_config/progress | start → update → complete/fail/end | Barra cerrada no reabre; cancelación se refleja en terminal y nodo interrumpido |
| M28 | Monitor — flow_visualization.py | sin eventos/en curso/terminal; transporte puede perderse | Desconexión no demuestra fallo del modelo; ver revisión específica del monitor |
| M29 | Labels/gobernanza — event_labels/label_gate/event_supervision | no_file/empty/contract_error/loaded; madurez; rojo/ámbar/verde_condicionado | Umbrales internos heurísticos, no estándares universales; no investigado ≠ negativo |
| M30 | Diagnósticos/reporte — ifvae_*/sensitivity/report | not_requested/unavailable/executed/failed; representación HTML/MD | Capítulos opcionales con causa; reporte ML es snapshot anterior al agente |
| M31 | Recursos/observadores — console_ui/resource_monitor | disabled → started → sampling → stopped; callback fallido → desconectado | Instrumentación no modifica cálculos; un observador no tumba trabajo |
| M32 | Release — git/CI | modificación → tests/revisión → PR → CI → merge/publicación | Fallo histórico de rama no equivale a main fallando; no merge sin checks exigidos |
| M33 | Modo de ensamble — main._check_ensemble_mode, src/models/fusion.py | score_fusion None → resuelto (fusión si no hay stacking); stacking ∧ fusión → rechazo; fusión → calibrar en val → fusionar → alarma de deriva OOT → cola `fusion` | Calibración sólo con val; ningún p=1 empata (sorpresa); todo individuo del Excel fusionado es candidato del agente; detalle en score_fusion.md |
| M34 | Agente local — agentic/run.py | deshabilitado o sin top 5% → no corre; lista leída → expertos → cola validada; error → orden estadístico con causa | No cambia puntajes ni selección; sin red ni programas hijos mientras decide; un registro de auditoría editado lo detiene |
| M35 | Alertas pasadas — past_alerts.py | mes nuevo → sale y se guarda; mes ya alertado → no sale; archivo ilegible → no se exporta top 5% y el dashboard muestra la lista completa | Se guarda sólo si se publicó el dashboard; sintético y real usan archivos distintos |

Las familias M18 a M22 describen el paquete y la publicación del agente **externo**, que es opcional.

Detalle y pruebas: [entrenamiento](state_machines_training.md),
[dashboard](state_machines_dashboard.md), [monitor](state_machines_monitor.md),
[ledger y revisión](state_machine_review_2026-11-29.md).

## Diagrama de estados ortogonales principales

```mermaid
flowchart TD
    A[Lock de artifacts] --> B[Corrida activa]
    B --> C[Registro preparing y página pendiente]
    B --> D[ML y aceptación in-time]
    D --> T5[Top 5% sin lo ya alertado]
    T5 --> AL[Agente local ordena]
    AL --> DB[Dashboard publicado]
    AL -->|fallo| OE[Orden estadístico] --> DB
    DB --> AP[Guardar alertas pasadas]
    D --> E{Paquete P95 e instrucciones}
    E -->|disponible, agente externo opcional| G[Registro awaiting_agent]
    E -->|no disponible| P[Registro package_unavailable]
    D --> F[Suite, interpretabilidad y reportes]
    E --> F
    P --> F
    G --> H[Respuesta externa completa]
    H --> I{Es la corrida vigente}
    I -->|no| J[Rechazar sin tocar página actual]
    I -->|sí| K{Política review y validación}
    K -->|no| L[Pendiente sin datos]
    K -->|sí| M[Publicar sólo seleccionados]
    M --> N[Estado del expediente en navegador]
    D -->|fallo o cancelación| O[Terminal y preparing bloqueado]
```

```mermaid
stateDiagram-v2
    [*] --> Active
    Active --> Success: cierre normal
    Active --> Failed: excepción
    Active --> Cancelled: interrupción
    Active --> StoppedEarly: API reservada
    Active --> Skipped: API reservada
    Success --> Success: reintento idempotente
    Failed --> Failed: reintento idempotente
    Cancelled --> Cancelled: reintento idempotente
```

Transiciones entre terminales diferentes están prohibidas. Un nuevo intento crea
otro run_id; no reabre el mismo contexto. Observación best-effort no es registro
transaccional de autorización. Una muerte abrupta puede dejar el log incompleto;
el siguiente proceso crea propietario nuevo bajo lock.

```mermaid
stateDiagram-v2
    [*] --> Preparing
    Preparing --> AwaitingAgent: main termina y registra paquete
    Preparing --> PackageUnavailable: export falla; reportes terminan
    AwaitingAgent --> Preparing: comienza otra corrida
    PackageUnavailable --> Preparing: comienza otra corrida
    Preparing --> Preparing: fallo o cancelación, no autoriza publicar
```

```mermaid
stateDiagram-v2
    [*] --> Pending
    Pending --> Validating: respuesta de la corrida actual
    Validating --> Ready: revisión aprobada y contrato correcto
    Validating --> Pending: error, respuesta parcial o render fallido
    Ready --> Pending: nueva corrida o respuesta actual inválida
    Ready --> Ready: replay viejo rechazado sin mutación
```

```mermaid
flowchart LR
    A[Train y val] --> B[Medir actividad latente]
    B --> C{Medición completa y finita}
    C -->|no| D[Bloquear publicación]
    C -->|sí| E{Veredicto crítico}
    E -->|sí| D
    E -->|no| F[Continuar evaluación y OOT]
    G[Test y OOT] --> H[Diagnóstico descriptivo independiente]
```

## Inconsistencias reproducidas y corregidas

- Publicar paquete válido antiguo sobre pending de una corrida nueva: ahora
  requiere propietario actual y ruta registrada antes de invalidar el HTML.
- Cierre de corrida success seguido de failed y eventos tardíos: ahora cierre
  inmutable/idempotente y ContextVar liberado, sin dañar tracing de otra corrida.
- update después de close reabría una barra: ahora no-op sin cambiar contadores.
- Salud latente usada para aceptar el modelo se calculaba en todo X, y una
  excepción dejaba pasar sin veredicto: cohortes in-time y fallo explícito.
- Trials IF de otra métrica/semilla podían satisfacer el presupuesto actual;
  fingerprint semántico impide reutilización accidental, incluso con study_tag.
- Best VAE de otro entrenamiento podía reemplazar pesos conservando procedencia
  original: pareja con digest/config/split/epoch y verificación antes de mutar pesos.
- Buscar cerrado encontraba selects cuyo estado era sin revisión: se busca texto
  de datos y estado actual; innerText tampoco resolvía el contraejemplo.
- Columna mobile se extendía y ocultaba columnas sin scroll alcanzable: ancho
  acotado y pruebas de desplazamiento/perfil/descarga reales.

Los tests existentes verdes no detectaban todos esos casos. Se conservaron
contraejemplos antes de implementar y se ejecutaron rondas acotadas después.
Resultados por comando/entorno están en el ledger y documentos de cada worker.

## Patrones considerados y decisión

| Patrón | Frontera real aquí | Decisión / coste |
|---|---|---|
| Lock pesimista de archivos | main y publisher escriben artifacts | Reusar lock OS; serializa operaciones pero no sustituye verificación de run_id |
| Reemplazo atómico | Registro/HTML/checkpoint individuales | Temporales en el mismo filesystem + replace; no promete transacción multiarchivo ni durabilidad ante pérdida de energía |
| Connection pooling | Optuna SQLite local | Ya usa NullPool; no introducir pool de DB de casos inexistente; no multiproceso/NFS certificado |
| Outbox | Ninguna transacción DB + broker actual | No implementar. Si se incorpora Dataverse/backend, estado+evento deben compartir transacción y consumidor idempotente |
| Optimistic locking | No hay expediente backend compartido | No simular con localStorage; al introducir backend usar versión/ETag y conflicto explícito |
| Máquina formal global | Numerosas dimensiones ortogonales | No reescribir todo en un framework; guardias pequeños con invariantes y pruebas observables |
| Registro modelo/alias | Versiones de artefactos | Propiedad actual explícita; no añadir MLflow como dependencia para resolver este fallo de archivos |

No existe garantía transaccional de escrituras simultáneas localStorage, ni
autenticidad contra un operador que sustituye archivos y hashes. No se añaden
servicios sólo porque un patrón sea popular. Fuentes primarias aplicables:

- [Python3.13 os.replace](https://docs.python.org/3.13/library/os.html#os.replace): sustitución individual atómica si tiene éxito; filesystem importa.
- [Optuna FAQ](https://optuna.readthedocs.io/en/stable/faq.html): límites de SQLite/parallelismo; local4.9 y CI5.1 se prueban por separado.
- [MDN localStorage](https://developer.mozilla.org/en-US/docs/Web/API/Window/localStorage) y [storage event](https://developer.mozilla.org/en-US/docs/Web/API/Window/storage_event): origen/documentos, persistencia y eventos; file:// no es contrato portable entre navegadores.
- [Microsoft Outbox](https://learn.microsoft.com/en-us/samples/azure-samples/cosmos-db-design-patterns/transactional-outbox/): necesita la frontera transaccional que hoy no existe en el registro de casos.
- [scikit-learn leakage](https://scikit-learn.org/stable/common_pitfalls.html): no elegir modelos con información de test.
- [Prefect estados](https://docs.prefect.io/v3/concepts/states): ejemplo comparativo de separar ejecución/transporte y transiciones terminales; no se adopta su runtime.
- [MLflow Registry](https://mlflow.org/docs/latest/ml/model-registry/workflow/): versiones y aliases explícitos como referencia de procedencia; no es una prueba de que el proyecto ya lo use.

Consulta: 2026-11-29. Estas fuentes informan decisiones técnicas; no acreditan
calidad investigativa del modelo ni preferencias universales de usuarios.
La revisión de usabilidad usa tareas sintéticas observadas en navegador, no entrevistas
con analistas reales. No se inventó investigación de usuarios o de competidores.

## Operación y recuperación

Flujo de ML a intervención de agentes y apartado especializado de Copilot:
[manual de ejecución](execution_ml_agents_copilot.md). Al fallar, identificar capa:
datos/aceptación → reparar/reentrenar; paquete → restaurar bytes/procedencia;
respuesta → corregir y consolidar; vigencia → no saltar registro, ejecutar main o
usar replay separado; navegador → recargar y revisar estado de almacenamiento.
La vista de reporte es snapshot; no se sincroniza en vivo con un HTML abierto.

Rollback: revertir commits de esta revisión y regenerar artefactos con versiones
compatibles. Eso retira nuevas garantías de procedencia; no renombrar estudios
viejos a identidades nuevas ni mezclar checkpoints para intentar recuperarlos.
Conservar evidencia sensible sólo local. Casos/paquetes/modelos no se suben a GitHub.
