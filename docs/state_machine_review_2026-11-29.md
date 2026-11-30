# Revisión de máquinas de estado — ledger y evidencia

Fuentes: código, configs/pipeline.yaml, artefactos locales, CI/PR y documentación primaria.
Creado: 2026-11-29. Modificado: 2026-11-29.
Estado: revisión y validación de código cerradas; release y checks consultables en PR #3.

| Trabajo | Responsable | Estado | Evidencia/cierre |
|---|---|---|---|
| Corrida, publicación, replay y colisiones de artefactos | Lead | Validado local | Registro de vigencia, corrupción y replay |
| Datos, entrenamiento, tuning, checkpoints y reuso | Bernoulli | Completado | Identidad de estudios y checkpoint verificado |
| Estados del dashboard, sincronización y flujos de navegador | Aristotle | Completado | Búsqueda, responsive y replay de pestañas/perfil |
| Diagramas e inventario completo del stack | Lead + workers | Completado | 32 familias; stack y diagramas |
| Investigación primaria y alternativas | Lead | Completado | Fuentes en inventario/runbook; sin DB/outbox ficticios |
| Cuatro rondas adversariales | QA/Lead + Cicero | Validado local | Cuatro rondas abajo y evidencia especializada |
| Validación y publicación | Lead | Código validado en CI | Release controlado por PR #3; ver enlaces al cierre |

Inventario inicial: checkout main limpio, sin PRs abiertas. CI del merge anterior
pasó (620 tests). Los fallos de ramas antiguas ya corregidos no son fallos actuales.
Stack conocido: CLI Python, archivos locales y Optuna SQLite; dashboards HTML
estáticos, localStorage por navegador, vista de progreso HTTP localhost. No consta
backend de casos compartido, despliegue cloud ni Copilot conectado.

Hipótesis local a refutar primero: la validez interna de un paquete no establece
que sea la corrida actualmente activa; un replay autorizado debe distinguirse de
la publicación operativa por defecto. No cambiar el contrato P95/selección del agente.

Reanudación funcional: configurar tenant/diccionario/política y evaluar shadow; consultar PR #3 para el estado de release. No publicar datos individuales/modelos en GitHub.

## Caracterización y elección previa

Windows/Python3.13.1, pandas2.3.1. `py -m pytest tests/test_publication_state.py -q`:
esperado rechazar un paquete viejo y conservar página nueva; real 1 FAILED,
el wrapper publicó OLD_CASE de old_run sobre pending/new_run. Ruta elegida:
registro atómico de propiedad actual (preparing/awaiting_agent), separado del
estado de publicación HTML. Un lock serializa escritores pero no prueba vigencia.
Alternativas rechazadas: parsear HTML como registro de control; usar JSONL de logs
best-effort como autoridad; agregar DB/outbox a un sistema local de archivos.
Coste: el destino operativo requiere registro de main; paquetes históricos usan
--out explícito separado. No cambia selección P95 ni la política del agente.
El registro pasa a awaiting_agent sólo al cierre satisfactorio de main, no al
crear el paquete: un fallo/cancelación posterior a Phase9a no autoriza publicación.

Spike `start_run -> end_run(success) -> phase_started -> end_run(failed)`:
real current_run seguía activo y JSONL tenía dos terminales contradictorios.
Elegido: terminal inmutable, cierre idempotente, liberar contexto activo y no
detener memoria/observación perteneciente a otra corrida. No borrar historia vieja.

Barra de progreso: `close -> update -> set_postfix` reabría eventos update con n=2
después de end/n=1. `test_closed_progress...` falló por dos eventos extra. Reparación
acotada: close terminal y actualizaciones tardías no-op, como instrumentación sin
efecto sobre cálculos. La suite diagnóstica tiene su propio iterador, no este Bar.

Aceptación científica: main medía salud latente en X_vae completo aunque comentaba
datos de ajuste. Se separó train+val mediante in_mask; un contraejemplo con in-time
constante y futuro variable muestra que el futuro podía rescatar un encoder sin
variación in-time. Se bloquea veredicto ausente/incompleto/no finito. Coste explícito:
un diagnóstico no calculable ahora detiene publicación; los gráficos opcionales
siguen siendo opcionales. No se cambian arquitectura ni umbrales P95.

Ronda adversarial de fallos: tras introducir registro, dos contraejemplos nuevos
fallaron: registro corrupto o run_id corrupto en el paquete vigente dejaban HTML
ready anterior. Se separaron rechazo de replay conocido (no tocar actual) y
autoridad/paquete actual inválidos (invalidar a pendiente). No equiparar ambos
errores. Se retuvieron tests de bytes de la página y ausencia de IDs seleccionados.


## Cuatro rondas y validación integrada

Entorno lead: Windows/PowerShell, CPython3.13.1, pandas2.3.1, CPU y Chromium headless.
Comandos desde raíz; logs detallados locales en artifacts/logs/state_review_*.log
(no se publican datos/modelos). Los documentos especializados retienen spikes,
fallos previos, alternativas y resultados por worker.

| Ronda | Comando/evidencia | Esperado | Resultado y límite |
|---|---|---|---|
| Ciencia/datos | `py -m pytest tests/test_acceptance_states.py tests/test_review_policy.py -q` + [training](state_machines_training.md) | Futuro no rescata aceptación; identidad de métrica/seed y pesos real | 20 passed lead; worker 41 passed +7 subtests; 42 split probes. Calidad de detección real no establecida |
| Estado/integración | `py -m pytest tests/test_publication_state.py tests/test_run_lifecycle.py tests/test_triaged_dashboard.py -q` | Registro actual, cierre terminal, replay separado y selección exacta | Recuperación final 22 passed tras revisión independiente; flujos downstream incluidos en suite amplia |
| Fallos/seguridad | [Dashboard](state_machines_dashboard.md), [monitor](state_machines_monitor.md), tests de corrupción | No filtrar casos ante JSON/hash/autoridad inválidos; transporte no inventa terminal | Worker UI 12 passed +20 subtests; monitor final 37 passed. Sin garantía de escritura multiarchivo ni defensa contra operador que sustituye hashes |
| Flujos/release | `py -m pytest tests/test_analyst_dashboard.py -k operational_replays -q` y main real | Setup, diario, semanal, reemplazo mensual, todas pestañas/perfil/CSV, 390/768/1440 | Replay navegador passed, sin page errors; búsqueda/CSS fallaron antes y se corrigieron. Fixtures sintéticos, Chromium; no tenant real |

Validación amplia: `py -m pytest tests -q --tb=short` → **658 passed,
92 subtests passed, 11 warnings, 498.93s**. Se inició antes del cierre de los
últimos tests de monitor/recuperación; el rerun focal y CI cubren esos deltas.
`py -m pytest tests/test_live_connection_state.py tests/test_live_progress.py tests/test_publication_state.py tests/test_run_lifecycle.py tests/test_acceptance_states.py tests/test_training_provenance.py -q --tb=short`
→ **76 passed +7 subtests, 57.00s**, antes del último wrapper de recuperación.
Contratos/progreso vendorizados: **21 passed**; sin editar su implementación.

Corrida real: `py main.py --best-params --quick --no-live-view --no-console-ui --skip-dependency-check`
→ exit0, corrida 3837fd8a0587; 43 candidatos en paquete P95 íntegro, un único
run_ended/success y registro awaiting_agent. Verificación posterior independiente:
verified_package + JSONL + HTML pendiente sin data-id, passed. Panel sintético
500x12 y modelos compatibles anteriores; no reentrenamiento ni validación de fraude.
Reporte y HTML locales regenerados; ningún tenant/site cloud fue desplegado.

Revisión independiente adicional: llamada directa run_pipeline fallida dejaba
contexto activo y bloqueaba reintento. Dos tests RuntimeError/KeyboardInterrupt
fallaron antes del cambio. Wrapper acotado dentro del lock cierra únicamente el
contexto creado por la llamada y conserva contextos previos; mantiene API/CLI.
Corrupción de identidad, JSON ilegible y archivo de paquete eliminado se comprueban
por separado: invalidan la página actual. Un replay viejo conocido la conserva.

`py scripts/quality_gate.py --base-ref origin/main` → QUALITY PASSED, sin ampliar
baseline (93 excepciones legacy). `git diff --check` pasó. `py docs/build_docs.py`
regenera la documentación HTML con diagramas y capítulo especializado Copilot.

## Límites y siguiente paso

No se aprobaron mapeos/capacidad/política investigativa ni se midió ganancia de
fraude. Copilot necesita configuración del tenant y evaluación shadow posterior.
Persistencia localStorage no es expediente concurrente multiusuario; timeout de
fetch pendiente permanece sin límite y pérdida de conexión requiere recarga.
Checkpoint legacy requiere reentrenar; callback arbitrario exige identidad
explícita del operador; sólo hay reemplazos atómicos individuales.

Revisión de código cerrada y recuperación comprobada abajo. No quedan workers
editando código. Release controlado por PR #3; no se fusiona con checks fallidos.


Cierre local de recuperación: `py -m pytest tests/test_publication_state.py tests/test_run_lifecycle.py -q --tb=short`
→ **22 passed, 8.75s**. Revisión independiente revalidó eliminación de paquete,
RuntimeError/KeyboardInterrupt y preservación de contexto previo. Un test de
eliminación esperaba ValueError incorrectamente; la API emite FileNotFoundError.
Se precisó el oráculo por causa y se conservaron las aserciones de ausencia de
casos y página pendiente. No se debilitó la conducta exigida ni el baseline.


## Evidencia remota y cierre documental

Código revisado: 1ad19ce. [PR #3](https://github.com/Mirloct/MV_v1/pull/3).
Ambos CI de código pasaron:
[push](https://github.com/Mirloct/MV_v1/actions/runs/46347783795) y
[pull request](https://github.com/Mirloct/MV_v1/actions/runs/46347818137).
Push: **676 passed, 121 warnings, 186.85s**, Python3.13.18/Linux; complexity gate
passed. Las advertencias registran migraciones futuras de pandas/sklearn/SciPy,
correlación de fixture constante y dependencias; no se ocultaron ni se declaran
resueltas. Compatibilidad con pandas4/SciPy1.19 queda sin certificar.

Chequeo documental independiente: fuentes existentes, anchors HTML, JSON de ejemplo
validado contra decision.schema.json y fences balanceados, passed. Chromium real
renderizó **20/20 diagramas**, cero errores de página/parse y sección Copilot presente;
screenshot local en artifacts/logs/state_review_documentation.png. Primer intento
sin executablePath falló por navegador Playwright no instalado para esa revisión;
se usó Chrome instalado explícitamente como los tests existentes. Ningún skip.

El cierre posterior es sólo documentación y HTML generado; el estado final de
checks/merge está en PR #3. La integración conserva CI para todos los commits.
Siguiente trabajo de producto: diccionario y criterios/capacidad aprobados, tenant
Copilot y evaluación prospectiva a capacidad fija; no son features desplegadas.

## Addendum 2026-11-30 — handoff no bloqueante

La Fase 9a ahora produce `instructions.json` dentro del paquete y no controla la
ejecución de la suite, interpretabilidad o reportes. Un fallo se registra como
`package_unavailable`; la página del analista permanece sin casos y no existe
fallback. Pruebas focalizadas cubren exportación, hashes, contratos, registro y
render de estado degradado. El diagrama vigente está en
`docs/execution_ml_agents_copilot.md`.

Evidencia local final: suite raíz **681 passed, 92 subtests, 11 warnings** en
525.65s; gate de complejidad passed sin ampliar las 93 excepciones legacy.
Una corrida `--reuse-trained --quick` con `export_agent_package` forzado a
`OSError` terminó con exit0: Fase 9c 162.16s, Fase 9d 76.78s, interpretabilidad
IF/VAE, workbook y Fase 11 completadas. El registro quedó `package_unavailable`
y el reporte mostró la degradación sin candidatos. Una corrida posterior
`--best-params --quick` restauró `awaiting_agent`, verificó 43 casos, manifiesto,
hashes e `instructions.json` ligados al run_id; dashboard pendiente sin `data-id`.
