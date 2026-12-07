# Runbook de despliegue y prueba, paso a paso

Para quien instala y prueba el proyecto por primera vez en el entorno aislado.
Creado: 2026-12-07 (main después de los PR #20–#27 y #29). Fuentes: `main.py --help`,
`configs/pipeline.yaml`, `tools/real_data_evidence_packet.py`, los scripts de
`scripts/` y `CHANGELOG.md`. Si un comando de aquí no coincide con `--help`,
manda `--help`: avisar para corregir este archivo.

**Cómo leerlo.** Haz los pasos en orden. Cada paso tiene seis partes:

- **Qué haces:** los comandos exactos, en PowerShell, desde la raíz del repositorio.
- **Por qué:** la idea en palabras simples.
- **Qué eliges:** las decisiones del paso y qué elegir si no sabes.
- **Qué cambió:** lo nuevo desde el 2026-11-30, para que no te sorprenda.
- **Sale bien si:** qué ver para pasar al siguiente paso.
- **Si falla:** qué hacer. No saltes un paso que falló.

Lo explicamos justo cuando lo necesitas: no hace falta leer otro documento
antes de empezar. Los enlaces son para profundizar.

## La idea en un minuto

El banco tiene un panel: una fila por persona y mes, con montos y conteos. El
proyecto busca filas **raras** con dos detectores que no se ponen de acuerdo de
antemano:

- **Isolation Forest (IF):** corta los datos al azar; lo raro queda solo en pocos cortes.
- **VAE:** aprende a dibujar lo habitual; lo que dibuja mal es raro.

Sus puntajes se pasan a una misma escala (p-valores conformales) y se **funden**
en uno (regla Cauchy). Las personas del 5 % más raro del último tramo de meses
(P95 del periodo OOT) forman la **cola de candidatos**. Un agente (Copilot) lee
la evidencia de cada candidato y elige cuáles merecen revisión, con motivos. El
analista investiga en un dashboard HTML.

Raro **no** es fraude. El modelo prioriza; la persona decide.

```mermaid
flowchart LR
    P1[1 Máquina] --> P2[2 Humo sintético] --> P3[3 Panel real] --> P4[4 Configurar]
    P4 --> P5[5 Corrida real] --> P6[6 Leer resultados] --> P7[7 Agente]
    P7 --> P8[8 Publicar dashboard] --> P9[9 Auditoría R-07]
    P6 --> P10[10 Paquete de evidencia] --> P11[11 Qué reportar]
```

| Paso | Tiempo aproximado | Necesitas |
|---|---|---|
| 1 Máquina | 10–20 min | Python 3.12+, red a PyPI o un espejo interno |
| 2 Humo sintético | 10–20 min (más ~8 min si corres los tests) | Nada más |
| 3 Panel real | 5 min | El CSV del mart |
| 4 Configurar | 15 min | Nombres reales de columnas |
| 5 Corrida real | Horas, según filas y CPU | Tiempo de máquina |
| 6 Leer resultados | 30–60 min | El paso 5 terminado |
| 7–8 Agente y dashboard | Según el tenant | Copilot configurado, política aprobada |
| 9 Auditoría R-07 | Lo que tarde el analista en 100 casos | Un analista |
| 10 Paquete de evidencia | 20 min más una revisión | Claude en el entorno aislado |

---

## Paso 1. Preparar la máquina

**Qué haces**

```powershell
py --version                          # 3.12 o superior
py -m pip install -r requirements-dev.txt
py setup_validator.py                 # revisa versión y paquetes
py main.py --help                     # debe imprimir las opciones
```

**Por qué.** El proyecto usa versiones mínimas de pandas, scikit-learn, torch y
otros paquetes. Si falta uno, una fase posterior falla horas después. Mejor saberlo ahora.

**Qué eliges**

- `requirements-dev.txt` (incluye las herramientas de test) frente a `requirements.txt`
  (solo para correr). Para probar, elige `requirements-dev.txt`.
- Una máquina sin acceso a PyPI: instala desde el espejo interno y, en cada corrida,
  agrega `--no-auto-install-deps`. Así el pipeline se detiene e imprime el `pip install`
  exacto en vez de intentar instalar solo.

**Qué cambió.** Nada en este paso.

**Sale bien si** `setup_validator.py` termina sin errores y `--help` lista
`--fusion-own-history` y `--iforest-numeric-view` (si no aparecen, tu copia es anterior al 2026-12-07).

**Si falla.** En Windows, `python` puede ser un acceso directo de la Store que no
hace nada: usa `py` o la ruta completa del intérprete (ver README, "Requisitos e instalación").

---

## Paso 2. Prueba de humo con datos sintéticos

**Qué haces**

```powershell
py main.py --quick --no-live-view
py -m pytest tests                    # opcional, ~8 min; debe decir "passed" sin "failed"
```

**Por qué.** Sin un CSV en `artifacts/data/data.csv`, el pipeline **inventa** un
panel pequeño (500 personas, 13 meses) con anomalías plantadas de cuatro tipos y
corre todo el flujo. Así compruebas que la máquina puede terminar una corrida
antes de gastar horas con datos reales.

**Qué eliges**

- `--quick`: corrida diminuta para probar. **No** sirve para decidir nada.
- `--no-live-view`: no abre el navegador con la vista en vivo. Quítalo si quieres verla
  (solo escucha en 127.0.0.1).

**Qué cambió**

- Ahora cada corrida escribe también `artifacts/reports/model_card.md`,
  `datasheet.md`, `error_taxonomy.md`, `audit_worksheet.csv` y el re-chequeo con
  anomalías plantadas (`real_data_default_check.md`). En el paso 6 se explica cada uno.
- Todo lo sintético va a carpetas `_dev` (por ejemplo `artifacts/tuning/_dev/`), para
  no pisar nunca los modelos oficiales.

**Sale bien si** la consola termina con `PIPELINE COMPLETE - artifact locations:`
y el log dice `CORRIDA DE DESARROLLO (datos sintéticos)`. En una máquina de 4 núcleos
tarda unos 13 minutos; la primera vez, el paso del mapa 2D (UMAP) compila y tarda más.

**Si falla.** Abre `artifacts/logs/execution.log` y busca la primera línea `ERROR`.
Casi siempre es un paquete o la memoria.

---

## Paso 3. Poner el panel real

**Qué haces**

```powershell
Copy-Item RUTA\DEL\MART\panel.csv artifacts\data\data.csv
# Recomendado: quitar los restos de la prueba de humo
Remove-Item artifacts\data\data.csv.synthetic.json, artifacts\data\ground_truth.parquet -ErrorAction SilentlyContinue
```

**Por qué.** El pipeline lee siempre `artifacts/data/data.csv`. Junto a la prueba de
humo quedaron dos archivos del generador: una **marca** que dice "este panel es
inventado" y las **respuestas** de las anomalías plantadas (`ground_truth.parquet`).
Con datos reales, ninguno de los dos debe aplicarse.

**Qué eliges**

- Columnas mínimas: una de mes (`codmes`, formato `AAAAMM` o fecha) y una de
  persona (`codclavepartycli` u otra). Con al menos 4 meses arranca; para una
  corrida útil, unos 12 o más (por defecto se reservan 2 de validación, 3 de test y
  los 3 últimos de OOT).
- No subas el CSV a GitHub. `artifacts/` está fuera de Git a propósito.

**Qué cambió (2026-12-07, PR #29).** Antes, si copiabas el panel real encima de
`data.csv` y dejabas la marca, la corrida seguía creyendo que era sintético:
guardaba los modelos en `_dev` y medía contra las respuestas del panel inventado.
Ahora la marca guarda tamaño y SHA-256 del archivo que describe; si no coincide, el
log dice `Synthetic marker ... describes a different file` y la corrida trata el
panel como **real** e ignora esas respuestas. Borrar los dos archivos sigue siendo
lo más limpio.

**Sale bien si** el log del paso 5 dice `Loading existing panel` y **no** dice
`CORRIDA DE DESARROLLO`.

**Si falla.** Si ves `CORRIDA DE DESARROLLO` con datos reales, borra los dos archivos
de arriba y repite.

---

## Paso 4. Configurar `configs/pipeline.yaml`

Es el **único** archivo que se edita. Una clave que no existe o un valor inválido
detiene la corrida y lista las claves válidas: es intencional.

**Qué haces.** Abre el archivo y quita el `#` solo de las líneas que necesites:

```yaml
data:
  identification_columns: [despuestocolaboradoragrupado, numedad, codmatricula]
  time_column: codmes
  entity_column: codclavepartycli
  document_type_column: tippartyidentificacion   # ya declarada en configs/pipeline.yaml
dashboard:
  identity_columns: [despuestocolaborador]
diagnostic:
  segment_column: NOMBRE_SEGMENTO     # opcional, para el desglose por segmento
```

**Por qué**

- `identification_columns`: columnas que **identifican** a alguien (nombre, puesto,
  matrícula). Nunca entran al modelo; si entraran, aprendería "quién es" en vez de
  "qué hizo".
- `time_column` y `entity_column`: si las dejas vacías se adivinan por el nombre.
  Si hay dos candidatas, la corrida se detiene y te pide declararlas.
- `document_type_column`: el tipo de documento viene como códigos (1 DNI, 2 carnet de
  identidad, 3 carnet de extranjería, 4 pasaporte, 5 libreta tributaria, 6 RUC,
  7 y L ficticios, a y b de tutor o representante). Sin declararlo, el modelo podría
  leer "6" como un número seis veces mayor que "1".

**Qué eliges**

| Clave | Elige | Si no sabes |
|---|---|---|
| `data.document_type_column` | `tippartyidentificacion` (confirmado por Pablo, ya viene declarada) | No la cambies. Todas las entidades se puntúan, también 7/L y a/b: el tipo es solo información |
| `features.panel_features` | `false` | Déjala así: en el mart real esas variables ya vienen calculadas |
| `fusion.own_history` | `false` | Déjala así. La corrida igual la mide (paso 6); se activa solo con decisión de Pablo |
| `diagnostic.stability_refits` | `3` | Déjalo. `0` ahorra tiempo pero quita la columna "Estabilidad" del dashboard |
| `diagnostic.segment_column` | Una categórica del panel | Déjala comentada |

**Qué cambió**

- `data.document_type_column` es nuevo (PR #20). Si la declaras y no existe en el
  panel, la corrida se detiene con la lista de columnas disponibles.
- `fusion.own_history` es nuevo (PR #22). Es un tercer detector, "historia propia",
  que compara a cada persona con su propio pasado. Está apagado por la regla del
  proyecto: **no se cambia un default hasta la corrida real**.
- El IF ya lee los montos sin transformar (`iforest_numeric_view: untransformed`,
  confirmado en 20 semillas nuevas). No hay que tocarlo.

**Sale bien si** la corrida del paso 5 arranca y el log muestra
`Configuration file: ... | sources: {...}` con tus valores.

**Si falla.** Lee el mensaje: dice qué clave falló y cuáles son válidas.

---

## Paso 5. Primera corrida con datos reales

**Qué haces**

```powershell
py main.py --no-live-view
```

**Por qué.** Esta corrida ajusta los dos detectores con los meses antiguos, elige
hiperparámetros con los de validación, mide en los de test y arma la cola con los
meses OOT (los 3 últimos), que **nunca** se usaron para ajustar nada. Así la cola se
parece a lo que pasará el mes que viene.

**Qué eliges**

| Quiero | Comando | Cuándo |
|---|---|---|
| Todo (recomendado la primera vez) | `py main.py --no-live-view` | Primera instalación, o cuando cambia la ventana de meses |
| Más búsqueda de hiperparámetros | `py main.py --full --no-live-view` | Si hay tiempo de máquina: 50 pruebas IF y 30 VAE en vez de 15 y 10 |
| Entrenar sin la suite diagnóstica | `py main.py --no-suite --no-live-view` | Si el tiempo apremia. Pierdes la estabilidad por caso |
| Reusar los modelos ya entrenados | `py main.py --reuse-trained --no-live-view` | Mismo panel, quieres repetir la suite. Si los datos cambiaron, se niega a propósito |
| Con etiquetas revisadas | agrega `--labels-path RUTA\etiquetas.xlsx` (o `.csv`) | Cuando existan (paso 9) |

No uses `--quick` con datos reales. No uses `--supervised`: las etiquetas reales
entran por `--labels-path` y la compuerta 4.5 decide si se pueden usar.

**Qué cambió**

- La fase 7d re-chequea los defaults con anomalías plantadas en el panel real, en
  cada corrida (ledger 9.8). Es diagnóstico: no cambia la cola.
- La fase 7b calcula el detector de historia propia aunque esté apagado, para medirlo.
- Al final se escriben la tarjeta del modelo, la ficha de datos y la hoja de
  auditoría (paso 6 y paso 9).

**Sale bien si** termina con `PIPELINE COMPLETE - artifact locations:` y la línea
`P95 agent evidence:` trae una ruta (no `unavailable`).

**Si falla**

- `chronological_split needs at least ...`: hay pocos meses. Consigue más o baja `--n-oot-periods`.
- `data.document_type_column ... no existe en el panel`: corrige el nombre en el paso 4.
- `P95 agent evidence: (unavailable ...)`: la fase 9a falló. El resto del reporte
  sigue, pero **no** se envía nada al agente hasta repetir la corrida con la causa corregida.
- Corrida cortada a la mitad: vuelve a correr el mismo comando. Optuna retoma donde quedó.

---

## Paso 6. Leer los resultados, en este orden

Todo está en `artifacts/reports/`. Lee en este orden: cada archivo responde una
pregunta que el siguiente da por respondida.

| # | Archivo | Pregunta que responde | Qué mirar |
|---|---|---|---|
| 1 | `artifacts/logs/execution.log` | ¿Terminó limpio? | Líneas `ERROR` y `WARNING`. `Tipo de documento (...)`: personas por grupo (ficticios, tutor). `IF numeric view=untransformed` |
| 2 | `datasheet.md` | ¿Qué datos se usaron? | Meses, filas, personas, faltantes y ceros. Las respuestas que solo sabe el dueño del mart dicen "pendiente": es normal |
| 3 | `model_card.md` | ¿Para qué sirve el modelo y para qué no? | Uso previsto, recall con intervalo de 95 % junto al azar, "Estado de la evidencia" |
| 4 | `real_data_default_check.md` | ¿Los defaults siguen siendo los mejores en ESTE panel? | Cada decisión dice `keep` o `switch`. `switch` exige IC 95 % sobre cero, p de Holm < 0,05 y ganancia ≥ 0,02. Mira `fusion_own_history` |
| 5 | `fusion_rule_review.md` | ¿La regla de fusión es la adecuada? | Recomendación y "Potencia y tamaño de muestra": cuántos casos revisados harían falta para detectar una ganancia de 0,02 |
| 6 | `anomaly_report.md` / `.html` | ¿Se movió algo respecto de lo esperado? | `oot_exceedance_verdict` por detector: `high` o `low` = deriva; no publiques esa cola sin avisar |
| 7 | `error_taxonomy.md` | ¿Qué tipo de casos domina la cola? | Grupos sobre o subrepresentados, incluido "Tipo de documento del titular" |

**Por qué.** Un número sin su intervalo y sin el azar al lado no dice nada. Con 5 %
de la gente en la cola, el azar ya "encuentra" un 5 %. Por eso la tarjeta pone ese
valor al lado de cada métrica.

**Qué eliges.** Nada: aquí solo se lee. Ningún default cambia por este paso. Si un
archivo dice `switch`, anótalo para el paso 11; decide Pablo, por PR.

**Qué cambió.** Los siete archivos de la tabla, salvo el log y el reporte, son nuevos
desde el 2026-11-30 (PR #14, #15, #20, #21, #23). Un archivo más antiguo que la
corrida no se cita: la tarjeta lo nombra como desactualizado.

**Sale bien si** los siete existen y tienen la fecha de esta corrida, y el log
**no** tiene `Default re-check failed`.

Antes del PR #29, el re-chequeo (fila 4) fallaba siempre con
`KeyError: 'fusion_cauchy'` y `real_data_default_check.md` no se escribía. Si ves
ese error, tu copia es anterior a la corrección: actualiza main.

**Si falla.** Un archivo ausente significa que su fase falló: busca su nombre en
`execution.log`.

---

## Paso 7. Entregar la cola al agente (Copilot)

**Qué haces.** Toma la ruta de `P95 agent evidence` del resumen final. La carpeta
`artifacts/reports/agent_triage/RUN_ID/` trae `cases.json`, `instructions.json`,
`manifest.json` y `batches/batch_00001.json`, etc. Cada lote va al agente con
`instructions.json`, el diccionario y la política. La receta completa del tenant
está en [Ejecución ML → agentes](execution_ml_agents_copilot.md), secciones 3 y 4.

**Por qué.** El modelo encuentra lo raro; el agente lee la historia de cada
candidato y dice si merece revisión y por qué. Un lote por vez, para no perder
casos por límites de tamaño.

**Qué eliges**

- Política `draft/shadow` hasta que los criterios estén aprobados: el agente solo
  se abstiene y no publica nada. `approved/review` permite publicar.
- Lotes pequeños (25 personas como máximo) si el tenant corta por tamaño.

**Qué cambió.** Desde el PR #25, al lado del paquete queda
`RUN_ID_case_stability.json` (cuántos reajustes vuelven a poner a cada caso en la
cola). El paquete sellado no cambia; el dashboard lo lee en el paso 8.

**Sale bien si** tienes un único JSON consolidado con una decisión por cada `case_id`.

**Si falla.** Un lote que no respondió no es un "no seleccionado": reintenta ese lote.

---

## Paso 8. Validar y publicar el dashboard

**Qué haces**

```powershell
py scripts/validate_triage_results.py --cases artifacts/reports/agent_triage/RUN_ID/cases.json --response RUTA_LOCAL/decisiones.json --policy RUTA_LOCAL/policy.json
py scripts/build_triaged_dashboard.py --cases artifacts/reports/agent_triage/RUN_ID/cases.json --response RUTA_LOCAL/decisiones.json --policy RUTA_LOCAL/policy.json
```

**Por qué.** El primer comando revisa que la respuesta sea de esta corrida, que no
falte ni sobre ningún caso y que la política sea válida. El segundo publica **solo**
los seleccionados, con sus motivos.

**Qué eliges.** Para revisar una corrida vieja sin tocar la actual, agrega
`--out artifacts/reports/replay_historico.html` al segundo comando.

**Qué cambió.** El dashboard muestra la columna **Estabilidad** (PR #25): por
ejemplo, "IF 3/3" significa que tres reajustes con otra semilla lo volvieron a poner
en la cola. *Inestable* no descarta el caso: pide leerlo con más cuidado. *No
medida* significa que la corrida no tuvo reajustes o que el caso vino solo por la fusión.

**Sale bien si** el dashboard abre, las pestañas muestran casos y el perfil
descarga la historia completa.

**Si falla.** El validador dice qué falta. Una corrida vieja se rechaza y **no**
reemplaza la página actual: es intencional. No edites `active_run.json` a mano.

---

## Paso 9. Auditoría R-07: las etiquetas que enseñan si el modelo acierta

**Qué haces.** Abre `artifacts/reports/audit_worksheet.csv` con las instrucciones
de `audit_worksheet.md`. Un analista marca cada fila con `1` (sospechoso tras
revisar), `0` (normal tras revisar) o la deja en blanco. Guarda la hoja llena en
`data/reviewed_labels/`. La próxima corrida la lee sola, o la pasas con `--labels-path`.

Antes de escribir en Excel, pon la columna `entity_id` en formato **Texto**: si Excel
la convierte en número, `000123` pasa a `123` y ya no coincide con el panel. Puedes
guardar como `.xlsx` o como CSV; con `,` o con `;` da igual.

**Por qué.** Si solo revisamos lo que el modelo marcó, nunca sabremos qué se le
escapó. La hoja mezcla 50 casos de la cola y 50 **por debajo** del corte, en orden
ciego, para que el analista no sepa cuál es cuál. Es la única forma honesta de medir aciertos.

**Qué eliges.** Blanco si no hay evidencia suficiente: el blanco cuenta como
"desconocido", nunca como "normal".

**Qué cambió.** La hoja es nueva (PR #24) y se escribe en cada corrida. La clave
para deshacer el orden ciego (`audit_worksheet_key.csv`) no se le da al analista.
Desde el PR #29 se leen `.xlsx` y CSV con `;` (lo que guarda Excel en español).
Antes, los dos fallaban y la corrida seguía sin etiquetas, sin que se notara.

**Sale bien si** la siguiente corrida registra la compuerta 4.5 en el log
(`Event-label gate 4.5:` en el resumen). Las etiquetas no ajustan nada hasta tener
30 personas auditadas por debajo del corte.

---

## Paso 9b. Devolver lo revisado al modelo y a la memoria de patrones

**Qué haces.** Cuando los analistas cierren casos, agrega a cada uno la columna `resultado`
(`confirmado`, `descartado` o `indeterminado`) y, si lo conocen, `patron` y `revisor`.
Luego: `python tools/pattern_memory.py intake casos.xlsx`. El comando valida, junta todo en
`data/reviewed_labels/reviewed_labels.csv` y te dice cuántos casos hay y qué pasa después.
Si los confirmados comparten un patrón: `python tools/pattern_memory.py candidates` muestra los
que encontró la corrida y `register` lo guarda con nombre, estado, quién lo decidió y por qué.

**Por qué.** "Cerrado" en el dashboard solo dice que el analista terminó. Sin `resultado`, el
modelo no sabe si el caso era real, y por eso el comando se niega a convertirlo en etiqueta.
El registro de patrones es la memoria: cada corrida comprueba que lo ya confirmado siga llegando
a la cola.

**Qué eliges.** `indeterminado` si no hay evidencia (cuenta como desconocido, nunca como
normal). Estado del patrón: `confirmed` (es real), `benign` (revisado y normal), `watch`
(en observación), `retired` (ya no aplica).

**Qué cambió.** Es nuevo: herramienta `tools/pattern_memory.py` y la fase 8e de `main.py`.
Decisión del dueño del proyecto (2026-12-07): el **carril de patrones** viene **encendido** (10 %
de la cola). Reserva esos lugares para entidades que coinciden con un patrón `confirmed` y quedaron
bajo el corte. Mientras el registro no tenga un patrón `confirmed`, no cambia nada. Para apagarlo:
`--pattern-lane-share 0` (o `fusion.pattern_lane_share: 0` en `configs/pipeline.yaml`).
Ojo: un patrón `confirmed` con firma floja llena el carril con casos normales; revisa `n_match`
antes de confirmar. `pattern_memory.md` dice cuántas entidades entraron solo por el carril, y
también cuántos casos confirmados (conjunto de oro) siguen en la cola. Con menos de 30 episodios maduros las etiquetas no
reentrenan nada; el registro sí funciona desde el primer patrón.

**Sale bien si** `artifacts/reports/pattern_memory.md` lista el patrón con veredicto `held`.
Si dice `leaking`, las entidades que quedaron bajo el corte están en `pattern_memory_leaks.csv`:
decide una persona qué hacer (ver `docs/pattern_memory.md`).
Mira también `drift_report.md`: si las variables del patrón salen `shifted`, la ventana de
entrenamiento se movió y esa es la causa probable (fase 8f; compara con la corrida anterior).

---

## Paso 10. Paquete de evidencia para la revisión independiente

**Qué haces**

```powershell
py tools/real_data_evidence_packet.py build --run
# revisión por la instancia de Claude del entorno aislado: ver PROMPT.md del paquete
py tools/real_data_evidence_packet.py scan artifacts/evidence_packet/FECHA/results
```

**Por qué.** Los defaults se eligieron con datos sintéticos y públicos. Este paquete
junta **solo agregados** de la corrida real (sin identificadores: los reemplaza por
seudónimos con una sal secreta y revisa todo el paquete antes de soltarlo) para que
un revisor independiente diga si se sostienen. `scan` revisa lo que sale antes de
que salga.

**Qué eliges**

| Código de salida | Significa | Haz |
|---|---|---|
| 0 | Paquete completo y limpio | Pasa a la revisión |
| 1 | La corrida falló o falta un diagnóstico | Corrige con `evidence/logs/execution_warnings.log` y repite |
| 2 | Quedó un identificador | No muevas la carpeta. Usa `--extra-sensitive-columns` o corrige y repite |

Solo `results/` sale del entorno, y solo si `scan` dice `"findings": "clean"`.

**Qué cambió.** Es nuevo (PR #15, #19); la salida trae `next_steps` con lo que
toca según el resultado. Detalle: [paquete de evidencia](real_data_evidence_packet.md)
y [runbook, sección 6](execution_ml_agents_copilot.md).

---

## Paso 11. Qué reportar de vuelta

Copia esta lista en el PR o en el mensaje a Pablo. Sin datos individuales.

- [ ] Commit de main que probaste (`git rev-parse --short HEAD`).
- [ ] Pasos 1–6 en verde, o el primero que falló y su línea de `ERROR`.
- [ ] Meses, filas y personas (de `datasheet.md`).
- [ ] Conteo de personas con ID ficticio (7/L) y de tutor (a/b), de la línea
      `Tipo de documento (tippartyidentificacion)` del log. Es solo información: todas
      se puntúan (decisión de Pablo, ledger 12.4).
- [ ] Cada decisión `keep`/`switch` de `real_data_default_check.md`, con su IC.
- [ ] Veredicto de deriva por detector.
- [ ] Código de salida del paquete y resultado de `scan`.
- [ ] Tiempo total de la corrida y memoria máxima, si la viste.

Lo que **no** debes hacer: cambiar un default, activar `fusion.own_history`,
subir datos de `artifacts/` a GitHub o mandar `evidence/` fuera del entorno.

## Glosario de bolsillo

| Término | En simple |
|---|---|
| OOT | Los últimos meses, apartados; nada se ajusta con ellos |
| P95 | El 5 % más raro de las personas en OOT |
| Fusión Cauchy | Forma de juntar dos puntajes sin que uno tape al otro aunque se parezcan |
| Conformal | Pasar cada puntaje a "qué tan raro sería esto entre los datos normales" |
| Anomalía plantada | Un caso raro inventado a propósito para ver si el modelo lo encuentra |
| Holm | Corrección por comparar muchas cosas a la vez, para no ver ganadores por suerte |
| `_dev` | Carpeta de lo que salió de datos sintéticos; nunca es oficial |
| Compuerta 4.5 | Control que decide si las etiquetas revisadas son suficientes para usarlas |
