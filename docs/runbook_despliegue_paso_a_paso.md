# Runbook de despliegue y prueba, paso a paso

Para quien instala y prueba el proyecto por primera vez en el entorno aislado.
Si un comando de aquí no coincide con `py main.py --help`, manda `--help` y avisa para corregir este archivo.

**Cómo leerlo.** Haz los pasos en orden; no saltes uno que falló. Cada paso tiene:

- **Qué haces:** los comandos, en PowerShell, desde la raíz del repositorio.
- **Por qué:** la idea en palabras simples.
- **Qué eliges:** las decisiones y qué elegir si no sabes.
- **Novedad:** solo lo que cambió y te puede sorprender (una línea).
- **Sale bien si / Si falla:** cómo saber que puedes seguir, y qué hacer si no.

No hace falta leer otro documento antes de empezar; los enlaces son para profundizar.

## La idea en un minuto

El banco tiene un panel: una fila por persona y mes, con montos y conteos. El
proyecto busca filas **raras** con dos detectores que no se ponen de acuerdo de
antemano:

- **Isolation Forest (IF):** corta los datos al azar; lo raro queda solo en pocos cortes.
- **VAE:** aprende a dibujar lo habitual; lo que dibuja mal es raro.

Sus puntajes se pasan a una misma escala (p-valores conformales) y se **funden**
en uno (regla Cauchy). Las personas del 5 % más raro del último tramo de meses
(P95 del periodo OOT) forman la **cola de candidatos**. Ese paso no usa etiquetas:
el modelo **no supervisado** decide quién entra.

Después, un **agente local** ordena esa cola con tu lista de variables. No agrega ni
quita personas. El analista investiga en un dashboard HTML. Nada sale del equipo.

Raro **no** es fraude. El modelo prioriza; la persona decide.

```mermaid
flowchart LR
    P1[1 Máquina] --> P2[2 Humo sintético] --> P3[3 Panel real] --> P4[4 Configurar]
    P4 --> P5[5 Corrida real] --> P6[6 Leer resultados] --> P7[7 Revisar la cola]
    P7 --> P8[8 Anotar lo revisado] --> P9[9 Auditoría R-07]
    P9 --> P9b[9b Devolver lo revisado]
    P6 --> P10[10 Paquete de evidencia] --> P11[11 Qué reportar]
```

| Paso | Tiempo aproximado | Necesitas |
|---|---|---|
| 1 Máquina | 10–20 min | Python 3.12+, red a PyPI y a GitHub, 2.6 GB de disco para el modelo |
| 2 Humo sintético | 5–20 min (más ~8 min si corres los tests) | Unos 7 GB de memoria libre |
| 3 Panel real | 5 min | El CSV del mart |
| 4 Configurar | 15 min | Nombres reales de columnas |
| 5 Corrida real | Horas, según filas y CPU | Tiempo de máquina |
| 6 Leer resultados | 30–60 min | El paso 5 terminado |
| 7–8 Cola y revisión | Según el equipo | Un analista |
| 9 Auditoría R-07 | Lo que tarde el analista en 100 casos | Un analista |
| 9b Devolver lo revisado | 10 min por tanda | Los casos cerrados con su `resultado` |
| 10 Paquete de evidencia | 20 min más una revisión | Claude en el entorno aislado |

**El camino corto**, si ya sabes lo que haces (cada paso explica el porqué):

```powershell
py -m pip install -r requirements-dev.txt     # 1
py -m agentic.instalar                        # 1  modelo de lenguaje, una sola vez
py main.py --quick --no-live-view             # 2  humo sintético
Copy-Item RUTA\panel.csv artifacts\data\data.csv   # 3  y borra los dos restos sintéticos
# 4  editar configs/pipeline.yaml y agentic/config/prioridades.yaml
py main.py --no-live-view                     # 5  corrida real; leer artifacts/reports (6)
py tools/pattern_memory.py intake casos.xlsx  # 9b cuando haya casos revisados
py tools/real_data_evidence_packet.py build --run   # 10
```

---

## Paso 1. Preparar la máquina

**Qué haces**

```powershell
py --version                          # 3.12 o superior
py -m pip install -r requirements-dev.txt
py setup_validator.py                 # revisa versión y paquetes
py -m agentic.instalar                # baja el modelo de lenguaje (2.6 GB) y comprueba que llegó completo
py main.py --help                     # debe imprimir las opciones
```

**Por qué.** El proyecto usa versiones mínimas de pandas, scikit-learn, torch y
otros paquetes. Si falta uno, una fase posterior falla horas después. Mejor saberlo ahora.

El modelo de lenguaje y su motor salen de los Releases de este mismo repositorio. No necesitas
otra página, una cuenta ni un compilador. La instalación baja archivos y no envía datos tuyos.

**Qué eliges**

- `requirements-dev.txt` (incluye las herramientas de test) frente a `requirements.txt`
  (solo para correr). Para probar, elige `requirements-dev.txt`.
- Una máquina sin acceso a PyPI: instala desde el espejo interno y, en cada corrida,
  agrega `--no-auto-install-deps`. Así el pipeline se detiene e imprime el `pip install`
  exacto en vez de intentar instalar solo.

**Sale bien si** `setup_validator.py` termina sin errores y `--help` lista
`--pattern-lane-share` (si no aparece, tu copia es anterior al 2026-12-07: actualiza main).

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

**Novedad.** Cada corrida escribe también `model_card.md`, `datasheet.md`, `error_taxonomy.md`,
`audit_worksheet.csv` y `real_data_default_check.md` (el paso 6 explica cada uno). Lo sintético
va a carpetas `_dev` y nunca pisa los modelos oficiales.

**Sale bien si** la consola termina con `PIPELINE COMPLETE - artifact locations:`
y el log dice `CORRIDA DE DESARROLLO (datos sintéticos)`. En una máquina de 4 núcleos
tarda unos 13 minutos. En la laptop de Marc (Ryzen 7, 16 GB) la segunda corrida tardó 5 minutos.
Si repites la prueba con los mismos datos, la cola sale vacía: esos meses ya se alertaron. Para verla otra
vez, borra `alertas_pasadas/alertas_pasadas_sintetico.csv`.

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

- El mart real trae una columna `target` de referencia: el pipeline nunca la usa como variable (queda fuera de los modelos) ni como etiqueta. Déjala en el CSV.
- Columnas mínimas: una de mes (`codmes`, formato `AAAAMM` o fecha) y una de
  persona (`codclavepartycli` u otra). Con al menos 4 meses arranca; para una
  corrida útil, unos 12 o más (por defecto se reservan 2 de validación, 3 de test y
  los 3 últimos de OOT).
- No subas el CSV a GitHub. `artifacts/` está fuera de Git a propósito.

**Novedad.** Si dejas la marca de sintético junto al panel real, la corrida ya lo detecta
(`Synthetic marker ... describes a different file`) y trata el panel como real. Borrar los
dos archivos sigue siendo lo más limpio.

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
| `data.document_type_column` | `tippartyidentificacion` (confirmado por Pablo, ya viene declarada) | No la cambies. Todas las entidades se puntúan; según la ficha del mart no hay 7/L (0 %), a/b sin confirmar |
| `data.seasonal_months` | `[12, 3, 7]` (diciembre, marzo, julio, según la ficha del mart) | Déjala. Solo avisa en `drift_report.md` si la ventana OOT incluye uno de esos meses |
| `features.panel_features` | `false` | Déjala así: en el mart real esas variables ya vienen calculadas |
| `fusion.own_history` | `false` | Déjala así. La corrida igual la mide (paso 6); se activa solo con decisión de Pablo |
| `diagnostic.stability_refits` | `3` | Déjalo. `0` ahorra tiempo pero quita la columna "Estabilidad" del dashboard |
| `diagnostic.segment_column` | Una categórica del panel | Déjala comentada |

**Novedad.** `document_type_column` es nueva: si no existe en el panel, la corrida se detiene y
lista las columnas. `fusion.own_history` (detector de historia propia) sigue apagada por la regla
del proyecto: no se cambia un default hasta la corrida real. El IF ya lee los montos sin transformar.

**Tu lista de variables.** En `agentic/config/prioridades.yaml` llena `variables.real` con los nombres
exactos de tus columnas. Copia el formato de la lista `sintetica`. A las listas negativas ponles
`siempre_arriba_desde: 1` para que vayan arriba sí o sí, y a la deuda, `importancia: baja`. Mientras `real`
esté vacía, la corrida termina bien, pero la cola sale con el orden estadístico.

`entity_column` se lee como texto, así que `000123` conserva sus ceros.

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

**Cuánto tarda.** Con 20,000 personas sintéticas y 24 meses, el dashboard salió a los 57 minutos y usó 4.5 GB, en una máquina de
4 núcleos ocupada y sin contar el modelo de lenguaje. Después siguen el diagnóstico y el informe, que no se midieron a ese tamaño.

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

**Novedad.** Cada corrida re-chequea los defaults con anomalías plantadas en tu panel (diagnóstico,
no cambia la cola) y escribe la tarjeta del modelo, la ficha de datos y la hoja de auditoría.

**Sale bien si** termina con `PIPELINE COMPLETE - artifact locations:` y el log dice
`Agent queue:` con el número de casos ordenados.

**Si falla**

- `chronological_split needs at least ...`: hay pocos meses. Consigue más o baja `--n-oot-periods`.
- `data.document_type_column ... no existe en el panel`: corrige el nombre en el paso 4.
- `P95 agent evidence: (unavailable ...)`: la fase 9a falló. El reporte sigue, pero sin top 5% no hay
  cola nueva. Corrige la causa y repite la corrida.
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
| 8 | `missing_zero_collision.md` | ¿Un cero imputado se confunde con un cero real? | Columnas `material`: ratios con denominador nulo. Solo informa; no agrega indicador ni cambia nada |

**Por qué.** Un número sin su intervalo y sin el azar al lado no dice nada. Con 5 %
de la gente en la cola, el azar ya "encuentra" un 5 %. Por eso la tarjeta pone ese
valor al lado de cada métrica.

**Qué eliges.** Nada: aquí solo se lee. Ningún default cambia por este paso. Si un
archivo dice `switch`, anótalo para el paso 11; decide Pablo, por PR.

**Novedad.** Los archivos 2 a 5 y 7 son nuevos. Uno más antiguo que la corrida no se cita: la tarjeta lo marca como desactualizado.

**Sale bien si** los ocho existen con la fecha de esta corrida y el log **no** tiene `Default re-check failed`.

**Si falla.** Un archivo ausente significa que su fase falló: busca su nombre en
`execution.log`.

---

## Paso 7. Revisar la cola ordenada

**Qué haces.** Abre `artifacts/reports/analyst_dashboard.html`. Los casos ya vienen en
el orden del agente, con criticidad y motivo. Para ver por qué quedó así cada uno, abre
`artifacts/reports/agent_decisions/RUN_ID/attempt_0001/decisiones.html`; la misma cola
está en `cola_priorizada.csv` para Excel.

**Por qué.** El modelo no supervisado encuentra lo raro y elige quién entra. El agente
solo decide a quién miras primero, según `agentic/config/prioridades.yaml`.

**Qué eliges**

- Cuántos casos revisas al mes: `tamano_cola` (20). Es una marca, no un corte.
- Otra lista de variables, sin volver a entrenar:
  `py -m agentic.run --top5 artifacts/reports/top5_investigation/RUN_ID/top5_investigation.json`.
- Cuántos casos lee el modelo de lenguaje: `casos_por_modelo` (100). Tarda cerca de 2 segundos por caso.

**Sale bien si** los casos con listas negativas están arriba y los que solo tienen deuda, abajo.

**Si falla**

- La cola sale con el orden estadístico: busca `agent_priorities` en `execution.log`. Lo más común es que
  `variables.real` esté vacía o que un nombre de columna no exista.
- Dice que el modelo de lenguaje no está: corre `py -m agentic.instalar`.
- El equipo se queda sin memoria: cierra programas, o apaga el modelo de lenguaje con `modelos_lenguaje: []`.
- La cola sale vacía: ya habías corrido esos mismos meses. Mira `alertas_pasadas/` en el paso 8.

---

## Paso 8. Anotar lo revisado para que no se repita

**Qué haces.** Cuando cierres un caso, agrega una fila por persona y mes en
`review_memory/descartados/` o `review_memory/confirmados/`. Las columnas están en su
[README](../review_memory/README.md). Sirve Excel o CSV, con `,` o con `;`.

**Por qué.** La siguiente corrida marca esos casos. Además, `main.py` guarda solo en
`alertas_pasadas/alertas_pasadas.csv` a cada persona y mes que ya salió, y no la repite
salvo que el modelo la marque en un mes nuevo. Las dos memorias se leen después de
puntuar: no cambian el modelo ni sus puntajes.

**Qué eliges.** Para volver a ver a alguien, borra su fila de `alertas_pasadas.csv`. Para
repetir una corrida entera, borra las filas de su `run_id`.

**Sale bien si** el log de la siguiente corrida cuenta los casos que dejó fuera y el dashboard
marca los descartados y confirmados.

**Agente externo.** El flujo con Copilot sigue disponible y es opcional. Saca datos de este
equipo, así que no lo uses sin autorización. Está en [su manual](execution_ml_agents_copilot.md).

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

**Novedad.** La hoja se escribe en cada corrida. `audit_worksheet_key.csv` (la clave del orden ciego) no se le da al analista. Se leen `.xlsx` y CSV con `;`.

**Sale bien si** la siguiente corrida registra la compuerta 4.5 en el log
(`Event-label gate 4.5:` en el resumen). Las etiquetas no se usan hasta tener
30 personas auditadas por debajo del corte. IF y VAE siempre se ajustan sin etiquetas; una vez
autorizadas, solo ayudan a elegir los parámetros del IF. Para que ni eso ocurra: `--tune-with-labels off`.

---

## Paso 9b. Devolver lo revisado al modelo y a la memoria de patrones

**Qué haces.** Cuando los analistas cierren casos, agrega a cada uno la columna `resultado`
(`confirmado`, `descartado` o `indeterminado`) y, si lo sabe, `patron`. Luego:

```powershell
py tools/pattern_memory.py intake casos.xlsx     # valida y suma a data/reviewed_labels/reviewed_labels.csv
py tools/pattern_memory.py candidates            # patrones que encontró la última corrida
py tools/pattern_memory.py register --name "Ruleteo" --status confirmed --variables v1,v2 --decided-by "Nombre" --reason "Por qué, mínimo 15 caracteres"
```

Cada comando imprime qué pasa después. `list`, `set-status` y `verify` completan la herramienta.

**Por qué.** "Cerrado" en el dashboard solo dice que el analista terminó, no que el caso sea real;
por eso `intake` exige `resultado`. El registro es la memoria: cada corrida comprueba que lo ya
confirmado siga llegando a la cola, y `pattern_memory.md` lo muestra.

**Qué eliges.** `indeterminado` si no hay evidencia (cuenta como desconocido, nunca como normal).
Estado del patrón: `confirmed` (real), `benign` (revisado y normal), `watch` (en observación),
`retired` (ya no aplica).

**Novedad.** Decisión del dueño del proyecto (2026-12-07): el **carril de patrones** viene
**encendido** al 10 % de la cola. Reserva lugares para entidades que coinciden con un patrón
`confirmed` y quedaron bajo el corte; sin patrones confirmados no hace nada. Apagarlo:
`--pattern-lane-share 0`. Una firma floja llena el carril con casos normales: mira `n_match`
antes de confirmar. Con menos de 30 episodios maduros las etiquetas no reentrenan nada; el
registro sirve desde el primer patrón.

**Sale bien si** `artifacts/reports/pattern_memory.md` lista el patrón como `held`. Si dice
`leaking`, las entidades que cayeron bajo el corte están en `pattern_memory_leaks.csv` y decide una
persona (ver [memoria de patrones](pattern_memory.md)). Si sus variables salen `shifted` en
`drift_report.md`, la causa probable es que la ventana de entrenamiento se movió.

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

**Novedad.** La salida trae `next_steps` con lo que toca según el resultado. Detalle: [paquete de evidencia](real_data_evidence_packet.md).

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
- [ ] Columnas `material` de `missing_zero_collision.md` (nombre y ambigüedad).
- [ ] Veredicto de deriva por detector, y si hay patrones registrados, el veredicto de `pattern_memory.md`.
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
