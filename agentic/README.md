# Agente local de priorización

Fecha: 2026-12-22. Estado: funciona dentro de `main.py`; falta validarlo con datos reales.

El agente toma el top 5% de IF + VAE y lo reordena con **tu lista de variables**. El score de anomalía elige quién entra
al top 5%; tu lista decide a quién miras primero. Después salen los dashboards. Todo corre en tu equipo.

```mermaid
flowchart LR
    A[Ingesta] --> B[Estandarización] --> C[IF + VAE] --> D[Top 5%]
    P[(alertas_pasadas)] -->|quita lo ya alertado| D
    D --> E[Mezcla de expertos]
    F[Tu lista en config/prioridades.yaml] --> E
    E --> G[Dashboards e informe]
    G -->|guarda persona y mes| P
```

## Tu lista de variables

Está en `config/prioridades.yaml`, sección `variables`. Tiene dos partes y el programa elige sola la que toca:

- `sintetica`: se usa en corridas sintéticas. Ya viene llena.
- `real`: se usa con tu base. **Llénala con los nombres de tus columnas.** Mientras esté vacía, la corrida real sale con el
  orden estadístico y el log lo avisa.

```yaml
  real:
    - nombre: Interacciones con listas negativas
      columna: nombre_de_tu_columna
      importancia: alta
      siempre_arriba_desde: 1
    - nombre: Desbalance patrimonial
      columna: columna_de_abonos
      entre: columna_de_haber
      importancia: alta
      nota: Lo que tú mirarías en este caso.
    - nombre: Endeudamiento
      columna: columna_de_deuda
      importancia: baja
```

- `importancia` es alta, media o baja. Una variable baja casi no sube a nadie, aunque su valor sea extremo.
- `siempre_arriba_desde` pone el caso arriba sí o sí si la variable llega a ese valor en algún mes de los últimos 12.
- `entre` divide una columna por otra. `sentido: baja` sirve para lo que preocupa cuando cae, como un saldo.
- `nota` la leen los modelos de lenguaje.

Una columna que no existe en la base se avisa en la página del agente. Un dato faltante nunca se lee como cero.

## Quién opina

| Experto | Qué mira |
|---|---|
| Nivel frente a la cola | Qué tan raro es el valor reciente de cada variable frente a los demás casos |
| Cambio frente a su historia | Cuánto se movió frente a los meses anteriores de la misma persona |
| Modelos de lenguaje | Leen tu lista, tus notas y `prompts/experto_llm.md`, y dan una urgencia de 0 a 9 |

Ninguno conoce el negocio por su cuenta: si cambias la lista, cambia el orden. Los meses con utilidades, CTS o gratificación
(`seasonal_months` en `configs/investigation_criteria.yaml`) no cuentan como valor reciente cuando hay otros meses.

## Cómo se ordena

1. Casos con una variable `siempre_arriba_desde`. Son críticos y entran al mes aunque pasen de `tamano_cola`.
2. Casos con alguna variable de importancia alta o media fuera de lo normal: criticidad alta o media.
3. El resto, en criticidad baja. Dentro de cada grupo mandan los puntos: el promedio de lo que vota cada experto, de 0 a 10.
4. En empate: confirmados antes, percentil de IF + VAE y `case_id`.

Los primeros `tamano_cola` casos (20) se marcan "investigar este mes" y el resto queda "en reserva". Nada se corta.

Para probar otra lista sin volver a entrenar:

```powershell
py -m agentic.run --top5 artifacts/reports/top5_investigation/RUN_ID/top5_investigation.json
```

Si agregas una columna nueva a la lista, corre `main.py`: el archivo del top 5% solo lleva las columnas que estaban listadas.

## Cómo se depura

Antes de ordenar, los expertos votan qué casos salen de la cola del mes según tu criterio, el bloque `depuracion` de
`config/prioridades.yaml`:

1. Tu criterio es un .md con las reglas de depuración numeradas del 1 al 9, una por línea. Mientras no pongas el tuyo, se usa
   `prompts/criterio_depuracion.md`, que es un ejemplo.
2. Qwen lee tu criterio, tu lista de variables y cada caso del top 5%, y responde con el número de la regla que se cumple, o 0 si
   el caso se investiga. Su voto es la probabilidad que pone en las reglas; si no responde con un número o cita una regla que
   tu criterio no tiene, no vota.
3. `nivel` y `cambio` votan sacar cuando ninguna variable de importancia alta o media se sale de lo normal en su lectura.
4. El caso sale si el promedio de los votos, con los pesos de cada experto, llega a `umbral`. Con todo en 1 y `umbral` 0.83, sale
   solo si los dos numéricos votan sacar y Qwen pone al menos la mitad en una regla. Con más peso, Qwen decide más.

Controles:

- Nunca salen los casos "siempre arriba", los confirmados antes, los de un patrón confirmado ni los que no tienen datos.
- Sin un modelo de lenguaje que lea tu criterio no sale ningún caso (`requiere_modelo`).
- `muestra_control` casos depurados (5) vuelven a la cola cada mes, al azar y siempre los mismos para la misma corrida. En el
  dashboard se ven como cualquier otro caso; en `decisiones.html` y en los CSV llevan la marca de control. Si al revisarlos
  confirmas alguno, el filtro se está equivocando.
- Los depurados no se guardan en `alertas_pasadas/`, así que pueden volver a salir.
- El informe dice cuántos casos con tus variables prioritarias fuera de lo normal, y cuántos confirmados, sacaría cada experto por
  su cuenta.

## Modelos de lenguaje

De siete modelos libres se quedó uno, **Qwen3.5 4B** (licencia Apache 2.0, 2.6 GB). La comparación completa está en
[evaluacion/README.md](evaluacion/README.md). Para usarlo:

1. Corre `py -m agentic.instalar` una sola vez. Baja el modelo y su motor de los
   [Releases de este repositorio](https://github.com/Mirloct/MV_v1/releases/tag/modelos-v1), comprueba que llegaron completos y los
   deja listos. No necesitas otra página, una cuenta ni un compilador. Es el único paso que usa internet, y no envía datos tuyos.
2. Corre `main.py`. Si el modelo no está, la cola sale solo con tus variables, y la página y el informe lo avisan.

En Windows, `py -m pip install -r requirements.txt` ya instala el motor desde el mismo lugar; el modelo siempre llega con el paso 1.
En Mac o Linux el modelo sale del mismo lugar y el motor, de `agentic/requirements.txt`.

El archivo es la versión `Q4_K_M` que preparó [Unsloth](https://huggingface.co/unsloth/Qwen3.5-4B-GGUF) a partir de
[Qwen/Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B). `config/descargas.json` guarda la huella SHA-256 del que se evaluó.

Lee cada caso en unos segundos, sin GPU. Para que una cola de 1,000 casos no tome media hora o más, solo lee los primeros
`casos_por_modelo` (100) según tus variables, y la página muestra cuántos lleva. El resto queda detrás, en el orden de tus variables.

Para probar otro, agrégalo a `modelos_lenguaje` con `peso: 0`: el informe te muestra cómo se comporta sin mover la cola.

El modelo recibe una línea por variable, con proporciones o valores y sus meses. No recibe el identificador de la persona. No
escribe texto en el resultado: solo da una urgencia de 0 a 9 y el número de una regla de tu criterio. La urgencia la da sobre los
primeros `casos_por_modelo`; la regla, sobre todos los casos, con un segundo pase.

## Cómo se comporta cada modelo con tus datos

El informe de cada corrida trae el capítulo "Priorización: cómo se comportó cada modelo". También queda en `indicadores.json`:

- Cuántos de sus primeros casos tienen tus variables prioritarias fuera de lo normal, y cuántos solo variables de baja importancia.
- Cuánto se repite con los demás y qué casos sube solo él.
- Cuántos casos del mes cambian si deja de votar.
- Su acierto frente a los confirmados y descartados de `review_memory/` que vuelven a salir. Sin revisiones sale "n/d".

## Salidas

En `artifacts/reports/agent_decisions/<run_id>/attempt_NNNN/`:

- `decisiones.html`: avance, cola y el valor de cada una de tus variables por caso.
- `cola_priorizada.csv`: la misma cola para Excel, con lo que votó cada experto.
- `depurados.csv`: los casos que salieron, con el voto ponderado, la regla citada y lo que votó cada experto.
- `indicadores.json`: cómo se comportó cada modelo.
- `decisiones.json`: contrato `schemas/agent_decision.schema.json`.

Tienen identificadores de personas, salvo que uses seudónimos con `MV_PSEUDONYM_KEY`. `artifacts/agent_audit.jsonl`
guarda una línea por corrida con los hashes de entradas, prioridades, código y salidas. Si alguien edita una línea, el
agente se detiene en la siguiente corrida y el dashboard sale con el orden estadístico.

## Nada sale del equipo

Mientras decide, el agente bloquea conexiones externas, consultas DNS y programas hijos; un intento detiene al agente.
El bloqueo cubre solo esa etapa del proceso, no el resto de `main.py`. No hay API key ni servicio en la nube.

## Reentrenamiento

La mezcla no se entrena sola. Cada mes revisa en el informe el acierto de cada modelo con lo que el equipo confirmó o
descartó, y baja a 0 el peso del que no aporte. Con peso 0 deja de mover la cola, pero se sigue midiendo. Cambia la lista o los
pesos solo si la mejora se repite en meses que no usaste para ajustarlos, y sube `version`.

## Memoria de revisión y fuga de datos

Las carpetas `review_memory/descartados` y `review_memory/confirmados` se cruzan con el top 5% **después** de puntuar y
seleccionar (`src/evaluation/review_memory.py`). `alertas_pasadas/` se aplica en ese mismo punto. Por eso ningún caso
revisado se saca del entrenamiento ni se usa para ajustar el modelo o fijar el corte, y la selección estadística y el
Excel de control son los mismos con o sin esas carpetas.
