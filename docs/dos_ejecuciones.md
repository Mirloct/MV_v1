# Las dos ejecuciones

| | `python main.py` | `python produccion.py` |
|---|---|---|
| Para qué | Construir y validar un modelo | Puntuar el mes con el modelo aprobado |
| Busca hiperparámetros | Sí | No |
| Ajusta preprocesamiento, IF y VAE | Sí | No |
| Corre la suite de validación | Sí | No |
| Acepta un panel con un mes nuevo | Sí, entrena otra vez | Sí, con el mismo modelo |
| Deja | Candidato y `validation_scorecard.md` | Cola, Excel, dashboard y `champion_monitor.md` |
| Cuándo | Al inicio, cada 6 meses como máximo o si el monitoreo lo pide | Cada mes |

## Del candidato a producción

1. `python main.py`. Al terminar, leer `artifacts/reports/validation_scorecard.md`: una fila por control, con su valor,
   su umbral, si el umbral es una prueba estadística o un criterio, y la acción que corresponde.
2. Una persona aprueba:
   `python produccion.py --promover --aprobado-por "Nombre" --motivo "Por qué"`.
   Si hay controles en rojo o sin medir, el comando se niega y los nombra. Para aceptarlos hay que escribir
   `--excepcion "motivo"`, y queda registrado en `artifacts/champion/promotions.jsonl`.
3. Cada mes: `python produccion.py`. En una tarea programada, agregar `--sin-vista`.
4. Leer `artifacts/reports/champion_monitor.md` antes de repartir los casos.

`python produccion.py --estado` dice qué modelo está aprobado, por quién y hasta qué mes se entrenó.

## Qué queda congelado y qué se mueve

- **Congelado:** imputación, escalas y codificación; los dos detectores; los detectores opcionales; toda configuración
  que pueda cambiar la cola. `configs/pipeline.yaml` no puede cambiar un modelo ya aprobado.
- **Se recalcula cada mes:** la distribución de referencia de la fusión y los umbrales, sobre los meses de validación
  del panel. Así la cola se compara siempre con meses recientes.
- **Sigue activo:** alertas pasadas, memoria de revisión, agente local, explicaciones por caso y las comparaciones
  baratas contra ECOD. No cambian el modelo.

## Cuándo se niega a correr

- No hay modelo aprobado.
- La huella SHA-256 de un archivo no es la aprobada.
- Cambió la versión de scikit-learn.
- Falta una columna que el modelo usa, o pasó de número a texto.
- El modelo se entrenó con datos sintéticos y el panel es real, o al revés.

Una columna nueva no detiene la corrida: el modelo la ignora y el monitoreo la nombra.

## Volver al modelo anterior

Cada promoción archiva el modelo que reemplaza en `artifacts/champion/history/`. Para volver:

`python produccion.py --promover --candidato artifacts/champion/history/CARPETA --aprobado-por "Nombre" --motivo "..."`

## Límites

- No admite todavía apilado (`--stack-iforest-into-vae`), embeddings en el VAE ni segundas pasadas: la promoción lo dice.
- La edad máxima de 6 meses y el 20 % de variables con deriva son criterios, no óptimos medidos. En datos sintéticos,
  un modelo congelado de 3 a 9 meses rindió igual que uno reentrenado, salvo cuando la población cambió de escala.
- Ensayo con datos sintéticos: agregar `--desarrollo` a los mismos comandos.
