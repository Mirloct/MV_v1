# Alertas pasadas

Al final de cada corrida, `main.py` guarda aquí a las personas que salieron en el top 5% y los meses
por los que salieron. En la siguiente corrida esas personas no vuelven a salir por esos meses, aunque
uses otra base.

| Archivo | Cuándo se usa |
|---|---|
| `alertas_pasadas.csv` | Corridas con datos reales |
| `alertas_pasadas_sintetico.csv` | Corridas de prueba con datos sintéticos |

`main_por_grupos.py` usa los mismos dos archivos dentro de `por_grupo/`, para que una versión de ejecución no le quite
casos a la otra. Se cambia con `groups.past_alerts_folder` en `configs/pipeline.yaml`.

Columnas: `codclavepartycli`, `codmes` (AAAAMM), `run_id`, `fecha_alerta`. Solo las dos primeras son obligatorias
si agregas filas a mano.

- **Una persona vuelve a salir** si el modelo la marca en un mes que nunca se había alertado.
- **Se guardan todos los casos de la cola**, también los que quedaron "en reserva". Si no alcanzaste a revisar
  alguno y quieres verlo otra vez, borra su fila.
- **Para repetir una corrida desde cero**, borra las filas de su `run_id` o usa `past_alerts.enabled: false` en
  `configs/pipeline.yaml`.
- **Los Excel P95 de control siguen completos.** La exclusión se aplica al JSON del top 5%, al agente y al dashboard.
- Una fila con `codmes` ilegible detiene la exportación e indica el número de línea. El dashboard de esa corrida
  muestra entonces la lista completa.

Se diferencia de `review_memory/`: allí anotas el resultado de una revisión; aquí se guarda solo que el caso ya salió.
Los CSV tienen identificadores reales y no se suben a GitHub.
