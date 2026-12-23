# Memoria de revisión

Dos carpetas con lo que el equipo ya revisó. La etapa estadística las lee **después** de
puntuar y seleccionar el top 5%, solo para marcar casos. No entran al modelo.

| Carpeta | Qué va | Efecto cuando el caso vuelve a salir |
|---|---|---|
| `descartados/` | Casos revisados y descartados | Dentro del periodo de gracia: se marca o se oculta, según `review_memory.discarded_in_grace` en `configs/pipeline.yaml`. Fuera de la gracia: se muestra con la marca "revisado y descartado en ..." y los meses |
| `confirmados/` | Casos revisados y confirmados | Siempre se muestra, con la marca "confirmado previamente", y cuenta como agravante en la etapa agéntica |

## Formato

CSV (UTF-8, con `,` o con `;`) o Excel. Una fila por entidad y mes en que el caso apareció y fue revisado.
Se leen todos los archivos de cada carpeta; los que empiezan con `plantilla_` se ignoran.

| Columna | Obligatoria | Formato | Ejemplo |
|---|---|---|---|
| `id_entidad` | sí | mismo ID del panel | `0012345678` |
| `periodo` | sí | AAAAMM | `202603` |
| `fecha_revision` | sí | AAAA-MM-DD | `2026-05-10` |
| `revisor` | no | texto | `M.` |
| `motivo` | no | texto | `explicado por bono anual` |
| `tipologia` | no, solo confirmados | código del catálogo | `AML-03` |
| `referencia_caso` | no | ID del expediente | `EXP-2026-014` |

Ejemplo: una persona salió en febrero, marzo y abril y la descartaste el 10 de mayo →
tres filas (202602, 202603, 202604) con `fecha_revision` 2026-05-10. Si vuelve a salir en
mayo, el dashboard y el JSON dicen "Caso revisado y descartado en 202602, 202603, 202604".

## Reglas

- La gracia se cuenta en meses calendario, desde el mes de `fecha_revision` hasta el último mes
  puntuado. Con `grace_months: 1`, un caso descartado en mayo queda en gracia en las corridas de
  mayo y junio, y vuelve sin restricción desde julio.
- Si un ID está en las dos carpetas, el estado es `descartado_y_confirmado`, se muestran ambos
  historiales y nunca se oculta.
- Cada corrida escribe `artifacts/reports/review_memory/<run_id>/review_memory.csv` y `.json` con el
  estado de cada caso del P95 y el sha256 de cada archivo leído.
- Un archivo sin las columnas obligatorias o con un `periodo` que no es AAAAMM detiene esta fase con
  el nombre del archivo; el modelo, los dashboards y los reportes no se afectan.
- Estos archivos tienen IDs reales: viven solo en el equipo del banco y nunca se suben a GitHub
  (`.gitignore` incluye `review_memory/**` salvo el README y las plantillas).
