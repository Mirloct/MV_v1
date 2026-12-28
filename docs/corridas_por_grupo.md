# Corridas por grupo

Creado: 2026-12-28. Código: `main_por_grupos.py`, `src/data/model_groups.py`. Pruebas: `tests/test_model_groups.py`.

## Las dos versiones de ejecución

| Comando | Qué modela | Dónde escribe |
|---|---|---|
| `python main.py` | Todo el panel junto, como siempre | `artifacts/` |
| `python main_por_grupos.py` | Una corrida completa por grupo, una después de la otra | `artifacts/grupos/<grupo>/` y `artifacts/grupos/resumen_grupos.md` |

`main_por_grupos.py` acepta las mismas banderas que `main.py` (`--quick`, `--no-suite`, `--best-params`...), salvo
`--second-pass-spec`. Cada grupo busca sus hiperparámetros, entrena sus modelos, calibra su umbral y publica su cola y su
dashboard. Tarda lo que tardan dos corridas.

## Qué hay que editar

En `configs/pipeline.yaml`:

```yaml
groups:
  column: grupo_modelo      # nombre provisional: pon el de tu columna
  definitions:
    grupo_1: ["1"]          # pon los valores de tu columna
    grupo_2: ["2"]
  unassigned: stop          # stop | exclude
```

Antes de entrenar, `python main_por_grupos.py --solo-revisar` muestra cuántas personas caen en cada grupo.

## Reglas

- **Cada persona va completa a un solo grupo:** el de su último mes con valor. Si se repartiera fila por fila, quien
  cambia de grupo tendría la historia cortada y podría salir en las dos colas. La corrida informa cuántas personas cambiaron.
- **La columna de grupo no es variable del modelo** en las corridas por grupo. En `main.py` se trata como cualquier otra
  columna del panel.
- **No corre ningún grupo** si la columna no existe, hay personas sin grupo, un grupo queda vacío o un grupo no llega al
  último mes del panel. Con `unassigned: exclude`, las personas sin grupo quedan fuera de las dos corridas y se cuentan.
- **Las memorias van aparte:** alertas pasadas (`alertas_pasadas/por_grupo`), historial de drift e historial de patrones.
  El registro de patrones confirmados y la memoria de revisión son los mismos para todas las corridas.
- **Panel sintético:** no tiene la columna, así que reparte a las personas entre los grupos y lo avisa. Sirve para probar
  el flujo, no para sacar conclusiones sobre los grupos.

## Límites

- Los percentiles y puntajes de un grupo no se comparan con los del otro: cada uno tiene su propia población.
- Cada grupo entrena con menos personas que la corrida normal. Un grupo pequeño da umbrales y colas menos estables.
- No está medido si dos modelos detectan más que uno. Se sabrá al comparar las dos versiones con los datos reales.
