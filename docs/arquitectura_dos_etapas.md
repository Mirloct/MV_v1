# Arquitectura vigente

Actualizado: 2026-12-23. Describe lo que hace hoy `main.py`. Las decisiones que llevaron aquí están en
[ADR-002](wiki/ADR-002-two-stage.md) y [ADR-003](wiki/ADR-003-local-experts.md).

## Lo principal: manda el modelo no supervisado

La corrida se apoya en dos modelos que aprenden sin etiquetas: Isolation Forest y VAE. Ellos puntúan a todas las
personas y deciden quién entra al top 5%. Lo demás trabaja sobre ese grupo:

- El **agente local** solo cambia el orden en que miras el top 5%. No agrega ni quita personas y no toca los puntajes.
- `alertas_pasadas/` y `review_memory/` se leen **después** de puntuar y seleccionar. No entran al entrenamiento.
- Las **etiquetas revisadas** son opcionales. Sin un archivo en `data/reviewed_labels/`, ninguna fase usa etiquetas.

```mermaid
flowchart LR
    subgraph A["Base: modelo no supervisado"]
        A1[Ingesta] --> A2[Estandarización]
        A2 --> A3[Isolation Forest]
        A2 --> A4[VAE]
        A3 --> A5[Fusión de puntajes]
        A4 --> A5
        A3 --> A6["Top 5%: unión de IF, VAE y fusión"]
        A4 --> A6
        A5 --> A6
    end
    subgraph B["Encima: priorización local"]
        B1[Quitar lo ya alertado] --> B2[Agente ordena con tu lista]
    end
    A6 --> B1
    B2 --> C[Dashboard del analista]
    B2 --> D[Informe]
    C --> E[Investigadores]
    E -->|confirmado o descartado| F[(review_memory)]
    F -->|marca los casos| B1
    B2 -->|persona y mes| G[(alertas_pasadas)]
    G --> B1
```

## Las fases, en el orden en que corren

Los números son los que verás en `artifacts/logs/execution.log`.

| Fase | Qué hace | Qué deja |
|---|---|---|
| 2, 3b, 3a | Lee el panel persona y mes, revisa sus supuestos y separa los meses en entrenamiento, validación, prueba y OOT | `artifacts/data/` |
| 4 | Estandariza. Aprende la transformación solo con entrenamiento | Matriz del VAE y vista sin transformar para el IF |
| 5, 5b | Comprueba que no haya fuga entre meses y mira si hay etiquetas revisadas autorizadas | Línea `Tuning objective` en el log |
| 6, 6c | Tunea y ajusta el Isolation Forest y exporta su P95 | `p95_checkpoint_iforest.xlsx` |
| 7, 7b | Tunea y ajusta el VAE y funde los dos puntajes (regla Cauchy) | Modelos en `artifacts/models/` |
| 7c, 7d | Compara contra ECOD y vuelve a probar los defaults con anomalías plantadas | `real_data_default_check.md` |
| 8, 8b, 9 | Evalúa cada detector, calibra umbrales y exporta el control P95 | `oot_p95_*.xlsx` |
| 8c a 8g | Etiquetas revisadas si las hay, dominancia, memoria de patrones, deriva y ceros | Reportes `.md` |
| 9a, 9a2, 9a3 | Exporta el top 5%, marca lo revisado y quita lo ya alertado | `top5_investigation.json` |
| **9a4** | **El agente local ordena el top 5%** | `agent_decisions/<run_id>/` |
| 9b, 9b2 | Publica el dashboard en ese orden y guarda personas y meses alertados | `analyst_dashboard.html`, `alertas_pasadas/` |
| 9c, 9d | Diagnóstico cruzado y sensibilidad (se omiten con `--no-suite`) | Capítulos y Excel |
| 10, 10b, 11 | Interpretabilidad e informe | `anomaly_report.html` |

La cola sale antes que el diagnóstico: puedes abrir el dashboard mientras terminan las fases 9c a 11.

## Quién entra al top 5%

- El corte es el percentil 95 de cada puntaje sobre las personas del bloque OOT. Cada persona cuenta por su mes más alto.
- Entra quien pasa el corte en IF, en VAE o en la fusión. Por eso la cola tiene más del 5% de las personas:
  en la prueba con 20,000 personas sintéticas fueron 1,642, un 8%.
- Los **meses alertados** de una persona son los que pasan el corte de cualquiera de los tres. Esos meses se guardan en
  `alertas_pasadas/`, y la persona vuelve a salir solo por un mes nuevo.
- El carril de patrones reserva hasta 10% de lugares para personas que coinciden con un patrón que el equipo confirmó. Sin
  patrones confirmados no hace nada. Se apaga con `--pattern-lane-share 0`.

IF y VAE corren en paralelo y se funden. El modo en que el VAE recibe el puntaje del IF existe como opción
(`--stack-iforest-into-vae`), pero no es el default.

## Cómo se ordena el top 5%

```mermaid
flowchart TD
    T[Top 5% sin lo ya alertado] --> N[Experto nivel]
    T --> K[Experto cambio]
    P[(prioridades.yaml)] --> N
    P --> K
    P --> Q
    N --> O1[Orden con tus variables]
    K --> O1
    O1 -->|primeros 100 casos| Q[Qwen3.5 4B, en tu equipo]
    O1 --> M[Promedio de votos]
    Q --> M
    M --> S{¿Lista negativa?}
    S -->|sí| C[Arriba, crítica]
    S -->|no| R[Alta, media o baja según puntos]
    C --> F[Cola ordenada]
    R --> F
```

Tu lista de variables manda en todos los expertos. El detalle está en [agentic/README.md](../agentic/README.md).
Si el agente falla o tu lista real está vacía, el dashboard sale igual, con el orden estadístico, y el log dice por qué.

## Qué pasa con las etiquetas

| Situación | Cómo se eligen los parámetros de IF |
|---|---|
| No hay archivo de etiquetas (hoy) | Sin etiquetas |
| Hay archivo, pero la compuerta 4.5 no lo autoriza | Sin etiquetas |
| Hay archivo autorizado con al menos 10 positivos en validación | Con esas etiquetas, solo para elegir parámetros |
| `--tune-with-labels off` | Sin etiquetas, siempre |

En los cuatro casos IF y VAE se **ajustan** sin etiquetas. El modo supervisado solo existe si pides `--supervised`.

## Qué se queda en tu equipo

- No hay API key ni servicio externo. El modelo de lenguaje corre dentro del proceso de `main.py`.
- Mientras el agente decide, se bloquean conexiones externas, DNS y programas hijos.
- La vista en vivo solo escucha en `127.0.0.1`.
- Internet se usa solo para instalar: paquetes de Python, y el modelo y su motor desde los Releases de este repositorio.
- `artifacts/`, `alertas_pasadas/*.csv` y `review_memory/` están fuera de Git.

## Memoria y procesadores

| Parte | Cómo usa el equipo |
|---|---|
| Isolation Forest | Puntúa por bloques de filas en todos los núcleos. Al tunear no recalcula puntajes que no usa |
| VAE | Dos hilos como máximo. Con más, otro programa abierto lo vuelve mucho más lento |
| Mapas UMAP | Hasta 4,000 puntos |
| Anomalías plantadas | Solo se vuelve a puntuar a las personas que cambiaron |
| Qwen3.5 4B | Unos 3.7 GB de memoria. Lee hasta `casos_por_modelo` casos (100) |

## Contratos entre partes

- `schemas/top5_investigation.schema.json` (v3): lo que recibe el agente.
- `schemas/agent_decision.schema.json`: lo que devuelve.
- `src/` no importa `agentic/`. `main.py` es el único que une las dos partes.
- Los ID declarados en `data.entity_column` se leen como texto, así que conservan sus ceros a la izquierda.

## Agente externo (opcional)

El flujo anterior, con un agente fuera de este equipo como Copilot, sigue disponible y no corre solo. Está en
[su manual](execution_ml_agents_copilot.md). Usarlo saca datos del equipo, así que no forma parte del flujo normal.

Los SVG de `docs/diagramas/` muestran el plan del 14 de diciembre y se conservan como historia. Los diagramas vigentes
son los de esta página.
