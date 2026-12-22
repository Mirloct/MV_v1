# ADR-002 — Proyecto en dos etapas: estadística (A) y agéntica (B)

Fecha: 2026-12-14. Dueño: Marc. Reemplaza la regla de publicación de ADR-001.
Reemplazado en parte por [ADR-003](ADR-003-local-experts.md): el agente local corre dentro de `main.py`.
Estado: aceptado; implementación por PRs según `docs/plan_actualizacion_2026-12.md`.

Problema: con ADR-001 el dashboard analista queda "pendiente" hasta que un agente
externo responde, y las instrucciones del agente viven junto al código de
modelamiento. El modelamiento no tiene ni tendrá API key, así que el flujo
estadístico no puede depender del agente.

Decisión:

1. La etapa A (ingesta, estandarización, IF, VAE con el indicador del IF, top 5%,
   dashboard analista, dashboard de reportes, JSON del top 5%) termina sin agente
   ni LLM. El dashboard se llena en cada corrida.
2. La etapa B corre después, fuera del modelamiento, con su propia credencial. Lee
   el JSON del top 5% (`schemas/top5_investigation.schema.json`) y el prompt de
   `agentic/prompts/`, y devuelve decisiones con el contrato
   `schemas/agent_decision.schema.json`. Su resultado es una cola priorizada; nunca
   reescribe puntajes ni modelos.
3. La memoria de revisión (carpetas `review_memory/descartados` y
   `review_memory/confirmados`) se aplica después de puntuar y seleccionar: solo
   agrega marcas. No filtra el entrenamiento ni mueve el umbral (sin fuga de datos).
   Por defecto, un descartado tiene 1 mes de gracia contado desde la fecha de
   revisión y se muestra marcado, no oculto; ambos valores son configurables.

Alternativas rechazadas: llamar al LLM desde `main.py` (exige credencial en el
modelamiento); quitar del entrenamiento los casos revisados (fuga de etiquetas y
sesgo de selección); mantener la página pendiente (el equipo queda sin cola si el
agente falla).

Antítesis: sin la compuerta del agente, el dashboard analista vuelve a mostrar
volumen estadístico (~1000 casos al mes). Se acepta: la etapa B es la que depura,
y su valor se mide contra una regla simple sin LLM en un mes en sombra antes de
usarla en producción (`agentic/README.md`).

Documentos: `docs/arquitectura_dos_etapas.md` (diagramas en `docs/diagramas/`),
`docs/plan_actualizacion_2026-12.md`, `agentic/README.md`.
