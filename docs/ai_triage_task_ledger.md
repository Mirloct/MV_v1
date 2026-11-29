# IA para priorización investigativa — ledger 2026-11-29

Objetivo: conservar el Excel P95 y exportar evidencia estructurada de la unión
P95 para probar una segunda etapa de priorización investigativa externa.
Ejes confirmados: señales continuas persona-mes de desbalance patrimonial e
interacciones con listas negativas (abonos, ratios, conteos de depositantes).
Faltan mapeos exactos, criterios y capacidad; nulos excepcionales se omiten y señalan.
El dashboard sólo admite seleccionados del agente y justificaciones después de
validación; sin respuesta válida queda pendiente, nunca sustituye por P99.

| Tarea | Dueño | Estado | Cierre |
|---|---|---|---|
| Inventario y contradicciones P90/P95/P99 | Lead | Hecho | Excel y entrada del agente P95; dashboard sólo selección validada |
| Fuentes oficiales y comunidad | Lead | Hecho | Fuentes y límites en ai_triage_strategy.md |
| Comparar formatos e hipótesis | Lead/QA | Hecho | Cinco simulaciones + lectura JSON/JSONL; ver validación |
| Paquete JSON P95 y manifiesto | Banach/Lead | Hecho | Selección, historia retenida y publicación atómica |
| Instrucciones y política borrador | Beauvoir/Lead | Hecho | triage/: diccionario, contexto y salida con abstención |
| Diagramas antes/después y runbook | Lead | Hecho | Arquitectura y máquina de estados, fase externa propuesta |
| Wiki/log de decisiones e incidentes | Lead | Hecho | docs/wiki/: ADR e incidencias con antítesis |
| Cuatro rondas adversariales y CI | QA/Lead | Hecho | 620 tests en Linux/pandas3.1.1; ambos checks de 08c1a5a verdes |
| Publicar documentación/código | Lead | Hecho | PR #2 integrada; merge 2aa515c; documentación final publicada |
| Aprobar mapeos y política sustantiva | Investigador | Fase posterior | Adjuntar diccionario real, cortes/ventanas y capacidad |
| Integrar tenant Copilot y evaluar utilidad | Operador/DS | Fase posterior | Lotes explícitos, reglas vs LLM, etiquetas congeladas |
| Publicación post-agente | Ingeniería | Hecho | build_triaged_dashboard.py exige review aprobado, cobertura y motivos |
| Recurrencia persistente entre corridas | Ingeniería/negocio | Fase posterior | No usar localStorage como expediente compartido |

Punto de reanudación: implementación y release cerrados. Continuar sólo con la
fase posterior: diccionario real, mapeos, criterios, capacidad e integración externa.
Evidencia y límites: ai_triage_validation.md. Publicación: https://github.com/Mirloct/MV_v1/pull/2.
No se autorizan envíos de datos
reales a proveedores por el mero hecho de generar este paquete local.
