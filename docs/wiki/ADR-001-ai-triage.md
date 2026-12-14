# ADR-001 — Evidencia P95 y priorización investigativa en sombra

Fecha: 2026-11-29. Dueño: lead; revisores: workers de contratos y metodología.
Estado: exportación y publicación filtrada implementadas; ejecución externa pendiente.
**Reemplazado en parte por [ADR-002](ADR-002-two-stage.md) (2026-12-14):** el dashboard ya no
espera al agente; el agente corre como etapa B, fuera del modelamiento.

Problema: seleccionar por percentil produce volumen relativo y recurrencia;
extremidad estadística no coincide necesariamente con utilidad investigativa.
Preferencia confirmada: desbalance patrimonial e interacciones con listas negativas.

Decisión: paquete P95 en JSON+JSONL+JSON por lotes con esquema/manifiesto;
diccionario completo obligatorio; política externa versionada; resultados en sombra
con cobertura exacta y referencias a evidencia. Por aclaración expresa del usuario,
el dashboard sólo admite casos seleccionados por el agente con justificación.
Main publica pendiente; la segunda etapa valida/publica sin volver a entrenar.

Alternativas rechazadas: subir todo a conocimiento RAG y asumir procesamiento
exhaustivo; publicar una cola IA sin política/validación; fallback a P99; inferir fraude
desde un score o un match por nombre; inventar definiciones financieras desde columnas.

Antítesis: reglas simples pueden ser suficientes; JSON no garantiza exactitud;
historias completas pueden exceder contexto. Resolver con comparación reglas vs LLM,
validador independiente y entrega por lotes/herramientas sin truncamiento silencioso.
Costes: duplicación local de formatos, memoria proporcional a evidencia y una nueva
dependencia `jsonschema` para validar contratos. No se añaden servicios ni base de datos.

Evidencia y límites: [estrategia/fuentes](../ai_triage_strategy.md),
[validación](../ai_triage_validation.md). No hay experimento con datos reales ni
medición de mejora en fraude. Capacidad mensual y mapeos reales siguen pendientes.
Referencia de release: [PR #2](https://github.com/Mirloct/MV_v1/pull/2), merge 2aa515c;
código 08c1a5a validado con 620 tests en CI. Registro detallado en validación.
