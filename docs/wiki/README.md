# Wiki versionada de ingeniería y metodología

Creada: 2026-11-29. Actualizada: 2026-12-23. Fuentes: código, PRs, tests, decisiones del investigador.

Se usa Markdown dentro del repositorio para que decisiones, código y pruebas se
revisen en la misma PR. GitHub también permite una wiki separada; no duplicamos dos
fuentes de verdad ([documentación GitHub](https://docs.github.com/en/communities/documenting-your-project-with-wikis/about-wikis)).
Este directorio es el log solicitado; no necesita una extensión `.wiki` especial.

- [ADR-001: exportación y priorización en sombra](ADR-001-ai-triage.md).
- [ADR-002: proyecto en dos etapas, estadística y agéntica](ADR-002-two-stage.md).
- [ADR-003: mezcla de expertos local y alertas pasadas](ADR-003-local-experts.md).
- [Registro de discrepancias y soluciones](issue-log.md).
- [Score fusion: issue wiki FUS-### (context, diagnostics, fix, proof, replay)](score-fusion-issues.md).
- [Statistical audit: issue wiki STAT-### (benchmarks, metrics, alarms, generator)](statistical-audit-issues.md).
- [Recurrence log and deep dives for repeated patterns](recurrence-log.md).
- [Score-fusion review ledger: steps, definition of done and falsifiable proofs](../score_fusion_review_ledger.md).
- [Plan y punto de reanudación](../ai_triage_task_ledger.md).
- [Evidencia de validación](../ai_triage_validation.md).
- [Arquitectura vigente](../arquitectura_dos_etapas.md).
- [Agente externo opcional: flujo y capítulo Copilot Studio](../execution_ml_agents_copilot.md).
- [Inventario de 35 familias de estados](../state_machine_inventory.md).
- [Revisión, rondas adversariales y reanudación](../state_machine_review_2026-11-29.md).
- Historial general: `CHANGELOG.md`; contratos actuales: `CONTEXT.md` y `AGENTS.md`.

Cada agente debe leer esos contratos, consultar el último ledger y declarar archivos
de su responsabilidad antes de editar. No sobrescribir trabajo ajeno. Por hallazgo:
ID, fecha, dueño, síntoma, causa o hipótesis, antítesis, prueba/resultado, arreglo,
limitación y referencia a commit/PR. Nunca copiar registros individuales ni secretos.
Al cerrar una ronda actualizar su evidencia y el siguiente paso; no guardar sólo
conclusiones de chat. Un fallo no resuelto queda abierto con su comando de reproducción.
