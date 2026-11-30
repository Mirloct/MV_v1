# Registro de discrepancias, hipótesis y soluciones

Creado/actualizado: 2026-11-29. Dueño: lead; evidencia enlazada, sin datos personales.

| ID | Síntoma/hipótesis | Causa/antítesis | Resolución y comprobación | Estado |
|---|---|---|---|---|
| TRIAGE-001 | P90/P95/P99 parecían una sola cola | Control y operación tienen fines diferentes | P95 candidatos/Excel; dashboard sólo selección validada del agente; cortes numéricos con empates | Resuelto en contrato |
| TRIAGE-002 | «Toda la historia» puede interpretarse como fuentes originales completas | El filtro de ceros ya removió filas; sólo existe el panel cargado | Documentar historia retenida, no prometer fuentes ausentes | Resuelto; límite explícito |
| TRIAGE-003 | Una fila explicativa podría implicar top5 completo | IF puede omitir explicación por presupuesto o disponibilidad | Preservar ausencia y cobertura, no convertirla en normalidad | Ver validación |
| TRIAGE-004 | Esquema válido podría aprobar una conclusión inventada | Esquema prueba forma, no verdad | Referencias verificables + revisión humana; validador sólo sombra | Resuelto en diseño, semántica pendiente |
| TRIAGE-005 | RAG recorrerá 1000 personas | Recuperación responde consultas, no garantiza enumeración | Flujo explícito y cobertura exacta; no hay integración desplegada | Pendiente tenant |
| TRIAGE-006 | Personas repetidas desaparecerán por exportar JSON | No existe expediente compartido ni registro de episodios | Proponer entidad+episodio, cambios de evidencia y reapertura; sin exclusión permanente | Pendiente fase posterior |
| TRIAGE-007 | Se pueden elegir pesos por nombres de columna | Definiciones, unidades y ventanas no están mapeadas | Diccionario asumido completo como entrada obligatoria, plantilla sin definiciones inventadas | Pendiente datos/política |
| TRIAGE-008 | El gate aceptaba status ausente o acción close_case en draft | Control de política incompleto | Status/mode explícitos, draft sólo needs_review/request_information; tests independientes | Corregido |
| TRIAGE-009 | Fechas no vacías parecían válidas | No se parseaban approval/cutoff | ISO-8601 con zona horaria y contraejemplos de fecha inválida | Corregido |
| TRIAGE-010 | Listas negativas se interpretaron como screening por nombre obligatorio | Señales reales son continuas persona-mes | Aclaración incorporada: conteos agregados, ratios y abonos; nulos por valor | Corregido en contexto y estrategia |
| TRIAGE-011 | Mantener P99 contradecía selección exclusiva del agente | Diseño inicial en sombra superado por aclaración explícita | Dos etapas: main deja pendiente; builder publica sólo seleccionados con motivos; tests fuera de P99, cero casos y respuesta parcial | Corregido |
| TRIAGE-012 | Un lote declarado podía perder su digest y el wrapper seguía publicando | Sólo se exigían hashes para tres archivos centrales | Exigir hashes de todos los lotes declarados y conteos coherentes con casos/batch_size; contraejemplos de lote corrupto sin digest y cero lotes | Corregido antes de merge |
| TRIAGE-013 | CI pandas3 rechazó un ID nulo con diagnóstico distinto | Se filtraba por astype(str) antes de validar claves; cambió la semántica string | Validar IDs nulos antes de convertir/filtrar; dos modos de inferencia y CI pandas3.1.1 probados | Corregido; 620 tests CI pasan |

Para reproducir y ver resultados: `docs/ai_triage_validation.md`. Para continuar:
`docs/ai_triage_task_ledger.md`. Las pruebas de contrato no resuelven los pendientes
de efectividad investigativa, integración externa ni capacidad de revisión.

## Revisión de estados 2026-11-29

| ID | Causa observada | Arreglo y oráculo independiente |
|---|---|---|
| STATE-001 | Lock e integridad no prueban vigencia; replay viejo pisaba cola nueva | Registro current-run; comparación de bytes preserva página actual ante replay |
| STATE-002 | Cierre de corrida/progreso permitía eventos posteriores y terminales contradictorios | Cierre inmutable, idempotente y contexto liberado; secuencia real JSONL |
| STATE-003 | Salud latente con futuro podía rescatar representación in-time constante | Aceptación sólo train+val; contraejemplo de varianza futura y gate requerido |
| STATE-004 | Estudio IF mezclaba objetivos/seed y tag ignoraba huella | Identidad semántica versionada; AP/ROC independientes y SQLite real |
| STATE-005 | Restore cargaba mejores pesos ajenos con igual forma | Digest/procedencia del par VAE; tensores reales, corrupción y replay |
| STATE-006 | Búsqueda incluía opciones de estados no seleccionados; flex móvil recortaba tabla | Texto del estado actual y ancho acotado; navegador en tres anchos |
| STATE-007 | Dos fallos HTTP se presentaban como pipeline terminado | Conexión perdida/ejecución desconocida; terminal sólo con run_ended confirmado |

Responsables, comandos, resultados, límites, recuperación y release:
[ledger de revisión](../state_machine_review_2026-11-29.md).
