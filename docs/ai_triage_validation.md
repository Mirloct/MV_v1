# Evidencia de validación — priorización investigativa

Fecha: 2026-11-29. Entorno local: Windows, Python 3.13.1, pandas 2.3.1;
jsonschema 4.26.0. Inputs: paneles inventados y artefactos sintéticos existentes.
Esperado: contratos consistentes, sin pérdida de candidatos y dashboard sólo filtrado;
no se pretende demostrar calidad de detección de fraude con estos experimentos.

## Rutas contrastadas antes del cierre de diseño

Worker de exportación comparó JSON envelope materializado y JSONL leído por líneas
en tres repeticiones: 48.000 filas fuente, 200 personas seleccionadas, 4.800 filas
de historia. Igualdad de roundtrip comprobada. Lectura mediana 0,101 s / 0,077 s;
pico Python trazado 6,54 MiB / 0,059 MiB. Tamaños reales 2.000.658 / 2.151.992 bytes;
con codificación compacta equivalente 2.000.393 / 2.000.392 bytes. La diferencia de
bytes viene de espacios/envelope, no de superioridad universal de un formato.
Exportación mediana 0,91 s y 12,34 MiB, excluye inputs y asignaciones nativas.
Resultado: ambos formatos; JSON para contrato, JSONL para lectura incremental.
Esta microprueba no mide tokens, latencia de proveedores ni memoria total del proceso.

## Cinco simulaciones reproducibles

Comando: `py scripts/benchmark_agent_package.py`.
Salida local: `artifacts/logs/ai_triage_benchmark_2026-11-29.jsonl`.
Medición inicial esquema1, previa a la aclaración de publicación; cifras finales
esquema2 abajo. Todas parten de 1.000 personas y verifican IDs esperados por construcción
independiente, historia, ceros iniciales del ID, equivalencia JSON/JSONL y hashes.

| Escenario | Casos | Filas de historia | Export s | Pico Python MiB | JSON bytes | Paquete bytes |
|---|---:|---:|---:|---:|---:|---:|
| Base, colas opuestas | 100 | 300 | 0,0947 | 0,564 | 81.093 | 257.113 |
| Todos los scores empatados | 1.000 | 3.000 | 0,5963 | 4,736 | 800.853 | 2.524.327 |
| Historia de 24 meses | 100 | 2.400 | 0,1928 | 1,976 | 314.396 | 978.040 |
| Nulos excepcionales | 100 | 300 | 0,0815 | 0,546 | 80.978 | 256.765 |
| Columna nueva de fuente | 100 | 300 | 0,0957 | 0,631 | 93.097 | 293.757 |

Comprobación de hipótesis: P95 no garantiza 5% ni volumen fijo (empates exportan
1.000); historia larga aumenta coste; columna nueva se conserva pero necesita
definición antes de interpretarse; nulo se conserva como null. No se afirma
estabilidad estadística de estos tiempos de una sola ejecución ni mejora por LLM.

## Cuatro rondas adversariales

1. **Ciencia/contratos:** `py -m pytest tests/test_agent_export.py tests/test_review_policy.py -q`.
   Esperado: P95 sobre población completa, unión con empates, historia y tipos.
   Worker: 60 passed. Contraejemplo adicional: mayor score puede corresponder a
   caso no accionable, mientras una señal investigativa válida tiene menor score.
2. **Estados/integración:** cobertura exacta por caso/corrida/política, IDs ajenos,
   duplicados, replay y directorio de corrida existente; pruebas de exportador y
   `tests/test_triage_results.py`. Primer pase lead: 72 passed; tras hardening:
   103 passed finales incluyendo contratos existentes (51 exportador + 43 validador
   + 9 política de selección). No se escribe estado del dashboard.
3. **Fallos/seguridad:** JSON duplicado, NaN/Infinity/overflow, paths inválidos,
   evidencia nula, ausencia de historia, publicación fallida y traversal. Revisión
   independiente reprodujo política sin estado y acción de cierre en borrador:
   corregidos, con tests de regresión. Una segunda revisión encontró fechas de
   aprobación/corte no parseadas: ahora exigen ISO-8601 con zona horaria y se probaron
   fechas inválidas y ambiguas. El CLI verifica hashes, schema y manifiesto antes
   de leer decisiones; alteraciones y traversal se rechazan. Exportación movida a Phase9a para diagnosticar
   su fallo sin atribuirlo al dashboard. Sólo instrucciones confiables gobiernan;
   los textos de fuente se tratan como datos. No se probó un proveedor real.
4. **Flujos/release:** suite raíz, quality gate, corrida real del código con modelos
   sintéticos guardados, HTML consolidado, diff y CI. Resultados finales abajo.

Fallas útiles registradas: el benchmark inicial excedió CC10 (15, luego 11), y
la ampliación del gate de política llegó a CC11. Se separaron responsabilidades;
no se aumentó el baseline. `py scripts/quality_gate.py --base-ref HEAD` pasó después,
con 93 excepciones heredadas existentes que no se presentan como deuda resuelta.

## Cierre de integración y release

`py -m pytest tests -q --tb=short`: **562 passed, 85 subtests, 11 warnings**, 244,39 s,
exit 0. Se ejecutó antes de los últimos contraejemplos del validador; después de
esas correcciones, **103 tests afectados pasaron**, 9,84 s, 1 warning. Las advertencias
incluyen correlación constante y mean-of-empty-slice en fixtures adversariales;
no se modificaron checks para ocultarlas. CI ejecutará el conjunto final completo.

Corrida integrada inicial completada, exit 0 (diseño inicial, superado por la
exigencia posterior de dashboard exclusivamente filtrado):
`py main.py --best-params --quick --no-live-view --no-console-ui --skip-dependency-check`.
Datos sintéticos existentes: 500 personas, 12 meses; exportó 43 candidatos P95,
516 filas de historia y 2 lotes; dashboard P99 mantiene 10 personas. Phase9a: 0,19 s.
`run_id=cdfc3862539d`. Verificación de paquete + respuesta sintética absteniéndose
para las 43 personas: CLI exit 0, `validated_shadow_only`, `dashboard_changed=false`.
Esa respuesta es un fixture de contrato, no fue generada por IA. Reporte HTML/MD,
Excel y dashboard se regeneraron correctamente. No se ejecutó tuning ni fit.
Health: 57 comprobaciones, 0 fallos críticos; 1 warning por columnas de identidad
configuradas que el panel sintético no contiene. No demuestra cobertura de las
variables reales de investigación, que deben incorporarse mediante el diccionario.
CI y referencia de publicación se completan en el cierre de release.

## Revalidación del requisito final: sólo filtrados y justificados

Implementado segundo paso `scripts/build_triaged_dashboard.py`, sin fit/tuning.
Main y el renderer sin selección dejan pendiente la vista; el modo técnico legacy
requiere opt-in explícito y no constituye publicación operativa. El builder exige
política approved/review, resultados completos, evidencia y justificación. Sólo se
embeben historia y datos de seleccionados. Se diferencia cero válidos de error.

`py -m pytest tests/test_triaged_dashboard.py tests/test_triaged_selection.py tests/test_analyst_dashboard.py -q`:
**55 passed, 20 subtests**, 16,39 s, exit 0. Incluye seleccionado fuera de P99,
score máximo excluido, respuesta parcial, shadow, cero casos, XSS, default pendiente,
render fallido, preservación del paquete y score ausente de un detector sin zero-fill.
Tests del contrato/exportador previos: 96 passed. Se retesta el conjunto final en CI.

Revisión independiente detectó `float(None)` ante detector sin score; corregido
omitiendo esa clave para representar indisponible, con regresión de publicación real.
Dos expectativas antiguas de esquema1 se actualizaron explícitamente a esquema2;
un test de whitespace se alineó con el rechazo más temprano del JSON Schema,
conservando la comprobación de que no se publica ningún caso.

Cinco micropruebas finales (`py scripts/benchmark_agent_package.py`, esquema2):

| Escenario | Casos | Filas | Segundos | Pico Python MiB | JSON bytes | Paquete bytes |
|---|---:|---:|---:|---:|---:|---:|
| Base | 100 | 300 | 0,1963 | 0,700 | 89.057 | 281.990 |
| Empates | 1.000 | 3.000 | 1,3451 | 5,156 | 876.853 | 2.760.512 |
| Historia larga | 100 | 2.400 | 0,4342 | 2,105 | 322.360 | 1.002.917 |
| Nulos | 100 | 300 | 0,1996 | 0,675 | 88.942 | 281.642 |
| Deriva de columna | 100 | 300 | 0,2516 | 0,760 | 101.061 | 318.635 |

Son pruebas de serialización con scores mensuales opcionales vacíos, no un benchmark
de modelos o Copilot; la corrida real de main sí incorpora todos los scores mensuales.
Se midió durante otros checks concurrentes; no comparar tiempos como una regresión.
El techo de complejidad pasó y el baseline de `run_pipeline` se redujo de 205 a 196.
Suite raíz reejecutada tras el cambio de flujo: **607 passed, 85 subtests, 11 warnings**,
451,79 s, exit 0; ejecutada concurrentemente con la corrida integrada. Después se
endureció el default del renderer y se añadieron checks de publicación/locking:
**127 tests afectados pasaron**, y el navegador real confirmó perfiles, cuatro
pestañas y ausencia de overflow de página en 1365/390 px (**12 tests de flujo pasaron**).
La primera prueba de pestañas tenía una carrera del propio test con el debounce
requestAnimationFrame; se corrigió esperando el estado visible esperado.
CI ejecutará el conjunto definitivo, incluidas estas nuevas regresiones.

Corrida final esquema2: **exit 0**, `run_id=0425c98e3506`, 43 candidatos, 516 filas
retenidas y 516 scores mensuales por detector, 2 lotes. Phase9a 0,57 s; Phase9b
0,62 s. Health: 56 checks, 0 críticos y 1 warning de identidades ausentes del panel
sintético. La página operativa quedó pendiente y sin datos individuales.

Prueba integral del segundo paso sobre ese paquete: respuesta **simulada** de 43
decisiones con 2 seleccionados, política exclusivamente de prueba; CLI exit 0,
`validated_review`, 2 personas publicadas sólo en
`artifacts/validation/triage-2026-11-29/analyst_dashboard_demo.html`. El dashboard
operativo permanece pendiente. No fue una inferencia de IA ni una aprobación real
de criterios. El builder comparte lock con main para destinos de artifacts y usa
lock local en destinos aislados; test de contención rechazó al segundo escritor
antes de mutar la salida. Main invalida la vista anterior al iniciar una corrida.

Última revisión independiente del commit e8a8fbe: 153 tests/20 subtests pasaron,
pero reprodujo una omisión de cobertura de hashes de lotes declarados. Se añadió
gate de todos los lotes y conteos derivados de case_count/batch_size, con dos
contraejemplos independientes. Las ejecuciones CI de ese commit se sustituyen por
checks del commit corregido; no se usan como evidencia de la corrección nueva.
El worker confirmó corregido ese contraejemplo y cerró la revisión sin hallazgos
restantes en su alcance. El traspaso de identidades configuradas al segundo paso
se verificó adicionalmente: **65 tests pasaron**, incluidos defaults del manifiesto,
override vacío y navegador real. Los campos no se pierden al cambiar de etapa.

CI Linux detectó deriva de pandas3 frente al pandas2.3.1 local: un ID None no
entraba al subconjunto tras astype(str), y se rechazaba con diagnóstico de historia
faltante en lugar de clave nula. El bloqueo se mantenía, pero el orden de validación
era incorrecto. Se adelantó la validación de claves a toda conversión/selección y
se añadieron escenarios future.infer_string False/True. No se relajó el test ni
se fijó una versión vieja para ocultar la deriva. Los nulos de features continuas
siguen siendo null y se omiten/señalan; una identidad nula no es un feature omitible.
La corrección sigue la [guía oficial de migración de strings de pandas3](https://pandas.pydata.org/pandas-docs/stable/user_guide/migration-3-strings.html):
comprobar missingness con isna, antes de depender de su representación textual.

## Release cerrado

PR [#2](https://github.com/Mirloct/MV_v1/pull/2) integrada el 2026-11-29;
merge `2aa515c78924e41820b6992cccf86b1756e7206c`. Código validado `08c1a5a`.
Ambos checks finales pasaron:
[pull request](https://github.com/Mirloct/MV_v1/actions/runs/46319075421)
y [push](https://github.com/Mirloct/MV_v1/actions/runs/46319069533).
**620 passed**, 121 warnings, 167,75 s en la ejecución PR. Entorno remoto:
Python3.13, pandas3.1.1, NumPy2.5.5, scikit-learn1.9.1, PyTorch2.15.0,
SciPy1.18.1 y jsonschema4.26.0. Las advertencias de deprecación/fixtures siguen
visibles; no se presentan como cero deuda ni se silencian para aprobar.

Dos workers cerraron revisiones independientes; las regresiones de digest,
identidades y strings fueron reejecutadas tras sus correcciones. El cierre posterior
sólo actualiza documentación y HTML consolidado; se valida con build_docs y diff.
No se modifica código después de esos checks. Integración externa, aprobación de
criterios y evaluación con casos reales permanecen fuera de esta release.

Límites pendientes: no existe diccionario real adjunto, política sustantiva aprobada,
capacidad K, integración desplegada en Copilot ni comparación con etiquetas maduras.
La corrección estructural no valida procedencia externa, cronología semántica,
fórmulas financieras, efecto discriminatorio ni utilidad investigativa.
