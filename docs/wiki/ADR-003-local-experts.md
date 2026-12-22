# ADR-003 — El agente local ordena el top 5% antes de los dashboards

Fecha: 2026-12-22. Dueño: Marc. Reemplaza en ADR-002 la separación de ejecución entre etapas.
Estado: aceptado; pesos y cortes provisionales.

Problema: ADR-002 dejó la etapa B fuera de `main.py` porque suponía un modelo con API key. El dueño pidió
que nada salga del equipo, que el agente reordene el top 5% con foco en desbalance patrimonial antes de
generar los dashboards, y que las alertas ya emitidas no se repitan.

Decisión:

1. `main.py` llama a `agentic/` después de exportar el top 5% y antes del dashboard. El orden es criticidad,
   puntos, confirmado antes, percentil combinado y `case_id`.
2. La mezcla usa expertos de reglas, uno por señal de negocio, y una compuerta con pesos que el dueño edita en
   `agentic/config/prioridades.yaml`. Un experto que no mejora la cola se apaga; la evidencia está en
   `agentic/evaluacion/`.
3. El agente no cambia puntajes, umbrales ni la selección del modelo. Si falla, el dashboard usa el orden estadístico.
4. Durante su ejecución, el proceso no puede abrir conexiones fuera del equipo ni lanzar programas.
5. Cada corrida guarda las personas y meses alertados en `alertas_pasadas/`. La exclusión ocurre después de
   puntuar y seleccionar, así que no hay fuga hacia el modelo.

Alternativas rechazadas: una red *mixture of experts* entrenada (no hay etiquetas maduras); un servicio de
lenguaje en la nube (los datos saldrían); excluir a la persona para siempre (un caso que empeora no volvería a verse).

Antítesis: las pruebas usan bancos sintéticos cuyas historias escribió el mismo autor de las reglas. Sirven para
comparar expertos entre sí, no para anticipar resultados con personas reales. Guardar toda la cola como "ya
alertada" también oculta casos que nadie alcanzó a revisar; el dueño lo aceptó al pedirlo y puede borrar filas.
