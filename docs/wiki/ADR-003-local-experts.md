# ADR-003 — El agente local ordena el top 5% antes de los dashboards

Fecha: 2026-12-22. Dueño: Marc. Reemplaza en ADR-002 la separación de ejecución entre etapas.
Estado: aceptado; pesos y cortes provisionales.

Problema: ADR-002 dejó la etapa B fuera de `main.py` porque suponía un modelo con API key. El dueño pidió
que nada salga del equipo, que el agente reordene el top 5% con foco en desbalance patrimonial antes de
generar los dashboards, y que las alertas ya emitidas no se repitan.

Decisión:

1. `main.py` llama a `agentic/` después de exportar el top 5% y antes del dashboard. El orden es criticidad,
   puntos, confirmado antes, percentil combinado y `case_id`.
2. Manda la lista de variables del dueño (`agentic/config/prioridades.yaml`), no reglas escritas en el código. Hay una
   lista para corridas sintéticas y otra para la real. Una variable marcada `siempre_arriba_desde` pone el caso arriba
   sí o sí; hoy es la interacción con listas negativas. Los expertos leen esa lista: nivel frente a la cola, cambio
   frente a la propia historia y modelos de lenguaje locales. Un experto se queda si sube el acierto del grupo sobre
   casos importantes; el que repite lo que otro ya dice, sale. La evidencia está en `agentic/evaluacion/`.
3. El agente no cambia puntajes, umbrales ni la selección del modelo. Si falla, el dashboard usa el orden estadístico.
4. Durante su ejecución, el proceso no puede abrir conexiones fuera del equipo ni lanzar programas.
5. El informe de cada corrida muestra cómo se comportó cada modelo: casos prioritarios que sube, cuánto repite a otros,
   qué cambia en la cola y su acierto frente a los casos ya revisados.
6. Cada corrida guarda las personas y meses alertados en `alertas_pasadas/`. La exclusión ocurre después de
   puntuar y seleccionar, así que no hay fuga hacia el modelo.
7. El modelo de lenguaje y su motor se instalan desde los Releases de este repositorio con `py -m agentic.instalar`, a pedido
   del dueño. Son archivos libres de terceros, sin datos propios. `AGENTS.md` sigue prohibiendo publicar datos individuales y
   modelos entrenados con ellos.

Cambio del 2026-12-23: el dueño pidió que los modelos no devuelvan el mismo 5% reordenado sino que depuren lo que no le
importa. Los expertos votan sacar o investigar cada caso, Qwen con el criterio del dueño en un .md, y el caso sale si el voto
ponderado llega al umbral de `prioridades.yaml`. Nunca salen los casos "siempre arriba", confirmados, de un patrón confirmado
o sin datos; cinco depurados vuelven cada mes como control y ninguno se guarda como alertado.

Cambio del 2026-12-22: la primera versión ordenaba con tipologías, severidades y agravantes escritos a mano. El dueño
la rechazó: el score ya sube a personas muy endeudadas y lo que necesita es que su propia lista decida el orden.

Alternativas rechazadas: una red *mixture of experts* entrenada (no hay etiquetas maduras); un servicio de
lenguaje en la nube (los datos saldrían); excluir a la persona para siempre (un caso que empeora no volvería a verse).

Antítesis: las pruebas usan bancos sintéticos cuyas historias son inventadas. Sirven para
comparar expertos entre sí, no para anticipar resultados con personas reales. Guardar toda la cola como "ya
alertada" también oculta casos que nadie alcanzó a revisar; el dueño lo aceptó al pedirlo y puede borrar filas.
