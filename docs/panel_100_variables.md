# Panel de 100 variables: qué cambia y qué hacer

El mart real tiene cerca de 100 variables. El panel sintético de siempre entrega 20 entradas al modelo, así que
ninguna medición anterior decía qué pasa a ese ancho. Esta página lo mide. Los datos son **sintéticos**: prueban
el mecanismo, no la detección de fraude real.

## Diseño

- Panel: 2,000 personas, 24 meses. Entrenamiento 16 meses, validación 2, prueba 3 (no se lee), OOT 3.
- Ancho: las entradas del generador, más 30 copias con ruido de esas entradas y 50 variables ajenas a las anomalías
  (gaussianas, de cola pesada y conteos con muchos ceros, todas con nivel propio de cada persona).
- Cola: P95 de personas, su mes más alto. Métrica principal: recall promedio de los cuatro tipos de anomalía.
- Código: `tools/wide_panel_benchmark.py`. Resultados: `docs/validation/2026-12-27_wide_panel/`.

## Desarrollo (semillas 1701–1708)

Sirvió para elegir los brazos; no se reporta como evidencia. Se descartaron: bloques por correlación (0.14 de recall
contra 0.39 del IF), diez bloques al azar (0.33), `max_samples` de 16,384 (0.31) y el máximo de sorpresas por variable
(0.07, aunque ve todos los extremos).

## Pre-registro (semillas 1711–1730, una sola lectura)

Escrito antes de correr. Diferencias pareadas por semilla, IC 95 %, Holm dentro de cada familia.

- **W1, ancho y alternativas** (referencia: IF con 100): IF con 20, IF sin variables repetidas, IF con 25 % de columnas
  por árbol, mezcla gaussiana en ensamble (EGMM), ECOD, IF fusionado con la cola por variable (`robust_z_max`).
- **W2, la fusión** (referencia: IF + VAE): VAE promediado de 5 semillas, historia propia como tercer puntaje, cola por
  variable como tercer puntaje, IF solo.
- **W3, estabilidad**: Jaccard de la cola al reentrenar con otras semillas, VAE y fusión, 1 contra 5 redes.
- **Descriptivo**: visibilidad, la parte de extremos plantados en una sola variable que llega a la cola.
