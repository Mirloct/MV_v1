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

## Resultados (20 semillas, leídos una vez el 2026-12-27)

La cola al azar tiene un recall de 0.050.

| Brazo | Recall P95 | Diferencia pareada [IC 95 %] | p de Holm |
|---|---|---|---|
| **IF con 100 (referencia W1)** | 0.348 | | |
| IF con 20 | 0.408 | +0.060 [0.033, 0.088] | < 0.001 |
| IF + cola por variable | 0.380 | +0.032 [0.021, 0.043] | < 0.001 |
| IF con 25 % de columnas por árbol | 0.356 | +0.008 [−0.009, 0.025] | 0.65 |
| EGMM | 0.216 | −0.131 [−0.167, −0.096] | < 0.001 |
| IF sin variables repetidas | 0.194 | −0.154 [−0.184, −0.123] | < 0.001 |
| ECOD | 0.154 | −0.194 [−0.214, −0.174] | < 0.001 |
| **IF + VAE (referencia W2)** | 0.283 | | |
| IF + VAE + cola por variable | 0.359 | +0.075 [0.062, 0.089] | < 0.001 |
| IF solo | 0.348 | +0.064 [0.048, 0.081] | < 0.001 |
| IF + VAE promediado de 5 semillas | 0.283 | −0.000 [−0.006, 0.005] | 0.95 |
| IF + VAE + historia propia | 0.227 | −0.056 [−0.071, −0.041] | < 0.001 |

| Lectura | 20 variables | 100 variables | Azar |
|---|---|---|---|
| Extremo en una sola variable que llega a la cola, IF | 49 % | **4 %** | 5 % |
| Lo mismo, IF + cola por variable | 52 % | 34 % | 5 % |

Estabilidad entre semillas (Jaccard de la cola): IF 0.71; VAE 0.69 y promediado 0.83 (+0.13 [0.08, 0.19]); fusión 0.75 y
con VAE promediado 0.78 (+0.04 [0.01, 0.06]).

### Qué se concluye

1. **El ancho diluye al bosque.** Un extremo en una sola variable pasa de verse la mitad de las veces a verse como al
   azar. No es un defecto de ajuste: el árbol elige la columna de cada corte al azar.
2. **La cola por variable corrige parte del problema** y supera el margen práctico de 0.02 en ambas familias. Queda como
   opción apagada, `fusion.univariate_tail`. La ventaja sale del tipo «global» (0.71 a 1.00), que se planta como valores
   extremos: ese tipo favorece a este detector por construcción.
3. **El VAE sin ajustar resta.** Su recall solo es 0.050, igual al azar, y la fusión pierde contra el IF solo. Aquí el
   VAE usa sus parámetros por defecto, sin búsqueda. En la corrida real la decisión `fusion_vs_single_detector` tiene
   que confirmarse antes de sostener la fusión.
4. **Quitar variables repetidas de forma automática empeora.** Las copias cargan peso sobre las variables donde están
   las anomalías plantadas. El peso es una decisión de negocio, no una limpieza.
5. **Promediar semillas estabiliza, no detecta más.**
6. **Local y contextual siguen en el azar** en todos los brazos: son puntos ciegos.

### Límites

Las 50 variables ajenas y las 30 copias son un supuesto sobre el mart. Si las 100 variables reales llevan más señal, la
dilución será menor. Ningún valor por defecto cambia con esta evidencia: falta la corrida real (ledger 9.8), donde cada
corrida completa mide estas mismas decisiones.
