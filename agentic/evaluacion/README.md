# Qué expertos se quedaron y por qué

Fecha: 2026-12-22. Datos: casos sintéticos de `world.py`; ninguna cifra viene de personas reales.

**Resultado:** quedan desbalance patrimonial, acumulación de saldo, cambio frente a su historia y listas negativas.
Salen cuatro señales y los siete modelos de lenguaje. En diez bancos que no se usaron para elegir, la mezcla final
ordena con NDCG@20 de 0.952, contra 0.923 de la mezcla completa y 0.137 del percentil IF + VAE solo.

NDCG@20 va de 0 a 1 y vale 1 cuando los casos más relevantes ocupan las primeras 20 filas.

## Expertos de reglas

Son diez iteraciones, cada una con un banco distinto. En cada ronda se apaga un experto a la vez y se mide cuánto baja la cola.
Sale el más débil si su aporte medio es de 0.005 o menos, y se vuelve a medir con los que quedan.

| Experto | Aporte medio de NDCG@20 en la última ronda en que compitió | Decisión |
|---|---|---|
| Desbalance patrimonial | +0.0592 | Se queda |
| Acumulación de saldo | +0.0437 | Se queda |
| Cambio frente a su historia | +0.0085 | Se queda |
| Listas negativas | +0.0020 | Se queda por cautela |
| Cuenta de paso | -0.0039 | Sale |
| Percentil IF + VAE | -0.0033 | Sale |
| Varios meses marcados (AG-02) | -0.0006 | Sale |
| IF y VAE coinciden (AG-03) | -0.0069 | Sale |

Diferencia entre la mezcla final y la completa: +0.030, intervalo de 95% de 0.017 a 0.043.

`listas` no puede salir por esta prueba: el agravante AG-05 también cuenta las listas, así que los bancos la ven
redundante. Sin ella, una persona con muchos depositantes en listas y sin exceso de abonos quedaría abajo.

La regla cambió una vez. La primera versión pedía además ganar en cuatro de cinco iteraciones y descartaba expertos con
un aporte medio claro. Se relajó y todos los bancos se renovaron antes de medir lo que ves aquí.

## Modelos de lenguaje

Son siete modelos con licencia Apache 2.0 en formato GGUF de 4 bits, con 5 iteraciones de 24 casos. "Cambio" es lo que sube o baja
NDCG@10 al sumar el modelo a la mezcla de reglas con 1 punto. La mezcla sola da 0.976 y el percentil solo, 0.138.

| Modelo | Tamaño | Solo | Segundos por caso | Cambio |
|---|---|---|---|---|
| gemma4-e2b | 2.9 GB | 0.631 | 1.5 | +0.0096 |
| qwen3.5-0.8b | 0.5 GB | 0.671 | 1.3 | +0.0002 |
| qwen3.5-2b | 1.2 GB | 0.565 | 2.3 | +0.0096 |
| granite4h-tiny-7b-a1b | 4.0 GB | 0.454 | 4.1 | +0.0072 |
| smollm3-3b | 1.8 GB | 0.504 | 3.9 | +0.0096 |
| granite4.1-3b | 2.0 GB | 0.496 | 4.8 | +0.0064 |
| qwen3.5-4b | 2.6 GB | 0.855 | 5.4 | +0.0006 |

Un experto que opina al azar, con el mismo punto, cambia la cola en +0.0025 de media, y el 90% central de sus resultados va de -0.001 a
+0.007. Un punto extra mueve sobre todo empates, por eso ganancias de ese tamaño no prueban que el modelo entienda el caso.

`gemma4-e2b` empató en la mayor ganancia y era el más rápido de ese grupo, así que se probó en seis bancos nuevos, con la cola
completa. Subió NDCG@20 de la mezcla en +0.010, con intervalo de 95% de -0.002 a +0.024: como incluye el cero, no hay evidencia
suficiente de que ayude. Sí ordenó algo mejor que el experto al azar (+0.010, de 0.001 a 0.022), así que lee parte de la señal,
pero las reglas ya la tienen. Por eso los siete quedan fuera. De los siete, solo este pasó por la confirmación.

Los segundos por caso se midieron con 4 hilos de CPU y sin GPU en la máquina de pruebas; en tu equipo van a ser distintos.

## Límites

- Las historias las escribió el mismo autor de las reglas. Esto compara expertos entre sí, pero no anticipa la precisión con datos reales.
- Los bancos no tienen revisiones previas ni nulos, así que esas reglas del catálogo no se midieron.
- Los modelos de lenguaje se probaron con un solo prompt.

## Repetirlo

```powershell
py -m agentic.evaluacion.evaluate --out agentic/evaluacion/resultados.json
```

`resultados.json` tiene cada iteración de los expertos de reglas y `resultados_llm.json`, la de los modelos de lenguaje.
