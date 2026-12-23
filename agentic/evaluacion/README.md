# Cómo se comporta cada modelo y cuáles se quedan

Fecha: 2026-12-22. Datos: bancos sintéticos de `world.py`; ninguna cifra viene de personas reales.

**Resultado:** se quedan los dos expertos que leen tu lista (nivel y cambio) y un modelo de lenguaje, Qwen3.5 4B. En 25 bancos
que no se usaron para elegir, el grupo acierta 0.94, contra 0.91 sin el modelo de lenguaje y 0.63 del score IF + VAE solo.

## Qué cuenta como importante

Cada persona tiene una historia, y su importancia sale de tus prioridades:

- **Importancia 3:** interacciones con listas negativas y desbalance patrimonial fuerte, con o sin deuda.
- **Importancia 2:** desbalance leve o saldo que crece más de lo que explica el haber.
- **Importancia 1:** una venta grande en un solo mes.
- **Importancia 0:** mucho endeudamiento, sobregiros, ascensos, gratificaciones, haber mal cargado y lo normal.

## La métrica

**Acierto** (NDCG@5) va de 0 a 1 y vale 1 cuando los casos más importantes abren la cola. **Aporte** es cuánto sube el acierto del grupo
cuando entra un modelo. Un modelo que repite lo que el grupo ya dice aporta cero, aunque solo sea muy bueno. Entra el que más
aporta, mientras pase de 0.005, y después cada elegido tiene que volver a pasar de 0.005 en bancos nuevos.

Son cinco iteraciones por cada una de cinco distribuciones: 25 bancos de 16 casos. Los casos con listas negativas ya van arriba
para todos, como en una corrida real.

## Acierto de cada uno según los datos

| Modelo | Tamaño | Mixta | Muchos endeudados | Montos muy dispersos | Señales débiles | Datos incompletos | Promedio | Deuda en sus primeros 5 | Segundos por caso | Decisión |
|---|---|---|---|---|---|---|---|---|---|---|
| qwen3.5-4b | 2.6 GB | 0.97 | 1.00 | 1.00 | 0.93 | 0.93 | 0.96 | 0.6 | 2.11 | Se queda |
| gemma4-e2b | 2.9 GB | 0.99 | 0.98 | 0.96 | 0.94 | 0.93 | 0.96 | 1.2 | 0.63 | Sale |
| smollm3-3b | 1.8 GB | 0.98 | 0.97 | 0.95 | 0.95 | 0.94 | 0.96 | 1.1 | 1.86 | Sale |
| granite4.1-3b | 2.0 GB | 0.95 | 0.99 | 0.97 | 0.94 | 0.93 | 0.96 | 0.9 | 1.89 | Sale |
| qwen3.5-2b | 1.2 GB | 0.95 | 0.98 | 0.96 | 0.95 | 0.93 | 0.95 | 0.5 | 0.99 | Sale |
| nivel | nada | 0.96 | 0.94 | 0.87 | 0.91 | 0.93 | 0.92 | 0.9 | menos de 0.01 | Se queda |
| cambio | nada | 0.96 | 0.94 | 0.96 | 0.85 | 0.83 | 0.91 | 1.3 | menos de 0.01 | Se queda |
| granite4h-tiny-7b-a1b | 4.0 GB | 0.96 | 0.89 | 0.87 | 0.87 | 0.93 | 0.90 | 1.6 | 1.43 | Sale |
| qwen3.5-0.8b | 0.5 GB | 0.84 | 0.94 | 0.89 | 0.85 | 0.89 | 0.89 | 0.6 | 0.86 | Sale |
| score IF + VAE | nada | 0.57 | 0.61 | 0.70 | 0.79 | 0.74 | 0.68 | 0.5 | menos de 0.01 | Referencia |

"Deuda en sus primeros 5" cuenta los casos que solo son de deuda o sobregiros, en promedio por banco. Los segundos se midieron con 4 hilos
de CPU y sin GPU en la máquina de pruebas.

## Cuánto alertan lo mismo

Parte de los primeros 5 casos que comparten dos modelos, sin contar los de listas negativas:

| Modelo | qwen3.5-4b | gemma4-e2b | smollm3-3b | granite4.1-3b | qwen3.5-2b | granite4h-tiny-7b-a1b | qwen3.5-0.8b |
|---|---|---|---|---|---|---|---|
| qwen3.5-4b | 100% | 74% | 81% | 85% | 84% | 74% | 82% |
| gemma4-e2b | 74% | 100% | 89% | 82% | 77% | 85% | 68% |
| smollm3-3b | 81% | 89% | 100% | 87% | 78% | 88% | 70% |
| granite4.1-3b | 85% | 82% | 87% | 100% | 84% | 81% | 78% |
| qwen3.5-2b | 84% | 77% | 78% | 84% | 100% | 73% | 82% |
| granite4h-tiny-7b-a1b | 74% | 85% | 88% | 81% | 73% | 100% | 66% |
| qwen3.5-0.8b | 82% | 68% | 70% | 78% | 82% | 66% | 100% |

Ningún par es idéntico, pero coinciden entre 66% y 89%. Por eso, cuando ya está uno, los demás agregan poco.

## Quién entró al grupo

| Entra | Acierto del grupo | Aporte (intervalo de 95%) |
|---|---|---|
| nivel + cambio | 0.948 | punto de partida |
| qwen3.5-4b | 0.971 | +0.023 (+0.003 a +0.045) |
| qwen3.5-2b | 0.978 | +0.007 (+0.001 a +0.016) |

En 25 bancos nuevos:

| Modelo | Aporte (intervalo de 95%) | Decisión |
|---|---|---|
| qwen3.5-4b | +0.034 (+0.003 a +0.070) | Se queda |
| qwen3.5-2b | -0.008 (-0.029 a +0.011) | Sale |

Con los siete juntos el acierto es 0.973; con el grupo elegido, 0.971. Los seis que salen costarían unos 8 segundos más por caso.

## Límites

- Las historias son inventadas. La tabla compara modelos entre sí; no anticipa la precisión con tu base.
- Lo que leen los modelos marca un mes "fuera de lo normal" cuando pasa del doble de lo usual. Un primer formato con números
  sueltos los confundía: Gemma 4 E2B acertaba 0.66 y con el actual, 0.96. Con otro prompt o formato el orden entre modelos puede cambiar.
- Solo los dos elegidos pasaron por los bancos nuevos.
- La comparación ordena por puntos. En la corrida, un caso sin ninguna variable importante fuera de lo normal queda además en
  criticidad baja. Medido aparte en los bancos nuevos, eso no cambia el resultado: el grupo pasa de 0.945 a 0.947.
- Con datos reales, mira el capítulo de priorización del informe. El acierto frente a tus casos confirmados es lo que decide.

## Repetirlo

```powershell
py -m agentic.evaluacion.evaluate
py -m agentic.evaluacion.evaluate --ask "Otro modelo=C:/ruta/otro.gguf"
```

`respuestas_llm.json` guarda lo que respondió cada modelo a cada caso, así que la primera línea no necesita tenerlos instalados.
