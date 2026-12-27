# Modelo — Framework de Detección de Anomalías Bancarias

Encuentra personas con comportamiento atípico en un panel mensual y te entrega una cola ordenada para investigar.
**Manda el modelo no supervisado:** Isolation Forest y VAE puntúan a todos y eligen el top 5% sin etiquetas. Después, un
agente local ordena ese grupo con [tu lista de variables](agentic/config/prioridades.yaml). Todo corre en tu equipo.

```mermaid
flowchart LR
    A[Ingesta] --> B[Estandarización] --> C[IF + VAE] --> D[Top 5%]
    D --> E[Agente local ordena] --> F[Dashboard e informe]
```

| Quiero... | Voy a... |
|---|---|
| Instalar y probar | [Runbook paso a paso](docs/runbook_despliegue_paso_a_paso.md) |
| Entender cómo está armado | [Arquitectura vigente](docs/arquitectura_dos_etapas.md) |
| Cambiar qué casos van primero | [Agente local](agentic/README.md) |
| Entender los modelos sin jerga | [Guía práctica](docs/guia_practica.md) |
| Evitar que se repitan alertas | [Alertas pasadas](alertas_pasadas/README.md) y [memoria de revisión](review_memory/README.md) |

## Empezar en cuatro comandos

```powershell
py -m pip install -r requirements.txt    # paquetes y, en Windows, el motor del modelo de lenguaje
py -m agentic.instalar                   # baja Qwen3.5 4B (2.6 GB) de los Releases de este repositorio, una sola vez
py main.py --quick --no-suite            # prueba con datos sintéticos
py main.py                               # corrida completa con artifacts/data/data.csv
```

Al terminar, abre `artifacts/reports/analyst_dashboard.html` (la cola) y `artifacts/reports/anomaly_report.html` (el informe).
Con datos reales, llena antes `variables.real` en `agentic/config/prioridades.yaml`. Mientras esté vacía, la cola sale con
el orden estadístico.

Framework de investigación para detección de anomalías en **datos de panel** del
sector bancario. Combina un **Isolation Forest** y un **Variational Autoencoder
(VAE)** como detectores complementarios, con tuneo de hiperparámetros vía Optuna,
recuperación ante caídas para trabajos largos, logging exhaustivo y reportería
completa. El trabajo es **no supervisado por defecto**: se genera un panel
bancario mensual sintético con estructura realista (colas pesadas, categóricas de
cola larga, deriva temporal, faltantes MCAR/MNAR) y cuatro tipos distintos de
anomalía (`global`, `local`, `contextual`, `collective`), cuyas etiquetas viven en
un archivo de ground truth **separado**, de modo que los detectores nunca las ven
al entrenar.

El pipeline es **ejecutable de punta a punta**: `python main.py` prepara datos,
ajusta/evalúa modelos, exporta el Excel de control OOT y el top 5%, lo ordena con el agente
local, publica el dashboard del analista con la criticidad y el motivo de cada caso, y
cierra con el diagnóstico cruzado IF–VAE y el reporte HTML/MD.
Está construido sobre un diseño estrictamente cronológico y
libre de fugas — ver [`docs/leakage_free_pipeline.md`](docs/leakage_free_pipeline.md)
para la derivación de 7 fases y el checklist anti-fugas.

> **¿Vas a instalar o probar el proyecto?** Sigue el
> [runbook paso a paso](docs/runbook_despliegue_paso_a_paso.md): dice qué correr, qué
> elegir y cómo saber que cada paso salió bien.

## Requisitos e instalación

- **Python 3.12+** (esta máquina corre 3.13 sin problemas).
- Instalar dependencias:

  ```
  pip install -r requirements.txt
  ```

- Instalar el modelo de lenguaje local, una sola vez (2.6 GB, sin cuenta ni compilador):

  ```
  py -m agentic.instalar
  ```

  Es opcional: sin él, el agente ordena solo con tus variables. En Mac o Linux el motor sale de
  `agentic/requirements.txt`.
- Tener unos 7 GB de memoria libre para una corrida de prueba con el modelo de lenguaje. El modelo usa 3.7 GB.

- Validar el entorno (revisa la versión de Python y que cada paquete requerido
  sea importable, intentando un `pip install` de lo que falte):

  ```
  python setup_validator.py
  ```

  Imprime un resumen por paquete y termina con código distinto de cero si algo no
  se pudo satisfacer. `pyarrow` importa aquí: sin un motor parquet, el generador
  escribe el ground truth como `.csv` en vez de `.parquet` sin avisar.

**Advertencia en Windows.** El `python` del PATH puede ser un stub de Microsoft
Store que no hace nada útil. Si los comandos parecen no ejecutarse o abren la
Store, llama al intérprete real por su ruta completa:

```
C:\Users\<usuario>\AppData\Local\Programs\Python\Python313\python.exe main.py --quick
```

## Cómo ejecutarlo

Para el pipeline de un solo comando, salta a
[Ejecutar `main.py`](#ejecutar-mainpy--el-pipeline-completo). Las secciones
siguientes muestran cada módulo por separado, para cuando quieras manejar uno
directamente.

### Generar datos sintéticos / cargar el panel

El módulo `src.data` está completo. Usa `load_or_generate_panel`: carga
`artifacts/data/data.csv` si existe, y lo genera (junto con el archivo de ground
truth) si no.

```python
from src.data import load_or_generate_panel

# Carga artifacts/data/data.csv si existe; si no, primero lo genera.
# Los generator_kwargs (n_individuals, n_periods, seed, ...) sólo se usan
# cuando el archivo debe generarse — un archivo existente nunca se regenera.
df, schema = load_or_generate_panel(
    data_path="artifacts/data/data.csv",
    n_individuals=1_000,   # escala chica para una corrida rápida
    n_periods=10,
    seed=42,
)
print(df.shape)                 # (n_individuals * n_periods, 22)
print(schema.time_col,          # "period"
      schema.entity_col,        # "entity_id"
      schema.target_col,        # None (los datos sintéticos no traen etiquetas)
      schema.ground_truth_path) # ruta real del archivo de GT separado
```

Para control explícito de escala, semilla y ubicaciones de salida, llama al
generador directamente:

```python
from src.data import generate_synthetic_panel

result = generate_synthetic_panel(
    n_individuals=100_000,   # default a escala completa -> 1,000,000 filas
    n_periods=10,
    out_path="artifacts/data/data.csv",
    ground_truth_path="artifacts/data/ground_truth.parquet",
    seed=42,
)
# Usa las rutas RETORNADAS — ground_truth_path puede caer a .csv
# cuando no hay motor parquet instalado.
print(result.out_path, result.ground_truth_path, result.anomaly_counts)
```

Notas:

- **`data.csv` presente vs ausente**: `load_or_generate_panel` sólo genera cuando
  falta el CSV. Si existe, se carga tal cual y los kwargs
  `n_individuals`/`n_periods`/`seed` se ignoran. Borra el archivo para forzar la
  regeneración.
- **Escala chica vs completa**: el default del generador es
  `n_individuals=100_000 * n_periods=10 = 1,000,000` filas (~22–25 s,
  `data.csv` ≈ 192 MB). Para iterar rápido usa de cientos a unos pocos miles de
  entidades.
- **Las salidas van a `artifacts/data/`**: el panel en `data.csv` y el archivo de
  ground truth (`ground_truth.parquet`, o `.csv` como respaldo) al lado.
- Las etiquetas de anomalía **nunca** son columnas de `data.csv`; viven sólo en el
  archivo de ground truth separado. Ver el contrato de datos en `CONTEXT.md`.

**Formato del campo de periodo.** El cargador detecta formatos compactos de
periodo automáticamente: `202401` (`yyyyMM`, string o entero) y `20240115`
(`yyyyMMdd`) se parsean con formato explícito. Esto importa porque
`pd.to_datetime(["202401"])` **falla** por sí solo — 6 dígitos sin separadores
son ambiguos para pandas. Si una columna de periodo no se puede parsear, se deja
intacta y la compuerta de supuestos detiene la corrida nombrando el problema, en
vez de convertirla silenciosamente a `NaT`.

### Preprocesamiento — del panel a la matriz de features

El módulo `src.preprocessing` convierte un panel crudo en una matriz de features
lista para modelar, dejando las llaves `(entity_id, period)` aparte para el
posterior cruce con el ground truth. Aliméntalo con el par `(df, schema)` de
`load_or_generate_panel`:

```python
from src.data import load_or_generate_panel
from src.preprocessing import fit_transform_panel

df, schema = load_or_generate_panel(data_path="artifacts/data/data.csv",
                                    n_individuals=1_000, n_periods=10, seed=42)

# numeric_transform y categorical_encoding se seleccionan por nombre (para que
# un estudio de Optuna pueda tunearlos como hiperparámetros categóricos).
X, keys, feature_names = fit_transform_panel(
    df, schema,
    numeric_transform="yeo-johnson",   # NUMERIC_TRANSFORMS: standard | robust |
                                       #   log1p | yeo-johnson | quantile | passthrough
    categorical_encoding="onehot",     # CATEGORICAL_ENCODINGS: onehot | ordinal | frequency
)
print(X.shape)                 # matriz de features (puede ser dispersa)
print(keys.columns.tolist())   # ['entity_id', 'period'] — para el cruce con GT, no features
print(feature_names[:5])       # nombres alineados con las columnas de X
```

`keys` está alineado fila a fila con `X`; entidad y tiempo se tratan como llaves,
no como features.

Esta matriz `yeo-johnson` es la del VAE. Desde el PR #12 el Isolation Forest no
la usa: recibe su propia vista sin transformar
(`src/preprocessing/iforest_view.py`, `iforest_numeric_view: untransformed`).

**Ruteo de features por modelo.** Los dos detectores **no** reciben las mismas
columnas. Las features derivadas de variables categóricas se excluyen del
Isolation Forest y se conservan para el VAE:

```python
from src.preprocessing import split_matrix_for_model

X_if,  names_if  = split_matrix_for_model(X, feature_names, "iforest")  # sólo numéricas
X_vae, names_vae = split_matrix_for_model(X, feature_names, "vae")      # matriz completa
```

La identificación es puramente por **tipo de dato** de la columna de origen
(`object`/`category` → rama categórica del `ColumnTransformer`), nunca por una
lista de nombres, así que una columna de texto nueva se rutea sola. El motivo de
la asimetría: el Isolation Forest parte con cortes de orden sobre una feature a
la vez, y una columna one-hot no tiene interior significativo — cada corte
degenera en "tiene este nivel / no lo tiene", y con alta cardinalidad diluye el
muestreo de `max_features` sin aportar estructura aislable. El VAE, en cambio,
reconstruye su vector completo y el contexto categórico le sirve para la
definición de anomalía `contextual`.

- **Justificación de la transformación**: `compute_transform_diagnostics` /
  `recommend_transform` puntúan cada transformación numérica por feature con
  tamaños de efecto estables a la escala, en vez de p-values de normalidad (que
  no significan nada con ~1M filas). `plot_transform_diagnostics` escribe figuras
  antes/después en `artifacts/reports/figures/`.

### Isolation Forest — tunear y puntuar

`src.models` envuelve el Isolation Forest de scikit-learn en
`IsolationForestDetector` y agrega tuneo Optuna con recuperación ante caídas. El
score sigue la convención del proyecto: **mayor = más anómalo**
(`score_samples` retorna `-sklearn.score_samples`).

```python
from src.data import load_or_generate_panel
from src.preprocessing import fit_transform_panel, split_matrix_for_model
from src.models import IsolationForestDetector, tune_iforest

df, schema = load_or_generate_panel(data_path="artifacts/data/data.csv",
                                    n_individuals=1_000, n_periods=10, seed=42)
X, keys, feature_names = fit_transform_panel(df, schema)
X_if, names_if = split_matrix_for_model(X, feature_names, "iforest")

# Estudio Optuna persistido en sqlite:///artifacts/tuning/optuna_iforest.db.
# Re-ejecutar con el mismo study_name/storage REANUDA tras una caída; los
# mejores params se guardan en artifacts/tuning/best_params_iforest.yaml tras
# cada trial, y el mejor detector reajustado va a artifacts/models/iforest.joblib.
study = tune_iforest(X_if, n_trials=25)   # pasa y=<etiquetas 0/1> para PR-AUC supervisado

detector = IsolationForestDetector.load("artifacts/models/iforest.joblib")
scores = detector.score_samples(X_if)     # mayor = más anómalo
flags = detector.predict(X_if)            # 1 = anomalía, 0 = normal
```

Sin etiquetas el objetivo de tuneo es `tail_separation` (separación de la cola del score);
con labels revisados que la compuerta 4.5 autoriza usa el AP contra ellos (ver abajo). `n_estimators`
va fijo en 300, `max_samples` es un **entero absoluto** (1 024–32 768) y la contaminación no se
busca; entrega
`y` para el objetivo supervisado PR-AUC / ROC-AUC. Ver
[`docs/models_isolation_forest.md`](docs/models_isolation_forest.md) para el
concepto, la API completa, el espacio de búsqueda, la referencia de parámetros y
los detalles de recuperación.

### Variational Autoencoder (VAE) — ajustar, puntuar y tunear

`src.models` también trae un VAE en PyTorch (`VAEDetector`) con las mismas
convenciones. El score es el **error de reconstrucción MSE por fila**, siguiendo
la convención **mayor = más anómalo** (un VAE entrenado sobre la masa normal
reconstruye mal las anomalías). La entrada dispersa se densifica internamente. El
entrenamiento escribe un `checkpoint.pth` por época en `artifacts/models/vae/`,
así que re-ejecutar con `resume=True` continúa desde la última época completada;
los mejores pesos se restauran al final de `fit`.

```python
from src.data import load_or_generate_panel
from src.preprocessing import fit_transform_panel
from src.models import VAEDetector, tune_vae

df, schema = load_or_generate_panel(data_path="artifacts/data/data.csv",
                                    n_individuals=1_000, n_periods=10, seed=42)
X, keys, feature_names = fit_transform_panel(df, schema)   # el VAE usa la matriz completa

# Ajustar y puntuar. Checkpoints por época en artifacts/models/vae/; resume=True
# continúa tras una caída. La pérdida es reconstrucción + beta*KL (beta=1 = VAE clásico).
detector = VAEDetector(latent_dim=8, hidden_dim=64, n_layers=2, beta=1.0, epochs=30)
detector.fit(X, checkpoint_dir="artifacts/models/vae", resume=True)
scores = detector.score_samples(X)     # mayor = más anómalo (error de reconstrucción)

# Tuneo Optuna. Estudio persistido en sqlite:///artifacts/tuning/optuna_vae.db;
# re-ejecutar con el mismo study_name/storage REANUDA. Los mejores params van a
# artifacts/tuning/best_params_vae.yaml cada trial; el mejor detector reajustado
# a artifacts/models/vae_best.pt. Objetivo no supervisado = pérdida de
# reconstrucción en validación (auto 'minimize'); pasa y=<etiquetas 0/1> para el
# objetivo supervisado PR-AUC / ROC-AUC (auto 'maximize').
study = tune_vae(X, n_trials=25)
best = VAEDetector.load("artifacts/models/vae_best.pt")
```

El VAE tiene **early stopping por época** dentro de cada ajuste (monitorea
pérdida de *validación*, no de entrenamiento, y restaura los pesos de la mejor
época), y ambos tuneos tienen además **early stopping entre trials**: el estudio
se detiene tras `patience` trials consecutivos sin mejora relativa mínima,
saltando los restantes. Son dos mecanismos distintos que conviven. Ver
[`docs/models_vae.md`](docs/models_vae.md) para el concepto, la API, el espacio
de búsqueda, la referencia de parámetros y los modos de objetivo.

### Interpretabilidad y reportería

`src.interpretability` explica *por qué* un punto puntuó alto, y `src.reporting`
arma la corrida en reportes compartibles. Toda función de interpretabilidad
guarda su figura en `artifacts/reports/figures/` y retorna un `dict`/ruta simple.

- **Isolation Forest**: `shap_summary_iforest` (atribución SHAP — intenta
  `shap.TreeExplainer` nativo, luego un `shap.Explainer` agnóstico sobre
  `score_samples`, luego importancia por permutación, logueando cuál se usó) y
  `path_length_analysis` (relaciona el score con el largo de camino promedio
  normalizado).
- **VAE**: `latent_space_plot` (codifica a medias latentes y proyecta a 2D vía
  UMAP, si no PCA) y `reconstruction_error_by_feature` (error de reconstrucción
  medio por feature — qué columnas reproduce peor el VAE).

Cada gráfico de atribución (SHAP, error de reconstrucción) se recorta a las 20
variables principales para que se pueda leer. El detalle completo, **todas**
las variables, queda en `artifacts/reports/feature_attribution.xlsx`
(`export_attribution_workbook`) — una hoja `iforest` y una `vae`, cada una con
columnas `variable` y su valor de atribución, ordenadas descendente.

`build_report(context, ...)` renderiza la corrida en dos entregables
autocontenidos bajo `artifacts/reports/`: un **Markdown** y un **HTML offline**
(CSS embebido, todos los gráficos interactivos vía Plotly, sin red ni
imágenes rasterizadas). No se genera PDF. El HTML incluye, además de las
métricas y figuras: cómo leer cada indicador, por qué los resultados son
estadísticamente confiables, qué significa cada parámetro del modelo
(marcando si el valor vino del tuneo o es el default), y el posicionamiento
del enfoque entre machine learning y econometría.

Junto a esos dos se genera **`model_documentation.md`**: el companion técnico
con los hiperparámetros exactos de ambos modelos, el registro completo de
calibración del umbral, la matemática del VAE, el preprocesamiento y el
catálogo de artefactos. Todo lo que el reporte de negocio deja fuera a
propósito para no abrumar al lector.

Ver [`docs/interpretability_and_reporting.md`](docs/interpretability_and_reporting.md)
para los conceptos, la API completa y el esquema del `context`.

> Todo el texto del reporte y su documentación está **en español**. Los
> comentarios y docstrings del código siguen en inglés.

### Escalamiento lineal sin estado

`src/preprocessing/linear_scaling.py` implementa reescalado afín
(`y = a·x + b`) del bloque continuo con numpy/pandas puro — sin sklearn, sin
clases y sin `.fit()`. Robust scaling `(x − mediana) / IQR` por defecto, que es
el que preserva la magnitud del outlier (lo que necesita el Isolation Forest) a
la vez que acota la escala (lo que necesita el VAE para no desbordar
gradientes). Ignora strings, booleanos y columnas clave (`id`, `codmes`, …).

```bash
python -m src.preprocessing.linear_scaling   # ejemplo ejecutable
```

Ver [`docs/escalamiento_lineal.md`](docs/escalamiento_lineal.md) — incluye la
advertencia de fuga de información y la forma de dos pasos que la evita.

### Decisiones de modelado y hallazgos

[`docs/decisiones_de_modelado.md`](docs/decisiones_de_modelado.md) sustenta las
decisiones que el código toma pero que no estaban escritas: por qué el
Isolation Forest lleva más pruebas de Optuna que el VAE (costo por trial, no
tamaño del espacio), por qué `epochs` es un hiperparámetro tuneado y no una
constante, qué hace cada etapa de la transformación del DataFrame y cómo afecta
a cada detector, y los 9 hallazgos de la última ronda con su corrección.

Incluye la evaluación de desempeño medida: tiempos por fase, costo real de
pasar el reporte a 100% Plotly, y dónde está el cuello de botella (la
evaluación del bosque, no el tuneo).

### Marco de validación no supervisada

[`docs/validacion_no_supervisada.md`](docs/validacion_no_supervisada.md) es el
marco metodológico para validar ambos detectores **sin ground truth**:
estabilidad ante semillas e hiperparámetros, curvas Excess-Mass / Mass-Volume
(Goix et al. 2015; Clémençon & Thomas 2018), rareza estructural y consenso
entre detectores, validación específica para datos panel, y diagnósticos del
VAE (posterior collapse con el umbral δ=0.01 de Burda et al. 2016).

Cada sección está etiquetada **[IMPLEMENTADO] / [PARCIAL] / [PROPUESTO]** con
la ruta del módulo correspondiente, así que el documento sirve tanto de mapa de
lo que ya hace el proyecto como de backlog de lo que falta. Incluye la tabla de
fuentes primarias verificadas y una limitación declarada explícitamente: el
diseño *leave-one-period-out* aplicado a ranking no supervisado es una
construcción metodológica propia, no un método publicado con ese nombre.

### Un solo archivo de configuración y experimentos del apartado 9

El segmento del apartado 8, la columna de identidad del analista, las columnas que solo
identifican un registro y los experimentos del apartado 9 se editan en **un solo archivo**:
`configs/pipeline.yaml`.

```yaml
data:
  identification_columns: [puesto, nombre_empleado]   # nunca entran al modelo, en ninguna fase
diagnostic:
  segment_column: region        # columna del panel; '' desactiva el desglose
experiments:
  families: [capacity, beta_kl, loss_by_type, ablation, backtest, window_stability]
  vae_fit_budget: 16            # reentrenos del VAE compartidos (0 = ninguno)
```

Precedencia: flag > valor en código > archivo > default. Si el segmento que pides no existe en
el panel, la corrida se detiene al inicio y te dice la columna más parecida y todas las
disponibles. Las seis familias que antes decían `NOT_REQUESTED` (capacidad y dimensión latente,
beta y programación KL, pérdidas por tipo de feature, ablación de familias, backtests
temporales, estabilidad entre ventanas) ahora **corren por defecto**; detalle y costo en
`docs/guia_practica.md`.

`data.identification_columns` marca columnas que solo sirven para identificar un registro
(puesto, nombre, área, un número de referencia interno, ...): quedan fuera de TODA fase que
decida qué ve el modelo (features de IF/VAE, filtro de fila en cero, diagnóstico de
transformaciones numéricas, sensibilidad post-entrenamiento). `dashboard.identity_columns`
(una LISTA: pueden mostrarse varios campos a la vez en la tarjeta del caso) se agrega
automáticamente a esta lista, sin repetirla ahí. Esta lista es un superconjunto de esa: un
nombre que solo está aquí queda fuera del modelo pero nunca se muestra en la tarjeta del
dashboard — sigue apareciendo donde identificar es el punto de todos modos (Excel de OOT,
perfil crudo del panel). Un nombre que no existe en el panel solo avisa, nunca rompe la
corrida. Todo se resuelve en un solo lugar (`src/data/loader.py::key_columns`), así que
agregar una columna aquí es la única edición necesaria; ver `CONTEXT.md` → "Identification
columns".

### VAE: embeddings en lugar de one-hot para las categóricas

`vae.categorical_representation` (en `configs/pipeline.yaml`, o `--vae-categorical-representation embedding`) cambia cómo el VAE ve las
variables categóricas: en vez de una columna por nivel (que sobrepondera `recon_topk`), **un índice por variable** (tokens MISSING/UNKNOWN
explícitos), un embedding aprendido por variable y **una sola contribución al score por variable original**. El Isolation Forest no cambia.
Comparación controlada (sintéticos, ambas representaciones con las mismas dos normalizaciones): con la misma normalización los lugares top-k categóricos
pasan de 72–73 % a 34–35 % (25 % esperado), `recon_topk` de azar a AP 0.22 y la estabilidad entre semillas de 0.46 a 0.90. **El default sigue en `onehot`**:
tres criterios de aceptación no se cumplen (tail_separation del score de producción, y estabilidad entre ventanas medida literalmente contra el one-hot completo,
inflada por atributos categóricos estáticos). Detalle: `docs/models_vae.md` §2c y `docs/validation/2026-09-25_vae_representations/`.

```bash
python main.py --vae-categorical-representation embedding
py tools/compare_vae_representations.py --individuals 600 --periods 14 --epochs 20 --seeds 11 23 37
```

### Labels revisados por eventos y compuerta de supervisión

`data.csv` no trae la columna target. Si existe una tabla aparte con los
resultados revisados, la Fase 8c la usa **después** de ajustar IF y VAE (nunca
para entrenarlos): evalúa sus scores contra esos labels, decide la **compuerta
4.5** y, solo si hay evidencia suficiente, corre challengers supervisados.

- **Dónde va la tabla:** un CSV (o parquet) en `data/reviewed_labels/` (o
  `--labels-path archivo.csv`) con al menos `entity_id`, `codmes` (`YYYYMM`) y
  `target` (`1` anomalía confirmada, `0` normal confirmado, vacío = sin decisión).
  Opcionales: `label_status`, `episode_id`, `maturity_date`.
- **Sin inventar negativos:** una fila del panel que el archivo no menciona es
  *desconocida*, no 0; `pending`/`uncertain`/`conflict`/... tampoco son negativos.
- **Semáforo por episodios positivos maduros e independientes:** `< 30` ->
  seguir con IF/VAE; `30-99` -> exploración con logística penalizada o hazard
  discreto (con muy pocos grados de libertad); `100-199` piloto; `>= 200` y
  cálculo formal -> candidato. Cualquier veto (target ambiguo, labels en
  conflicto, no revisado convertido en negativo, ...) lo baja a rojo.
- **Si la carpeta está vacía, el archivo no tiene nada o está corrupto, el
  proceso no se cae:** se ignora (queda escrito en el log y en el reporte) y todo
  lo demás corre igual.

```bash
python main.py                                   # busca data/reviewed_labels/ solo
python main.py --labels-path C:\datos\labels.csv --review-capacity-k 200
python main.py --event-challengers off           # solo evaluar IF/VAE, sin challengers
python main.py --event-challengers force         # exploratorio aunque la compuerta esté en rojo
python main.py --no-run-event-supervision        # omite la Fase 8c
python main.py --tune-with-labels off            # el tuneo del IF nunca usa los labels revisados
python main.py --tune-min-positive-rows 20       # positivos mínimos en los meses de validación
python main.py --iforest-max-samples-range 1024 16384   # rango absoluto de ψ (filas por árbol)
```

**Tuneo con labels (Fase 5b).** Antes de tunear, si la compuerta 4.5 autoriza labels (nivel sobre rojo, sin vetos) y los meses de validación tienen suficientes positivos maduros, el tuner del IF maximiza el AP contra esos labels (solo como objetivo de validación, nunca para entrenar); si no, queda label-free. `--supervised` (ground truth) tiene prioridad.

Salidas: `artifacts/reports/label_gate.json` (acta de la compuerta),
`event_evaluation.csv` y `event_challengers.json`, y un capítulo en el reporte.
Detalle completo, umbrales y fallbacks: `CONTEXT.md` y `docs/guia_practica.md`.

### Dashboard de consola

Durante la corrida, `main.py` muestra un panel en vivo en lugar de líneas de log
desplazándose:

- barra de progreso ponderada y **fase actual con cronómetro** -- el seguimiento
  cubre **todas las fases** (preprocesamiento, tuneo Optuna, épocas del VAE,
  evaluación, sensibilidad, interpretabilidad, reporte), no solo la suite;
- **`↳ función`**: las funciones que se están ejecutando dentro de la fase (la más
  interna resaltada), cada una con **su propio tiempo transcurrido** — un
  cronómetro que sigue creciendo mientras nada avanza es la señal de que algo
  está atascado;
- **una barra estilo tqdm por cada prueba en curso** (p. ej. las pruebas de la
  suite diagnóstica, los reajustes de estabilidad, los puntos de las mallas de
  experimentos) con `n/total`, porcentaje, tiempo, ETA y el elemento en proceso;
- checklist fijo de las 20 fases, panel de supuestos IF/VAE, KPIs de la corrida,
  salud del equipo (RAM/CPU) y cola del log.

Teclas: `v` detalle del log, `o` abrir la vista web, `p` pausa.

Se desactiva solo si la salida no es un terminal (redirigida, CI) o si falta
`rich`, para no corromper un log capturado. `--no-console-ui` lo fuerza off; en
ese modo (y en CI) las barras **tqdm reales** se dibujan directamente en la
terminal. Con el dashboard activo, las mismas barras se muestran dentro del panel
(con el formato exacto de tqdm) porque ambas salidas se pisarían entre sí.

### Ejecutar `main.py` — el pipeline completo

```bash
python main.py                   # 2000 individuos x 16 periodos, con tuneo
python main.py --quick           # 500 x 13, 5 trials cada uno — corrida de humo
python main.py --full            # 100_000 x 16, 50/30 trials
python main.py --top-n 100       # exporta los 100 individuos más riesgosos
python main.py --panel-features  # reactiva lag/diff/ratio/own-z + estacionalidad
python main.py --supervised      # usa ground truth para tuneo/métricas (default: no supervisado)
python main.py --contamination 0.05   # punto de operación del Isolation Forest
python main.py --rare-min-frequency 0.01   # agrupa más categorías raras antes del one-hot
                                            # (si una categórica muy granular domina el
                                            # ranking de atribución del VAE — ver feature_attribution.xlsx,
                                            # hoja vae_by_source)
python main.py --no-live-view    # no abre la vista de progreso local en el navegador
python main.py --diagnostic-segment-column region  # apartado 8 por una columna propia (gana al archivo)
python main.py --config otra.yaml                # otro archivo de configuración
python main.py --diagnostic-experiment-capacity-grid 4 8 16  # refits VAE opt-in
python main.py --no-auto-install-suite  # valida ifvae_diag, pero no lo instala
python main.py --analyst-identity-columns puesto area  # uno o más campos bajo el ID
python main.py --no-auto-install-deps  # si falta una dependencia, solo avisa y detiene (default: la instala)
python main.py --skip-dependency-check  # omite el chequeo de dependencias (entorno ya validado)
python main.py --sensitivity-high-zero-cutoff 0.90  # regla de registros casi vacíos
python main.py --no-run-sensitivity-analysis  # omite la Fase 9d post-entrenamiento
python main.py --help
```

### Las 4 formas de correr el proyecto

"La suite" = el capítulo de diagnóstico cruzado IF-VAE (Fase 9c) + el análisis
de sensibilidad post-entrenamiento (Fase 9d) -- los dos pasos más costosos
después del tuneo mismo. "Reusar lo entrenado" = cargar el Isolation Forest y
el VAE ya guardados en `artifacts/models/` (y sus `best_params_*.yaml` en
`artifacts/tuning/`) en vez de tunear/ajustar de nuevo. Las cuatro
combinaciones son cuatro puntos de entrada, cada uno un nombre de conveniencia
sobre banderas de `main.py` -- ninguno duplica lógica, los cuatro llaman al
mismo `run_pipeline`:

Las cuatro opciones exportan el top 5%, lo ordenan con el [agente local](agentic/README.md) según las
prioridades de `agentic/config/prioridades.yaml` y publican el dashboard del analista en ese orden. Las
personas y meses que salen quedan en [`alertas_pasadas/`](alertas_pasadas/README.md) y no se repiten en la
siguiente corrida. Para publicar en cambio la selección de un agente externo:
`python scripts/build_triaged_dashboard.py --cases PAQUETE/cases.json --response decisiones.json --policy politica_aprobada.json`.
No se vuelve a entrenar en ese segundo paso; se requieren todas las decisiones y sus justificaciones.

**Las dos ejecuciones del proyecto.** `python main.py` es la suite completa: procesa, busca hiperparámetros, entrena,
valida y deja un candidato con su tablero `validation_scorecard.md`. Cuando el modelo está definido y una persona lo
aprueba, cada mes se corre solo `python produccion.py`: usa ese modelo congelado, acepta un panel con meses nuevos, no
busca ni entrena nada, y entrega la cola, los Excel, el dashboard y `champion_monitor.md`. Guía:
[dos ejecuciones](docs/dos_ejecuciones.md).

```bash
python main.py                                                              # suite completa
python produccion.py --promover --aprobado-por "Nombre" --motivo "Por qué"  # una persona aprueba
python produccion.py                                                        # cada mes
```

Las demás entradas son atajos de desarrollo:

| Script | Banderas equivalentes | Tunea/ajusta | Corre la suite |
|---|---|---|---|
| `python main.py` | (ninguna, es el default) | Sí | Sí |
| `python train_no_suite.py` | `main.py --no-suite` | Sí | No |
| `python suite_plus_sensitivity.py` | `main.py --reuse-trained` | No (reusa) | Sí |
| `python best_params_no_suite.py` | `main.py --best-params` | No (reusa) | No |

```bash
python main.py --quick                      # flujo completo: tunea, ajusta, corre la suite
python train_no_suite.py --quick             # tunea/ajusta igual, sin la suite (más rápido, mismos detectores)
python suite_plus_sensitivity.py --quick     # reusa el modelo ya entrenado, corre la suite igual
python best_params_no_suite.py --quick       # reusa el modelo ya entrenado, sin la suite (el más rápido)
```

Cada script acepta las mismas banderas que `main.py` y las reenvía tal cual
(por ejemplo `--quick`/`--full`/`--top-n`); solo agregan la bandera propia
(`--no-suite`, `--reuse-trained` o `--best-params`, que es exactamente
`--reuse-trained --no-suite` combinadas) antes de llamarlo. `--no-suite`
apaga `run_diagnostic_suite` y `run_sensitivity_analysis` juntos, sin tocar
ninguna otra fase (carga de datos, preprocesamiento, evaluación, Excel de
OOT, reporte, dashboard, atribución de features siguen corriendo igual).

**Reusar lo entrenado falla fuerte, nunca entrena en silencio como
respaldo:** si todavía no hay un modelo guardado, se detiene pidiendo correr
`python main.py` una vez primero; si los datos o el preprocesamiento
cambiaron desde que el modelo se entrenó (otra cantidad de columnas, u otra
huella de arquitectura para el VAE mixto), se detiene con un error explícito
en vez de puntuar con un modelo que ya no corresponde a los datos actuales.

La suite `ifvae_diag` está activa y se auto-instala desde la copia vendorizada
del repositorio cuando hace falta; no requiere un `pip install` manual. Para una
explicación breve de los modelos, las mallas experimentales, la gestión de
casos del dashboard y la descarga del historial completo, empieza por
[`docs/guia_practica.md`](docs/guia_practica.md).

La Fase 9d genera `sensitivity_analysis.html/.xlsx`, cuatro tablas CSV y un
resumen JSON. Prueba ablación, null, cero, combinaciones y niveles crecientes
de pérdida de información sin reajustar los modelos. Las etiquetas disponibles
se usan únicamente después del entrenamiento para medir el cambio de
performance. El análisis de calidad cuenta cero como información faltante y
evalúa expresamente la exclusión de registros con al menos 90% de entradas en
cero o nulas.

**La estrategia por defecto es NO SUPERVISADA.** Las etiquetas de ground truth se
cargan siempre que exista el archivo (los diagnósticos las usan igual), pero sólo
alimentan el objetivo de tuneo y las métricas supervisadas (PR-AUC/ROC-AUC contra
etiquetas reales) cuando se pasa `--supervised` explícitamente. Que las etiquetas
simplemente existan ya no cambia la estrategia de la corrida en silencio, y el
reporte tampoco muestra métricas supervisadas cuando la corrida no las calculó.

**Vista de progreso en vivo.** Por defecto, al iniciar el pipeline se abre una
página local (`http://127.0.0.1:<puerto>/`, nunca accesible fuera de esta
máquina) que se actualiza cada segundo: porcentaje de avance, barra, fase actual
con spinner y el diagrama de flujo creciendo conforme las fases completan. Debajo
de la fase actual muestra en vivo **qué función se está ejecutando y cuánto lleva**
(la pila de funciones anidadas, cada una con su cronómetro, que sigue corriendo
entre una actualización y otra), **el avance de cada prueba con
barra** (`n/total`, %, tiempo, ETA y el elemento en proceso, p. ej.
`seed=2042`) y las últimas funciones terminadas con su duración; además **cada
tarjeta de fase muestra las barras que corrieron dentro de ella**, y el HTML
estático `flow_visualization.html` las lista en el detalle de cada nodo. Si el
proceso se cancela o muere, la página lo detecta y marca la fase interrumpida en
vez de quedarse congelada en "running". `--no-live-view` la desactiva (por
ejemplo en CI). El mismo flujo, reproducible tras la corrida, queda en
`artifacts/reports/flow_visualization.html`.

El orquestador corre datos → validación de supuestos → preprocesamiento →
Isolation Forest + VAE (tuneo/ajuste) y su fusión → evaluación → **calibración de umbral** →
Excel OOT → top 5% → sin lo ya alertado → **agente local** → dashboard del analista →
alertas pasadas → diagnóstico cruzado IF–VAE (Fase 9c) →
sensibilidad post-entrenamiento (Fase 9d) → interpretabilidad → reporte HTML/MD,
sobre el diseño cronológico libre de fugas documentado en
[`docs/leakage_free_pipeline.md`](docs/leakage_free_pipeline.md).

**Orden de la interpretabilidad.** La Fase 10 (SHAP, UMAP) corre **después** de
que todos los Excel están en disco: es la etapa más lenta y no produce entregable
propio, así que ejecutarla antes dejaría la cola de revisión esperando.

**Las panel features vienen APAGADAS aquí.** `--panel-features` /
`--no-panel-features` controla si el preprocesamiento genera features
lag/diff/ratio/own-z + estacionalidad dentro de cada entidad — apagadas por
defecto en `main.py` porque el uso con datos reales de este pipeline ya las
calcula en un flujo aguas arriba. Enciéndelas para el flujo con datos sintéticos.
Ver `CONTEXT.md` para el sustento completo y su consecuencia sobre el recall de
anomalías `local`/`contextual`.

**Partición.** Los periodos se dividen entrenamiento / validación / prueba / OOT en
orden temporal (8 / 2 / 3 / 3 por defecto con 16 periodos; `--n-val-periods`,
`--n-test-periods`, `--n-oot-periods`). Entrenamiento ajusta el preprocesamiento y
los modelos, validación selecciona hiperparámetros *y* calibra el umbral de
alerta, prueba se lee exactamente una vez al final, y OOT se reserva después de
prueba exclusivamente para la cola de revisión del negocio.

**Entregable principal — la cola priorizada por riesgo.** Cada detector escribe

```
artifacts/reports/oot_p95_iforest.xlsx
artifacts/reports/oot_p95_vae.xlsx
```

por defecto, **todo individuo en o por encima del percentil 95** del puntaje
en el bloque OOT, con formato **ID – PERÍODO – SCORE – BANDA – VARIABLES** y
una columna `alert` que marca las filas sobre el umbral calibrado. La columna
`período` lleva el mes exacto en que la entidad fue alertada (el nombre real
de esa columna es el que tenga tu panel, p. ej. `codmes`). La banda clasifica
cada fila exportada por defecto en `p95`/`p99` — la más alta que alcanza — calculado sobre la
población completa del bloque OOT, no sobre la selección exportada.

Un percentil escala con el tamaño del portafolio en vez de fijar un número; para
una cola de tamaño fijo usa `--top-n 50` (o cualquier N), que vuelve al
comportamiento anterior de "las 50 puntuaciones más altas". `--oot-min-percentile`
cambia el corte por defecto. Una fila por individuo: cuando el bloque de prueba
abarca varios meses, cada entidad se representa por su mes de mayor score — y
ese es el mes que queda en la columna de período.

**Compuerta P95 entre capas.** Al terminar el Isolation Forest y **antes** de que
arranque el VAE, se exporta `artifacts/reports/p95_checkpoint_iforest.xlsx` con
todos los registros sobre el percentil 95 (calculado sólo sobre filas in-time) y
todas las columnas originales. El artefacto se valida (existe, no vacío, relectura
reproduce el shape exacto, checksum) y si falla, se lanza `ArtifactGenerationError`
y el VAE **no** arranca.

**Umbral.** `--threshold-method pot` (default) ajusta una Pareto Generalizada a la
cola de scores de validación y la invierte para una tasa de falsa alarma objetivo
(`--threshold-target-far`); `--threshold-method percentile` usa
`--threshold-percentile`. En ambos casos se calibra sobre validación y sólo se
aplica a prueba.

## Estructura del proyecto

**Código fuente en la raíz, todo lo generado bajo `artifacts/`.** Ese es el
principio organizador: la raíz sólo contiene lo que escribe una persona, y todo
el estado generado puede inspeccionarse — o borrarse — en un solo lugar.

```
Modelo-v0.1/
├── main.py                 # orquestador (fases, CLI argparse)
├── setup_validator.py      # verificación de entorno/dependencias
├── requirements.txt
├── README.md               # esta guía
├── CONTEXT.md              # memoria persistente del proyecto
├── configs/                # pipeline.yaml: columnas, percentiles, memoria, agente
├── agentic/                # agente local: tu lista, expertos, modelo de lenguaje y su instalador
├── alertas_pasadas/        # personas y meses ya alertados (los CSV no se suben a Git)
├── review_memory/          # casos descartados y confirmados (los archivos no se suben a Git)
├── schemas/                # contratos del top 5% y de la respuesta del agente
├── src/
│   ├── data/               # cargador de panel + generador sintético
│   ├── preprocessing/      # pipeline (transformaciones, features de panel) + diagnósticos
│   ├── models/             # Isolation Forest + VAE + fusión de puntajes + stacking + early stopping de trials
│   ├── evaluation/         # partición OOT, cruce con GT, métricas, umbrales, exports Excel,
│   │                       # puente a la suite IF–VAE, sensibilidad post-entrenamiento
│   ├── interpretability/   # SHAP, largo de camino, espacio latente, reconstrucción por feature
│   ├── reporting/          # reportes, dashboard del analista, visualización de flujo
│   └── utils/              # rutas, logging, observabilidad, dashboard de consola, supuestos
├── tests/                  # pruebas del proyecto (pytest)
├── tools/                  # herramientas adyacentes; if_vae_diagnostic_suite/ es un paquete
│                           # vendorizado con sus propias pruebas y su propio quality gate
├── docs/                   # fuentes *.md + documentation.html generado
└── artifacts/              # TODO lo que el pipeline escribe (fuera de control de versiones)
```

## Pruebas

```bash
python -m pytest tests -q                        # pruebas del proyecto
cd tools/if_vae_diagnostic_suite
PYTHONPATH=src python scripts/quality_gate.py    # pruebas + complejidad + mutantes de la suite
```

Se ejecutan por separado: ambos árboles tienen un paquete `scripts` de primer
nivel y un solo `pytest` no puede recolectarlos juntos. Las pruebas que ajustan un
VAE real usan un directorio temporal de checkpoints (nunca `artifacts/models/vae/`);
las reglas para añadir pruebas están en `CONTEXT.md` → *Testing*. Para verificar
el pipeline completo, ejecutar `main.py` desde un directorio temporal, no desde la
raíz del proyecto.

## Documentación

- [`docs/arquitectura_dos_etapas.md`](docs/arquitectura_dos_etapas.md) — la arquitectura vigente: qué fase hace qué,
  en qué orden y qué deja en disco.
- [`docs/runbook_despliegue_paso_a_paso.md`](docs/runbook_despliegue_paso_a_paso.md) — **empieza aquí si vas a instalar o probar**:
  once pasos, de una máquina vacía al paquete de evidencia, con qué elegir y cómo saber que salió bien.
- [`docs/documentation.html`](docs/documentation.html) — toda la documentación
  consolidada en una página offline navegable. Regenerar con
  `python docs/build_docs.py` tras editar cualquier `.md`; **nunca editarla a
  mano**, es un archivo derivado.
- `CONTEXT.md` — memoria del proyecto: arquitectura y contratos **vigentes**
  (datos, preprocesamiento, defaults) que hay que conocer antes de tocar código.
- `CHANGELOG.md` — el histórico fechado detrás de esas decisiones: mediciones,
  hallazgos y su corrección, en el orden en que ocurrieron.
# Engineering validation (2026-11-25)

The maintained engineering contract is [AGENTS.md](AGENTS.md).
Run `python -m pip install -r requirements-dev.txt`, then
`python scripts/quality_gate.py --base-ref HEAD` and `python -m pytest -q`.
`make chore-lint` and `make test` provide equivalent commands where Make is available.
The complexity ceiling is 10 for new functions; explicit legacy exceptions
must decrease or stay unchanged. CI verifies the same contract.

The Excel control export uses P95+. The report adds cumulative P95/P97/P99
unique-person cards with IF/IF+VAE/intersection breakdown. The official analyst
dashboard shows the P95 union in the local agent's order with review marks, without the person-months already
alerted (ADR-003). Optionally, `scripts/build_triaged_dashboard.py` replaces it
with the validated selection of an external agent. Display percentile ranks do not define membership.

`--best-params` / `--reuse-trained` now require the model `.inputs.json`
manifest. Run training once after upgrading old artifacts. A changed in-time
matrix, feature order, fitted preprocessor or model checksum rejects reuse with
a clear retraining message. This conservative check favors reproducible scoring
over accepting a same-width but semantically incompatible model.

Architecture, state diagrams, stack and release evidence:
[review](docs/production_review_2026-11-25.md) and
[HTML](docs/production_review_2026-11-25.html).
