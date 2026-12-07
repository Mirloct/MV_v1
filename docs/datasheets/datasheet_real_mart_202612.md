# Datasheet del mart real — versión 202612

> Formato: *Datasheets for Datasets* (Gebru et al., 2021).
> Destino en el repo: `docs/datasheets/datasheet_real_mart_202612.md` (ledger, fila 10.4).
> Solo descripciones y agregados. No contiene filas, nombres ni números de documento.
> Los puntos marcados con **[POR CONFIRMAR]** deben revisarse antes de enviar.

## 1. Motivación

- **Dueño actual:** Marco.
- **Quién lo construyó:** desconocido.
- **Para qué:** apoyar la decisión de investigar a profundidad o no a una persona (colaborador).
- **Usos fuera de alcance:** desconocido.

## 2. Composición

- **Qué es una fila:** persona × mes.
- **Columnas clave:** `codclavepartycli` (persona) y `codmes` (mes). Formato de `codmes`: desconocido.
- **Personas:** aproximadamente 20 mil.
- **Meses:** 24 meses de información por persona, a frecuencia mensual.
- **Primer y último periodo:** desconocido.
- **Variables (tipo, unidad, sistema de origen, definición):** existe un diccionario de datos; ubicación del diccionario: desconocido.
- **Columnas que solo identifican (no deben entrar al modelo):** `codclavepartycli`, `codmes`, `desareapersonal`, `despuestocolaborador`, `fecingresocolaborador`, `fecretirocolaborador`, y los atributos de este mismo tipo que describen al individuo.

### Tipo de documento

- Personas con código 7/L (ficticio): **0 %**.
- Personas con código a/b (tutor o representante): desconocido.

### Retroalimentación

- Ninguna columna es etiqueta ni consecuencia de una alerta pasada.
- Existe una columna `target` que se puede cargar solo como referencia.

### Huecos conocidos

- En términos generales no hay meses faltantes.
- Migraciones de sistemas y productos que entraron o salieron: desconocido.

## 3. Recolección

- **Versión de extracción:** versión 10.
- **Ventana:** 24 meses.
- **Frecuencia de carga:** mensual.
- **Sistemas de origen y consulta:** desconocido.
- **Valor de cada mes:** **[POR CONFIRMAR]** la respuesta original indica a la vez que el valor "se corrige cada mes" y que "no se corrige". Redacción provisional: el valor de cada mes no se corrige con posterioridad. Si en realidad hay correcciones posteriores, es fuga de información del futuro y debe decir qué columnas y con qué demora.
- **Columnas que se revisan:** ninguna.

## 4. Preprocesamiento previo

- **Filtro:** solo colaboradores.
- **Exclusión de filas:** no se excluyen filas.
- **Agregaciones, deduplicación, conversión de moneda, recortes:** desconocido.
- **Variables creadas:** desde la versión anterior solo se agregaron variables creadas.

## 5. Faltantes

- No hay faltantes en general.
- **Única fuente de nulos:** ratios cuyo denominador es nulo.
- **Cero:** es un valor real.
- **Consecuencia escrita:** el pipeline imputa cero sin indicador. En los ratios con denominador nulo, el cero imputado se confunde con un cero real. Un caso así no significa "valor cero" sino "no hay dato".
- Mecanismo del faltante por variable (al azar, depende de otra variable, depende del propio valor): desconocido; solo se sabe que ocurre en ratios con denominador nulo.

## 6. Sesgos y límites

- **Representación:** por puesto. A mayor jerarquía hay menos personas; es un efecto natural de la estructura.
- **Variables cuyo significado cambió:** ninguna.
- **Estacionalidad esperada:** diciembre, marzo y julio.

## 7. Etiquetas

- **Existen:** sí.
- **Origen:** revisiones de los investigadores.
- **Quién adjudica:** los investigadores.
- **Demora entre evento y etiqueta:** desconocido.
- **Qué alertas se revisaron:** desconocido.
- Riesgo a tener presente: sesgo de verificación (R-07).

## 8. Usos

- **Uso aprobado:** priorizar casos para investigación a profundidad. El modelo prioriza, no dictamina fraude.
- **Base legal:** existe. Detalle del documento o norma: desconocido.
- **Retención:** desconocido.
- **Quién ve resultados por fila:** solo los investigadores, de forma individual y solo de los casos alertados.

## 9. Mantenimiento

- **Dueño:** Marco. Contacto: desconocido.
- **Cómo se anuncian cambios de esquema:** desconocido.
- **Versionado:** versión interna (actual: 10).
- **Cambios desde la versión anterior:** solo variables creadas.
