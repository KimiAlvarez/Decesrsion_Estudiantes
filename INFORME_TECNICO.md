# Pipeline de Machine Learning end-to-end para la detección temprana de deserción universitaria

**Asignatura:** Aprendizaje Supervisado · **Actividad Práctica #1**
**Equipo:** Integrante 1 · Integrante 2 · Integrante 3 &nbsp; `[Verificar antes de entregar: reemplazar por los nombres reales]`
**Dataset:** *Student Dropout & Academic Success (12k)* — Kaggle, licencia CC0 — <https://www.kaggle.com/datasets/vedauv/student-dropout-and-academic-success-12k>

---

## Resumen ejecutivo

Se construyó un pipeline modular y reproducible (ingesta → partición → EDA → limpieza y atributos propios → `ColumnTransformer` → modelos) que, a partir de 12.000 registros estudiantiles, resuelve dos tareas supervisadas: **clasificar** si un estudiante desertará (`dropout`) y **estimar** su promedio final (`final_gpa`).

- **Clasificación** (test, 1.800 estudiantes): regresión logística con accuracy 0,918, recall de desertores 0,773, F1 0,806 y ROC-AUC 0,960. El SVM lineal y el SVM RBF rinden prácticamente igual; los ensambles de árboles no la superan.
- **Regresión** (test): RMSE 0,307 y MAE 0,242 puntos de promedio con regresión regularizada.
- **Atributos propios:** mejoran de forma modesta la regresión lineal (RMSE en validación cruzada 0,3252 → 0,3189) y **no aportan** a la clasificación; se reporta así, sin maquillaje (§4.3).
- **Advertencia principal:** el dataset es **sintético**; las cifras demuestran la metodología, no el desempeño que se tendría con estudiantes reales (§8).

---

## 1. Fase 1 — Encuadre del negocio y objetivos

### 1.1 Definición del problema

**Empresa hipotética:** la *Oficina de Retención Estudiantil* de una universidad con ocho carreras.

**Problema real:** cada semestre una parte de los estudiantes abandona sin que la institución lo detecte a tiempo. En los datos, **22 %** de los estudiantes deserta. Hoy la detección es reactiva (se descubre cuando el estudiante ya no se matricula) y las tutorías se asignan por intuición o por demanda, no por riesgo.

**Objetivo del trabajo:** construir un modelo que, con la información disponible de cada estudiante (perfil, hábitos de estudio, asistencia, carga laboral, estrés, notas), **estime su probabilidad de deserción** y su **promedio final esperado**, para priorizar la ayuda antes de que el abandono ocurra.

### 1.2 Alineación estratégica

| Objetivo institucional | Cómo lo apoya el modelo |
|---|---|
| Aumentar retención y graduación (indicador de calidad y de acreditación) | Lista priorizada de estudiantes en riesgo al inicio de cada ciclo. |
| Optimizar recursos de tutoría y becas (limitados) | Se asignan por probabilidad de riesgo y no por orden de llegada. |
| Proteger ingresos por matrícula | Cada deserción evitada conserva los ingresos de los semestres restantes. |
| Alimentar un sistema *downstream* de decisión | La salida (probabilidad + atributos influyentes) alimenta un tablero para tutores y coordinadores. |

**Criterio económico de intervención** (sin inventar cifras; el equipo las completaría con datos institucionales): conviene intervenir a un estudiante cuando

> P(deserción) × efectividad de la intervención × valor de retenerlo  >  costo de la intervención

donde *valor de retenerlo* ≈ matrícula anual × años que le restan. Esto explica por qué el **recall** (no dejar escapar desertores) pesa más que la precisión: un falso negativo pierde el valor completo, un falso positivo solo cuesta una tutoría innecesaria.

### 1.3 Formulación del algoritmo

**¿Por qué aprendizaje supervisado?** Se dispone de ejemplos históricos **etiquetados**: para cada estudiante se conoce el resultado (`dropout`, `final_gpa`). El objetivo es aprender `f(x) → y` que generalice a cohortes nuevas.

| Tarea | Tipo | Entradas / salida |
|---|---|---|
| Predecir `dropout` | **Clasificación binaria** | Múltiples atributos de entrada (multivariable) → una sola salida (univariada) |
| Predecir `final_gpa` | **Regresión múltiple y univariada** (terminología de Géron: varios atributos, un único valor por estudiante) | Idem |

**¿Por qué aprendizaje por lotes (*batch/offline*) y no *online*?**

1. Los datos llegan en **ciclos académicos discretos** (semestres), no como un flujo continuo.
2. La etiqueta se observa **con retraso** (al cierre del ciclo): no hay retroalimentación inmediata para actualizar el modelo.
3. 12.000 filas × 23 columnas **caben en memoria**; reentrenar es barato.
4. Las relaciones (estudio, asistencia → desempeño) cambian lentamente; un modelo versionado por cohorte es más **auditable**.
5. El aprendizaje *online* se justificaría con flujos diarios de eventos (por ejemplo, *clics* del LMS) o con *drift* rápido; no es el caso aquí.

### 1.4 Métricas de evaluación y su justificación

**Regresión (`final_gpa`, escala 0–4):**

- **RMSE** (norma L2): penaliza más los errores grandes y está en las mismas unidades que el objetivo (puntos de promedio). Es la métrica de optimización natural de los mínimos cuadrados.
- **MAE** (norma L1): error absoluto promedio, fácil de explicar a coordinadores y más robusto a atípicos.
- Se reportan **ambas** porque su cociente diagnostica la forma del error: en el mejor modelo RMSE/MAE = 0,307/0,242 = **1,27**, muy cercano a 1,25, el valor teórico de errores gaussianos; no hay errores extremos que dominen.

**Clasificación (`dropout`):** con 78 % de no desertores, un modelo que predice «nadie deserta» alcanza 78 % de *accuracy* sin detectar a nadie. Por eso se usan **precisión, recall y F1 de la clase desertor**, y **ROC-AUC** (independiente del umbral).

---

## 2. Fase 2 — Ingesta automatizada

Archivo: `src/ingest.py` · función `ingest()`.

1. Si `data/dataset.csv` existe y es válido → se usa como **caché** (sin red).
2. Si no, **descarga desde Kaggle** con `kagglehub` (sin pasos manuales).
3. Si no hay red o credenciales → **respaldo local** desde `archive.zip`.
4. Siempre se **valida** el esquema (23 columnas requeridas), el número de filas y que `dropout` sea binaria, y se compara el **SHA-256** con el de la versión usada en este informe (`ecc2b379…1887`). Un hash distinto genera una advertencia (o un error con `strict_hash=True`), porque Kaggle puede actualizar el dataset.

La escritura es atómica (archivo temporal + reemplazo) y la variable `INGEST_OFFLINE=1` omite la descarga. `load_raw()` en `src/data_prep.py` invoca `ingest()`, de modo que **ejecutar `python main.py` es el único paso necesario**. Comportamientos cubiertos por pruebas automáticas (`tests/test_ingest.py`): caché, respaldo, modo sin conexión, error claro sin fuentes, esquema inválido y hash distinto.

> **[Verificar antes de entregar]** La descarga real desde Kaggle no pudo probarse en el entorno donde se desarrolló (sin acceso a kaggle.com). Se verificaron la caché, el respaldo y la validación. Para probarla, ejecutar `python -c "from src.ingest import ingest; ingest(force=True)"` en una máquina con internet (y, si Kaggle lo exige, con credenciales en `~/.kaggle/kaggle.json`). Si falla, el pipeline continúa con el respaldo local y lo avisa en el registro.

---

## 3. Fase 3 — Partición, prevención de *data snooping* y EDA

### 3.1 Partición estricta antes de cualquier análisis

`src/data_prep.py` → `master_split_indices()`:

- **70 % entrenamiento / 15 % validación / 15 % prueba** (8.400 / 1.800 / 1.800 filas), `random_state=42`.
- **Muestreo estratificado** por `dropout × (final_gpa bajo/alto la mediana)`. Se estratifica por la clase porque está desbalanceada (22 %) y por el objetivo continuo para que su distribución sea similar en los tres conjuntos. Resultado: tasa de deserción 0,22 en los tres y `final_gpa` medio 2,58 / 2,59 / 2,60. (Se usaron dos bandas y no cuatro porque casi todos los desertores tienen nota final baja y con cuartiles aparecen estratos de 2 filas.)
- **Una única partición compartida** por las tres tareas (binaria, multiclase, regresión). Esto es deliberado: con particiones independientes por tarea, filas del test de una tarea caían en el entrenamiento de otra y el EDA podía «ver» datos de evaluación.
- El enunciado sugiere ≈20 % de prueba; aquí se usa 15 % de prueba **y** 15 % de validación. La protección es equivalente: el test queda aislado desde el inicio y la selección de hiperparámetros se hace con validación cruzada **dentro del entrenamiento**; el test solo se usa para reportar.

**Cómo previene el sesgo de indagación (*data snooping bias*):** si el analista explora todo el dataset, las decisiones de diseño (qué variables transformar, qué atributos crear, qué umbrales usar) quedan condicionadas por el test y la métrica final se vuelve optimista. Al aislar el test antes del EDA, ninguna decisión de este informe depende de esas 1.800 filas.

### 3.2 EDA exclusivamente sobre entrenamiento

Código: `src/eda.py` (usa solo `split_index['train']`, n = 8.400). Cifras reproducibles en `outputs/eda_hallazgos.md` y `outputs/tables/eda_*.csv`.

| Figura | Contenido |
|---|---|
| ![EDA 1](outputs/figures/eda_01_distribuciones.png) | **EDA 1.** Histogramas de 14 variables continuas + `final_gpa`, con media, mediana y asimetría (rojo = cola pesada). |
| ![EDA 2](outputs/figures/eda_02_outliers.png) | **EDA 2.** Diagramas de caja estandarizados y % de atípicos (regla 1,5 × IQR). |
| ![EDA 3](outputs/figures/eda_03_correlaciones.png) | **EDA 3.** Matriz de correlación de Pearson. |
| ![EDA 4](outputs/figures/eda_04_relaciones_objetivo.png) | **EDA 4.** Dispersiones frente a `final_gpa` y tasa de deserción por deciles. |
| ![EDA 5](outputs/figures/eda_05_categoricas_objetivo.png) | **EDA 5.** Balance de clases y deserción por carrera, género y variables binarias. |
| ![EDA 6](outputs/figures/eda_06_colas_pesadas_log.png) | **EDA 6.** Efecto de log(1+x) sobre las colas pesadas. |

### 3.3 Hallazgos e interpretación

| # | Hallazgo (train) | Interpretación | Decisión de diseño |
|---|---|---|---|
| 1 | **Colas pesadas** (asimetría > 1): `commute_km` 2,97; `ai_tool_hours_week` 2,70; `lms_logins_week` 2,25; `age_at_enrollment` 1,93; `part_time_job_hours` 1,58. | La mayoría de estudiantes vive cerca, trabaja poco y usa poco la plataforma; unos pocos extremos estiran la cola derecha y dominarían el escalado estándar. | `SkewedLogTransformer`. Con log(1+x) la asimetría baja a 0,27; 0,77; 0,36; 1,47 y −0,22. En la edad la mejora es parcial (la variable es discreta y concentrada en 18–20). |
| 2 | **Atípicos** (1,5 × IQR): `commute_km` 7,1 %; `part_time_job_hours` 6,2 %; `ai_tool_hours_week` 6,2 %; `age_at_enrollment` 5,0 %; `lms_logins_week` 4,3 %. Las demás continuas, ≤ 0,5 %. | Los atípicos coinciden con las colas pesadas: son plausibles (alguien que viaja 120 km) y no errores de captura. | **No se eliminan** (se perdería información); se atenúan con log y escalado. |
| 3 | **Valores topados**: 3,3 % de `sem1_gpa` y 3,8 % de `final_gpa` valen exactamente 4,0; 5,0 % de créditos aprobados y 1,7 % de asistencia valen 100; 1,6 % de horas de trabajo valen 40. | Datos censurados en el máximo posible: pico artificial en el extremo. | Se documenta como limitación; los modelos usados lo toleran. |
| 4 | **Correlación con la deserción**: `sem2_gpa` −0,61; `sem1_gpa` −0,58; `study_hours_week` −0,51; `attendance_pct` −0,48; créditos aprobados −0,46; `admission_score` −0,30. | El desempeño académico y los hábitos de estudio son las señales dominantes. Además `sem1_gpa`, `sem2_gpa` y `final_gpa` se correlacionan entre sí 0,92–0,93. | Base de los atributos propios; la multicolinealidad justifica comparar Ridge, Lasso y ElasticNet. |
| 5 | **Efecto dosis-respuesta**: deserta **75,0 %** el decil que menos estudia (1–3,6 h/semana) frente a **0,6 %** del que más estudia (17,9–31,7 h); **69,7 %** en el decil de menor asistencia (45,5–68,4 %) frente a **0,8 %** en el de mayor; **16,0 %** con 0–1 h de trabajo frente a **44,0 %** con 21–40 h; por estrés: **11,8 %** (≤ 3) → **43,1 %** (> 8). | Las relaciones son monótonas y fuertes; el riesgo depende de la **combinación** esfuerzo / carga / estrés. | Atributos `work_study_ratio`, `study_per_stress`, `engagement_score`. |
| 6 | **Variables sociodemográficas débiles**: por carrera de 19,7 % a 23,0 %; por género 21,3–22,3 %. Variables binarias: beca 25,0 % (sin) vs 13,1 % (con); deuda de matrícula 20,3 % vs 31,8 %; primera generación 20,4 % vs 25,8 %; internacional 21,7 % vs 24,1 %. | Carrera y género casi no discriminan; beca y deuda sí, de forma moderada. | No se crean atributos sobre carrera/género; se mantienen en el modelo (Lasso se encarga de la selección). |
| 7 | **Desbalance** 78 % / 22 % (6.552 vs 1.848 en train). | Accuracy engañosa. | F1/recall/AUC como métricas; se evalúa aumento de datos (§6.3). |
| 8 | **Sin valores nulos** en el entrenamiento. | El dataset ya viene completo. | El imputador se mantiene como salvaguarda y se prueba con nulos inyectados (§4.1). |

---

## 4. Fase 4 — Limpieza y análisis de características

### 4.1 Valores faltantes

- **Numéricas:** `SimpleImputer(strategy="median")`. La mediana es robusta a las colas pesadas del hallazgo 1 (la media quedaría sesgada hacia los extremos).
- **Categóricas:** `SimpleImputer(strategy="most_frequent")` (moda), la única opción coherente con una variable sin orden.
- Se ajusta **solo con entrenamiento**; los valores aprendidos se reutilizan en validación, prueba y producción.
- Como el dataset no tiene nulos, el mecanismo se verificó con **datos sintéticos con 10 % de nulos** (`tests/test_pipelines.py::test_preprocessor_output_is_finite_even_with_missing_values`): la salida es finita y de dimensión estable.

### 4.2 Transformadores personalizados (`src/transformers.py`)

Cada clase hereda de `TransformerMixin` y `BaseEstimator` (*duck typing* de Scikit-Learn): implementa `fit`, `transform` (y `fit_transform` vía el mixin) y `get_feature_names_out`; es clonable y compatible con `Pipeline`, `ColumnTransformer` y `GridSearchCV`. En `fit` se decide qué atributos se pueden calcular según las columnas presentes (en un escenario de alerta temprana sin `sem2_gpa`, simplemente no se genera la tendencia).

| Transformador | Atributo | Fórmula | Justificación de negocio y matemática |
|---|---|---|---|
| `AcademicTrajectoryFeatures` | `gpa_momentum` | `sem2_gpa − sem1_gpa` | Derivada discreta del rendimiento. Un 2,8 que viene de 3,4 está en más riesgo que un 2,8 que viene de 2,2; la nota puntual no distingue ambos casos. |
| | `gpa_vs_entry` | `sem1_gpa − high_school_gpa` | Brecha de adaptación: rendimiento universitario frente al nivel de ingreso (choque de transición). |
| | `credit_weighted_gpa` | `sem1_gpa × créditos_aprobados/100` | Combina calidad y cantidad: nota alta con pocos créditos aprobados revela carga parcial. Es una **interacción multiplicativa**. |
| `EffortAndLoadFeatures` | `work_study_ratio` | `part_time_job_hours / (study_hours_week + 1)` | Presión relativa trabajo/estudio. El «+1» evita dividir por cero y acota la razón cuando el estudio es casi nulo. |
| | `study_per_stress` | `study_hours_week / max(stress_index, 1)` | Horas de estudio «rentables» por unidad de estrés (el índice va de 1 a 10; el `clip` protege de valores fuera de rango). |
| | `engagement_score` | `(attendance_pct/100) × study_hours_week` | Compromiso efectivo: estudiar sin asistir, o asistir sin estudiar, pesa menos que ambas (interacción). |
| `SkewedLogTransformer` | log(1+x) en columnas de cola pesada | `log(1+x)` si \|asimetría\| > 1, ≥ 3 valores distintos y sin negativos | Las columnas se **aprenden en `fit`** (solo train). Así el mismo transformador cubre variables originales y razones nuevas (que resultan muy asimétricas) sin intervención manual. En entrenamiento selecciona 7 columnas: las 5 del hallazgo 1 más `work_study_ratio` y `study_per_stress`. |

Observación matemática: `gpa_momentum` y `gpa_vs_entry` son **combinaciones lineales exactas** de variables originales, así que no añaden información a un modelo lineal sin regularizar. Los atributos que sí aportan información nueva son los **no lineales** (`credit_weighted_gpa`, razones y productos).

### 4.3 ¿Aportan valor predictivo? Ablación (validación cruzada de 5 folds, solo train)

Código: `src/feature_ablation.py`. Cada *fold* reajusta imputador, transformadores y escalador (el preprocesador viaja dentro del `Pipeline`). Detalle en `outputs/tables/feature_ablation_cv_train.csv`.

![Ablación](outputs/figures/feature_ablation.png)

| Tarea · modelo | Métrica | Sin atributos propios | Con los tres |
|---|---|---|---|
| Clasificación · Regresión logística | ROC-AUC | 0,9586 ± 0,0046 | 0,9578 ± 0,0049 |
| Clasificación · Gradient Boosting (hist.) | ROC-AUC | 0,9521 ± 0,0052 | 0,9514 ± 0,0042 |
| Regresión · Ridge | RMSE / MAE | 0,3252 / 0,2597 | **0,3189 / 0,2524** |
| Regresión · Gradient Boosting (hist.) | RMSE / MAE | 0,3216 / 0,2547 | 0,3215 / 0,2544 |

**Lectura honesta:**

- En **clasificación** las diferencias (≤ 0,001 de AUC, con desviación de 0,005 entre folds) son ruido: los atributos propios no mejoran el modelo. El log incluso baja ligeramente el F1 de la regresión logística (0,7973 → 0,7897).
- En **regresión lineal** (Ridge) hay una mejora pequeña pero consistente: −1,9 % de RMSE y −2,8 % de MAE, del orden de una desviación estándar entre folds. Es plausible que provenga de los términos no lineales (razones e interacciones), que un modelo lineal no puede construir por sí solo; no se aisló el aporte de cada atributo.
- Con **árboles** no hay mejora, lo esperable: ya modelan interacciones y son invariantes a transformaciones monótonas como el log.
- En la importancia de variables del Random Forest, `credit_weighted_gpa` (0,080), `engagement_score` (0,070) y `study_per_stress` (0,069) quedan entre las siete primeras. La importancia mide cuánto usa el árbol una variable, no cuánto mejora la métrica; como estos atributos se derivan de otros, reparten importancia con sus originales. La prueba de utilidad es la ablación.
- Conclusión: se mantienen en el pipeline porque no perjudican, ayudan a la regresión lineal y son interpretables para el negocio, pero **no deben presentarse como la causa del buen desempeño**, que viene de la señal ya presente en `sem1_gpa`, `sem2_gpa`, estudio y asistencia.

---

## 5. Fase 5 — Pipeline modular y `ColumnTransformer`

Archivo: `src/pipelines.py`.

```
 X (DataFrame)
   │
   ├── columnas numéricas ──► Pipeline numérico
   │                           1. SimpleImputer(mediana)           ← nulos
   │                           2. AcademicTrajectoryFeatures       ← atributos propios
   │                           3. EffortAndLoadFeatures            ← atributos propios
   │                           4. SkewedLogTransformer             ← colas pesadas
   │                           5. StandardScaler                   ← según el algoritmo
   │
   ├── columnas categóricas ─► Pipeline categórico
   │                           1. SimpleImputer(más frecuente)
   │                           2. OneHotEncoder(handle_unknown="ignore")
   │
   └──► ColumnTransformer concatena ambas rutas ──► matriz de diseño (35 columnas)
```

- **Pipeline numérico:** imputación → atributos personalizados → log → estandarización. El escalado se activa para modelos sensibles a escala (regresión, SVM, SGD) y se omite en árboles. Con la estandarización, cada atributo tiene media 0 y desviación 1 en entrenamiento; es la opción adecuada porque tras el log las distribuciones quedan aproximadamente simétricas (la normalización min-max sería sensible a los topes y a los atípicos).
- **Pipeline categórico:** moda + *One-Hot Encoding* con `handle_unknown="ignore"` (una carrera nueva en producción no rompe el sistema).
- **`ColumnTransformer`:** unifica ambas rutas; las columnas se derivan del esquema de `X`; `remainder="drop"`.

**Prevención de fuga de datos (*data leakage*):**

1. La partición ocurre **antes** de cualquier ajuste.
2. Imputador, transformadores, escalador y codificador se ajustan **solo con entrenamiento**.
3. Cada `GridSearchCV` (SVM y árboles) usa el preprocesador **dentro del `Pipeline`**, así que se reajusta en cada *fold*. Se corrigió una versión previa que lo ajustaba con todo el entrenamiento antes de la validación cruzada.
4. `SkewedLogTransformer` aprende sus columnas en `fit`.
5. Se identificó y eliminó la fuga entre tareas: una única partición para todas.
6. Prueba automática: `test_no_leakage_statistics_come_from_train_only` verifica que un test desplazado **no** se re-centra con sus propias estadísticas.

---

## 6. Modelos entrenados y resultados

Todos los resultados provienen de `python main.py`; las tablas completas están en `outputs/tables/`. Las métricas son del **conjunto de prueba** (1.800 estudiantes) salvo indicación.

### 6.1 Regresión de `final_gpa` (módulo 1)

Se excluye `sem2_gpa` para simular una alerta temprana. Selección de hiperparámetros por `GridSearchCV` (cv = 5).

| Modelo | RMSE train | RMSE val | RMSE test | MAE test |
|---|---|---|---|---|
| Lasso (α = 0,0001) | 0,318 | 0,328 | **0,307** | **0,242** |
| Ridge (α = 1) | 0,318 | 0,328 | 0,307 | 0,242 |
| Regresión lineal (ecuación normal) | 0,318 | 0,328 | 0,307 | 0,242 |
| SGDRegressor | 0,324 | 0,331 | 0,313 | 0,249 |

Los cuatro modelos lineales rinden casi igual y la brecha train–test es de 0,011 (< 0,05): sin sobreajuste. El RMSE de test es menor que el de validación (0,307 frente a 0,328), señal de que este test resultó algo más fácil que la validación, no de un mejor modelo. Lasso lleva a cero cuatro coeficientes (`gender_Female`, `high_school_gpa`, `program_Computer Science`, `program_Law`); `high_school_gpa` cae por redundancia con `gpa_vs_entry` y `sem1_gpa`.

![Fig. 1](outputs/figures/fig1_modulo1_regresion_lasso.png)

### 6.2 Clasificación binaria de deserción (módulos 3, 4 y 5)

| Modelo | Accuracy | Recall (desertor) | F1 (desertor) | ROC-AUC | F1 train |
|---|---|---|---|---|---|
| **Regresión logística** | **0,918** | **0,773** | **0,806** | **0,960** | 0,796 |
| Regresión logística con gradiente explícito (NumPy) | 0,918 | 0,773 | 0,806 | 0,960 | 0,795 |
| SVM lineal | 0,916 | 0,770 | 0,802 | 0,960 | 0,796 |
| SVM RBF (C = 1, γ = 0,01, GridSearch) | 0,918 | 0,753 | 0,801 | 0,957 | 0,804 |
| Gradient Boosting | 0,914 | 0,750 | 0,794 | 0,956 | 0,855 |
| Random Forest | 0,908 | 0,717 | 0,774 | 0,950 | 1,000 |
| Bagging (300 árboles) | 0,911 | 0,732 | 0,783 | 0,946 | 1,000 |
| Pasting manual (500 árboles, voto duro) | 0,909 | 0,732 | 0,781 | 0,945 | 1,000 |
| CART pre-podado (profundidad 7) | 0,889 | 0,687 | 0,732 | 0,912 | 0,784 |
| CART sin poda | 0,868 | 0,699 | 0,699 | 0,807 | 1,000 |
| SVM RBF sobreajustado a propósito (γ = 3, C = 100) | 0,780 | 0,000 | 0,000 | 0,190 | 1,000 |

Interpretación:

- **Un modelo lineal basta.** La regresión logística y el SVM lineal igualan o superan a modelos mucho más complejos; el SVM RBF no mejora al lineal. Esto sugiere que la frontera entre desertores y no desertores es **casi lineal** en este dataset, algo propio de datos sintéticos generados con relaciones logísticas.
- **Sobreajuste visible y medido.** El árbol sin poda memoriza el entrenamiento (F1 = 1,000) y cae a 0,699 en test; la poda reduce la brecha de 0,301 a 0,052. Random Forest, Bagging y Pasting también llegan a 1,000 en train (brecha ≈ 0,22) pero generalizan bien gracias al promedio de árboles. El SVM sobreajustado usa los 8.400 puntos como vectores de soporte (100 %) y en test predice «nadie deserta»: accuracy 0,780, justo la tasa base.
- **Vectores de soporte:** SVM lineal 1.796 (21,4 %), SVM RBF 1.926 (22,9 %), SVM sobreajustado 8.400 (100 %). Los dos SVM razonables usan entre 21 % y 23 % de los puntos como soporte; el sobreajustado, todos.
- Los modelos sencillos tienen la menor brecha train–test (F1: 0,003 a 0,011); los de árboles, la mayor.

![Fig. 4](outputs/figures/fig4_modulo4_svm_campanas_y_soportes.png)
![Fig. 8](outputs/figures/fig8_modulo4_matrices_confusion_svm.png)
![Fig. 5](outputs/figures/fig5_modulo5_arboles_y_ensambles.png)
![Fig. 6](outputs/figures/fig6_modulo6_auditoria_global.png)

**Regresión logística con gradiente explícito (`src/logreg_gradient.py`).** Además de `LogisticRegression` de scikit-learn, se programó el entrenamiento a mano en NumPy: descenso de gradiente por lotes sobre la entropía cruzada con penalización L2 (mismo `C = 1` que scikit-learn), con gradiente `Xᵀ(p − y)/n + w/(C·n)`. Los atributos casi colineales (por ejemplo `gpa_momentum = sem2_gpa − sem1_gpa`) vuelven el problema muy mal condicionado, y el descenso simple avanza muy lento por las direcciones planas; por eso se usa el **momento de Nesterov** (sigue siendo descenso de gradiente) con paso 1/L. Converge en 1.986 iteraciones. Resultados en prueba: accuracy 0,918, recall 0,773, F1 0,806 y ROC-AUC 0,960; la matriz de confusión (Fig. 7B) es TN = 1.347, FP = 57, FN = 90, TP = 306.

| Comparación con scikit-learn | Pérdida final | Máx. dif. de coeficientes | Máx. dif. de probabilidad (prueba) |
|---|---|---|---|
| Gradiente NumPy | 0,204138 | — | — |
| scikit-learn con tolerancia estricta (1e-10) | 0,204138 | 0,000085 | 0,000011 |
| scikit-learn con configuración por defecto | 0,204168 | 0,283 | 0,0136 |

El gradiente a mano alcanza el mismo mínimo que scikit-learn con tolerancia estricta. La configuración por defecto se detiene un poco antes (pérdida 3·10⁻⁵ mayor) y por eso sus coeficientes difieren en las direcciones colineales; aun así las predicciones coinciden en el 100 % de los estudiantes de prueba y la accuracy es idéntica. La curva de pérdida (Fig. 7A) **no es monótona**: es normal con momento, que sobrepasa el mínimo y oscila antes de asentarse. La frontera de decisión (Fig. 7C) se proyecta con PCA a 2D y es solo una aproximación (§8, punto 8).

![Fig. 7](outputs/figures/fig7_modulo3_logistica_gradiente.png)

**Variables más influyentes (Gradient Boosting):** `sem2_gpa` concentra 57 % de la importancia, seguida de `attendance_pct` (9,5 %), `sem1_gpa` (8,9 %), `study_per_stress` (6,4 %) y `work_study_ratio` (6,0 %). Random Forest reparte más: `sem2_gpa` 16,1 %, `sem1_gpa` 11,2 %.

### 6.3 Aumento de datos (módulo 2, solo sobre entrenamiento)

Se llevó la clase minoritaria de 1.848 a 3.603 (razón 0,55) con jittering gaussiano y SMOTE manual. Con regresión logística:

| Variante | Precisión | Recall | F1 | ROC-AUC |
|---|---|---|---|---|
| Original | 0,843 | 0,773 | **0,806** | 0,960 |
| SMOTE | 0,762 | **0,833** | 0,796 | 0,959 |
| Jittering | 0,752 | 0,828 | 0,788 | 0,959 |

![Fig. 2](outputs/figures/fig2_modulo2_aumento_datos.png)

El aumento **no mejora** el modelo: cambia el equilibrio: sube el recall (+6 puntos) a costa de la precisión (−8 puntos) y el F1 y el AUC no mejoran. Es una decisión de negocio: si perder un desertor cuesta mucho más que una tutoría innecesaria (§1.2), SMOTE o bajar el umbral de decisión es defendible.

### 6.4 Clasificación en tres clases (módulo 3)

Etiqueta adaptada al dataset local (que no trae `Target` oficial): *Dropout* si `dropout = 1`; *Enrolled* si no deserta y `final_gpa < 3,0`; *Graduate* si no deserta y `final_gpa ≥ 3,0`.

| Modelo | Accuracy | F1 macro |
|---|---|---|
| Softmax scikit-learn (multinomial) | 0,842 | 0,838 |
| **Softmax en NumPy (gradiente por lotes + *early stopping*)** | 0,840 | 0,836 |
| SGD Uno-contra-Uno | 0,831 | 0,828 |
| SGD Uno-contra-Resto | 0,825 | 0,818 |

La implementación manual del gradiente iguala a la de la librería (diferencia de 0,002), lo que valida la derivación (softmax + entropía cruzada).

![Fig. 3](outputs/figures/fig3_modulo3_multiclase_softmax.png)

---

## 7. Decisiones de diseño — resumen

| Decisión | Alternativa descartada | Motivo |
|---|---|---|
| Partición maestra única estratificada | Una partición por tarea | Evita solapes train/test entre tareas y snooping en el EDA. |
| Mediana / moda en la imputación | Media | Robustez ante colas pesadas. |
| Log aprendido en `fit` | Lista fija de columnas | Se adapta a atributos nuevos y no depende de decisiones manuales. |
| No eliminar atípicos | Recorte o eliminación | Son plausibles; eliminarlos pierde información. |
| Preprocesador dentro del `Pipeline` en CV | Preprocesar todo el train antes | Evita fuga entre *folds*. |
| Reportar F1/recall/AUC | Solo *accuracy* | 78 % de tasa base. |
| Mantener atributos propios aunque no mejoren la clasificación | Quitarlos | Cumplen el diseño modular, ayudan a la regresión lineal y son interpretables. |

---

## 8. Limitaciones y amenazas a la validez

1. **Dataset sintético.** Fue generado con relaciones programáticas y ruido; es más limpio y casi lineal. Los resultados validan la metodología, **no** el desempeño con estudiantes reales ni justifican decisiones sobre personas.
2. **Momento de la predicción.** Para la clasificación se usa `sem2_gpa`, la variable más influyente; por lo tanto el modelo detecta el riesgo **al cierre del segundo semestre**, no «temprano». Una alerta temprana real debería excluirla (la regresión ya lo hace) y se espera una caída del desempeño. No se midió en este trabajo.
3. **Etiqueta multiclase derivada de `final_gpa`.** Las entradas `sem1_gpa` y `sem2_gpa` se correlacionan 0,92–0,93 con `final_gpa`, por lo que el 84 % de acierto de la §6.4 es optimista.
4. **Umbral de decisión.** Se usó 0,5 por defecto; el umbral óptimo depende de los costos reales (§1.2) y no se calibró.
5. **Equidad.** No se auditaron errores por género, primera generación o condición de internacional.
6. **Datos censurados** en los máximos (§3.3, hallazgo 3).
7. **Un solo test.** Con 1.800 filas, diferencias de ~0,01 en las métricas entre modelos no son concluyentes (la desviación entre *folds* de AUC es 0,005).
8. **Fronteras de decisión 2D.** Las figuras proyectan 35 dimensiones con PCA; la frontera mostrada es una aproximación.

---

## 9. Escenarios alternativos de aplicación

El mismo pipeline (ingesta → partición → EDA → transformadores → `ColumnTransformer` → modelos) se reutiliza cambiando el dataset, los atributos derivados y la métrica prioritaria:

| Escenario | Tarea | Variable objetivo | Atributos derivados análogos | Métrica prioritaria |
|---|---|---|---|---|
| **Fuga de clientes en telecomunicaciones** | Clasificación | ¿cancelará el plan? | Tendencia de consumo (mes actual − anterior), llamadas a soporte por mes, razón cargo/uso | Recall de quienes se van |
| **Rotación de empleados (RR. HH.)** | Clasificación | ¿renunciará en 12 meses? | Horas extra / horas contratadas, tendencia del desempeño, antigüedad × salario relativo | F1, AUC |
| **Abandono de cursos en línea (MOOC/e-learning)** | Clasificación | ¿abandonará el curso? | Tendencia de accesos semanales, tiempo por actividad, razón tareas entregadas/asignadas | Recall con alerta semanal |
| **Mora o impago de crédito (banca)** | Clasificación | ¿caerá en mora? | Razón deuda/ingreso, tendencia del saldo, utilización de línea | Precisión y recall con costo asimétrico |
| **Readmisión hospitalaria** | Clasificación | ¿reingresará en 30 días? | Número de ingresos previos, razón medicamentos/diagnósticos, estancia × edad | Recall (error costoso) |
| **Estimación de ventas por tienda (retail)** | Regresión | Ventas del próximo mes | Tendencia mensual, razón tráfico/conversión, ventas por m² | RMSE y MAE |

---

## 10. Reproducibilidad

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .\.venv\Scripts\Activate.ps1
pip install -r requirements-dev.txt
python -c "from src.ingest import ingest; print(ingest())"   # ingesta (descarga, caché o respaldo)
python main.py                  # todo: ingesta → EDA → ablación → módulos 1–6
python main.py --eda-only       # solo ingesta, partición y EDA
python main.py --skip-ablation  # omite la ablación de atributos
python -m pytest                # 27 pruebas
```

- Semilla global `RANDOM_STATE = 42` (`src/config.py`).
- Ejecución completa: del orden de **4 a 6 minutos** en un equipo de 2 núcleos.
- Verificado con Python 3.10, pandas 2.3, numpy 2.2 y scikit-learn 1.7. `[Verificar antes de entregar: confirmar que corre con la versión de Python de su equipo]`

## 11. Mapa de cumplimiento de la Actividad Práctica #1

| Requisito | Dónde está |
|---|---|
| Fase 1: problema, alineación estratégica, formulación supervisada, *batch* vs *online* | §1 de este informe |
| Fase 2: función de ingesta automatizada | `src/ingest.py` (§2) |
| Fase 3.1: partición estricta y justificación del *data snooping* | `src/data_prep.py::master_split_indices` (§3.1) |
| Fase 3.2: EDA solo sobre entrenamiento | `src/eda.py`, `outputs/figures/eda_*.png` (§3.2–3.3) |
| Fase 4.1: imputación de nulos | `src/pipelines.py` (§4.1) |
| Fase 4.2: transformadores personalizados con `fit`/`transform` | `src/transformers.py` (§4.2) |
| Fase 5.1: pipeline numérico (imputación + atributos propios + escalado) | `src/pipelines.py::build_numeric_pipeline` (§5) |
| Fase 5.2: pipeline categórico y `ColumnTransformer` | `src/pipelines.py::build_preprocessor` (§5) |
| Entregable 1: documento técnico (métricas RMSE/MAE, EDA, negocio) | este archivo |
| Entregable 2: código fuente modular | `src/`, `main.py`, `tests/` |

## 12. Mapa de cumplimiento del Proyecto RDA-2/RDA-3 (parte grupal)

| Requisito del enunciado | Dónde está |
|---|---|
| Definición del dataset (se pueden añadir atributos) | §4.2: seis atributos propios en `src/transformers.py` |
| Preprocesamiento por modelo | `src/pipelines.py` (§5); escalado solo en modelos sensibles a escala |
| Regresión logística optimizando pesos mediante gradiente | `src/logreg_gradient.py` (§6.2); además el softmax en NumPy (§6.4) y `SGDClassifier(loss="log_loss")` |
| Clasificador SVM con kernel lineal o RBF | `src/module4_svm.py` (§6.2): lineal, RBF óptimo y RBF sobreajustado |
| Si el modelo es numérico: regresión lineal con gradiente y SVR/SGD | `src/module1_regression.py` (§6.1): ecuación normal, `SGDRegressor`, Ridge, Lasso y ElasticNet |
| Matriz de confusión y accuracy | Fig. 7B (logística con gradiente), Fig. 8 (SVM) y Fig. 3 (tres clases); `outputs/tables/module6_global_binary_test.csv` |
| Visualización de la frontera de decisión | Fig. 7C (logística), Fig. 4 (SVM) y Fig. 5 (árboles); proyección PCA 2D |
| Validación cruzada para optimizar parámetros | `GridSearchCV` con `cv = 5` en SVM y árboles, con el preprocesador dentro del `Pipeline`; ablación de atributos con 5 folds (§4.3) |

> El enunciado indica que la parte de mini-proyectos es **individual**; no forma parte de este documento.

## Referencias

- Géron, A. *Hands-On Machine Learning with Scikit-Learn, Keras & TensorFlow*, 3.ª ed., O'Reilly, 2022 (flujo de proyecto de ML, transformadores personalizados, `ColumnTransformer`).
- Documentación de scikit-learn: *Pipeline and composite estimators*; *Developing scikit-learn estimators*.
- Dataset: *Student Dropout & Academic Success (12k)*, Kaggle, CC0.
