# Student Dropout - Pipeline de Machine Learning end-to-end

Pipeline modular y reproducible de aprendizaje supervisado para detectar **desercion universitaria**
(clasificacion de `dropout`) y estimar el **promedio final** (regresion de `final_gpa`) a partir de
12.000 estudiantes (dataset sintetico de Kaggle, CC0).

**Documento tecnico completo: [`INFORME_TECNICO.md`](INFORME_TECNICO.md)** (negocio, EDA, atributos, resultados, limitaciones).

## Ejecucion

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .\.venv\Scripts\Activate.ps1
pip install -r requirements-dev.txt
python main.py                     # ingesta -> EDA -> ablacion -> modulos 1-6 (~4-6 min, 2 nucleos)
python main.py --eda-only          # solo ingesta, particion y EDA
python main.py --skip-ablation     # omite la ablacion de atributos
python -m pytest                   # 27 pruebas
```

## Flujo del pipeline

```
ingest() -> particion maestra 70/15/15 -> EDA (solo train) -> Pipeline numerico + categorico
 (descarga/cache/zip)   (estratificada)                       (imputador, transformadores propios,
                                                               log, escalado, one-hot) -> modelos
```

## Estructura

| Ruta | Contenido |
|---|---|
| `main.py` | Orquestador (`--eda-only`, `--skip-ablation`). |
| `src/ingest.py` | **Fase 2**: ingesta automatizada (Kaggle -> cache -> `archive.zip`), validacion y hash SHA-256. |
| `src/data_prep.py` | Carga, objetivos, **particion maestra unica** train/val/test (sin solapes entre tareas). |
| `src/eda.py` | **Fase 3**: EDA solo sobre train -> `outputs/figures/eda_*.png`, `outputs/eda_hallazgos.md`. |
| `src/transformers.py` | **Fase 4.2**: transformadores propios (`BaseEstimator` + `TransformerMixin`). |
| `src/pipelines.py` | **Fase 5**: pipeline numerico, categorico y `ColumnTransformer`. |
| `src/logreg_gradient.py` | Regresion logistica binaria con **descenso de gradiente** a mano (NumPy, momento de Nesterov), usada en el modulo 3. |
| `src/feature_ablation.py` | Valor predictivo de los atributos propios (CV sobre train). |
| `src/module1..6_*.py` | Regresion, aumento de datos, logistica/softmax, SVM, arboles y ensambles, auditoria global. |
| `tests/` | Pruebas de transformadores, pipelines (incluye fuga de datos), ingesta y regresion logistica con gradiente. |
| `data/dataset.csv` | Copia local (cache) del dataset; se regenera con `ingest()`. |
| `archive.zip` | Descarga original de Kaggle, usada como respaldo sin conexion. |
| `outputs/tables`, `outputs/figures` | Metricas (CSV) y graficas generadas por `main.py`. |

## Resultados principales (conjunto de prueba, 1.800 estudiantes)

| Tarea | Mejor modelo | Resultado |
|---|---|---|
| Desercion (binaria) | Regresion logistica | Accuracy 0,918 - Recall 0,773 - F1 0,806 - ROC-AUC 0,960 |
| Promedio final (regresion) | Lasso / Ridge | RMSE 0,307 - MAE 0,242 |
| 3 clases | Softmax | Accuracy 0,842 (la etiqueta se deriva de `final_gpa`: ver limitaciones) |

Un SVM lineal y uno RBF rinden igual que la regresion logistica y los ensambles no la superan; los
atributos propios ayudan un poco a la regresion lineal y no a la clasificacion (ver informe, seccion 4.3).
El dataset es **sintetico**: las cifras no se pueden extrapolar a estudiantes reales.

## Notas

- La descarga real desde Kaggle no se pudo probar en el entorno de desarrollo (sin acceso a kaggle.com);
  si falla, `ingest()` usa `archive.zip` y lo informa. Para forzarla:
  `python -c "from src.ingest import ingest; ingest(force=True)"`. `INGEST_OFFLINE=1` la omite.
- Esquema: el codigo detecta el esquema local (`dropout`, `final_gpa`) o el oficial de Kaggle (`Target`) y
  documenta el mapeo en `outputs/tables/schema_mapping.csv`.
- Archivos que ya no hacen falta se movieron a `_to_delete/` (se puede borrar esa carpeta completa).
