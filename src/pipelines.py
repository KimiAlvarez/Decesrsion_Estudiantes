"""Fase 5 - Pipelines modulares y ColumnTransformer.

    X (DataFrame)
      |
      +-- columnas numericas ---> Pipeline numerico
      |                             1. SimpleImputer(mediana)         (nulos)
      |                             2. AcademicTrajectoryFeatures     (atributos propios)
      |                             3. EffortAndLoadFeatures          (atributos propios)
      |                             4. SkewedLogTransformer           (colas pesadas)
      |                             5. StandardScaler                 (si el algoritmo lo requiere)
      |
      +-- columnas categoricas --> Pipeline categorico
      |                             1. SimpleImputer(mas frecuente)
      |                             2. OneHotEncoder(handle_unknown='ignore')
      |
      +--> ColumnTransformer concatena ambas rutas

Todo se ajusta con ``fit`` solo sobre entrenamiento; ``transform`` reutiliza lo aprendido
en val/test (sin fuga de datos). Para que la validacion cruzada tampoco filtre informacion,
el preprocesador debe viajar DENTRO de un ``Pipeline`` junto al modelo (ver ``with_model``).
"""
from __future__ import annotations

from typing import Iterable, Tuple, Union

import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .transformers import AcademicTrajectoryFeatures, EffortAndLoadFeatures, SkewedLogTransformer

ALL_CUSTOM: Tuple[str, ...] = ("academic", "effort", "log")
CustomSpec = Union[bool, Iterable[str]]


def _resolve_custom(use_custom: CustomSpec) -> Tuple[str, ...]:
    if use_custom is True:
        return ALL_CUSTOM
    if use_custom is False or use_custom is None:
        return ()
    groups = tuple(use_custom)
    unknown = set(groups) - set(ALL_CUSTOM)
    if unknown:
        raise ValueError(f"Grupos desconocidos: {sorted(unknown)}. Validos: {ALL_CUSTOM}")
    return groups


def build_numeric_pipeline(scale: bool = True, use_custom: CustomSpec = True) -> Pipeline:
    groups = _resolve_custom(use_custom)
    steps = [("imputer", SimpleImputer(strategy="median").set_output(transform="pandas"))]
    if "academic" in groups:
        steps.append(("academic", AcademicTrajectoryFeatures()))
    if "effort" in groups:
        steps.append(("effort", EffortAndLoadFeatures()))
    if "log" in groups:
        steps.append(("log", SkewedLogTransformer()))
    if scale:
        steps.append(("scaler", StandardScaler()))
    return Pipeline(steps)


def build_categorical_pipeline() -> Pipeline:
    return Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])


def build_preprocessor(X: pd.DataFrame, scale: bool = True, use_custom: CustomSpec = True) -> ColumnTransformer:
    """ColumnTransformer sin ajustar (las listas de columnas se leen del esquema de ``X``)."""
    cat_cols = X.select_dtypes(include=["object", "category", "bool"]).columns.tolist()
    num_cols = [c for c in X.columns if c not in cat_cols]
    return ColumnTransformer(
        [
            ("num", build_numeric_pipeline(scale=scale, use_custom=use_custom), num_cols),
            ("cat", build_categorical_pipeline(), cat_cols),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def with_model(preprocessor: ColumnTransformer, model: BaseEstimator) -> Pipeline:
    """Pipeline completo preprocesador -> modelo (necesario para CV sin fuga de datos)."""
    return Pipeline([("pre", preprocessor), ("model", model)])
