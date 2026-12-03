"""Fase 4.2 - Transformadores personalizados (duck typing de Scikit-Learn).

Cada clase implementa ``fit``, ``transform`` y ``fit_transform`` (este ultimo lo aporta
``TransformerMixin``) mas ``get_feature_names_out``, de modo que encajan en un ``Pipeline``
y en un ``ColumnTransformer`` como cualquier transformador nativo.

Los atributos nuevos nacen de los hallazgos del EDA sobre el conjunto de entrenamiento
(ver ``src/eda.py`` y ``outputs/eda_hallazgos.md``) y de la logica de negocio de una
oficina de retencion estudiantil:

* ``AcademicTrajectoryFeatures``  -> la *tendencia* academica importa mas que la nota puntual.
* ``EffortAndLoadFeatures``       -> la desercion depende del equilibrio esfuerzo / carga / estres.
* ``SkewedLogTransformer``        -> el EDA muestra colas pesadas (asimetria > 1) que se
                                     corrigen con log(1+x); las columnas se *aprenden* en ``fit``.

Contrato: todos reciben un ``DataFrame`` (nombres de columna) y devuelven un ``DataFrame``.
Todo estado aprendido (columnas asimetricas, columnas disponibles) se calcula SOLO en ``fit``,
es decir, unicamente con datos de entrenamiento -> sin fuga de datos.
"""
from __future__ import annotations

from typing import Callable, Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_is_fitted


def _require_frame(X, who: str) -> pd.DataFrame:
    if not isinstance(X, pd.DataFrame):
        raise TypeError(
            f"{who} requiere un DataFrame de pandas con nombres de columna. Dentro de un Pipeline "
            "use SimpleImputer(...).set_output(transform='pandas') como paso previo."
        )
    return X


class _FeatureAdder(TransformerMixin, BaseEstimator):
    """Base: anade columnas derivadas definidas en ``_RULES``.

    ``_RULES`` mapea ``nombre -> (columnas_requeridas, funcion)``. En ``fit`` se decide que
    atributos se pueden calcular segun las columnas presentes (p. ej. en el escenario de
    alerta temprana ``sem2_gpa`` no existe y simplemente no se genera la tendencia).
    """

    _RULES: Dict[str, Tuple[Tuple[str, ...], Callable[[pd.DataFrame], pd.Series]]] = {}

    def fit(self, X, y=None):
        X = _require_frame(X, type(self).__name__)
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        self.n_features_in_ = X.shape[1]
        cols = set(X.columns)
        self.features_: List[str] = [n for n, (req, _) in self._RULES.items() if set(req) <= cols]
        return self

    def transform(self, X):
        check_is_fitted(self, "features_")
        X = _require_frame(X, type(self).__name__).copy()
        for name in self.features_:
            X[name] = self._RULES[name][1](X)
        return X

    def get_feature_names_out(self, input_features=None):
        check_is_fitted(self, "features_")
        return np.asarray(list(self.feature_names_in_) + list(self.features_), dtype=object)


class AcademicTrajectoryFeatures(_FeatureAdder):
    """Trayectoria academica del estudiante.

    * ``gpa_momentum``   = sem2_gpa - sem1_gpa
        Derivada discreta del rendimiento: >0 mejora, <0 empeora. Un estudiante con 2.8 que
        viene de 3.4 esta en mas riesgo que otro con 2.8 que viene de 2.2; la nota puntual
        no distingue ambos casos. (Requiere sem1 y sem2.)
    * ``gpa_vs_entry``   = sem1_gpa - high_school_gpa
        Brecha de adaptacion: rendimiento universitario frente al nivel de ingreso. Negativa
        = el estudiante rinde por debajo de su historial previo (choque de transicion).
    * ``credit_weighted_gpa`` = sem1_gpa * sem1_credits_passed_pct / 100
        Combina calidad (nota) y cantidad (creditos aprobados): una nota alta con pocos
        creditos aprobados revela una carga parcial, no un rendimiento solido.
    """

    _RULES = {
        "gpa_momentum": (("sem2_gpa", "sem1_gpa"), lambda d: d["sem2_gpa"] - d["sem1_gpa"]),
        "gpa_vs_entry": (("sem1_gpa", "high_school_gpa"), lambda d: d["sem1_gpa"] - d["high_school_gpa"]),
        "credit_weighted_gpa": (("sem1_gpa", "sem1_credits_passed_pct"),
                                lambda d: d["sem1_gpa"] * d["sem1_credits_passed_pct"] / 100.0),
    }


class EffortAndLoadFeatures(_FeatureAdder):
    """Equilibrio entre esfuerzo, carga externa y estres.

    * ``work_study_ratio`` = part_time_job_hours / (study_hours_week + 1)
        Horas de trabajo por hora de estudio. El "+1" evita dividir entre 0 y acota la razon
        cuando el estudio es casi nulo. Es una razon (como habitaciones/hogar en Geron): la
        presion relativa explica mejor que cada variable por separado.
    * ``study_per_stress`` = study_hours_week / max(stress_index, 1)
        Estudio "rentable": horas dedicadas por unidad de estres (el indice va de 1 a 10;
        el ``clip`` protege ante datos fuera de rango).
    * ``engagement_score`` = (attendance_pct / 100) * study_hours_week
        Compromiso efectivo: estudiar mucho sin asistir, o asistir sin estudiar, pesa menos
        que hacer ambas cosas (interaccion multiplicativa).
    """

    _RULES = {
        "work_study_ratio": (("part_time_job_hours", "study_hours_week"),
                             lambda d: d["part_time_job_hours"] / (d["study_hours_week"] + 1.0)),
        "study_per_stress": (("study_hours_week", "stress_index"),
                             lambda d: d["study_hours_week"] / d["stress_index"].clip(lower=1.0)),
        "engagement_score": (("attendance_pct", "study_hours_week"),
                             lambda d: d["attendance_pct"] / 100.0 * d["study_hours_week"]),
    }


class SkewedLogTransformer(TransformerMixin, BaseEstimator):
    """Aplica ``log(1 + x)`` a las columnas continuas de cola pesada.

    En ``fit`` (solo train) selecciona las columnas que cumplen:
        * no son binarias / casi constantes (``n_unique >= min_unique``),
        * no tienen valores negativos (el logaritmo exige x > -1),
        * asimetria de Fisher |skew| > ``threshold``.
    En ``transform`` aplica log1p solo a esas columnas. Al aprender la seleccion en ``fit``
    el mismo transformador sirve para atributos originales y para razones nuevas (que suelen
    ser muy asimetricas) sin tocar el resto del codigo.
    """

    def __init__(self, threshold: float = 1.0, min_unique: int = 3):
        self.threshold = threshold
        self.min_unique = min_unique

    def fit(self, X, y=None):
        X = _require_frame(X, "SkewedLogTransformer")
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        self.n_features_in_ = X.shape[1]
        skew = X.skew(numeric_only=True)
        chosen = []
        for col, s in skew.items():
            s_col = X[col]
            if s_col.nunique() < self.min_unique or s_col.min() < 0:
                continue
            if abs(s) > self.threshold:
                chosen.append(col)
        self.skewed_cols_: List[str] = chosen
        self.skew_before_ = {c: float(skew[c]) for c in chosen}
        return self

    def transform(self, X):
        check_is_fitted(self, "skewed_cols_")
        X = _require_frame(X, "SkewedLogTransformer").copy()
        for col in self.skewed_cols_:
            # valores < 0 no vistos en fit se recortan a 0 para evitar NaN
            X[col] = np.log1p(X[col].clip(lower=0.0))
        return X

    def get_feature_names_out(self, input_features=None):
        check_is_fitted(self, "skewed_cols_")
        return np.asarray(self.feature_names_in_, dtype=object)
