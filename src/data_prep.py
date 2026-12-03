from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, Tuple
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer

from .config import DATA_PATH, RANDOM_STATE, TEST_SIZE, VAL_SIZE
from .ingest import ingest
from .pipelines import build_preprocessor


@dataclass
class DatasetBundle:
    df: pd.DataFrame
    schema_name: str
    mapping: Dict[str, str]
    X_multi: pd.DataFrame
    y_multi: pd.Series
    X_bin: pd.DataFrame
    y_bin: pd.Series
    X_reg: pd.DataFrame
    y_reg: pd.Series
    splits: Dict[str, Dict[str, object]]
    split_index: Dict[str, pd.Index] | None = None  # indices train/val/test compartidos por TODAS las tareas


def _detect_sep(path) -> str:
    sample = path.read_text(encoding="utf-8", errors="ignore")[:4096]
    # prefer semicolon if it yields more columns in Kaggle dataset
    return ";" if sample.count(";") > sample.count(",") else ","


def load_raw() -> pd.DataFrame:
    """Fase 2: obtiene el dataset con la ingesta automatizada (descarga / cache / respaldo)."""
    path = ingest()
    sep = _detect_sep(path)
    df = pd.read_csv(path, sep=sep)
    df.columns = [c.strip() for c in df.columns]
    return df


def _normalize_target_kaggle(series: pd.Series) -> pd.Series:
    mapping = {"Dropout": 0, "Enrolled": 1, "Graduate": 2}
    if set(series.dropna().unique()).issubset(mapping.keys()):
        return series.map(mapping).astype(int)
    # sometimes numeric/coded
    return pd.to_numeric(series, errors="raise").astype(int)


def build_targets(df: pd.DataFrame):
    cols = set(df.columns)
    mapping: Dict[str, str] = {}

    # Kaggle official schema
    if "Target" in cols and "Curricular units 2nd sem (grade)" in cols:
        schema = "kaggle_official"
        target_col = "Target"
        reg_col = "Curricular units 2nd sem (grade)"
        y_multi = _normalize_target_kaggle(df[target_col])
        mapping.update({
            "schema": schema, "target_multiclass": target_col,
            "target_binary": f"{target_col} -> Dropout(1) vs No Dropout(0)",
            "target_regression": reg_col,
        })
        y_bin = (y_multi == 0).astype(int)  # Dropout is 0 in multi mapping
        y_reg = pd.to_numeric(df[reg_col], errors="coerce")
        leak_cols = [target_col, reg_col]
        X_multi = df.drop(columns=[target_col]).copy()
        X_bin = df.drop(columns=[target_col]).copy()
        X_reg = df.drop(columns=leak_cols).copy()

    # Alternate/local schema (dataset cargado en workspace)
    elif "dropout" in cols and "final_gpa" in cols:
        schema = "local_alternate"
        y_bin = pd.to_numeric(df["dropout"], errors="coerce").astype(int)
        y_reg = pd.to_numeric(df["final_gpa"], errors="coerce")
        # Multiclase adaptada: el CSV local no trae 'Target' Enrolled/Graduate.
        # Regla documentada y reproducible:
        # Dropout(0)=dropout==1; Enrolled(1)=dropout==0 & final_gpa < 3.0; Graduate(2)=dropout==0 & final_gpa >= 3.0.
        y_multi = pd.Series(np.where(y_bin == 1, 0, np.where(y_reg < 3.0, 1, 2)), index=df.index, dtype=int)
        sem2_cols = [c for c in df.columns if "sem2" in c.lower() or "2nd sem" in c.lower() or "second sem" in c.lower()]
        mapping.update({
            "schema": schema,
            "target_multiclass": "ADAPTADO: Dropout(0)=dropout==1; Enrolled(1)=dropout==0 & final_gpa<3.0; Graduate(2)=dropout==0 & final_gpa>=3.0 (dataset local no incluye Target oficial)",
            "target_binary": "dropout: 1=Dropout, 0=No Dropout",
            "target_regression": "final_gpa (adaptado; enunciado original pide Curricular units 2nd sem (grade))",
            "leakage_note": "Se excluyen dropout/final_gpa de X. Para regresion de alerta temprana se excluyen tambien variables de 2do semestre.",
            "reg_excluded_sem2_cols": ",".join(sem2_cols),
        })
        leak_cols = ["dropout", "final_gpa"]
        X_multi = df.drop(columns=leak_cols, errors="ignore").copy()
        X_bin = df.drop(columns=leak_cols, errors="ignore").copy()
        X_reg = df.drop(columns=list(set(leak_cols + sem2_cols)), errors="ignore").copy()
    else:
        raise ValueError(f"Unsupported schema. Columns: {list(df.columns)}")

    return schema, mapping, X_multi, y_multi, X_bin, y_bin, X_reg, y_reg


def clean_features(X: pd.DataFrame) -> pd.DataFrame:
    X = X.copy()
    # drop identifier-like columns
    id_cols = [c for c in X.columns if c.lower() in {"id", "student_id", "student id"} or c.lower().endswith("_id")]
    X = X.drop(columns=id_cols, errors="ignore")
    # remove duplicates in columns by name shouldn't happen; basic NA handling deferred to pipeline
    # coerce object numerics where possible? keep categoricals as object/category
    for c in X.columns:
        if X[c].dtype == object:
            # try numeric conversion if mostly numeric
            converted = pd.to_numeric(X[c], errors="coerce")
            if converted.notna().mean() > 0.95:
                X[c] = converted
    return X


def make_preprocessor(X: pd.DataFrame, scale: bool, use_custom=True) -> ColumnTransformer:
    """Compatibilidad: delega en ``src.pipelines.build_preprocessor`` (pipeline numerico con
    atributos personalizados + pipeline categorico + ColumnTransformer)."""
    return build_preprocessor(X, scale=scale, use_custom=use_custom)


def stratified_70_15_15(X: pd.DataFrame, y: pd.Series, stratify: pd.Series | None = None):
    strat = stratify if stratify is not None else y
    X_train, X_temp, y_train, y_temp, strat_train, strat_temp = train_test_split(
        X, y, strat, test_size=(TEST_SIZE + VAL_SIZE), random_state=RANDOM_STATE, stratify=strat
    )
    # temp is 30%, split into 15/15 => 0.5/0.5
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.5, random_state=RANDOM_STATE, stratify=strat_temp
    )
    return X_train, X_val, X_test, y_train, y_val, y_test


def master_split_indices(strat: pd.Series):
    """Una UNICA particion 70/15/15 estratificada, compartida por todas las tareas.

    Con particiones independientes por tarea, parte del test de una tarea caia en el train de
    otra y el EDA/feature engineering podia "ver" filas de test (data snooping). Aqui el test
    queda aislado una sola vez, antes de cualquier analisis.
    """
    tr_idx, tmp_idx = train_test_split(
        strat.index, test_size=(TEST_SIZE + VAL_SIZE), random_state=RANDOM_STATE, stratify=strat)
    va_idx, te_idx = train_test_split(
        tmp_idx, test_size=0.5, random_state=RANDOM_STATE, stratify=strat.loc[tmp_idx])
    return tr_idx, va_idx, te_idx


def _strat_key(y_bin: pd.Series, y_reg: pd.Series) -> pd.Series:
    """Clave de estratificacion conjunta: clase (dropout) x mitad (bajo/alto la mediana) del objetivo
    continuo. Se usan 2 bandas y no 4 porque casi todos los desertores tienen nota final baja y con
    cuartiles aparecen estratos de 2 filas que impiden estratificar."""
    bands = pd.qcut(y_reg, q=2, labels=False, duplicates="drop")
    return y_bin.astype(str) + "_q" + pd.Series(bands, index=y_reg.index).astype(str)


def prepare_data() -> DatasetBundle:
    df = load_raw()
    # basic cleaning
    df = df.drop_duplicates().copy()
    # verify nulls - keep them but report; imputation in pipeline
    schema, mapping, X_multi, y_multi, X_bin, y_bin, X_reg, y_reg = build_targets(df)

    X_multi = clean_features(X_multi)
    X_bin = clean_features(X_bin)
    X_reg = clean_features(X_reg)

    # drop rows with missing targets
    def valid_mask(y):
        return y.notna()
    m = valid_mask(y_multi) & valid_mask(y_bin) & valid_mask(y_reg)
    X_multi, X_bin, X_reg = X_multi.loc[m], X_bin.loc[m], X_reg.loc[m]
    y_multi, y_bin, y_reg = y_multi.loc[m].astype(int), y_bin.loc[m].astype(int), y_reg.loc[m].astype(float)

    strat = _strat_key(y_bin, y_reg)
    tr_idx, va_idx, te_idx = master_split_indices(strat)
    split_index = {"train": tr_idx, "val": va_idx, "test": te_idx}

    def _pack(X: pd.DataFrame, y: pd.Series) -> Dict[str, object]:
        return dict(X_train=X.loc[tr_idx], X_val=X.loc[va_idx], X_test=X.loc[te_idx],
                    y_train=y.loc[tr_idx], y_val=y.loc[va_idx], y_test=y.loc[te_idx])

    splits = {"multi": _pack(X_multi, y_multi), "bin": _pack(X_bin, y_bin), "reg": _pack(X_reg, y_reg)}
    mapping["split_strategy"] = (f"particion maestra unica {1 - TEST_SIZE - VAL_SIZE:.0%}/{VAL_SIZE:.0%}/{TEST_SIZE:.0%}, "
                                 "estratificada por dropout x mediana(final_gpa), random_state=" + str(RANDOM_STATE))

    mapping["n_rows"] = str(len(df))
    mapping["n_cols"] = str(len(df.columns))
    mapping["null_cells"] = str(int(df.isna().sum().sum()))
    mapping["dropped_id_cols_multi"] = ",".join([c for c in df.columns if c not in X_multi.columns and c in df.columns and c.lower().endswith('id')])

    return DatasetBundle(df=df, schema_name=schema, mapping=mapping,
                         X_multi=X_multi, y_multi=y_multi, X_bin=X_bin, y_bin=y_bin, X_reg=X_reg, y_reg=y_reg,
                         splits=splits, split_index=split_index)
