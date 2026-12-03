"""Valor predictivo de los atributos personalizados (ablacion) - SOLO con el set de entrenamiento.

Compara, con validacion cruzada de 5 folds dentro de ``X_train`` (val/test no se usan):
    baseline   : imputacion + escalado (sin atributos propios)
    +academic  : + AcademicTrajectoryFeatures
    +effort    : + EffortAndLoadFeatures
    +log       : + SkewedLogTransformer
    full       : los tres transformadores
sobre un modelo lineal (sensible a escala/forma) y uno de arboles (invariante a transformaciones
monotonas). El preprocesador va dentro del Pipeline, por lo que cada fold ajusta imputador,
transformadores y escalador solo con su parte de entrenamiento.

Salidas: outputs/tables/feature_ablation_cv_train.csv y outputs/figures/feature_ablation.png
"""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import KFold, StratifiedKFold, cross_validate

from .config import FIG_DIR, RANDOM_STATE, TABLE_DIR
from .pipelines import build_preprocessor, with_model
from .utils import print_header, save_table, set_plot_style

VARIANTS = {
    "baseline": False,
    "+academic": ("academic",),
    "+effort": ("effort",),
    "+log": ("log",),
    "full": True,
}


def run_feature_ablation(bundle, n_splits: int = 5) -> pd.DataFrame:
    print_header("ABLACION DE ATRIBUTOS PERSONALIZADOS (CV 5 folds, solo train)")
    sb, sr = bundle.splits["bin"], bundle.splits["reg"]
    jobs = [
        ("clasificacion (dropout)", sb, StratifiedKFold(n_splits, shuffle=True, random_state=RANDOM_STATE),
         {"ROC_AUC": "roc_auc", "F1": "f1"},
         [("LogisticRegression", True, lambda: LogisticRegression(max_iter=2000, random_state=RANDOM_STATE)),
          ("HistGradientBoosting", False, lambda: HistGradientBoostingClassifier(random_state=RANDOM_STATE))]),
        ("regresion (final_gpa)", sr, KFold(n_splits, shuffle=True, random_state=RANDOM_STATE),
         {"RMSE": "neg_root_mean_squared_error", "MAE": "neg_mean_absolute_error"},
         [("Ridge", True, lambda: Ridge(alpha=1.0)),
          ("HistGradientBoosting", False, lambda: HistGradientBoostingRegressor(random_state=RANDOM_STATE))]),
    ]
    rows = []
    for task, sp, cv, scoring, models in jobs:
        X, y = sp["X_train"], sp["y_train"]
        for mname, scale, factory in models:
            for vname, custom in VARIANTS.items():
                pipe = with_model(build_preprocessor(X, scale=scale, use_custom=custom), factory())
                res = cross_validate(pipe, X, y, cv=cv, scoring=scoring, n_jobs=1)
                row = {"task": task, "model": mname, "variant": vname, "n_features_out": None}
                for label in scoring:
                    s = res[f"test_{label}" if False else f"test_{label}"] if f"test_{label}" in res else None
                    key = f"test_{label}"
                    vals = res[key]
                    sign = -1 if scoring[label].startswith("neg_") else 1
                    row[f"{label}_mean"] = sign * vals.mean()
                    row[f"{label}_std"] = vals.std()
                pre_fit = build_preprocessor(X, scale=scale, use_custom=custom).fit(X)
                row["n_features_out"] = len(pre_fit.get_feature_names_out())
                rows.append(row)
                print(f"{task:26s} {mname:22s} {vname:10s} " +
                      " ".join(f"{l}={row[f'{l}_mean']:.4f}" for l in scoring))
    out = pd.DataFrame(rows)
    # delta frente al baseline (positivo = mejora; para errores, reduccion)
    key = {"clasificacion (dropout)": ("ROC_AUC", +1), "regresion (final_gpa)": ("RMSE", -1)}
    out["delta_vs_baseline"] = np.nan
    for (task, model), g in out.groupby(["task", "model"]):
        metric, sign = key[task]
        base = g.loc[g["variant"] == "baseline", f"{metric}_mean"].iloc[0]
        out.loc[g.index, "delta_vs_baseline"] = sign * (g[f"{metric}_mean"] - base)
    save_table(out.round(5), TABLE_DIR / "feature_ablation_cv_train.csv")

    set_plot_style()
    fig, axes = plt.subplots(1, 4, figsize=(18, 4.4))
    panels = [("clasificacion (dropout)", "LogisticRegression", "ROC_AUC"),
              ("clasificacion (dropout)", "HistGradientBoosting", "ROC_AUC"),
              ("regresion (final_gpa)", "Ridge", "RMSE"),
              ("regresion (final_gpa)", "HistGradientBoosting", "RMSE")]
    for ax, (task, model, metric) in zip(axes, panels):
        g = out[(out["task"] == task) & (out["model"] == model)].set_index("variant").loc[list(VARIANTS)]
        colors = ["#8C8C8C"] + ["#4C72B0"] * 3 + ["#55A868"]
        ax.bar(range(len(g)), g[f"{metric}_mean"], yerr=g[f"{metric}_std"], color=colors, capsize=3)
        lo, hi = (g[f"{metric}_mean"] - g[f"{metric}_std"]).min(), (g[f"{metric}_mean"] + g[f"{metric}_std"]).max()
        pad = (hi - lo) * 0.6 + 1e-4
        ax.set_ylim(lo - pad, hi + pad)
        ax.set_xticks(range(len(g))); ax.set_xticklabels(g.index, rotation=25, fontsize=8)
        arrow = "mayor = mejor" if metric == "ROC_AUC" else "menor = mejor"
        ax.set_title(f"{model}\n{metric} CV ({arrow})", fontsize=9)
        for i, v in enumerate(g[f"{metric}_mean"]):
            ax.text(i, v, f"{v:.4f}", ha="center", va="bottom", fontsize=7)
    fig.suptitle("Ablacion de atributos personalizados - validacion cruzada 5 folds sobre train", fontsize=11, y=1.03)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "feature_ablation.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out
