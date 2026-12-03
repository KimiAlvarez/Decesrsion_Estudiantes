from __future__ import annotations
import time
import warnings
warnings.filterwarnings("ignore")

import matplotlib
matplotlib.use("Agg")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression, SGDRegressor, Ridge, Lasso, ElasticNet
from sklearn.model_selection import GridSearchCV

from .config import TABLE_DIR, FIG_DIR, RANDOM_STATE
from .data_prep import make_preprocessor
from .metrics import regression_metrics
from .utils import save_table, print_header, set_plot_style


def _eval_model(name, model, X_train, y_train, X_val, y_val, X_test, y_test, notes=""):
    t0 = time.perf_counter()
    model.fit(X_train, y_train)
    fit_s = time.perf_counter() - t0
    pred_tr = model.predict(X_train)
    pred_va = model.predict(X_val)
    pred_te = model.predict(X_test)
    m_tr = regression_metrics(y_train, pred_tr)
    m_va = regression_metrics(y_val, pred_va)
    m_te = regression_metrics(y_test, pred_te)
    row = {
        "Model": name,
        "FitSeconds": fit_s,
        "Train_MAE": m_tr["MAE"], "Train_RMSE": m_tr["RMSE"],
        "Val_MAE": m_va["MAE"], "Val_RMSE": m_va["RMSE"],
        "Test_MAE": m_te["MAE"], "Test_RMSE": m_te["RMSE"],
        "Gap_RMSE_TrainTest": abs(m_tr["RMSE"] - m_te["RMSE"]),
        "Gap_LT_0.05": abs(m_tr["RMSE"] - m_te["RMSE"]) < 0.05,
        "Notes": notes,
    }
    return row, model


def run_regression(bundle):
    print_header("MODULO 1: Regresion y Regularizacion (Alerta Temprana)")
    sp = bundle.splits["reg"]
    X_train, y_train = sp["X_train"], sp["y_train"]
    X_val, y_val = sp["X_val"], sp["y_val"]
    X_test, y_test = sp["X_test"], sp["y_test"]

    pre_scaled = make_preprocessor(X_train, scale=True)
    rows = []
    models = {}

    lr = Pipeline([("pre", pre_scaled), ("model", LinearRegression())])
    row, m = _eval_model("LinearRegression(NormalEq)", lr, X_train, y_train, X_val, y_val, X_test, y_test,
                         notes="OLS/ecuacion normal; costo teorico O(n^3)")
    rows.append(row); models[row["Model"]] = m

    sgd = Pipeline([("pre", make_preprocessor(X_train, scale=True)), ("model", SGDRegressor(random_state=RANDOM_STATE, max_iter=5000, tol=1e-3))])
    row, m = _eval_model("SGDRegressor", sgd, X_train, y_train, X_val, y_val, X_test, y_test,
                         notes="Descenso de gradiente estocastico")
    rows.append(row); models[row["Model"]] = m

    ridge_pipe = Pipeline([("pre", make_preprocessor(X_train, scale=True)), ("model", Ridge(random_state=RANDOM_STATE))])
    ridge_gs = GridSearchCV(ridge_pipe, {"model__alpha": [0.01, 0.1, 1.0, 10.0, 100.0]}, cv=5, scoring="neg_root_mean_squared_error")
    ridge_gs.fit(X_train, y_train)
    best_ridge = ridge_gs.best_estimator_
    row, m = _eval_model(f"Ridge(alpha={ridge_gs.best_params_['model__alpha']})", best_ridge, X_train, y_train, X_val, y_val, X_test, y_test,
                         notes="L2 estabiliza colinealidad; GridSearchCV cv=5")
    rows.append(row); models["Ridge"] = m

    lasso_pipe = Pipeline([("pre", make_preprocessor(X_train, scale=True)), ("model", Lasso(random_state=RANDOM_STATE, max_iter=10000))])
    lasso_gs = GridSearchCV(lasso_pipe, {"model__alpha": [0.0001, 0.001, 0.01, 0.1, 1.0]}, cv=5, scoring="neg_root_mean_squared_error")
    lasso_gs.fit(X_train, y_train)
    best_lasso = lasso_gs.best_estimator_
    row, m = _eval_model(f"Lasso(alpha={lasso_gs.best_params_['model__alpha']})", best_lasso, X_train, y_train, X_val, y_val, X_test, y_test,
                         notes="L1 seleccion de caracteristicas; GridSearchCV cv=5")
    rows.append(row); models["Lasso"] = m

    feat_names = best_lasso.named_steps["pre"].get_feature_names_out()
    lasso_coefs = best_lasso.named_steps["model"].coef_
    ridge_coefs = best_ridge.named_steps["model"].coef_
    coef_df = pd.DataFrame({"feature": feat_names, "lasso_coef": lasso_coefs, "ridge_coef": ridge_coefs})
    zeroed = coef_df[np.isclose(coef_df["lasso_coef"], 0.0)].sort_values("feature").copy()
    save_table(zeroed[["feature","lasso_coef"]], TABLE_DIR / "module1_lasso_zero_features.csv")
    print(f"Lasso features llevadas a 0.0: {len(zeroed)} / {len(feat_names)}")
    print(zeroed["feature"].tolist())

    en_pipe = Pipeline([("pre", make_preprocessor(X_train, scale=True)), ("model", ElasticNet(random_state=RANDOM_STATE, max_iter=10000))])
    en_gs = GridSearchCV(en_pipe, {"model__alpha": [0.0001, 0.001, 0.01, 0.1, 1.0], "model__l1_ratio": [0.2, 0.5, 0.8]}, cv=5, scoring="neg_root_mean_squared_error")
    en_gs.fit(X_train, y_train)
    best_en = en_gs.best_estimator_
    row, m = _eval_model(f"ElasticNet(alpha={en_gs.best_params_['model__alpha']},l1_ratio={en_gs.best_params_['model__l1_ratio']})", best_en,
                         X_train, y_train, X_val, y_val, X_test, y_test, notes="L1+L2; GridSearchCV cv=5")
    rows.append(row); models["ElasticNet"] = m

    res = pd.DataFrame(rows).sort_values("Test_RMSE")
    save_table(res, TABLE_DIR / "module1_regression_comparison.csv")
    print(res[["Model","FitSeconds","Train_RMSE","Val_RMSE","Test_RMSE","Gap_RMSE_TrainTest","Gap_LT_0.05"]].to_string(index=False))

    # ---- Figure 1: 2 panels ----
    set_plot_style()
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    # Panel A: Lasso vs Ridge coefficients
    ax = axes[0]
    plot_df = coef_df.reindex(coef_df["lasso_coef"].abs().sort_values(ascending=True).index).copy()
    y_pos = np.arange(len(plot_df))
    colors = ["#d62728" if np.isclose(v, 0.0) else "#1f77b4" for v in plot_df["lasso_coef"]]
    ax.barh(y_pos - 0.2, plot_df["lasso_coef"], 0.4, label="Lasso (L1)", color=colors, alpha=0.9)
    ax.barh(y_pos + 0.2, plot_df["ridge_coef"], 0.4, label="Ridge (L2)", color="#ff7f0e", alpha=0.7)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(plot_df["feature"], fontsize=7)
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_title("A) Coeficientes Lasso vs Ridge\n(rojo = coeficiente Lasso exactamente 0)")
    ax.legend(loc="lower right")
    ax.grid(axis="x", alpha=0.3)

    # Panel B: Train vs Test RMSE with gap annotation
    ax = axes[1]
    plot_m = res.sort_values("Test_RMSE")
    x = np.arange(len(plot_m))
    w = 0.35
    b1 = ax.bar(x - w/2, plot_m["Train_RMSE"], w, label="Train RMSE", color="#4C72B0")
    b2 = ax.bar(x + w/2, plot_m["Test_RMSE"], w, label="Test RMSE", color="#55A868")
    ax.set_xticks(x)
    ax.set_xticklabels(plot_m["Model"], rotation=25, ha="right", fontsize=8)
    ax.set_title("B) Comparativa RMSE Train vs Test (Gap < 0.05)")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    for i, (_, r) in enumerate(plot_m.iterrows()):
        gap = r["Gap_RMSE_TrainTest"]
        ytxt = max(r["Train_RMSE"], r["Test_RMSE"]) + 0.005
        ax.text(i, ytxt, f"gap={gap:.4f}\n{'<0.05' if gap < 0.05 else '>=0.05'}", ha="center", va="bottom", fontsize=7)

    fig.suptitle("Figura 1 - Modulo 1: Regresion Lasso/Ridge y Auditoria de Gap", fontsize=13, y=1.02)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig1_modulo1_regresion_lasso.png", dpi=300, bbox_inches="tight")
    plt.show()
    plt.close(fig)

    return res, models, {"coef_df": coef_df, "zeroed": zeroed}
