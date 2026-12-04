from __future__ import annotations
import warnings
warnings.filterwarnings("ignore")

import matplotlib
matplotlib.use("Agg")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.svm import SVC
from sklearn.model_selection import GridSearchCV
from sklearn.decomposition import PCA
from sklearn.metrics import confusion_matrix

from .config import TABLE_DIR, FIG_DIR, RANDOM_STATE, SVM_OVERFIT_GAMMA, SVM_OVERFIT_C
from .data_prep import make_preprocessor
from .pipelines import with_model
from .metrics import classification_metrics
from .utils import save_table, print_header, set_plot_style, plot_confusion_es


def run_module4(bundle):
    print_header("MODULO 4: SVM Lineal y No Lineal")
    sb = bundle.splits["bin"]
    pre = make_preprocessor(sb["X_train"], scale=True)
    Xtr = pre.fit_transform(sb["X_train"]); Xva = pre.transform(sb["X_val"]); Xte = pre.transform(sb["X_test"])
    ytr, yva, yte = sb["y_train"].values, sb["y_val"].values, sb["y_test"].values
    rows = []
    artifacts = {}

    def eval_model(name, model, notes=""):
        model.fit(Xtr, ytr)
        for split, X, y in [("train",Xtr,ytr),("val",Xva,yva),("test",Xte,yte)]:
            pred = model.predict(X)
            proba = model.predict_proba(X) if hasattr(model, "predict_proba") else None
            m = classification_metrics(y, pred, proba, positive_label=1)
            m.update({"Model":name, "Split":split, "Notes":notes})
            if hasattr(model, "n_support_"):
                m["n_support_"] = str(model.n_support_.tolist())
            rows.append(m)
        return model

    svm_lin = SVC(kernel="linear", probability=True, random_state=RANDOM_STATE)
    eval_model("SVM Linear(kernel='linear')", svm_lin, notes="Maximiza margen; frontera lineal")
    artifacts["svm_linear"] = svm_lin

    svm_over = SVC(kernel="rbf", probability=True, gamma=SVM_OVERFIT_GAMMA, C=SVM_OVERFIT_C, random_state=RANDOM_STATE)
    eval_model(f"SVM RBF Overfit(gamma={SVM_OVERFIT_GAMMA},C={SVM_OVERFIT_C})", svm_over, notes="Campana gaussiana estrecha; alto riesgo de sobreajuste")
    artifacts["svm_overfit"] = svm_over

    # CV sin fuga de datos: el preprocesador viaja DENTRO del Pipeline y se reajusta en cada fold
    grid = GridSearchCV(
        with_model(make_preprocessor(sb["X_train"], scale=True),
                   SVC(kernel="rbf", probability=False, random_state=RANDOM_STATE)),
        param_grid={"model__C": [0.1, 1, 10], "model__gamma": ["scale", 0.01, 0.1]},
        cv=5, scoring="f1", n_jobs=1
    )
    grid.fit(sb["X_train"], sb["y_train"])
    best_params = {k.split("__", 1)[1]: v for k, v in grid.best_params_.items()}
    best = SVC(kernel="rbf", probability=True, random_state=RANDOM_STATE, **best_params)
    eval_model(f"SVM RBF GridSearch(best C={best_params['C']},gamma={best_params['gamma']})", best,
               notes=f"GridSearchCV cv=5; best_cv_f1={grid.best_score_:.4f}")
    artifacts["svm_best"] = best
    artifacts["svm_grid"] = grid

    audit_rows = []
    for name, mdl in [("SVM Linear", svm_lin), ("SVM RBF Best", best), ("SVM RBF Overfit", svm_over)]:
        ns = mdl.n_support_
        audit_rows.append({"Model":name, "n_support_class_0":int(ns[0]), "n_support_class_1":int(ns[1] if len(ns)>1 else 0), "total_support":int(ns.sum()), "support_ratio":float(ns.sum()/len(ytr))})
    audit_df = pd.DataFrame(audit_rows)
    save_table(audit_df, TABLE_DIR/"module4_svm_support_audit.csv")
    print(audit_df.to_string(index=False))

    res = pd.DataFrame(rows)
    save_table(res, TABLE_DIR/"module4_svm_results.csv")
    save_table(pd.DataFrame(grid.cv_results_), TABLE_DIR/"module4_svm_gridsearch_cv.csv")
    print(res[res["Split"]=="test"][["Model","Accuracy","F1_pos","Recall_pos","ROC_AUC","n_support_"]].to_string(index=False))

    # ---- Figure 4 ----
    set_plot_style()
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    # Panel A: stacked support vectors
    ax = axes[0]
    names = audit_df["Model"].tolist()
    c0 = audit_df["n_support_class_0"].values
    c1 = audit_df["n_support_class_1"].values
    x = np.arange(len(names))
    ax.bar(x, c0, label="Soportes clase 0", color="#4C72B0")
    ax.bar(x, c1, bottom=c0, label="Soportes clase 1", color="#C44E52")
    ax.set_xticks(x); ax.set_xticklabels(names, rotation=15)
    ax.set_title("A) Vectores de Soporte por Clase")
    ax.legend(); ax.grid(axis="y", alpha=0.3)
    for i, (v0, v1, tot, ratio) in enumerate(zip(c0, c1, audit_df["total_support"], audit_df["support_ratio"])):
        ax.text(i, tot + 100, f"{int(tot)}\n({ratio*100:.1f}%)", ha="center", fontsize=8)

    # Panel B/C: PCA 2D decision boundaries
    pca = PCA(n_components=2, random_state=RANDOM_STATE)
    Xtr2 = pca.fit_transform(Xtr)
    Xte2 = pca.transform(Xte)
    x_min, x_max = Xtr2[:,0].min()-1, Xtr2[:,0].max()+1
    y_min, y_max = Xtr2[:,1].min()-1, Xtr2[:,1].max()+1
    xx, yy = np.meshgrid(np.linspace(x_min,x_max,200), np.linspace(y_min,y_max,200))
    grid_pts_orig = pca.inverse_transform(np.c_[xx.ravel(), yy.ravel()])

    for ax, mdl, title in [
        (axes[1], best, f"B) SVM RBF Best (C={best_params['C']}, gamma={best_params['gamma']})"),
        (axes[2], svm_over, f"C) SVM RBF Overfit (gamma={SVM_OVERFIT_GAMMA}, C={SVM_OVERFIT_C})"),
    ]:
        Z = mdl.predict(grid_pts_orig).reshape(xx.shape)
        ax.contourf(xx, yy, Z, alpha=0.25, cmap="RdYlBu")
        ax.scatter(Xte2[yte==0,0], Xte2[yte==0,1], s=8, c="#4C72B0", alpha=0.45, label="No Dropout")
        ax.scatter(Xte2[yte==1,0], Xte2[yte==1,1], s=10, c="#C44E52", alpha=0.55, label="Dropout")
        ax.set_title(title)
        ax.legend(fontsize=7, loc="best"); ax.grid(alpha=0.2)

    fig.suptitle("Figura 4 - Modulo 4: SVM - Soportes y Fronteras", fontsize=13, y=1.02)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig4_modulo4_svm_campanas_y_soportes.png", dpi=300, bbox_inches="tight")
    plt.show()
    plt.close(fig)

    # ---- Figure 8: matrices de confusion de los SVM (conjunto de prueba) ----
    fig8, ax8 = plt.subplots(1, 3, figsize=(17, 5))
    for ax, mdl, title in [
        (ax8[0], svm_lin, "A) SVM lineal"),
        (ax8[1], best, f"B) SVM RBF optimo (C={best_params['C']}, gamma={best_params['gamma']})"),
        (ax8[2], svm_over, f"C) SVM RBF sobreajustado (gamma={SVM_OVERFIT_GAMMA}, C={SVM_OVERFIT_C})"),
    ]:
        plot_confusion_es(ax, confusion_matrix(yte, mdl.predict(Xte), labels=[0, 1]), title)
    fig8.suptitle("Figura 8 - Modulo 4: matrices de confusion de los SVM (prueba)", fontsize=13, y=1.02)
    fig8.tight_layout()
    fig8.savefig(FIG_DIR / "fig8_modulo4_matrices_confusion_svm.png", dpi=300, bbox_inches="tight")
    plt.close(fig8)

    artifacts["audit"] = audit_df
    return res, artifacts

