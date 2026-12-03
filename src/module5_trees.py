from __future__ import annotations
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy import stats
from sklearn.base import clone
from sklearn.model_selection import ShuffleSplit, GridSearchCV
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import BaggingClassifier, RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import confusion_matrix

from .config import TABLE_DIR, FIG_DIR, RANDOM_STATE, PASTING_N_ESTIMATORS
from .data_prep import make_preprocessor
from .pipelines import with_model
from .metrics import classification_metrics
from .utils import save_table, print_header, set_plot_style


def _plot_cm(cm, labels, title, path):
    set_plot_style(); fig,ax=plt.subplots(figsize=(5,4))
    im=ax.imshow(cm,cmap="Blues")
    ax.set_xticks(range(len(labels))); ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels); ax.set_yticklabels(labels)
    ax.set_xlabel("Predicted"); ax.set_ylabel("True"); ax.set_title(title)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j,i,str(cm[i,j]),ha="center",va="center")
    fig.colorbar(im,ax=ax,fraction=0.046); fig.tight_layout(); fig.savefig(path,bbox_inches="tight"); plt.close(fig)


class ManualPastingEnsemble:
    """Pasting: random subsets without replacement, hard voting by majority."""
    def __init__(self, base_estimator, n_estimators=500, max_samples=0.8, random_state=RANDOM_STATE):
        self.base_estimator = base_estimator
        self.n_estimators = n_estimators
        self.max_samples = max_samples
        self.random_state = random_state
        self.estimators_ = []
        self.classes_ = None

    def fit(self, X, y):
        rng = np.random.RandomState(self.random_state)
        X = np.asarray(X); y = np.asarray(y)
        self.classes_ = np.unique(y)
        n = len(X)
        m = max(2, int(np.ceil(self.max_samples * n)))
        self.estimators_ = []
        for _ in range(self.n_estimators):
            idx = rng.choice(n, size=m, replace=False)
            est = clone(self.base_estimator)
            est.random_state = rng.randint(0, 10**6)
            est.fit(X[idx], y[idx])
            self.estimators_.append(est)
        return self

    def predict(self, X):
        X = np.asarray(X)
        preds = np.array([est.predict(X) for est in self.estimators_])
        mode_res = stats.mode(preds, axis=0, keepdims=False)
        return mode_res.mode

    def predict_proba(self, X):
        X = np.asarray(X)
        preds = np.array([est.predict(X) for est in self.estimators_])
        proba = np.zeros((X.shape[0], len(self.classes_)))
        for j, c in enumerate(self.classes_):
            proba[:, j] = (preds == c).mean(axis=0)
        return proba

    def staged_test_accuracy(self, X, y):
        X = np.asarray(X); y = np.asarray(y)
        preds = np.array([est.predict(X) for est in self.estimators_])
        accs = []
        for k in range(1, len(self.estimators_) + 1):
            mode_res = stats.mode(preds[:k], axis=0, keepdims=False)
            accs.append(float((mode_res.mode == y).mean()))
        return np.array(accs)


def _cv_search(model, param_grid, X_df, y, scale=False):
    """GridSearchCV sin fuga de datos: el preprocesador va DENTRO del Pipeline (se reajusta por fold).

    Devuelve (busqueda, mejores_parametros_sin_prefijo, modelo_sin_ajustar_con_esos_parametros).
    """
    pipe = with_model(make_preprocessor(X_df, scale=scale), model)
    gs = GridSearchCV(pipe, {f"model__{k}": v for k, v in param_grid.items()}, cv=5, scoring="f1", n_jobs=1)
    gs.fit(X_df, y)
    best = {k.split("__", 1)[1]: v for k, v in gs.best_params_.items()}
    return gs, best, clone(gs.best_estimator_.named_steps["model"])


def run_module5(bundle):
    print_header("MODULO 5: Arboles CART y Ensambles")
    sb = bundle.splits["bin"]
    pre = make_preprocessor(sb["X_train"], scale=False)
    Xtr = pre.fit_transform(sb["X_train"]); Xva = pre.transform(sb["X_val"]); Xte = pre.transform(sb["X_test"])
    ytr, yva, yte = sb["y_train"].values, sb["y_val"].values, sb["y_test"].values
    labels = ["NoDropout", "Dropout"]
    rows = []
    artifacts = {}

    def eval_model(name, model, notes=""):
        model.fit(Xtr, ytr)
        for split, X, y in [("train", Xtr, ytr), ("val", Xva, yva), ("test", Xte, yte)]:
            pred = model.predict(X)
            proba = model.predict_proba(X) if hasattr(model, "predict_proba") else None
            m = classification_metrics(y, pred, proba, positive_label=1)
            m.update({"Model": name, "Split": split, "Notes": notes})
            rows.append(m)
        return model

    cart_unpruned = DecisionTreeClassifier(random_state=RANDOM_STATE)
    eval_model("CART sin poda", cart_unpruned, notes="profundidad ilimitada; se audita depth/leaves post-fit")
    fit_notes = f"depth={cart_unpruned.get_depth()}, leaves={cart_unpruned.get_n_leaves()}"
    rows[-3:] = [{**r, "Notes": f"{r['Notes']} | {fit_notes}"} for r in rows[-3:]]
    artifacts["cart_unpruned"] = cart_unpruned

    gs, best_cart, cart_pruned = _cv_search(
        DecisionTreeClassifier(random_state=RANDOM_STATE),
        {"max_depth": [7, 10], "max_leaf_nodes": [31, 63], "min_samples_split": [2, 10]},
        sb["X_train"], sb["y_train"])
    eval_model(f"CART pre-podado(best {best_cart})", cart_pruned, notes=f"GridSearchCV cv=5 best_f1={gs.best_score_:.4f}")
    artifacts["cart_pruned"] = cart_pruned
    save_table(pd.DataFrame(gs.cv_results_), TABLE_DIR / "module5_cart_gridsearch.csv")

    n_pasting = min(PASTING_N_ESTIMATORS, 500)
    pasting = ManualPastingEnsemble(DecisionTreeClassifier(random_state=RANDOM_STATE), n_estimators=n_pasting, max_samples=0.8, random_state=RANDOM_STATE)
    eval_model(f"Pasting Manual({n_pasting} arboles, hard voting)", pasting, notes="Submuestreo sin reemplazo; votacion por mayoria scipy.stats.mode")
    artifacts["pasting"] = pasting
    pasting_curve = pasting.staged_test_accuracy(Xte, yte)
    save_table(pd.DataFrame({"n_trees": np.arange(1, len(pasting_curve)+1), "test_accuracy": pasting_curve}), TABLE_DIR / "module5_pasting_convergence.csv")

    bag = BaggingClassifier(estimator=DecisionTreeClassifier(random_state=RANDOM_STATE), n_estimators=300, bootstrap=True, random_state=RANDOM_STATE, n_jobs=1)
    eval_model("BaggingClassifier(bootstrap=True, soft voting avg proba)", bag, notes="Muestreo con reemplazo; soft voting via predict_proba promedio")
    artifacts["bagging"] = bag

    rf_gs, best_rf, rf = _cv_search(
        RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=1),
        {"n_estimators": [200], "max_depth": [20], "min_samples_split": [2], "max_features": ["sqrt"]},
        sb["X_train"], sb["y_train"])
    eval_model(f"RandomForest(best {best_rf})", rf, notes=f"GridSearchCV cv=5 best_f1={rf_gs.best_score_:.4f}; decorrelacion de features")
    artifacts["rf"] = rf
    save_table(pd.DataFrame(rf_gs.cv_results_), TABLE_DIR / "module5_rf_gridsearch.csv")

    feat_names = pre.get_feature_names_out()
    importances = pd.DataFrame({"feature": feat_names, "importance": rf.feature_importances_}).sort_values("importance", ascending=False)
    save_table(importances, TABLE_DIR / "module5_rf_feature_importance.csv")
    artifacts["feature_names"] = feat_names

    gb_gs, best_gb, gb_best = _cv_search(
        GradientBoostingClassifier(random_state=RANDOM_STATE),
        {"n_estimators": [150], "learning_rate": [0.1], "max_depth": [3]},
        sb["X_train"], sb["y_train"])
    eval_model(f"GradientBoosting(best {best_gb})", gb_best, notes=f"GridSearchCV cv=5 best_f1={gb_gs.best_score_:.4f}; refuerzo secuencial por gradiente")
    artifacts["gb"] = gb_best
    save_table(pd.DataFrame(gb_gs.cv_results_), TABLE_DIR / "module5_gb_gridsearch.csv")

    res = pd.DataFrame(rows)
    save_table(res, TABLE_DIR / "module5_tree_ensemble_results.csv")
    print(res[res["Split"]=="test"][["Model","Accuracy","F1_pos","Recall_pos","ROC_AUC"]].to_string(index=False))

    # ---- Figure 5 ----
    set_plot_style()
    fig = plt.figure(figsize=(20, 10))
    gs_fig = fig.add_gridspec(2, 4, hspace=0.35, wspace=0.3)
    ax_a = fig.add_subplot(gs_fig[0, 0:2])
    ax_b = fig.add_subplot(gs_fig[0, 2:4])

    # Top-left: horizontal bars F1_pos and ROC_AUC
    test_res = res[res["Split"] == "test"].copy()
    order = ["CART sin poda", "CART pre-podado", "Pasting Manual", "BaggingClassifier", "RandomForest", "GradientBoosting"]
    def short_name(m):
        for o in order:
            if m.startswith(o): return o
        return m[:20]
    test_res["Short"] = test_res["Model"].apply(short_name)
    plot_order = [s for s in order if s in test_res["Short"].values]
    test_res = test_res.set_index("Short").loc[plot_order].reset_index()
    y_pos = np.arange(len(test_res))
    ax_a.barh(y_pos - 0.2, test_res["F1_pos"], 0.4, label="F1_pos", color="#4C72B0")
    ax_a.barh(y_pos + 0.2, test_res["ROC_AUC"], 0.4, label="ROC_AUC", color="#55A868")
    ax_a.set_yticks(y_pos); ax_a.set_yticklabels(test_res["Short"])
    ax_a.invert_yaxis(); ax_a.set_xlim(0, 1.05)
    ax_a.set_title("A) Salto de F1_pos y ROC_AUC por modelo")
    ax_a.legend(); ax_a.grid(axis="x", alpha=0.3)
    for i, r in test_res.iterrows():
        ax_a.text(r["F1_pos"]+0.01, i-0.2, f"{r['F1_pos']:.3f}", va="center", fontsize=7)
        ax_a.text(r["ROC_AUC"]+0.01, i+0.2, f"{r['ROC_AUC']:.3f}", va="center", fontsize=7)

    # Top-right: pasting convergence
    ax_b.plot(np.arange(1, len(pasting_curve)+1), pasting_curve, color="#8172B3", linewidth=1.5)
    ax_b.set_xscale("log")
    ax_b.set_xlabel("Numero de arboles (log)"); ax_b.set_ylabel("Accuracy en Test")
    ax_b.set_title("B) Convergencia Pasting Manual (1-500 arboles)")
    ax_b.grid(alpha=0.3, which="both")
    ax_b.annotate(f"Final={pasting_curve[-1]:.4f}", xy=(len(pasting_curve), pasting_curve[-1]), xytext=(-60, -25),
                  textcoords="offset points", arrowprops=dict(arrowstyle="->", color="black"), fontsize=8)

    # Bottom: PCA 2D decision boundaries
    from sklearn.decomposition import PCA
    pca = PCA(n_components=2, random_state=RANDOM_STATE)
    Xtr2 = pca.fit_transform(Xtr)
    Xte2 = pca.transform(Xte)
    x_min, x_max = Xtr2[:,0].min()-1, Xtr2[:,0].max()+1
    y_min, y_max = Xtr2[:,1].min()-1, Xtr2[:,1].max()+1
    xx, yy = np.meshgrid(np.linspace(x_min,x_max,220), np.linspace(y_min,y_max,220))
    grid_orig = pca.inverse_transform(np.c_[xx.ravel(), yy.ravel()])

    boundary_models = [
        ("1. CART sin poda\n(escalones/ruido)", cart_unpruned),
        ("2. CART pre-podado", cart_pruned),
        ("3. Pasting / Bagging\n(suavizada)", bag),
        ("4. Gradient Boosting\n(mejor frontera)", gb_best),
    ]
    for i, (title, mdl) in enumerate(boundary_models):
        ax = fig.add_subplot(gs_fig[1, i])
        Z = mdl.predict(grid_orig).reshape(xx.shape)
        ax.contourf(xx, yy, Z, alpha=0.28, cmap="RdYlBu")
        ax.scatter(Xte2[yte==0,0], Xte2[yte==0,1], s=6, c="#4C72B0", alpha=0.35)
        ax.scatter(Xte2[yte==1,0], Xte2[yte==1,1], s=7, c="#C44E52", alpha=0.45)
        ax.set_title(title, fontsize=9)
        ax.set_xticks([]); ax.set_yticks([])

    fig.suptitle("Figura 5 - Modulo 5: Arboles y Ensambles (Rendimiento + Fronteras PCA 2D)", fontsize=14, y=1.01)
    fig.savefig(FIG_DIR / "fig5_modulo5_arboles_y_ensambles.png", dpi=300, bbox_inches="tight")
    plt.show()
    plt.close(fig)

    return res, artifacts


