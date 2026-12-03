from __future__ import annotations
import warnings
warnings.filterwarnings("ignore")

import matplotlib
matplotlib.use("Agg")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.decomposition import PCA

from .config import TABLE_DIR, FIG_DIR, RANDOM_STATE
from .data_prep import make_preprocessor
from .metrics import classification_metrics
from .augmentation import gaussian_jitter, smote_oversample
from .utils import save_table, print_header, set_plot_style


def _eval(name, variant, clf_name, model, X_train, y_train, X_val, y_val, X_test, y_test):
    model.fit(X_train, y_train)
    def get_proba(X):
        if hasattr(model, "predict_proba"):
            return model.predict_proba(X)
        if hasattr(model, "decision_function"):
            d = model.decision_function(X)
            if d.ndim == 1:
                p1 = 1/(1+np.exp(-d))
                return np.vstack([1-p1,p1]).T
        return None
    rows = []
    for split, X, y in [("train",X_train,y_train),("val",X_val,y_val),("test",X_test,y_test)]:
        pred = model.predict(X)
        proba = get_proba(X)
        m = classification_metrics(y, pred, proba, positive_label=1)
        m.update({"Variant": variant, "Classifier": clf_name, "Split": split, "Model": f"{clf_name} [{variant}]"})
        rows.append(m)
    return rows


def run_augmentation(bundle):
    print_header("MODULO 2: Aumento de Datos (solo X_train)")
    sp = bundle.splits["bin"]
    X_train_df, y_train = sp["X_train"], sp["y_train"].reset_index(drop=True)
    X_val_df, y_val = sp["X_val"], sp["y_val"].reset_index(drop=True)
    X_test_df, y_test = sp["X_test"], sp["y_test"].reset_index(drop=True)

    pre = make_preprocessor(X_train_df, scale=True)
    Xtr = pre.fit_transform(X_train_df)
    Xva = pre.transform(X_val_df)
    Xte = pre.transform(X_test_df)
    ytr = y_train.values

    base_counts = pd.Series(ytr).value_counts().to_dict()
    print("Distribucion train original:", base_counts)

    variants = {}
    variants["Original"] = (Xtr, ytr, None)
    Xj, yj, info_j = gaussian_jitter(Xtr, ytr, minority_label=1, factor_sigma=0.08, sampling_strategy=0.55, random_state=RANDOM_STATE)
    variants["Jittering"] = (Xj, yj, info_j)
    Xs, ys, info_s = smote_oversample(Xtr, ytr, minority_label=1, k=5, sampling_strategy=0.55, random_state=RANDOM_STATE)
    variants["SMOTE"] = (Xs, ys, info_s)

    dist_rows = []
    for name, (Xa, ya, _) in variants.items():
        vc = pd.Series(ya).value_counts().to_dict()
        dist_rows.append({"Variant": name, "Class_0_NoDropout": int(vc.get(0,0)), "Class_1_Dropout": int(vc.get(1,0)), "Total": int(len(ya))})
    dist_df = pd.DataFrame(dist_rows)
    save_table(dist_df, TABLE_DIR / "module2_class_distribution.csv")

    classifiers = {
        "LogisticRegression": lambda: LogisticRegression(max_iter=2000, random_state=RANDOM_STATE),
        "RandomForest": lambda: RandomForestClassifier(n_estimators=200, random_state=RANDOM_STATE, n_jobs=-1),
        "GradientBoosting": lambda: GradientBoostingClassifier(n_estimators=150, learning_rate=0.1, max_depth=3, random_state=RANDOM_STATE),
    }

    all_rows = []
    for vname, (Xa, ya, _) in variants.items():
        for cname, cfactory in classifiers.items():
            all_rows.extend(_eval(vname, vname, cname, cfactory(), Xa, ya, Xva, y_val.values, Xte, y_test.values))

    metrics_df = pd.DataFrame(all_rows)
    save_table(metrics_df, TABLE_DIR / "module2_augmentation_impact.csv")

    test_df = metrics_df[metrics_df["Split"] == "test"].copy()
    summary = test_df[["Variant","Classifier","Accuracy","Precision_pos","Recall_pos","F1_pos","ROC_AUC","F1_macro"]].sort_values(["Classifier","F1_pos"], ascending=[True,False])
    save_table(summary, TABLE_DIR / "module2_before_after_test.csv")
    print(summary.to_string(index=False))

    # ---- Figure 2: 3 panels ----
    set_plot_style()
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    # Panel A: class imbalance
    ax = axes[0]
    x = np.arange(len(dist_df)); w = 0.35
    b1 = ax.bar(x-w/2, dist_df["Class_0_NoDropout"], w, label="No Dropout (0)", color="#4C72B0")
    b2 = ax.bar(x+w/2, dist_df["Class_1_Dropout"], w, label="Dropout (1)", color="#C44E52")
    ax.set_xticks(x); ax.set_xticklabels(dist_df["Variant"])
    ax.set_title("A) Desbalanceo en X_train")
    ax.legend(); ax.grid(axis="y", alpha=0.3)
    for bar in list(b1)+list(b2):
        h = bar.get_height()
        ax.annotate(f"{int(h)}", xy=(bar.get_x()+bar.get_width()/2, h), xytext=(0,2), textcoords="offset points", ha="center", fontsize=8)

    # Panel B: PCA 2D with SMOTE synthetic
    ax = axes[1]
    pca = PCA(n_components=2, random_state=RANDOM_STATE)
    Xtr2 = pca.fit_transform(Xtr)
    ax.scatter(Xtr2[ytr==0,0], Xtr2[ytr==0,1], s=8, alpha=0.25, c="#4C72B0", label="Mayoritaria (0)")
    ax.scatter(Xtr2[ytr==1,0], Xtr2[ytr==1,1], s=10, alpha=0.6, c="#C44E52", label="Minoritaria original (1)")
    n_orig = len(ytr)
    Xs2 = pca.transform(Xs)
    synth_mask = np.arange(len(ys)) >= n_orig
    ax.scatter(Xs2[synth_mask,0], Xs2[synth_mask,1], s=18, alpha=0.7, c="#F2C94C", marker="^", edgecolor="k", linewidth=0.2, label="Sinteticas SMOTE (1)")
    ax.set_title("B) PCA 2D - Integridad SMOTE")
    ax.legend(fontsize=7, loc="best"); ax.grid(alpha=0.3)

    # Panel C: Recall_pos vs F1_pos grouped bars by classifier/variant
    ax = axes[2]
    plot_df = summary.copy()
    labels = [f"{r.Classifier}\n{r.Variant}" for r in plot_df.itertuples()]
    xi = np.arange(len(plot_df)); w = 0.35
    r1 = ax.bar(xi-w/2, plot_df["Recall_pos"], w, label="Recall_pos", color="#55A868")
    r2 = ax.bar(xi+w/2, plot_df["F1_pos"], w, label="F1_pos", color="#8172B3")
    ax.set_xticks(xi); ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=7)
    ax.set_ylim(0, 1.05); ax.set_title("C) Test: Recall_pos vs F1_pos")
    ax.legend(); ax.grid(axis="y", alpha=0.3)
    for bar in list(r1)+list(r2):
        h = bar.get_height()
        ax.annotate(f"{h:.2f}", xy=(bar.get_x()+bar.get_width()/2, h), xytext=(0,1), textcoords="offset points", ha="center", fontsize=6)

    fig.suptitle("Figura 2 - Modulo 2: Aumento de Datos Controlado", fontsize=13, y=1.02)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig2_modulo2_aumento_datos.png", dpi=300, bbox_inches="tight")
    plt.show()
    plt.close(fig)

    info = {"jitter": info_j, "smote": info_s, "base_counts": base_counts}
    return {"distribution": dist_df, "metrics": metrics_df, "summary": summary, "info": info, "preprocessor": pre, "variants": variants, "X_val": Xva, "y_val": y_val.values, "X_test": Xte, "y_test": y_test.values}
