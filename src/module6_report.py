from __future__ import annotations
import warnings

warnings.filterwarnings("ignore")

import matplotlib
matplotlib.use("Agg")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.metrics import RocCurveDisplay, roc_curve, auc
from sklearn.preprocessing import label_binarize

from .config import TABLE_DIR, FIG_DIR
from .data_prep import make_preprocessor
from .utils import save_table, print_header, set_plot_style


def _safe_get_proba(model, X):
    if hasattr(model, "predict_proba"):
        try:
            p = model.predict_proba(X)
            if p is not None: return p
        except Exception:
            pass
    if hasattr(model, "decision_function"):
        d = model.decision_function(X)
        if d.ndim == 1:
            p1 = 1/(1+np.exp(-d)); return np.vstack([1-p1,p1]).T
        e = np.exp(d - d.max(axis=1,keepdims=True)); return e/e.sum(axis=1,keepdims=True)
    return None


def run_module6(bundle, module_results: dict):
    print_header("MODULO 6: Reporte Final, Auditoria y Visualizaciones")
    set_plot_style()

    cls_parts = []
    for key in ["module2", "module3", "module4", "module5"]:
        df = module_results.get(key)
        if df is None:
            continue
        df = df.copy()
        df["Module"] = key
        for c in ["Precision_pos","Recall_pos","F1_pos","ROC_AUC","F1_macro","F1_weighted","Accuracy","Precision_macro","Recall_macro","Task"]:
            if c not in df.columns:
                df[c] = np.nan if c != "Task" else "binary"
        cls_parts.append(df)

    if cls_parts:
        cls_all = pd.concat(cls_parts, ignore_index=True)
        cls_all["Task"] = cls_all["Task"].fillna("binary")
        if "Variant" in cls_all.columns:
            cls_all["Model"] = cls_all["Model"].fillna(cls_all["Variant"])
        for split in ["val", "test"]:
            sub = cls_all[cls_all["Split"] == split].copy()
            cols = ["Module","Task","Model","Accuracy","Precision_pos","Recall_pos","F1_pos","F1_macro","F1_weighted","ROC_AUC"]
            cols = [c for c in cols if c in sub.columns]
            sub_bin = sub[sub["Task"] == "binary"][cols].sort_values(["F1_pos","ROC_AUC"], ascending=False, na_position="last")
            sub_multi = sub[sub["Task"] == "multiclass"][cols].sort_values(["F1_macro","ROC_AUC"], ascending=False, na_position="last")
            save_table(sub_bin, TABLE_DIR / f"module6_global_binary_{split}.csv")
            save_table(sub_multi, TABLE_DIR / f"module6_global_multiclass_{split}.csv")
            save_table(sub[cols].sort_values(["Task","F1_pos","F1_macro"], ascending=[True,False,False], na_position="last"), TABLE_DIR / f"module6_global_{split}.csv")

        audit_rows = []
        for (mod, model), g in cls_all.groupby([cls_all.get("Module",""), cls_all.get("Model","")]):
            if "Split" not in g.columns:
                continue
            def get(split, metric):
                r = g[g["Split"] == split]
                return float(r[metric].iloc[0]) if len(r) and metric in r and pd.notna(r[metric].iloc[0]) else np.nan
            for metric in ["F1_pos","F1_macro","Accuracy"]:
                tr, va, te = get("train", metric), get("val", metric), get("test", metric)
                gaps = [abs(tr-va) if pd.notna(tr) and pd.notna(va) else np.nan,
                        abs(va-te) if pd.notna(va) and pd.notna(te) else np.nan,
                        abs(tr-te) if pd.notna(tr) and pd.notna(te) else np.nan]
                audit_rows.append({"Module":mod,"Model":model,"Metric":metric,"Train":tr,"Val":va,"Test":te,
                                   "Gap_TrainVal":gaps[0],"Gap_ValTest":gaps[1],"Gap_TrainTest":gaps[2],
                                   "All_Gaps_LT_0.05": all((pd.isna(x) or x < 0.05) for x in gaps)})
        save_table(pd.DataFrame(audit_rows), TABLE_DIR / "module6_gap_audit.csv")

    sb = bundle.splits["bin"]
    pre_b = make_preprocessor(sb["X_train"], scale=True)
    pre_b.fit(sb["X_train"])
    Xte_b = pre_b.transform(sb["X_test"]); yte_b = sb["y_test"].values
    pre_nb = make_preprocessor(sb["X_train"], scale=False)
    pre_nb.fit(sb["X_train"])
    Xte_nb = pre_nb.transform(sb["X_test"])

    roc_models = module_results.get("roc_models", [])

    # ---- Figure 6 ----
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    ax = axes[0]
    for name, model, scaled in roc_models:
        X = Xte_b if scaled else Xte_nb
        proba = _safe_get_proba(model, X)
        if proba is None:
            continue
        p1 = proba[:, 1] if proba.ndim == 2 else proba
        fpr, tpr, _ = roc_curve(yte_b, p1)
        ax.plot(fpr, tpr, linewidth=1.8, label=f"{name} (AUC={auc(fpr,tpr):.3f})")
    ax.plot([0,1],[0,1],"k--",alpha=0.4)
    ax.set_xlabel("False Positive Rate"); ax.set_ylabel("True Positive Rate")
    ax.set_title("A) Curvas ROC comparativas (Test)")
    ax.legend(fontsize=8, loc="lower right"); ax.grid(alpha=0.3)

    ax = axes[1]
    rf = module_results.get("rf_model")
    gb = module_results.get("gb_model")
    feat_names = module_results.get("feature_names")
    if rf is not None and gb is not None and feat_names is not None:
        imp = pd.DataFrame({
            "feature": feat_names,
            "RandomForest": rf.feature_importances_,
            "GradientBoosting": gb.feature_importances_,
        })
        imp["mean_importance"] = imp[["RandomForest","GradientBoosting"]].mean(axis=1)
        top = imp.sort_values("mean_importance", ascending=True).tail(10)
        y = np.arange(len(top))
        ax.barh(y - 0.2, top["RandomForest"], 0.4, label="RandomForest", color="#4C72B0")
        ax.barh(y + 0.2, top["GradientBoosting"], 0.4, label="GradientBoosting", color="#55A868")
        ax.set_yticks(y); ax.set_yticklabels(top["feature"], fontsize=8)
        ax.set_title("B) Top 10 Feature Importance (RF / GB)")
        ax.legend(fontsize=8); ax.grid(axis="x", alpha=0.3)
        for i, (_, r) in enumerate(top.iterrows()):
            ax.text(r["RandomForest"] + 0.001, i - 0.2, f"{r['RandomForest']:.3f}", va="center", fontsize=6)
            ax.text(r["GradientBoosting"] + 0.001, i + 0.2, f"{r['GradientBoosting']:.3f}", va="center", fontsize=6)
    else:
        ax.text(0.5, 0.5, "Feature importance no disponible", ha="center", va="center")
        ax.set_axis_off()

    fig.suptitle("Figura 6 - Modulo 6: Auditoria Global", fontsize=13, y=1.02)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig6_modulo6_auditoria_global.png", dpi=300, bbox_inches="tight")
    plt.show()
    plt.close(fig)

    print("Reportes globales y graficas generados en outputs/")
    return True


