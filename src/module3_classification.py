from __future__ import annotations
import warnings
warnings.filterwarnings("ignore")

import matplotlib
matplotlib.use("Agg")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.multiclass import OneVsRestClassifier, OneVsOneClassifier
from sklearn.metrics import confusion_matrix

from .config import TABLE_DIR, FIG_DIR, RANDOM_STATE
from .data_prep import make_preprocessor
from .metrics import classification_metrics
from .utils import save_table, print_header, set_plot_style


class NumpySoftmax:
    def __init__(self, lr=0.1, epochs=2000, batch_size=256, early_stopping_patience=30, random_state=RANDOM_STATE):
        self.lr = lr
        self.epochs = epochs
        self.batch_size = batch_size
        self.patience = early_stopping_patience
        self.random_state = random_state
        self.W = None
        self.b = None
        self.classes_ = None
        self.history_ = []
        self.stop_epoch_ = None

    def _one_hot(self, y, n_classes):
        oh = np.zeros((len(y), n_classes))
        oh[np.arange(len(y)), y] = 1
        return oh

    def _softmax(self, z):
        z = z - z.max(axis=1, keepdims=True)
        e = np.exp(z)
        return e / e.sum(axis=1, keepdims=True)

    def fit(self, X, y, X_val=None, y_val=None):
        rng = np.random.default_rng(self.random_state)
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=int)
        self.classes_ = np.unique(y)
        class_to_idx = {c: i for i, c in enumerate(self.classes_)}
        y_idx = np.array([class_to_idx[v] for v in y])
        n, d = X.shape
        k = len(self.classes_)
        self.W = rng.normal(0, 0.01, size=(d, k))
        self.b = np.zeros(k)
        Y = self._one_hot(y_idx, k)
        best_val = np.inf
        best = None
        wait = 0
        for epoch in range(self.epochs):
            idx = rng.permutation(n)
            Xs, Ys = X[idx], Y[idx]
            for start in range(0, n, self.batch_size):
                xb = Xs[start:start+self.batch_size]
                yb = Ys[start:start+self.batch_size]
                probs = self._softmax(xb @ self.W + self.b)
                grad = (probs - yb) / len(xb)
                self.W -= self.lr * (xb.T @ grad)
                self.b -= self.lr * grad.sum(axis=0)
            train_loss = -np.mean(np.log(self._softmax(X @ self.W + self.b)[np.arange(n), y_idx] + 1e-12))
            val_loss = np.nan
            if X_val is not None and y_val is not None:
                yv_idx = np.array([class_to_idx[v] for v in y_val])
                pv = self._softmax(np.asarray(X_val) @ self.W + self.b)
                val_loss = -np.mean(np.log(pv[np.arange(len(yv_idx)), yv_idx] + 1e-12))
                if val_loss < best_val - 1e-6:
                    best_val = val_loss
                    best = (self.W.copy(), self.b.copy())
                    wait = 0
                else:
                    wait += 1
                    if wait >= self.patience:
                        self.stop_epoch_ = epoch + 1
                        self.history_.append({"epoch": epoch+1, "train_loss": train_loss, "val_loss": val_loss, "stopped": True})
                        break
            self.history_.append({"epoch": epoch+1, "train_loss": train_loss, "val_loss": val_loss, "stopped": False})
        if best is not None:
            self.W, self.b = best
        return self

    def predict_proba(self, X):
        return self._softmax(np.asarray(X, dtype=float) @ self.W + self.b)

    def predict(self, X):
        idx = self.predict_proba(X).argmax(axis=1)
        return self.classes_[idx]


def _plot_cm(ax, cm, labels, title):
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(labels))); ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=20); ax.set_yticklabels(labels)
    ax.set_xlabel("Predicted"); ax.set_ylabel("True"); ax.set_title(title)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", color="black", fontsize=9)
    return im


def run_module3(bundle):
    print_header("MODULO 3: Clasificacion Lineal, Probabilistica y Multiclase")
    rows = []
    artifacts = {}

    sb = bundle.splits["bin"]
    pre_b = make_preprocessor(sb["X_train"], scale=True)
    Xb_tr = pre_b.fit_transform(sb["X_train"]); Xb_va = pre_b.transform(sb["X_val"]); Xb_te = pre_b.transform(sb["X_test"])
    yb_tr, yb_va, yb_te = sb["y_train"].values, sb["y_val"].values, sb["y_test"].values
    log_bin = LogisticRegression(max_iter=2000, random_state=RANDOM_STATE)
    log_bin.fit(Xb_tr, yb_tr)
    for split, X, y in [("train",Xb_tr,yb_tr),("val",Xb_va,yb_va),("test",Xb_te,yb_te)]:
        m = classification_metrics(y, log_bin.predict(X), log_bin.predict_proba(X), positive_label=1)
        m.update({"Task":"binary","Model":"LogisticRegression(Binary)","Split":split}); rows.append(m)

    sm = bundle.splits["multi"]
    pre_m = make_preprocessor(sm["X_train"], scale=True)
    Xm_tr = pre_m.fit_transform(sm["X_train"]); Xm_va = pre_m.transform(sm["X_val"]); Xm_te = pre_m.transform(sm["X_test"])
    ym_tr, ym_va, ym_te = sm["y_train"].values, sm["y_val"].values, sm["y_test"].values
    labels_multi = ["Dropout","Enrolled","Graduate"]

    soft_sk = LogisticRegression(solver="lbfgs", max_iter=2000, random_state=RANDOM_STATE)
    soft_sk.fit(Xm_tr, ym_tr)
    for split, X, y in [("train",Xm_tr,ym_tr),("val",Xm_va,ym_va),("test",Xm_te,ym_te)]:
        m = classification_metrics(y, soft_sk.predict(X), soft_sk.predict_proba(X))
        m.update({"Task":"multiclass","Model":"Softmax sklearn(multinomial)","Split":split}); rows.append(m)

    soft_np = NumpySoftmax(lr=0.1, epochs=1500, batch_size=256, early_stopping_patience=40, random_state=RANDOM_STATE)
    soft_np.fit(Xm_tr, ym_tr, X_val=Xm_va, y_val=ym_va)
    hist = pd.DataFrame(soft_np.history_)
    save_table(hist, TABLE_DIR/"module3_softmax_numpy_history.csv")
    for split, X, y in [("train",Xm_tr,ym_tr),("val",Xm_va,ym_va),("test",Xm_te,ym_te)]:
        m = classification_metrics(y, soft_np.predict(X), soft_np.predict_proba(X))
        m.update({"Task":"multiclass","Model":"Softmax NumPy(BatchGD+EarlyStop)","Split":split}); rows.append(m)

    cm_map = {}
    for strat_name, clf in [
        ("SGD OvA(OneVsRest)", OneVsRestClassifier(SGDClassifier(loss="log_loss", max_iter=3000, tol=1e-3, random_state=RANDOM_STATE))),
        ("SGD OvO(OneVsOne)", OneVsOneClassifier(SGDClassifier(loss="log_loss", max_iter=3000, tol=1e-3, random_state=RANDOM_STATE))),
    ]:
        clf.fit(Xm_tr, ym_tr)
        def proba_fn(X, clf=clf):
            if hasattr(clf, "predict_proba"):
                try: return clf.predict_proba(X)
                except Exception: pass
            d = clf.decision_function(X)
            if d.ndim == 1: d = np.vstack([-d, d]).T
            e = np.exp(d - d.max(axis=1, keepdims=True)); return e / e.sum(axis=1, keepdims=True)
        for split, X, y in [("train",Xm_tr,ym_tr),("val",Xm_va,ym_va),("test",Xm_te,ym_te)]:
            m = classification_metrics(y, clf.predict(X), proba_fn(X))
            m.update({"Task":"multiclass","Model":strat_name,"Split":split}); rows.append(m)
        cm_map[strat_name] = confusion_matrix(ym_te, clf.predict(Xm_te), labels=[0,1,2])
        artifacts[strat_name] = clf

    res = pd.DataFrame(rows)
    save_table(res, TABLE_DIR/"module3_classification_results.csv")
    print(res[res["Split"]=="test"][["Task","Model","Accuracy","F1_macro","F1_weighted","ROC_AUC"]].to_string(index=False))

    # ---- Figure 3 ----
    set_plot_style()
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    ax = axes[0]
    ax.plot(hist["epoch"], hist["train_loss"], label="Train Loss", color="#4C72B0")
    if "val_loss" in hist:
        ax.plot(hist["epoch"], hist["val_loss"], label="Val Loss", color="#DD8452")
    if soft_np.stop_epoch_ is not None:
        ax.axvline(soft_np.stop_epoch_, color="red", linestyle="--", linewidth=1.5, label=f"Early Stop (ep {soft_np.stop_epoch_})")
    ax.set_title("A) Softmax NumPy - Cross-Entropy Loss")
    ax.set_xlabel("Epoch"); ax.set_ylabel("Loss"); ax.legend(); ax.grid(alpha=0.3)

    im1 = _plot_cm(axes[1], cm_map["SGD OvA(OneVsRest)"], labels_multi, "B) SGD OvA (OneVsRest)")
    im2 = _plot_cm(axes[2], cm_map["SGD OvO(OneVsOne)"], labels_multi, "C) SGD OvO (OneVsOne)")
    fig.colorbar(im2, ax=axes[1:3], fraction=0.02, pad=0.04)

    fig.suptitle("Figura 3 - Modulo 3: Softmax y Estrategias Multiclase", fontsize=13, y=1.02)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig3_modulo3_multiclase_softmax.png", dpi=300, bbox_inches="tight")
    plt.show()
    plt.close(fig)

    artifacts.update({"log_bin":log_bin, "soft_sk":soft_sk, "soft_np":soft_np, "pre_bin":pre_b, "pre_multi":pre_m, "cm_map": cm_map, "softmax_history": hist})
    return res, artifacts
