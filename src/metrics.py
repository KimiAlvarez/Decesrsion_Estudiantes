from __future__ import annotations
import numpy as np
import pandas as pd
from sklearn.metrics import (
    mean_absolute_error, mean_squared_error, f1_score, precision_score, recall_score,
    roc_auc_score, accuracy_score, confusion_matrix
)


def regression_metrics(y_true, y_pred) -> dict:
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    return {
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "RMSE": rmse,
    }


def classification_metrics(y_true, y_pred, y_proba=None, positive_label=1) -> dict:
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    out = {
        "Accuracy": float(accuracy_score(y_true, y_pred)),
        "Precision_macro": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "Recall_macro": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "F1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "F1_weighted": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
    }
    labels = np.unique(y_true)
    is_binary_task = set(labels).issubset({0, 1}) and positive_label in {0, 1}
    if len(labels) == 2 and not is_binary_task:
        # binary but not 0/1 encoded; pick second label as positive
        positive_label = labels[-1]
        is_binary_task = True
    if is_binary_task and len(labels) <= 2:
        pos = positive_label if positive_label in labels else labels[-1]
        out["Precision_pos"] = float(precision_score(y_true, y_pred, pos_label=pos, average="binary", zero_division=0))
        out["Recall_pos"] = float(recall_score(y_true, y_pred, pos_label=pos, average="binary", zero_division=0))
        out["F1_pos"] = float(f1_score(y_true, y_pred, pos_label=pos, average="binary", zero_division=0))
        if y_proba is not None:
            try:
                p_arr = np.asarray(y_proba)
                if p_arr.ndim == 2 and p_arr.shape[1] == 2:
                    # assume col 1 corresponds to label 1 when labels {0,1}
                    p = p_arr[:, 1] if pos == 1 else p_arr[:, 0]
                elif p_arr.ndim == 2:
                    p = p_arr[:, int(pos)] if int(pos) < p_arr.shape[1] else p_arr[:, -1]
                else:
                    p = p_arr
                out["ROC_AUC"] = float(roc_auc_score(y_true, p))
            except Exception:
                out["ROC_AUC"] = np.nan
        else:
            out["ROC_AUC"] = np.nan
    else:
        out["Precision_pos"] = np.nan
        out["Recall_pos"] = np.nan
        out["F1_pos"] = np.nan
        if y_proba is not None:
            try:
                p_arr = np.asarray(y_proba)
                classes = np.unique(y_true)
                # If proba has columns matching all classes in dataset, pass labels
                if p_arr.ndim == 2 and p_arr.shape[1] == len(classes):
                    out["ROC_AUC"] = float(roc_auc_score(y_true, p_arr, multi_class="ovr", average="macro", labels=classes))
                elif p_arr.ndim == 2:
                    out["ROC_AUC"] = float(roc_auc_score(y_true, p_arr, multi_class="ovr", average="macro"))
                else:
                    out["ROC_AUC"] = np.nan
            except Exception:
                out["ROC_AUC"] = np.nan
        else:
            out["ROC_AUC"] = np.nan
    return out


def cm(y_true, y_pred):
    return confusion_matrix(y_true, y_pred)
