from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def save_table(df: pd.DataFrame, path: Path) -> None:
    ensure_dir(path.parent)
    df.to_csv(path, index=False)


def save_json(obj, path: Path) -> None:
    ensure_dir(path.parent)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")


def set_plot_style() -> None:
    plt.style.use("seaborn-v0_8-whitegrid")
    plt.rcParams.update({"figure.figsize": (8, 5), "figure.dpi": 120, "axes.titlesize": 11})


def gap(a: float, b: float) -> float:
    return float(abs(a - b))


def print_header(title: str) -> None:
    line = "=" * 80
    print(f"\n{line}\n{title}\n{line}")


def plot_confusion_es(ax, cm, title, labels=("No deserta", "Deserta")):
    """Dibuja una matriz de confusión binaria (filas = realidad, columnas = predicción) con conteos
    y el porcentaje de cada fila; el título incluye la accuracy calculada a partir de la matriz."""
    cm = np.asarray(cm)
    acc = np.trace(cm) / cm.sum()
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(labels))); ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels); ax.set_yticklabels(labels)
    ax.set_xlabel("Predicción del modelo"); ax.set_ylabel("Realidad")
    ax.set_title(f"{title}\nAccuracy = {acc:.3f}")
    ax.grid(False)
    row_pct = cm / cm.sum(axis=1, keepdims=True) * 100
    thr = cm.max() / 2
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, f"{cm[i, j]}\n({row_pct[i, j]:.1f} % de la fila)", ha="center", va="center",
                    color="white" if cm[i, j] > thr else "black", fontsize=9)
    return im
