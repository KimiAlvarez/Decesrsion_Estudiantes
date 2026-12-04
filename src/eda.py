"""Fase 3 - Analisis exploratorio (EDA) exclusivamente sobre el conjunto de ENTRENAMIENTO.

La particion train/val/test se hace antes (``data_prep.master_split_indices``). Aqui solo se
leen las filas de ``split_index['train']``: val y test no se tocan, de modo que ningun
hallazgo del EDA (colas pesadas, correlaciones, atributos candidatos) puede contaminarse con
datos de evaluacion (prevencion del Data Snooping Bias).

Salidas:
    outputs/figures/eda_01_distribuciones.png      histogramas + asimetria (colas pesadas)
    outputs/figures/eda_02_outliers.png            boxplots estandarizados (regla 1.5 x IQR)
    outputs/figures/eda_03_correlaciones.png       matriz de correlacion
    outputs/figures/eda_04_relaciones_objetivo.png dispersiones y tasa de desercion por deciles
    outputs/figures/eda_05_categoricas_objetivo.png balance de clases y tasas por grupo
    outputs/figures/eda_06_colas_pesadas_log.png   efecto de log(1+x)
    outputs/tables/eda_*.csv                       tablas de apoyo
    outputs/eda_hallazgos.md                       resumen numerico generado automaticamente
"""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .config import FIG_DIR, OUTPUT_DIR, RANDOM_STATE, TABLE_DIR
from .utils import print_header, save_table, set_plot_style

TARGETS = ("dropout", "final_gpa")
SKEW_THRESHOLD = 1.0
BLUE, RED, GREEN, GREY = "#4C72B0", "#C44E52", "#55A868", "#8C8C8C"


def _train_frame(bundle) -> pd.DataFrame:
    idx = bundle.split_index["train"]
    df = bundle.df.loc[idx].copy()
    return df.drop(columns=[c for c in df.columns if c.lower().endswith("_id")], errors="ignore")


def _continuous_cols(train: pd.DataFrame):
    num = train.select_dtypes("number")
    return [c for c in num.columns if c not in TARGETS and num[c].nunique() > 2]


def _binary_cols(train: pd.DataFrame):
    num = train.select_dtypes("number")
    return [c for c in num.columns if c not in TARGETS and num[c].nunique() <= 2]


def _save(fig, name: str) -> None:
    fig.savefig(FIG_DIR / name, dpi=150, bbox_inches="tight")
    plt.close(fig)


def run_eda(bundle) -> dict:
    print_header("FASE 3: EDA sobre el conjunto de ENTRENAMIENTO")
    set_plot_style()
    train = _train_frame(bundle)
    n = len(train)
    cont, binary = _continuous_cols(train), _binary_cols(train)
    num_all = train[cont + ["final_gpa"]]  # dropout es binaria: no aplica asimetria ni atipicos
    print(f"Filas de train usadas: {n} (val/test excluidos). Continuas: {len(cont)} | binarias: {len(binary)}")

    # ---------- tabla resumen: forma, asimetria, curtosis, outliers ----------
    q1, q3 = num_all.quantile(0.25), num_all.quantile(0.75)
    iqr = q3 - q1
    out_mask = (num_all < q1 - 1.5 * iqr) | (num_all > q3 + 1.5 * iqr)
    summary = num_all.describe().T[["mean", "std", "min", "50%", "max"]].rename(columns={"50%": "median"})
    summary["skew"] = num_all.skew()
    summary["kurtosis"] = num_all.kurt()
    summary["pct_outliers_IQR"] = out_mask.mean() * 100
    summary["heavy_tail"] = summary["skew"].abs() > SKEW_THRESHOLD
    summary = summary.round(3)
    save_table(summary.reset_index().rename(columns={"index": "feature"}), TABLE_DIR / "eda_summary_stats.csv")
    heavy = summary[(summary["heavy_tail"]) & (summary.index.isin(cont))].sort_values("skew", ascending=False)

    # ---------- Fig 1: histogramas ----------
    cols1 = cont + ["final_gpa"]
    ncol = 4
    nrow = int(np.ceil(len(cols1) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(16, 3.1 * nrow))
    for ax, c in zip(axes.ravel(), cols1):
        s = train[c]
        sk = s.skew()
        heavy_flag = abs(sk) > SKEW_THRESHOLD and c in cont
        ax.hist(s, bins=40, color=RED if heavy_flag else (GREEN if c == "final_gpa" else BLUE), alpha=0.85)
        ax.axvline(s.mean(), color="black", lw=1, ls="--", label="media")
        ax.axvline(s.median(), color="orange", lw=1, ls="-", label="mediana")
        ax.set_title(f"{c}  (asimetria={sk:.2f})", fontsize=9, color=RED if heavy_flag else "black")
        ax.tick_params(labelsize=7)
    for ax in axes.ravel()[len(cols1):]:
        ax.axis("off")
    axes.ravel()[0].legend(fontsize=7)
    fig.suptitle(f"EDA 1 - Distribuciones (solo train, n={n}). Rojo = cola pesada (|asimetria| > {SKEW_THRESHOLD:g})",
                 fontsize=12, y=1.0)
    fig.tight_layout()
    _save(fig, "eda_01_distribuciones.png")

    # ---------- Fig 2: outliers ----------
    z = (num_all - num_all.mean()) / num_all.std()
    order = summary["pct_outliers_IQR"].sort_values().index.tolist()
    fig, ax = plt.subplots(figsize=(11, 7))
    positions = range(1, len(order) + 1)
    ax.boxplot([z[c].values for c in order], vert=False, positions=positions, whis=1.5,
               flierprops=dict(marker=".", markersize=2.5, markerfacecolor=RED, markeredgecolor=RED, alpha=0.5),
               boxprops=dict(color=BLUE), medianprops=dict(color="orange"))
    ax.set_yticks(list(positions))
    ax.set_yticklabels(order)
    for i, c in enumerate(order, start=1):
        ax.text(z[c].max() + 0.2, i, f"{summary.loc[c, 'pct_outliers_IQR']:.1f}%", va="center", fontsize=7)
    ax.set_xlabel("valor estandarizado (z-score)")
    ax.set_title("EDA 2 - Valores atipicos (regla 1.5 x IQR); a la derecha, % de atipicos por variable (train)")
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    _save(fig, "eda_02_outliers.png")

    # ---------- Fig 3: correlaciones ----------
    corr_cols = cont + binary + [c for c in TARGETS if c in train.columns]
    corr = train[corr_cols].corr()
    fig, ax = plt.subplots(figsize=(13, 11))
    im = ax.imshow(corr.values, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr_cols))); ax.set_yticks(range(len(corr_cols)))
    ax.set_xticklabels(corr_cols, rotation=90, fontsize=8); ax.set_yticklabels(corr_cols, fontsize=8)
    for i in range(len(corr_cols)):
        for j in range(len(corr_cols)):
            v = corr.values[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=5.5,
                    color="white" if abs(v) > 0.6 else "black")
    fig.colorbar(im, ax=ax, fraction=0.03)
    ax.set_title(f"EDA 3 - Matriz de correlacion de Pearson (solo train, n={n})")
    fig.tight_layout()
    _save(fig, "eda_03_correlaciones.png")
    corr_t = corr[list(TARGETS)].drop(index=list(TARGETS)).round(3)
    corr_t["abs_dropout"] = corr_t["dropout"].abs()
    corr_t = corr_t.sort_values("abs_dropout", ascending=False).drop(columns="abs_dropout")
    save_table(corr_t.reset_index().rename(columns={"index": "feature"}), TABLE_DIR / "eda_corr_target.csv")

    # ---------- Fig 4: relaciones con el objetivo ----------
    rng = np.random.default_rng(RANDOM_STATE)
    samp = train.iloc[rng.choice(n, size=min(2500, n), replace=False)]
    fig, axes = plt.subplots(2, 3, figsize=(16, 9))
    for ax, c in zip(axes[0], ["sem1_gpa", "study_hours_week", "attendance_pct"]):
        for lab, col, nm in [(0, BLUE, "no desertor"), (1, RED, "desertor")]:
            s = samp[samp["dropout"] == lab]
            ax.scatter(s[c], s["final_gpa"], s=7, alpha=0.4, c=col, label=nm)
        r = train[[c, "final_gpa"]].corr().iloc[0, 1]
        ax.set_xlabel(c); ax.set_ylabel("final_gpa"); ax.set_title(f"{c} vs final_gpa (r={r:.2f})", fontsize=10)
    axes[0, 0].legend(fontsize=8, markerscale=2)
    rate_tbl = []
    for ax, c in zip(axes[1], ["study_hours_week", "attendance_pct", "part_time_job_hours"]):
        bins = pd.qcut(train[c], q=10, duplicates="drop")
        g = train.groupby(bins, observed=True)["dropout"].agg(["mean", "size"])
        ax.bar(range(len(g)), g["mean"] * 100, color=RED, alpha=0.8)
        ax.axhline(train["dropout"].mean() * 100, color="black", ls="--", lw=1, label="tasa global")
        ax.set_xticks(range(len(g)))
        ax.set_xticklabels([f"{iv.left:.0f}-{iv.right:.0f}" for iv in g.index], rotation=60, fontsize=7)
        ax.set_ylabel("% desercion"); ax.set_title(f"Tasa de desercion por deciles de {c}", fontsize=10)
        for k, (iv, row) in enumerate(g.iterrows()):
            rate_tbl.append({"feature": c, "decile": k + 1, "range": f"{iv.left:.2f}-{iv.right:.2f}",
                             "dropout_rate_pct": round(row["mean"] * 100, 2), "n": int(row["size"])})
    axes[1, 0].legend(fontsize=8)
    fig.suptitle("EDA 4 - Relaciones con los objetivos (solo train)", fontsize=12, y=1.0)
    fig.tight_layout()
    _save(fig, "eda_04_relaciones_objetivo.png")
    save_table(pd.DataFrame(rate_tbl), TABLE_DIR / "eda_dropout_rate_by_decile.csv")

    # ---------- Fig 5: categoricas, balance y grupos ----------
    fig, axes = plt.subplots(2, 3, figsize=(16, 9))
    vc = train["dropout"].value_counts().sort_index()
    axes[0, 0].bar(["No desertor (0)", "Desertor (1)"], vc.values, color=[BLUE, RED])
    for i, v in enumerate(vc.values):
        axes[0, 0].text(i, v, f"{v}\n({v / n:.1%})", ha="center", va="bottom", fontsize=9)
    axes[0, 0].set_title("Balance de clases en train (desbalance moderado)", fontsize=10)
    axes[0, 0].set_ylim(0, vc.max() * 1.18)
    group_rows = []
    for ax, c in [(axes[0, 1], "program"), (axes[0, 2], "gender")]:
        g = train.groupby(c)["dropout"].agg(["mean", "size"]).sort_values("mean")
        ax.barh(g.index.astype(str), g["mean"] * 100, color=RED, alpha=0.8)
        ax.axvline(train["dropout"].mean() * 100, color="black", ls="--", lw=1)
        for k, (nm, row) in enumerate(g.iterrows()):
            ax.text(row["mean"] * 100 + 0.2, k, f"{row['mean']:.1%} (n={int(row['size'])})", va="center", fontsize=7)
            group_rows.append({"group": c, "value": nm, "dropout_rate_pct": round(row["mean"] * 100, 2), "n": int(row["size"])})
        ax.set_xlim(0, max(30, g["mean"].max() * 100 + 8)); ax.set_title(f"% de desercion por {c}", fontsize=10)
    flags = binary
    width = 0.38
    x = np.arange(len(flags))
    r0 = [train.loc[train[f] == 0, "dropout"].mean() * 100 for f in flags]
    r1 = [train.loc[train[f] == 1, "dropout"].mean() * 100 for f in flags]
    axes[1, 0].bar(x - width / 2, r0, width, label="= 0", color=BLUE)
    axes[1, 0].bar(x + width / 2, r1, width, label="= 1", color=RED)
    axes[1, 0].set_xticks(x); axes[1, 0].set_xticklabels(flags, rotation=20, fontsize=8)
    axes[1, 0].set_ylabel("% desercion"); axes[1, 0].legend(fontsize=8)
    axes[1, 0].set_title("% de desercion segun variables binarias", fontsize=10)
    for f, a, b in zip(flags, r0, r1):
        n1 = int((train[f] == 1).sum())
        group_rows.append({"group": f, "value": "0", "dropout_rate_pct": round(a, 2), "n": int(n - n1)})
        group_rows.append({"group": f, "value": "1", "dropout_rate_pct": round(b, 2), "n": n1})
    for lab, col, nm in [(0, BLUE, "no desertor"), (1, RED, "desertor")]:
        axes[1, 1].hist(train.loc[train["dropout"] == lab, "final_gpa"], bins=35, alpha=0.65, color=col, label=nm)
    axes[1, 1].set_xlabel("final_gpa"); axes[1, 1].legend(fontsize=8)
    axes[1, 1].set_title("final_gpa segun desercion", fontsize=10)
    bins = pd.cut(train["stress_index"], bins=[0, 3, 4, 5, 6, 7, 8, 10])
    g = train.groupby(bins, observed=True)["dropout"].agg(["mean", "size"])
    axes[1, 2].plot(range(len(g)), g["mean"] * 100, marker="o", color=RED)
    axes[1, 2].set_xticks(range(len(g))); axes[1, 2].set_xticklabels([str(i) for i in g.index], rotation=30, fontsize=7)
    axes[1, 2].set_ylabel("% desercion"); axes[1, 2].set_title("% de desercion segun stress_index", fontsize=10)
    fig.suptitle("EDA 5 - Variables categoricas/binarias y objetivo (solo train)", fontsize=12, y=1.0)
    fig.tight_layout()
    _save(fig, "eda_05_categoricas_objetivo.png")
    save_table(pd.DataFrame(group_rows), TABLE_DIR / "eda_dropout_rate_by_group.csv")

    # ---------- Fig 6: efecto de log(1+x) sobre colas pesadas ----------
    skewed = [c for c in heavy.index if train[c].min() >= 0]
    k = max(1, len(skewed))
    fig, axes = plt.subplots(2, k, figsize=(3.4 * k, 6.2), squeeze=False)
    log_skew = {}
    for j, c in enumerate(skewed):
        s = train[c]; ls = np.log1p(s)
        log_skew[c] = float(ls.skew())
        axes[0, j].hist(s, bins=40, color=RED, alpha=0.85)
        axes[0, j].set_title(f"{c}\nasimetria={s.skew():.2f}", fontsize=8)
        axes[1, j].hist(ls, bins=40, color=GREEN, alpha=0.85)
        axes[1, j].set_title(f"log(1+x): asimetria={ls.skew():.2f}", fontsize=8)
        for r in (0, 1):
            axes[r, j].tick_params(labelsize=7)
    axes[0, 0].set_ylabel("original"); axes[1, 0].set_ylabel("log1p")
    fig.suptitle("EDA 6 - Correccion de colas pesadas con log(1+x) (justifica SkewedLogTransformer)", fontsize=11, y=1.0)
    fig.tight_layout()
    _save(fig, "eda_06_colas_pesadas_log.png")

    # ---------- hallazgos en markdown (cifras reproducibles) ----------
    top_d = corr_t.head(6)
    prog = pd.DataFrame([r for r in group_rows if r["group"] == "program"])
    lines = [
        "# Hallazgos del EDA (generado automaticamente, solo conjunto de entrenamiento)",
        "",
        f"- Filas de entrenamiento: **{n}** | desercion: **{train['dropout'].mean():.1%}** | nulos: **{int(train.isna().sum().sum())}**.",
        f"- Variables continuas: {len(cont)}; binarias: {len(binary)}; categoricas: program, gender.",
        "",
        f"## Colas pesadas (|asimetria| > {SKEW_THRESHOLD:g}, continuas)",
        *[f"- `{c}`: asimetria {r['skew']:.2f} -> {log_skew.get(c, float('nan')):.2f} tras log(1+x); atipicos IQR {r['pct_outliers_IQR']:.1f}%"
          for c, r in heavy.iterrows()],
        "",
        "## Mayor correlacion lineal con la desercion (Pearson, train)",
        *[f"- `{c}`: r(dropout)={r['dropout']:.3f} | r(final_gpa)={r['final_gpa']:.3f}" for c, r in top_d.iterrows()],
        "",
        "## Desercion por grupo",
        f"- Programas: de {prog['dropout_rate_pct'].min():.1f}% a {prog['dropout_rate_pct'].max():.1f}% (tasa global {train['dropout'].mean() * 100:.1f}%).",
        *[f"- `{f}`: {a:.1f}% (=0) vs {b:.1f}% (=1)" for f, a, b in zip(flags, r0, r1)],
        "",
        "## Atipicos (regla 1.5 x IQR) - top 5",
        *[f"- `{c}`: {v:.1f}%" for c, v in summary["pct_outliers_IQR"].sort_values(ascending=False).head(5).items()],
    ]
    (OUTPUT_DIR / "eda_hallazgos.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return {"summary": summary, "corr_target": corr_t, "heavy_tail": heavy, "n_train": n}
