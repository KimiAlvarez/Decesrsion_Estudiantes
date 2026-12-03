from __future__ import annotations

import argparse
import logging
import os
import time
import warnings

# Debe fijarse antes de importar sklearn/joblib en algunos entornos
os.environ["PYTHONWARNINGS"] = "ignore"
warnings.filterwarnings("ignore")

import matplotlib
matplotlib.use("Agg")

import pandas as pd

from src.config import TABLE_DIR
from src.data_prep import prepare_data
from src.eda import run_eda
from src.feature_ablation import run_feature_ablation
from src.module1_regression import run_regression
from src.module2_augmentation import run_augmentation
from src.module3_classification import run_module3
from src.module4_svm import run_module4
from src.module5_trees import run_module5
from src.module6_report import run_module6
from src.utils import print_header, save_table


def main(eda_only: bool = False, skip_ablation: bool = False) -> None:
    t0 = time.perf_counter()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
    print_header("PROYECTO ML INTEGRAL - STUDENT DROPOUT")

    # Fases 2-3: ingesta automatizada + particion maestra (train/val/test) antes de todo analisis
    bundle = prepare_data()
    map_df = pd.DataFrame([{"key": k, "value": v} for k, v in bundle.mapping.items()])
    save_table(map_df, TABLE_DIR / "schema_mapping.csv")
    print("Schema:", bundle.schema_name)
    print(map_df.to_string(index=False))
    sizes = {k: len(v) for k, v in bundle.split_index.items()}
    print(f"Splits: train={sizes['train']}, val={sizes['val']}, test={sizes['test']}")

    # Fase 3: EDA solo sobre train
    run_eda(bundle)
    if eda_only:
        return
    # Fase 4: valor predictivo de los atributos personalizados (CV sobre train)
    if not skip_ablation:
        run_feature_ablation(bundle)

    # Modelado (preprocesador = ColumnTransformer con transformadores personalizados)
    mod1_res, mod1_models, mod1_art = run_regression(bundle)
    mod2 = run_augmentation(bundle)
    mod3_res, mod3_art = run_module3(bundle)
    mod4_res, mod4_art = run_module4(bundle)
    mod5_res, mod5_art = run_module5(bundle)

    # Candidatos para la curva ROC (binario, test)
    roc_models = [
        ("LogisticRegression", mod3_art["log_bin"], True),
        ("SVM RBF Best", mod4_art["svm_best"], True),
        ("CART Pre-podado", mod5_art["cart_pruned"], False),
        ("Random Forest", mod5_art["rf"], False),
        ("Gradient Boosting", mod5_art["gb"], False),
    ]
    module_results = {
        "module1": mod1_res,
        "module2": mod2["metrics"],
        "module3": mod3_res,
        "module4": mod4_res,
        "module5": mod5_res,
        "roc_models": roc_models,
        "rf_model": mod5_art["rf"],
        "gb_model": mod5_art["gb"],
        "feature_names": mod5_art.get("feature_names"),
    }
    run_module6(bundle, module_results)

    print_header("EJECUCION COMPLETADA")
    print(f"Tiempo total: {time.perf_counter() - t0:.0f} s")
    print("Tablas: outputs/tables | Figuras: outputs/figures | Hallazgos EDA: outputs/eda_hallazgos.md")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Pipeline ML end-to-end: Student Dropout")
    parser.add_argument("--eda-only", action="store_true", help="solo ingesta, particion y EDA")
    parser.add_argument("--skip-ablation", action="store_true", help="omite la ablacion de atributos")
    args = parser.parse_args()
    main(eda_only=args.eda_only, skip_ablation=args.skip_ablation)
