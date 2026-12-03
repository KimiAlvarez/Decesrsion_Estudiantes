from __future__ import annotations
import warnings

warnings.filterwarnings("ignore", message=".*sklearn.utils.parallel.delayed.*")
warnings.filterwarnings("ignore", category=UserWarning, module="sklearn.utils.parallel")

from dataclasses import dataclass
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "dataset.csv"
OUTPUT_DIR = ROOT / "outputs"
FIG_DIR = OUTPUT_DIR / "figures"
TABLE_DIR = OUTPUT_DIR / "tables"
RANDOM_STATE = 42
TEST_SIZE = 0.15
VAL_SIZE = 0.15  # of full dataset; train becomes 0.70

# Module 4 stress test
SVM_OVERFIT_GAMMA = 3.0
SVM_OVERFIT_C = 100.0

# Augmentation
JITTER_FACTOR_SIGMA = 0.03
SMOTE_K = 5

# Manual ensemble
PASTING_N_ESTIMATORS = 500

for d in [OUTPUT_DIR, FIG_DIR, TABLE_DIR]:
    d.mkdir(parents=True, exist_ok=True)
