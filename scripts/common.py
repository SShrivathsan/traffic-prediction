"""Shared setup for the model scripts: paths, data splits, printing.

Every script in scripts/ starts with `from common import *`.
Run scripts from the project folder, e.g.  python scripts/train_baselines.py
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # save plots to files instead of opening windows
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
import preprocess as pp  # noqa: E402
import evaluate as ev    # noqa: E402

sns.set_theme(style="whitegrid")
FIG = ROOT / "reports" / "figures"
FIG.mkdir(parents=True, exist_ok=True)
pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 20)

F, T = pp.FEATURES, pp.TARGET

if not (pp.PROCESSED_DIR / "train.csv").exists():
    sys.exit("Processed data not found. Run notebooks/02_preprocessing.ipynb first.")

train, val, test = pp.load_splits()
trval = pd.concat([train, val])
X_tr, y_tr = train[F], train[T]
X_va, y_va = val[F], val[T]
X_trval, y_trval = trval[F], trval[T]
X_te, y_te = test[F], test[T]


def header(title):
    print("\n" + "=" * 70 + f"\n{title}\n" + "=" * 70)


def show(df, cols=None, decimals=2):
    """Print a table without pandas cutting columns."""
    if cols:
        df = df[[c for c in cols if c in df.columns]]
    print(df.round(decimals).to_string())


def save_fig(name):
    plt.tight_layout()
    plt.savefig(FIG / name, dpi=150)
    plt.close()
    print(f"[saved figure] reports/figures/{name}")


TEST_COLS = ["MAE", "RMSE", "sMAPE_%", "R2", "MAE_peak", "train_s", "size_mb", "single_pred_ms"]
VAL_COLS = ["MAE", "RMSE", "sMAPE_%", "R2", "MAE_peak"]
