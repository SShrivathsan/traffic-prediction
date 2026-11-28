"""Shared evaluation helpers: metrics, tuning on the validation set, timing, model size, results table.

Used by every model notebook so all models are compared with exactly the same metrics.
"""
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import ParameterGrid

ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"
RESULTS_FILE = REPORTS_DIR / "results.csv"
VAL_RESULTS_FILE = REPORTS_DIR / "val_results.csv"
PREDICTIONS_FILE = REPORTS_DIR / "test_predictions.csv"


# --------------------------------------------------------------------------- #
# Metrics
# --------------------------------------------------------------------------- #
def peak_mask(index):
    """Weekday rush hours: 06:00–09:00 and 15:00–18:00, Monday–Friday."""
    hour = index.hour
    weekday = index.day_of_week < 5
    return weekday & (((hour >= 6) & (hour <= 9)) | ((hour >= 15) & (hour <= 18)))


def smape(y_true, y_pred):
    """Symmetric MAPE (%). Unlike MAPE it does not explode when actual traffic is near zero at night."""
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    denom = (np.abs(y_true) + np.abs(y_pred)) / 2
    ratio = np.where(denom == 0, 0.0, np.abs(y_true - y_pred) / np.where(denom == 0, 1, denom))
    return 100 * ratio.mean()


def metrics(y_true, y_pred):
    """MAE, RMSE, sMAPE, R², plus MAE during weekday rush hours."""
    y_true = pd.Series(y_true)
    y_pred = pd.Series(np.asarray(y_pred), index=y_true.index)
    peak = peak_mask(y_true.index)
    return {
        "MAE": mean_absolute_error(y_true, y_pred),
        "RMSE": np.sqrt(mean_squared_error(y_true, y_pred)),
        "sMAPE_%": smape(y_true, y_pred),
        "R2": r2_score(y_true, y_pred),
        "MAE_peak": mean_absolute_error(y_true[peak], y_pred[peak]),
    }


# --------------------------------------------------------------------------- #
# Tuning on the validation set
# --------------------------------------------------------------------------- #
def tune(model, grid, X_train, y_train, X_val, y_val, metric="RMSE", verbose=True):
    """Fit one model per parameter combination on train, score on validation.

    We use the fixed chronological validation period instead of random K-fold CV,
    because shuffled folds would let the model train on the future.
    Returns (table of all results sorted by `metric`, best params dict).
    """
    rows = []
    combos = list(ParameterGrid(grid))
    for i, params in enumerate(combos, 1):
        m = clone(model).set_params(**params)
        t0 = time.perf_counter()
        m.fit(X_train, y_train)
        fit_s = time.perf_counter() - t0
        scores = metrics(y_val, m.predict(X_val))
        rows.append({**params, **scores, "fit_s": fit_s})
        if verbose:
            print(f"[{i}/{len(combos)}] {params} -> {metric} {scores[metric]:.1f}")
    table = pd.DataFrame(rows).sort_values(metric).reset_index(drop=True)
    best = {k: table.loc[0, k] for k in grid}
    # pandas turns None into NaN and ints into floats; restore the original types
    for k in best:
        options = list(grid[k])
        best[k] = next(o for o in options if (o is None and pd.isna(best[k])) or o == best[k])
    return table, best


# --------------------------------------------------------------------------- #
# Final fit, timing, size
# --------------------------------------------------------------------------- #
def final_fit_and_test(name, model, X_trval, y_trval, X_test, y_test, family, params=None):
    """Refit on train+validation, evaluate once on test, measure cost, save the model.

    Returns (results row dict, test predictions Series).
    """
    t0 = time.perf_counter()
    model.fit(X_trval, y_trval)
    fit_s = time.perf_counter() - t0

    t0 = time.perf_counter()
    pred = model.predict(X_test)
    predict_s = time.perf_counter() - t0

    # Latency for a single prediction (what the UI does), averaged over 50 calls
    one_row = X_test.iloc[[0]]
    t0 = time.perf_counter()
    for _ in range(50):
        model.predict(one_row)
    single_ms = (time.perf_counter() - t0) / 50 * 1000

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    path = MODELS_DIR / f"{slug(name)}.joblib"
    joblib.dump(model, path, compress=3)
    size_mb = path.stat().st_size / 1e6

    row = {"model": name, "family": family, **metrics(y_test, pred),
           "train_s": fit_s, "predict_ms_per_1k": predict_s / len(X_test) * 1e6,
           "single_pred_ms": single_ms, "size_mb": size_mb,
           "params": str(params or {})}
    return row, pd.Series(pred, index=y_test.index, name=name)


def slug(name):
    return "".join(c.lower() if c.isalnum() else "_" for c in name).strip("_")


# --------------------------------------------------------------------------- #
# Shared results table and predictions (updated by every model notebook)
# --------------------------------------------------------------------------- #
def save_results(rows, path=RESULTS_FILE):
    """Insert or replace rows (by model name) in a results CSV (test results by default)."""
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    new = pd.DataFrame(rows)
    if path.exists():
        old = pd.read_csv(path)
        new = pd.concat([old[~old["model"].isin(new["model"])], new], ignore_index=True)
    new.to_csv(path, index=False)
    return new


def save_val_results(rows):
    return save_results(rows, VAL_RESULTS_FILE)


def save_predictions(preds):
    """Add or replace prediction columns in reports/test_predictions.csv."""
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    new = pd.concat(preds, axis=1)
    if PREDICTIONS_FILE.exists():
        old = pd.read_csv(PREDICTIONS_FILE, index_col="date_time", parse_dates=True)
        old = old.drop(columns=[c for c in new.columns if c in old.columns])
        new = old.join(new, how="outer")
    new.to_csv(PREDICTIONS_FILE, index_label="date_time")
    return new
