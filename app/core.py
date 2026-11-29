"""Logic behind the Streamlit app: loading models and data, forecasting, what-if, explanations.

Kept separate from app.py (which only draws the screens) so it can be tested and reused.
Everything uses the same feature code as training (src/preprocess.py).
"""
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
import preprocess as pp  # noqa: E402
import evaluate as ev    # noqa: E402

F, T = pp.FEATURES, pp.TARGET
FIG_DIR = ROOT / "reports" / "figures"

# Models offered in the app, best first. Only those with a saved file are shown.
MODEL_ORDER = ["CatBoost", "XGBoost", "LightGBM", "Random Forest", "Gradient Boosting", "AdaBoost",
               "Decision Tree", "Linear Regression", "PCA + Linear Regression"]
TREE_MODELS = {"CatBoost", "XGBoost", "LightGBM", "Random Forest", "Gradient Boosting", "Decision Tree"}
# Models that accept missing feature values (needed when history has gaps)
NAN_OK = {"CatBoost", "XGBoost", "LightGBM"}

DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]


# --------------------------------------------------------------------------- #
# Loading
# --------------------------------------------------------------------------- #
def check_files():
    """Return a list of missing pieces (empty list = ready)."""
    missing = []
    if not (pp.PROCESSED_DIR / "clean_hourly.csv").exists():
        missing.append("processed data - run: python scripts/preprocess_data.py")
    if not any((ev.MODELS_DIR / f"{ev.slug(m)}.joblib").exists() for m in MODEL_ORDER):
        missing.append("trained models - run: python scripts/run_all.py")
    if not ev.RESULTS_FILE.exists():
        missing.append("results table - run: python scripts/run_all.py")
    return missing


def load_data():
    """History (cleaned hourly series), test features, saved results and predictions."""
    clean = pd.read_csv(pp.PROCESSED_DIR / "clean_hourly.csv", index_col="date_time", parse_dates=True)
    _, _, test = pp.load_splits()
    results = pd.read_csv(ev.RESULTS_FILE).set_index("model")
    val = pd.read_csv(ev.VAL_RESULTS_FILE).set_index("model") if ev.VAL_RESULTS_FILE.exists() else None
    preds = (pd.read_csv(ev.PREDICTIONS_FILE, index_col="date_time", parse_dates=True)
             if ev.PREDICTIONS_FILE.exists() else None)
    return clean, test, results, val, preds


def available_models():
    return [m for m in MODEL_ORDER if (ev.MODELS_DIR / f"{ev.slug(m)}.joblib").exists()]


def load_model(name):
    return joblib.load(ev.MODELS_DIR / f"{ev.slug(name)}.joblib")


# --------------------------------------------------------------------------- #
# Single-hour prediction
# --------------------------------------------------------------------------- #
def features_for(test, timestamp):
    """Feature row for one test hour, or None if that hour is not usable (gap, imputed target)."""
    ts = pd.Timestamp(timestamp)
    return test.loc[[ts], F] if ts in test.index else None


def predict_one(model, X_row):
    return float(np.ravel(model.predict(X_row))[0])


def describe_inputs(X_row):
    """The most meaningful inputs in plain language."""
    r = X_row.iloc[0]
    return {
        "Traffic 1 hour ago": f"{r['lag_1']:,.0f} vehicles/h",
        "Change over the last hour": f"{r['diff_1']:+,.0f}",
        "Same hour yesterday": f"{r['lag_24']:,.0f}",
        "Same hour last week": f"{r['lag_168']:,.0f}",
        "Average of last 24 h": f"{r['roll_mean_24']:,.0f}",
        "Holiday": "yes" if r["is_holiday"] == 1 else "no",
        "Temperature 1 hour ago": f"{r['temp_prev'] - 273.15:.1f} °C",
        "Weather 1 hour ago": next((c for c in pp.WEATHER_CATS if r.get(f"weather_prev_{c}", 0) == 1), "unknown"),
    }


# --------------------------------------------------------------------------- #
# What-if
# --------------------------------------------------------------------------- #
def what_if(X_row, lag_1=None, holiday=None, weather=None, temp_c=None):
    """Copy of the feature row with some inputs changed. Derived features are kept consistent."""
    X = X_row.copy()
    if lag_1 is not None:
        old = X["lag_1"].iloc[0]
        X["lag_1"] = lag_1
        X["diff_1"] = lag_1 - X["lag_2"].iloc[0]
        X["roll_mean_3"] = X["roll_mean_3"].iloc[0] + (lag_1 - old) / 3
        X["roll_mean_24"] = X["roll_mean_24"].iloc[0] + (lag_1 - old) / 24
        X["roll_mean_168"] = X["roll_mean_168"].iloc[0] + (lag_1 - old) / 168
    if holiday is not None:
        X["is_holiday"] = int(holiday)
    if weather is not None:
        for c in pp.WEATHER_CATS:
            X[f"weather_prev_{c}"] = int(c == weather)
    if temp_c is not None:
        X["temp_prev"] = temp_c + 273.15
    return X


# --------------------------------------------------------------------------- #
# Forecast for a whole day
# --------------------------------------------------------------------------- #
def day_one_step(model, test, day):
    """One-hour-ahead predictions for every hour of a day (each uses the real previous hour)."""
    d0 = pd.Timestamp(day).normalize()
    rows = test.loc[d0: d0 + pd.Timedelta(hours=23)]
    if rows.empty:
        return pd.DataFrame()
    return pd.DataFrame({"actual": rows[T], "1-hour-ahead": model.predict(rows[F])}, index=rows.index)


def recursive_forecast(model, clean, start, hours=24):
    """Forecast `hours` ahead from `start` using only data before `start`.

    Each prediction is fed back in as the next hour's lag_1 (and into the rolling means), so
    errors can build up over the horizon. Weather is taken as observed (i.e. assumes a perfect
    weather forecast); it has very little influence on the model.
    """
    start = pd.Timestamp(start)
    hist = clean.loc[start - pd.Timedelta(hours=400): start + pd.Timedelta(hours=hours - 1)].copy()
    actual = hist.loc[start:, T].copy()
    hist.loc[start:, T] = np.nan              # the future is unknown
    hist["target_imputed"] = False
    out = []
    for i in range(hours):
        t = start + pd.Timedelta(hours=i)
        window = hist.loc[t - pd.Timedelta(hours=340): t]
        row = pp.build_features(window).loc[[t], F]
        pred = max(0.0, predict_one(model, row))
        hist.at[t, T] = pred                   # feed the forecast back in
        out.append({"date_time": t, "forecast": pred})
    res = pd.DataFrame(out).set_index("date_time")
    res["actual"] = actual.reindex(res.index)
    return res


def history_has_gaps(clean, start):
    start = pd.Timestamp(start)
    past = clean.loc[start - pd.Timedelta(hours=340): start - pd.Timedelta(hours=1), T]
    return int(past.isna().sum())


# --------------------------------------------------------------------------- #
# Explanation
# --------------------------------------------------------------------------- #
def shap_explanation(model, X_row):
    """SHAP values for one row (tree models only). Returns (shap Explanation, base value)."""
    import shap
    explainer = shap.TreeExplainer(model)
    sv = explainer(X_row)
    return sv, float(np.ravel(sv.base_values)[0])


def top_contributions(sv, X_row, k=6):
    """Largest SHAP pushes as a table, in plain language."""
    vals = pd.Series(np.ravel(sv.values[0]), index=F)
    top = vals.reindex(vals.abs().sort_values(ascending=False).index).head(k)
    return pd.DataFrame({
        "feature": top.index,
        "value": [X_row.iloc[0][f] for f in top.index],
        "push (vehicles/h)": top.round(0).values,
        "effect": np.where(top > 0, "raises prediction", "lowers prediction"),
    })


# --------------------------------------------------------------------------- #
# Model comparison helpers
# --------------------------------------------------------------------------- #
def window_mae(preds, actual, start, end, models):
    s = slice(pd.Timestamp(start), pd.Timestamp(end))
    a = actual.loc[s]
    return pd.Series({m: (preds.loc[a.index, m] - a).abs().mean() for m in models if m in preds}).sort_values()


PRESETS = {
    "A normal week (12-18 Mar)": ("2018-03-12", "2018-03-18 23:00"),
    "April blizzard (12-17 Apr)": ("2018-04-12", "2018-04-17 23:00"),
    "Week of 4 July": ("2018-07-02", "2018-07-08 23:00"),
    "21 May incident": ("2018-05-21 06:00", "2018-05-21 20:00"),
    "January snowstorm (21-23 Jan)": ("2018-01-21", "2018-01-23 23:00"),
}
