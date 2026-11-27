"""Cleaning, feature engineering and chronological splitting.

Every decision here comes from the EDA (notebooks/01_eda.ipynb). The model
notebooks and the UI import these functions, so features are always built the
same way.

Forecasting setup: predict traffic_volume for hour t using only information
available at the end of hour t-1 (one-hour-ahead forecast).
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RAW_FILE = ROOT / "data" / "raw" / "metro_interstate_traffic_volume.csv"
PROCESSED_DIR = ROOT / "data" / "processed"

TARGET = "traffic_volume"

# EDA: 10-month gap from 2014-08-08 to 2015-06-11. Use only the continuous data after it.
START = "2015-06-12 00:00"

# Chronological split boundaries (inclusive ends)
TRAIN_END = "2017-06-30 23:00"
VAL_END = "2017-12-31 23:00"
# test = everything after VAL_END (Jan–Sep 2018)

MAX_FILL_GAP = 3            # interpolate gaps of up to this many hours; leave longer gaps missing
OUTAGE_THRESHOLD = 100      # daytime readings below this on non-holidays are treated as outages
RARE_WEATHER = {"Smoke": "Other", "Squall": "Other"}
WEATHER_CATS = ["Clear", "Clouds", "Rain", "Drizzle", "Mist", "Haze", "Fog",
                "Snow", "Thunderstorm", "Other"]

LAGS = [1, 2, 3, 24, 168]
ROLL_WINDOWS = [3, 24, 168]


# --------------------------------------------------------------------------- #
# Cleaning
# --------------------------------------------------------------------------- #
def load_raw(path=RAW_FILE):
    df = pd.read_csv(path)
    df["date_time"] = pd.to_datetime(df["date_time"])
    return df.sort_values("date_time").reset_index(drop=True)


def holiday_dates(df):
    """Dates labelled as holidays. The label is only on the midnight row, so collect the dates."""
    labelled = df[df["holiday"].notna() & (df["holiday"] != "None")]
    return set(labelled["date_time"].dt.date)


def fill_short_gaps(s, max_gap, method="interpolate"):
    """Fill runs of missing values no longer than max_gap; leave longer runs missing.

    (pandas' own `limit=` would also fill the first few hours of a long gap, which we do not want.)
    """
    isna = s.isna()
    run_id = (isna != isna.shift()).cumsum()
    run_len = isna.groupby(run_id).transform("sum")
    short = isna & (run_len <= max_gap)
    if method == "interpolate":
        filled = s.interpolate(method="time", limit_area="inside")
    else:
        filled = s.ffill()
    return s.where(~short, filled)


def clean(df, start=START, verbose=True):
    """Return a regular hourly series (one row per hour) with known errors fixed.

    Adds `target_imputed` (True where traffic_volume was interpolated). Those rows
    may be used inside lag features but are never used as training/evaluation targets.
    """
    log = {}
    hol_dates = holiday_dates(df)

    # 1. One row per hour (duplicates differ only in weather labels)
    log["rows_raw"] = len(df)
    df = df.drop_duplicates(subset="date_time", keep="first")
    log["rows_after_dedup"] = len(df)

    # 2. Keep only the period after the 10-month gap
    df = df[df["date_time"] >= start].set_index("date_time")
    log["rows_after_cut"] = len(df)

    # 3. Physically impossible weather -> missing
    log["bad_temp"] = int((df["temp"] == 0).sum())
    log["bad_rain"] = int((df["rain_1h"] > 100).sum())
    df.loc[df["temp"] == 0, "temp"] = np.nan
    df.loc[df["rain_1h"] > 100, "rain_1h"] = np.nan

    # 4. Sensor outages: near-zero daytime traffic on a non-holiday -> missing
    is_hol = pd.Series(df.index.date, index=df.index).isin(hol_dates)
    outage = (df[TARGET] < OUTAGE_THRESHOLD) & df.index.hour.isin(range(7, 20)) & ~is_hol
    log["outage_hours"] = int(outage.sum())
    df[TARGET] = df[TARGET].astype(float)
    df.loc[outage, TARGET] = np.nan

    # 5. Regular hourly grid: missing hours become rows of NaN
    full = pd.date_range(df.index.min(), df.index.max(), freq="h", name="date_time")
    df = df.reindex(full)
    log["hours_in_grid"] = len(df)
    log["missing_target_before_fill"] = int(df[TARGET].isna().sum())

    # 6. Fill short gaps only
    df["target_imputed"] = df[TARGET].isna()
    df[TARGET] = fill_short_gaps(df[TARGET], MAX_FILL_GAP)
    df["target_imputed"] &= df[TARGET].notna()
    for col in ["temp", "rain_1h", "snow_1h", "clouds_all"]:
        df[col] = fill_short_gaps(df[col], MAX_FILL_GAP)
    df["weather_main"] = fill_short_gaps(df["weather_main"], MAX_FILL_GAP, method="ffill")
    log["target_imputed"] = int(df["target_imputed"].sum())
    log["missing_target_after_fill"] = int(df[TARGET].isna().sum())

    # 7. Holiday flag for the whole day; group rare weather types
    df["is_holiday"] = pd.Series(df.index.date, index=df.index).isin(hol_dates).astype(int)
    df["weather_main"] = df["weather_main"].replace(RARE_WEATHER)

    df = df.drop(columns=["holiday", "weather_description"])
    if verbose:
        for k, v in log.items():
            print(f"{k:>28}: {v:,}")
    return df


# --------------------------------------------------------------------------- #
# Features (past data only)
# --------------------------------------------------------------------------- #
FEATURE_GROUPS = {
    "lags": [f"lag_{k}" for k in LAGS] + ["diff_1"],
    "rolling": [f"roll_mean_{w}" for w in ROLL_WINDOWS] + ["roll_std_24"],
    "calendar": ["hour", "day_of_week", "month", "is_weekend", "is_holiday",
                 "hour_sin", "hour_cos", "dow_sin", "dow_cos"],
    "weather": ["temp_prev", "rain_prev", "snow_prev", "clouds_prev"]
               + [f"weather_prev_{c}" for c in WEATHER_CATS],
}
FEATURES = [f for group in FEATURE_GROUPS.values() for f in group]


def build_features(df):
    """Add features for predicting hour t. Everything except calendar/holiday uses hours <= t-1.

    Calendar and holiday values for hour t are known in advance, so they are allowed.
    Weather is taken from hour t-1 (last observed), because the actual weather at t is
    not known when the forecast is made.
    """
    out = df.copy()
    y = out[TARGET]
    idx = out.index

    # Lags: the value k hours ago
    for k in LAGS:
        out[f"lag_{k}"] = y.shift(k)
    out["diff_1"] = y.shift(1) - y.shift(2)  # recent trend

    # Rolling statistics over the hours *before* t (shift(1) excludes the current hour)
    past = y.shift(1)
    for w in ROLL_WINDOWS:
        out[f"roll_mean_{w}"] = past.rolling(w, min_periods=w).mean()
    out["roll_std_24"] = past.rolling(24, min_periods=24).std()

    # Calendar
    out["hour"] = idx.hour
    out["day_of_week"] = idx.day_of_week
    out["month"] = idx.month
    out["is_weekend"] = (idx.day_of_week >= 5).astype(int)
    out["hour_sin"] = np.sin(2 * np.pi * idx.hour / 24)
    out["hour_cos"] = np.cos(2 * np.pi * idx.hour / 24)
    out["dow_sin"] = np.sin(2 * np.pi * idx.day_of_week / 7)
    out["dow_cos"] = np.cos(2 * np.pi * idx.day_of_week / 7)

    # Weather from the previous hour
    out["temp_prev"] = out["temp"].shift(1)
    out["rain_prev"] = out["rain_1h"].shift(1)
    out["snow_prev"] = out["snow_1h"].shift(1)
    out["clouds_prev"] = out["clouds_all"].shift(1)
    prev_weather = out["weather_main"].shift(1)
    for c in WEATHER_CATS:
        out[f"weather_prev_{c}"] = (prev_weather == c).astype(int)

    return out


def model_ready(feat_df):
    """Rows usable for training/evaluation: real (not imputed) target and complete features."""
    ok = feat_df[TARGET].notna() & ~feat_df["target_imputed"] & feat_df[FEATURES].notna().all(axis=1)
    return feat_df.loc[ok, FEATURES + [TARGET]]


def split(data):
    train = data.loc[:TRAIN_END]
    val = data.loc[pd.Timestamp(TRAIN_END) + pd.Timedelta(hours=1):VAL_END]
    test = data.loc[pd.Timestamp(VAL_END) + pd.Timedelta(hours=1):]
    return train, val, test


def load_splits():
    """Load the saved splits (run notebooks/02_preprocessing.ipynb first)."""
    parts = []
    for name in ["train", "val", "test"]:
        part = pd.read_csv(PROCESSED_DIR / f"{name}.csv", index_col="date_time", parse_dates=True)
        parts.append(part)
    return tuple(parts)
