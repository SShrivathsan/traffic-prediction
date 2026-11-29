"""Analysis E: error analysis.

Where and when do the models make mistakes? Uses the saved test-set predictions
(reports/test_predictions.csv), so nothing is retrained.

Error = predicted - actual   (positive = over-prediction, negative = under-prediction)

Run:  python scripts/analysis_errors.py
"""
from common import *

BEST = "CatBoost"
COMPARE = ["CatBoost", "LightGBM", "Random Forest", "Decision Tree", "Linear Regression",
           "Historical average (dow x hour)"]
SHORT = {"Historical average (dow x hour)": "Hist. average", "Linear Regression": "Linear Reg."}

preds = pd.read_csv(ev.PREDICTIONS_FILE, index_col="date_time", parse_dates=True)
COMPARE = [m for m in COMPARE if m in preds.columns]
actual = y_te
err = preds[COMPARE].sub(actual, axis=0)          # signed error per model
abs_err = err.abs()

# Context for each test hour: actual weather at that hour, holiday, calendar
clean = pd.read_csv(pp.PROCESSED_DIR / "clean_hourly.csv", index_col="date_time", parse_dates=True)
ctx = pd.DataFrame(index=test.index)
ctx["hour"] = test.index.hour
ctx["dow"] = test.index.day_of_week
ctx["day_type"] = np.where(test["is_holiday"] == 1, "holiday",
                           np.where(test.index.day_of_week >= 5, "weekend", "weekday"))
ctx["peak"] = ev.peak_mask(test.index)
ctx["weather"] = clean.loc[test.index, "weather_main"]
ctx["rain"] = clean.loc[test.index, "rain_1h"].fillna(0) > 0
ctx["snow"] = clean.loc[test.index, "snow_1h"].fillna(0) > 0
ctx["month"] = test.index.month


def mae_by(key, models=COMPARE, min_hours=1):
    g = abs_err[models].groupby(key)
    out = g.mean()
    out.insert(0, "hours", g.size())
    return out[out["hours"] >= min_hours]


def short(df):
    return df.rename(columns=SHORT)


# --------------------------------------------------------------------------- #
# 1. Overall error distribution
# --------------------------------------------------------------------------- #
header(f"1. ERROR DISTRIBUTION ({BEST}, test set)")
e, a = err[BEST], abs_err[BEST]
print(f"Mean error (bias): {e.mean():+.1f}  -> {'over' if e.mean() > 0 else 'under'}-predicts slightly on average")
print(f"Median |error|: {a.median():.0f},  90th pct: {a.quantile(.9):.0f},  99th pct: {a.quantile(.99):.0f},  max: {a.max():.0f}")
for thr in (250, 500, 1000):
    print(f"Hours with |error| > {thr:>4}: {(a > thr).sum():>5} ({(a > thr).mean():.1%})")

sq = (e ** 2).sort_values(ascending=False)
for share in (0.01, 0.05):
    k = int(len(sq) * share)
    print(f"Worst {share:.0%} of hours ({k}) cause {sq.iloc[:k].sum() / sq.sum():.0%} of the total squared error")

fig, ax = plt.subplots(figsize=(10, 4))
sns.histplot(e, bins=120, ax=ax)
ax.set_xlim(-1500, 1500)
ax.set(title=f"{BEST}: distribution of errors (predicted - actual)", xlabel="error (vehicles/hour)")
save_fig("errors_distribution.png")

# --------------------------------------------------------------------------- #
# 2. By hour of day
# --------------------------------------------------------------------------- #
header("2. MAE BY HOUR OF DAY")
by_hour = mae_by(ctx["hour"])
show(short(by_hour), decimals=0)
bias_hour = err[BEST].groupby(ctx["hour"]).mean()
print(f"\n{BEST} bias by hour (positive = over-predicts):")
print(" ".join(f"{h:02d}:{v:+.0f}" for h, v in bias_hour.items()))

fig, axes = plt.subplots(2, 1, figsize=(12, 7), sharex=True)
short(by_hour.drop(columns="hours")).plot(ax=axes[0], marker="o")
axes[0].set(title="MAE by hour of day (test set)", ylabel="MAE (vehicles/hour)")
axes[0].legend(fontsize=8)
bias_hour.plot(kind="bar", ax=axes[1], color=np.where(bias_hour > 0, "tab:red", "tab:blue"))
axes[1].axhline(0, color="black", linewidth=0.8)
axes[1].set(title=f"{BEST}: average signed error by hour (red = over-predicts)", xlabel="hour", ylabel="mean error")
save_fig("errors_by_hour.png")

# Relative error: MAE as % of average traffic in that hour
rel = (by_hour[BEST] / actual.groupby(ctx["hour"]).mean() * 100)
print(f"\n{BEST} MAE as % of average traffic in that hour:")
print(" ".join(f"{h:02d}:{v:.0f}%" for h, v in rel.items()))

# --------------------------------------------------------------------------- #
# 3. Weekday / weekend / holiday, and day of week
# --------------------------------------------------------------------------- #
header("3. MAE BY DAY TYPE")
show(short(mae_by(ctx["day_type"])), decimals=0)
print("\nBy day of week (0 = Monday):")
show(short(mae_by(ctx["dow"])), decimals=0)
print("\nRush hours (weekday 06-09, 15-18) vs other hours:")
show(short(mae_by(ctx["peak"].map({True: "rush hour", False: "other"}))), decimals=0)

# --------------------------------------------------------------------------- #
# 4. Holidays in the test period
# --------------------------------------------------------------------------- #
header("4. HOLIDAYS IN THE TEST PERIOD (daily MAE)")
daily_abs = abs_err.resample("D").mean()
hol_days = sorted(set(test.index[test["is_holiday"] == 1].normalize()))
if hol_days:
    hol_table = daily_abs.loc[hol_days, COMPARE].copy()
    hol_table.index = [d.strftime("%a %Y-%m-%d") for d in hol_days]
    show(short(hol_table), decimals=0)
    normal_days = daily_abs[~daily_abs.index.isin(hol_days)]
    print(f"\n{BEST}: average daily MAE on holidays {hol_table[BEST].mean():.0f} "
          f"vs other days {normal_days[BEST].mean():.0f}")
else:
    print("No holidays in the test period")

# --------------------------------------------------------------------------- #
# 5. Weather (actual weather at the predicted hour)
# --------------------------------------------------------------------------- #
header("5. MAE BY WEATHER (actual weather at that hour; daytime 07-19 only)")
day = ctx["hour"].between(7, 19)
w = abs_err[day].groupby(ctx.loc[day, "weather"])
w_table = w.mean()[COMPARE]
w_table.insert(0, "hours", w.size())
show(short(w_table[w_table["hours"] >= 20].sort_values(BEST)), decimals=0)
print("\nSnow vs no snow, rain vs no rain (daytime):")
for flag in ["snow", "rain"]:
    g = abs_err.loc[day, BEST].groupby(ctx.loc[day, flag])
    print(f"  {flag:>4}: yes {g.mean().get(True, np.nan):.0f} ({g.size().get(True, 0)} h)   "
          f"no {g.mean().get(False, np.nan):.0f} ({g.size().get(False, 0)} h)")

# --------------------------------------------------------------------------- #
# 6. By traffic level
# --------------------------------------------------------------------------- #
header(f"6. {BEST}: ERROR BY TRAFFIC LEVEL (actual volume)")
bins = [0, 500, 1500, 3000, 4500, 6000, 8000]
level = pd.cut(actual, bins=bins)
lvl = pd.DataFrame({"hours": abs_err[BEST].groupby(level, observed=True).size(),
                    "MAE": abs_err[BEST].groupby(level, observed=True).mean(),
                    "bias": err[BEST].groupby(level, observed=True).mean(),
                    "MAE_%_of_actual": (abs_err[BEST] / actual * 100).groupby(level, observed=True).median()})
show(lvl, decimals=1)

fig, ax = plt.subplots(figsize=(7, 7))
ax.scatter(actual, preds[BEST], s=2, alpha=0.3)
lim = [0, actual.max() * 1.05]
ax.plot(lim, lim, color="red", linewidth=1, label="perfect prediction")
ax.set(xlim=lim, ylim=lim, title=f"{BEST}: predicted vs actual (test set)",
       xlabel="actual (vehicles/hour)", ylabel="predicted (vehicles/hour)")
ax.legend()
save_fig("errors_pred_vs_actual_scatter.png")

# --------------------------------------------------------------------------- #
# 7. Month by month (does the model get worse over time?)
# --------------------------------------------------------------------------- #
header("7. MAE BY MONTH OF THE TEST PERIOD (2018)")
show(short(mae_by(ctx["month"])), decimals=0)

# --------------------------------------------------------------------------- #
# 8. Worst hours and worst days
# --------------------------------------------------------------------------- #
header(f"8. {BEST}: 15 WORST HOURS")
worst = abs_err[BEST].sort_values(ascending=False).head(15).index
wt = pd.DataFrame({
    "when": [t.strftime("%a %Y-%m-%d %H:%M") for t in worst],
    "actual": actual[worst].round(),
    "predicted": preds.loc[worst, BEST].round(),
    "error": err.loc[worst, BEST].round(),
    "lag_1": test.loc[worst, "lag_1"].round(),
    "lag_168": test.loc[worst, "lag_168"].round(),
    "holiday": test.loc[worst, "is_holiday"],
    "weather": ctx.loc[worst, "weather"],
}).set_index("when")
print(wt.to_string())
print(f"\nThese 15 hours fall on {len(set(t.date() for t in worst))} different days")

header(f"{BEST}: 10 WORST DAYS (daily MAE)")
worst_days = daily_abs[BEST].sort_values(ascending=False).head(10)
for d, v in worst_days.items():
    hol = "holiday" if d in hol_days else ""
    print(f"  {d:%a %Y-%m-%d}  MAE {v:6.0f}  {hol}")
print(f"Typical day: median daily MAE {daily_abs[BEST].median():.0f}")

# The largest single error, hour by hour
t_max = abs_err[BEST].idxmax()
window = slice(t_max - pd.Timedelta(hours=5), t_max + pd.Timedelta(hours=6))
header(f"AROUND THE LARGEST ERROR ({t_max:%a %Y-%m-%d %H:%M})")
around = pd.DataFrame({"actual": actual.loc[window], "predicted": preds.loc[window, BEST],
                       "same hour last week": test.loc[window, "lag_168"]}).round()
around.index = around.index.strftime("%H:%M")
print(around.to_string())

fig, ax = plt.subplots(figsize=(12, 4))
d0 = t_max.normalize()
rng_ = slice(d0 - pd.Timedelta(days=1), d0 + pd.Timedelta(days=2) - pd.Timedelta(hours=1))
ax.plot(actual.loc[rng_], color="black", linewidth=2, label="actual")
ax.plot(preds.loc[rng_, BEST], label=BEST)
ax.plot(test.loc[rng_, "lag_168"], linestyle=":", label="same hour last week")
ax.axvline(t_max, color="red", linestyle="--", linewidth=1)
ax.set(title=f"Around the largest error ({t_max:%Y-%m-%d %H:%M})", ylabel="vehicles/hour")
ax.legend()
save_fig("errors_largest_error_window.png")

# --------------------------------------------------------------------------- #
# Save tables
# --------------------------------------------------------------------------- #
by_hour.to_csv(ev.REPORTS_DIR / "errors_by_hour.csv")
wt.to_csv(ev.REPORTS_DIR / "errors_worst_hours.csv")
print("\n[saved] reports/errors_by_hour.csv, reports/errors_worst_hours.csv")
