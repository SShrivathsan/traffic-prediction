"""Analysis B: visualisation of predictions.

Plots actual vs predicted traffic over the test period (2018) at several zoom levels,
plus model comparison charts. Uses the saved predictions; nothing is retrained.

All figures go to reports/figures/viz_*.png

Run:  python scripts/analysis_visualization.py
"""
import matplotlib.dates as mdates

from common import *

BEST = "CatBoost"
preds = pd.read_csv(ev.PREDICTIONS_FILE, index_col="date_time", parse_dates=True)
results = pd.read_csv(ev.RESULTS_FILE).set_index("model")
clean = pd.read_csv(pp.PROCESSED_DIR / "clean_hourly.csv", index_col="date_time", parse_dates=True)
actual = y_te
best = preds[BEST]

COLOURS = {"Actual": "black", "CatBoost": "tab:orange", "Random Forest": "tab:green",
           "Linear Regression": "tab:purple", "Historical average (dow x hour)": "tab:grey",
           "Same hour last week (lag 168)": "tab:blue"}
FAMILY_COLOURS = {"baseline": "lightgrey", "linear": "tab:purple", "pca": "plum",
                  "tree": "tab:green", "forest": "seagreen", "boosting": "tab:orange"}

holiday_days = sorted(set(test.index[test["is_holiday"] == 1].normalize()))
snow_hours = clean.loc[test.index, "weather_main"].eq("Snow")
saved = []


def shade_rush(ax, start, end):
    """Light shading for weekday rush hours (06-09 and 15-18)."""
    for d in pd.date_range(start, end, freq="D"):
        if d.day_of_week < 5:
            for h0, h1 in [(6, 10), (15, 19)]:
                ax.axvspan(d + pd.Timedelta(hours=h0), d + pd.Timedelta(hours=h1),
                           color="gold", alpha=0.15, linewidth=0)


def shade_mask(ax, mask, colour, label):
    """Shade every hour where mask is True (consecutive hours merged)."""
    first = True
    for t in mask.index[mask]:
        ax.axvspan(t, t + pd.Timedelta(hours=1), color=colour, alpha=0.25, linewidth=0,
                   label=label if first else None)
        first = False


def window_plot(start, end, models, title, filename, extra=None):
    s = slice(start, end)
    if actual.loc[s].empty:
        print(f"[skip] no test data for {start}..{end}")
        return
    fig, ax = plt.subplots(figsize=(15, 4.5))
    shade_rush(ax, start, end)
    if extra:
        extra(ax, s)
    ax.plot(actual.loc[s], color="black", linewidth=2.2, label="Actual")
    for m in models:
        if m in preds:
            style = ":" if "lag 168" in m or "average" in m else "-"
            ax.plot(preds.loc[s, m], linestyle=style, linewidth=1.4, color=COLOURS.get(m), label=m)
    mae = (preds.loc[s, BEST] - actual.loc[s]).abs().mean()
    ax.set(title=f"{title}   ({BEST} MAE in this window: {mae:.0f})", ylabel="vehicles per hour")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%a %d %b"))
    ax.legend(loc="upper left", fontsize=8, ncol=3)
    save_fig(filename)
    saved.append(filename)


# --------------------------------------------------------------------------- #
# 1. Whole test period: daily averages and daily error
# --------------------------------------------------------------------------- #
daily_actual = actual.resample("D").mean()
daily_pred = best.resample("D").mean()
daily_mae = (best - actual).abs().resample("D").mean()
snow_days = snow_hours.resample("D").sum()
snow_days = snow_days[snow_days >= 6].index   # days with 6+ snowy hours

fig, axes = plt.subplots(2, 1, figsize=(15, 7), sharex=True, gridspec_kw={"height_ratios": [2, 1]})
axes[0].plot(daily_actual, color="black", linewidth=1.5, label="Actual (daily mean)")
axes[0].plot(daily_pred, color="tab:orange", linewidth=1.2, label=f"{BEST} (daily mean)")
axes[0].set(title=f"Test period 2018: actual vs {BEST}", ylabel="vehicles per hour")
axes[1].bar(daily_mae.index, daily_mae, width=1, color="tab:red", alpha=0.7)
axes[1].axhline(daily_mae.median(), color="black", linestyle="--", linewidth=1,
                label=f"median daily MAE ({daily_mae.median():.0f})")
axes[1].set(title="Daily MAE", ylabel="MAE")
for ax in axes:
    for i, d in enumerate(holiday_days):
        ax.axvline(d, color="tab:blue", alpha=0.6, linewidth=1, label="holiday" if (i == 0 and ax is axes[0]) else None)
    for i, d in enumerate(snow_days):
        ax.axvspan(d, d + pd.Timedelta(days=1), color="tab:cyan", alpha=0.3, linewidth=0,
                   label="snow day (6+ h)" if (i == 0 and ax is axes[0]) else None)
axes[0].legend(fontsize=8, ncol=4, loc="lower right")
axes[1].legend(fontsize=8)
axes[1].xaxis.set_major_formatter(mdates.DateFormatter("%b"))
save_fig("viz_test_period_overview.png")
saved.append("viz_test_period_overview.png")

# --------------------------------------------------------------------------- #
# 2. Zoomed windows
# --------------------------------------------------------------------------- #
compare = [BEST, "Random Forest", "Linear Regression", "Historical average (dow x hour)"]
window_plot("2018-03-12", "2018-03-18 23:00", compare,
            "A normal week (rush hours shaded yellow)", "viz_week_normal.png")

window_plot("2018-04-12", "2018-04-17 23:00", [BEST, "Same hour last week (lag 168)"],
            "April 2018 blizzard (snow hours shaded blue)", "viz_week_blizzard.png",
            extra=lambda ax, s: shade_mask(ax, snow_hours.loc[s], "tab:cyan", "snow"))

window_plot("2018-07-02", "2018-07-08 23:00", [BEST, "Historical average (dow x hour)"],
            "Week of 4 July (holiday shaded blue)", "viz_week_july4.png",
            extra=lambda ax, s: ax.axvspan(pd.Timestamp("2018-07-04"), pd.Timestamp("2018-07-05"),
                                           color="tab:blue", alpha=0.15, label="holiday"))

window_plot("2018-05-21 06:00", "2018-05-21 20:00", [BEST, "Same hour last week (lag 168)"],
            "21 May 2018: one-hour incident at 13:00", "viz_incident_may21.png")

# --------------------------------------------------------------------------- #
# 3. Average daily profile: actual vs predicted, weekday and weekend
# --------------------------------------------------------------------------- #
fig, axes = plt.subplots(1, 2, figsize=(15, 4.5), sharey=True)
for ax, (label, mask) in zip(axes, [("Weekdays (not holidays)", (test.index.day_of_week < 5) & (test["is_holiday"] == 0)),
                                    ("Weekends", test.index.day_of_week >= 5)]):
    hrs = test.index.hour[mask]
    ax.plot(actual[mask].groupby(hrs).mean(), color="black", linewidth=2.2, marker="o", markersize=3, label="Actual")
    for m in [BEST, "Linear Regression", "Historical average (dow x hour)"]:
        ax.plot(preds.loc[mask, m].groupby(hrs).mean(), color=COLOURS[m], label=m)
    q = (preds.loc[mask, BEST] - actual[mask]).abs().groupby(hrs).mean()
    ax2 = ax.twinx()
    ax2.bar(q.index, q, alpha=0.15, color="tab:red", label=f"{BEST} MAE")
    ax2.set_ylim(0, q.max() * 4)
    ax2.set_yticks([])
    ax.set(title=f"Average day, test period - {label}", xlabel="hour", ylabel="vehicles per hour")
    ax.set_xticks(range(0, 24, 2))
axes[0].legend(fontsize=8, loc="upper left")
save_fig("viz_average_day_profile.png")
saved.append("viz_average_day_profile.png")

# --------------------------------------------------------------------------- #
# 4. Where are the errors? Day of week x hour heatmap
# --------------------------------------------------------------------------- #
heat = (best - actual).abs().groupby([test.index.day_of_week, test.index.hour]).mean().unstack()
heat.index = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
fig, ax = plt.subplots(figsize=(15, 4))
sns.heatmap(heat, cmap="Reds", ax=ax, cbar_kws={"label": "MAE (vehicles/hour)"})
ax.set(title=f"{BEST}: MAE by day of week and hour (test set)", xlabel="hour", ylabel="")
save_fig("viz_error_heatmap.png")
saved.append("viz_error_heatmap.png")

# --------------------------------------------------------------------------- #
# 5. Model comparison
# --------------------------------------------------------------------------- #
res = results.sort_values("RMSE")
fig, axes = plt.subplots(1, 2, figsize=(15, 6), sharey=True)
for ax, metric in zip(axes, ["RMSE", "MAE_peak"]):
    colours = [FAMILY_COLOURS.get(f, "grey") for f in res["family"]]
    ax.barh(res.index, res[metric], color=colours)
    for y, v in enumerate(res[metric]):
        ax.text(v, y, f" {v:.0f}", va="center", fontsize=8)
    ax.set(title={"RMSE": "Test RMSE", "MAE_peak": "Test MAE in weekday rush hours"}[metric],
           xlabel="vehicles per hour")
axes[0].invert_yaxis()
handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in FAMILY_COLOURS.values()]
axes[1].legend(handles, FAMILY_COLOURS.keys(), loc="lower right", fontsize=8)
save_fig("viz_model_comparison.png")
saved.append("viz_model_comparison.png")

# Accuracy vs cost
learned = res.dropna(subset=["size_mb"])
fig, axes = plt.subplots(1, 2, figsize=(15, 5), sharey=True)
for ax, (col, label) in zip(axes, [("train_s", "training time (s, log scale)"),
                                   ("size_mb", "model size (MB, log scale)")]):
    for name, r in learned.iterrows():
        ax.scatter(r[col], r["RMSE"], s=60, color=FAMILY_COLOURS.get(r["family"], "grey"))
        ax.annotate(name, (r[col], r["RMSE"]), fontsize=8, xytext=(4, 3), textcoords="offset points")
    ax.set_xscale("log")
    ax.set(xlabel=label, ylabel="test RMSE")
axes[0].set_title("Accuracy vs training time")
axes[1].set_title("Accuracy vs model size")
save_fig("viz_accuracy_vs_cost.png")
saved.append("viz_accuracy_vs_cost.png")

# --------------------------------------------------------------------------- #
# Numbers for figure captions
# --------------------------------------------------------------------------- #
header("NUMBERS FOR THE FIGURE CAPTIONS")
print(f"Test period: {actual.index.min():%Y-%m-%d} to {actual.index.max():%Y-%m-%d}, {len(actual):,} hours")
print(f"Daily MAE: median {daily_mae.median():.0f}, worst {daily_mae.max():.0f} on {daily_mae.idxmax():%a %d %b}")
print(f"Holidays marked: {', '.join(d.strftime('%d %b') for d in holiday_days)}")
print(f"Snow days marked (6+ snowy hours): {', '.join(d.strftime('%d %b') for d in snow_days) or 'none'}")
for label, s in [("Normal week (12-18 Mar)", slice("2018-03-12", "2018-03-18 23:00")),
                 ("Blizzard (12-17 Apr)", slice("2018-04-12", "2018-04-17 23:00")),
                 ("4 July week", slice("2018-07-02", "2018-07-08 23:00"))]:
    if not actual.loc[s].empty:
        row = "  ".join(f"{m.split(' (')[0]} {(preds.loc[s, m] - actual.loc[s]).abs().mean():.0f}"
                        for m in compare + ["Same hour last week (lag 168)"] if m in preds)
        print(f"MAE, {label}: {row}")

print("\nSaved figures:")
for f in saved:
    print(f"  reports/figures/{f}")
