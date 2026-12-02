"""Traffic Prediction - interactive app.

Run from the project folder:   streamlit run app/app.py

Uses the trained models in models/ and the outputs in reports/ (run scripts/run_all.py first).
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

import core

st.set_page_config(page_title="I-94 Traffic Prediction", page_icon="🚗", layout="wide")

# --------------------------------------------------------------------------- #
# Setup
# --------------------------------------------------------------------------- #
missing = core.check_files()
if missing:
    st.error("The app needs outputs that have not been generated yet:")
    for m in missing:
        st.write(f"- {m}")
    st.stop()


@st.cache_data
def get_data():
    return core.load_data()


@st.cache_resource
def get_model(name):
    return core.load_model(name)


clean, test, results, val_results, preds = get_data()
MODELS = core.available_models()
TEST_START, TEST_END = test.index.min(), test.index.max()

st.sidebar.title("🚗 I-94 Traffic Prediction")
st.sidebar.caption("One-hour-ahead forecasts of westbound I-94 traffic volume "
                   "(MN DoT station 301, Minneapolis–St Paul).")
model_name = st.sidebar.selectbox("Model", MODELS, index=0,
                                  help="Models are listed best first (by test RMSE).")
model = get_model(model_name)
if model_name in results.index:
    r = results.loc[model_name]
    st.sidebar.metric("Test MAE", f"{r['MAE']:.0f} veh/h")
    st.sidebar.metric("Test RMSE", f"{r['RMSE']:.0f} veh/h")
    st.sidebar.metric("Test R²", f"{r['R2']:.3f}")
st.sidebar.divider()
st.sidebar.caption(f"Test period: {TEST_START:%d %b %Y} – {TEST_END:%d %b %Y}. "
                   "The models never saw this data during training or tuning.")

tabs = st.tabs(["🔮 Predict an hour", "📅 Forecast a day", "📈 Explore 2018",
                "🏆 Compare models", "🔍 Insights", "ℹ️ About"])

# --------------------------------------------------------------------------- #
# 1. Predict one hour
# --------------------------------------------------------------------------- #
with tabs[0]:
    st.header("Predict traffic for one hour")
    c1, c2 = st.columns(2)
    day = c1.date_input("Date", value=pd.Timestamp("2018-03-13").date(),
                        min_value=TEST_START.date(), max_value=TEST_END.date(), key="p_day")
    hour = c2.selectbox("Hour", range(24), index=8, format_func=lambda h: f"{h:02d}:00", key="p_hour")
    ts = pd.Timestamp(day) + pd.Timedelta(hours=hour)
    X = core.features_for(test, ts)

    if X is None:
        st.warning("This hour can't be predicted: the sensor data is missing or was interpolated "
                   "around this time. Try another hour.")
    else:
        pred = core.predict_one(model, X)
        actual = float(test.at[ts, core.T])
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Predicted", f"{pred:,.0f} veh/h")
        m2.metric("Actual", f"{actual:,.0f} veh/h")
        m3.metric("Error", f"{pred - actual:+,.0f}",
                  help="Predicted minus actual. Positive = over-prediction.")
        m4.metric("When", f"{ts:%a %d %b, %H:%M}")

        left, right = st.columns([3, 2])
        with left:
            st.subheader("Last 48 hours and the prediction")
            past = clean.loc[ts - pd.Timedelta(hours=48): ts, core.T].rename("actual").to_frame()
            past["prediction"] = np.nan
            past.loc[ts, "prediction"] = pred
            past["same hour last week"] = clean[core.T].shift(168).reindex(past.index)
            st.line_chart(past, height=300)
        with right:
            st.subheader("What the model knew")
            st.table(pd.Series(core.describe_inputs(X), name="value"))

        st.subheader("Why this prediction?")
        if model_name in core.TREE_MODELS:
            try:
                sv, base = core.shap_explanation(model, X)
                contrib = core.top_contributions(sv, X)
                cl, cr = st.columns([3, 2])
                with cl:
                    import shap
                    plt.figure()
                    shap.plots.waterfall(sv[0], max_display=10, show=False)
                    st.pyplot(plt.gcf(), clear_figure=True)
                with cr:
                    st.write(f"The model starts from the average prediction, **{base:,.0f}**, "
                             "and each feature pushes it up or down:")
                    st.dataframe(contrib, hide_index=True, width="stretch")
                    up = contrib[contrib["push (vehicles/h)"] > 0]["feature"].head(2).tolist()
                    down = contrib[contrib["push (vehicles/h)"] < 0]["feature"].head(2).tolist()
                    st.caption(f"Biggest upward pushes: {', '.join(up) or 'none'}. "
                               f"Biggest downward pushes: {', '.join(down) or 'none'}.")
            except Exception as e:  # noqa: BLE001
                st.info(f"SHAP explanation unavailable for this model ({type(e).__name__}).")
        else:
            st.info("SHAP explanations are shown for tree-based models. Pick CatBoost, XGBoost, "
                    "LightGBM, Random Forest or Decision Tree in the sidebar.")

        with st.expander("🧪 What if...? Change the inputs and see how the prediction reacts"):
            w1, w2, w3, w4 = st.columns(4)
            new_lag1 = w1.slider("Traffic 1 hour ago", 0, 7500, int(X["lag_1"].iloc[0]), step=50)
            new_hol = w2.checkbox("It's a holiday", value=bool(X["is_holiday"].iloc[0]))
            cur_weather = core.describe_inputs(X)["Weather 1 hour ago"]
            new_weather = w3.selectbox("Weather 1 hour ago", core.pp.WEATHER_CATS,
                                       index=core.pp.WEATHER_CATS.index(cur_weather)
                                       if cur_weather in core.pp.WEATHER_CATS else 0)
            new_temp = w4.slider("Temperature 1 hour ago (°C)", -30, 40,
                                 int(round(X["temp_prev"].iloc[0] - 273.15)))
            X2 = core.what_if(X, lag_1=new_lag1, holiday=new_hol, weather=new_weather, temp_c=new_temp)
            pred2 = core.predict_one(model, X2)
            st.metric("New prediction", f"{pred2:,.0f} veh/h", delta=f"{pred2 - pred:+,.0f} vs original")
            st.caption("Changing 'traffic 1 hour ago' also updates the features derived from it "
                       "(recent change and rolling averages). Weather and holiday usually have small effects; "
                       "recent traffic dominates, as the explainability analysis found.")

# --------------------------------------------------------------------------- #
# 2. Forecast a day
# --------------------------------------------------------------------------- #
with tabs[1]:
    st.header("Forecast a whole day")
    mode = st.radio("Forecast type", [
        "1-hour-ahead, hour by hour (each prediction uses the real previous hour)",
        "24-hour forecast from a start time (no future data: predictions are fed back in)"])
    c1, c2 = st.columns(2)
    fday = c1.date_input("Date", value=pd.Timestamp("2018-07-04").date(),
                         min_value=TEST_START.date(), max_value=(TEST_END - pd.Timedelta(days=1)).date(),
                         key="f_day")

    if mode.startswith("1-hour"):
        res = core.day_one_step(model, test, fday)
        if res.empty:
            st.warning("No usable hours on this day.")
        else:
            st.line_chart(res, height=350)
            err = (res["1-hour-ahead"] - res["actual"]).abs()
            st.metric("MAE for this day", f"{err.mean():.0f} veh/h",
                      help=f"Median day in 2018 for CatBoost: about 131.")
            st.caption(f"{len(res)} of 24 hours available. This is how the model is meant to be used: "
                       "every hour, predict the next hour using the latest measurement.")
    else:
        start_hour = c2.selectbox("Start hour", range(24), index=0, format_func=lambda h: f"{h:02d}:00")
        start = pd.Timestamp(fday) + pd.Timedelta(hours=start_hour)
        gaps = core.history_has_gaps(clean, start)
        if gaps and model_name not in core.NAN_OK:
            st.warning(f"The two weeks before this start time have {gaps} missing hours, which "
                       f"{model_name} can't handle. Choose CatBoost, XGBoost or LightGBM, or another date.")
        else:
            with st.spinner("Forecasting 24 hours, one step at a time..."):
                rf = core.recursive_forecast(model, clean, start, hours=24)
            one = core.day_one_step(model, test, fday)
            chart = rf.copy()
            if not one.empty and start_hour == 0:
                chart["1-hour-ahead"] = one["1-hour-ahead"].reindex(chart.index)
            st.line_chart(chart, height=350)
            e = (rf["forecast"] - rf["actual"]).abs()
            k1, k2, k3 = st.columns(3)
            k1.metric("MAE, hours 1–6", f"{e.iloc[:6].mean():.0f}")
            k2.metric("MAE, hours 7–12", f"{e.iloc[6:12].mean():.0f}")
            k3.metric("MAE, hours 13–24", f"{e.iloc[12:].mean():.0f}")
            st.caption("The model was trained for 1-hour-ahead forecasts. Here each forecast becomes the "
                       "next hour's 'traffic 1 hour ago', so errors can build up with the horizon. "
                       "Weather is taken as observed (a perfect weather forecast is assumed).")

# --------------------------------------------------------------------------- #
# 3. Explore the test period
# --------------------------------------------------------------------------- #
with tabs[2]:
    st.header("Explore predictions across 2018")
    if preds is None:
        st.info("Run the training scripts to create reports/test_predictions.csv.")
    else:
        pick = st.selectbox("Jump to", ["Custom range"] + list(core.PRESETS))
        if pick == "Custom range":
            c1, c2 = st.columns(2)
            a = c1.date_input("From", value=pd.Timestamp("2018-03-12").date(),
                              min_value=TEST_START.date(), max_value=TEST_END.date(), key="e_from")
            b = c2.date_input("To", value=pd.Timestamp("2018-03-18").date(),
                              min_value=TEST_START.date(), max_value=TEST_END.date(), key="e_to")
            start, end = pd.Timestamp(a), pd.Timestamp(b) + pd.Timedelta(hours=23)
        else:
            start, end = map(pd.Timestamp, core.PRESETS[pick])
        default = [m for m in ["CatBoost", "Linear Regression", "Historical average (dow x hour)"] if m in preds]
        chosen = st.multiselect("Models to show", list(preds.columns), default=default)
        window = test.loc[start:end, [core.T]].rename(columns={core.T: "Actual"})
        if window.empty:
            st.warning("No test data in this range.")
        else:
            for m in chosen:
                window[m] = preds.loc[window.index, m]
            st.line_chart(window, height=380)
            mae = core.window_mae(preds, test[core.T], start, end, chosen)
            st.subheader("MAE in this window")
            st.bar_chart(mae.rename("MAE (veh/h)"), horizontal=True, height=60 + 35 * len(mae))

# --------------------------------------------------------------------------- #
# 4. Compare models
# --------------------------------------------------------------------------- #
with tabs[3]:
    st.header("Benchmark results")
    st.write("All models use the same features, chronological split and metrics. Hyperparameters "
             "were tuned on validation (Jul–Dec 2017); scores below are on the untouched test set (Jan–Sep 2018).")
    cols = ["family", "MAE", "RMSE", "sMAPE_%", "R2", "MAE_peak", "train_s", "size_mb", "single_pred_ms"]
    table = results[[c for c in cols if c in results]].sort_values("RMSE")
    st.dataframe(table.style.format({"MAE": "{:.1f}", "RMSE": "{:.1f}", "sMAPE_%": "{:.1f}", "R2": "{:.3f}",
                                     "MAE_peak": "{:.1f}", "train_s": "{:.2f}", "size_mb": "{:.2f}",
                                     "single_pred_ms": "{:.1f}"}, na_rep="—")
                 .highlight_min(subset=["MAE", "RMSE", "MAE_peak"],
                                props="background-color: #2e7d32; color: white; font-weight: bold"),
                 width="stretch")
    st.caption("MAE_peak = MAE in weekday rush hours (06–09, 15–18). train_s = training time on train+validation. "
               "single_pred_ms = time to predict one hour.")
    c1, c2 = st.columns(2)
    c1.subheader("Test RMSE (lower is better)")
    c1.bar_chart(table["RMSE"], horizontal=True, height=420)
    if val_results is not None:
        c2.subheader("Validation vs test RMSE")
        both = pd.DataFrame({"validation": val_results["RMSE"], "test": results["RMSE"]}).dropna()
        c2.bar_chart(both.sort_values("test"), horizontal=True, height=420, stack=False)
    for f, cap in [("viz_accuracy_vs_cost.png", "Accuracy vs training time and model size")]:
        if (core.FIG_DIR / f).exists():
            st.image(str(core.FIG_DIR / f), caption=cap)

# --------------------------------------------------------------------------- #
# 5. Insights
# --------------------------------------------------------------------------- #
with tabs[4]:
    st.header("What we learned")
    gallery = [
        ("EDA", "heatmap_day_hour.png", "Average traffic by day of week and hour: two weekday rush hours, flat weekends."),
        ("EDA", "autocorrelation.png", "Traffic is strongly correlated with itself 1 h, 24 h and 168 h earlier."),
        ("Explainability", "shap_beeswarm.png", "SHAP: recent traffic (lag_1), time of day and the recent trend drive predictions."),
        ("Explainability", "permutation_importance.png", "Permutation importance: consistent across the top models."),
        ("Errors", "viz_test_period_overview.png", "Daily error spikes line up with snowstorms and holidays."),
        ("Errors", "viz_error_heatmap.png", "Hardest hours: rush hours and late evenings."),
        ("Errors", "viz_week_blizzard.png", "April 2018 blizzard: the model's worst days."),
        ("Benchmark", "viz_model_comparison.png", "All 13 models compared."),
    ]
    section = st.radio("Topic", sorted({g for g, _, _ in gallery}, key=[g for g, _, _ in gallery].index),
                       horizontal=True)
    for g, f, cap in gallery:
        if g == section:
            path = core.FIG_DIR / f
            if path.exists():
                st.image(str(path), caption=cap)
            else:
                st.caption(f"({f} not generated yet)")
    st.subheader("Key findings")
    st.markdown("""
- **CatBoost is the most accurate model** (test RMSE ≈ 220, R² ≈ 0.988): 53% lower RMSE than the best baseline.
- **Recent traffic matters most**: the last hour's traffic, its trend and the time of day explain most predictions.
- **Weather adds little on average** — but the model's two worst days were the January and April 2018 snowstorms.
- **Holidays are harder** (+34% error) because there are few holidays to learn from.
- **The largest errors are sudden incidents** that no past-only feature could foresee.
""")

# --------------------------------------------------------------------------- #
# 6. About
# --------------------------------------------------------------------------- #
with tabs[5]:
    st.header("About this project")
    st.markdown(f"""
**Task.** Predict the traffic volume (vehicles per hour) on westbound I-94 for the next hour, using only
information available at the end of the current hour.

**Data.** Metro Interstate Traffic Volume (UCI Machine Learning Repository, id 492): hourly counts from
MN DoT ATR station 301 between Minneapolis and St Paul, 2012–2018, with weather and holidays.

**Pipeline.**
1. Clean: one row per hour, fix impossible readings, remove sensor outages, interpolate gaps of ≤ 3 hours,
   use data after the 10-month gap (from June 2015).
2. Features ({len(core.F)}): lags (1, 2, 3, 24, 168 h), rolling means, calendar and holiday, previous hour's weather.
3. Chronological split: train Jul 2015 – Jun 2017, validation Jul – Dec 2017, test Jan – Sep 2018.
4. Models: 4 baselines, Linear Regression, PCA, Decision Tree, Random Forest, AdaBoost, Gradient Boosting,
   XGBoost, LightGBM, CatBoost. Tuned on validation, refitted on train + validation, scored once on test.
""")
    st.subheader("Features used")
    st.table(pd.DataFrame({"features": [", ".join(v) for v in core.pp.FEATURE_GROUPS.values()]},
                          index=list(core.pp.FEATURE_GROUPS)))
