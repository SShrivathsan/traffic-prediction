"""Step 1 of benchmarking: baselines (no learning) and Linear Regression (reference model).

Every learned model must beat these baselines to be worth using.

Run:  python scripts/train_baselines.py
"""
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from common import *

header("DATA")
print(f"train {X_tr.shape}  {train.index.min()} -> {train.index.max()}")
print(f"val   {X_va.shape}  {val.index.min()} -> {val.index.max()}")
print(f"test  {X_te.shape}  {test.index.min()} -> {test.index.max()}")


# --------------------------------------------------------------------------- #
# Baselines
# --------------------------------------------------------------------------- #
def hist_avg(fit_df, apply_df):
    """Mean traffic for each (day of week, hour) in fit_df, looked up for apply_df."""
    table = fit_df.groupby([fit_df.index.day_of_week, fit_df.index.hour])[T].mean()
    keys = list(zip(apply_df.index.day_of_week, apply_df.index.hour))
    return pd.Series(table.reindex(keys).to_numpy(), index=apply_df.index)


baselines = {
    "Persistence (lag 1)": lambda fit_df, df: df["lag_1"],
    "Same hour yesterday (lag 24)": lambda fit_df, df: df["lag_24"],
    "Same hour last week (lag 168)": lambda fit_df, df: df["lag_168"],
    "Historical average (dow x hour)": hist_avg,
}

val_rows, test_rows, test_preds = [], [], []
for name, predict in baselines.items():
    val_rows.append({"model": name, "family": "baseline", **ev.metrics(y_va, predict(train, val))})
    # For the test period the historical average is recomputed on train + validation
    pred = predict(trval, test)
    test_rows.append({"model": name, "family": "baseline", **ev.metrics(y_te, pred),
                      "train_s": 0.0, "params": "{}"})
    test_preds.append(pd.Series(np.asarray(pred), index=test.index, name=name))


# --------------------------------------------------------------------------- #
# Linear Regression (reference for PCA)
# --------------------------------------------------------------------------- #
lin = make_pipeline(StandardScaler(), LinearRegression()).fit(X_tr, y_tr)
val_rows.append({"model": "Linear Regression", "family": "linear", **ev.metrics(y_va, lin.predict(X_va))})

row, pred = ev.final_fit_and_test("Linear Regression", make_pipeline(StandardScaler(), LinearRegression()),
                                  X_trval, y_trval, X_te, y_te, "linear")
test_rows.append(row)
test_preds.append(pred)

coefs = pd.Series(lin.named_steps["linearregression"].coef_, index=F)
header("LINEAR REGRESSION: largest coefficients (on standardised features)")
print(coefs.reindex(coefs.abs().sort_values(ascending=False).index).head(10).round(1).to_string())


# --------------------------------------------------------------------------- #
# Results
# --------------------------------------------------------------------------- #
val_df = pd.DataFrame(val_rows).set_index("model")
test_df = pd.DataFrame(test_rows).set_index("model")

header("VALIDATION RESULTS")
show(val_df.sort_values("RMSE"), VAL_COLS)
header("TEST RESULTS")
show(test_df.sort_values("RMSE"), TEST_COLS, 3)

ev.save_val_results(val_rows)
ev.save_results(test_rows)
ev.save_predictions(test_preds)
print("\n[saved] reports/val_results.csv, reports/results.csv, reports/test_predictions.csv")

# Plot one test week
preds = pd.concat(test_preds, axis=1)
week = slice("2018-03-05", "2018-03-11")
fig, ax = plt.subplots(figsize=(14, 4))
ax.plot(y_te.loc[week], color="black", linewidth=2, label="Actual")
for name in ["Same hour last week (lag 168)", "Historical average (dow x hour)", "Linear Regression"]:
    ax.plot(preds.loc[week, name], label=name, alpha=0.8)
ax.set(title="Baselines vs actual, one test week", ylabel="vehicles per hour")
ax.legend()
save_fig("baselines_week.png")
