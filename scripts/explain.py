"""Step 7: Explainability (analysis F).

1. Permutation importance (all top models, measured the same way):
   shuffle one feature in the test set and measure how much RMSE gets worse. A feature the
   model relies on hurts a lot when shuffled; an unused feature changes nothing.
2. Group permutation importance: shuffle a whole feature group at once (all lags together,
   all weather features together...). Needed because our features are correlated: shuffling
   lag_1 alone barely hurts if lag_2 and roll_mean_3 still carry the same information.
3. SHAP for the best model (CatBoost): how much each feature pushes each individual
   prediction above or below the average prediction.

The models were refitted on train + validation, so everything here uses the test set
(data the models have never seen).

Run:  python scripts/explain.py      (a few minutes)
"""
import joblib
import shap

from common import *

MODELS = ["CatBoost", "XGBoost", "LightGBM", "Random Forest"]
BEST = "CatBoost"
rng = np.random.default_rng(42)

models = {}
for name in MODELS:
    path = ev.MODELS_DIR / f"{ev.slug(name)}.joblib"
    if path.exists():
        models[name] = joblib.load(path)
    else:
        print(f"[skip] {path.name} not found - run its training script first")

base_rmse = {n: ev.metrics(y_te, m.predict(X_te))["RMSE"] for n, m in models.items()}

# --------------------------------------------------------------------------- #
# 1. Permutation importance, single features
# --------------------------------------------------------------------------- #
header("PERMUTATION IMPORTANCE: increase in test RMSE when one feature is shuffled (5 repeats)")
def shuffled_rmse_increase(model, base, cols, n_repeats=5):
    """Average increase in test RMSE when the given column(s) are shuffled together."""
    increases = []
    for _ in range(n_repeats):
        X_shuf = X_te.copy()
        order = rng.permutation(len(X_te))
        X_shuf[cols] = X_te[cols].to_numpy()[order]   # same row order for every column in `cols`
        increases.append(ev.metrics(y_te, model.predict(X_shuf))["RMSE"] - base)
    return float(np.mean(increases))


perm = {}
for name, model in models.items():
    perm[name] = pd.Series({f: shuffled_rmse_increase(model, base_rmse[name], [f]) for f in F})
    print(f"  done: {name} (test RMSE {base_rmse[name]:.1f})")
perm = pd.DataFrame(perm)
perm_sorted = perm.loc[perm[BEST].sort_values(ascending=False).index]
print()
print(perm_sorted.head(15).round(1).to_string())
print(f"\nFeatures that change {BEST}'s RMSE by less than 1 vehicle/hour when shuffled: "
      f"{(perm[BEST].abs() < 1).sum()} of {len(F)}")

fig, ax = plt.subplots(figsize=(9, 6))
perm_sorted.head(12).iloc[::-1].plot(kind="barh", ax=ax)
ax.set(title="Permutation importance (test set): RMSE increase when shuffled",
       xlabel="increase in RMSE (vehicles/hour)")
save_fig("permutation_importance.png")

# --------------------------------------------------------------------------- #
# 2. Group permutation importance
# --------------------------------------------------------------------------- #
header("GROUP PERMUTATION IMPORTANCE: RMSE increase when a whole feature group is shuffled")
group_rows = []
for name, model in models.items():
    for group, cols in pp.FEATURE_GROUPS.items():
        group_rows.append({"model": name, "group": group,
                           "RMSE_increase": shuffled_rmse_increase(model, base_rmse[name], cols)})
group_imp = pd.DataFrame(group_rows).pivot(index="group", columns="model", values="RMSE_increase")
group_imp = group_imp.loc[group_imp[BEST].sort_values(ascending=False).index, list(models)]
print(group_imp.round(1).to_string())
print("\nSum of single-feature importances within each group, for comparison:")
print(pd.DataFrame({g: perm.loc[cols].sum() for g, cols in pp.FEATURE_GROUPS.items()}).T
      .loc[group_imp.index, list(models)].round(1).to_string())

# --------------------------------------------------------------------------- #
# 3. SHAP for the best model
# --------------------------------------------------------------------------- #
best_model = models[BEST]
header(f"SHAP VALUES FOR {BEST.upper()} (whole test set - may take a minute)")
explainer = shap.TreeExplainer(best_model)
sv = explainer(X_te)
pred_te = best_model.predict(X_te)

base_value = float(np.ravel(sv.base_values)[0])
recon = base_value + sv.values.sum(axis=1)
print(f"Base value (average prediction): {base_value:.0f} vehicles/hour")
print(f"Check: base value + sum of SHAP values = prediction? max difference {np.abs(recon - pred_te).max():.4f}")

mean_abs = pd.Series(np.abs(sv.values).mean(axis=0), index=F).sort_values(ascending=False)
print("\nMean |SHAP| (average size of each feature's push, vehicles/hour):")
print(mean_abs.head(15).round(1).to_string())
print("\nBy feature group:")
for g, cols in sorted(pp.FEATURE_GROUPS.items(), key=lambda kv: -mean_abs[kv[1]].sum()):
    print(f"  {g:>9}: {mean_abs[cols].sum():7.1f}")


def try_plot(filename, draw):
    """Draw a SHAP plot and save it; report instead of crashing if a plot fails."""
    try:
        draw()
        save_fig(filename)
    except Exception as e:  # noqa: BLE001
        plt.close("all")
        print(f"[plot failed: {filename}] {type(e).__name__}: {e}")


try_plot("shap_beeswarm.png", lambda: shap.plots.beeswarm(sv, max_display=15, show=False))
try_plot("shap_bar.png", lambda: shap.plots.bar(sv, max_display=15, show=False))
for feat, colour in [("lag_168", "hour"), ("lag_1", "lag_168"), ("hour", "is_weekend")]:
    try_plot(f"shap_dependence_{feat}.png",
             lambda f=feat, c=colour: shap.plots.scatter(sv[:, f], color=sv[:, c], show=False))

# --------------------------------------------------------------------------- #
# 4. Individual predictions explained
# --------------------------------------------------------------------------- #
header("INDIVIDUAL PREDICTIONS EXPLAINED (top 5 SHAP contributions each)")
errors = pd.Series(pred_te - y_te.to_numpy(), index=X_te.index)
idx = X_te.index
cases = {
    "Weekday morning rush (Tue 8:00)": np.flatnonzero((idx.day_of_week == 1) & (idx.hour == 8))[10],
    "Sunday afternoon (14:00)": np.flatnonzero((idx.day_of_week == 6) & (idx.hour == 14))[10],
    "Night (Wed 03:00)": np.flatnonzero((idx.day_of_week == 2) & (idx.hour == 3))[10],
    "Largest error in the test set": int(np.abs(errors.to_numpy()).argmax()),
}
if X_te["is_holiday"].any():
    hol = np.flatnonzero((X_te["is_holiday"] == 1).to_numpy() & (idx.hour == 8))
    if len(hol):
        cases["Holiday morning (08:00)"] = hol[0]

for label, i in cases.items():
    contrib = pd.Series(sv.values[i], index=F)
    top = contrib.reindex(contrib.abs().sort_values(ascending=False).index).head(5)
    print(f"\n{label}: {idx[i]:%a %Y-%m-%d %H:%M}")
    print(f"  actual {y_te.iloc[i]:.0f}, predicted {pred_te[i]:.0f}, error {errors.iloc[i]:+.0f}")
    print(f"  starts at the average {base_value:.0f}, then:")
    for f, v in top.items():
        print(f"    {f:<14} = {X_te.iloc[i][f]:>8.1f}  ->  {v:+7.0f}")
    fname = "shap_waterfall_" + ev.slug(label) + ".png"
    try_plot(fname, lambda i=i: shap.plots.waterfall(sv[i], max_display=10, show=False))

# --------------------------------------------------------------------------- #
# 5. Three importance methods side by side (best model)
# --------------------------------------------------------------------------- #
header(f"{BEST.upper()}: FEATURE RANK BY THREE METHODS (1 = most important)")
builtin = pd.Series(best_model.feature_importances_, index=F)
ranks = pd.DataFrame({
    "built-in": builtin.rank(ascending=False).astype(int),
    "permutation": perm[BEST].rank(ascending=False).astype(int),
    "SHAP": mean_abs.rank(ascending=False).astype(int),
}).sort_values("SHAP")
print(ranks.head(15).to_string())

ranks.join(mean_abs.rename("mean_abs_shap")).join(perm[BEST].rename("perm_rmse_increase")) \
    .to_csv(ev.REPORTS_DIR / "feature_importance_catboost.csv")
perm.to_csv(ev.REPORTS_DIR / "permutation_importance.csv")
group_imp.to_csv(ev.REPORTS_DIR / "group_permutation_importance.csv")
print("\n[saved] reports/feature_importance_catboost.csv, permutation_importance.csv, "
      "group_permutation_importance.csv")
