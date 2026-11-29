"""Step 5: Boosting part 1 - AdaBoost and Gradient Boosting (scikit-learn).

Boosting builds trees one after another; each new tree focuses on what the previous trees
got wrong. (A Random Forest instead builds independent trees and averages them.)

- AdaBoost: re-weights the training rows so later trees concentrate on rows with large errors.
- Gradient Boosting: each new small tree is fitted to the current errors (residuals) and added
  with a small weight (the learning rate).

Number of boosting rounds: instead of retraining for every value, we train once with many rounds
and score the model after every round on validation (staged_predict). The best round is kept.

Run:  python scripts/train_boosting_sklearn.py      (takes several minutes)
"""
import time

from sklearn.base import clone
from sklearn.ensemble import AdaBoostRegressor, GradientBoostingRegressor
from sklearn.model_selection import ParameterGrid
from sklearn.tree import DecisionTreeRegressor

from common import *


def tune_staged(model, grid, max_rounds, label):
    """Fit each parameter combination once with max_rounds rounds; find the best round on validation."""
    results = []   # (params, best_round, rmse_curve, fit_s)
    combos = list(ParameterGrid(grid))
    for i, params in enumerate(combos, 1):
        m = clone(model).set_params(n_estimators=max_rounds, **params)
        t0 = time.perf_counter()
        m.fit(X_tr, y_tr)
        fit_s = time.perf_counter() - t0
        rmse = np.array([np.sqrt(np.mean((y_va.to_numpy() - p) ** 2)) for p in m.staged_predict(X_va)])
        best_round = int(rmse.argmin() + 1)
        results.append((params, best_round, rmse, fit_s))
        print(f"[{i}/{len(combos)}] {params} -> best RMSE {rmse.min():.1f} at round {best_round} "
              f"(round {len(rmse)}: {rmse[-1]:.1f}), {fit_s:.0f}s")

    results.sort(key=lambda r: r[2].min())
    table = pd.DataFrame([{**p, "best_rounds": b, "RMSE": c.min(), "RMSE_at_max": c[-1], "fit_s": s}
                          for p, b, c, s in results])
    best_params, best_round, _, _ = results[0]
    best = {**best_params, "n_estimators": best_round}

    # Learning curves of the 4 best combinations
    fig, ax = plt.subplots(figsize=(9, 4))
    for params, _, curve, _ in results[:4]:
        ax.plot(range(1, len(curve) + 1), curve, label=str(params).replace("'", ""))
    ax.set(title=f"{label}: validation RMSE after each boosting round", xlabel="boosting round", ylabel="RMSE")
    ax.set_ylim(top=min(ax.get_ylim()[1], 2 * table["RMSE"].min()))
    ax.legend(fontsize=7)
    save_fig(f"{ev.slug(label)}_rounds.png")
    return table, best


val_rows, test_rows, test_preds = [], [], []

# --------------------------------------------------------------------------- #
# 1. AdaBoost
# --------------------------------------------------------------------------- #
header("ADABOOST: tuning (scored on validation)")
ada = AdaBoostRegressor(estimator=DecisionTreeRegressor(random_state=42), random_state=42)
ada_grid = {
    "estimator__max_depth": [4, 8, 12],
    "learning_rate": [0.1, 0.5, 1.0],
    "loss": ["linear", "square"],
}
ada_table, ada_best = tune_staged(ada, ada_grid, max_rounds=200, label="AdaBoost")
print("\nTop 5:")
show(ada_table.head(5), decimals=1)
print("Best:", ada_best)

ada_final = clone(ada).set_params(**ada_best)
ada_final.fit(X_tr, y_tr)
val_rows.append({"model": "AdaBoost", "family": "boosting", **ev.metrics(y_va, ada_final.predict(X_va))})
row, pred = ev.final_fit_and_test("AdaBoost", clone(ada).set_params(**ada_best),
                                  X_trval, y_trval, X_te, y_te, "boosting", ada_best)
test_rows.append(row); test_preds.append(pred)

# --------------------------------------------------------------------------- #
# 2. Gradient Boosting
# --------------------------------------------------------------------------- #
header("GRADIENT BOOSTING: tuning (scored on validation)")
gb = GradientBoostingRegressor(random_state=42)
gb_grid = {
    "learning_rate": [0.05, 0.1],
    "max_depth": [3, 5, 7],
    "subsample": [0.8, 1.0],   # < 1.0 = each tree sees a random 80% of rows ("stochastic" gradient boosting)
}
gb_table, gb_best = tune_staged(gb, gb_grid, max_rounds=800, label="Gradient Boosting")
print("\nTop 5:")
show(gb_table.head(5), decimals=1)
print("Best:", gb_best)

gb_final = clone(gb).set_params(**gb_best)
gb_final.fit(X_tr, y_tr)
val_rows.append({"model": "Gradient Boosting", "family": "boosting", **ev.metrics(y_va, gb_final.predict(X_va))})
row, pred = ev.final_fit_and_test("Gradient Boosting", clone(gb).set_params(**gb_best),
                                  X_trval, y_trval, X_te, y_te, "boosting", gb_best)
test_rows.append(row); test_preds.append(pred)

imp = pd.Series(gb_final.feature_importances_, index=F).sort_values(ascending=False)
header("GRADIENT BOOSTING: feature importance")
print(imp.head(12).round(3).to_string())
print("\nBy feature group:")
for g, cols in sorted(pp.FEATURE_GROUPS.items(), key=lambda kv: -imp[kv[1]].sum()):
    print(f"  {g:>9}: {imp[cols].sum():.3f}")

# --------------------------------------------------------------------------- #
# 3. Comparison
# --------------------------------------------------------------------------- #
header("COMPARISON WITH EARLIER MODELS")
val_all = pd.concat([pd.read_csv(ev.VAL_RESULTS_FILE).set_index("model"), pd.DataFrame(val_rows).set_index("model")])
val_all = val_all[~val_all.index.duplicated(keep="last")]
print("Validation:")
show(val_all.sort_values("RMSE"), VAL_COLS)
test_all = pd.concat([pd.read_csv(ev.RESULTS_FILE).set_index("model"), pd.DataFrame(test_rows).set_index("model")])
test_all = test_all[~test_all.index.duplicated(keep="last")]
print("\nTest:")
show(test_all.sort_values("RMSE"), TEST_COLS, 3)

ev.save_val_results(val_rows)
ev.save_results(test_rows)
ev.save_predictions(test_preds)
print("\n[saved] results updated")
