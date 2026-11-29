"""Step 4: Random Forest.

Many decision trees, each trained on a random bootstrap sample of the training rows and
allowed to consider only a random subset of features at each split. The forest predicts
the average of all trees. Averaging many different, overfitted trees cancels much of their
noise (lower variance) without making them less flexible.

Run:  python scripts/train_random_forest.py      (takes a few minutes)
"""
import time

from sklearn.ensemble import RandomForestRegressor
from sklearn.tree import DecisionTreeRegressor

from common import *

# --------------------------------------------------------------------------- #
# 1. Grid search on the validation set
# --------------------------------------------------------------------------- #
grid = {
    "n_estimators": [300],
    "max_depth": [12, 20, None],
    "min_samples_leaf": [1, 5, 10],
    "max_features": [0.33, 0.6, 1.0],   # share of the 33 features considered at each split
}
n_combos = len(grid["max_depth"]) * len(grid["min_samples_leaf"]) * len(grid["max_features"])
header(f"TUNING: {n_combos} combinations of {grid['n_estimators'][0]} trees (scored on validation) - this takes a few minutes")
t0 = time.perf_counter()
table, best = ev.tune(RandomForestRegressor(random_state=42, n_jobs=-1), grid,
                      X_tr, y_tr, X_va, y_va)
print(f"\nGrid search took {time.perf_counter() - t0:.0f} s")
print("\nTop 10:")
show(table.head(10), ["max_depth", "min_samples_leaf", "max_features", "MAE", "RMSE", "R2", "fit_s"], 2)
print("\nBest:", best)

# --------------------------------------------------------------------------- #
# 2. Chosen forest: effect of the number of trees
# --------------------------------------------------------------------------- #
rf = RandomForestRegressor(random_state=42, n_jobs=-1, **best).fit(X_tr, y_tr)
val_row = {"model": "Random Forest", "family": "forest", **ev.metrics(y_va, rf.predict(X_va))}

# Each tree's validation predictions; average the first k trees for k = 1..300
tree_preds = np.array([t.predict(X_va.to_numpy()) for t in rf.estimators_])
running = np.cumsum(tree_preds, axis=0) / np.arange(1, len(tree_preds) + 1)[:, None]
n_trees = np.arange(1, len(tree_preds) + 1)
rmse_by_k = np.sqrt(((running - y_va.to_numpy()) ** 2).mean(axis=1))

header("VALIDATION RMSE vs NUMBER OF TREES")
for k in [k for k in [1, 5, 10, 25, 50, 100, 200, 300] if k <= len(rmse_by_k)]:
    print(f"{k:>4} trees: {rmse_by_k[k - 1]:.1f}")

single_tree_rmse = np.sqrt(((tree_preds - y_va.to_numpy()) ** 2).mean(axis=1))
print(f"\nIndividual trees: RMSE {single_tree_rmse.mean():.1f} on average "
      f"(best {single_tree_rmse.min():.1f}, worst {single_tree_rmse.max():.1f})")
print(f"Forest of all {len(tree_preds)}: RMSE {rmse_by_k[-1]:.1f}")

fig, ax = plt.subplots(figsize=(9, 4))
ax.plot(n_trees, rmse_by_k, label="Random Forest")
ax.axhline(single_tree_rmse.mean(), color="grey", linestyle=":", label="average single tree in the forest")
dt_val = pd.read_csv(ev.VAL_RESULTS_FILE).set_index("model")
if "Decision Tree" in dt_val.index:
    ax.axhline(dt_val.loc["Decision Tree", "RMSE"], color="tab:red", linestyle="--", label="tuned Decision Tree")
ax.set(title="Random Forest: validation RMSE vs number of trees", xlabel="number of trees", ylabel="RMSE")
ax.set_xscale("log")
ax.legend()
save_fig("random_forest_n_trees.png")

# --------------------------------------------------------------------------- #
# 3. Feature importance: forest vs single tree
# --------------------------------------------------------------------------- #
imp = pd.Series(rf.feature_importances_, index=F).sort_values(ascending=False)
header("FEATURE IMPORTANCE (impurity-based, averaged over all trees)")
print(imp.head(15).round(3).to_string())
print(f"Features with importance > 0.001: {(imp > 0.001).sum()} of {len(F)}")

group_imp = {g: imp[cols].sum() for g, cols in pp.FEATURE_GROUPS.items()}
print("\nBy feature group:")
for g, v in sorted(group_imp.items(), key=lambda kv: -kv[1]):
    print(f"  {g:>9}: {v:.3f}")

fig, ax = plt.subplots(figsize=(8, 5))
imp.head(15).iloc[::-1].plot(kind="barh", ax=ax)
ax.set(title="Random Forest feature importance (top 15)", xlabel="importance")
save_fig("random_forest_importance.png")

# --------------------------------------------------------------------------- #
# 4. Refit on train+val, test once
# --------------------------------------------------------------------------- #
header("FINAL FIT ON TRAIN+VALIDATION AND TEST")
test_row, test_pred = ev.final_fit_and_test("Random Forest", RandomForestRegressor(random_state=42, n_jobs=-1, **best),
                                            X_trval, y_trval, X_te, y_te, "forest", best)
print(f"Model file size: {test_row['size_mb']:.1f} MB (models/ is in .gitignore)")

header("COMPARISON WITH EARLIER MODELS")
val_all = pd.concat([pd.read_csv(ev.VAL_RESULTS_FILE).set_index("model"),
                     pd.DataFrame([val_row]).set_index("model")])
val_all = val_all[~val_all.index.duplicated(keep="last")]
print("Validation:")
show(val_all.sort_values("RMSE"), VAL_COLS)
test_all = pd.concat([pd.read_csv(ev.RESULTS_FILE).set_index("model"),
                      pd.DataFrame([test_row]).set_index("model")])
test_all = test_all[~test_all.index.duplicated(keep="last")]
print("\nTest:")
show(test_all.sort_values("RMSE"), TEST_COLS, 3)

ev.save_val_results([val_row])
ev.save_results([test_row])
ev.save_predictions([test_pred])
print("\n[saved] results updated")
