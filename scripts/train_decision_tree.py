"""Step 3: Decision Tree.

A decision tree splits the data with yes/no questions ("is lag_168 > 4000?", "is hour < 6?")
and predicts the average traffic of the training rows that end up in each leaf.

Run:  python scripts/train_decision_tree.py
"""
from sklearn.tree import DecisionTreeRegressor, export_text, plot_tree

from common import *

# --------------------------------------------------------------------------- #
# 1. Overfitting curve: training vs validation error as the tree gets deeper
# --------------------------------------------------------------------------- #
header("DEPTH CURVE: training vs validation RMSE")
depths = [1, 2, 3, 4, 6, 8, 10, 12, 15, 20, 25, None]
curve = []
for d in depths:
    m = DecisionTreeRegressor(max_depth=d, random_state=42).fit(X_tr, y_tr)
    curve.append({"max_depth": "None" if d is None else d,
                  "leaves": m.get_n_leaves(),
                  "train_RMSE": ev.metrics(y_tr, m.predict(X_tr))["RMSE"],
                  "val_RMSE": ev.metrics(y_va, m.predict(X_va))["RMSE"]})
curve = pd.DataFrame(curve)
show(curve.set_index("max_depth"), decimals=1)

fig, ax = plt.subplots(figsize=(9, 4))
x = range(len(curve))
ax.plot(x, curve["train_RMSE"], marker="o", label="training")
ax.plot(x, curve["val_RMSE"], marker="o", label="validation")
ax.set_xticks(list(x), curve["max_depth"].astype(str))
ax.set(title="Decision Tree: error vs depth (overfitting)", xlabel="max_depth", ylabel="RMSE")
ax.legend()
save_fig("decision_tree_depth_curve.png")

# --------------------------------------------------------------------------- #
# 2. Grid search on the validation set
# --------------------------------------------------------------------------- #
grid = {
    "max_depth": [6, 8, 10, 12, 15, 20, None],
    "min_samples_leaf": [1, 5, 10, 20, 50],
}
header(f"TUNING: {len(grid['max_depth']) * len(grid['min_samples_leaf'])} combinations (scored on validation)")
table, best = ev.tune(DecisionTreeRegressor(random_state=42), grid, X_tr, y_tr, X_va, y_va, verbose=False)
print("Top 10:")
show(table.head(10), ["max_depth", "min_samples_leaf", "MAE", "RMSE", "R2", "fit_s"], 2)
print("\nBest:", best)

# --------------------------------------------------------------------------- #
# 3. Chosen tree: size, top of the tree, feature importance
# --------------------------------------------------------------------------- #
dt = DecisionTreeRegressor(random_state=42, **best).fit(X_tr, y_tr)
val_row = {"model": "Decision Tree", "family": "tree", **ev.metrics(y_va, dt.predict(X_va))}

header("CHOSEN TREE")
print(f"Depth: {dt.get_depth()}, leaves: {dt.get_n_leaves()}")
print("\nFirst 3 levels of the tree:")
print(export_text(dt, feature_names=F, max_depth=2, decimals=0))

imp = pd.Series(dt.feature_importances_, index=F).sort_values(ascending=False)
header("FEATURE IMPORTANCE (share of error reduction from splits on each feature)")
print(imp.head(12).round(3).to_string())
print(f"Features never used: {(imp == 0).sum()} of {len(F)}")

fig, ax = plt.subplots(figsize=(8, 5))
imp.head(15).iloc[::-1].plot(kind="barh", ax=ax)
ax.set(title="Decision Tree feature importance (top 15)", xlabel="importance")
save_fig("decision_tree_importance.png")

fig, ax = plt.subplots(figsize=(20, 8))
plot_tree(dt, max_depth=2, feature_names=F, filled=True, impurity=False, precision=0, fontsize=9, ax=ax)
ax.set_title("Decision Tree: top 3 levels")
save_fig("decision_tree_top_levels.png")

# --------------------------------------------------------------------------- #
# 4. Refit on train+val, test once
# --------------------------------------------------------------------------- #
test_row, test_pred = ev.final_fit_and_test("Decision Tree", DecisionTreeRegressor(random_state=42, **best),
                                            X_trval, y_trval, X_te, y_te, "tree", best)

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
