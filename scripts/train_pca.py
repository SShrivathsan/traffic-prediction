"""Step 2: PCA + Linear Regression.

PCA does not predict anything by itself. It turns the 33 (often correlated) features into
a smaller number of uncorrelated "components", and a Linear Regression predicts from those.

Pipeline: StandardScaler -> PCA -> LinearRegression (all fitted on training data only).

Run:  python scripts/train_pca.py
"""
from sklearn.decomposition import PCA
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from common import *

# --------------------------------------------------------------------------- #
# 1. How much information does each component carry?
# --------------------------------------------------------------------------- #
scaled_tr = StandardScaler().fit_transform(X_tr)
pca_full = PCA().fit(scaled_tr)
ratio = pca_full.explained_variance_ratio_
cum = np.cumsum(ratio)

header("PCA: EXPLAINED VARIANCE (training data)")
print("component  share   cumulative")
for i in range(15):
    print(f"   PC{i + 1:<3}   {ratio[i]:6.1%}   {cum[i]:6.1%}")
for thr in (0.80, 0.90, 0.95, 0.99):
    print(f"{thr:.0%} of the variance needs {int(np.searchsorted(cum, thr) + 1)} of {len(F)} components")

fig, ax = plt.subplots(figsize=(10, 4))
ax.bar(range(1, len(F) + 1), ratio, label="per component")
ax.plot(range(1, len(F) + 1), cum, color="tab:red", marker="o", markersize=3, label="cumulative")
for thr in (0.90, 0.95, 0.99):
    ax.axhline(thr, color="grey", linestyle=":", linewidth=1)
ax.set(title="PCA explained variance (training data)", xlabel="component", ylabel="share of variance")
ax.legend()
save_fig("pca_explained_variance.png")

# --------------------------------------------------------------------------- #
# 2. What do the first components represent?
# --------------------------------------------------------------------------- #
header("PCA: TOP FEATURE WEIGHTS (loadings) OF THE FIRST 4 COMPONENTS")
loadings = pd.DataFrame(pca_full.components_[:4].T, index=F, columns=["PC1", "PC2", "PC3", "PC4"])
for pc in loadings:
    top = loadings[pc].abs().sort_values(ascending=False).head(6).index
    print(f"{pc}: " + ", ".join(f"{f} ({loadings.at[f, pc]:+.2f})" for f in top))

# Scatter of the training data on the first two components, coloured by traffic
pcs = pca_full.transform(scaled_tr)[:, :2]
fig, ax = plt.subplots(figsize=(8, 6))
sc = ax.scatter(pcs[:, 0], pcs[:, 1], c=y_tr, cmap="viridis", s=3, alpha=0.5)
plt.colorbar(sc, label="traffic volume")
ax.set(title="Training hours on the first two principal components", xlabel="PC1", ylabel="PC2")
save_fig("pca_pc1_pc2_scatter.png")

# --------------------------------------------------------------------------- #
# 3. Choose the number of components on the validation set
# --------------------------------------------------------------------------- #
model = Pipeline([("scale", StandardScaler()), ("pca", PCA()), ("reg", LinearRegression())])
grid = {"pca__n_components": [1, 2, 3, 5, 8, 10, 15, 20, 25, 30, 33]}

header("TUNING: number of components (scored on validation)")
table, best_raw = ev.tune(model, grid, X_tr, y_tr, X_va, y_va)

# With all 33 components PCA only rotates the axes, so the result equals plain Linear Regression.
# Parsimony rule: pick the FEWEST components whose validation RMSE is within 1% of the best.
tolerance = 1.01 * table["RMSE"].min()
n_chosen = int(table.loc[table["RMSE"] <= tolerance, "pca__n_components"].min())
best = {"pca__n_components": n_chosen}
print(f"\nLowest RMSE at: {best_raw}")
print(f"Chosen (fewest components within 1% of the best RMSE): {best}")

val_prev = pd.read_csv(ev.VAL_RESULTS_FILE).set_index("model")
lin_rmse = val_prev.loc["Linear Regression", "RMSE"] if "Linear Regression" in val_prev.index else None

table = table.sort_values("pca__n_components")
fig, ax = plt.subplots(figsize=(9, 4))
ax.plot(table["pca__n_components"], table["RMSE"], marker="o", label="PCA + Linear Regression")
if lin_rmse is not None:
    ax.axhline(lin_rmse, color="tab:red", linestyle="--", label="Linear Regression, all 33 features")
ax.set(title="Validation RMSE vs number of PCA components", xlabel="components", ylabel="RMSE")
ax.legend()
save_fig("pca_components_vs_rmse.png")

# --------------------------------------------------------------------------- #
# 4. Validation score of the chosen model, then refit on train+val and test once
# --------------------------------------------------------------------------- #
model.set_params(**best).fit(X_tr, y_tr)
val_row = {"model": "PCA + Linear Regression", "family": "pca", **ev.metrics(y_va, model.predict(X_va))}

final = Pipeline([("scale", StandardScaler()), ("pca", PCA()), ("reg", LinearRegression())]).set_params(**best)
test_row, test_pred = ev.final_fit_and_test("PCA + Linear Regression", final, X_trval, y_trval,
                                            X_te, y_te, "pca", best)

header("PCA + LINEAR REGRESSION vs LINEAR REGRESSION")
val_cmp = pd.concat([val_prev.loc[["Linear Regression"]] if lin_rmse is not None else None,
                     pd.DataFrame([val_row]).set_index("model")])
print("Validation:")
show(val_cmp, VAL_COLS)
test_prev = pd.read_csv(ev.RESULTS_FILE).set_index("model")
test_cmp = pd.concat([test_prev.loc[["Linear Regression"]], pd.DataFrame([test_row]).set_index("model")])
print("\nTest:")
show(test_cmp, TEST_COLS, 3)
print(f"\nNegative predictions on test: {(test_pred < 0).sum()} of {len(test_pred)}")

ev.save_val_results([val_row])
ev.save_results([test_row])
ev.save_predictions([test_pred])
print("\n[saved] results updated")
