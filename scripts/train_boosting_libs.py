"""Step 6: Boosting part 2 - XGBoost, LightGBM and CatBoost.

All three are gradient boosting (like scikit-learn's GradientBoostingRegressor) but faster and
with extra regularisation:
- XGBoost:  regularised gradient boosting; builds trees level by level (depth-wise).
- LightGBM: grows trees leaf by leaf (always splits the leaf with the largest error reduction);
            very fast on large data.
- CatBoost: "symmetric" trees (the same split question used across a whole level) and ordered
            boosting, which reduces overfitting.

Number of rounds: early stopping. Training continues while validation RMSE improves and stops
after 100 rounds without improvement; the best round is kept. For the final model (refit on
train + validation, where there is no separate validation set) we use that number of rounds.

Run:  python scripts/train_boosting_libs.py      (a few minutes)
"""
import time

import catboost
import lightgbm
import xgboost
from sklearn.model_selection import ParameterGrid

from common import *

MAX_ROUNDS = 3000
EARLY_STOP = 100
SEED = 42


# --------------------------------------------------------------------------- #
# One adapter per library: (fit with early stopping on validation) and (final model)
# Each fit returns (fitted model, best number of rounds, validation RMSE curve)
# --------------------------------------------------------------------------- #
def xgb_fit(params):
    m = xgboost.XGBRegressor(n_estimators=MAX_ROUNDS, early_stopping_rounds=EARLY_STOP, eval_metric="rmse",
                             tree_method="hist", n_jobs=-1, random_state=SEED, **params)
    m.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], verbose=False)
    curve = np.array(m.evals_result()["validation_0"]["rmse"])
    return m, int(m.best_iteration) + 1, curve


def xgb_final(params, rounds):
    return xgboost.XGBRegressor(n_estimators=rounds, eval_metric="rmse", tree_method="hist",
                                n_jobs=-1, random_state=SEED, **params)


def lgb_fit(params):
    m = lightgbm.LGBMRegressor(n_estimators=MAX_ROUNDS, subsample_freq=1, random_state=SEED,
                               n_jobs=-1, verbose=-1, **params)
    m.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], eval_metric="rmse",
          callbacks=[lightgbm.early_stopping(EARLY_STOP, verbose=False)])
    curve = np.array(m.evals_result_["valid_0"]["rmse"])
    return m, int(m.best_iteration_), curve


def lgb_final(params, rounds):
    return lightgbm.LGBMRegressor(n_estimators=rounds, subsample_freq=1, random_state=SEED,
                                  n_jobs=-1, verbose=-1, **params)


def cat_fit(params):
    m = catboost.CatBoostRegressor(iterations=MAX_ROUNDS, loss_function="RMSE", random_seed=SEED,
                                   thread_count=-1, verbose=0, allow_writing_files=False, **params)
    m.fit(X_tr, y_tr, eval_set=(X_va, y_va), early_stopping_rounds=EARLY_STOP, use_best_model=True)
    curve = np.array(m.get_evals_result()["validation"]["RMSE"])
    return m, int(m.get_best_iteration()) + 1, curve


def cat_final(params, rounds):
    return catboost.CatBoostRegressor(iterations=rounds, loss_function="RMSE", random_seed=SEED,
                                      thread_count=-1, verbose=0, allow_writing_files=False, **params)


MODELS = {
    "XGBoost": (xgb_fit, xgb_final, {
        "learning_rate": [0.05],
        "max_depth": [4, 6, 8],
        "min_child_weight": [1, 10],        # minimum (hessian) weight in a leaf, like min_samples_leaf
        "subsample": [0.8],
        "colsample_bytree": [0.6, 1.0],     # share of features each tree may use
    }),
    "LightGBM": (lgb_fit, lgb_final, {
        "learning_rate": [0.05],
        "num_leaves": [31, 63, 127],        # LightGBM limits leaves, not depth
        "min_child_samples": [10, 30],
        "subsample": [0.8],
        "colsample_bytree": [0.6, 1.0],
    }),
    "CatBoost": (cat_fit, cat_final, {
        "learning_rate": [0.05],
        "depth": [4, 6, 8],
        "l2_leaf_reg": [1, 3, 10],          # L2 regularisation on leaf values
    }),
}

val_rows, test_rows, test_preds, best_curves = [], [], [], {}

for name, (fit_fn, final_fn, grid) in MODELS.items():
    combos = list(ParameterGrid(grid))
    header(f"{name.upper()}: tuning {len(combos)} combinations with early stopping (scored on validation)")
    results = []
    for i, params in enumerate(combos, 1):
        t0 = time.perf_counter()
        model, rounds, curve = fit_fn(params)
        fit_s = time.perf_counter() - t0
        scores = ev.metrics(y_va, model.predict(X_va))
        results.append({"params": params, "rounds": rounds, "curve": curve, "fit_s": fit_s, **scores})
        print(f"[{i}/{len(combos)}] {params} -> RMSE {scores['RMSE']:.1f} at round {rounds}, {fit_s:.0f}s")

    results.sort(key=lambda r: r["RMSE"])
    table = pd.DataFrame([{**r["params"], "rounds": r["rounds"], "MAE": r["MAE"], "RMSE": r["RMSE"],
                           "R2": r["R2"], "fit_s": r["fit_s"]} for r in results])
    print("\nTop 5:")
    print(table.head(5).to_string(float_format=lambda v: f"{v:.3g}" if abs(v) < 1 else f"{v:.1f}"))

    best = results[0]
    print(f"Best: {best['params']}, rounds = {best['rounds']}")
    best_curves[name] = best["curve"]
    val_rows.append({"model": name, "family": "boosting",
                     **{k: best[k] for k in ["MAE", "RMSE", "sMAPE_%", "R2", "MAE_peak"]}})

    row, pred = ev.final_fit_and_test(name, final_fn(best["params"], best["rounds"]), X_trval, y_trval,
                                      X_te, y_te, "boosting", {**best["params"], "rounds": best["rounds"]})
    test_rows.append(row)
    test_preds.append(pred)

# --------------------------------------------------------------------------- #
# Learning curves of the best configuration of each library
# --------------------------------------------------------------------------- #
fig, ax = plt.subplots(figsize=(10, 4))
for name, curve in best_curves.items():
    ax.plot(range(1, len(curve) + 1), curve, label=name)
ax.set(title="Validation RMSE per boosting round (best setting of each library, with early stopping)",
       xlabel="boosting round", ylabel="RMSE")
ax.set_ylim(top=2 * min(c.min() for c in best_curves.values()))
ax.legend()
save_fig("boosting_libs_rounds.png")

# --------------------------------------------------------------------------- #
# Comparison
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
