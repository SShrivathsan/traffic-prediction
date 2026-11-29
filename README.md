# Traffic Prediction: I-94 Hourly Traffic Volume

Forecasting the hourly traffic volume on westbound Interstate 94 (Minneapolis–St Paul) **one hour ahead**, using only information available at the time of the forecast. The project benchmarks 13 approaches (4 baselines, linear models, PCA, decision trees, random forests and five boosting variants), analyses their errors and explains their predictions, and includes an interactive Streamlit app.

**Headline result:** CatBoost reaches a test RMSE of **220 vehicles/hour** (MAE 142, R² 0.988) on Jan–Sep 2018: **53% lower RMSE** than the best baseline and **45% lower** than Linear Regression.

| Model | Test MAE | Test RMSE | R² |
|---|---|---|---|
| **CatBoost** | **142.3** | **220.3** | **0.988** |
| XGBoost | 143.1 | 222.0 | 0.987 |
| LightGBM | 143.8 | 222.2 | 0.987 |
| Random Forest | 144.1 | 226.7 | 0.987 |
| AdaBoost | 146.3 | 228.4 | 0.987 |
| Gradient Boosting | 147.5 | 229.4 | 0.986 |
| Decision Tree | 188.7 | 304.1 | 0.976 |
| Linear Regression | 278.1 | 400.8 | 0.959 |
| PCA + Linear Regression | 278.1 | 400.8 | 0.959 |
| Historical average (baseline) | 265.8 | 470.5 | 0.943 |
| Same hour last week (baseline) | 340.5 | 651.7 | 0.891 |

Full results: `reports/results.csv` (test) and `reports/val_results.csv` (validation).

---

## Dataset

- **Name:** Metro Interstate Traffic Volume
- **Source:** UCI Machine Learning Repository: https://archive.ics.uci.edu/dataset/492/metro+interstate+traffic+volume
- **Original data:** Minnesota Department of Transportation, ATR station 301 (traffic); OpenWeatherMap (weather)
- **Citation:** Hogue, J. (2019). Metro Interstate Traffic Volume [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5X60B
- **Content:** 48,204 hourly rows, Oct 2012 – Sep 2018: traffic volume, holiday, temperature, rain, snow, cloud cover, weather type
- **Target:** `traffic_volume` (vehicles per hour)

The data is **not stored in this repository**. `src/download_data.py` downloads it from UCI.

---

## Setup

Requires Python 3.10+.

```bash
git clone https://github.com/SShrivathsan/traffic-prediction.git
cd traffic-prediction

python -m venv .venv
# Windows (PowerShell):
.venv\Scripts\Activate.ps1
# macOS / Linux:
source .venv/bin/activate

pip install -r requirements.txt
```

On Windows, if activation fails with "running scripts is disabled", run once:
`Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`

---

## Reproduce the experiments

One command runs everything: download → preprocessing → all models → explainability → analyses.

```bash
python scripts/run_all.py
```

It takes about 20–30 minutes; scikit-learn's Gradient Boosting and the Random Forest grid search are the slowest steps. If a step fails, fix it and resume with `python scripts/run_all.py --from <step_name>`.

Or run the steps one by one:

| Step | Command | Output |
|---|---|---|
| 1. Download data | `python src/download_data.py` | `data/raw/` |
| 2. Preprocess | `python scripts/preprocess_data.py` | `data/processed/` (train / val / test) |
| 3. Baselines + Linear Regression | `python scripts/train_baselines.py` | results, predictions |
| 4. PCA | `python scripts/train_pca.py` | |
| 5. Decision Tree | `python scripts/train_decision_tree.py` | |
| 6. Random Forest | `python scripts/train_random_forest.py` | |
| 7. AdaBoost, Gradient Boosting | `python scripts/train_boosting_sklearn.py` | |
| 8. XGBoost, LightGBM, CatBoost | `python scripts/train_boosting_libs.py` | |
| 9. Explainability (SHAP, permutation) | `python scripts/explain.py` | |
| 10. Error analysis | `python scripts/analysis_errors.py` | |
| 11. Visualisation | `python scripts/analysis_visualization.py` | |

Each training script tunes on validation, refits on train + validation, evaluates once on test, and adds its rows to `reports/results.csv`, `reports/val_results.csv` and `reports/test_predictions.csv`. Figures go to `reports/figures/`, and trained models to `models/` (not committed, because they are large and can be regenerated).

The EDA and preprocessing are also available as notebooks with commentary: `notebooks/01_eda.ipynb` and `notebooks/02_preprocessing.ipynb`.

---

## Run the app

After the experiments have been run:

```bash
streamlit run app/app.py
```

The app opens in your browser. It has six tabs:

| Tab | What it does |
|---|---|
| **Predict an hour** | Pick any hour in 2018 → prediction vs actual, the inputs the model used, a **SHAP explanation** of the prediction, and a **what-if** panel (change recent traffic, holiday, weather, temperature) |
| **Forecast a day** | Hour-by-hour 1-hour-ahead predictions for a day, or a **24-hour recursive forecast** that uses no future data, with error by horizon |
| **Explore 2018** | Actual vs any models over any date range, with presets (normal week, April blizzard, 4 July, 21 May incident) and MAE per model |
| **Compare models** | Full benchmark table (accuracy, training time, size, latency), validation vs test |
| **Insights** | Key figures from EDA, explainability and error analysis |
| **About** | Task, data, pipeline, features |

All models can be selected in the sidebar.

---

## Method summary

**Task:** predict `traffic_volume` at hour *t* using only information available at the end of hour *t−1*.

**Cleaning** (each decision is based on the EDA):
- 7,629 duplicate rows (same hour, different weather label) → one row per hour
- 10-month gap (Aug 2014 – Jun 2015) → use only data from 12 June 2015
- Impossible readings (temperature 0 K, 9,831 mm of rain) → treated as missing
- Sensor outages (near-zero daytime traffic on non-holidays) → treated as missing
- Gaps of ≤ 3 hours interpolated; longer gaps left missing
- Holiday label (only on the midnight row in the raw data) → applied to the whole day

**Features (33), all from hour *t−1* or earlier**, except calendar and holiday, which are known in advance:
- Lags: traffic 1, 2, 3, 24 and 168 hours earlier; change over the last hour
- Rolling: mean traffic over the last 3, 24 and 168 hours; standard deviation over 24 hours
- Calendar: hour, day of week, month, weekend, holiday, sine/cosine encodings
- Weather: previous hour's temperature, rain, snow, clouds and weather type

**Leakage prevention:** rolling windows exclude the current hour; weather comes from the previous hour; scalers and PCA are fitted inside pipelines on training data only; interpolated hours are never used as targets; leakage checks are in the preprocessing notebook.

**Chronological split** (no shuffling):

| Split | Period | Rows |
|---|---|---|
| Train | Jul 2015 – Jun 2017 | 13,638 |
| Validation | Jul – Dec 2017 | 4,229 |
| Test | Jan – Sep 2018 | 6,366 |

**Evaluation:** MAE, RMSE, sMAPE, R², and MAE during weekday rush hours. Hyperparameters are tuned on validation; each final model is refitted on train + validation and evaluated **once** on test.

**Additional analyses:** B (visualisation), E (error analysis), F (explainability: permutation importance, group permutation, SHAP).

---

## Project structure

```
traffic-prediction/
├── app/
│   ├── app.py               # Streamlit UI
│   └── core.py              # app logic: loading, forecasting, what-if, SHAP
├── data/                    # not committed; created by the scripts
│   ├── raw/
│   └── processed/
├── models/                  # trained models (not committed)
├── notebooks/
│   ├── 01_eda.ipynb
│   └── 02_preprocessing.ipynb
├── reports/
│   ├── figures/             # all plots
│   ├── results.csv          # test results, all models
│   ├── val_results.csv      # validation results
│   └── test_predictions.csv # every model's test predictions
├── scripts/                 # one script per step (see "Reproduce")
├── src/
│   ├── download_data.py
│   ├── preprocess.py        # cleaning, features, split (shared by everything)
│   └── evaluate.py          # metrics, tuning, timing, results files
├── requirements.txt
└── README.md
```

---

## Team

| Member | Contribution |
|--------|--------------|
| Shashiraj Y Rao | EDA and Pre-processing |
| Rohit HS | Classic model benchmarking |
| S Shrivathsan | Boosting and Explainability |
| Puttaraja B | Error analysis and Visualization |
| Saisathvik K | UI and report |