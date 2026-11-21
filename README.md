# Traffic Prediction

Machine learning project that forecasts hourly traffic volume on Interstate 94 (westbound, Minneapolis–St Paul) from historical traffic, calendar, holiday and weather information.

## Dataset

- **Name:** Metro Interstate Traffic Volume
- **Source:** UCI Machine Learning Repository — https://archive.ics.uci.edu/dataset/492/metro+interstate+traffic+volume
- **Original data:** MN Department of Transportation, ATR station 301 (traffic); OpenWeatherMap (weather)
- **Citation:** Hogue, J. (2019). Metro Interstate Traffic Volume [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5X60B
- **Coverage:** hourly, 2012–2018, 48,204 rows
- **Target:** `traffic_volume` (vehicles per hour)

The raw data is not stored in this repo. Download it with the script below.

## Setup

```bash
# 1. Clone the repo
git clone <repo-url>
cd traffic-prediction

# 2. Create and activate a virtual environment
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS / Linux:
source .venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Download the dataset to data/raw/
python src/download_data.py
```

## Project structure

```
traffic-prediction/
├── data/
│   ├── raw/          # downloaded data (not committed)
│   └── processed/    # cleaned data and features (not committed)
├── notebooks/        # EDA and experiment notebooks
├── src/              # reusable code: data loading, features, models
├── models/           # saved trained models
├── reports/figures/  # plots used in the report
├── app/              # Streamlit UI
├── requirements.txt
└── README.md
```

## Team

| Member | Contribution |
|--------|--------------|
|        |              |
|        |              |
|        |              |
|        |              |
