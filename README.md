# Credit Loss Rate forecasting and supervisory stress dashboard

**CAI 7202 Capstone Project I, MSc Data Science and Artificial Intelligence. Registration number: MAY26/MAIDS/0873U**

An interpretable machine learning framework that forecasts the quarterly **Credit Loss Rate (CLR)** of EU/EEA banks
one quarter ahead from macroeconomic and bank-level data. It explains each forecast with SHAP, runs macroeconomic
stress scenarios with extrapolation safeguards, and converts them into **illustrative** capital impacts in a
five-tab Streamlit dashboard.

> All outputs are decision-support estimates, **not regulatory capital assessments**.

## Quick start for examiners (about 10 minutes)

Requirements: **Python 3.15** (the project was built and tested with Python 3.15.0) and Git. The processed data (`data/processed/`) and saved models (`models/`)
are included, so the dashboard and tests run without downloading raw data or retraining.

**Linux, macOS or WSL (Ubuntu):**

```
git clone https://github.com/Nebuchadnezzar112/credit-loss-forecasting-dashboard.git
cd credit-loss-forecasting-dashboard
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m pytest tests                 # all 42 tests should pass
python -m streamlit run app/app.py     # then open http://localhost:8501
```

**Windows (PowerShell):**

```
git clone https://github.com/Nebuchadnezzar112/credit-loss-forecasting-dashboard.git
cd credit-loss-forecasting-dashboard
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m pytest tests                 # all 42 tests should pass
python -m streamlit run app/app.py     # then open http://localhost:8501
```

If PowerShell refuses to run `Activate.ps1` ("running scripts is disabled on this system"), allow scripts for the
current window only and activate again (this changes nothing outside the open window):

```
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.venv\Scripts\Activate.ps1
```

Or skip activation and call the virtual environment's Python directly:

```
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m pytest tests
.venv\Scripts\python.exe -m streamlit run app/app.py
```

Without Git, use **Code > Download ZIP** on the GitHub page, unzip it and run the same commands from inside the
folder. `requirements.txt` pins the exact package versions used to train and save the models, so the saved models
load exactly as validated. The first load of the dashboard takes about 10 seconds while models are cached. The app
serves on the local computer only (`.streamlit/config.toml`).

## The dashboard

| Tab | What it does |
|---|---|
| Credit Loss Forecast | CLR history, next-quarter forecast with 80% / 90% conformal intervals, benchmark forecasts |
| Scenario Builder | Editable 12-quarter macro path, mild / severe adverse presets, shock duration, amber/red range flags, Mahalanobis score, Random Forest beside clipped and unclipped Elastic Net |
| Official Scenario Upload | Template download, CSV/Excel upload with row-level validation, baseline / adverse / severe adverse comparison, results download |
| Explainability | SHAP importance by variable family and waterfalls for a bank-quarter or the current scenario |
| Capital Impact and Early Warning | Capital bridge inputs (tax, RWA growth, horizon, add-back, pre-provision profit), alert thresholds, alerts, 36-cell sensitivity grid |

## Main results (test period 2022Q1-2024Q4, 1,151 bank-quarters, RMSE in annualised basis points)

| Model | RMSE | R² |
|---|---|---|
| **Random Forest** | **40.0** | **0.27** |
| XGBoost | 41.1 | 0.23 |
| Elastic Net | 44.4 | 0.10 |
| Naive: trailing four-quarter mean | 44.5 | 0.10 |
| Pooled ARDL | 45.8 | 0.04 |
| Naive: last quarter | 55.9 | -0.43 |
| Panel ARDL (bank fixed effects) | 61.5 | -0.73 |

- Random Forest is 35% better than the panel ARDL and 10% better than Elastic Net (Diebold-Mariano p <= 0.008, all
  three test years): the pre-declared improvement rule is met.
- Against each bank's trailing four-quarter mean the 10% gain is **not** statistically significant (p = 0.20).
- SHAP: about 76% of Random Forest attribution is bank-specific (loss history, asset quality); about 20% is macro
  and global (mainly the VIX).
- A severe adverse scenario moves illustrative CET1 ratios by only about 0.15 percentage points, mainly through the
  VIX, because post-2022 conditions lie outside the 2018-2021 training range.

Full reports: `data/processed/*_report.md`; decision log: `PROGRESS.md`.

## Project structure

```
pull_data.py              downloads all raw data, writes data/catalogue.xlsx
src/build_panel.py        EBA bank panel, YTD differencing, CLR, feasibility gate
src/build_macro.py        macro lags, features, modelling dataset, splits
src/eda.py                exploratory charts
src/validation.py         calendar-quarter folds, preprocessing, metrics, Diebold-Mariano, conformal intervals
src/ardl.py, src/train_benchmarks.py   naive and panel / pooled ARDL benchmarks
src/ml_models.py, src/train_ml.py      Elastic Net, Random Forest, XGBoost
src/shap_analysis.py      SHAP explanations and stability
src/robustness.py         pre-declared robustness checks
src/scenario.py, src/scenario_demo.py  scenario engine, range flags, Mahalanobis score, upload validator
src/capital_bridge.py     deterministic capital impact bridge (illustrative)
app/                      Streamlit dashboard (app.py, core.py, views/)
tests/                    42 automated tests (leakage, bridge, scenarios, dashboard)
data/processed/           analytical dataset, reports, charts, predictions
models/                   saved benchmark, ML and SHAP artefacts
```

## Rebuilding everything from public data (about 25 minutes)

| Step | Command |
|---|---|
| 1. Download raw data | `python pull_data.py` |
| 2. Bank panel and CLR | `python src/build_panel.py` |
| 3. Features and modelling dataset | `python src/build_macro.py` |
| 4. Exploratory charts | `python src/eda.py` |
| 5. Benchmarks | `python src/train_benchmarks.py` |
| 6. Machine learning models | `python src/train_ml.py` |
| 7. SHAP | `python src/shap_analysis.py` |
| 8. Robustness | `python src/robustness.py` |
| 9. Scenario and bridge demo | `python src/scenario_demo.py` |
| Tests | `python -m pytest tests` |

The raw EBA files (`data/raw/eba/`, about 1.8 GB) are not included; `python pull_data.py` downloads them.

## Data sources

All data are public, institution-level or aggregate statistics; no personal or customer data are used.

- European Banking Authority, EU-wide Transparency Exercise 2019-2025 (bank-level supervisory data)
- European Central Bank Data Portal: Supervisory Banking Statistics (cost of risk), Euribor, 10-year yields, exchange rates, HICP
- Eurostat: GDP, unemployment, HICP, 3-month interest rates
- U.S. Energy Information Administration (Brent), Cboe (VIX), U.S. Treasury (10-year yield)
