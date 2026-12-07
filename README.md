# Store Sales Demand Forecasting

Work in progress.

Forecast daily unit sales for every store and product family in the Corporacion Favorita
"Store Sales - Time Series Forecasting" data (Ecuador), state how uncertain each forecast is
with tested prediction intervals, and turn the forecast into a cost-based reorder recommendation.

## Approach

0. Project setup
1. Load, clean, check
2. Holdout and exploration
3. Backtest design and baselines
4. Statistical models (statsmodels)
5. Global LightGBM model
6. Metrics and prediction intervals
7. Reorder decision, freeze and the single holdout run
8. App, tests, README

## Setup

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

With the Kaggle CSVs in data/raw/, build the cleaned panel in data/processed/, then the backtest folds, baseline, statistical model and LightGBM forecasts (run the notebooks one at a time, in order). The first run of notebook 02 fits every model and takes about three hours (statistical models about 80 minutes, LightGBM about 1.5 hours); fitted models are cached in models/, so a rerun takes a few minutes:

```powershell
.venv\Scripts\python.exe -m nbconvert --to notebook --execute --inplace notebooks/01_data_and_exploration.ipynb
.venv\Scripts\python.exe -m nbconvert --to notebook --execute --inplace notebooks/02_models_and_backtests.ipynb
.venv\Scripts\python.exe -m pytest -q
```

Full instructions, results and findings will follow as the project steps are completed.
