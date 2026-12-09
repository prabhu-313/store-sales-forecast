# Store Sales Demand Forecasting

Daily unit sales forecasts for every store and product family of the Corporacion Favorita
"Store Sales - Time Series Forecasting" data (Ecuador), with tested 80% prediction intervals and a
cost-based reorder rule, validated on rolling-origin backtests and one untouched final holdout.

## Result

On the final holdout (2017-07-31 to 2017-08-15, 1,729 series, 27,664 series-days), scored once on
2026-12-08 after the model, intervals, costs and ordering policy were frozen:

| | Global LightGBM | Seasonal moving average (best baseline) |
|---|---|---|
| WAPE | **0.127** (0.119 to 0.134) | 0.176 (0.167 to 0.186) |
| MASE | **0.92** (0.82 to 1.03) | 1.09 (0.98 to 1.21) |
| Bias | +0.4% (-0.8% to +1.6%) | +0.6% (-0.6% to +1.9%) |
| RMSLE (competition metric) | 0.413 | 0.539 |

- LightGBM's WAPE is **4.9 points lower** than the baseline's (4.4 to 5.4).
- The calibrated **80% intervals covered 82.8%** of actuals (82.1% to 83.4%): 8.6% fell below and 8.7% above.
- Ordering the newsvendor quantile (policy C) cost **3.5% of sales**, against 3.9% for ordering the mean forecast (B) and 5.5% for repeating last week (A). C minus B is -0.38 points of sales (-0.50 to -0.27). The costs are assumptions, set out below.

Brackets are 95% intervals from 1,000 bootstrap resamples of whole series (seed 42). The
holdout WAPE lies inside LightGBM's range on the evaluation folds (0.112 to 0.179).

![Holdout: total daily sales against the forecasts](reports/figures/holdout_forecast.png)

## The business problem

A grocery chain has to decide every day how much of each product family to stock in each store. Order
too little and sales are lost; order too much and fresh food spoils or shelf space and capital sit
idle. A point forecast alone does not answer the question, because the right order depends on
how costly each mistake is. This project builds the forecast, states how uncertain it is with
prediction intervals that are checked against data, and turns it into an order with the
newsvendor rule: order the demand quantile q\* = c_u / (c_u + c_o), where c_u is the cost of a unit
short and c_o the cost of a unit left over.

## Data and its limits

The Kaggle competition data: train.csv has 3,000,888 rows of daily sales for 54 stores x 33
families = 1,782 series, from 2013-01-01 to 2017-08-15, with the number of items on promotion.
Side files give store attributes, a holiday calendar with national, regional and local holidays,
oil prices and daily transactions. test.csv (2017-08-16 to 2017-08-31, 28,512 rows) has no sales;
it is used only for an illustrative forecast in the app.

What the data cannot tell:

- **Sales are not demand.** When a shelf empties, sales stop, so observed sales understate demand on
  stockout days. There is no stock or stockout field.
- **There are no prices, margins or shelf lives,** so every cost in the ordering rule is an assumption.
- **Recording gaps:** in the early years whole families are missing for some months. These are flagged and
  treated as missing, not as zero sales (docs/data_quality_log.md).
- 53 store-family series never sold and are forecast as zero. That leaves 1,729 series to model.
- Some families are counted in units, others (such as produce) in kilograms.

## Approach

The project was built in nine steps, each finished, checked and committed before the next.

| Step | What it produced |
|---|---|
| 0. Project setup | Pinned environment, folder structure, raw data downloaded and checked with DuckDB |
| 1. Load, clean, check | Daily panel with explicit missing days, flagged closures, dropped leading zeros, a location-aware holiday calendar, payday and earthquake flags; data quality log |
| 2. Holdout and exploration | The holdout range, saved first; exploration on development data only; the rule for choosing the series for statistical models; five figures |
| 3. Backtest design and baselines | 8 fixed rolling-origin folds; a shared forecast table; five baselines |
| 4. Statistical models | ETS, SARIMA and SARIMAX with inputs known in advance, on 24 series, with residual diagnostics |
| 5. Global LightGBM model | One model across all series with lags of at least 16 days; feature dictionary; light tuning |
| 6. Metrics and prediction intervals | WAPE, MASE, bias and RMSLE; three 80% interval methods, calibrated on the older folds; the deployed model and interval method |
| 7. Reorder decision, freeze, holdout | Assumed costs per family type; three ordering policies; sensitivity; frozen artifacts with SHA-256 hashes; the single holdout run |
| 8. App, tests, README | Streamlit app, tests, this README, results file, rebuild guard |

Every decision and its reason is recorded in docs/decisions.md.

### Pipeline

```
train.csv, stores, holidays ──> clean daily panel ──> holdout range saved first
                                       │
                 development data only │
                                       v
      8 rolling-origin folds: 1-4 calibrate, 5-8 evaluate
        ├─ baselines (naive, seasonal naive, moving averages)
        ├─ ETS / SARIMA / SARIMAX on 24 chosen series
        └─ global LightGBM on all series (lags >= horizon)
                                       │
                                       v
      intervals calibrated on folds 1-4, judged on folds 5-8
      newsvendor policies compared on folds 5-8
                                       │
                                       v
      freeze model, intervals, costs, policy (SHA-256 manifest)
                                       │
                                       v
      retrain on all development data ──> score the holdout once
                                       │
                                       v
      app reads precomputed forecasts only
```

## Validation protocol

1. **Holdout locked first.** The last 16 days of train.csv (2017-07-31 to 2017-08-15) were written to
   data/processed/holdout.json before the panel was built. Every cleaning rule, exploration step and
   model choice uses only data up to 2017-07-30.
2. **Rolling-origin backtest.** Eight folds, each training on everything up to its cutoff and forecasting
   the next 16 days, with non-overlapping windows. They were fixed and saved before any model result existed. Folds 1 to 4
   (windows from 2015-12-16 to 2016-09-16) calibrate the intervals; folds 5 to 8 (2016-12-16 to 2017-07-30)
   compare models, intervals and policies. Each group holds one year-end window.
3. **No look-ahead.** Every input derived from sales is at least 16 days old, so one model forecasts all
   16 days from data up to the cutoff. Calendar, holidays and promotions are known in advance and used for
   the target date. Oil and transactions are not used. Automated tests change every sales value after a
   cutoff and check that no feature or forecast moves. LightGBM's early stopping uses the 16 days before
   the cutoff, never the scored window.
4. **Frozen before the holdout.** The model, the interval method and its calibration, the costs and the
   policy were chosen on the backtest folds only. They were then frozen with SHA-256 hashes
   (reports/frozen_manifest.json, which also covers the source modules and input data). The model was
   retrained on all development data.
5. **Holdout scored once.** Forecasts were saved and hashed before any holdout actual was read, then scored
   once (reports/holdout_run.json). A rerun verifies every hash and loads the saved results; it never
   scores again.

After the holdout run, Part 3 of notebook 03 was changed to call a rebuild guard (src/holdout_guard.py, see
[How to run](#how-to-run)), so that a rebuild from a fresh clone can never freeze new artifacts or score the
holdout a second time. No holdout number, frozen artifact or frozen source file changed as a result.

## Results

### Accuracy on the evaluation folds

Mean over folds 5 to 8, all series:

| Model | WAPE | MASE | Bias |
|---|---|---|---|
| Naive (last value) | 0.296 | 1.57 | -8.8% |
| 7-day moving average | 0.241 | 1.33 | -8.5% |
| 28-day moving average | 0.237 | 1.29 | -5.8% |
| Seasonal naive (same weekday last week) | 0.217 | 1.37 | -8.8% |
| Seasonal moving average (same weekday, last 4 weeks) | 0.177 | 1.16 | -5.9% |
| **Global LightGBM** | **0.135** | **0.93** | -5.3% |

On the 24 series chosen for the statistical models:

| Model | WAPE | MASE | Bias |
|---|---|---|---|
| Seasonal moving average | 0.165 | 1.12 | -6.3% |
| ETS | 0.156 | 1.00 | -7.8% |
| SARIMA | 0.146 | 0.98 | -4.0% |
| SARIMAX (promotions, holidays, paydays) | 0.137 | 0.90 | -4.7% |
| **Global LightGBM** | **0.125** | **0.82** | -2.8% |

![Gain importance of the LightGBM features](reports/figures/lgbm_importance.png)

### Prediction intervals

80% intervals on the evaluation folds, all series:

| Method | Coverage | Below / above | Scaled pinball loss |
|---|---|---|---|
| LightGBM quantile models (0.1 and 0.9), raw | 74.7% | 10.5% / 14.9% | 0.036 |
| **LightGBM quantile models, calibrated on folds 1 to 4 (deployed)** | **78.5%** | 8.2% / 13.2% | 0.036 |
| LightGBM forecast plus calibrated residual quantiles | 80.2% | 7.6% / 12.2% | 0.039 |
| SARIMAX built-in intervals (24 series only) | 81.2% | 5.1% / 13.7% | 0.041 |

The calibrated quantile models were deployed: among methods available for every series and close
enough to 80% on every fold, they had the lowest pinball loss and narrower intervals. Their coverage
ranged from 73.3% to 82.3% by fold. On the holdout they covered 82.8%.

![Interval coverage by method](reports/figures/interval_coverage.png)
![Holdout forecast and 80% interval for one series](reports/figures/holdout_interval_example.png)

### Ordering policies

Assumed costs, per unit of sales as a share of the price (every one an assumption):

| Family type | Families | c_u (short) | c_o (left over) | q\* |
|---|---|---|---|---|
| fresh (bakery, dairy, meats, produce and similar) | 9 | 0.40 | 0.60 | 0.40 |
| packaged (groceries, beverages, cleaning and similar) | 8 | 0.30 | 0.10 | 0.75 |
| slow (general merchandise and sparse families) | 16 | 0.40 | 0.40 | 0.50 |

| Policy | Evaluation folds: cost / fill / waste | Holdout: cost / fill / waste |
|---|---|---|
| A: same weekday last week | 6.8% / 84.3% / 7.0% | 5.5% / 89.9% / 10.5% |
| B: mean forecast | 4.3% / 90.5% / 4.4% | 3.9% / 93.9% / 6.5% |
| **C: q\* quantile (chosen)** | **3.9%** / 91.8% / 6.4% | **3.5%** / 94.5% / 9.0% |

Cost is shown as a share of sales, fill rate is units sold from the order over actual units, and waste
rate is leftover units over ordered units. C was chosen on the evaluation folds and stayed the cheapest
in all 9 settings of a sensitivity grid that moved c_u and c_o by 50% either way.

![Holdout ordering cost by family type](reports/figures/holdout_policy_cost.png)

### Exploration

![Total daily sales with trend](reports/figures/total_sales_trend.png)
![Weekly pattern for three families](reports/figures/weekly_pattern_three_families.png)
![December across years](reports/figures/december_by_year.png)
![Promotions against sales for one family](reports/figures/promotion_vs_sales.png)
![Share of zero-sales days by family](reports/figures/zero_share_by_family.png)

## Key findings

- **One global model beats per-series models.** LightGBM had the lowest WAPE and MASE in every evaluation
  fold, and on the 24 statistical series it beat SARIMAX (0.125 against 0.137 WAPE). SARIMAX was still
  better on several regular low-volume series.
- **The series level drives the forecast.** The long-window mean of each series takes most of the gain
  importance; calendar, holiday and promotion inputs refine it.
- **The model follows growth slowly.** On the evaluation folds, when sales grew faster than before, it
  under-forecast by 5.3% on average (-6.7% to -4.1% by fold). On the holdout, which had no such spurt, bias was
  +0.4%.
- **Intervals need calibration.** Raw quantile models covered only 74.7%. Calibration on older folds raised
  this to 78.5% on the evaluation folds; the remaining shortfall came from the under-forecast, not the width.
- **The quantile pays where costs are lopsided.** Policy C's gain over the mean forecast comes from
  packaged goods (2.8% against 3.5% of sales on the evaluation folds), where q\* is 0.75. For fresh food,
  with q\* 0.40, the mean forecast was slightly cheaper (5.6% against 5.7%).
- **Sparse families are hard for every method.** LightGBM's evaluation WAPE was 0.97 for BOOKS and 1.28 for
  BABY CARE, against 0.13 for GROCERY I.

## How to run

Everything runs on Windows with PowerShell from the project root, with Python 3.13. Every tool runs as a
module of the virtual environment's Python (`.venv\Scripts\python.exe -m ...`).

**What a fresh clone contains.** The repository holds the code, notebooks, docs, figures and every reported
result: reports/*.csv, reports/results.json, reports/frozen_manifest.json and reports/holdout_run.json.
The raw data, the processed data, the fitted models, the frozen artifacts and the local holdout run folder
are gitignored, so a fresh clone has none of them, and they are rebuilt in the order below. Run notebooks
one at a time; they reuse cached model fits when present.

```powershell
# 1. Environment
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt

# 2. Data (needs a Kaggle account, the competition rules accepted, and kaggle.json in %USERPROFILE%\.kaggle)
.venv\Scripts\python.exe -m kaggle competitions download -c store-sales-time-series-forecasting -p data/raw
Expand-Archive data/raw/store-sales-time-series-forecasting.zip -DestinationPath data/raw
Remove-Item data/raw/store-sales-time-series-forecasting.zip

# 3. Panel, holdout range and exploration (about 2 minutes)
.venv\Scripts\python.exe -m nbconvert --to notebook --execute --inplace notebooks/01_data_and_exploration.ipynb

# 4. Folds, baselines, statistical models and LightGBM backtests
#    (about 3 hours the first time; about 4 minutes once the fits are cached in models/)
.venv\Scripts\python.exe -m nbconvert --to notebook --execute --inplace notebooks/02_models_and_backtests.ipynb

# 5. LightGBM quantile models for the intervals: 16 fits, both quantiles of one fold per call (up to 36 minutes a fit)
foreach ($fold in 1..8) { .venv\Scripts\python.exe -m src.intervals --fold $fold }

# 6. Optional: the three final models ahead of notebook 03, one per call (up to 6 minutes each)
.venv\Scripts\python.exe -m src.forecast --fit point
.venv\Scripts\python.exe -m src.forecast --fit q10
.venv\Scripts\python.exe -m src.forecast --fit q90

# 7. Intervals, ordering policies, freeze check and holdout results (about 6 minutes with cached fits)
.venv\Scripts\python.exe -m nbconvert --to notebook --execute --inplace notebooks/03_intervals_and_decision.ipynb

# 8. Results file and tests
.venv\Scripts\python.exe -m src.results
.venv\Scripts\python.exe -m pytest -q

# 9. App: precompute its files once (about 1 minute), then start it
.venv\Scripts\python.exe -m src.app_data
.venv\Scripts\python.exe -m streamlit run app/app.py
```

**What the holdout guard does on a rebuild.** Notebook 03 regenerates every frozen artifact and compares
its SHA-256 with the committed reports/frozen_manifest.json:

- If every hash matches, the frozen files are restored into data/processed/frozen/ and models/frozen/, and
  the sealed holdout forecasts are restored too, but only if they also hash exactly as the committed run
  record says.
- If any hash differs, nothing is restored, and the notebook lists the files that differ and finishes.
  The app cannot be built in that case, because it needs the original frozen artifacts.
- In both cases the holdout is never scored again and no holdout result is written. The reported results
  are the committed CSVs in reports/, shown only after checking them against the hashes in
  reports/holdout_run.json. Holdout figures and post-run diagnostics need the local scored rows, which are
  not committed, so on a clone those cells are skipped and the committed figures stay.

**Is a rebuild expected to reproduce identical hashes?** On the development machine, yes. Rebuilt into
scratch folders, the panel and the holiday calendar came out byte-identical, and so did the final point
model (refitted in about 2 minutes) and the sealed holdout forecasts. A simulated fresh clone restored every
frozen file, and a changed artifact restored nothing. LightGBM runs with a fixed seed, deterministic mode
and a fixed thread count. On another machine, identical hashes need the same package versions
(requirements.txt), and even then a different CPU or library build can change the trees. If that happens,
the guard restores nothing. The committed results stay the reported ones.

## Project structure

```
app/app.py                    Streamlit app (reads data/processed/app/ only)
src/data.py                   loading, cleaning, holiday calendar, panel
src/exploration.py            exploration tables and figures
src/backtest.py               folds, shared forecast table, model history
src/baselines.py              naive, seasonal naive and moving-average baselines
src/stat_models.py            ETS, SARIMA, SARIMAX
src/features.py               LightGBM feature builder (shared by backtest, holdout and app)
src/gbm.py                    LightGBM folds, fitting, tuning
src/metrics.py                WAPE, MASE, bias, RMSLE, pinball loss
src/intervals.py              quantile models, calibration, coverage
src/decision.py               costs, newsvendor policies
src/forecast.py               freeze and the single holdout run (frozen)
src/holdout_guard.py          rebuild guard: restore only identical artifacts, never rescore
src/holdout_report.py         holdout tables and figures from saved results
src/app_data.py, app_view.py  app files from frozen artifacts, app views
src/results.py                reports/results.json from saved results
notebooks/                    01 data and exploration, 02 models and backtests, 03 intervals and decision
tests/                        pytest tests
docs/                         decisions, data quality log, feature dictionary, summary
reports/                      result tables, figures, frozen manifest, holdout run record, results.json
data/, models/                local only (gitignored): raw and processed data, fitted and frozen models
```

## Limitations and next steps

- **One holdout window, without a growth spurt.** The holdout is a single 16-day window in which sales did
  not jump. Its bias of +0.4% therefore does not show that the slow response to growth seen on the
  evaluation folds (-5.3%) is fixed. A level-correction feature or a shorter-memory scale input
  would be the next thing to test, on new backtest folds.
- **Sparse families forecast poorly.** Families such as BOOKS (evaluation WAPE 0.97) and BABY CARE (1.28)
  sell a few units on rare days. Every model here handles them badly, and their order quantiles pool
  series of very different sizes. They need an intermittent-demand method (Croston-type or a zero-inflated
  model).
- **A deviation in the ordering policy step.** The q\* quantiles come from the LightGBM forecast moved by
  calibrated residual quantiles. Before any policy was scored, a check was set for this route, with a
  fallback (dedicated LightGBM quantile models) for any family type that failed. The route failed for
  fresh and packaged goods: on the evaluation folds 0.306 of actuals fell below the fresh order against a
  target of 0.40, and 0.650 below the packaged order against 0.75. The fallback was not run; it would
  have cost many hours of fits and would very likely have fallen short in the same way, because the
  shortfall comes from the under-forecast during growth. The residual route was kept and frozen as it was.
  On the holdout the shares were 0.408 and 0.760.
- **Observed sales are censored demand.** Stockouts cap sales, so fill rates and waste are measured
  against sales, not true demand, and the forecasts learn sold quantities, not wanted ones.
- **Costs are assumptions.** No prices, margins or shelf lives are in the data. The policy ranking held
  under a 50% change of each cost on the backtest, but the cost levels themselves are not observed.
- **No live replenishment.** Each day's order is judged on its own, with no stock carried over. This is a
  backtest, not a promise of savings. A real system would add lead times, shelf life, minimum order and
  pack sizes, substitution between products, budget and space limits, and service-level targets.

## Data usage

The data belongs to the Kaggle competition
["Store Sales - Time Series Forecasting"](https://www.kaggle.com/competitions/store-sales-time-series-forecasting)
(Corporacion Favorita) and is used under the
[competition's rules](https://www.kaggle.com/competitions/store-sales-time-series-forecasting/rules).
It is not included in this repository. Download it yourself with a Kaggle account after accepting the rules. The app is a demonstration on public data, not
a replenishment system.

## License

MIT, see LICENSE.
