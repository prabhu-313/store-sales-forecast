# Decisions

Project steps:

0. Project setup
1. Load, clean, check
2. Holdout and exploration
3. Backtest design and baselines
4. Statistical models (statsmodels)
5. Global LightGBM model
6. Metrics and prediction intervals
7. Reorder decision, freeze and the single holdout run
8. App, tests, README

## Step 0: Project setup

- **Python 3.13.** The only interpreter installed on the development machine; every package used has wheels for it.
- **Only direct dependencies are pinned.** requirements.txt lists the 15 packages the project imports or runs, each at the exact installed version. Transitive dependencies are resolved by pip, which keeps the file short and readable while fixing the versions that matter for results.
- **Tools run as modules** (`.venv\Scripts\python.exe -m <tool>`), because antivirus software on the development machine blocks the launcher executables in the virtual environment.
- **Raw data lives in data/raw/ and is never committed.** It is downloaded with the Kaggle CLI, the archive is listed before extraction, and the zip is deleted afterwards. The raw file inventory is in docs/data_quality_log.md.

## Step 1: Load, clean, check

- **Rules are fitted on development dates only.** Development data ends on 2017-07-30, the day before the final holdout, whose range is read from data/processed/holdout.json (see Step 2). Each series' first sale, the store opening dates behind closure detection, the inactive and dormant lists, and the outlier review use only those dates, and the rules are then applied to every row. The notebook refits each rule on all dates and counts the differences: inactive series, first sales and closures come out identical.
- **The panel covers every day of every active series.** The full date x store x family grid makes the 25 December dates explicit. The panel runs from each series' first sale to 2017-08-15: 2,450,500 rows, 1,729 series.
- **Closed days are kept as rows but marked.** Christmas (inserted), 1 January and temporary store closures (a whole store at zero across all 33 families after it opened) get `is_closed = True`, a `closure_reason` and sales 0. Later steps exclude them from training targets and metrics. Keeping the rows means lag arithmetic never has to skip missing dates.
- **Only leading zeros are dropped.** Zeros after the first sale are real zero sales, including the trailing zeros of 55 dormant series. 53 series that never sold are removed and get a constant zero forecast. The sales total is checked to be unchanged.
- **Status of every series is saved** in data/processed/series_status.csv: first sale, last development sale and `active`, `dormant` or `inactive`. It replaces a separate list of inactive series.
- **Raw sales are never changed.** The outlier review found earthquake-period bulk buying, one-day bulk orders, a level shift at a store reopening, and one recording error (store 39 MEATS on 2016-10-07). All raw values stay in the `sales` column. The recording error, and the recording gaps found in Step 2, are handled in a separate model input column, `sales_model` (see Step 2).
- **The holiday calendar is location-aware and saved separately.** It has one row per date and store up to the last test date (holidays are known in advance) and is stored in data/processed/holiday_calendar.parquet.
  - Transferred rows are dropped, and their Transfer rows mark the observed day.
  - Regional entries join on state and local entries on city.
  - Days off (Holiday, Transfer, Bridge) are flagged by level. Additional days, make-up work days and events each have their own flag.
- **Paydays and the earthquake are calendar flags.** Paydays are the 15th and the month end. The earthquake period (2016-04-16 to 2016-05-16) is read from the holiday file's earthquake events rather than typed in.
- **Oil and transactions stay out of the panel.** Both are unknown for future dates, so keeping them in side tables (data/processed/oil.parquet, forward-filled, and data/processed/transactions.parquet) prevents unlagged use by accident.
- **Types are compact.** Sales stay float64 so the total check is exact (fractional sales are weights). Flags are booleans, and store attributes and family are categoricals. With the `sales_model` column added in Step 2, the panel takes about 18 MB as parquet.
- **The notebook produces the files.** notebooks/01_data_and_exploration.ipynb runs `src.data.build_panel`, shows every rule's effect, asserts the checks and writes data/processed/.

## Step 2: Holdout and exploration

- **The final holdout is saved first and read everywhere.** data/processed/holdout.json holds 2017-07-31 to 2017-08-15, the last 16 dates of train.csv. It is written by the first code cell of notebook 01, before the panel is built, because the Step 1 cleaning rules are fitted on the dates before it. The file is write-once: `save_holdout_range` checks an existing file and refuses a different range, so the holdout cannot drift. `development_end` and `load_development_panel` read it; the latter filters the parquet file while reading, so holdout rows never enter memory during exploration. No holdout value is shown or plotted.
- **One shared model input, `sales_model`, next to the raw `sales`.** Every baseline, statistical model and LightGBM model trains on `sales_model`, takes its lags from it, and backtest metrics score against it. Raw `sales` stays unchanged for audit. Rows that are closed (`is_closed`) or unrecorded (`is_unrecorded`) are not training targets and are left out of metrics.
- **Confirmed recording errors are listed, not detected by a threshold.** A ratio to the local level cannot tell errors from real events: the store 24 PRODUCE level shift and one-day bulk orders also sit 50 to more than 1,000 times above their local level. Confirmed errors are therefore listed with their evidence in `CONFIRMED_RECORDING_ERRORS` in src/data.py. There is one: store 39 MEATS on 2016-10-07, 89,576 kg on a single day against 120 to 224 kg on the days around it, with no promotion, holiday or earthquake and no level shift.
- **A confirmed error is replaced by the median of the 28 days before it.** The median of the same series' open days in the 28 days before the error is robust to the occasional bulk day and looks only backward, so the corrected value adds no information from after its date to any backtest fold. Store 39 MEATS on 2016-10-07 becomes 169.5 kg.
- **Recording gaps are missing values, not zeros.** The trend plot showed total sales jumping between levels from month to month. In whole calendar months, PRODUCE and eleven small families were not recorded in any store and BEVERAGES was recorded at about 75% of its usual share. The months switch on and off on the 1st. `find_recording_gaps` compares each family's share of monthly sales with its usual (median) share, which is robust to growth and to the December peak, in two steps:
  1. A month is incomplete when the families near zero in it (below 10% of their usual share, or with no rows yet) usually hold at least 5% of sales. One sparse family having a quiet month does not qualify.
  2. In incomplete months, the near-zero families are flagged, and so is every large family (usual share above 1%) below 80% of its usual share.

  The rule found 22 incomplete months (all of 2013, February, April to June and August 2014, January to May 2015) and 127 family-months, 157,095 rows. Those rows get `is_unrecorded = True` and a missing `sales_model`, so a model never learns a false zero or uses one as a lag. In 2013 the eleven small families have no rows at all: their first sale is in January 2014 in every store at once, so their 2013 rows were already dropped as leading zeros, which has the same effect. Every family is recorded from June 2015 on. The rule is fitted on development dates.
- **Exploration logic lives in src/exploration.py.** It holds the tables and figures, and the notebook only calls it. Patterns use `sales_model` on open, recorded rows.
- **Growth and month-to-month patterns use the families recorded in every month.** These 21 families make up 69% of recorded sales. Their totals have the same make-up over time, so a change in what was recorded cannot pass for a change in sales. December profiles use all families, because each December is compared with its own November and the recorded families are the same in both.
- **Day effects are measured against comparable days.** Payday, day-of-month and holiday effects divide each day's sales by the mean of the same weekday in the same month (per store for holidays). This removes trend, season and the weekly cycle without a model.
- **Promotion effects are measured within a series and month.** Promotions became more common as sales grew, so a plain promotion versus no-promotion comparison credits promotions with growth. Each day's sales are divided by the series' mean in the same month before comparing. The README figure shows PRODUCE, chosen after comparing the five largest families: GROCERY I, BEVERAGES, CLEANING and DAIRY barely respond once the month is fixed, while PRODUCE responds clearly at high promotion counts.
- **Example series are picked by fixed rules.** Among series eligible for the statistical models, five are picked by fixed rules:
  - the largest volume (smooth);
  - the strongest weekly cycle in the top volume decile (seasonal);
  - the median volume among regular series (typical);
  - the zero share closest to 50% (intermittent);
  - the zero share closest to 85% (sparse).

  STL (period 7, robust), ACF and PACF to lag 42 and the Augmented Dickey-Fuller test use the last two development years. Closed days are interpolated for these diagnostics only.
- **The series for the statistical models are chosen by a rule fixed before any model was fitted.** The rule is in `select_stat_series`:
  - Eligible: active series (a sale in the last 28 development days) with at least two years of history, so every fold has enough training data.
  - Each series is described over its last 365 development days by volume and by zero share: regular below 10% zero days, intermittent at or above.
  - Six series are drawn per volume quartile with seed 42, split evenly over the zero groups present in that quartile.

  Intermittent series exist only in the two lowest quartiles (257 and 7 series), so a fixed number per volume x zero cell would have given only 18 series. The 24 chosen series are saved in data/processed/stat_series.csv.
- **Five README figures are saved to reports/figures/.** They are total_sales_trend.png, weekly_pattern_three_families.png, december_by_year.png, promotion_vs_sales.png and zero_share_by_family.png. They use one fixed colour order, a light grid and direct labels. The trend figure shades the incomplete months so its dips are not read as lower demand.
- **The findings and what they imply for later steps are listed at the end of notebook 01.** In short:
  - the weekly cycle dominates, with family-specific shapes;
  - December peaks on the 23rd;
  - the first days of each month sell 10 to 15% more than comparable days;
  - holiday effects depend on type;
  - promotions matter for some families only and are recorded only from April 2014;
  - many small-family series are intermittent;
  - three families carry 62% of sales.

## Step 3: Backtest design and baselines

- **Partial recording gaps need no further flag.** The BEVERAGES months recorded at about 75% of the usual share (21 months, 2013 to April 2015, share ratio 0.68 to 0.78) are all flagged by `find_recording_gaps` as recorded in part, and their rows carry `is_unrecorded`. BEVERAGES is the only family recorded in part. After May 2015 no month is incomplete, so the second step of the gap rule cannot fire there. `data.share_dips` therefore lists every large family below 80% of its usual share from June 2015 on. There are five family-months, all in December 2015 and December 2016 (BREAD/BAKERY, EGGS, MEATS). In both Decembers FROZEN FOODS sells about four times its usual share, so these are relative dips caused by December demand elsewhere, not missing records. Data from 2015-06-01 on is treated as fully recorded, and every fold window lies in that period.
- **Eight rolling-origin folds, fixed before any model result.** Each fold trains on everything up to its cutoff and forecasts the next 16 days. The windows do not overlap.

  | Fold | Role | Window |
  |---|---|---|
  | 1 | calibration | 2015-12-16 to 2015-12-31 |
  | 2 | calibration | 2016-03-01 to 2016-03-16 |
  | 3 | calibration | 2016-06-16 to 2016-07-01 |
  | 4 | calibration | 2016-09-01 to 2016-09-16 |
  | 5 | evaluation | 2016-12-16 to 2016-12-31 |
  | 6 | evaluation | 2017-03-01 to 2017-03-16 |
  | 7 | evaluation | 2017-05-16 to 2017-05-31 |
  | 8 | evaluation | 2017-07-15 to 2017-07-30 |

  - The four older folds calibrate intervals; the four newer ones compare models, intervals and ordering policies. Each group holds one year-end window (16 to 31 December, with the Christmas closure and the pre-Christmas peak) and three ordinary ones, so calibration has seen a December and so has the comparison.
  - Windows start on the 1st or the 16th, so month starts and both paydays are tested. None touches the earthquake period, which is a one-off event, not a test of normal forecasting.
  - The last evaluation window ends on the last development day, right before the holdout. Fold 1 still has more than a year of training history for the 364-day lag.
  - The windows are defined in `backtest.WINDOW_STARTS`, checked by `check_folds` and saved to data/processed/folds.json. The file is write-once, like the holdout file: a rerun accepts the same folds and refuses different ones.
- **One shared forecast table.** Every model writes `date, store_nbr, family, fold, model, forecast, actual` (interval columns are added when available), saved as parquet in data/processed/forecasts/. A fold covers every series whose first sale is on or before its cutoff, dormant series included. Series that start later are left out of that fold: 84 in fold 1, none in fold 8.
- **Closed and unrecorded days are missing, both as inputs and as actuals.** Models read `sales_model` up to the cutoff with `is_closed` and `is_unrecorded` days set to missing (`backtest.model_history`), so a closed store is never averaged in as zero demand. The `actual` column is missing on those rows too, and metrics score only rows with a known actual. Closed rows stay in the table so every fold is a full grid. Christmas falls in folds 1 and 5, and stores 18 and 25 are closed through fold 4 (992 rows). No window contains an unrecorded row; building the actuals asserts this.
- **Five baselines on all series and folds, clipped at zero.** They read a date x series matrix cut at the cutoff, so no later value can reach them, and a test changes every value after the cutoff and checks that the forecasts stay the same.
  - naive: the last open, recorded value.
  - seasonal naive: the same weekday in the last week, or an earlier week, up to four back, if that day was closed.
  - 7 and 28-day moving averages.
  - seasonal moving average: the mean of the same weekday over the last four weeks.
  - A series with no usable day in a baseline's window (a store closed through the cutoff) falls back to its naive value; in fold 4 this applies to 62 series for the 7-day mean.
- **Metrics are pooled WAPE, series-averaged MASE and relative bias** (`src/metrics.py`).
  - WAPE weighs series by volume.
  - MASE divides each series' mean absolute error by its in-sample seasonal naive error (lag 7) on data up to the cutoff, then averages over series, so every series counts equally. At most one series per fold has a zero scale; it is skipped and counted.
  - Bias is total forecast minus total actual over total actual, so a positive value means over-forecasting.
  - The MASE scales are saved per fold for later steps. RMSLE and the breakdowns are added in Step 6.
- **The seasonal moving average is the baseline to beat.** Mean over the evaluation folds: WAPE 0.177, MASE 1.16, bias -0.06. The other baselines have a WAPE of 0.217 to 0.296. The seasonal naive collapses in fold 6, whose cutoff week holds the Carnival holidays. Every baseline under-forecasts the year-end folds (WAPE about 0.27 to 0.35, bias about -0.2). The per-fold results are in reports/backtest_comparison.csv, the first rows of the comparison table.
