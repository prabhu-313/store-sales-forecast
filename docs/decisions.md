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
