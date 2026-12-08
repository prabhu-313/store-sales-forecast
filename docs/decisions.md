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
- **Only direct dependencies are pinned.** requirements.txt lists the 16 packages the project imports or runs, each at the exact installed version (joblib, installed with scikit-learn, was added in Step 4 when the statistical models started to import it for caching and parallel fits). Transitive dependencies are resolved by pip, which keeps the file short and readable while fixing the versions that matter for results.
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
  - The MASE scales are saved per fold for later steps. Breakdowns by family and horizon day were added in Step 5 (`metrics.score_by`), and RMSLE and the breakdown by store type in Step 6.
- **The seasonal moving average is the baseline to beat.** Mean over the evaluation folds: WAPE 0.177, MASE 1.16, bias -0.06. The other baselines have a WAPE of 0.217 to 0.296. The seasonal naive collapses in fold 6, whose cutoff week holds the Carnival holidays. Every baseline under-forecasts the year-end folds (WAPE about 0.27 to 0.35, bias about -0.2). The per-fold results are in reports/backtest_comparison.csv, the first rows of the comparison table.

## Step 4: Statistical models (statsmodels)

- **Per-series models on the 24 chosen series, on the same eight folds.** Logic is in `src/stat_models.py`, results in Part 2 of notebook 02. Each series is fitted separately for every fold on the last 728 days (104 weeks) up to the cutoff, the two-year window foreseen in Step 2. The target is `sales_model` with closed and unrecorded days missing, as for the baselines. statsmodels' state space models skip missing days in the Kalman filter, so nothing is imputed.
- **ETS is statsmodels' state space `ExponentialSmoothing`** (additive errors, weekly season of 7), because it accepts missing days; the other ETS implementations do not.
  - Candidates are no trend and a damped additive trend. Multiplicative behaviour comes from the log1p transform instead.
  - The initial states are concentrated out of the likelihood (`initialization_method="concentrated"`). With the default optimized start, 38 of 192 series-folds had no usable candidate: the likelihood came out missing when the window opened with a long unrecorded stretch (fold 1: 286 to 317 missing days for BEVERAGES and PRODUCE). The concentrated start fits these windows, needs fewer parameters and was faster.
- **SARIMAX inputs, all known in advance for the target date:**
  - log1p of `onpromotion`;
  - Carnival as its own flag (new `data.carnival_dates`), because it moves with Easter and its week broke the seasonal naive in fold 6. Other national holidays get a separate flag;
  - regional, local and additional holidays, work days and events at the store's location, kept separate by type as Step 2 recommended;
  - paydays;
  - days 1 to 5 of the month (where Step 2 measured +10 to 15%);
  - the earthquake period. It is never set in a forecast window, but it stops April and May 2016 from distorting the other coefficients.
  
  An input that is constant, or a flag set on fewer than two days in the training window, is dropped for that fit, because it cannot be estimated.
- **Candidates and choice by AIC on the fold's training data only.**
  - SARIMAX has a seasonal (1,0,1) part at period 7. The non-seasonal candidates are (1,0,0) and (1,0,1) with a constant, and (0,1,1) and (1,1,1) without one (a constant after differencing would be a drift extrapolating growth).
  - AIC across differencing orders is only approximately comparable, because the differenced models leave their first observations out of the likelihood. With about 700 observed days per window this difference is small.
  - Fits whose optimizer converged are preferred.
  - SARIMA is the order and transform chosen for SARIMAX refitted without inputs, so the comparison isolates the inputs.
- **log1p is tried where swings are large,** meaning the coefficient of variation of the training days is above 0.5. The rule was fixed before any fit; it flagged 14 of the 24 series in fold 8 and 107 of 192 series-folds overall.
  - Raw and log1p candidates are compared by AIC on the sales scale: the log-likelihood is corrected by the Jacobian of the transform, a sum of log1p(y), and for raw fits by the rescaling below.
  - log1p won every time it was tried.
- **Raw series are divided by their training mean before fitting.** In a test on the largest series (BEVERAGES in store 6, sales in the thousands), the unscaled fits did not converge and one candidate raised a linear algebra error; rescaled to a mean of 1, every candidate converged. The AIC correction above undoes the rescaling, which a test confirms against a direct fit.
- **Back-transform bias of log1p fits.** `expm1` of a log-scale forecast is the median, which lies below the mean for skewed series. Each fit keeps the forecast variance on the log scale, so the lognormal mean `expm1(mu + var / 2)` is available without refitting.
  - **The rule, fixed before the bias was seen:** if, on the calibration folds, a model's log1p fits had a pooled relative bias at least 2 percentage points below its raw fits (median forecast), the mean becomes that model's point forecast on every fold.
  - **Measured on the calibration folds:** log1p -0.29 (ETS), -0.25 (SARIMA) and -0.22 (SARIMAX), against -0.07, -0.04 and -0.03 for raw fits. The mean is therefore used for all three models; it lowers the calibration bias of log1p fits by about a fifth, to -0.23, -0.19 and -0.17.
  - **What remains is mostly not the transform:** it comes from FROZEN FOODS in store 49 at the year end and from two school-supply series with school-season peaks. For SARIMAX, 7 of the 14 log1p series end within 4% of zero total bias.
  - log1p and raw fits are on different series, so the comparison is indicative.
  - The intervals stay quantiles (`expm1` of the log-scale bounds). The table keeps `forecast_median` next to `forecast` for audit. No point forecast falls outside its interval.
- **Intervals are the models' own 80% intervals,** transformed back and clipped at zero like the forecasts. Their coverage is measured in Step 6.
- **Saved outputs:**
  - data/processed/forecasts/stat_models.parquet: 9,216 rows (24 series x 8 folds x 16 days x 3 models), in the shared format plus `forecast_median`, `lower_80` and `upper_80`;
  - data/processed/forecasts/stat_fits.parquet: the chosen specification, transform, AIC, convergence and Ljung-Box p-value per fold, series and model;
  - reports/stat_comparison.csv: per-fold WAPE, MASE and bias of the statistical models and the five baselines on the same 24 series. The baseline rows are taken from the Step 3 table, not refitted.
- **Fits are cached and run in parallel.**
  - Each candidate fit is cached with `joblib.Memory` in models/cache/stat_models, keyed on a hash of its inputs. The inputs are passed as plain arrays, because the hash of a pandas object changed after being sent to a worker process, which defeated the cache.
  - Fits run in 4 worker processes (one per physical core) with one linear algebra thread each, which stops the workers from competing for the same cores.
  - The full run takes about 80 minutes and a cached rerun of the notebook about 2 minutes. Each worker holds only its own small series, so memory stays low.
  - Before the run, a limit of about 45 minutes was set, beyond which the SARIMAX candidate list would be cut. The full run exceeded it, but the list was kept: all four orders won regularly, and choosing which to drop from results already seen would have been selection on model output. Since the fits are cached, the cost is paid once.
- **Diagnostics.** Ljung-Box at lag 14 is computed on the standardised one-step residuals, with the degrees of freedom reduced by the number of dynamic parameters. It is written out in `stat_models.ljung_box_pvalue` because statsmodels' version returns nan as soon as a closed day leaves a gap.
  - Most fits on regular series reject white noise (62% for SARIMAX and SARIMA, 78% for ETS): the models leave short-lag structure unused.
  - On intermittent series 40 to 46% reject, because their residuals are mostly zeros broken by unpredictable spikes.
- **Results on the evaluation folds (mean WAPE, MASE, bias), on the 24 series:**

  | Model | WAPE | MASE | Bias |
  |---|---|---|---|
  | seasonal moving average (best baseline) | 0.165 | 1.12 | -0.06 |
  | ETS | 0.156 | 1.00 | -0.08 |
  | SARIMA | 0.146 | 0.98 | -0.04 |
  | SARIMAX | 0.137 | 0.90 | -0.05 |

  - SARIMAX has the lowest MASE in every fold and the lowest WAPE in six of eight. The inputs lower MASE against SARIMA in all eight folds, most in fold 7, which contains a moved national holiday and a month end.
  - The statistical models work well on regular series with a stable weekly cycle, at any volume. They fail on sparse series (HOME APPLIANCES in store 17, HARDWARE in store 35), where no statistical model beats the seasonal moving average because a Gaussian model with a continuous level cannot represent mostly zero sales with rare units.
  - The year-end folds remain the hardest for every model.

## Step 5: Global LightGBM model

- **One LightGBM regressor across all series, one model per fold.** Logic is in `src/features.py` (feature table) and `src/gbm.py` (folds, fitting, tuning), results in Part 3 of notebook 02. Every series that started by the cutoff is forecast for all 16 window days: 215,392 rows, the same series, days and actuals as the baselines on every fold (the notebook asserts this).
- **Direct strategy with one model for all 16 horizon days.** Every input derived from sales is at least 16 days old, so a row dated up to 16 days after the cutoff reads sales only up to the cutoff, and one feature table serves every fold. Separate models per horizon day would cost 16 times as much, for inputs that are identical anyway.
- **An automated availability test.** `tests/test_features.py` and `tests/test_gbm.py` change every sales value after a cutoff and check that no feature on a training or forecast row and no forecast changes. They also check that promotions after the last target date change nothing, and, as a control, that a promotion on a target date does reach that row.
- **Features follow the Step 2 findings,** all listed in docs/feature_dictionary.md:
  - sales lags 16, 17, 21, 28, 35 and 364;
  - rolling mean, standard deviation, minimum, maximum and zero share over 7, 14 and 28 days ending 16 days back, and a 364-day mean as the series scale;
  - calendar (with days 1 to 5 of the month and both paydays);
  - location-aware holiday flags (Carnival on its own), days to and since the store's nearest day off, and the earthquake period;
  - `onpromotion`, its 28-day mean and its relative level;
  - six categories.
  
  Oil and transactions are not used.
- **Closed and unrecorded days are missing, never zero,** as targets and inside every sales feature. Rolling windows skip them, and LightGBM handles the missing values natively, so nothing is imputed.
- **Training rows start on 2014-05-01 and grow up to each cutoff.** Promotions are recorded only from April 2014 (zero everywhere before), so a May start keeps every training row's 28-day promotion window in the recorded period. Earlier sales still feed the lags. The protocol trains on everything up to the cutoff, so the window expands rather than rolls. Fold 1 has 0.77 million training rows and fold 8 1.72 million.
- **Target log1p(sales_model), forecast expm1 of the prediction clipped at zero.**
- **Early stopping on the 16 days up to the cutoff.** The model trains on the rows before that window and stops after 100 rounds without improvement (at most 3,000). The scored window is never used. There is no refit with the stopping window included: the forecast features already read sales up to the cutoff, so the refit would add only 16 of 580 to 1,170 training days, at twice the cost.
- **Light tuning on the calibration folds only.** Three settings of tree size and leaf minimum were tried, each with learning rate 0.05, 80% feature and row sampling and L2 penalty 1. The results are in reports/lgbm_tuning.csv.

  | Setting | Mean calibration WAPE | Mean best iteration |
  |---|---|---|
  | 63 leaves, min 100 rows | 0.1305 | 1,066 |
  | 255 leaves, min 100 rows | 0.1339 | 443 |
  | 255 leaves, min 300 rows | 0.1344 | 543 |

  63 leaves was the best on all four calibration folds and was used for all eight folds. The evaluation folds played no part.
- **Back-transform bias, decided by a rule fixed before the run.** As with the log1p statistical fits, expm1 of a log-scale prediction lies below the mean. The rule: if the pooled calibration bias is at least 2 points below zero, multiply each forecast by its family's ratio of actual to forecast sales on the fold's early-stopping window.
  - The calibration bias was -0.002, so no correction is applied and `forecast` equals `forecast_median`. The ratios are kept in the table for audit.
  - The evaluation folds came out at -0.053 (-0.04 to -0.07 per fold). That is reported as found, not corrected afterwards.
- **Memory and run time.**
  - The feature table is float32, 1.9 million rows x 49 features, 0.37 GB.
  - During the notebook run the Python processes peaked at 2.4 GB, with at least 3.9 GB of the 16.7 GB left free.
  - A fold takes 4 to 9 minutes to fit with 4 threads, and a full uncached run about 1.5 hours.
  - Each fitted model is saved in models/lgbm/ under a hash of its settings and training data, and is reloaded on a rerun. A cached rerun of notebook 02 takes about 3.5 minutes.
- **Results on the evaluation folds, every series started by the cutoff (1,696 to 1,729 per fold; mean WAPE, MASE, bias):**

  | Model | WAPE | MASE | Bias |
  |---|---|---|---|
  | seasonal moving average (best baseline) | 0.177 | 1.16 | -0.06 |
  | LightGBM | 0.135 | 0.93 | -0.05 |

  - LightGBM has the lowest WAPE and MASE of all models in every fold. The WAPE gain over each fold's best baseline ranges from 2% (fold 3) to 39% (fold 1). The gain is uneven and the availability tests pass, so it is not read as leakage.
  - It has a lower WAPE than the seasonal moving average in all 33 families.
  - Its error stays between 0.12 and 0.17 WAPE across horizon days.
  - Sparse families remain poor (WAPE 0.7 to 1.3) and are under-forecast.
- **On the 24 statistical series (evaluation means):**

  | Model | WAPE | MASE | Bias |
  |---|---|---|---|
  | SARIMAX | 0.137 | 0.90 | -0.05 |
  | LightGBM | 0.125 | 0.82 | -0.03 |

  LightGBM has the lower MASE on 17 of 24 series, including FROZEN FOODS in store 49 at the year end. SARIMAX stays better on several regular low-volume series and on the largest one (BEVERAGES in store 6). Results are in reports/lgbm_comparison.csv and reports/lgbm_stat_comparison.csv.
- **Gain importance** (reports/lgbm_importance.csv and reports/figures/lgbm_importance.png) is dominated by the series level: the 364-day mean takes 78% of the gain, the 28-day mean 8% and family 7%. Calendar, holiday and promotion features each take under 1%.
- **Known limit of the holiday distances.** The holiday calendar ends on 2017-08-31, so `days_to_holiday` for the last days before that date cannot see later holidays and takes the cap. The holiday file has no day off between 2017-09-01 and 2017-09-14, so the capped value is correct for every date up to the end of the holdout (2017-08-15, which looks 30 days ahead to 2017-09-14).

## Step 6: Metrics and prediction intervals

- **Family groups for interval calibration were fixed before any interval was computed.** They use the 365 days up to the end of the last calibration window (2016-09-16), so no evaluation data shapes them (`intervals.family_groups`):
  - sparse: at least 10% zero days on open, recorded series-days, the Step 2 threshold for intermittent series;
  - large: otherwise, at least 3% of sales;
  - regular: the rest.

  A 25% zero-share threshold was considered first. It would have made only five families sparse, with PET SUPPLIES (24%) just outside, so the existing 10% threshold was used. This was judged on the family zero-share and sales-share table only, before any interval existed.
  - A family with no open, recorded day in the window counts as sparse: it is new and small, and has nothing to calibrate on. This applies to BOOKS, whose first sale is on 2016-10-08. The first notebook run stopped on an assertion because BOOKS had no group, which is how the case was found.
  - The result is 6 large, 16 regular and 11 sparse families.
- **The deployment rule was written before the evaluation coverage was computed.**
  - Point model: the lowest mean evaluation WAPE and MASE among models that forecast every series.
  - Interval method: among methods available for every series, those with pooled evaluation coverage within 5 points of 80% and every evaluation fold within 10 points; of these, the lowest scaled pinball loss. If none qualifies, the one closest to 80%.
- **RMSLE is the competition metric.** The Kaggle API's competition listing gives "Root Mean Squared Logarithmic Error" as the `evaluation_metric` of `store-sales-time-series-forecasting` (queried with the project's Kaggle client, through a temporary certificate bundle because of the antivirus). `metrics.rmsle` scores every row with a known actual equally. It is reported next to WAPE, MASE and bias, not used for choices; LightGBM's squared error on log1p is its training form.
- **Metrics on the evaluation folds** (mean, all series; logic in `src/metrics.py`, results in Part 1 of notebook 03 and reports/metrics_by_*.csv):

  | Model | WAPE | MASE | Bias | RMSLE |
  |---|---|---|---|---|
  | seasonal moving average (best baseline) | 0.177 | 1.16 | -0.06 | 0.516 |
  | LightGBM | 0.135 | 0.93 | -0.05 | 0.420 |

  - LightGBM has the lowest RMSLE in every fold.
  - LightGBM has the lowest WAPE in all five store types and on all 16 horizon days. It also wins 31 of 33 families; in BABY CARE and BOOKS, two tiny sparse families, the 7-day mean is slightly less bad.
  - LightGBM has the lowest mean MASE on 74% of series.
  - On the 24 statistical series LightGBM wins 15 and SARIMAX 6, mostly low-volume series. SARIMAX's mean RMSLE there is 0.415 against 0.405.
- **Three 80% interval methods** (`src/intervals.py`), all handled on the log1p scale, so bounds are never negative and widths scale with the level:
  - the statistical models' own intervals (24 series);
  - LightGBM quantile models at 0.1 and 0.9, with the Step 5 setting, features, training rows and early-stopping window, the quantile objective and the log1p target. A quantile survives the increasing back-transform. 60 of 215,392 rows crossed and were sorted.
  - residual-based intervals: the LightGBM forecast moved by the 10% and 90% conformal quantiles of the calibration-fold log residuals, per horizon day and family group. The smallest cell has 942 rows, so no cell fell back to its pooled group.
- **Miscoverage is fixed on the calibration folds only** (`intervals.calibrated_interval`). Each bound is moved by the log-scale shift that puts 10% (lower) or 90% (upper) of calibration actuals below it. This is conformalized quantile regression one tail at a time, and the residual method is the same operation applied to the point forecast. The shifts are per horizon day and family group for LightGBM and per model for the statistical models, which have only 1,536 calibration rows each. A test changes the evaluation actuals and checks that the shifts do not move.
- **Coverage on the evaluation folds:**

  | Method | Series | Coverage | Below / above | Width (share of sales) | Scaled pinball |
  |---|---|---|---|---|---|
  | LightGBM quantile, raw | all | 0.747 | 0.105 / 0.149 | 0.32 | 0.036 |
  | LightGBM quantile, calibrated | all | 0.785 | 0.083 / 0.132 | 0.37 | 0.036 |
  | LightGBM residual | all | 0.802 | 0.076 / 0.122 | 0.45 | 0.039 |
  | SARIMAX built-in, raw | 24 | 0.812 | 0.051 / 0.137 | 0.43 | 0.041 |

  - The built-in statistical intervals are too narrow at the year end (70 to 74% in fold 5) and too wide otherwise (83 to 88%).
  - Calibration hardly moved the statistical intervals. About 10% of their calibration rows have both the actual and the lower bound at zero, so the lower-tail shift is exactly zero.
  - The residual intervals fit each family group on average but are uneven within it: family coverage runs from 55% (GROCERY II) to 98% (DELI). The calibrated quantiles run from 65% to 88%.
  - On sparse families 34% of actuals are zero and about 40% of lower bounds are zero, so lower-tail coverage comes for free there.
- **Diagnostic of LightGBM's evaluation bias** (-5.3% against -0.2% on the calibration folds), with no change to any model:
  - Sales grew faster in the evaluation windows: 3% to 14% year on year, against -3% to 7%.
  - 29% of evaluation sales come from series in the top three growth deciles (17% in calibration), and those series are under-forecast in both fold groups.
  - Series without growth are under-forecast by 3 to 5% too, while the seasonal moving average, which reads only the last four weeks, is unbiased in folds 7 and 8. A model whose main input is the 364-day mean adapts slowly to a rising level.
  - The residual intervals absorb this only in part: 80% coverage, but 12.0% of misses above the upper bound and 7.5% below the lower one.
- **Choice, by the rule written above:**
  - **Point model: LightGBM.**
  - **Interval method: the LightGBM quantile models calibrated on folds 1 to 4.** The raw quantiles fail the rule (fold 5 more than 10 points short). The calibrated quantiles and the residual intervals both pass; the calibrated quantiles have the lower pinball loss (0.036 against 0.039), intervals about a fifth narrower and more even coverage across families.
  - Their pooled coverage is 78.5%, 1.5 points short, because of the under-forecast rather than the width.
- **Run time and memory.**
  - The 16 quantile models were fitted one at a time with `python -m src.intervals --fold N --alpha Q`, 1 to 36 minutes each, with at least 4.4 GB free before each fit. They are cached in models/lgbm.
  - A first attempt that ran folds 2 to 8 in one unattended background job was stopped by the environment's low-memory check, after folds 1 and 2 were saved. The fits were then run one model per call.
  - With the models cached, notebook 03 runs in about 6 minutes.
- **Saved outputs:**
  - data/processed/forecasts/lgbm_quantiles.parquet;
  - data/processed/forecasts/intervals.parquet: every method before and after calibration;
  - reports/interval_coverage.csv and reports/metrics_by_{fold,family,store_type,horizon}.csv;
  - reports/figures/interval_coverage.png and interval_example.png.

## Step 7: Reorder decision, freeze and the single holdout run

Step 7 is done in two parts. Part A (Part 2 of notebook 03) decides the ordering policy on the backtest folds. Part B freezes the chosen artifacts, trains the final model and scores the holdout once. The rules below, up to and including the freeze plan, were written before any policy was scored.

- **Cost types, an assumption.** The data has no prices, margins or shelf life, so every cost below is an assumption, stated per unit of sales as a share of the retail price. Families are grouped by one rule (`decision.COST_TYPES`): fresh if perishable; otherwise packaged if a consumable family that is not sparse by the Step 6 group rule; otherwise slow.

  | Type | Families | c_u | c_o | q* = c_u / (c_u + c_o) |
  |---|---|---|---|---|
  | fresh (9) | BREAD/BAKERY, DAIRY, DELI, EGGS, MEATS, POULTRY, PREPARED FOODS, PRODUCE, SEAFOOD | 0.40 | 0.60 | 0.40 |
  | packaged (8) | BEVERAGES, CLEANING, FROZEN FOODS, GROCERY I, GROCERY II, HOME CARE, LIQUOR,WINE,BEER, PERSONAL CARE | 0.30 | 0.10 | 0.75 |
  | slow (16) | the 11 Step 6 sparse families, plus AUTOMOTIVE, CELEBRATION, HOME AND KITCHEN I and II, PLAYERS AND ELECTRONICS | 0.40 | 0.40 | 0.50 |

  - fresh: a stockout loses the margin (assumed 40% of the price); an unsold unit mostly spoils and loses its cost less a little markdown recovery (0.60).
  - packaged: a stockout loses the margin (0.30); an unsold unit stays on the shelf and costs only capital, space and handling (0.10).
  - slow: general merchandise has a higher margin (0.40), but leftover stock sits for weeks with markdown and obsolescence risk (0.40).
  - Each day's order is judged on its own, with no stock carried to the next day. For packaged goods "waste" therefore means overstock priced at c_o, not goods thrown away. Families are counted in units or kilograms, so costs are also shown relative to sales.
- **How the q* quantiles are produced.** The Step 6 residual calibration is extended to any quantile level: the LightGBM forecast is moved by the folds 1 to 4 conformal q quantile of the log1p residuals in its horizon day x family group cell (`intervals.residual_quantile`, unchanged from Step 6). It takes seconds per level, whereas a LightGBM quantile model takes up to 36 minutes per level and fold and strained memory in Step 6.
  - Quantiles are produced for every level used (the three base q* values and all sensitivity levels) and sorted row by row (`decision.sort_quantiles`); crossings are counted before sorting. The share of base orders outside the deployed 80% interval is reported; nothing is clipped.
  - **The check this route must pass,** with the margins of the Step 6 interval rule, per cost type at its base q*, on evaluation folds 5 to 8: q* lies within 5 points of the range from the share of actuals below the quantile to the share at or below it, pooled (a range, because many sparse actuals and quantiles are both zero), and within 10 points on every evaluation fold; and the quantile has a lower pinball loss at level q* than the mean forecast used in its place.
  - **Fallback for a type that fails:** LightGBM quantile models at that level for folds 1 to 8, calibrated on folds 1 to 4 with the Step 6 tail shift, and checked again.
  - Quantiles are judged with pinball loss on evaluation folds only. The newsvendor cost of an order equals (c_u + c_o) times its pinball loss at q*, so the quantile judgement and the cost comparison agree by construction.
- **Three policies, compared on evaluation folds 5 to 8,** on rows with a known actual:
  - A: the same weekday last week (the `seasonal_naive` baseline, which reads data up to the cutoff only);
  - B: the LightGBM mean forecast;
  - C: the residual q* quantile of the row's cost type.

  Each is scored by cost (c_u x shortage + c_o x leftover), fill rate (units sold from the order over actual units) and waste rate (leftover units over ordered units), by cost type, by fold and in total.
- **Choice rule:** one policy for all types, the one with the lowest total evaluation cost at the base costs. A type where another policy is cheaper is reported, not switched.
- **Sensitivity:** c_u and c_o are each multiplied by 0.5, 1 and 1.5 (a 3 x 3 grid). q* is recomputed for each cell and policy C produced again at the new level.
- **Freeze plan for part B.**
  - Frozen: the LightGBM point model and the 0.1 and 0.9 quantile models (setting leaves63_min100); the quantile interval shifts and the residual shifts at each type's q*, both from **folds 1 to 4 only**, exactly as evaluated (shifts refitted on folds 1 to 8 were never evaluated, so the holdout would be their first test); the Step 6 family groups; the cost types, c_u, c_o and q*; the chosen policy; folds.json, holdout.json and the source modules used (features, gbm, intervals, decision, forecast). A manifest in data/processed/frozen/ holds the SHA-256 of each.
  - The final models are trained by the same procedure as every fold, with the cutoff at the development end (2017-07-30): training rows from 2014-05-01 to 2017-07-14, early stopping on 2017-07-15 to 2017-07-30 (100 rounds patience, at most 3,000). The tree count is the best iteration on that window, with no refit including the stopping window (as in Step 5). The same holds for the 0.1 and 0.9 models. Holdout features read sales up to 2017-07-30 only. The best iteration is reported against the range seen on the eight folds.
  - This plan was carried out as written in part B, with the additions listed there.
- **The residual route failed its check, and the fallback was not run, a deviation from the rule above.** Results on evaluation folds 5 to 8:

  | Type | q* | Share of actuals below / at or below the quantile | Worst fold gap | Pinball loss, quantile against mean forecast |
  |---|---|---|---|---|
  | fresh | 0.40 | 0.306 / 0.306 (9.4 points short) | 13.8 points | 2% higher |
  | packaged | 0.75 | 0.650 / 0.650 (10.0 points short) | 13.6 points | 21% lower |
  | slow | 0.50 | 0.467 / 0.510 (inside the range) | 1.1 points | 0.3% higher |

  - The shortfall is the evaluation-period under-forecast found in Step 6. On the calibration folds the same quantiles reach 0.367 (fresh) and 0.771 (packaged). Sales grew faster in folds 5 to 8, and shifts fitted on folds 1 to 4 cannot carry that growth. Fresh is also short on the calibration folds, because the calibration cells are family groups, not cost types.
  - The fallback would have taken 16 to 24 more LightGBM fits, 3 to 8 hours run one at a time. Quantile models calibrated on the same folds 1 to 4 would very likely fall short the same way: the Step 6 calibrated quantile models left 13.2% of evaluation actuals above their 0.9 bound against 10%. The residual route was therefore kept.
  - The coverage shortfall of the fresh and packaged quantiles is a known limitation, carried into the holdout run and the README.
  - Produced levels never crossed (0 of 215,392 rows before sorting).
- **Policy results on the evaluation folds, base costs** (reports/policy_comparison.csv, reports/figures/policy_cost.png):

  | Policy | Cost (share of sales) | Fill rate | Waste rate |
  |---|---|---|---|
  | A, same weekday last week | 0.068 | 0.843 | 0.070 |
  | B, mean forecast | 0.043 | 0.905 | 0.044 |
  | C, q* quantile | 0.039 | 0.918 | 0.064 |

  - **Chosen policy, by the rule: C.** It has the lowest total cost, 11% below B and 43% below A.
  - By type: C is cheapest for packaged (0.028 against 0.035 for B). For fresh, B is slightly cheaper (0.056 against 0.057), and for slow the two are within 0.3% (0.1570 against 0.1575). By the rule, no type is switched. C's gain is on packaged goods, which carry about 65% of sales and have a q* well above the median, and the cost sum is in sales units, so packaged dominates the total.
  - C is cheaper than B in every evaluation fold. A is the most expensive policy in every fold, though only just in fold 8 (0.041 against 0.040 for B), where the seasonal naive was unbiased.
  - **Sensitivity:** C has the lowest total cost in all nine cells of the 3 x 3 grid. By type, B is cheaper in exactly the 9 of 27 type-cells where q* lies between 0.40 and 0.57, by at most 3%. C is cheaper in every cell with q* at or below 0.33 or at or above 0.60: a quantile away from the middle adds what the mean cannot.
- **How the known weaknesses affect the policies.**
  - Under-forecasting during growth: B's fill rate falls from 0.916 on the slower-growing 70% of rows to 0.864 on the fastest-growing 30%. C's high packaged quantile makes up part of the gap (0.889), at the price of more waste (8.6% against 5.8% for B on those rows).
  - The fresh quantile at 0.40 orders below the forecast. It cuts waste to 2.5% but loses more sales than B, so on fresh the mean forecast is level with or better than the quantile.
  - Sparse families cost 17% of their sales under B and C and 24% under A, with fill rates of about 0.70. 34% of sparse actuals are zero, but at q* 0.50 the quantile is zero on only 7% of rows, because the log-scale cells pool sparse series with very different levels. No policy handles intermittent demand well, and such series would need a method for intermittent demand, which is beyond this project.

### Part B: freeze and the single holdout run

Logic in `src/forecast.py`, results in Part 3 of notebook 03. `src/holdout_report.py` only presents saved results, so it is not frozen.

- **Holdout sales were never loaded before the run.** `forecast.load_forecast_panel` reads the panel up to the cutoff with sales, and the holdout dates without sales, closure or recording flags (all three are known only once a day's sales are in). Calendar, holidays, promotions and store attributes, which are known in advance, are kept. The feature table is built by the same `features.build_features` as every fold. A test checks that this masked panel gives exactly the same window features as the full one.
- **The final run is fold 0**, a fold-shaped record with the cutoff at 2017-07-30 and the window from holdout.json, so `gbm.run_fold` and its masks are reused unchanged.
- **Final models** (fitted one per call with `python -m src.forecast --fit point|q10|q90`, 2 to 6 minutes each, with at least 5 GB free before each; 1,748,143 training rows):

  | Model | Best iteration | Range over folds 1 to 8 (median) |
  |---|---|---|
  | point | 433 | 140 to 2,736 (1,307) |
  | 0.1 quantile | 463 | 305 to 2,999 (2,301) |
  | 0.9 quantile | 1,403 | 865 to 2,998 (1,950) |

- **What was frozen** (data/processed/frozen/ and models/frozen/, with the SHA-256 of each item in data/processed/frozen/manifest.json, copied to reports/frozen_manifest.json): the three models; the quantile interval shifts and the residual shifts at q\* 0.40, 0.50 and 0.75, refitted from the saved backtest forecasts of folds 1 to 4 (the values Parts 1 and 2 used); the family groups; the cost table; the policy (C, the residual route, the deployed interval method); the feature and fit settings; folds.json and holdout.json; and the hashes of src/features.py, gbm.py, intervals.py, decision.py and forecast.py.
- **Additions to the freeze plan:**
  - panel.parquet and holiday_calendar.parquet are hashed too, as inputs of the final forecast;
  - `gbm.fit_cached` returns the model file it used, so the frozen copy is the exact model that was fitted. Fold forecasts do not change.
- **Rehearsal before the run.** The whole pipeline (freeze, sealed forecast, scoring, refusal after tampering) ran first on fold 8 as if it were the final fold, on development data, with output outside the project. It reproduced the saved fold 8 forecasts, calibrated intervals and seasonal moving average exactly, the q\* orders to rounding, and the Part 2 policy costs of fold 8.
- **Write-once run** (`forecast.run_holdout`):
  1. verify the manifest;
  2. forecast from the frozen files only;
  3. save the forecasts and record their hash (sealed) before any actual is read;
  4. read the actuals, score, and record the hash of every result.

  A rerun verifies the manifest, the sealed forecasts and every result against data/processed/holdout_run/holdout_run.json and loads them. Any difference raises and nothing is reported. The holdout was scored once, on 2026-12-08; the second notebook run reported "verified, not rescored".
- **Uncertainty.** 95% intervals come from 1,000 resamples of whole series (seed 42), since days within a series are correlated. The evaluation-fold mean and range are shown next to each holdout value (reports/holdout_vs_backtest.csv).
- **Holdout results** (1,729 series, 27,664 series-days, no closed store-day; reports/holdout_*.csv):

  | Model | WAPE | MASE | Bias | RMSLE |
  |---|---|---|---|---|
  | seasonal moving average (best baseline) | 0.176 (0.167 to 0.186) | 1.09 (0.98 to 1.21) | +0.006 | 0.539 |
  | LightGBM | 0.127 (0.119 to 0.134) | 0.92 (0.82 to 1.03) | +0.004 (-0.008 to +0.016) | 0.413 |

  - LightGBM's WAPE is 4.9 points (4.4 to 5.4) lower than the baseline's and lies inside its evaluation-fold range (0.112 to 0.179).
  - Calibrated 80% intervals: coverage 82.8% (82.1% to 83.4%), 8.6% of actuals below and 8.7% above, width 38% of sales. On the evaluation folds: 78.5% (73.3% to 82.3% by fold), 8.3% below and 13.2% above.
  - Order quantiles: the share of actuals below the q\* order is 0.408 for fresh (q\* 0.40), 0.760 for packaged (0.75), and 0.502 to 0.544 for slow (0.50).

  | Policy | Cost (share of sales) | Fill rate | Waste rate |
  |---|---|---|---|
  | A, same weekday last week | 0.055 | 0.899 | 0.105 |
  | B, mean forecast | 0.039 | 0.939 | 0.065 |
  | C, q\* quantile (chosen) | 0.035 | 0.945 | 0.090 |

  C minus B: -0.38 points of sales (-0.50 to -0.27). By type, C is cheapest for fresh (0.048 against 0.057 for B and 0.069 for A) and packaged (0.025 against 0.026 and 0.044). For slow, B and C are level (0.1995 and 0.2000; A 0.239).
- **Diagnostics after the run, with no change to any model, interval, cost or policy:**
  - The evaluation-fold under-forecast did not recur (bias +0.4%). Holdout sales were 9.5% above the same weekdays a year earlier, within the evaluation folds' range. The fastest-growing tenth of series is still under-forecast by 17%, but it holds 4% of sales, and slightly over-forecast middle deciles offset it.
  - This is why the order quantiles were on target and the misses balanced, where both fell short on the evaluation folds. One 16-day window does not show that the growth weakness is gone.
  - Sparse families: WAPE 0.63, 36% zero actuals. BOOKS is forecast at 4.5 times its sales. SCHOOL AND OFFICE SUPPLIES is forecast at 15% of its sales during its August back-to-school peak.
- **Known limitations, for the README:**
  - Observed sales are not demand: stockouts cap sales, so fill rate and waste are measured against sales, not true demand.
  - Every cost is an assumption; the data has no prices, margins or shelf life. The policy ranking held under a 50% change of each cost on the backtest folds.
  - The order quantiles depend on the level being right. Calibrated on folds 1 to 4, fresh and packaged fell about 10 points short of their levels on the evaluation folds, when sales grew faster than the model followed. On the holdout they were on target, but under fast growth they will order too little again.
  - Sparse and intermittent families (11 families) are poorly forecast by every model and would need a method for intermittent demand.
  - This is a backtest, not a promise of savings. Each day's order is judged on its own, with no stock carried over. A real retailer would add lead times, shelf life, minimum order and pack sizes, substitution between products, budget and space limits, and service-level targets.

## Step 8: App, tests, README

### Part A: line endings, app data, app and tests

- **Hashed files keep the exact bytes they were hashed with, from any clone.** Git stores every source file with LF, but src/gbm.py and src/intervals.py had CRLF line endings on disk when they were hashed at the freeze (a Windows checkout with `core.autocrlf=true`), while src/features.py, src/decision.py and src/forecast.py had LF. Forcing LF on all five would make a clone of gbm.py and intervals.py fail their frozen hashes, and re-hashing would change a frozen artifact. So .gitattributes pins each hashed text file to the line ending it was hashed with: LF for features.py, decision.py, forecast.py, reports/frozen_manifest.json, reports/holdout_run.json and the five reports/holdout_*.csv result copies; CRLF for gbm.py and intervals.py. The `eol` attribute overrides `core.autocrlf` and `core.eol`, so the bytes do not depend on the cloning machine. No file's bytes changed.
- **Checked from fresh clones.** The repository was cloned to a temporary folder outside the project three times (default settings, `core.autocrlf=false`, `core.autocrlf=input`). In each clone, every manifest entry that is committed (the five frozen sources) matched its frozen hash, reports/frozen_manifest.json matched the hash in the holdout run record, and the five holdout result copies matched theirs. The other 13 manifest entries (the three frozen models under models/frozen, the eight files under data/processed/frozen, the panel and the holiday calendar) are gitignored and never in a clone; they are rebuilt locally by the notebooks. The clones were deleted.
- **The app reads precomputed files only.** `.venv\Scripts\python.exe -m src.app_data` writes data/processed/app/ in about half a minute. It loads the frozen artifacts through `forecast.load_frozen`, which verifies every hash first, and refuses to run if a sealed holdout file changed. The app never imports LightGBM or the frozen forecast code. An app manifest records the hashes of the frozen manifest, the sealed holdout forecasts and every app file.
- **The holdout view shows the sealed forecasts unchanged.** Forecast, 80% interval and orders are copied row for row from data/processed/holdout_run/holdout_forecasts.parquet, so the app cannot show a holdout forecast that differs from the reported one. The actuals were first taken from the saved scored file; in part B they are read with `forecast.load_actuals`, the loader the holdout run used, which gives the same values (the rebuilt app files were byte-identical) and lets the app be built where only the sealed forecasts were restored.
- **The illustrative future forecast uses the frozen path with a later window.** For the test.csv dates (2017-08-16 to 2017-08-31), `forecast.forecast_from_frozen` runs with the frozen models, shifts and costs, and a window whose cutoff is 2017-08-15, so lags and baselines read sales up to that date (the holdout sales included, as any forecast made on 2017-08-15 would). Nothing is refitted. Future rows are built from test.csv promotions, the saved holiday calendar, paydays, the earthquake flag and store attributes, as Step 1 built the panel; sales are unknown and the closure and recording flags False, as in the holdout run. The same code reproduces the sealed holdout forecasts exactly when given the holdout window, which is a regression test.
- **Feature rows start 28 days before the cutoff.** `features.build_features` computes every lag and rolling window on the full history and then drops rows before `start`, so a later start gives identical window features with a smaller table. A toy test and the exact holdout reproduction confirm this.
- **Series that never sold are forecast as 0.** The 53 series with no sale up to 2017-08-15 have no history, so their illustrative forecast, interval and orders are 0. They have no holdout forecast, and the app says so.
- **The cost sidebar uses a precomputed quantile grid.** Changing c_u and c_o moves q\* = c_u / (c_u + c_o) to levels the frozen policy does not hold. The grid applies the same route as policy C (the LightGBM forecast moved by the calibration-fold quantile of its horizon day x family group log1p residuals) at levels 0.01 to 0.99, with shifts fitted by `intervals.fit_shifts` on calibration folds 1 to 4 only and sorted row by row. At the frozen q\* levels it reproduces the frozen shifts and the policy C orders exactly. The app uses the nearest level and labels these orders illustrative; the frozen policy, costs and holdout numbers are unchanged.
- **Per-series backtest scores come from the evaluation folds.** WAPE pooled over folds 5 to 8, MASE as the mean over those folds (missing where the scale is zero), and coverage of the deployed calibrated LightGBM quantile interval.
- **New tests.** The saved panel has one row per date, store and family over each active range and starts on a real sale; the app inputs go through `features.build_features` and give the holdout run's features; future rows carry only inputs known in advance; the frozen artifacts reproduce the sealed holdout forecasts exactly (forecasts only: the test refuses any read of actuals and checks that no sealed file changed); the quantile grid matches the frozen shifts and policy C; the app shows exactly the sealed holdout forecast for a series, labels both views and shows the demonstration notice. The check that every README number matches reports/results.json is added with the README in part B, where both files are written.
- **The app was started with Streamlit** on a local port, answered its health check and page request, and was stopped by process id with no server process left.

### Part B: results file, rebuild guard, README and final checks

- **A rebuild could have scored the holdout a second time; a guard now prevents it.** The write-once checks in `src/forecast.py` look at data/processed/frozen/, models/frozen/ and data/processed/holdout_run/, all gitignored. On a fresh clone those are empty, so notebook 03 would have frozen new artifacts and scored the holdout again. src/forecast.py is frozen and was not changed. Instead, a new module, `src/holdout_guard.py`, reads the two committed records (reports/frozen_manifest.json and reports/holdout_run.json), and Part 3 of notebook 03 calls it in place of `forecast.freeze` and `forecast.run_holdout`:
  - Local frozen files present: they must match the committed manifest byte for byte, and every hash is checked.
  - Local frozen files absent: every artifact is regenerated and hashed. If all hashes equal the committed manifest, the files are restored, with the committed manifest bytes, so the run record's manifest hash still matches. If any hash differs, nothing is restored, the differing files are listed, and the notebook finishes.
  - The holdout is never scored and no holdout result is written. The reported results are the committed CSVs in reports/, loaded only after each is checked against the run record. After an identical restore, the sealed holdout forecasts are regenerated (no actual is read) and kept only if they hash exactly as recorded, so the app can be built.
  - Holdout figures and post-run diagnostics need the scored rows, which stay local; on a clone those cells print a note and the committed figures are kept.
  - This changed no holdout number, frozen artifact or frozen source file; the README says so.
  - Tests (tests/test_holdout_guard.py) cover an identical rebuild (restored, never rescored), any difference (nothing written), changed sealed forecasts (not kept), a changed committed result (refused), and the real local state (verified). Every scoring function is replaced by one that fails the test if called.
- **Notebook 01 can no longer overwrite a frozen input with different bytes.** `data.save_processed` rewrote panel.parquet and holiday_calendar.parquet on every run, and both are hashed in the frozen manifest. `data.write_parquet_guarded` now writes to a temporary file first and refuses to replace a file listed in the committed manifest if the bytes differ. A missing file (a clone) is simply written.
- **Rebuild reproducibility was measured, not assumed.** In scratch folders outside the project, the panel and holiday calendar rebuilt from the raw CSVs, the final point model refitted from an empty cache (1.8 minutes), and the holdout forecasts regenerated from the frozen files were all byte-identical to the frozen or sealed versions. A simulated fresh clone (committed reports only) restored all 11 frozen files (three models, eight tables and settings), the manifest and the sealed forecasts; with one artifact changed, it restored nothing. Both runs replaced every scoring function with one that fails. Identical hashes on another machine need the same package versions and thread count, and may still differ with a different CPU or library build; the guard then restores nothing.
- **reports/results.json holds every number the README reports.** `python -m src.results` builds it from saved results only (committed holdout tables and record, backtest report tables, folds and holdout files). A few facts that are not results (Step 0 data inventory, settings, the measured rebuild check, rough run times) are constants in src/results.py with their source. A "display" map holds each value formatted as the README writes it. tests/test_readme_numbers.py checks that every number and date in the README's prose and tables is one of those strings, that the headline numbers appear, and that the file equals a fresh build.
- **A typo in the holdout findings was corrected.** Notebook 03 and this file gave the upper bound of LightGBM's holdout WAPE interval as 0.135; the saved bootstrap value is 0.1345, which rounds to 0.134. Only the text changed.
- **README, docs/summary.md and an MIT LICENSE were added.**
