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

- **Rules are fitted on development dates only.** Development data ends 16 days before the last training date (2017-07-30). Each series' first sale, the store opening dates behind closure detection, the inactive and dormant lists, and the outlier review use only those dates, and the rules are then applied to every row. The notebook refits each rule on all dates and counts the differences: inactive series, first sales and closures come out identical.
- **The panel covers every day of every active series.** The full date x store x family grid makes the 25 December dates explicit. The panel runs from each series' first sale to 2017-08-15: 2,450,500 rows, 1,729 series.
- **Closed days are kept as rows but marked.** Christmas (inserted), 1 January and temporary store closures (a whole store at zero across all 33 families after it opened) get `is_closed = True`, a `closure_reason` and sales 0. Later steps exclude them from training targets and metrics. Keeping the rows means lag arithmetic never has to skip missing dates.
- **Only leading zeros are dropped.** Zeros after the first sale are real zero sales, including the trailing zeros of 55 dormant series. 53 series that never sold are removed and get a constant zero forecast. The sales total is checked to be unchanged.
- **Status of every series is saved** in data/processed/series_status.csv: first sale, last development sale and `active`, `dormant` or `inactive`. It replaces a separate list of inactive series.
- **No sales value is changed.** The outlier review found earthquake-period bulk buying, one-day bulk orders, a level shift at a store reopening, and one probable recording error (store 39 MEATS on 2016-10-07). All are kept and logged in docs/data_quality_log.md.
- **The holiday calendar is location-aware and saved separately.** It has one row per date and store up to the last test date (holidays are known in advance) and is stored in data/processed/holiday_calendar.parquet.
  - Transferred rows are dropped, and their Transfer rows mark the observed day.
  - Regional entries join on state and local entries on city.
  - Days off (Holiday, Transfer, Bridge) are flagged by level. Additional days, make-up work days and events each have their own flag.
- **Paydays and the earthquake are calendar flags.** Paydays are the 15th and the month end. The earthquake period (2016-04-16 to 2016-05-16) is read from the holiday file's earthquake events rather than typed in.
- **Oil and transactions stay out of the panel.** Both are unknown for future dates, so keeping them in side tables (data/processed/oil.parquet, forward-filled, and data/processed/transactions.parquet) prevents unlagged use by accident.
- **Types are compact.** Sales stay float64 so the total check is exact (fractional sales are weights). Flags are booleans, and store attributes and family are categoricals. The panel takes about 100 MB in memory and 11 MB as parquet.
- **The notebook produces the files.** notebooks/01_data_and_exploration.ipynb runs `src.data.build_panel`, shows every rule's effect, asserts the checks and writes data/processed/.
