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
