"""Precompute every file the Streamlit app reads, from the frozen artifacts.

Run once after the holdout run of Step 7 (a few minutes, mostly the feature
table):

    .venv\\Scripts\\python.exe -m src.app_data

The app then only reads data/processed/app/ and never scores anything. The
files are:

- series.parquet: every store x family series, its status, cost type and costs.
- history.parquet: model history (closed days blank) for the 60 days before
  the holdout through the last training date.
- holdout.parquet: the sealed holdout forecasts, copied row for row, with
  the holdout actuals for display. Nothing is recomputed or scored.
- future.parquet: an illustrative forecast for the test.csv dates
  (2017-08-16 to 2017-08-31) from the frozen models, with sales up to
  2017-08-15, its 80% interval and the three policies' orders.
- future_quantiles.parquet: the policy C quantile route at levels 0.01 to
  0.99, for the app's cost sidebar.
- backtest_scores.parquet: each series' LightGBM WAPE, MASE and interval
  coverage on the evaluation folds.
- app_manifest.json: hashes of the frozen manifest, the sealed forecasts and
  every file above.

Kept apart from src/forecast.py on purpose: that module is frozen and
hashed, and this one only calls it.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from src import app_view, backtest, data, decision, features, forecast, holdout_guard, intervals, metrics

# File names, folder and grid helpers are shared with the app (src/app_view.py).
APP_DIR, FILES, APP_MANIFEST, HISTORY_DAYS = app_view.APP_DIR, app_view.FILES, app_view.APP_MANIFEST, app_view.HISTORY_DAYS
level_column = app_view.level_column
FUTURE_FOLD = -1  # fold number of the illustrative future window (holdout is 0, backtest 1 to 8)
# Feature rows kept before a cutoff. Every lag and rolling window is still
# computed on the full history; this only drops rows nobody forecasts.
FEATURE_MARGIN_DAYS = 28
QUANTILE_LEVELS = [round(q, 2) for q in np.arange(0.01, 1.0, 0.01)]
SERIES_STATUS_PATH = data.PROCESSED_DIR / "series_status.csv"
KEYS = ["date", "store_nbr", "family"]


# ---------------------------------------------------------------- folds


def future_fold() -> pd.Series:
    """The illustrative window: the test.csv dates, cutoff the last training date."""
    start, end = data.load_test_date_range()
    return pd.Series({"fold": FUTURE_FOLD, "role": "illustrative", "cutoff": start - pd.Timedelta(days=1),
                      "window_start": start, "window_end": end})


def frozen_for(frozen: dict, fold: pd.Series) -> dict:
    """The frozen artifacts with another forecast window; models, shifts and costs unchanged."""
    return {**frozen, "fold": fold}


# --------------------------------------------------------------- inputs


def load_test_rows() -> pd.DataFrame:
    """test.csv keys and promotions: the only inputs known for the future dates."""
    df = data._query(f"""
        SELECT CAST(date AS DATE) AS date, CAST(store_nbr AS SMALLINT) AS store_nbr,
               family, CAST(onpromotion AS INTEGER) AS onpromotion
        FROM read_csv('{data._csv("test.csv")}', header = true)
    """)
    df["date"] = data._as_datetime(df["date"])
    return df


def future_panel_rows(
    test_rows: pd.DataFrame,
    history: pd.DataFrame,
    holiday_calendar: pd.DataFrame,
    holidays: pd.DataFrame,
    stores: pd.DataFrame,
) -> pd.DataFrame:
    """Panel rows for future dates, built as Step 1 built the panel.

    Only series that are in the panel (sold at least once) get rows. Sales
    are unknown, and a day is not known to be closed or unrecorded until its
    sales are in, so those flags are False, as in forecast.load_forecast_panel.
    """
    series = history[backtest.SERIES_KEY].drop_duplicates().astype({"family": str})
    rows = test_rows.astype({"family": str}).merge(series, on=backtest.SERIES_KEY, how="inner")
    rows = rows.merge(holiday_calendar, on=["date", "store_nbr"], how="left", validate="many_to_one")
    rows = data.add_payday_flags(rows)
    rows = data.add_earthquake_flag(rows, holidays)
    rows = data.join_stores(rows, stores)
    rows = rows.assign(sales_model=np.nan, is_closed=False, is_unrecorded=False)
    columns = ["date", *features.PANEL_COLUMNS]
    assert rows[columns].notna().drop(columns="sales_model").all().all(), "a future row has a missing input"
    # The history's dtypes, so category codes match the ones the models were trained on.
    return rows[columns].astype(history[columns].dtypes.to_dict())


def future_panel(fold: pd.Series) -> pd.DataFrame:
    """Panel with sales up to the fold cutoff and future rows from test.csv."""
    history = forecast.load_forecast_panel(fold["cutoff"], fold["cutoff"])
    future = future_panel_rows(
        load_test_rows(),
        history,
        pd.read_parquet(forecast.HOLIDAY_CALENDAR_PATH),
        data.load_holidays(),
        data.load_stores(),
    )
    panel = pd.concat([history, future], ignore_index=True)
    for column, dtype in history.dtypes.items():
        panel[column] = panel[column].astype(dtype)
    return panel


def window_inputs(
    panel: pd.DataFrame,
    fold: pd.Series,
    holiday_calendar: pd.DataFrame | None = None,
    carnival: pd.DatetimeIndex | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Feature table and sales history for one window, as forecast.build_forecast_inputs
    builds them: the same features.build_features on the same panel columns.
    The calendar and Carnival dates default to the saved ones."""
    if holiday_calendar is None:
        holiday_calendar = pd.read_parquet(forecast.HOLIDAY_CALENDAR_PATH)
    if carnival is None:
        carnival = data.carnival_dates(data.load_holidays())
    start = fold["cutoff"] - pd.Timedelta(days=FEATURE_MARGIN_DAYS)
    table = features.build_features(panel, holiday_calendar, carnival, start=start)
    wide = backtest.wide_history(panel).loc[: fold["cutoff"]]
    return table, wide


def window_forecast(panel: pd.DataFrame, fold: pd.Series, frozen: dict) -> pd.DataFrame:
    """Forecast, interval and orders of one window from the frozen artifacts
    (forecast.forecast_from_frozen). Reads no actual."""
    table, wide = window_inputs(panel, fold)
    return forecast.forecast_from_frozen(table, wide, frozen_for(frozen, fold))


# ------------------------------------------------------------ quantiles


def residual_grid_shifts(frozen: dict, levels: list[float] = QUANTILE_LEVELS) -> pd.DataFrame:
    """Shifts of the policy C quantile route at every level, fitted exactly as
    the frozen ones: LightGBM backtest forecasts, calibration folds only."""
    folds = backtest.load_folds()
    rows = forecast.backtest_rows(folds, frozen["groups"])
    keys = intervals.CELL_KEYS
    return pd.concat(
        [intervals.fit_shifts(rows, folds, "forecast", q, keys).assign(level=q) for q in levels], ignore_index=True
    )


def quantile_grid(rows: pd.DataFrame, shifts: pd.DataFrame) -> pd.DataFrame:
    """Every level's quantile for every row, sorted so no two levels cross."""
    levels = sorted(shifts["level"].unique())
    matrix = np.column_stack(
        [intervals.apply_shift(rows, shifts[shifts["level"] == q], "forecast", intervals.CELL_KEYS) for q in levels]
    )
    matrix, _ = decision.sort_quantiles(matrix)
    # float64, as policy C orders are, so the frozen levels match them exactly.
    out = pd.DataFrame(matrix, columns=[level_column(q) for q in levels])
    return pd.concat([rows[KEYS].reset_index(drop=True), out], axis=1)


# ------------------------------------------------------------ app files


def series_table(frozen: dict, holdout: pd.DataFrame) -> pd.DataFrame:
    """Every series with its status, cost type, frozen costs and whether it was forecast."""
    status = pd.read_csv(SERIES_STATUS_PATH)[["store_nbr", "family", "first_sale", "status"]]
    status["cost_type"] = decision.cost_type_of(status["family"]).to_numpy()
    costs = frozen["costs"][["cost_type", "c_u", "c_o", "q_star"]]
    out = status.merge(costs, on="cost_type", how="left", validate="many_to_one")
    forecast_series = holdout[["store_nbr", "family"]].drop_duplicates().assign(in_holdout=True)
    out = out.merge(forecast_series, on=["store_nbr", "family"], how="left")
    out["in_holdout"] = out["in_holdout"].fillna(False).astype(bool)
    return out.astype({"store_nbr": "int16"})


def history_table(holdout_start: pd.Timestamp, last_date: pd.Timestamp) -> pd.DataFrame:
    """Model history from HISTORY_DAYS before the holdout through the last training date."""
    first = holdout_start - pd.Timedelta(days=HISTORY_DAYS)
    columns = [*KEYS, *forecast.SALES_COLUMNS]
    panel = pd.read_parquet(data.PANEL_PATH, columns=columns,
                            filters=[("date", ">=", first), ("date", "<=", last_date)])
    out = panel[KEYS].assign(sales=backtest.model_history(panel).astype("float32"))
    return out.astype({"family": str, "store_nbr": "int16"}).sort_values(KEYS).reset_index(drop=True)


def holdout_table(fold: pd.Series) -> pd.DataFrame:
    """The sealed holdout forecasts with the holdout actuals, for display only.

    The actuals are read with the same loader the holdout run used, so they
    equal the scored file's; reading them here scores nothing. This keeps
    the app buildable on a clone, where only the sealed forecasts are restored.
    """
    sealed = pd.read_parquet(forecast.RUN_DIR / forecast.FORECASTS_NAME)
    actuals = forecast.load_actuals(fold)
    out = sealed.merge(actuals, on=KEYS, how="left", validate="one_to_one")
    assert len(out) == len(sealed)
    return out[[*KEYS, "horizon_day", "forecast", "lower_80", "upper_80", "actual", "last_week", "order_quantile"]]


def future_table(rows: pd.DataFrame, all_series: pd.DataFrame, fold: pd.Series) -> pd.DataFrame:
    """Forecast rows for every series and test date; series that never sold get 0."""
    columns = ["horizon_day", "forecast", "lower_80", "upper_80", "last_week", "order_quantile"]
    forecast_rows = rows[[*KEYS, *columns]].astype({"family": str, "store_nbr": "int16"})
    dates = pd.date_range(fold["window_start"], fold["window_end"], freq="D")
    grid = all_series[["store_nbr", "family"]].merge(pd.DataFrame({"date": dates}), how="cross")[KEYS]
    out = grid.merge(forecast_rows, on=KEYS, how="left", validate="one_to_one")
    out["horizon_day"] = (out["date"] - fold["cutoff"]).dt.days.astype("int8")
    never_sold = out["forecast"].isna()
    # A series with no sale up to the cutoff has no history to forecast from: 0 units.
    out.loc[never_sold, ["forecast", "lower_80", "upper_80", "last_week", "order_quantile"]] = 0.0
    out["never_sold"] = never_sold
    return out.sort_values(KEYS).reset_index(drop=True)


def backtest_scores() -> pd.DataFrame:
    """Per series on the evaluation folds: LightGBM WAPE (pooled over the
    folds), MASE (mean over the folds) and coverage of the deployed interval."""
    folds = backtest.load_folds()
    evaluation = folds.loc[folds["role"] == "evaluation", "fold"].tolist()
    point = pd.read_parquet(backtest.FORECASTS_DIR / "lgbm.parquet", filters=[("fold", "in", evaluation)],
                            columns=["store_nbr", "family", "fold", "model", "forecast", "actual"])
    point = point.astype({"family": str})
    scored = point[point["actual"].notna()]
    error = (scored["forecast"] - scored["actual"]).abs()
    sums = pd.DataFrame({"error": error, "actual": scored["actual"]}).groupby(
        [scored["store_nbr"], scored["family"]]).sum()
    wape = (sums["error"] / sums["actual"]).where(sums["actual"] > 0).rename("wape")

    scales = pd.read_parquet(backtest.FORECASTS_DIR / "mase_scales.parquet").astype({"family": str})
    mase = metrics.series_mase(point, scales).groupby(["store_nbr", "family"])["mase"].mean()

    bounds = pd.read_parquet(backtest.FORECASTS_DIR / "intervals.parquet",
                             filters=[("method", "==", forecast.INTERVAL_METHOD), ("fold", "in", evaluation)],
                             columns=["store_nbr", "family", "actual", "lower_80", "upper_80"])
    bounds = bounds[bounds["actual"].notna()].astype({"family": str})
    inside = (bounds["actual"] >= bounds["lower_80"]) & (bounds["actual"] <= bounds["upper_80"])
    coverage = inside.groupby([bounds["store_nbr"], bounds["family"]]).mean().rename("coverage")
    days = scored.groupby(["store_nbr", "family"]).size().rename("days_scored")
    out = pd.concat([wape, mase, coverage, days], axis=1).reset_index()
    out["folds"] = ", ".join(str(f) for f in evaluation)
    return out.astype({"store_nbr": "int16"})


# ---------------------------------------------------------------- build


def build(app_dir: Path = APP_DIR) -> dict:
    """Write every app file and the app manifest. Returns the manifest."""
    if not (forecast.FROZEN_DIR / forecast.MANIFEST_NAME).exists():
        raise forecast.FrozenArtifactError(
            "the app needs the original frozen artifacts: run notebook 03, which restores them only "
            "if the rebuild is identical to the frozen ones")
    frozen = forecast.load_frozen()  # verifies every frozen hash first
    sealed_path = forecast.RUN_DIR / forecast.FORECASTS_NAME
    record, _ = holdout_guard.tracked_results()  # the committed record and result copies, checked
    if forecast._mismatches(record["forecasts"]):
        raise forecast.FrozenArtifactError("the sealed holdout forecasts are missing or changed")

    fold = future_fold()
    holdout = holdout_table(frozen["fold"])
    rows = window_forecast(future_panel(fold), fold, frozen)
    all_series = series_table(frozen, holdout)
    future = future_table(rows, all_series, fold)
    grid = quantile_grid(rows, residual_grid_shifts(frozen))
    grid = future[KEYS].merge(grid.astype({"family": str, "store_nbr": "int16"}), on=KEYS, how="left")
    grid = grid.fillna(0.0)  # never-selling series order nothing at any level

    tables = {
        "series": all_series,
        "history": history_table(frozen["fold"]["window_start"], fold["cutoff"]),
        "holdout": holdout,
        "future": future,
        "future_quantiles": grid,
        "backtest_scores": backtest_scores(),
    }
    app_dir.mkdir(parents=True, exist_ok=True)
    hashes = {}
    for name, frame in tables.items():
        path = app_dir / FILES[name]
        frame.to_parquet(path, index=False)
        hashes[FILES[name]] = forecast.sha256_file(path)
    manifest = {
        "frozen_manifest_sha256": forecast.sha256_file(forecast.FROZEN_DIR / forecast.MANIFEST_NAME),
        "sealed_holdout_forecasts_sha256": forecast.sha256_file(sealed_path),
        "future_window": [fold["window_start"].date().isoformat(), fold["window_end"].date().isoformat()],
        "future_crossed_q10_q90": int(rows.attrs["crossed_q10_q90"]),
        "rows": {name: len(frame) for name, frame in tables.items()},
        "sha256": hashes,
    }
    (app_dir / APP_MANIFEST).write_bytes(forecast._json_bytes(manifest))
    return manifest


def main() -> None:
    manifest = build()
    print(json.dumps({k: v for k, v in manifest.items() if k != "sha256"}, indent=2))


if __name__ == "__main__":
    main()
