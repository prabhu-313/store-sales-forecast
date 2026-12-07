"""Simple baseline forecasts that every model must beat.

Every baseline reads a date x series matrix of model history cut at the fold
cutoff, so no value after the cutoff can reach a forecast. Missing days
(closed stores, unrecorded families) are skipped, never averaged in as zeros.
"""

import pandas as pd

from src import backtest

SEASON_DAYS = 7
SEASONAL_WEEKS = 4  # same-weekday values looked at by the seasonal baselines
BASELINE_MODELS = ["naive", "seasonal_naive", "ma7", "ma28", "seasonal_ma"]


def _per_weekday(values: pd.DataFrame, window_dates: pd.DatetimeIndex) -> pd.DataFrame:
    """Spread a weekday x series table onto the window dates."""
    return values.reindex(window_dates.day_of_week).set_axis(window_dates)


def _flat(values: pd.Series, window_dates: pd.DatetimeIndex) -> pd.DataFrame:
    """Repeat one value per series on every window date."""
    return pd.DataFrame([values.to_numpy()] * len(window_dates), index=window_dates, columns=values.index)


def baseline_forecasts(
    history: pd.DataFrame, window_dates: pd.DatetimeIndex
) -> tuple[dict[str, pd.DataFrame], dict[str, int]]:
    """Forecast every series in history for the window dates with each baseline.

    history: date x series matrix ending on the cutoff, missing where a day
    says nothing about demand. Returns {model: date x series forecasts} and
    the number of series per model that fell back to the naive value.
    """
    # Last valid value at or before the cutoff; 0 only if a series has none.
    naive = history.ffill().iloc[-1].fillna(0.0)
    recent = history.iloc[-SEASON_DAYS * SEASONAL_WEEKS :]
    by_weekday = recent.groupby(recent.index.day_of_week)

    raw = {
        "naive": _flat(naive, window_dates),
        # groupby.last skips missing values: the latest valid same weekday.
        "seasonal_naive": _per_weekday(by_weekday.last(), window_dates),
        "ma7": _flat(history.iloc[-7:].mean(), window_dates),
        "ma28": _flat(history.iloc[-28:].mean(), window_dates),
        "seasonal_ma": _per_weekday(by_weekday.mean(), window_dates),
    }
    forecasts, fallbacks = {}, {}
    for model, values in raw.items():
        # A series with no valid day in the window (a store closed through the
        # cutoff) gets its last known value instead.
        missing = values.isna()
        fallbacks[model] = int(missing.any().sum())
        filled = values.where(~missing, _flat(naive, window_dates))
        forecasts[model] = filled.clip(lower=0.0)
    return forecasts, fallbacks


def _to_long(forecasts: pd.DataFrame, model: str) -> pd.DataFrame:
    long = forecasts.rename_axis(index="date").stack(backtest.SERIES_KEY, future_stack=True)
    long = long.rename("forecast").reset_index()
    return long.assign(model=model)


def run_fold(panel: pd.DataFrame, wide: pd.DataFrame, fold: pd.Series) -> tuple[pd.DataFrame, dict]:
    """Shared forecast table rows for every baseline on one fold."""
    series = backtest.series_started_by(panel, fold["cutoff"])
    history = wide.loc[: fold["cutoff"], series]
    window_dates = pd.date_range(fold["window_start"], fold["window_end"], freq="D")
    forecasts, fallbacks = baseline_forecasts(history, window_dates)

    long = pd.concat([_to_long(f, model) for model, f in forecasts.items()], ignore_index=True)
    actuals = backtest.window_actuals(panel, fold)
    table = long.merge(actuals, on=["date", *backtest.SERIES_KEY], how="left", validate="many_to_one")
    table["fold"] = int(fold["fold"])
    info = {
        "fold": int(fold["fold"]),
        "series": len(series),
        "series_not_started": panel.groupby(backtest.SERIES_KEY, observed=True).ngroups - len(series),
        **{f"fallback_{m}": n for m, n in fallbacks.items()},
    }
    return table, info


def run_baselines(panel: pd.DataFrame, folds: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """All baselines on all folds, in the shared forecast table format."""
    wide = backtest.wide_history(panel)
    tables, infos = [], []
    for _, fold in folds.iterrows():
        table, info = run_fold(panel, wide, fold)
        tables.append(table)
        infos.append(info)
    table = pd.concat(tables, ignore_index=True)[backtest.FORECAST_COLUMNS]
    table = table.astype({"forecast": "float32", "actual": "float32", "fold": "int8", "model": "category"})
    return table, pd.DataFrame(infos)
