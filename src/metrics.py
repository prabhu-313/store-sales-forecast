"""Forecast error metrics on the shared forecast table.

Only rows with a known actual are scored: the actual is missing on closed and
unrecorded days, which say nothing about demand.
"""

import numpy as np
import pandas as pd

SEASON_DAYS = 7
SERIES_KEY = ["store_nbr", "family"]


def _scored(actual, forecast) -> tuple[np.ndarray, np.ndarray]:
    actual = np.asarray(actual, dtype="float64")
    forecast = np.asarray(forecast, dtype="float64")
    keep = ~np.isnan(actual)
    return actual[keep], forecast[keep]


def wape(actual, forecast) -> float:
    """Weighted absolute percentage error: total absolute error over total actual."""
    actual, forecast = _scored(actual, forecast)
    return float(np.abs(actual - forecast).sum() / np.abs(actual).sum())


def bias(actual, forecast) -> float:
    """Total forecast minus total actual, relative to total actual.

    Positive means the forecast is too high on balance.
    """
    actual, forecast = _scored(actual, forecast)
    return float((forecast - actual).sum() / actual.sum())


def mase_scale(history: pd.DataFrame | pd.Series) -> pd.Series | float:
    """In-sample mean absolute error of the seasonal naive (same weekday last week).

    history: date x series matrix (or one series) of training data on a
    daily index. Pairs where either day is missing are skipped.
    """
    return (history - history.shift(SEASON_DAYS)).abs().mean()


def mase(actual, forecast, scale: float) -> float:
    """Mean absolute error scaled by the series' in-sample seasonal naive error.

    Missing (nan) when the scale is zero or unknown: a series that never
    changed in training gives no yardstick to scale by.
    """
    actual, forecast = _scored(actual, forecast)
    if not np.isfinite(scale) or scale == 0 or len(actual) == 0:
        return float("nan")
    return float(np.abs(actual - forecast).mean() / scale)


def mase_scales(wide: pd.DataFrame, folds: pd.DataFrame) -> pd.DataFrame:
    """MASE scale of every series on every fold, from data up to the fold cutoff."""
    out = []
    for _, fold in folds.iterrows():
        scale = mase_scale(wide.loc[: fold["cutoff"]]).rename("scale").reset_index()
        out.append(scale.assign(fold=int(fold["fold"])))
    return pd.concat(out, ignore_index=True)


def series_mase(table: pd.DataFrame, scales: pd.DataFrame) -> pd.DataFrame:
    """MASE per fold, model and series. Series with no scored row are left out."""
    scored = table[table["actual"].notna()]
    error = (scored["forecast"].astype("float64") - scored["actual"]).abs()
    keys = ["fold", "model", *SERIES_KEY]
    mae = error.groupby([scored[k] for k in keys], observed=True).mean().rename("mae").reset_index()
    out = mae.merge(scales, on=["fold", *SERIES_KEY], how="left", validate="many_to_one")
    usable = out["scale"].gt(0)  # a zero or missing scale cannot scale anything
    out["mase"] = (out["mae"] / out["scale"]).where(usable)
    return out


def score_by_fold(table: pd.DataFrame, scales: pd.DataFrame) -> pd.DataFrame:
    """One row per fold and model: WAPE, MASE (mean over series) and bias."""
    per_series = series_mase(table, scales)
    mase_summary = per_series.groupby(["fold", "model"], observed=True).agg(
        mase=("mase", "mean"),
        series_scored=("mase", "size"),
        series_skipped_mase=("mase", lambda s: int(s.isna().sum())),
    )
    totals = table.groupby(["fold", "model"], observed=True).apply(
        lambda g: pd.Series(
            {
                "wape": wape(g["actual"], g["forecast"]),
                "bias": bias(g["actual"], g["forecast"]),
                "rows_scored": int(g["actual"].notna().sum()),
            }
        ),
        include_groups=False,
    )
    out = totals.join(mase_summary).reset_index()
    out["rows_scored"] = out["rows_scored"].astype(int)
    return out[["fold", "model", "wape", "mase", "bias", "rows_scored", "series_scored", "series_skipped_mase"]]


def score_by(table: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    """Pooled WAPE and bias per group of keys (for breakdowns by family,
    horizon day or store type), with the actual volume behind each value."""
    scored = table[table["actual"].notna()]
    out = scored.groupby(keys, observed=True).apply(
        lambda g: pd.Series(
            {
                "wape": wape(g["actual"], g["forecast"]),
                "bias": bias(g["actual"], g["forecast"]),
                "actual_total": float(g["actual"].sum()),
            }
        ),
        include_groups=False,
    )
    return out.reset_index()
