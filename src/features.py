"""Feature table for the global LightGBM model.

One row per store, family and date. Every input taken from sales is at least
MIN_LAG days old, the length of the forecast horizon, so a row dated up to
16 days after a cutoff reads sales only up to that cutoff. That makes one
table valid for every fold and for the final forecast: a model trained on
rows up to a cutoff predicts the next 16 days from the same table.

Everything else is known in advance for the target date: the calendar,
location-aware holidays and the promotion counts.

Every column is described in docs/feature_dictionary.md.
"""

import numpy as np
import pandas as pd

from src import backtest

MIN_LAG = 16  # the forecast horizon: no sales value younger than this is used
SALES_LAGS = [16, 17, 21, 28, 35, 364]
ROLLING_WINDOWS = [7, 14, 28]
SCALE_WINDOW = 364  # long-window level of the series
SCALE_MIN_DAYS = 28  # fewer observed days than this give no scale
PROMO_WINDOW = 28
MONTH_START_DAYS = 5  # days 1 to 5 sell 10 to 15% more (Step 2 finding)
HOLIDAY_DISTANCE_CAP = 30  # days; "no day off within 30 days" is one value

SALES_FEATURES = (
    [f"sales_lag_{lag}" for lag in SALES_LAGS]
    + [f"sales_roll_{stat}_{w}" for w in ROLLING_WINDOWS for stat in ["mean", "std", "min", "max", "zero_share"]]
    + ["sales_scale_364"]
)
CALENDAR_FEATURES = [
    "day_of_week",
    "day_of_month",
    "month",
    "week_of_year",
    "is_payday_15",
    "is_payday_month_end",
    "days_to_payday",
    "is_month_start",
]
HOLIDAY_FEATURES = [
    "hol_national_other",
    "is_carnival",
    "hol_regional",
    "hol_local",
    "hol_additional",
    "hol_work_day",
    "hol_event",
    "is_earthquake_period",
    "days_to_holiday",
    "days_since_holiday",
]
PROMO_FEATURES = ["onpromotion", "promo_mean_28", "promo_relative"]
CATEGORICAL_FEATURES = ["store_nbr", "family", "store_type", "cluster", "city", "state"]
FEATURE_COLUMNS = SALES_FEATURES + CALENDAR_FEATURES + HOLIDAY_FEATURES + PROMO_FEATURES + CATEGORICAL_FEATURES

PANEL_COLUMNS = [
    "store_nbr",
    "family",
    "sales_model",
    "is_closed",
    "is_unrecorded",
    "onpromotion",
    "hol_national",
    "hol_regional",
    "hol_local",
    "hol_additional",
    "hol_work_day",
    "hol_event",
    "is_payday_15",
    "is_payday_month_end",
    "is_earthquake_period",
    "store_type",
    "cluster",
    "city",
    "state",
]


# ------------------------------------------------------------ sales


def sales_feature_matrices(wide: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Date x series matrices of every sales feature.

    wide: model history on a daily index, missing on closed and unrecorded
    days. Shifting by at least MIN_LAG rows (days) before any window makes
    every value at least MIN_LAG days old. Windows skip missing days.
    """
    out = {f"sales_lag_{lag}": wide.shift(lag) for lag in SALES_LAGS}
    old = wide.shift(MIN_LAG)
    is_zero = (old == 0).astype("float32").where(old.notna())
    for w in ROLLING_WINDOWS:
        roll = old.rolling(w, min_periods=1)
        out[f"sales_roll_mean_{w}"] = roll.mean()
        out[f"sales_roll_std_{w}"] = roll.std()
        out[f"sales_roll_min_{w}"] = roll.min()
        out[f"sales_roll_max_{w}"] = roll.max()
        out[f"sales_roll_zero_share_{w}"] = is_zero.rolling(w, min_periods=1).mean()
    out["sales_scale_364"] = old.rolling(SCALE_WINDOW, min_periods=SCALE_MIN_DAYS).mean()
    return out


def _cell_positions(rows: pd.DataFrame, wide: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Row and column position in wide of every row, for fast lookups."""
    date_pos = wide.index.get_indexer(rows["date"])
    series = pd.MultiIndex.from_arrays([rows["store_nbr"], rows["family"]])
    series_pos = wide.columns.get_indexer(series)
    assert (date_pos >= 0).all() and (series_pos >= 0).all(), "a row is missing from the matrix"
    return date_pos, series_pos


# --------------------------------------------------------- calendar


def calendar_features(dates: pd.Series) -> pd.DataFrame:
    """Calendar inputs; all known in advance."""
    day = dates.dt.day
    days_in_month = dates.dt.days_in_month
    # Paydays are the 15th and the month end: the next one is whichever comes first.
    days_to_payday = np.where(day <= 15, 15 - day, days_in_month - day)
    return pd.DataFrame(
        {
            "day_of_week": dates.dt.day_of_week,
            "day_of_month": day,
            "month": dates.dt.month,
            "week_of_year": dates.dt.isocalendar().week.astype("int64"),
            "is_payday_15": day == 15,
            "is_payday_month_end": day == days_in_month,
            "days_to_payday": days_to_payday,
            "is_month_start": day <= MONTH_START_DAYS,
        },
        index=dates.index,
    )


def holiday_distances(holiday_calendar: pd.DataFrame) -> pd.DataFrame:
    """Per store and date: days to the next and since the last day off.

    A day off is a national, regional or local holiday at the store's
    location (holiday_calendar.is_holiday). The calendar is known in advance.
    Distances are capped, so far from any holiday one value stands for "none
    near". Near the end of the calendar the next holiday may be unknown and
    the cap is used as well.
    """
    out = []
    for store, rows in holiday_calendar.groupby("store_nbr"):
        dates = rows["date"].to_numpy()
        day_off = dates[rows["is_holiday"].to_numpy()]
        cap = np.timedelta64(HOLIDAY_DISTANCE_CAP, "D")
        if len(day_off) == 0:
            to_next = since = np.full(len(dates), cap)
        else:
            nxt = np.searchsorted(day_off, dates, side="left")
            prev = np.searchsorted(day_off, dates, side="right") - 1
            to_next = np.where(nxt < len(day_off), day_off[np.minimum(nxt, len(day_off) - 1)] - dates, cap)
            since = np.where(prev >= 0, dates - day_off[np.maximum(prev, 0)], cap)
        out.append(
            pd.DataFrame(
                {
                    "date": dates,
                    "store_nbr": store,
                    "days_to_holiday": np.minimum(to_next, cap) / np.timedelta64(1, "D"),
                    "days_since_holiday": np.minimum(since, cap) / np.timedelta64(1, "D"),
                }
            )
        )
    return pd.concat(out, ignore_index=True)


# ------------------------------------------------------------ table


def build_features(
    panel: pd.DataFrame,
    holiday_calendar: pd.DataFrame,
    carnival: pd.DatetimeIndex,
    start: pd.Timestamp | None = None,
) -> pd.DataFrame:
    """Feature table: keys, target y (model history) and FEATURE_COLUMNS.

    panel: rows of PANEL_COLUMNS plus date, one per store, family and date.
    start: first date to keep. Earlier rows still feed the lags.
    """
    panel = panel.sort_values(["date", *backtest.SERIES_KEY]).reset_index(drop=True)
    wide = backtest.wide_history(panel)
    keep = panel["date"] >= start if start is not None else np.ones(len(panel), dtype=bool)
    rows = panel.loc[keep].reset_index(drop=True)

    table = rows[["date", "store_nbr", "family"]].copy()
    table["y"] = backtest.model_history(rows).astype("float32")

    date_pos, series_pos = _cell_positions(rows, wide)
    for name, matrix in sales_feature_matrices(wide).items():
        table[name] = matrix.to_numpy(dtype="float32")[date_pos, series_pos]
    del wide

    table = table.join(calendar_features(rows["date"]))

    is_carnival = rows["date"].isin(carnival)
    table["hol_national_other"] = rows["hol_national"] & ~is_carnival
    table["is_carnival"] = is_carnival
    for column in ["hol_regional", "hol_local", "hol_additional", "hol_work_day", "hol_event", "is_earthquake_period"]:
        table[column] = rows[column]
    distances = holiday_distances(holiday_calendar)
    table = table.merge(distances, on=["date", "store_nbr"], how="left", validate="many_to_one")

    # Promotion counts are known in advance for every date up to the target,
    # so a window ending on the target date uses no unknown value.
    promo_wide = panel.pivot_table(
        index="date", columns=backtest.SERIES_KEY, values="onpromotion", observed=True, dropna=False
    ).astype("float32")
    promo_wide = promo_wide.reindex(pd.date_range(promo_wide.index.min(), promo_wide.index.max(), freq="D"))
    promo_mean = promo_wide.rolling(PROMO_WINDOW, min_periods=1).mean()
    date_pos, series_pos = _cell_positions(rows, promo_mean)
    table["onpromotion"] = rows["onpromotion"].to_numpy(dtype="float32")
    table["promo_mean_28"] = promo_mean.to_numpy()[date_pos, series_pos]
    table["promo_relative"] = table["onpromotion"] / (table["promo_mean_28"] + 1.0)

    # Categories as integer codes of fixed category lists, never fitted on data.
    table["store_nbr"] = rows["store_nbr"].astype("int16")
    table["family_code"] = rows["family"].cat.codes.astype("int16")
    for column in ["store_type", "city", "state"]:
        table[column] = rows[column].cat.codes.astype("int16")
    table["cluster"] = rows["cluster"].astype("int16")

    numeric = [c for c in FEATURE_COLUMNS if c not in CATEGORICAL_FEATURES]
    table[numeric] = table[numeric].astype("float32")
    return table


def model_matrix(table: pd.DataFrame) -> pd.DataFrame:
    """The FEATURE_COLUMNS of a feature table, with family as its integer code."""
    return table.drop(columns="family").rename(columns={"family_code": "family"})[FEATURE_COLUMNS]
