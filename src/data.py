"""Load the raw Kaggle files and build the cleaned daily store x family panel.

Every rule that is decided from sales values (which series never sell, which
store-days are closures, which values are outliers) is fitted on development
dates only, then applied mechanically to every row. That keeps the final
holdout from shaping the cleaning.
"""

import hashlib
import json
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
PANEL_PATH = PROCESSED_DIR / "panel.parquet"
HOLDOUT_PATH = PROCESSED_DIR / "holdout.json"
# Tracked copy of the Step 7 frozen manifest: lists the processed files the
# frozen forecast hashed, which a rebuild must never silently replace.
FROZEN_MANIFEST_PATH = PROJECT_ROOT / "reports" / "frozen_manifest.json"

HORIZON_DAYS = 16  # forecast horizon, and the length of the final holdout
REFERENCE_SALES_TOTAL = 1_073_644_952.2  # sum of train.csv sales, measured in Step 0
DORMANT_WINDOW_DAYS = 28  # no sale in this many final days marks a series as dormant
DAY_OFF_TYPES = ("Holiday", "Transfer", "Bridge")
EARTHQUAKE_PREFIX = "Terremoto Manabi"
CARNIVAL_DESCRIPTION = "Carnaval"
KEY = ["store_nbr", "family", "date"]
HOLIDAY_FLAGS = [
    "hol_national",
    "hol_regional",
    "hol_local",
    "hol_additional",
    "hol_work_day",
    "hol_event",
]


# ---------------------------------------------------------------- loading


def _query(sql: str) -> pd.DataFrame:
    with duckdb.connect() as con:
        return con.sql(sql).df()


def _csv(name: str) -> str:
    # DuckDB wants forward slashes, also on Windows.
    return (RAW_DIR / name).as_posix()


def _as_datetime(values: pd.Series) -> pd.Series:
    # One resolution everywhere, so merges on date never mix units.
    return pd.to_datetime(values).astype("datetime64[ns]")


def load_train() -> pd.DataFrame:
    """train.csv without the row id, with compact types."""
    df = _query(f"""
        SELECT CAST(date AS DATE) AS date,
               CAST(store_nbr AS SMALLINT) AS store_nbr,
               family,
               CAST(sales AS DOUBLE) AS sales,
               CAST(onpromotion AS INTEGER) AS onpromotion
        FROM read_csv('{_csv("train.csv")}', header = true)
    """)
    df["date"] = _as_datetime(df["date"])
    return df


def load_stores() -> pd.DataFrame:
    df = _query(f"""
        SELECT CAST(store_nbr AS SMALLINT) AS store_nbr, city, state,
               type AS store_type, CAST(cluster AS SMALLINT) AS cluster
        FROM read_csv('{_csv("stores.csv")}', header = true)
    """)
    return df


def load_holidays() -> pd.DataFrame:
    df = _query(f"""
        SELECT CAST(date AS DATE) AS date, type, locale, locale_name,
               description, CAST(transferred AS BOOLEAN) AS transferred
        FROM read_csv('{_csv("holidays_events.csv")}', header = true)
    """)
    df["date"] = _as_datetime(df["date"])
    return df


def load_oil() -> pd.DataFrame:
    df = _query(f"""
        SELECT CAST(date AS DATE) AS date, CAST(dcoilwtico AS DOUBLE) AS oil_price
        FROM read_csv('{_csv("oil.csv")}', header = true)
    """)
    df["date"] = _as_datetime(df["date"])
    return df


def load_transactions() -> pd.DataFrame:
    df = _query(f"""
        SELECT CAST(date AS DATE) AS date, CAST(store_nbr AS SMALLINT) AS store_nbr,
               CAST(transactions AS INTEGER) AS transactions
        FROM read_csv('{_csv("transactions.csv")}', header = true)
    """)
    df["date"] = _as_datetime(df["date"])
    return df


def load_test_date_range() -> tuple[pd.Timestamp, pd.Timestamp]:
    """First and last date of test.csv: the holiday calendar must reach them."""
    df = _query(f"""
        SELECT MIN(CAST(date AS DATE)) AS first, MAX(CAST(date AS DATE)) AS last
        FROM read_csv('{_csv("test.csv")}', header = true)
    """)
    return pd.Timestamp(df.loc[0, "first"]), pd.Timestamp(df.loc[0, "last"])


# ------------------------------------------------------ final holdout


def last_train_date() -> pd.Timestamp:
    df = _query(f"SELECT MAX(CAST(date AS DATE)) AS last FROM read_csv('{_csv('train.csv')}', header = true)")
    return pd.Timestamp(df.loc[0, "last"])


def save_holdout_range(last_date: pd.Timestamp | None = None, path: Path = HOLDOUT_PATH) -> dict:
    """Write the final holdout (the last HORIZON_DAYS dates of train.csv) to a file.

    Write-once: an existing file is checked, never overwritten, so the holdout
    cannot drift if the raw data or this code changes later.
    """
    last_date = last_train_date() if last_date is None else pd.Timestamp(last_date)
    start = last_date - pd.Timedelta(days=HORIZON_DAYS - 1)
    record = {
        "start": start.date().isoformat(),
        "end": last_date.date().isoformat(),
        "days": HORIZON_DAYS,
        "source": f"last {HORIZON_DAYS} dates of train.csv",
    }
    if path.exists():
        saved = json.loads(path.read_text(encoding="utf-8"))
        if saved != record:
            raise ValueError(f"{path.name} already holds a different holdout: {saved}")
        return saved
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    return record


def load_holdout_range(path: Path = HOLDOUT_PATH) -> tuple[pd.Timestamp, pd.Timestamp]:
    """First and last date of the final holdout, read from the saved file."""
    record = json.loads(path.read_text(encoding="utf-8"))
    return pd.Timestamp(record["start"]), pd.Timestamp(record["end"])


def development_end(path: Path = HOLDOUT_PATH) -> pd.Timestamp:
    """Last development date: the day before the saved holdout starts."""
    return load_holdout_range(path)[0] - pd.Timedelta(days=1)


def load_development_panel(columns: list[str] | None = None) -> pd.DataFrame:
    """The saved panel without the holdout: those rows are never read into memory."""
    end = development_end()
    if columns is not None and "date" not in columns:
        columns = ["date", *columns]
    panel = pd.read_parquet(PANEL_PATH, columns=columns, filters=[("date", "<=", end)])
    assert panel["date"].max() <= end, "holdout rows were loaded"
    return panel


# ------------------------------------------------------------ the grid


def complete_grid(train: pd.DataFrame) -> pd.DataFrame:
    """Every store x family x calendar day, so missing days become explicit rows."""
    dates = pd.date_range(train["date"].min(), train["date"].max(), freq="D")
    index = pd.MultiIndex.from_product(
        [sorted(train["store_nbr"].unique()), sorted(train["family"].unique()), dates],
        names=KEY,
    )
    grid = train.set_index(KEY).reindex(index).reset_index()
    grid["row_inserted"] = grid["sales"].isna()
    # An inserted day had no recorded sales and no promotions.
    grid["sales"] = grid["sales"].fillna(0.0)
    grid["onpromotion"] = grid["onpromotion"].fillna(0).astype("int32")
    grid["store_nbr"] = grid["store_nbr"].astype("int16")
    grid["family"] = grid["family"].astype("category")
    return grid


# ------------------------------------------------------------ closures


def _closure_reason(dates: pd.Series) -> np.ndarray:
    is_christmas = (dates.dt.month == 12) & (dates.dt.day == 25)
    is_new_year = (dates.dt.month == 1) & (dates.dt.day == 1)
    return np.select([is_christmas, is_new_year], ["christmas", "new_year"], "store_closure")


def detect_closures(grid: pd.DataFrame, fit_end: pd.Timestamp) -> pd.DataFrame:
    """Store-days with zero sales in every family after the store first sold.

    A whole store selling nothing in all 33 families is a closed store, not
    real demand. The store's opening date is fitted on dates up to fit_end; the
    zero-total rule then applies to every date.
    """
    store_day = grid.groupby(["store_nbr", "date"], as_index=False)["sales"].sum()
    fit_rows = store_day[(store_day["sales"] > 0) & (store_day["date"] <= fit_end)]
    opened = fit_rows.groupby("store_nbr")["date"].min().rename("store_first_sale")
    store_day = store_day.merge(opened, on="store_nbr")
    is_closed = (store_day["sales"] == 0) & (store_day["date"] > store_day["store_first_sale"])
    closures = store_day.loc[is_closed, ["store_nbr", "date"]].reset_index(drop=True)
    closures["closure_reason"] = _closure_reason(closures["date"])
    return closures


def closure_runs(closures: pd.DataFrame) -> pd.DataFrame:
    """Collapse closed store-days into runs of consecutive days, for reporting."""
    df = closures.sort_values(["store_nbr", "date"])
    new_run = df.groupby("store_nbr")["date"].diff() != pd.Timedelta(days=1)
    df = df.assign(run=new_run.cumsum())
    runs = df.groupby("run").agg(
        store_nbr=("store_nbr", "first"),
        start=("date", "min"),
        end=("date", "max"),
        days=("date", "size"),
        reason=("closure_reason", "first"),
    )
    return runs.reset_index(drop=True)


# ------------------------------------------------------- series status


def series_status(grid: pd.DataFrame, fit_end: pd.Timestamp) -> pd.DataFrame:
    """First and last sale of every series on dates up to fit_end, and its status.

    inactive: never sold, so it gets no model and a constant zero forecast.
    dormant: sold before but not in the final DORMANT_WINDOW_DAYS; kept, since
    trailing zeros are real zero sales.
    """
    all_series = grid[["store_nbr", "family"]].drop_duplicates()
    sold = grid[(grid["sales"] > 0) & (grid["date"] <= fit_end)]
    span = sold.groupby(["store_nbr", "family"], observed=True)["date"].agg(
        first_sale="min", last_sale="max"
    )
    status = all_series.merge(span.reset_index(), on=["store_nbr", "family"], how="left")
    dormant_from = fit_end - pd.Timedelta(days=DORMANT_WINDOW_DAYS - 1)
    status["status"] = np.select(
        [status["first_sale"].isna(), status["last_sale"] < dormant_from],
        ["inactive", "dormant"],
        "active",
    )
    return status.sort_values(["store_nbr", "family"]).reset_index(drop=True)


def drop_leading_zeros(
    grid: pd.DataFrame, status: pd.DataFrame
) -> tuple[pd.DataFrame, dict]:
    """Keep each series from its first sale on; drop inactive series entirely.

    Rows before the first sale mean the store or family did not exist yet, so
    they are not demand. Zeros after the first sale are kept as real zeros.
    """
    df = grid.merge(status[["store_nbr", "family", "first_sale"]], on=["store_nbr", "family"])
    keep = df["first_sale"].notna() & (df["date"] >= df["first_sale"])
    dropped = df[~keep]
    # The rules were fitted on development dates. If a series first sold only
    # in the holdout, dropping it would lose real sales: stop instead.
    if dropped["sales"].sum() != 0:
        raise ValueError("Dropped rows carry sales: a rule removed real demand.")
    original = ~dropped["row_inserted"]
    inactive = dropped["first_sale"].isna()
    per_series = (
        dropped[original & ~inactive]
        .groupby(["store_nbr", "family"], observed=True)
        .size()
        .rename("leading_zero_rows")
        .reset_index()
    )
    counts = {
        "leading_zero_rows": int((original & ~inactive).sum()),
        "inactive_rows": int((original & inactive).sum()),
        "series_with_leading_zeros": len(per_series),
        "leading_zeros_per_series": per_series,
    }
    panel = df[keep].drop(columns="first_sale").reset_index(drop=True)
    return panel, counts


# ---------------------------------------------------- holiday calendar


def _match_stores(entries: pd.DataFrame, stores: pd.DataFrame) -> pd.DataFrame:
    """Attach each holiday entry to the stores where it applies.

    National entries reach every store, regional ones the stores in that
    state, local ones the stores in that city.
    """
    national = entries[entries["locale"] == "National"].merge(stores[["store_nbr"]], how="cross")
    regional = entries[entries["locale"] == "Regional"].merge(
        stores[["store_nbr", "state"]], left_on="locale_name", right_on="state"
    )
    local = entries[entries["locale"] == "Local"].merge(
        stores[["store_nbr", "city"]], left_on="locale_name", right_on="city"
    )
    columns = ["date", "store_nbr", "type", "locale", "description"]
    return pd.concat([national[columns], regional[columns], local[columns]], ignore_index=True)


def _holiday_flag_name(matched: pd.DataFrame) -> pd.Series:
    """Map each matched entry to the one flag it sets (or none)."""
    is_quake = matched["description"].str.startswith(EARTHQUAKE_PREFIX)
    names = np.select(
        [
            matched["type"].isin(DAY_OFF_TYPES),
            matched["type"] == "Additional",
            matched["type"] == "Work Day",
            (matched["type"] == "Event") & ~is_quake,
        ],
        ["hol_" + matched["locale"].str.lower(), "hol_additional", "hol_work_day", "hol_event"],
        "",
    )
    return pd.Series(names, index=matched.index)


def build_holiday_calendar(
    holidays: pd.DataFrame, stores: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp
) -> pd.DataFrame:
    """One row per date and store with location-aware holiday flags.

    A holiday marked transferred was not celebrated on its date, so that row
    is dropped; its Transfer row marks the day it was actually observed.
    Several entries on one date and store collapse into one row.
    """
    celebrated = holidays[~holidays["transferred"]]
    matched = _match_stores(celebrated, stores)
    matched["flag"] = _holiday_flag_name(matched)
    matched = matched[matched["flag"] != ""]

    index = pd.MultiIndex.from_product(
        [pd.date_range(start, end, freq="D"), sorted(stores["store_nbr"])],
        names=["date", "store_nbr"],
    )
    calendar = (
        pd.crosstab([matched["date"], matched["store_nbr"]], matched["flag"])
        .gt(0)
        .reindex(index=index, columns=HOLIDAY_FLAGS, fill_value=False)
        .astype(bool)
        .reset_index()
    )
    calendar.columns.name = None
    calendar["store_nbr"] = calendar["store_nbr"].astype("int16")
    calendar["is_holiday"] = calendar[["hol_national", "hol_regional", "hol_local"]].any(axis=1)
    return calendar


def check_transferred_not_flagged(
    calendar: pd.DataFrame, holidays: pd.DataFrame, stores: pd.DataFrame
) -> int:
    """Each transferred holiday leaves its original date unflagged at its level.

    Skipped where another day-off entry of the same level falls on that date.
    Returns the number of store-dates checked.
    """
    celebrated = _match_stores(
        holidays[~holidays["transferred"] & holidays["type"].isin(DAY_OFF_TYPES)], stores
    )
    moved = _match_stores(holidays[holidays["transferred"]], stores)
    moved = moved.merge(
        celebrated[["date", "store_nbr", "locale"]].drop_duplicates(),
        on=["date", "store_nbr", "locale"],
        how="left",
        indicator=True,
    )
    moved = moved[moved["_merge"] == "left_only"]
    moved = moved[moved["date"].between(calendar["date"].min(), calendar["date"].max())]
    flags = calendar.set_index(["date", "store_nbr"])
    for row in moved.itertuples():
        flag = "hol_" + row.locale.lower()
        assert not flags.loc[(row.date, row.store_nbr), flag], row
    return len(moved)


# ---------------------------------------------------------- date flags


def add_payday_flags(df: pd.DataFrame) -> pd.DataFrame:
    """Public sector wages are paid on the 15th and on the last day of the month."""
    df["is_payday_15"] = df["date"].dt.day == 15
    df["is_payday_month_end"] = df["date"].dt.is_month_end
    df["is_payday"] = df["is_payday_15"] | df["is_payday_month_end"]
    return df


def earthquake_window(holidays: pd.DataFrame) -> tuple[pd.Timestamp, pd.Timestamp]:
    """First and last day of the earthquake events listed in the holiday file."""
    quake = holidays[holidays["description"].str.startswith(EARTHQUAKE_PREFIX)]
    return quake["date"].min(), quake["date"].max()


def carnival_dates(holidays: pd.DataFrame) -> pd.DatetimeIndex:
    """Celebrated Carnival days (a national holiday, two days a year).

    Carnival moves with Easter, so it falls in a different week every year.
    A flag of its own lets a model learn its effect apart from other
    national holidays.
    """
    carnival = holidays[(holidays["description"] == CARNIVAL_DESCRIPTION) & ~holidays["transferred"]]
    return pd.DatetimeIndex(sorted(carnival["date"].unique()))


def add_earthquake_flag(df: pd.DataFrame, holidays: pd.DataFrame) -> pd.DataFrame:
    """Mark the weeks after the 16 April 2016 earthquake as one event period."""
    start, end = earthquake_window(holidays)
    df["is_earthquake_period"] = df["date"].between(start, end)
    return df


def join_stores(df: pd.DataFrame, stores: pd.DataFrame) -> pd.DataFrame:
    df = df.merge(stores, on="store_nbr", how="left")
    for column in ["city", "state", "store_type", "cluster"]:
        df[column] = df[column].astype("category")
    return df


# ------------------------------------------------------- side tables


def prepare_oil(oil: pd.DataFrame) -> pd.DataFrame:
    """Daily oil price, gaps filled with the last known price.

    A forward fill only uses earlier prices, so it adds no future information.
    The price is not in the panel: it is unknown for future dates and may only
    be used with a lag of at least HORIZON_DAYS.
    """
    days = pd.date_range(oil["date"].min(), oil["date"].max(), freq="D")
    daily = oil.set_index("date").reindex(days).rename_axis("date").reset_index()
    daily["oil_price_observed"] = daily["oil_price"].notna()
    daily["oil_price"] = daily["oil_price"].ffill()
    return daily


def compare_transactions_with_sales() -> pd.DataFrame:
    """Store-days where the transactions file and train.csv disagree.

    Returns one row per store-day that has positive sales but no transactions
    row, or a transactions row but zero sales.
    """
    return _query(f"""
        WITH store_day AS (
            SELECT CAST(date AS DATE) AS date, store_nbr, SUM(sales) AS sales
            FROM read_csv('{_csv("train.csv")}', header = true)
            GROUP BY ALL
        ),
        tx AS (
            SELECT CAST(date AS DATE) AS date, store_nbr, transactions
            FROM read_csv('{_csv("transactions.csv")}', header = true)
        )
        SELECT COALESCE(s.date, t.date) AS date,
               COALESCE(s.store_nbr, t.store_nbr) AS store_nbr,
               s.sales, t.transactions,
               CASE WHEN t.transactions IS NULL THEN 'sales without transactions'
                    ELSE 'transactions without sales' END AS mismatch
        FROM store_day s FULL OUTER JOIN tx t USING (date, store_nbr)
        WHERE (t.transactions IS NULL AND s.sales > 0)
           OR (t.transactions IS NOT NULL AND COALESCE(s.sales, 0) = 0)
        ORDER BY date, store_nbr
    """)


# --------------------------------------------------------- the review


SPIKE_WINDOW_DAYS = 31  # centred window for the local level in the outlier review
SPIKE_RATIO = 50  # a day this many times its local level is counted as a spike


def review_outliers(panel: pd.DataFrame, fit_end: pd.Timestamp, n: int = 10) -> dict:
    """Largest values, and the largest spikes against each day's local level.

    The local level is the median of positive sales over the centred
    SPIKE_WINDOW_DAYS window of the same series, so a short burst stands out
    even in a series that grew over the years. Only open days up to fit_end
    are reviewed. The tables are for reading: values are changed only if one
    is shown to be an error.
    """
    open_rows = panel[(panel["date"] <= fit_end) & ~panel["is_closed"]]
    positive = open_rows["sales"].where(open_rows["sales"] > 0)
    local_level = positive.groupby(
        [open_rows["store_nbr"], open_rows["family"]], observed=True
    ).transform(lambda s: s.rolling(SPIKE_WINDOW_DAYS, center=True, min_periods=5).median())
    spikes = open_rows.assign(local_level=local_level, ratio=open_rows["sales"] / local_level)
    columns = KEY + ["sales", "onpromotion", "is_holiday", "is_earthquake_period"]
    return {
        "largest": open_rows.nlargest(n, "sales")[columns],
        "spikes": spikes.nlargest(n, "ratio")[columns + ["local_level", "ratio"]],
        "spike_count": int((spikes["ratio"] > SPIKE_RATIO).sum()),
    }


def fractional_sales_by_family(panel: pd.DataFrame, fit_end: pd.Timestamp) -> pd.DataFrame:
    """Share of rows with non-integer sales per family: these are weights."""
    rows = panel[panel["date"] <= fit_end]
    fractional = rows["sales"] != np.floor(rows["sales"])
    table = fractional.groupby(rows["family"], observed=True).agg(["sum", "mean"])
    table.columns = ["fractional_rows", "fractional_share"]
    return table[table["fractional_rows"] > 0].sort_values("fractional_rows", ascending=False)


def compare_rule_fits(
    grid: pd.DataFrame, panel: pd.DataFrame, dev_end: pd.Timestamp, last_date: pd.Timestamp
) -> pd.DataFrame:
    """Refit every sales-based rule on all dates and count how the result differs.

    Only counts are reported, so no holdout value is displayed.
    """
    dev_status, all_status = series_status(grid, dev_end), series_status(grid, last_date)
    dev_closed, all_closed = detect_closures(grid, dev_end), detect_closures(grid, last_date)
    dev_top = review_outliers(panel, dev_end)
    all_top = review_outliers(panel, last_date)

    def changed_rows(a: pd.DataFrame, b: pd.DataFrame, keys: list[str]) -> int:
        merged = a[keys].merge(b[keys], on=keys, how="outer", indicator=True)
        return int((merged["_merge"] != "both").sum())

    series_keys = ["store_nbr", "family"]
    rows = [
        ("inactive series", dev_status, all_status, "inactive", series_keys),
        ("dormant series", dev_status, all_status, "dormant", series_keys),
    ]
    out = []
    for name, dev, full, label, keys in rows:
        a, b = dev[dev["status"] == label], full[full["status"] == label]
        out.append((name, len(a), len(b), changed_rows(a, b, keys)))
    dev_first, all_first = dev_status["first_sale"], all_status["first_sale"]
    same_first = dev_first.eq(all_first) | (dev_first.isna() & all_first.isna())
    out.append(("series first-sale dates", len(dev_status), len(all_status), int((~same_first).sum())))
    out.append(
        ("closed store-days", len(dev_closed), len(all_closed),
         changed_rows(dev_closed, all_closed, ["store_nbr", "date"]))
    )
    for table in ["largest", "spikes"]:
        out.append(
            (f"outlier review: top {table}", len(dev_top[table]), len(all_top[table]),
             changed_rows(dev_top[table], all_top[table], KEY))
        )
    out.append(
        (f"outlier review: days over {SPIKE_RATIO}x local level",
         dev_top["spike_count"], all_top["spike_count"],
         abs(dev_top["spike_count"] - all_top["spike_count"]))
    )
    return pd.DataFrame(out, columns=["rule", "fitted_on_development", "fitted_on_all_dates", "rows_that_differ"])


# ------------------------------------------------ corrected model input


# Values confirmed as recording errors by the outlier review, with the evidence.
# A ratio threshold alone cannot confirm an error: real level shifts (store 24
# PRODUCE) and one-day bulk orders also sit far above their local level.
CONFIRMED_RECORDING_ERRORS = pd.DataFrame(
    [
        (
            39,
            "MEATS",
            "2016-10-07",
            "89,576 kg, about 500x the prior 28-day median; days around it 120 to 224; "
            "no promotion, holiday or earthquake; one isolated day with no level shift",
        ),
    ],
    columns=["store_nbr", "family", "date", "evidence"],
).astype({"store_nbr": "int16", "date": "datetime64[ns]"})

CORRECTION_WINDOW_DAYS = 28

# Recording gaps: calendar months in which some families were not recorded, or
# only in part, in every store. Shares of total sales are compared rather than
# levels, so growth and the December peak do not look like gaps.
GAP_NEAR_ZERO = 0.10  # below this fraction of its usual share a family looks unrecorded
GAP_MISSING_SHARE = 0.05  # a month is incomplete when near-zero families usually hold this much of sales
GAP_LARGE_FAMILY = 0.01  # usual share above which a family's share is stable enough to judge
GAP_PARTIAL = 0.80  # in an incomplete month, a large family below this fraction is flagged


def family_share_ratio(panel: pd.DataFrame, fit_end: pd.Timestamp) -> tuple[pd.DataFrame, pd.Series]:
    """Each family's share of monthly sales divided by its usual (median) share.

    Returns the month x family ratio table and the usual share per family.
    Open days up to fit_end only; raw sales, since this judges the recording.
    """
    rows = panel[(panel["date"] <= fit_end) & ~panel["is_closed"]]
    totals = rows.groupby([rows["date"].dt.to_period("M"), "family"], observed=True)["sales"].sum().unstack()
    share = totals.div(totals.sum(axis=1), axis=0)
    usual = share.median()
    return share / usual, usual


def find_recording_gaps(panel: pd.DataFrame, fit_end: pd.Timestamp) -> pd.DataFrame:
    """Family-months that were not recorded or only in part, by a two-step rule.

    1. A month is incomplete when the families near zero in it (below
       GAP_NEAR_ZERO of their usual share) usually hold at least
       GAP_MISSING_SHARE of sales. One sparse family having a quiet month does
       not qualify; a recording failure removes a real part of the store.
    2. In incomplete months, the near-zero families are flagged, and so is
       every large family (usual share above GAP_LARGE_FAMILY) below
       GAP_PARTIAL of its usual share: it was recorded only in part.
    """
    ratio, usual = family_share_ratio(panel, fit_end)
    # A family with no rows in a month (before its first recorded sale) counts as near zero.
    near_zero = ratio.fillna(0) < GAP_NEAR_ZERO
    missing_share = near_zero.mul(usual, axis=1).sum(axis=1)
    incomplete = missing_share >= GAP_MISSING_SHARE
    partial = (ratio < GAP_PARTIAL) & (usual > GAP_LARGE_FAMILY)
    flagged = (near_zero | partial) & incomplete.to_numpy()[:, None] & ratio.notna()
    out = pd.DataFrame({"share_ratio": ratio.stack(), "flagged": flagged.stack()}).reset_index()
    out = out[out["flagged"]].drop(columns="flagged").rename(columns={"date": "month"})
    out["kind"] = np.where(out["share_ratio"] < GAP_NEAR_ZERO, "not recorded", "recorded in part")
    out["family"] = out["family"].astype(str)
    return out.sort_values(["month", "family"]).reset_index(drop=True)


def share_dips(panel: pd.DataFrame, fit_end: pd.Timestamp, since: pd.Timestamp) -> pd.DataFrame:
    """Large families below GAP_PARTIAL of their usual share in months from `since`.

    Used to check whether partial recording gaps remain outside the flagged
    months. Next to each dip it lists the family whose share rose most that
    month: a dip caused by another family selling more is demand, not a gap.
    """
    ratio, usual = family_share_ratio(panel, fit_end)
    ratio = ratio[ratio.index >= pd.Period(since, "M")]
    large = ratio.loc[:, usual > GAP_LARGE_FAMILY]
    dips = large.stack()
    dips = dips[dips < GAP_PARTIAL].rename("share_ratio").reset_index().rename(columns={"date": "month"})
    top_rise = ratio.idxmax(axis=1)
    dips["largest_rise"] = dips["month"].map(top_rise).astype(str)
    dips["largest_rise_ratio"] = dips["month"].map(ratio.max(axis=1))
    dips["family"] = dips["family"].astype(str)
    return dips


def add_sales_model(
    panel: pd.DataFrame,
    errors: pd.DataFrame = CONFIRMED_RECORDING_ERRORS,
    gaps: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Add sales_model: sales with confirmed recording errors replaced.

    Each error becomes the median of the same series' open days in the
    CORRECTION_WINDOW_DAYS before it. Looking only backward means the corrected
    value carries no information from after its date into any backtest fold.
    Rows in a recording gap (family-months from find_recording_gaps) become
    missing in sales_model and are flagged is_unrecorded: their zeros are not
    sales, so they must be neither targets nor lags.
    Raw sales stay unchanged in the sales column.
    """
    panel["sales_model"] = panel["sales"].astype("float64")
    panel["is_corrected"] = False
    panel["is_unrecorded"] = False
    if gaps is not None and len(gaps):
        family_month = pd.MultiIndex.from_arrays([panel["family"].astype(str), panel["date"].dt.to_period("M")])
        in_gap = family_month.isin(pd.MultiIndex.from_frame(gaps[["family", "month"]]))
        panel["is_unrecorded"] = in_gap
        panel.loc[in_gap, "sales_model"] = np.nan
    for error in errors.itertuples():
        in_series = (panel["store_nbr"] == error.store_nbr) & (panel["family"] == error.family)
        window_start = error.date - pd.Timedelta(days=CORRECTION_WINDOW_DAYS)
        before = in_series & panel["date"].between(window_start, error.date - pd.Timedelta(days=1))
        target = in_series & (panel["date"] == error.date)
        if target.sum() != 1:
            raise ValueError(f"recording error not found once in the panel: {error}")
        replacement = panel.loc[before & ~panel["is_closed"], "sales"].median()
        panel.loc[target, "sales_model"] = replacement
        panel.loc[target, "is_corrected"] = True
    return panel


# ---------------------------------------------------------- the panel


def build_panel() -> tuple[pd.DataFrame, dict]:
    """Run the full cleaning and return the panel plus a report of every step."""
    train = load_train()
    stores = load_stores()
    holidays = load_holidays()
    dev_end = development_end()  # from the saved holdout file
    last_date = train["date"].max()
    holdout_start, holdout_end = load_holdout_range()
    holdout_days = (holdout_end - holdout_start).days + 1
    if holdout_end != last_date or holdout_days != HORIZON_DAYS:
        raise ValueError("saved holdout does not match train.csv")
    _, test_end = load_test_date_range()

    report = {
        "raw_rows": len(train),
        "raw_sales_total": float(train["sales"].sum()),
        "development_end": dev_end,
        "last_date": last_date,
    }

    grid = complete_grid(train)
    del train
    report["inserted_dates"] = sorted(grid.loc[grid["row_inserted"], "date"].unique())
    report["inserted_rows"] = int(grid["row_inserted"].sum())

    closures = detect_closures(grid, dev_end)
    status = series_status(grid, dev_end)
    report["closures"] = closures
    report["closure_runs"] = closure_runs(closures)
    report["series_status"] = status

    panel, counts = drop_leading_zeros(grid, status)
    report.update(counts)

    panel = panel.merge(closures, on=["store_nbr", "date"], how="left")
    panel["is_closed"] = panel["closure_reason"].notna()
    panel["closure_reason"] = panel["closure_reason"].fillna("open").astype("category")

    calendar = build_holiday_calendar(holidays, stores, grid["date"].min(), test_end)
    report["holiday_calendar"] = calendar
    report["transferred_checked"] = check_transferred_not_flagged(calendar, holidays, stores)
    panel = panel.merge(calendar, on=["date", "store_nbr"], how="left")
    panel = add_payday_flags(panel)
    panel = add_earthquake_flag(panel, holidays)
    report["earthquake_window"] = earthquake_window(holidays)
    panel = join_stores(panel, stores)

    panel = panel.sort_values(KEY).reset_index(drop=True)
    report["recording_gaps"] = find_recording_gaps(panel, dev_end)
    panel = add_sales_model(panel, gaps=report["recording_gaps"])
    report["corrected_rows"] = panel.loc[
        panel["is_corrected"], ["store_nbr", "family", "date", "sales", "sales_model"]
    ]
    report["outliers"] = review_outliers(panel, dev_end)
    report["fractional_families"] = fractional_sales_by_family(panel, dev_end)
    report["rule_fit_comparison"] = compare_rule_fits(grid, panel, dev_end, last_date)
    return panel, report


def check_panel(panel: pd.DataFrame, report: dict) -> None:
    """Assert the Step 1 checks. Raises AssertionError on the first failure."""
    assert not panel.duplicated(KEY).any(), "duplicate date, store and family rows"

    # One row per day from each series' first sale to the last training date.
    span = panel.groupby(["store_nbr", "family"], observed=True)["date"].agg(["min", "max", "size"])
    expected_days = (span["max"] - span["min"]).dt.days + 1
    assert (span["size"] == expected_days).all(), "gaps inside a series"
    assert (span["max"] == report["last_date"]).all(), "a series ends early"
    first_sale = report["series_status"].set_index(["store_nbr", "family"])["first_sale"]
    assert (span["min"] == first_sale.reindex(span.index)).all(), "a series starts off its first sale"

    # Sales total: only zero rows were removed or added.
    assert abs(panel["sales"].sum() - report["raw_sales_total"]) < 1e-3, "sales total changed"
    assert round(report["raw_sales_total"], 1) == REFERENCE_SALES_TOTAL, "raw total differs from Step 0"

    # Row accounting against the raw file.
    original_rows = int((~panel["row_inserted"]).sum())
    accounted = original_rows + report["leading_zero_rows"] + report["inactive_rows"]
    assert accounted == report["raw_rows"], "rows do not add up to train.csv"

    # The model input differs from raw sales only on confirmed recording errors
    # (replaced) and in recording gaps (missing).
    assert panel["sales_model"].isna().equals(panel["is_unrecorded"]), "sales_model missing off the gaps"
    differs = (panel["sales_model"] != panel["sales"]) & ~panel["is_unrecorded"]
    assert differs.equals(panel["is_corrected"]), "sales_model differs off the corrected rows"
    assert len(report["corrected_rows"]) == len(CONFIRMED_RECORDING_ERRORS), "a correction is missing"

    assert (panel["sales"] >= 0).all(), "negative sales"
    assert not panel.drop(columns="sales_model").isna().any().any(), "missing values in the panel"
    assert panel.loc[panel["row_inserted"], "is_closed"].all(), "an inserted day is not marked closed"

    closed_store_days = panel.loc[panel["is_closed"], ["store_nbr", "date"]].drop_duplicates()
    assert len(closed_store_days) == report["closure_runs"]["days"].sum(), "closure runs do not match"

    calendar = report["holiday_calendar"]
    assert not calendar.duplicated(["date", "store_nbr"]).any(), "duplicate holiday calendar rows"


def _frozen_hash(path: Path, manifest_path: Path) -> str | None:
    """Hash the frozen manifest records for this file, if any."""
    if not manifest_path.exists():
        return None
    hashes = json.loads(manifest_path.read_text(encoding="utf-8"))["sha256"]
    try:
        name = path.resolve().relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        name = path.resolve().as_posix()
    return hashes.get(name)


def write_parquet_guarded(frame: pd.DataFrame, path: Path, manifest_path: Path = FROZEN_MANIFEST_PATH) -> None:
    """Write a parquet file, refusing to replace a frozen file with different bytes.

    The panel and holiday calendar are hashed in the frozen manifest. A rerun
    that rebuilds them byte for byte is harmless; one that would change them
    must stop, because the frozen forecast was made from the saved version.
    A missing file (a fresh clone) is simply written.
    """
    temp = path.with_name(path.name + ".tmp")
    frame.to_parquet(temp, index=False)
    expected = _frozen_hash(path, manifest_path)
    if path.exists() and expected is not None:
        digest = hashlib.sha256(temp.read_bytes()).hexdigest()
        if digest != expected:
            temp.unlink()
            raise RuntimeError(f"{path.name} would change a file hashed in the frozen manifest; "
                               "the saved file was kept")
    temp.replace(path)


def save_processed(panel: pd.DataFrame, report: dict) -> dict[str, Path]:
    """Write the panel and its side tables to data/processed/."""
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    paths = {
        "panel": PANEL_PATH,
        "holiday_calendar": PROCESSED_DIR / "holiday_calendar.parquet",
        "series_status": PROCESSED_DIR / "series_status.csv",
        "oil": PROCESSED_DIR / "oil.parquet",
        "transactions": PROCESSED_DIR / "transactions.parquet",
    }
    write_parquet_guarded(panel, paths["panel"])
    write_parquet_guarded(report["holiday_calendar"], paths["holiday_calendar"])
    report["series_status"].to_csv(paths["series_status"], index=False, date_format="%Y-%m-%d")
    prepare_oil(load_oil()).to_parquet(paths["oil"], index=False)
    load_transactions().to_parquet(paths["transactions"], index=False)
    return paths
