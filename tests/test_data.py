"""Toy-data tests for the cleaning rules in src/data.py."""

import pandas as pd
import pytest

from src import data


def make_train(rows):
    """rows: (date, store_nbr, family, sales) tuples."""
    df = pd.DataFrame(rows, columns=["date", "store_nbr", "family", "sales"])
    df["date"] = pd.to_datetime(df["date"]).astype("datetime64[ns]")
    df["store_nbr"] = df["store_nbr"].astype("int16")
    df["onpromotion"] = 0
    return df


def daily(store, family, start, sales):
    dates = pd.date_range(start, periods=len(sales), freq="D")
    return [(d, store, family, s) for d, s in zip(dates, sales)]


STORES = pd.DataFrame(
    {
        "store_nbr": pd.Series([1, 2, 3], dtype="int16"),
        "city": ["Quito", "Quito", "Cuenca"],
        "state": ["Pichincha", "Pichincha", "Azuay"],
        "store_type": ["A", "B", "A"],
        "cluster": pd.Series([1, 2, 3], dtype="int16"),
    }
)


def test_complete_grid_inserts_missing_days_once():
    train = make_train(daily(1, "A", "2015-01-01", [1, 2]) + daily(1, "A", "2015-01-04", [3]))
    grid = data.complete_grid(train)
    assert len(grid) == 4
    assert not grid.duplicated(data.KEY).any()
    inserted = grid.loc[grid["row_inserted"], "date"].dt.strftime("%Y-%m-%d").tolist()
    assert inserted == ["2015-01-03"]
    assert grid.loc[grid["row_inserted"], "sales"].eq(0).all()


def test_leading_zeros_dropped_middle_zeros_kept_inactive_removed():
    train = make_train(
        daily(1, "A", "2015-01-01", [0, 0, 5, 0, 7])
        + daily(1, "B", "2015-01-01", [0, 0, 0, 0, 0])
    )
    grid = data.complete_grid(train)
    status = data.series_status(grid, fit_end=pd.Timestamp("2015-01-05"))
    panel, counts = data.drop_leading_zeros(grid, status)

    assert panel["family"].astype(str).unique().tolist() == ["A"]
    assert panel["sales"].tolist() == [5, 0, 7]
    assert counts["leading_zero_rows"] == 2
    assert counts["inactive_rows"] == 5
    assert status.set_index("family").loc["B", "status"] == "inactive"


def test_rules_fitted_before_holdout_never_drop_sales():
    # Series B first sells after the fit end: dropping it would lose sales.
    train = make_train(
        daily(1, "A", "2015-01-01", [1, 1, 1, 1]) + daily(1, "B", "2015-01-01", [0, 0, 0, 4])
    )
    grid = data.complete_grid(train)
    status = data.series_status(grid, fit_end=pd.Timestamp("2015-01-03"))
    with pytest.raises(ValueError):
        data.drop_leading_zeros(grid, status)


def test_whole_store_zero_day_is_a_closure_partial_zero_is_not():
    train = make_train(
        daily(1, "A", "2015-01-02", [4, 0, 3, 0])
        + daily(1, "B", "2015-01-02", [2, 0, 0, 5])
        + daily(2, "A", "2015-01-02", [0, 0, 6, 6])  # opens on day 3
        + daily(2, "B", "2015-01-02", [0, 0, 1, 1])
    )
    grid = data.complete_grid(train)
    closures = data.detect_closures(grid, fit_end=pd.Timestamp("2015-01-05"))
    closed = list(zip(closures["store_nbr"], closures["date"].dt.strftime("%Y-%m-%d")))
    assert closed == [(1, "2015-01-03")]
    assert closures["closure_reason"].tolist() == ["store_closure"]


def make_holidays(rows):
    cols = ["date", "type", "locale", "locale_name", "description", "transferred"]
    df = pd.DataFrame(rows, columns=cols)
    df["date"] = pd.to_datetime(df["date"]).astype("datetime64[ns]")
    return df


def flags_on(calendar, date, column):
    rows = calendar[calendar["date"] == pd.Timestamp(date)]
    return dict(zip(rows["store_nbr"], rows[column]))


def test_transferred_holiday_moves_to_its_transfer_date():
    holidays = make_holidays(
        [
            ("2016-05-24", "Holiday", "National", "Ecuador", "Batalla", True),
            ("2016-05-27", "Transfer", "National", "Ecuador", "Traslado Batalla", False),
        ]
    )
    calendar = data.build_holiday_calendar(
        holidays, STORES, pd.Timestamp("2016-05-20"), pd.Timestamp("2016-05-31")
    )
    assert not any(flags_on(calendar, "2016-05-24", "is_holiday").values())
    assert all(flags_on(calendar, "2016-05-27", "hol_national").values())
    assert data.check_transferred_not_flagged(calendar, holidays, STORES) == 3


def test_regional_and_local_holidays_match_location_only():
    holidays = make_holidays(
        [
            ("2016-06-01", "Holiday", "Regional", "Azuay", "Regional day", False),
            ("2016-06-02", "Holiday", "Local", "Quito", "Fundacion de Quito", False),
            ("2016-06-03", "Holiday", "Local", "Ambato", "No store here", False),
        ]
    )
    calendar = data.build_holiday_calendar(
        holidays, STORES, pd.Timestamp("2016-06-01"), pd.Timestamp("2016-06-03")
    )
    assert flags_on(calendar, "2016-06-01", "hol_regional") == {1: False, 2: False, 3: True}
    assert flags_on(calendar, "2016-06-02", "hol_local") == {1: True, 2: True, 3: False}
    assert not calendar.loc[calendar["date"] == "2016-06-03", "is_holiday"].any()
    assert not calendar.duplicated(["date", "store_nbr"]).any()


def test_payday_flags():
    df = pd.DataFrame({"date": pd.to_datetime(["2016-02-15", "2016-02-28", "2016-02-29"])})
    df = data.add_payday_flags(df)
    assert df["is_payday"].tolist() == [True, False, True]
