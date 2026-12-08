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


def test_holdout_range_is_saved_once_and_loaded(tmp_path):
    path = tmp_path / "holdout.json"
    record = data.save_holdout_range(pd.Timestamp("2017-08-15"), path=path)
    assert record["start"] == "2017-07-31" and record["days"] == data.HORIZON_DAYS
    assert data.load_holdout_range(path) == (pd.Timestamp("2017-07-31"), pd.Timestamp("2017-08-15"))
    assert data.development_end(path) == pd.Timestamp("2017-07-30")
    # Saving the same range again is a no-op; a different range is refused.
    data.save_holdout_range(pd.Timestamp("2017-08-15"), path=path)
    with pytest.raises(ValueError):
        data.save_holdout_range(pd.Timestamp("2017-08-20"), path=path)


def test_sales_model_replaces_only_listed_errors_with_prior_median():
    # Day 5 is the error; day 6 is a large value after it that must not be used.
    sales = [10, 20, 30, 0, 9999, 500, 40]
    panel = make_train(daily(1, "A", "2015-01-01", sales) + daily(1, "B", "2015-01-01", sales))
    panel["is_closed"] = False
    panel.loc[panel["date"] == "2015-01-04", "is_closed"] = True  # closed days are ignored
    errors = pd.DataFrame(
        {"store_nbr": [1], "family": ["A"], "date": [pd.Timestamp("2015-01-05")], "evidence": [""]}
    )
    out = data.add_sales_model(panel, errors)

    fixed = out[(out["family"] == "A") & (out["date"] == "2015-01-05")]
    assert fixed["sales_model"].item() == 20  # median of 10, 20, 30
    assert fixed["sales"].item() == 9999  # raw value kept
    assert out["is_corrected"].sum() == 1
    others = out[~out["is_corrected"]]
    assert (others["sales_model"] == others["sales"]).all()


def monthly_panel(levels):
    """levels: {family: [daily sales in month 1, month 2, ...]} for one store, from January 2015."""
    rows = []
    for family, per_month in levels.items():
        for month, value in enumerate(per_month, start=1):
            start = pd.Timestamp(2015, month, 1)
            rows += daily(1, family, start, [value] * start.days_in_month)
    panel = make_train(rows)
    panel["is_closed"] = False
    return panel


def test_recording_gaps_need_a_real_part_of_sales_missing():
    panel = monthly_panel(
        {
            "BIG": [100, 100, 0, 100, 100, 100],  # not recorded in month 3
            "PART": [100, 100, 50, 100, 100, 100],  # recorded in part in month 3
            "STEADY": [400, 400, 400, 400, 400, 400],  # most of the store, recorded throughout
            "TINY": [1, 1, 1, 1, 0, 1],  # a quiet month of a tiny family is not a gap
        }
    )
    gaps = data.find_recording_gaps(panel, fit_end=pd.Timestamp("2015-06-30"))
    flagged = set(zip(gaps["family"], gaps["month"].astype(str), gaps["kind"]))
    assert flagged == {("BIG", "2015-03", "not recorded"), ("PART", "2015-03", "recorded in part")}

    out = data.add_sales_model(panel, errors=data.CONFIRMED_RECORDING_ERRORS.iloc[:0], gaps=gaps)
    in_gap = out["is_unrecorded"]
    assert in_gap.sum() == 2 * 31  # both families for every day of March
    assert out.loc[in_gap, "sales_model"].isna().all()
    assert out.loc[~in_gap, "sales_model"].notna().all()
    assert (out["sales"] == panel["sales"]).all()


def test_payday_flags():
    df = pd.DataFrame({"date": pd.to_datetime(["2016-02-15", "2016-02-28", "2016-02-29"])})
    df = data.add_payday_flags(df)
    assert df["is_payday"].tolist() == [True, False, True]


# ------------------------------------------------ frozen file protection


def _manifest_for(path, tmp_path):
    import hashlib
    import json

    manifest = tmp_path / "manifest.json"
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    manifest.write_text(json.dumps({"sha256": {path.resolve().as_posix(): digest}}), encoding="utf-8")
    return manifest


def test_identical_rewrite_of_a_frozen_file_is_allowed(tmp_path):
    frame = pd.DataFrame({"a": [1, 2]})
    path = tmp_path / "panel.parquet"
    frame.to_parquet(path, index=False)
    manifest = _manifest_for(path, tmp_path)
    data.write_parquet_guarded(frame, path, manifest)
    assert pd.read_parquet(path).equals(frame)


def test_changed_rewrite_of_a_frozen_file_is_refused(tmp_path):
    frame = pd.DataFrame({"a": [1, 2]})
    path = tmp_path / "panel.parquet"
    frame.to_parquet(path, index=False)
    before = path.read_bytes()
    manifest = _manifest_for(path, tmp_path)
    with pytest.raises(RuntimeError):
        data.write_parquet_guarded(pd.DataFrame({"a": [1, 3]}), path, manifest)
    assert path.read_bytes() == before
    assert not (tmp_path / "panel.parquet.tmp").exists()


def test_missing_frozen_file_is_written(tmp_path):
    path = tmp_path / "panel.parquet"
    frame = pd.DataFrame({"a": [1]})
    data.write_parquet_guarded(frame, path, tmp_path / "no_manifest.json")
    assert pd.read_parquet(path).equals(frame)
