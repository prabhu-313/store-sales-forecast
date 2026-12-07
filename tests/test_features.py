"""Checks of the LightGBM feature table in src/features.py, on toy data.

The availability test is the main one: changing any value after a cutoff,
except inputs known in advance for the target dates, must not change a
feature on any row the model trains on or forecasts for that cutoff.
"""

import re

import numpy as np
import pandas as pd
import pytest

from src import backtest, data, features

DATES = pd.date_range("2015-01-01", periods=450, freq="D")
CUTOFF = DATES[400]
LAST_TARGET = CUTOFF + pd.Timedelta(days=features.MIN_LAG)
SERIES = [(1, "A"), (1, "B"), (2, "A")]
CARNIVAL = pd.DatetimeIndex(["2015-02-16", "2015-02-17"])


def toy_panel(seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    frames = []
    for store, family in SERIES:
        frame = pd.DataFrame({"date": DATES, "store_nbr": store, "family": family})
        frame["sales_model"] = rng.poisson(5, len(DATES)).astype("float64")
        frame["onpromotion"] = rng.integers(0, 3, len(DATES))
        frames.append(frame)
    panel = pd.concat(frames, ignore_index=True)
    panel["family"] = pd.Categorical(panel["family"], categories=["A", "B"])
    panel["is_closed"] = panel["date"].dt.strftime("%m-%d").eq("12-25")
    panel["is_unrecorded"] = False
    for column in data.HOLIDAY_FLAGS:
        panel[column] = False
    panel.loc[panel["date"].isin(CARNIVAL), "hol_national"] = True
    data.add_payday_flags(panel)
    panel["is_earthquake_period"] = False
    panel["store_type"] = pd.Categorical(np.where(panel["store_nbr"] == 1, "A", "B"))
    panel["cluster"] = panel["store_nbr"].astype("int16")
    panel["city"] = pd.Categorical(np.where(panel["store_nbr"] == 1, "Quito", "Cuenca"))
    panel["state"] = pd.Categorical(np.where(panel["store_nbr"] == 1, "Pichincha", "Azuay"))
    panel["store_nbr"] = panel["store_nbr"].astype("int16")
    return panel


def toy_calendar(panel: pd.DataFrame) -> pd.DataFrame:
    calendar = panel.groupby(["date", "store_nbr"], as_index=False)["hol_national"].any()
    return calendar.rename(columns={"hol_national": "is_holiday"})


def build(panel: pd.DataFrame) -> pd.DataFrame:
    return features.build_features(panel, toy_calendar(panel), CARNIVAL)


def rows_up_to(table: pd.DataFrame, last: pd.Timestamp) -> pd.DataFrame:
    """Every feature (not the target y) of the rows dated up to last."""
    return table.loc[table["date"] <= last].drop(columns="y")


def test_sales_after_the_cutoff_never_reach_a_feature():
    panel = toy_panel()
    changed = panel.copy()
    after = changed["date"] > CUTOFF
    changed.loc[after, "sales_model"] = changed.loc[after, "sales_model"] * 100 + 7
    # Training rows and the 16 forecast days: every feature must be identical.
    pd.testing.assert_frame_equal(rows_up_to(build(panel), LAST_TARGET), rows_up_to(build(changed), LAST_TARGET))


def test_promotions_after_the_target_dates_never_reach_a_feature():
    panel = toy_panel()
    changed = panel.copy()
    changed.loc[changed["date"] > LAST_TARGET, "onpromotion"] = 50
    pd.testing.assert_frame_equal(rows_up_to(build(panel), LAST_TARGET), rows_up_to(build(changed), LAST_TARGET))


def test_promotions_on_a_target_date_are_used():
    # Sanity check of the test above: the inputs known in advance do reach
    # the row of their own date, so the comparison can detect a change.
    panel = toy_panel()
    changed = panel.copy()
    changed.loc[changed["date"] == LAST_TARGET, "onpromotion"] = 50
    before, after = build(panel), build(changed)
    on_target = before["date"] == LAST_TARGET
    assert (after.loc[on_target, "onpromotion"] == 50).all()
    assert not before.loc[on_target, "promo_mean_28"].equals(after.loc[on_target, "promo_mean_28"])


def test_sales_lag_16_is_the_value_16_days_earlier():
    panel = toy_panel()
    table = build(panel)
    one = table[(table["store_nbr"] == 1) & (table["family"] == "A")].set_index("date")
    source = panel[(panel["store_nbr"] == 1) & (panel["family"] == "A")].set_index("date")["sales_model"]
    day = DATES[400]
    assert one.loc[day, "sales_lag_16"] == source.loc[day - pd.Timedelta(days=16)]
    assert one.loc[day, "sales_lag_364"] == source.loc[day - pd.Timedelta(days=364)]


def test_closed_days_are_missing_not_zero():
    table = build(toy_panel())
    christmas = pd.Timestamp("2015-12-25")
    assert table.loc[table["date"] == christmas, "y"].isna().all()
    sixteen_later = table["date"] == christmas + pd.Timedelta(days=16)
    assert table.loc[sixteen_later, "sales_lag_16"].isna().all()


def test_holiday_distances_and_paydays():
    table = build(toy_panel())
    row = table[(table["date"] == "2015-02-14") & (table["store_nbr"] == 1)].iloc[0]
    assert row["days_to_holiday"] == 2  # Carnival on the 16th
    assert row["days_since_holiday"] == features.HOLIDAY_DISTANCE_CAP  # none before
    row = table[(table["date"] == "2015-02-20") & (table["store_nbr"] == 1)].iloc[0]
    assert row["days_since_holiday"] == 3
    assert row["days_to_payday"] == 8  # 28 February
    assert table.loc[table["date"] == "2015-02-15", "days_to_payday"].eq(0).all()


def test_model_matrix_has_every_feature_as_a_number():
    matrix = features.model_matrix(build(toy_panel()))
    assert list(matrix.columns) == features.FEATURE_COLUMNS
    assert all(pd.api.types.is_numeric_dtype(matrix[c]) or matrix[c].dtype == bool for c in matrix.columns)


def test_every_feature_is_in_the_feature_dictionary():
    path = data.PROJECT_ROOT / "docs" / "feature_dictionary.md"
    if not path.exists():
        pytest.skip("feature dictionary not written yet")
    documented = set(re.findall(r"^\| `([a-z0-9_]+)` \|", path.read_text(encoding="utf-8"), flags=re.M))
    assert documented == set(features.FEATURE_COLUMNS)
