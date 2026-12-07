"""Checks of the global LightGBM fold runner in src/gbm.py, on toy data."""

import numpy as np
import pandas as pd
import pytest

from src import data, gbm
from toy_data import CUTOFF, build, toy_panel

TINY = {**gbm.BASE_PARAMS, "num_leaves": 7, "min_data_in_leaf": 20, "num_threads": 1}
ROUNDS = 30


@pytest.fixture
def fold() -> pd.Series:
    start = CUTOFF + pd.Timedelta(days=1)
    return pd.Series(
        {"fold": 1, "role": "calibration", "cutoff": CUTOFF, "window_start": start,
         "window_end": start + pd.Timedelta(days=data.HORIZON_DAYS - 1)}
    )


@pytest.fixture(autouse=True)
def models_in_tmp(tmp_path, monkeypatch):
    # Test models are saved in a temporary folder, never in models/.
    monkeypatch.setattr(gbm, "MODEL_DIR", tmp_path)


def run(panel, fold):
    out, info, _, _ = gbm.run_fold(build(panel), fold, "tiny", TINY, max_rounds=ROUNDS)
    return out, info


def test_sales_after_the_cutoff_never_change_a_forecast(fold):
    panel = toy_panel()
    changed = panel.copy()
    after = changed["date"] > CUTOFF
    changed.loc[after, "sales_model"] = changed.loc[after, "sales_model"] * 100 + 7
    before, _ = run(panel, fold)
    after_change, _ = run(changed, fold)
    np.testing.assert_array_equal(before["forecast_median"].to_numpy(), after_change["forecast_median"].to_numpy())
    # The family ratios come from the early-stopping window, before the cutoff.
    np.testing.assert_array_equal(before["family_ratio"].to_numpy(), after_change["family_ratio"].to_numpy())


def test_one_model_forecasts_all_window_days_of_every_series(fold):
    out, _ = run(toy_panel(), fold)
    assert len(out) == 3 * data.HORIZON_DAYS
    assert out.groupby(["store_nbr", "family"], observed=True)["date"].nunique().eq(data.HORIZON_DAYS).all()
    assert (out["forecast_median"] >= 0).all()


def test_early_stopping_window_ends_on_the_cutoff_and_misses_the_scored_days(fold):
    table = build(toy_panel())
    masks = gbm.fold_masks(table, fold)
    valid_dates = table.loc[masks["valid"], "date"]
    assert valid_dates.max() == CUTOFF
    assert valid_dates.nunique() == data.HORIZON_DAYS
    assert table.loc[masks["train"], "date"].max() < valid_dates.min()
    assert table.loc[masks["window"], "date"].min() > CUTOFF
    assert not (masks["train"] & masks["valid"]).any() and not (masks["valid"] & masks["window"]).any()


def test_closed_days_are_never_targets(fold):
    table = build(toy_panel())
    masks = gbm.fold_masks(table, fold)
    christmas = table["date"] == "2015-12-25"
    assert not (masks["train"] & christmas).any()


def test_a_series_starting_after_the_cutoff_is_not_forecast(fold):
    panel = toy_panel()
    late = (panel["store_nbr"] == 2) & (panel["date"] <= CUTOFF + pd.Timedelta(days=3))
    out, _ = run(panel[~late].reset_index(drop=True), fold)
    assert set(out["store_nbr"]) == {1}


def test_ratio_correction_is_applied_only_when_chosen():
    rows = pd.DataFrame(
        {"date": pd.Timestamp("2016-01-01"), "store_nbr": 1, "family": "A", "fold": 1, "model": "lightgbm",
         "actual": [10.0], "forecast_median": [8.0], "family_ratio": [1.25]}
    )
    assert gbm.finalize(rows, correct=True)["forecast"].iloc[0] == pytest.approx(10.0)
    assert gbm.finalize(rows, correct=False)["forecast"].iloc[0] == pytest.approx(8.0)
