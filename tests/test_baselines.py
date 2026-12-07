"""Toy-data checks of the baseline forecasts in src/baselines.py."""

import numpy as np
import pandas as pd
import pytest

from src import backtest, baselines

CUTOFF = pd.Timestamp("2016-01-31")  # a Sunday
WINDOW = pd.date_range("2016-02-01", periods=16, freq="D")


def history(values) -> pd.DataFrame:
    """One series ending on CUTOFF."""
    dates = pd.date_range(end=CUTOFF, periods=len(values), freq="D")
    return pd.DataFrame({(1, "A"): values}, index=dates, dtype="float64")


def forecast(values, model):
    forecasts, _ = baselines.baseline_forecasts(history(values), WINDOW)
    return forecasts[model].iloc[:, 0]


def test_seasonal_naive_repeats_the_last_week():
    last_week = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]  # Monday to Sunday
    out = forecast([9.0] * 21 + last_week, "seasonal_naive")
    assert out.tolist() == (last_week * 3)[:16]


def test_seasonal_naive_falls_back_to_an_earlier_week_on_a_closed_day():
    values = [5.0] * 28
    values[-7] = np.nan  # last Monday closed
    values[-14] = 8.0  # the Monday before
    out = forecast(values, "seasonal_naive")
    assert out[out.index.day_of_week == 0].eq(8.0).all()


def test_moving_averages_skip_closed_days():
    values = [4.0] * 26 + [np.nan, 10.0]
    assert forecast(values, "ma7").iloc[0] == pytest.approx((4 * 5 + 10) / 6)
    assert forecast(values, "ma28").iloc[0] == pytest.approx((4 * 26 + 10) / 27)


def test_naive_uses_the_last_open_day():
    assert forecast([3.0] * 27 + [np.nan], "naive").eq(3.0).all()


def test_a_series_closed_through_the_window_falls_back_to_naive():
    values = [6.0] * 2 + [np.nan] * 40
    forecasts, fallbacks = baselines.baseline_forecasts(history(values), WINDOW)
    assert forecasts["ma28"].iloc[:, 0].eq(6.0).all()
    assert fallbacks["ma28"] == 1


def test_forecasts_are_clipped_at_zero():
    forecasts, _ = baselines.baseline_forecasts(history([-1.0] * 28), WINDOW)
    for model in baselines.BASELINE_MODELS:
        assert (forecasts[model] >= 0).all().all()


def make_panel(days: int) -> pd.DataFrame:
    dates = pd.date_range("2015-12-01", periods=days, freq="D")
    rng = np.random.default_rng(42)
    return pd.DataFrame(
        {
            "date": dates,
            "store_nbr": np.int16(1),
            "family": "A",
            "sales_model": rng.uniform(0, 20, days),
            "is_closed": False,
            "is_unrecorded": False,
        }
    )


def test_values_after_the_cutoff_never_reach_a_forecast():
    fold = pd.Series(
        {"fold": 1, "cutoff": CUTOFF, "window_start": WINDOW[0], "window_end": WINDOW[-1]}
    )
    panel = make_panel(90)
    changed = panel.copy()
    after = changed["date"] > CUTOFF
    changed.loc[after, "sales_model"] = changed.loc[after, "sales_model"] * 100 + 7

    def run(p):
        table, _ = baselines.run_fold(p, backtest.wide_history(p), fold)
        return table.sort_values(["model", "date"])["forecast"].to_numpy()

    np.testing.assert_array_equal(run(panel), run(changed))
