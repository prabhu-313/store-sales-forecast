"""Small checks of the error metrics in src/metrics.py."""

import numpy as np
import pandas as pd
import pytest

from src import metrics


def test_wape_is_zero_for_a_perfect_forecast():
    y = np.array([3.0, 0.0, 5.5, 2.0])
    assert metrics.wape(y, y) == 0.0


def test_wape_by_hand():
    assert metrics.wape([10, 10], [12, 7]) == pytest.approx(5 / 20)


def test_bias_is_positive_for_over_forecasts():
    assert metrics.bias([10, 10], [12, 11]) > 0
    assert metrics.bias([10, 10], [8, 9]) < 0


def test_missing_actuals_are_not_scored():
    # The missing actual is a closed day: its forecast must not count.
    assert metrics.wape([10, np.nan], [10, 500]) == 0.0
    assert metrics.bias([10, np.nan], [10, 500]) == 0.0


def test_mase_scale_is_the_seasonal_naive_error():
    # Week two is week one plus 2 on every day, so every lag-7 error is 2.
    history = pd.Series([1, 2, 3, 4, 5, 6, 7, 3, 4, 5, 6, 7, 8, 9], dtype="float64")
    assert metrics.mase_scale(history) == pytest.approx(2.0)
    assert metrics.mase([4, 6], [3, 3], scale=2.0) == pytest.approx(2.0 / 2.0)


def test_mase_scale_skips_missing_days():
    history = pd.Series([1.0] * 7 + [3.0, np.nan] + [1.0] * 5)
    # Valid lag-7 pairs: 3 vs 1 (error 2), then five pairs with error 0.
    assert metrics.mase_scale(history) == pytest.approx(2 / 6)


def test_mase_is_nan_for_a_constant_training_series():
    history = pd.Series([4.0] * 21)
    scale = metrics.mase_scale(history)
    assert scale == 0
    assert np.isnan(metrics.mase([4, 5], [4, 4], scale))


def test_score_by_fold_skips_zero_scale_series_in_mase():
    table = pd.DataFrame(
        {
            "fold": 1,
            "model": "m",
            "store_nbr": [1, 1, 2, 2],
            "family": ["A", "A", "A", "A"],
            "forecast": [2.0, 2.0, 1.0, 1.0],
            "actual": [3.0, 1.0, 1.0, np.nan],
        }
    )
    scales = pd.DataFrame({"fold": 1, "store_nbr": [1, 2], "family": ["A", "A"], "scale": [0.5, 0.0]})
    row = metrics.score_by_fold(table, scales).iloc[0]
    assert row["wape"] == pytest.approx(2 / 5)
    assert row["mase"] == pytest.approx(1.0 / 0.5)
    assert row["rows_scored"] == 3
    assert row["series_skipped_mase"] == 1


def test_score_by_pools_each_group_and_skips_missing_actuals():
    table = pd.DataFrame(
        {
            "family": ["A", "A", "B", "B"],
            "actual": [10.0, np.nan, 4.0, 6.0],
            "forecast": [12.0, 99.0, 4.0, 6.0],
        }
    )
    out = metrics.score_by(table, ["family"]).set_index("family")
    assert out.loc["A", "wape"] == pytest.approx(0.2)
    assert out.loc["A", "bias"] == pytest.approx(0.2)
    assert out.loc["B", "wape"] == 0.0


def test_rmsle_is_zero_for_a_perfect_forecast():
    y = np.array([0.0, 3.0, 120.5])
    assert metrics.rmsle(y, y) == 0.0


def test_rmsle_by_hand():
    # log1p(e - 1) = 1 and log1p(0) = 0: errors 1 and 0, so sqrt(1 / 2).
    assert metrics.rmsle([0.0, 5.0], [np.e - 1, 5.0]) == pytest.approx(np.sqrt(0.5))


def test_pinball_loss_weighs_the_two_tails():
    # q = 0.9: a shortfall of 10 costs 0.9 per unit, an excess of 10 costs 0.1.
    assert metrics.pinball_loss([20.0], [10.0], 0.9) == pytest.approx(9.0)
    assert metrics.pinball_loss([10.0], [20.0], 0.9) == pytest.approx(1.0)
    assert metrics.pinball_loss([10.0], [10.0], 0.9) == 0.0


def test_coverage_counts_the_closed_interval():
    actual = [0.0, 5.0, 10.0, 11.0, np.nan]
    lower = [0.0, 4.0, 4.0, 4.0, 100.0]
    upper = [2.0, 10.0, 10.0, 10.0, 200.0]
    # 0 with lower 0 and 10 with upper 10 are covered; 11 is not; nan is not scored.
    assert metrics.coverage(actual, lower, upper) == pytest.approx(3 / 4)


def test_interval_summary_miss_shares_add_up():
    actual = np.array([1.0, 5.0, 9.0, 20.0])
    out = metrics.interval_summary(actual, np.full(4, 2.0), np.full(4, 10.0))
    assert out["below_lower"] == 0.25 and out["above_upper"] == 0.25
    assert out["coverage"] + out["below_lower"] + out["above_upper"] == pytest.approx(1.0)
