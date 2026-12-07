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
