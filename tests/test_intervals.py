"""Checks of the interval calibration in src/intervals.py."""

import numpy as np
import pandas as pd
import pytest

from src import intervals, metrics
from tests.toy_data import toy_panel

FOLDS = pd.DataFrame({"fold": [1, 2], "role": ["calibration", "evaluation"]})


def synthetic_table(rows_per_fold: int = 20_000, seed: int = 42) -> pd.DataFrame:
    """Actuals drawn around a known forecast with lognormal noise, two folds,
    two cells. Cell "b" is noisier, so it needs a wider interval."""
    rng = np.random.default_rng(seed)
    parts = []
    for fold in (1, 2):
        cell = rng.choice(["a", "b"], rows_per_fold)
        forecast = rng.uniform(5, 500, rows_per_fold)
        sigma = np.where(cell == "a", 0.2, 0.6)
        actual = np.expm1(np.log1p(forecast) + rng.normal(0, sigma))
        parts.append(pd.DataFrame({"fold": fold, "cell": cell, "forecast": forecast, "actual": actual}))
    return pd.concat(parts, ignore_index=True)


def test_residual_interval_reaches_its_level_on_new_data():
    table = synthetic_table()
    out, shifts = intervals.calibrated_interval(table, FOLDS, "forecast", "forecast", ["cell"])
    evaluation = out[out["fold"] == 2]
    for cell in ("a", "b"):
        rows = evaluation[evaluation["cell"] == cell]
        assert metrics.coverage(rows["actual"], rows["lower_80"], rows["upper_80"]) == pytest.approx(0.8, abs=0.02)
    upper = shifts[shifts["bound"] == "upper"].set_index("cell")["shift"]
    assert upper["b"] > upper["a"]  # the noisier cell gets the wider interval


def test_shifts_use_calibration_folds_only():
    table = synthetic_table()
    before = intervals.fit_shifts(table, FOLDS, "forecast", 0.9, ["cell"])
    changed = table.copy()
    changed.loc[changed["fold"] == 2, "actual"] *= 100  # evaluation rows only
    after = intervals.fit_shifts(changed, FOLDS, "forecast", 0.9, ["cell"])
    pd.testing.assert_frame_equal(before, after)


def test_small_cells_fall_back_to_their_pooled_group():
    table = synthetic_table(rows_per_fold=2_000)
    table["horizon_day"] = np.where(table.index % 50 == 0, 99, 1)  # day 99 holds few rows
    shifts = intervals.fit_shifts(table, FOLDS, "forecast", 0.9, ["horizon_day", "cell"], min_rows=200)
    small = shifts[shifts["horizon_day"] == 99]
    assert small["pooled"].all()
    pooled = intervals.fit_shifts(table, FOLDS, "forecast", 0.9, ["cell"]).set_index("cell")["shift"]
    assert small.set_index("cell")["shift"].to_dict() == pytest.approx(pooled.to_dict())


def test_bounds_are_never_negative_and_never_cross():
    table = synthetic_table()
    table.loc[::7, "forecast"] = 0.0
    table.loc[::5, "actual"] = 0.0
    out, _ = intervals.calibrated_interval(table, FOLDS, "forecast", "forecast", ["cell"])
    assert (out["lower_80"] >= 0).all()
    assert (out["lower_80"] <= out["upper_80"]).all()


def test_crossed_quantiles_are_sorted():
    lower, upper, crossed = intervals.order_bounds([1.0, 5.0, 3.0], [2.0, 4.0, 3.0])
    assert crossed == 1
    assert (lower <= upper).all()
    assert list(lower) == [1.0, 4.0, 3.0] and list(upper) == [2.0, 5.0, 3.0]


def test_conformal_quantile_moves_towards_the_tail():
    values = np.arange(1, 10, dtype=float)  # n = 9: (n + 1) * 0.9 = 9, the largest value
    assert intervals.conformal_quantile(values, 0.9) == 9.0
    assert intervals.conformal_quantile(values, 0.1) == 1.0


def test_family_groups_ignore_data_after_their_date():
    panel = toy_panel()
    until = panel["date"].min() + pd.Timedelta(days=300)
    before = intervals.family_groups(panel, until)
    changed = panel.copy()
    later = changed["date"] > until
    changed.loc[later, "sales_model"] = 0.0
    pd.testing.assert_frame_equal(before, intervals.family_groups(changed, until))


def test_family_groups_follow_the_rule():
    panel = toy_panel()
    until = panel["date"].max()
    # Family B: zero on most days, so it is sparse.
    panel.loc[(panel["family"] == "B") & (panel.index % 3 != 0), "sales_model"] = 0.0
    groups = intervals.family_groups(panel, until)
    assert groups.loc["B", "family_group"] == "sparse"
    assert groups.loc["A", "family_group"] == "large"  # most of the sales


def test_a_family_without_history_is_sparse():
    panel = toy_panel()
    until = panel["date"].min() + pd.Timedelta(days=300)
    # Family B starts selling after the group window: no rows before then.
    panel = panel[~((panel["family"] == "B") & (panel["date"] <= until))]
    groups = intervals.family_groups(panel, until)
    assert groups.loc["B", "family_group"] == "sparse"
    assert np.isnan(groups.loc["B", "zero_share"])
