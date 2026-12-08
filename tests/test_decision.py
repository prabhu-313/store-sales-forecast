"""Checks of the newsvendor rule and policy scoring in src/decision.py."""

import numpy as np
import pandas as pd
import pytest

from src import decision, metrics


def test_critical_ratio():
    assert decision.critical_ratio(0.3, 0.1) == pytest.approx(0.75)
    assert decision.critical_ratio(1, 1) == pytest.approx(0.5)


def test_every_family_has_one_cost_type():
    assert len(decision.COST_TYPES) == 33
    assert len(decision.FRESH) + len(decision.PACKAGED) + len(decision.SLOW) == 33
    assert set(decision.COST_TYPES.values()) == set(decision.COSTS)


def test_cost_is_zero_when_order_equals_demand():
    demand = np.array([0.0, 3.0, 12.5])
    assert decision.newsvendor_cost(demand, demand, 0.4, 0.6).sum() == 0


def test_cost_charges_each_side_its_own_price():
    # 2 units short at 0.4 and 3 units over at 0.6
    cost = decision.newsvendor_cost([10, 10], [8, 13], 0.4, 0.6)
    np.testing.assert_allclose(cost, [0.8, 1.8])


def test_fill_and_waste_rates():
    out = decision.outcome_summary(actual=[10, 10], order=[8, 13], c_u=0.4, c_o=0.6)
    assert out["fill_rate"] == pytest.approx(18 / 20)  # 8 + 10 units served
    assert out["waste_rate"] == pytest.approx(3 / 21)  # 3 of 21 ordered units left over


def test_cost_is_pinball_loss_times_cost_sum():
    rng = np.random.default_rng(42)
    actual, order = rng.gamma(2, 10, 500), rng.gamma(2, 10, 500)
    c_u, c_o = 0.3, 0.1
    q = decision.critical_ratio(c_u, c_o)
    mean_cost = decision.newsvendor_cost(actual, order, c_u, c_o).mean()
    assert mean_cost == pytest.approx((c_u + c_o) * metrics.pinball_loss(actual, order, q))


def test_quantiles_never_cross_after_sorting():
    values = np.array([[1.0, 3.0, 2.0], [0.0, 0.0, 1.0], [5.0, 4.0, 3.0]])
    ordered, crossed = decision.sort_quantiles(values)
    assert crossed == 2
    assert (np.diff(ordered, axis=1) >= 0).all()


def test_share_range_handles_ties_at_zero():
    # Half the actuals are zero and the quantile is zero: any level up to 0.5 fits.
    below, at_or_below = decision.share_range([0, 0, 1, 2], [0, 0, 0, 0])
    assert (below, at_or_below) == (0.0, 0.5)
    assert decision.gap_to_range(0.4, below, at_or_below) == 0
    assert decision.gap_to_range(0.75, below, at_or_below) == pytest.approx(0.25)


def test_pick_level_takes_each_rows_column():
    quantiles = pd.DataFrame({"q0.400": [1.0, 2.0], "q0.750": [5.0, 6.0]})
    picked = decision.pick_level(quantiles, pd.Series([0.75, 0.4]))
    np.testing.assert_allclose(picked, [5.0, 2.0])


def test_sensitivity_grid_moves_q_star_the_right_way():
    grid = decision.sensitivity_grid().set_index(["cost_type", "c_u_factor", "c_o_factor"])["q_star"]
    assert grid[("packaged", 1.5, 0.5)] > grid[("packaged", 1.0, 1.0)] > grid[("packaged", 0.5, 1.5)]
    assert grid[("slow", 1.5, 1.5)] == pytest.approx(0.5)
