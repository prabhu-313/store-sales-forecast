"""The Streamlit app, run headless with Streamlit's test harness.

Needs the local app files (python -m src.app_data); skipped without them.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from src import app_view, data, forecast

APP_PATH = Path(__file__).resolve().parents[1] / "app" / "app.py"
pytestmark = pytest.mark.skipif(not (app_view.APP_DIR / app_view.APP_MANIFEST).exists(),
                                reason="app files are made by python -m src.app_data")
STORE, FAMILY = 1, "BEVERAGES"


def run_app(store: int = STORE, family: str = FAMILY, view: int = 0) -> AppTest:
    app = AppTest.from_file(str(APP_PATH), default_timeout=120).run()
    app.sidebar.selectbox[0].set_value(store).run()
    app.sidebar.selectbox[1].set_value(family).run()
    if view:
        radio = app.sidebar.radio[0]
        radio.set_value(radio.options[view]).run()
    assert not app.exception, app.exception
    return app


def test_app_shows_exactly_the_sealed_holdout_forecast():
    app = run_app()
    shown = app.dataframe[0].value.reset_index(drop=True)
    sealed = pd.read_parquet(forecast.RUN_DIR / forecast.FORECASTS_NAME)
    sealed = sealed[(sealed["store_nbr"] == STORE) & (sealed["family"] == FAMILY)].sort_values("date")
    assert len(shown) == len(sealed) == data.HORIZON_DAYS
    np.testing.assert_array_equal(pd.to_datetime(shown["date"]).to_numpy(), sealed["date"].to_numpy())
    for column in ["forecast", "lower_80", "upper_80"]:
        np.testing.assert_array_equal(shown[column].to_numpy(), sealed[column].to_numpy(), err_msg=column)


def test_views_are_labelled_and_the_notice_is_shown():
    app = run_app()
    start, end = data.load_holdout_range()
    test_start, test_end = data.load_test_date_range()
    options = app.sidebar.radio[0].options
    assert options[0].startswith(f"Holdout, {start:%Y-%m-%d} to {end:%Y-%m-%d}")
    assert options[1].startswith(f"Illustrative future, {test_start:%Y-%m-%d} to {test_end:%Y-%m-%d}")
    assert app.header[0].value == options[0]
    assert "not a replenishment system" in app.warning[0].value


def test_future_view_orders_follow_the_chosen_costs():
    app = run_app(view=1)
    future = pd.read_parquet(app_view.APP_DIR / app_view.FILES["future"])
    future = future[(future["store_nbr"] == STORE) & (future["family"] == FAMILY)].sort_values("date")
    orders = app.dataframe[0].value
    np.testing.assert_allclose(orders["C: frozen q* quantile"], future["order_quantile"].round(2))
    # A higher shortage cost moves the target quantile and the order up.
    before = orders.iloc[:, -1].sum()
    app.sidebar.number_input[0].set_value(2.0).run()
    assert app.dataframe[0].value.iloc[:, -1].sum() > before
