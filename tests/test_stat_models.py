"""Toy-data checks of the statistical models in src/stat_models.py."""

import numpy as np
import pandas as pd
import pytest
from statsmodels.tsa.statespace.sarimax import SARIMAX

from src import data, stat_models

CUTOFF = pd.Timestamp("2016-06-30")
FOLD = pd.Series(
    {
        "fold": 1,
        "cutoff": CUTOFF,
        "window_start": CUTOFF + pd.Timedelta(days=1),
        "window_end": CUTOFF + pd.Timedelta(days=16),
    }
)


def toy_frame(days_before: int = 120) -> pd.DataFrame:
    """A weekly-patterned series with every exogenous column, through the window."""
    dates = pd.date_range(end=FOLD["window_end"], periods=days_before + 16, freq="D")
    rng = np.random.default_rng(42)
    frame = pd.DataFrame(index=dates)
    frame["y"] = 20 + 5 * np.sin(2 * np.pi * dates.day_of_week / 7) + rng.normal(0, 1, len(dates))
    for column in stat_models.EXOG_COLUMNS:
        frame[column] = 0.0
    frame["promo_log"] = np.log1p(rng.integers(0, 5, len(dates)))
    frame["is_payday"] = ((dates.day == 15) | dates.is_month_end).astype(float)
    return frame.asfreq("D")


@pytest.fixture
def small_candidates(monkeypatch):
    """One short candidate per model, so the tests run in seconds."""
    monkeypatch.setattr(stat_models, "TRAIN_DAYS", 84)
    monkeypatch.setattr(stat_models, "ETS_TRENDS", [False])
    monkeypatch.setattr(stat_models, "SARIMAX_ORDERS", [((1, 0, 0), "c")])
    monkeypatch.setattr(stat_models, "SEASONAL_ORDER", (1, 0, 0, 7))


def run(frame: pd.DataFrame):
    return stat_models.fit_series_fold(frame, (1, "A"), FOLD, cache_dir=None)


def test_values_after_the_cutoff_never_reach_a_forecast(small_candidates):
    frame = toy_frame()
    changed = frame.copy()
    changed.loc[changed.index > CUTOFF, "y"] = changed.loc[changed.index > CUTOFF, "y"] * 100 + 7
    first, _, _ = run(frame)
    second, _, _ = run(changed)
    np.testing.assert_array_equal(first["forecast_median"], second["forecast_median"])
    np.testing.assert_array_equal(first["upper_80"], second["upper_80"])


def test_only_known_inputs_that_vary_in_training_are_used(small_candidates):
    frame = toy_frame()
    frame.loc[frame.index[10], "hol_local"] = 1.0  # one day only: too rare to estimate
    frame.loc[frame.index[::30], "hol_event"] = 1.0  # several days: kept
    _, records, _ = run(frame)
    used = next(r for r in records if r["model"] == "sarimax")["exog_used"].split(",")
    assert used == ["promo_log", "hol_event", "is_payday"]
    assert set(used) <= set(stat_models.EXOG_COLUMNS)
    assert all(r["exog_used"] == "" for r in records if r["model"] != "sarimax")


def test_series_frame_splits_carnival_from_other_national_holidays():
    dates = pd.date_range("2016-02-07", periods=4, freq="D")
    rows = pd.DataFrame(
        {
            "date": dates,
            "sales_model": [1.0, 2.0, 3.0, 4.0],
            "is_closed": [False, False, False, True],
            "is_unrecorded": False,
            "onpromotion": [0, 3, 0, 0],
            "hol_national": [False, True, True, False],
            **{c: False for c in ["hol_regional", "hol_local", "hol_additional", "hol_work_day", "hol_event"]},
            "is_payday": False,
            "is_earthquake_period": False,
        }
    )
    frame = stat_models.series_frame(rows, pd.DatetimeIndex(["2016-02-08"]))
    assert frame["is_carnival"].tolist() == [0, 1, 0, 0]
    assert frame["hol_national_other"].tolist() == [0, 0, 1, 0]
    assert np.isnan(frame["y"].iloc[-1])  # a closed day is missing, not zero
    assert list(frame.columns) == ["y", *stat_models.EXOG_COLUMNS]


def test_forecasts_and_bounds_are_ordered_and_never_negative():
    mu = np.array([-3.0, 0.0, 2.0])
    var = np.array([4.0, 1.0, 0.5])
    for transform in ["raw", "log1p"]:
        out = stat_models.to_sales_scale(mu, var, transform, scale=2.0)
        for values in out.values():
            assert (values >= 0).all()
        assert (out["lower_80"] <= out["forecast_median"]).all()
        assert (out["forecast_median"] <= out["upper_80"]).all()
    log = stat_models.to_sales_scale(mu, var, "log1p", scale=1.0)
    assert (log["forecast_mean"] >= log["forecast_median"]).all()  # equal only where both clip to 0


def test_mean_correction_changes_only_the_point_forecast():
    table = pd.DataFrame(
        {
            "date": pd.Timestamp("2016-07-01"),
            "store_nbr": 1,
            "family": "A",
            "fold": 1,
            "model": ["ets", "sarimax"],
            "forecast_median": [2.0, 2.0],
            "forecast_mean": [3.0, 3.0],
            "actual": [2.5, 2.5],
            "lower_80": [1.0, 1.0],
            "upper_80": [5.0, 5.0],
        }
    )
    out = stat_models.choose_point_forecast(table, {"ets": True, "sarimax": False})
    assert out["forecast"].tolist() == [3.0, 2.0]
    assert out["forecast_median"].tolist() == [2.0, 2.0]
    assert out["lower_80"].tolist() == [1.0, 1.0] and out["upper_80"].tolist() == [5.0, 5.0]


def test_aic_on_the_sales_scale_undoes_the_rescaling():
    rng = np.random.default_rng(42)
    y = pd.Series(50 + np.cumsum(rng.normal(0, 1, 200)) * 0.2 + rng.normal(0, 2, 200))
    direct = SARIMAX(y, order=(1, 0, 0), trend="c").fit(disp=False)
    z, scale = stat_models.to_model_scale(y, "raw")
    scaled = SARIMAX(z, order=(1, 0, 0), trend="c").fit(disp=False)
    counted = y.iloc[scaled.loglikelihood_burn :].to_numpy()
    corrected = stat_models.sales_scale_aic(scaled.aic, counted, "raw", scale)
    assert corrected == pytest.approx(direct.aic, abs=0.1)


def test_aic_of_a_log1p_fit_adds_the_log_jacobian():
    y = np.array([0.0, 1.0, 9.0])
    expected = 10.0 + 2 * (np.log(1) + np.log(2) + np.log(10))
    assert stat_models.sales_scale_aic(10.0, y, "log1p", 1.0) == pytest.approx(expected)


def test_ljung_box_tells_noise_from_autocorrelation_with_gaps():
    rng = np.random.default_rng(42)
    noise = rng.normal(size=600)
    ar = np.zeros(600)
    for t in range(1, 600):
        ar[t] = 0.7 * ar[t - 1] + noise[t]
    noise[[50, 300]] = np.nan  # closed days leave gaps
    ar[[50, 300]] = np.nan
    assert stat_models.ljung_box_pvalue(noise) > 0.05
    assert stat_models.ljung_box_pvalue(ar) < 0.001


def test_carnival_dates_skip_transferred_rows():
    holidays = pd.DataFrame(
        {
            "date": pd.to_datetime(["2016-02-08", "2016-02-09", "2016-02-10", "2016-03-01"]),
            "description": ["Carnaval", "Carnaval", "Carnaval", "Other"],
            "transferred": [False, False, True, False],
        }
    )
    assert list(data.carnival_dates(holidays)) == list(pd.to_datetime(["2016-02-08", "2016-02-09"]))
