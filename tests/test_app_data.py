"""Checks of the app files built by src/app_data.py.

The toy tests run anywhere. The others need the local frozen artifacts and
app files and are skipped without them.
"""

import numpy as np
import pandas as pd
import pytest

from src import app_data, app_view, backtest, data, features, forecast
from toy_data import CARNIVAL, CUTOFF, LAST_TARGET, toy_calendar, toy_panel

KEYS = ["date", "store_nbr", "family"]
FROZEN_MANIFEST = forecast.FROZEN_DIR / forecast.MANIFEST_NAME
needs_frozen = pytest.mark.skipif(not FROZEN_MANIFEST.exists(), reason="frozen artifacts are made in Step 7")
needs_app = pytest.mark.skipif(not (app_view.APP_DIR / app_view.APP_MANIFEST).exists(),
                               reason="app files are made by python -m src.app_data")


def toy_fold() -> pd.Series:
    return pd.Series({"fold": app_data.FUTURE_FOLD, "role": "illustrative", "cutoff": CUTOFF,
                      "window_start": CUTOFF + pd.Timedelta(days=1), "window_end": LAST_TARGET})


# ------------------------------------------------------------ toy data


def test_app_inputs_use_the_shared_feature_builder(monkeypatch):
    panel = toy_panel()
    panel = panel[panel["date"] <= LAST_TARGET]
    real = features.build_features
    calls = []

    def spy(*args, **kwargs):
        calls.append(kwargs)
        return real(*args, **kwargs)

    monkeypatch.setattr(features, "build_features", spy)
    table, wide = app_data.window_inputs(panel, toy_fold(), toy_calendar(panel), CARNIVAL)
    assert len(calls) == 1
    # Keeping fewer rows before the cutoff changes no feature of a window row.
    full = real(panel, toy_calendar(panel), CARNIVAL)
    window = table["date"] > CUTOFF
    pd.testing.assert_frame_equal(table[window].reset_index(drop=True),
                                  full[full["date"] > CUTOFF].reset_index(drop=True))
    assert wide.index.max() == CUTOFF


def toy_side_tables(panel: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    calendar = panel[["date", "store_nbr", *data.HOLIDAY_FLAGS]].drop_duplicates(["date", "store_nbr"])
    holidays = pd.DataFrame({"date": pd.to_datetime(["2016-04-16", "2016-05-16"]),
                             "description": ["Terremoto Manabi", "Terremoto Manabi+30"]})
    stores = pd.DataFrame({"store_nbr": np.array([1, 2], dtype="int16"), "city": ["Quito", "Cuenca"],
                           "state": ["Pichincha", "Azuay"], "store_type": ["A", "B"],
                           "cluster": np.array([1, 2], dtype="int16")})
    return calendar, holidays, stores


def test_future_rows_carry_only_inputs_known_in_advance():
    panel = toy_panel()
    panel = panel[panel["date"] <= LAST_TARGET]
    history, future = panel[panel["date"] <= CUTOFF], panel[panel["date"] > CUTOFF]
    test_rows = future[["date", "store_nbr", "family", "onpromotion"]].astype({"family": str})
    # Store 2 never sold family B: it is in test.csv but has no panel rows.
    never_sold = test_rows[test_rows["store_nbr"] == 2].assign(family="B")
    rows = app_data.future_panel_rows(pd.concat([test_rows, never_sold]), history, *toy_side_tables(panel))

    assert len(rows) == len(test_rows)
    assert rows["sales_model"].isna().all()
    assert not rows[["is_closed", "is_unrecorded"]].any().any()
    known = [c for c in rows.columns if c not in forecast.SALES_COLUMNS]
    expected = future[known].sort_values(KEYS).reset_index(drop=True)
    pd.testing.assert_frame_equal(rows[known].sort_values(KEYS).reset_index(drop=True), expected)


# ------------------------------------------------ frozen artifacts (local)


@needs_frozen
def test_frozen_artifacts_reproduce_the_sealed_holdout_forecasts(monkeypatch):
    """Forecasts only: no actual is read and no sealed file is written."""
    def refuse(*args, **kwargs):
        raise AssertionError("the regression test must not read holdout actuals")

    monkeypatch.setattr(forecast, "load_actuals", refuse)
    monkeypatch.setattr(backtest, "window_actuals", refuse)
    sealed_path = forecast.RUN_DIR / forecast.FORECASTS_NAME
    record_path = forecast.RUN_DIR / forecast.RUN_RECORD_NAME
    before = {path: forecast.sha256_file(path) for path in [sealed_path, record_path] if path.exists()}

    frozen = forecast.load_frozen()
    fold = frozen["fold"]
    panel = forecast.load_forecast_panel(fold["cutoff"], fold["window_end"])
    rows = app_data.window_forecast(panel, fold, frozen)
    sealed = pd.read_parquet(sealed_path)

    merged = sealed.merge(rows, on=KEYS, how="outer", suffixes=("_sealed", "_now"), indicator=True)
    assert (merged["_merge"] == "both").all() and len(merged) == len(sealed)
    for column in ["forecast", "q10", "q90", "lower_80", "upper_80", "order_quantile", "seasonal_ma", "last_week"]:
        np.testing.assert_array_equal(merged[f"{column}_sealed"].to_numpy(), merged[f"{column}_now"].to_numpy(),
                                      err_msg=column)
    assert before == {path: forecast.sha256_file(path) for path in before}


@needs_frozen
def test_quantile_grid_matches_the_frozen_shifts():
    frozen = forecast.load_frozen()
    saved = frozen["residual_shifts"]
    levels = sorted(saved["level"].unique())
    refitted = app_data.residual_grid_shifts(frozen, levels)
    keys = ["level", "horizon_day", "family_group"]
    merged = saved.merge(refitted, on=keys, suffixes=("_frozen", "_grid"), validate="one_to_one")
    assert len(merged) == len(saved)
    np.testing.assert_array_equal(merged["shift_frozen"], merged["shift_grid"])


# ---------------------------------------------------------- app files


@needs_app
def test_app_holdout_file_is_the_sealed_forecast():
    app = app_view.load()
    sealed = pd.read_parquet(forecast.RUN_DIR / forecast.FORECASTS_NAME)
    merged = sealed.merge(app["holdout"], on=KEYS, suffixes=("_sealed", "_app"), validate="one_to_one")
    assert len(merged) == len(sealed) == len(app["holdout"])
    for column in ["forecast", "lower_80", "upper_80", "order_quantile", "last_week"]:
        np.testing.assert_array_equal(merged[f"{column}_sealed"], merged[f"{column}_app"], err_msg=column)


@needs_app
def test_future_file_covers_every_series_and_test_date():
    app = app_view.load()
    future = app["future"]
    start, end = data.load_test_date_range()
    assert future["date"].min() == start and future["date"].max() == end
    assert len(future) == len(app["series"]) * data.HORIZON_DAYS
    assert not future.duplicated(KEYS).any()
    assert (future["lower_80"] <= future["upper_80"]).all()
    never = future[future["never_sold"]]
    assert len(never) > 0
    assert (never[["forecast", "lower_80", "upper_80", "last_week", "order_quantile"]] == 0).all().all()


@needs_app
def test_grid_is_ordered_and_gives_policy_c_at_the_frozen_q_star():
    app = app_view.load()
    future = app["future"].merge(app["series"][["store_nbr", "family", "q_star"]], on=["store_nbr", "family"])
    grid = app["future_quantiles"]
    assert (grid[KEYS].to_numpy() == future[KEYS].to_numpy()).all()
    values = grid.drop(columns=KEYS).to_numpy()
    assert (np.diff(values, axis=1) >= 0).all()
    columns = future["q_star"].map(lambda q: app_view.level_column(app_view.grid_level(q)))
    picked = np.array([grid.at[i, c] for i, c in enumerate(columns)])
    np.testing.assert_array_equal(picked, future["order_quantile"].to_numpy())


@needs_app
def test_app_files_match_their_manifest_and_the_frozen_state():
    app = app_view.load()
    manifest = app["manifest"]
    assert manifest["frozen_manifest_sha256"] == forecast.sha256_file(FROZEN_MANIFEST)
    forecast.verify_manifest(FROZEN_MANIFEST)
    for name, digest in manifest["sha256"].items():
        assert forecast.sha256_file(app_view.APP_DIR / name) == digest, name
