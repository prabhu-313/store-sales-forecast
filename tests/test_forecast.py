"""Checks of the freeze and the write-once holdout run in src/forecast.py."""

import numpy as np
import pandas as pd
import pytest

from src import data, features, forecast
from toy_data import CARNIVAL, CUTOFF, LAST_TARGET, toy_calendar, toy_panel


def test_final_fold_matches_the_saved_holdout():
    if not data.HOLDOUT_PATH.exists():
        pytest.skip("holdout.json is created by notebook 01")
    fold = forecast.final_fold()
    start, end = data.load_holdout_range()
    assert fold["cutoff"] == data.development_end() == start - pd.Timedelta(days=1)
    assert (fold["window_start"], fold["window_end"]) == (start, end)
    assert (end - start).days + 1 == data.HORIZON_DAYS


# ------------------------------------------------- panel without future sales


@pytest.fixture
def panel_file(tmp_path):
    path = tmp_path / "panel.parquet"
    toy_panel().to_parquet(path, index=False)
    return path


def test_no_sale_after_the_cutoff_is_loaded(panel_file):
    panel = forecast.load_forecast_panel(CUTOFF, LAST_TARGET, panel_file)
    after = panel["date"] > CUTOFF
    assert after.sum() == 3 * features.MIN_LAG
    assert panel.loc[after, "sales_model"].isna().all()
    assert not panel.loc[after, ["is_closed", "is_unrecorded"]].any().any()
    # Promotions are known in advance and kept.
    assert panel.loc[after, "onpromotion"].notna().all()


def test_masked_panel_gives_the_same_features_as_the_full_one(panel_file):
    full = toy_panel()
    full = full[full["date"] <= LAST_TARGET]
    masked = forecast.load_forecast_panel(CUTOFF, LAST_TARGET, panel_file)
    a = features.build_features(full, toy_calendar(full), CARNIVAL)
    b = features.build_features(masked, toy_calendar(masked), CARNIVAL)
    window = a["date"] > CUTOFF
    columns = [c for c in a.columns if c != "y"]
    pd.testing.assert_frame_equal(a.loc[window, columns].reset_index(drop=True),
                                  b.loc[window, columns].reset_index(drop=True))


# ------------------------------------------------------------- freeze


def test_freeze_writes_once_then_only_verifies(tmp_path):
    reference = tmp_path / "source.py"
    reference.write_text("x = 1\n")
    content = {tmp_path / "frozen" / "a.csv": b"a\n1\n"}
    _, status = forecast.freeze(content, [reference], tmp_path / "frozen", report_copy=None)
    assert status == "frozen now"
    _, status = forecast.freeze(content, [reference], tmp_path / "frozen", report_copy=None)
    assert status == "verified"
    with pytest.raises(forecast.FrozenArtifactError):
        forecast.freeze({tmp_path / "frozen" / "a.csv": b"a\n2\n"}, [reference], tmp_path / "frozen", report_copy=None)
    assert (tmp_path / "frozen" / "a.csv").read_bytes() == b"a\n1\n"  # never overwritten


def test_a_changed_frozen_file_is_refused(tmp_path):
    reference = tmp_path / "source.py"
    reference.write_text("x = 1\n")
    forecast.freeze({tmp_path / "frozen" / "a.csv": b"a\n1\n"}, [reference], tmp_path / "frozen", report_copy=None)
    reference.write_text("x = 2\n")
    with pytest.raises(forecast.FrozenArtifactError):
        forecast.verify_manifest(tmp_path / "frozen" / forecast.MANIFEST_NAME)


# --------------------------------------------------------- write-once run


@pytest.fixture
def stub_run(tmp_path, monkeypatch):
    """run_holdout with the model, actuals and scoring replaced by counters."""
    frozen_dir = tmp_path / "frozen"
    forecast.freeze({frozen_dir / "a.csv": b"a\n1\n"}, [], frozen_dir, report_copy=None)
    calls = {"forecast": 0, "score": 0}
    rows = pd.DataFrame({"date": pd.to_datetime(["2017-01-01"]), "store_nbr": [1], "family": ["A"], "forecast": [2.0]})

    def fake_forecast(table, wide, frozen):
        calls["forecast"] += 1
        out = rows.copy()
        out.attrs.update({"crossed_q10_q90": 0, "crossed_quantiles": 0})
        return out

    def fake_score(forecasts, actuals, wide, fold):
        calls["score"] += 1
        return {name: (forecasts if name == "scored" else pd.DataFrame({"value": [0.5]}))
                for name in forecast.RESULT_FILES}

    monkeypatch.setattr(forecast, "load_frozen", lambda *a: {"fold": pd.Series({"fold": 0})})
    monkeypatch.setattr(forecast, "forecast_from_frozen", fake_forecast)
    monkeypatch.setattr(forecast, "load_actuals", lambda fold: None)
    monkeypatch.setattr(forecast, "score_holdout", fake_score)

    def run():
        return forecast.run_holdout(None, None, frozen_dir, tmp_path / "models", tmp_path / "run", None)

    return run, calls, tmp_path / "run"


def test_holdout_is_scored_once_and_then_only_verified(stub_run):
    run, calls, _ = stub_run
    first, status = run()
    assert status == "scored now"
    second, status = run()
    assert status == "verified, not rescored"
    assert calls == {"forecast": 1, "score": 1}
    pd.testing.assert_frame_equal(first["metrics"], second["metrics"])


def test_a_changed_holdout_result_is_refused(stub_run):
    run, _, run_dir = stub_run
    run()
    path = run_dir / forecast.RESULT_FILES["metrics"]
    path.write_text("value\n0.1\n")
    with pytest.raises(forecast.FrozenArtifactError):
        run()


def test_changed_sealed_forecasts_are_refused(stub_run):
    run, _, run_dir = stub_run
    run()
    pd.DataFrame({"forecast": [9.0]}).to_parquet(run_dir / forecast.FORECASTS_NAME)
    with pytest.raises(forecast.FrozenArtifactError):
        run()


# ------------------------------------------------------------ bootstrap


def test_bootstrap_point_values_are_the_full_sample_statistics():
    totals = pd.DataFrame({
        "actual": [10.0, 20.0, 30.0], "abs_lgbm": [1.0, 2.0, 3.0], "abs_base": [2.0, 4.0, 6.0],
        "err_lgbm": [-1.0, 0.0, 1.0], "err_base": [1.0, 1.0, 1.0], "inside": [1.0, 2.0, 2.0],
        "cost_A": [3.0, 3.0, 3.0], "cost_B": [2.0, 2.0, 2.0], "cost_C": [1.0, 1.0, 1.0], "rows": [2, 2, 2],
        "scale": [1.0, 0.0, 2.0], "mase_lgbm": [0.5, np.nan, 0.75], "mase_base": [1.0, np.nan, 1.5],
    })
    out = forecast.series_bootstrap(totals, samples=200).set_index("statistic")
    assert out.loc["wape_lightgbm", "value"] == pytest.approx(0.1)
    assert out.loc["interval_coverage", "value"] == pytest.approx(5 / 6)
    assert out.loc["mase_lightgbm", "value"] == pytest.approx(0.625)  # the zero-scale series is skipped
    assert out.loc["cost_per_sales_gap_C_minus_B", "value"] == pytest.approx(-0.05)
    assert (out["lower_95"] <= out["value"] + 1e-12).all() and (out["value"] <= out["upper_95"] + 1e-12).all()
