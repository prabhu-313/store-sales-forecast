"""Checks of the rolling-origin fold definitions in src/backtest.py."""

import pandas as pd
import pytest

from src import backtest, data


@pytest.fixture
def folds():
    return backtest.define_folds()


def test_defined_folds_follow_the_protocol(folds):
    # check_folds asserts: at least 6 folds, no overlap, cutoffs before
    # windows, every window in development data and one covering the year end.
    backtest.check_folds(folds, pd.Timestamp("2017-07-30"))


def test_windows_never_overlap_and_follow_their_cutoff(folds):
    assert (folds["cutoff"] + pd.Timedelta(days=1) == folds["window_start"]).all()
    days = pd.concat([pd.Series(pd.date_range(s, e)) for s, e in zip(folds["window_start"], folds["window_end"])])
    assert not days.duplicated().any()


def test_saved_folds_match_the_definition(folds):
    if not backtest.FOLDS_PATH.exists():
        pytest.skip("folds not saved yet: run notebook 02")
    saved = backtest.load_folds()
    pd.testing.assert_frame_equal(saved, folds)
    backtest.check_folds(saved, data.development_end())


def test_overlapping_folds_are_refused():
    overlapping = backtest.define_folds([(d, "calibration") for d in
                                         ["2016-01-01", "2016-01-10", "2016-03-01",
                                          "2016-05-01", "2016-07-01", "2016-12-16"]])
    with pytest.raises(AssertionError, match="overlap"):
        backtest.check_folds(overlapping, pd.Timestamp("2017-07-30"))


def test_folds_file_is_write_once(folds, tmp_path):
    path = tmp_path / "folds.json"
    backtest.save_folds(folds, path)
    backtest.save_folds(folds, path)  # the same folds again are accepted
    moved = backtest.define_folds([("2016-01-01", "calibration")] + backtest.WINDOW_STARTS[1:])
    with pytest.raises(ValueError, match="different folds"):
        backtest.save_folds(moved, path)


def test_horizon_day_runs_from_1_to_16(folds):
    fold = folds.iloc[0]
    dates = pd.date_range(fold["window_start"], fold["window_end"])
    table = pd.DataFrame({"fold": int(fold["fold"]), "date": dates})
    assert backtest.horizon_day(table, folds).tolist() == list(range(1, data.HORIZON_DAYS + 1))
