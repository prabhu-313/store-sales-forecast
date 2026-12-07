"""Rolling-origin backtest folds and the shared forecast table.

Each fold trains on everything up to its cutoff and forecasts the next
HORIZON_DAYS days. The folds are fixed here and saved once, before any model
result exists, so no model can influence where it is tested.
"""

import json
from pathlib import Path

import pandas as pd

from src.data import HORIZON_DAYS, PROCESSED_DIR

FOLDS_PATH = PROCESSED_DIR / "folds.json"
FORECASTS_DIR = PROCESSED_DIR / "forecasts"
FULLY_RECORDED_FROM = pd.Timestamp("2015-06-01")  # last recording gap ends 2015-05-31
FORECAST_COLUMNS = ["date", "store_nbr", "family", "fold", "model", "forecast", "actual"]
INTERVAL_COLUMNS = ["lower_80", "upper_80"]  # 80% prediction interval, when a model gives one
SERIES_KEY = ["store_nbr", "family"]

# First day of each forecast window, oldest first. The older half calibrates
# intervals, the newer half compares models. Each half holds one year end.
WINDOW_STARTS = [
    ("2015-12-16", "calibration"),
    ("2016-03-01", "calibration"),
    ("2016-06-16", "calibration"),
    ("2016-09-01", "calibration"),
    ("2016-12-16", "evaluation"),
    ("2017-03-01", "evaluation"),
    ("2017-05-16", "evaluation"),
    ("2017-07-15", "evaluation"),
]


def define_folds(window_starts: list[tuple[str, str]] = WINDOW_STARTS) -> pd.DataFrame:
    """One row per fold: number, role, cutoff (last training day) and window."""
    rows = []
    for number, (start, role) in enumerate(window_starts, start=1):
        start = pd.Timestamp(start)
        rows.append(
            {
                "fold": number,
                "role": role,
                "cutoff": start - pd.Timedelta(days=1),
                "window_start": start,
                "window_end": start + pd.Timedelta(days=HORIZON_DAYS - 1),
            }
        )
    folds = pd.DataFrame(rows)
    # Same resolution as the panel dates, so comparisons never mix units.
    return folds.astype({c: "datetime64[ns]" for c in ["cutoff", "window_start", "window_end"]})


def check_folds(folds: pd.DataFrame, development_end: pd.Timestamp) -> None:
    """Assert the protocol rules for fold definitions."""
    assert len(folds) >= 6, "fewer than 6 folds"
    assert (folds["cutoff"] < folds["window_start"]).all(), "a cutoff does not precede its window"
    lengths = (folds["window_end"] - folds["window_start"]).dt.days + 1
    assert (lengths == HORIZON_DAYS).all(), "a window is not HORIZON_DAYS long"
    ordered = folds.sort_values("window_start")
    assert (ordered["window_start"].iloc[1:].to_numpy() > ordered["window_end"].iloc[:-1].to_numpy()).all(), (
        "forecast windows overlap"
    )
    assert (folds["window_end"] <= development_end).all(), "a window reaches the holdout"
    assert (folds["window_start"] >= FULLY_RECORDED_FROM).all(), "a window lies in a recording gap period"
    has_christmas = [
        pd.Timestamp(year=w.year, month=12, day=25) in pd.date_range(w, e)
        for w, e in zip(folds["window_start"], folds["window_end"])
    ]
    assert any(has_christmas), "no window covers the year end"
    # Calibration folds come first, evaluation folds after them.
    roles = ordered["role"].tolist()
    assert roles == sorted(roles), "a calibration fold is newer than an evaluation fold"


def _to_record(folds: pd.DataFrame) -> list[dict]:
    record = folds.copy()
    for column in ["cutoff", "window_start", "window_end"]:
        record[column] = record[column].dt.strftime("%Y-%m-%d")
    return record.to_dict(orient="records")


def save_folds(folds: pd.DataFrame, path: Path = FOLDS_PATH) -> None:
    """Write the folds to a file. Write-once: an existing file must match."""
    record = _to_record(folds)
    if path.exists():
        saved = json.loads(path.read_text(encoding="utf-8"))
        if saved != record:
            raise ValueError(f"{path.name} already holds different folds")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")


def load_folds(path: Path = FOLDS_PATH) -> pd.DataFrame:
    folds = pd.DataFrame(json.loads(path.read_text(encoding="utf-8")))
    for column in ["cutoff", "window_start", "window_end"]:
        folds[column] = pd.to_datetime(folds[column]).astype("datetime64[ns]")
    return folds


# ----------------------------------------------------- model inputs


def model_history(panel: pd.DataFrame) -> pd.Series:
    """sales_model with closed and unrecorded days set to missing.

    A closed store or an unrecorded family says nothing about demand, so
    those days must be skipped by every model, not read as zero sales.
    """
    return panel["sales_model"].where(~panel["is_closed"] & ~panel["is_unrecorded"])


def wide_history(panel: pd.DataFrame) -> pd.DataFrame:
    """Date x series matrix of model_history, float32, one column per series."""
    values = panel[["date", *SERIES_KEY]].assign(value=model_history(panel).astype("float32"))
    wide = values.pivot_table(index="date", columns=SERIES_KEY, values="value", observed=True, dropna=False)
    # pivot_table sorts dates; reindex makes every calendar day a row.
    return wide.reindex(pd.date_range(wide.index.min(), wide.index.max(), freq="D"))


def series_started_by(panel: pd.DataFrame, cutoff: pd.Timestamp) -> pd.MultiIndex:
    """Series whose first row (first sale) is on or before the cutoff."""
    first = panel.groupby(SERIES_KEY, observed=True)["date"].min()
    return first[first <= cutoff].index


def window_actuals(panel: pd.DataFrame, fold: pd.Series) -> pd.DataFrame:
    """Actual values of one fold window: model history, missing where not scored."""
    in_window = panel["date"].between(fold["window_start"], fold["window_end"])
    rows = panel.loc[in_window, ["date", *SERIES_KEY, "is_unrecorded"]]
    assert not rows["is_unrecorded"].any(), "a fold window contains unrecorded rows"
    actual = model_history(panel.loc[in_window])
    return rows[["date", *SERIES_KEY]].assign(actual=actual.astype("float32"))


def horizon_day(table: pd.DataFrame, folds: pd.DataFrame) -> pd.Series:
    """Days from the fold cutoff to each row's date: 1 to HORIZON_DAYS."""
    cutoff = table["fold"].map(folds.set_index("fold")["cutoff"])
    return (table["date"] - cutoff).dt.days.astype("int8")
