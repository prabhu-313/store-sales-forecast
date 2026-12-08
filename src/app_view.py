"""What the Streamlit app shows, from the precomputed files only.

The app (app/app.py) calls these functions so the tests can check the same
values the page shows. Nothing here fits or scores a model: this module never
imports LightGBM or the frozen forecast code, only reads the files that
src/app_data.py wrote.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from src import data

APP_DIR = data.PROCESSED_DIR / "app"
FILES = {
    "series": "series.parquet",
    "history": "history.parquet",
    "holdout": "holdout.parquet",
    "future": "future.parquet",
    "future_quantiles": "future_quantiles.parquet",
    "backtest_scores": "backtest_scores.parquet",
}
APP_MANIFEST = "app_manifest.json"
HISTORY_DAYS = 60  # days of sales shown before each forecast window
LEVEL_STEP = 0.01  # spacing of the precomputed quantile levels
HOLDOUT_COLUMNS = ["date", "forecast", "lower_80", "upper_80", "actual"]


def level_column(q: float) -> str:
    """Column of the quantile grid for level q, for example q40 for 0.40."""
    return f"q{round(q * 100):02d}"


def grid_level(q: float) -> float:
    """The precomputed level closest to q, kept inside 0.01 to 0.99."""
    return float(np.clip(round(q / LEVEL_STEP) * LEVEL_STEP, LEVEL_STEP, 1 - LEVEL_STEP))


def critical_ratio(c_u: float, c_o: float) -> float:
    """The newsvendor target quantile q* = c_u / (c_u + c_o), as in src/decision.py."""
    return c_u / (c_u + c_o)


# ---------------------------------------------------------------- files


def load(app_dir: Path = APP_DIR) -> dict:
    """Every app table and the app manifest."""
    missing = [name for name in [*FILES.values(), APP_MANIFEST] if not (app_dir / name).exists()]
    if missing:
        raise FileNotFoundError(
            f"app files missing in {app_dir}: {missing}. Run: .venv\\Scripts\\python.exe -m src.app_data"
        )
    tables = {name: pd.read_parquet(app_dir / file) for name, file in FILES.items()}
    tables["manifest"] = json.loads((app_dir / APP_MANIFEST).read_text(encoding="utf-8"))
    return tables


def _one_series(frame: pd.DataFrame, store: int, family: str) -> pd.DataFrame:
    rows = frame[(frame["store_nbr"] == store) & (frame["family"] == family)]
    return rows.drop(columns=["store_nbr", "family"]).sort_values("date").reset_index(drop=True)


# ---------------------------------------------------------------- views


def series_info(app: dict, store: int, family: str) -> pd.Series:
    """Status, cost type and frozen costs of one series."""
    series = app["series"]
    rows = series[(series["store_nbr"] == store) & (series["family"] == family)]
    assert len(rows) == 1, f"no series {store} {family}"
    return rows.iloc[0]


def recent_history(app: dict, store: int, family: str, before: pd.Timestamp) -> pd.Series:
    """Sales of the HISTORY_DAYS days before a window (closed days blank)."""
    rows = _one_series(app["history"], store, family)
    first = before - pd.Timedelta(days=HISTORY_DAYS)
    rows = rows[(rows["date"] >= first) & (rows["date"] < before)]
    return rows.set_index("date")["sales"]


def holdout_view(app: dict, store: int, family: str) -> pd.DataFrame:
    """The sealed holdout forecast, 80% interval and actual of one series,
    exactly as saved. Empty for a series that had no sale before the holdout."""
    return _one_series(app["holdout"], store, family)[HOLDOUT_COLUMNS]


def future_view(app: dict, store: int, family: str) -> pd.DataFrame:
    """The illustrative forecast, interval and orders of one series."""
    return _one_series(app["future"], store, family)


def order_table(app: dict, store: int, family: str, c_u: float, c_o: float) -> pd.DataFrame:
    """Illustrative orders per day: policies A, B and C at the frozen costs,
    and the quantile order at the chosen costs."""
    future = future_view(app, store, family)
    quantiles = _one_series(app["future_quantiles"], store, family)
    level = grid_level(critical_ratio(c_u, c_o))
    return pd.DataFrame({
        "date": future["date"].dt.date,
        "A: same weekday last week": future["last_week"],
        "B: mean forecast": future["forecast"],
        "C: frozen q* quantile": future["order_quantile"],
        f"order at chosen costs (q = {level:.2f})": quantiles[level_column(level)],
    })


def backtest_view(app: dict, store: int, family: str) -> pd.Series | None:
    """The series' evaluation-fold WAPE, MASE and interval coverage, if it was backtested."""
    scores = app["backtest_scores"]
    rows = scores[(scores["store_nbr"] == store) & (scores["family"] == family)]
    return None if rows.empty else rows.iloc[0]


# ---------------------------------------------------------------- chart


def plot_window(history: pd.Series, window: pd.DataFrame, title: str, subtitle: str):
    """Recent sales, the 16-day forecast with its shaded 80% interval, and
    the actuals when the window has them."""
    import matplotlib.pyplot as plt

    from src.exploration import INK_SECONDARY, SERIES_COLORS, _style

    fig, ax = plt.subplots(figsize=(9, 4.2))
    ax.plot(history.index, history.to_numpy(), color=INK_SECONDARY, linewidth=1.5, label="sales")
    ax.fill_between(window["date"], window["lower_80"], window["upper_80"], color=SERIES_COLORS[0], alpha=0.2,
                    linewidth=0, label="80% interval")
    ax.plot(window["date"], window["forecast"], color=SERIES_COLORS[0], linewidth=2, label="forecast")
    tops = [history.max(), window["upper_80"].max()]
    if "actual" in window and window["actual"].notna().any():
        ax.plot(window["date"], window["actual"], color=SERIES_COLORS[1], linewidth=0, marker="o", markersize=5,
                label="actual sales")
        tops.append(window["actual"].max())
    top = np.nanmax([t for t in tops if pd.notna(t)] or [1.0])
    ax.set_ylim(0, max(top, 1.0) * 1.18)  # headroom so the legend never covers the data
    ax.set_ylabel("sales")
    ax.legend(frameon=False, fontsize=9, loc="upper left", ncols=4)
    _style(ax, title, subtitle)
    fig.autofmt_xdate()
    fig.tight_layout()
    return fig
