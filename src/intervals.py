"""80% prediction intervals: LightGBM quantile models, residual-based
intervals around the LightGBM forecast, and a calibration step that fixes
miscoverage using the calibration folds only.

Every interval is handled on the log1p scale, where errors are roughly
multiplicative: bounds stay non-negative after expm1 and their width grows
with the level of the series.

The quantile models take a long time to fit, so they can be fitted (and
cached in models/lgbm) one fold at a time before the notebook runs:

    .venv\\Scripts\\python.exe -m src.intervals --fold 1 --alpha 0.1
"""

import argparse
import gc
import time

import numpy as np
import pandas as pd

from src import backtest, data, features, gbm, metrics

LOWER_Q = 0.1
UPPER_Q = 0.9
INTERVAL_LEVEL = UPPER_Q - LOWER_Q
TUNING_PATH = data.PROJECT_ROOT / "reports" / "lgbm_tuning.csv"

# Family groups for calibration, fixed before any interval was computed.
SPARSE_ZERO_SHARE = 0.10  # the Step 2 threshold for intermittent series, applied to families
LARGE_SALES_SHARE = 0.03  # a family with at least this share of sales is large
GROUP_DAYS = 365  # the groups describe the year up to the last calibration window
MIN_CELL_ROWS = 200  # smaller horizon x group cells fall back to the pooled group
CELL_KEYS = ["horizon_day", "family_group"]


# --------------------------------------------------- quantile models


def chosen_config() -> str:
    """The LightGBM setting chosen in Step 5 on the calibration folds."""
    return gbm.choose_config(pd.read_csv(TUNING_PATH))


def quantile_params(q: float, config: str) -> dict:
    """Step 5 settings with the quantile (pinball) objective on log1p(sales)."""
    return {**gbm.BASE_PARAMS, **gbm.TUNING_GRID[config], "objective": "quantile", "alpha": q}


def quantile_config_name(q: float, config: str) -> str:
    return f"q{round(q * 100):02d}_{config}"


def load_feature_table() -> pd.DataFrame:
    """The Step 5 feature table on development data (the holdout is never read)."""
    panel = data.load_development_panel(features.PANEL_COLUMNS)
    holiday_calendar = pd.read_parquet(data.PROCESSED_DIR / "holiday_calendar.parquet")
    carnival = data.carnival_dates(data.load_holidays())
    table = features.build_features(panel, holiday_calendar, carnival, start=gbm.TRAIN_START)
    del panel, holiday_calendar
    gc.collect()
    return table


def run_quantile_fold(table: pd.DataFrame, fold: pd.Series, q: float, config: str) -> pd.DataFrame:
    """Fit (or load) the q quantile model of one fold and forecast its window.

    gbm.run_fold is reused unchanged: its back-transformed prediction is the
    sales quantile, because a quantile survives any increasing transform.
    """
    out, *_ = gbm.run_fold(table, fold, quantile_config_name(q, config), quantile_params(q, config))
    return out.rename(columns={"forecast_median": f"q{round(q * 100):02d}"}).drop(columns=["family_ratio", "model"])


def run_quantile_folds(table: pd.DataFrame, folds: pd.DataFrame, config: str) -> pd.DataFrame:
    """Lower and upper quantile forecasts on every fold, one row per window row."""
    parts = []
    for _, fold in folds.iterrows():
        lower = run_quantile_fold(table, fold, LOWER_Q, config)
        upper = run_quantile_fold(table, fold, UPPER_Q, config)
        keys = ["date", "store_nbr", "family", "fold", "actual"]
        parts.append(lower.merge(upper, on=keys, validate="one_to_one"))
        gc.collect()
    out = pd.concat(parts, ignore_index=True)
    out["family"] = out["family"].astype(str)
    return out


def order_bounds(lower: np.ndarray, upper: np.ndarray) -> tuple[np.ndarray, np.ndarray, int]:
    """Sort each row's two bounds. Separate quantile models can cross; returns
    the sorted bounds and how many rows were crossed."""
    lower, upper = np.asarray(lower, dtype="float64"), np.asarray(upper, dtype="float64")
    crossed = int((lower > upper).sum())
    return np.minimum(lower, upper), np.maximum(lower, upper), crossed


# ------------------------------------------------------ family groups


def family_groups(panel: pd.DataFrame, until: pd.Timestamp, days: int = GROUP_DAYS) -> pd.DataFrame:
    """Each family's zero-day share and sales share over the days up to
    `until`, and its group: sparse, large or regular.

    Only open, recorded days count, so closures and recording gaps do not
    look like zero demand. No data after `until` is read. A family with no
    observed day in the window (it started selling later) is sparse: it is
    new and small, and has no history to calibrate on.
    """
    rows = panel[panel["date"].between(until - pd.Timedelta(days=days - 1), until)]
    y = backtest.model_history(rows)
    observed = rows.assign(y=y).dropna(subset=["y"])
    out = observed.groupby("family", observed=True)["y"].agg(
        zero_share=lambda v: float((v == 0).mean()), sales="sum"
    )
    out["sales_share"] = out["sales"] / out["sales"].sum()
    out = out.reindex(panel["family"].astype("category").cat.categories)  # families with no window rows too
    out["family_group"] = np.select(
        [out["zero_share"].isna() | (out["zero_share"] >= SPARSE_ZERO_SHARE), out["sales_share"] >= LARGE_SALES_SHARE],
        ["sparse", "large"],
        default="regular",
    )
    out.index = out.index.astype(str)
    return out.drop(columns="sales").sort_values("sales_share", ascending=False, na_position="last")


def add_cells(table: pd.DataFrame, folds: pd.DataFrame, groups: pd.DataFrame) -> pd.DataFrame:
    """Add the calibration cell of every row: horizon day and family group."""
    group = table["family"].astype(str).map(groups["family_group"])
    assert group.notna().all(), "a family has no group"
    return table.assign(horizon_day=backtest.horizon_day(table, folds), family_group=group.astype(str))


# ------------------------------------------- calibration on log1p scale


def conformal_quantile(values: np.ndarray, q: float) -> float:
    """Empirical q quantile with the finite-sample (n + 1) correction of
    conformal prediction: the level moves outward, towards the tail."""
    values = np.sort(np.asarray(values, dtype="float64"))
    n = len(values)
    if q >= 0.5:
        rank = min(int(np.ceil((n + 1) * q)), n)
    else:
        rank = max(int(np.floor((n + 1) * q)), 1)
    return float(values[rank - 1])


def log_residual(actual, bound) -> np.ndarray:
    """How far the actual lies above a bound (or point forecast) on the log1p scale."""
    return np.log1p(np.asarray(actual, dtype="float64")) - np.log1p(np.asarray(bound, dtype="float64"))


def fit_shifts(
    table: pd.DataFrame,
    folds: pd.DataFrame,
    bound: str,
    q: float,
    keys: list[str],
    min_rows: int = MIN_CELL_ROWS,
) -> pd.DataFrame:
    """Log1p shift per cell that puts a share q of actuals below `bound`.

    Fitted on calibration folds only: evaluation rows are dropped before
    anything is computed. With two or more keys, a cell with fewer than
    min_rows rows takes the shift pooled over the first key (for horizon
    day x family group: its family group over all horizon days).
    """
    calibration = folds.loc[folds["role"] == "calibration", "fold"]
    rows = table[table["fold"].isin(calibration) & table["actual"].notna()]
    rows = rows.assign(residual=log_residual(rows["actual"], rows[bound]))
    by_cell = rows.groupby(keys, observed=True)["residual"]
    out = pd.DataFrame({"shift": by_cell.apply(lambda r: conformal_quantile(r, q)), "rows": by_cell.size()})
    if len(keys) > 1:
        pooled = rows.groupby(keys[1:], observed=True)["residual"].apply(lambda r: conformal_quantile(r, q))
        small = out["rows"] < min_rows
        fallback = out.index.droplevel(0).map(pooled)
        out["pooled"] = small
        out.loc[small, "shift"] = np.asarray(fallback)[small.to_numpy()]
    return out.reset_index()


def apply_shift(table: pd.DataFrame, shifts: pd.DataFrame, bound: str, keys: list[str]) -> np.ndarray:
    """The bound moved by its cell's log1p shift, back on the sales scale, clipped at zero."""
    shift = table[keys].merge(shifts[[*keys, "shift"]], on=keys, how="left", validate="many_to_one")["shift"]
    assert shift.notna().all(), "a row has no calibration cell"
    moved = np.expm1(np.log1p(table[bound].to_numpy(dtype="float64")) + shift.to_numpy())
    return np.clip(moved, 0.0, None)


def calibrated_interval(
    table: pd.DataFrame,
    folds: pd.DataFrame,
    lower: str,
    upper: str,
    keys: list[str],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Move both bounds so that, on the calibration folds, a share LOWER_Q of
    actuals falls below the lower bound and UPPER_Q below the upper bound.

    With lower = upper = the point forecast, this is the residual-based
    interval; with model bounds it is conformalized quantile regression,
    done tail by tail. Returns the table with lower_80 and upper_80 set and
    the shifts used.
    """
    lower_shift = fit_shifts(table, folds, lower, LOWER_Q, keys).assign(bound="lower")
    upper_shift = fit_shifts(table, folds, upper, UPPER_Q, keys).assign(bound="upper")
    lo = apply_shift(table, lower_shift, lower, keys)
    hi = apply_shift(table, upper_shift, upper, keys)
    lo, hi, _ = order_bounds(lo, hi)
    out = table.assign(lower_80=lo.astype("float32"), upper_80=hi.astype("float32"))
    return out, pd.concat([lower_shift, upper_shift], ignore_index=True)


def residual_quantile(table: pd.DataFrame, folds: pd.DataFrame, q: float, keys: list[str] = CELL_KEYS) -> np.ndarray:
    """Any quantile of the residual method: the point forecast moved by the
    calibration-fold q quantile of its cell's log residuals."""
    shifts = fit_shifts(table, folds, "forecast", q, keys)
    return apply_shift(table, shifts, "forecast", keys)


# --------------------------------------------------------- evaluation


def interval_scores(table: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    """metrics.interval_summary per group of keys (rows with a known actual)."""
    scored = table[table["actual"].notna()]
    out = scored.groupby(keys, observed=True).apply(
        lambda g: pd.Series(metrics.interval_summary(g["actual"], g["lower_80"], g["upper_80"], LOWER_Q, UPPER_Q)),
        include_groups=False,
    )
    return out.astype({"rows": int}).reset_index()


def passes_choice_rule(by_fold: pd.DataFrame, pooled_margin: float = 0.05, fold_margin: float = 0.10) -> bool:
    """The interval choice rule: pooled evaluation coverage within
    pooled_margin of the level and every fold within fold_margin.

    by_fold: one row per evaluation fold with coverage and rows."""
    pooled = np.average(by_fold["coverage"], weights=by_fold["rows"])
    return bool(abs(pooled - INTERVAL_LEVEL) <= pooled_margin and (by_fold["coverage"] - INTERVAL_LEVEL).abs().max() <= fold_margin)


# ------------------------------------------------- bias diagnostic


def recent_growth(wide: pd.DataFrame, folds: pd.DataFrame, recent_days: int = 28, level_days: int = 364) -> pd.DataFrame:
    """Per fold and series: the mean of the last recent_days up to the cutoff
    over the mean of the last level_days up to the cutoff.

    Above 1, the series sells more now than over its past year, which a
    forecast anchored on the yearly level would miss. Only data up to each
    cutoff is read.
    """
    out = []
    for _, fold in folds.iterrows():
        history = wide.loc[: fold["cutoff"]]
        recent = history.tail(recent_days).mean()
        level = history.tail(level_days).mean()
        growth = (recent / level).where(level > 0).rename("growth").reset_index()
        out.append(growth.assign(fold=int(fold["fold"])))
    out = pd.concat(out, ignore_index=True)
    out["family"] = out["family"].astype(str)
    return out


def year_on_year_growth(wide: pd.DataFrame, folds: pd.DataFrame) -> pd.DataFrame:
    """Per fold: total sales in the window over the same weekdays 364 days
    earlier, on series and days observed in both."""
    out = []
    for _, fold in folds.iterrows():
        days = pd.date_range(fold["window_start"], fold["window_end"])
        now = wide.loc[days].to_numpy()
        before = wide.loc[days - pd.Timedelta(days=364)].to_numpy()
        both = ~np.isnan(now) & ~np.isnan(before)
        out.append({"fold": int(fold["fold"]), "role": fold["role"], "yoy_growth": now[both].sum() / before[both].sum() - 1})
    return pd.DataFrame(out)


# ------------------------------------------------------------ figures


def plot_coverage_by_horizon(coverage: pd.DataFrame, methods: list[str], title: str, subtitle: str):
    """Coverage by horizon day, one line per method, with the 80% target."""
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    from src.exploration import BASELINE, INK, SERIES_COLORS, _style

    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.axhline(INTERVAL_LEVEL, color=BASELINE, linewidth=1.5, linestyle="--")  # the 80% target, named in the subtitle
    for color, method in zip(SERIES_COLORS, methods):
        values = coverage[method]
        ax.plot(values.index, values.to_numpy(), color=color, linewidth=2, marker="o", markersize=4, label=method)
        ax.annotate(method, (values.index[-1], values.iloc[-1]), xytext=(6, 0), textcoords="offset points",
                    va="center", fontsize=9, color=INK)
    ax.yaxis.set_major_formatter(PercentFormatter(1.0))
    ax.set_xlabel("horizon day (days after the cutoff)")
    ax.set_ylabel("share of actuals inside the 80% interval")
    ax.set_xticks(range(1, data.HORIZON_DAYS + 1))
    ax.set_xlim(0.5, data.HORIZON_DAYS + 6)
    ax.legend(frameon=False, fontsize=9, loc="lower left")
    _style(ax, title, subtitle)
    fig.tight_layout()
    return fig


def plot_interval_example(history: pd.Series, window: pd.DataFrame, title: str, subtitle: str):
    """Recent history, the forecast and its shaded 80% interval, and the actuals."""
    import matplotlib.pyplot as plt

    from src.exploration import INK_SECONDARY, SERIES_COLORS, _style

    fig, ax = plt.subplots(figsize=(9, 4.2))
    ax.plot(history.index, history.to_numpy(), color=INK_SECONDARY, linewidth=1.5, label="sales before the cutoff")
    ax.fill_between(window["date"], window["lower_80"], window["upper_80"], color=SERIES_COLORS[0], alpha=0.2,
                    linewidth=0, label="80% interval")
    ax.plot(window["date"], window["forecast"], color=SERIES_COLORS[0], linewidth=2, label="forecast")
    ax.plot(window["date"], window["actual"], color=SERIES_COLORS[1], linewidth=0, marker="o", markersize=5,
            label="actual sales")
    top = max(history.max(), window["upper_80"].max(), window["actual"].max())
    ax.set_ylim(0, top * 1.18)  # headroom so the legend never covers the data
    ax.set_ylabel("sales")
    ax.legend(frameon=False, fontsize=9, loc="upper left", ncols=4)
    _style(ax, title, subtitle)
    fig.autofmt_xdate()
    fig.tight_layout()
    return fig


def plot_bias_by_growth(table: pd.DataFrame, title: str, subtitle: str):
    """Bias per growth decile, calibration against evaluation folds."""
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    from src.exploration import BASELINE, INK, SERIES_COLORS, _style

    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.axhline(0, color=BASELINE, linewidth=1)
    for color, role in zip(SERIES_COLORS, ["calibration", "evaluation"]):
        rows = table[table["role"] == role]
        ax.plot(rows["growth_mid"], rows["bias"], color=color, linewidth=2, marker="o", markersize=5, label=f"{role} folds")
        last = rows.iloc[-1]
        ax.annotate(f"{role} folds", (last["growth_mid"], last["bias"]), xytext=(6, 0), textcoords="offset points",
                    va="center", fontsize=9, color=INK)
    ax.yaxis.set_major_formatter(PercentFormatter(1.0))
    ax.set_xlabel("growth: last 28 days over last 364 days, up to the cutoff (decile median)")
    ax.set_ylabel("bias (forecast over actual, minus 1)")
    ax.legend(frameon=False, fontsize=9, loc="lower left")
    _style(ax, title, subtitle)
    fig.tight_layout()
    return fig


def main() -> None:
    parser = argparse.ArgumentParser(description="Fit and cache the LightGBM quantile models of one fold.")
    parser.add_argument("--fold", type=int, required=True)
    parser.add_argument("--alpha", type=float, choices=[LOWER_Q, UPPER_Q], help="one quantile only (default: both)")
    args = parser.parse_args()
    folds = backtest.load_folds()
    fold = folds.set_index("fold").loc[args.fold].copy()
    fold["fold"] = args.fold
    config = chosen_config()
    start = time.time()
    table = load_feature_table()
    print(f"feature table built in {(time.time() - start) / 60:.1f} min", flush=True)
    for q in [args.alpha] if args.alpha is not None else [LOWER_Q, UPPER_Q]:
        start = time.time()
        out = run_quantile_fold(table, fold, q, config)
        print(f"fold {args.fold}, quantile {q}: {len(out):,} forecast rows in {(time.time() - start) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
