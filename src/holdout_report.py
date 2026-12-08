"""Presentation of the holdout results: backtest spread, figures and diagnostics.

Kept apart from src/forecast.py on purpose: forecast.py is frozen and hashed,
while this module only reads results that are already saved, so a change
here can never alter a forecast or a holdout number.
"""

import pandas as pd

from src import backtest, data, intervals

REPORTS_DIR = data.PROJECT_ROOT / "reports"
METRICS = ["wape", "mase", "bias", "rmsle"]


# ------------------------------------------------- backtest fold spread


def fold_spread(values: pd.DataFrame, by: list[str], columns: list[str]) -> pd.DataFrame:
    """Mean, lowest and highest value over the evaluation folds."""
    out = values.groupby(by)[columns].agg(["mean", "min", "max"])
    out.columns = [f"{column}_{stat}" for column, stat in out.columns]
    return out


def metric_comparison(holdout: pd.DataFrame, models: list[str], reports_dir=REPORTS_DIR) -> pd.DataFrame:
    """Holdout WAPE, MASE, bias and RMSLE next to the evaluation-fold mean and range."""
    folds = pd.read_csv(reports_dir / "metrics_by_fold.csv")
    folds = folds[(folds["series_set"] == "all") & (folds["role"] == "evaluation") & folds["model"].isin(models)]
    spread = fold_spread(folds, ["model"], METRICS)
    rows = []
    for model in models:
        for metric in METRICS:
            rows.append({
                "model": model, "metric": metric,
                "holdout": float(holdout.set_index("model").loc[model, metric]),
                "folds_mean": spread.loc[model, f"{metric}_mean"],
                "folds_min": spread.loc[model, f"{metric}_min"],
                "folds_max": spread.loc[model, f"{metric}_max"],
            })
    return pd.DataFrame(rows)


def interval_comparison(holdout: pd.DataFrame, method: str, reports_dir=REPORTS_DIR) -> pd.DataFrame:
    """Holdout coverage, misses and width next to the evaluation folds of the same method."""
    columns = ["coverage", "below_lower", "above_upper", "relative_width"]
    saved = pd.read_csv(reports_dir / "interval_coverage.csv", dtype={"fold": str})
    saved = saved[(saved["method"] == method) & (saved["role"] == "evaluation") & (saved["series_set"] == "all")
                  & (saved["fold"] != "all")]
    spread = fold_spread(saved.assign(method=method), ["method"], columns).iloc[0]
    total = holdout[holdout["breakdown"] == "all"].iloc[0]
    return pd.DataFrame([
        {"measure": c, "holdout": float(total[c]), "folds_mean": spread[f"{c}_mean"], "folds_min": spread[f"{c}_min"],
         "folds_max": spread[f"{c}_max"]}
        for c in columns
    ])


def policy_comparison(holdout: pd.DataFrame, reports_dir=REPORTS_DIR) -> pd.DataFrame:
    """Holdout cost, fill and waste of each policy next to the evaluation folds."""
    columns = ["cost_per_sales", "fill_rate", "waste_rate"]
    saved = pd.read_csv(reports_dir / "policy_comparison.csv")
    spread = fold_spread(saved[saved["breakdown"] == "fold"], ["policy"], columns)
    total = holdout[holdout["breakdown"] == "total"].set_index("policy")[columns]
    return total.join(spread).reset_index()


def backtest_best_iterations(config_names: dict[str, str], folds=range(1, 9), model_dir=None) -> pd.DataFrame:
    """Tree count of each fold's cached model, per model kind (one file per fold and kind)."""
    import lightgbm as lgb

    from src import gbm

    model_dir = gbm.MODEL_DIR if model_dir is None else model_dir
    rows = []
    for kind, name in config_names.items():
        for fold in folds:
            files = sorted(model_dir.glob(f"fold{fold}_{name}_*.txt"))
            assert len(files) == 1, f"expected one cached {kind} model for fold {fold}, found {len(files)}"
            rows.append({"kind": kind, "fold": fold,
                         "best_iteration": lgb.Booster(model_file=str(files[0])).current_iteration()})
    return pd.DataFrame(rows)


# ------------------------------------------------------------ diagnostics


def bias_by_growth(scored: pd.DataFrame, wide: pd.DataFrame, fold: pd.Series, bands: int = 10) -> pd.DataFrame:
    """LightGBM and seasonal moving average bias per growth decile of the series.

    Growth is the Step 6 measure (last 28 days over last 364 days, up to the
    cutoff), so it uses no holdout value. Diagnostic only.
    """
    growth = intervals.recent_growth(wide, pd.DataFrame([fold]).astype({"fold": int}))
    rows = scored[scored["actual"].notna()].merge(
        growth.astype({"store_nbr": "int16"}), on=["fold", *backtest.SERIES_KEY], how="left"
    )
    rows = rows.dropna(subset=["growth"])
    rows["band"] = pd.qcut(rows["growth"], bands, labels=False, duplicates="drop") + 1
    out = rows.groupby("band").apply(
        lambda g: pd.Series({
            "growth_mid": g["growth"].median(),
            "bias_lightgbm": (g["forecast"] - g["actual"]).sum() / g["actual"].sum(),
            "bias_seasonal_ma": (g["seasonal_ma"] - g["actual"]).sum() / g["actual"].sum(),
            "sales_share": g["actual"].sum(),
        }),
        include_groups=False,
    )
    out["sales_share"] /= out["sales_share"].sum()
    return out.reset_index()


def year_on_year(scored: pd.DataFrame, wide: pd.DataFrame) -> float:
    """Total holdout sales over the same weekdays 364 days earlier, on series
    and days observed in both, minus 1. Diagnostic only."""
    rows = scored[scored["actual"].notna()]
    before = pd.DataFrame({"date": rows["date"] - pd.Timedelta(days=364), "store_nbr": rows["store_nbr"],
                           "family": rows["family"], "actual": rows["actual"]})
    history = wide.copy()
    history.columns = pd.MultiIndex.from_arrays(
        [history.columns.get_level_values(0).astype("int16"), history.columns.get_level_values(1).astype(str)],
        names=backtest.SERIES_KEY,
    )
    long = history.rename_axis(index="date").stack(backtest.SERIES_KEY, future_stack=True).rename("before").reset_index()
    both = before.merge(long, on=["date", *backtest.SERIES_KEY], how="inner").dropna(subset=["before"])
    return float(both["actual"].sum() / both["before"].sum() - 1)


# ----------------------------------------------------------------- figures


def plot_holdout_total(history: pd.Series, scored: pd.DataFrame, title: str, subtitle: str):
    """Total daily sales before the cutoff, then the holdout actuals against
    the LightGBM forecast and the seasonal moving average."""
    import matplotlib.pyplot as plt

    from src.exploration import INK_SECONDARY, SERIES_COLORS, _style

    daily = scored[scored["actual"].notna()].groupby("date")[["actual", "forecast", "seasonal_ma"]].sum()
    fig, ax = plt.subplots(figsize=(9, 4.2))
    ax.plot(history.index, history.to_numpy() / 1e3, color=INK_SECONDARY, linewidth=1.5, label="sales before the cutoff")
    ax.plot(daily.index, daily["forecast"] / 1e3, color=SERIES_COLORS[0], linewidth=2, label="LightGBM forecast")
    ax.plot(daily.index, daily["seasonal_ma"] / 1e3, color=SERIES_COLORS[2], linewidth=1.5, linestyle="--",
            label="seasonal moving average")
    ax.plot(daily.index, daily["actual"] / 1e3, color=SERIES_COLORS[1], linewidth=0, marker="o", markersize=5,
            label="actual sales")
    top = max(history.max(), daily.max().max()) / 1e3
    ax.set_ylim(0, top * 1.2)  # headroom so the legend never covers the data
    ax.set_ylabel("total sales, thousands")
    ax.legend(frameon=False, fontsize=9, loc="upper left", ncols=4)
    _style(ax, title, subtitle)
    fig.autofmt_xdate()
    fig.tight_layout()
    return fig


def top_series(scored: pd.DataFrame, family: str) -> int:
    """The store that sells the most of a family in the forecast window (by forecast, not actual)."""
    rows = scored[scored["family"] == family]
    return int(rows.groupby("store_nbr")["forecast"].sum().idxmax())


def interval_example(scored: pd.DataFrame, wide: pd.DataFrame, store: int, family: str, days: int = 60):
    """History and window rows of one series, in the shape intervals.plot_interval_example takes."""
    column = [c for c in wide.columns if int(c[0]) == store and str(c[1]) == family]
    history = wide[column[0]].dropna().tail(days)
    window = scored[(scored["store_nbr"] == store) & (scored["family"] == family)].sort_values("date")
    return history, window


def total_history(wide: pd.DataFrame, days: int = 60) -> pd.Series:
    """Total daily sales over the last days before the cutoff (closed days skipped)."""
    return wide.tail(days).sum(axis=1, min_count=1)
