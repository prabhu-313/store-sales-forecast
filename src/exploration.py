"""Tables and figures for exploring the development data.

Every function takes the development panel (src.data.load_development_panel),
so holdout rows are never part of an exploration result. Sales patterns use
sales_model, the same corrected column every model will be trained on, and
leave out closed days, where zero sales say nothing about demand, and
unrecorded family-months, where the zeros are missing records.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FuncFormatter, PercentFormatter
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from statsmodels.tsa.seasonal import STL
from statsmodels.tsa.stattools import adfuller

SEED = 42
PROFILE_DAYS = 365  # window that describes each series' recent behaviour
DIAGNOSTIC_DAYS = 730  # window for STL, ACF and ADF on the example series
INTERMITTENT_ZERO_SHARE = 0.10  # at or above this share of zero days a series counts as intermittent
STAT_SERIES_PER_QUARTILE = 6  # 4 volume quartiles x 6 = 24 series for the statistical models
WEEKDAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
SERIES_KEY = ["store_nbr", "family"]

# Reference chart palette: categorical slots in fixed order, plus chart ink.
SERIES_COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600"]
INK = "#191919"
INK_SECONDARY = "#666666"
GRIDLINE = "#e7e7e7"
BASELINE = "#c2c2c2"
SHADE = "#efefef"


def open_rows(panel: pd.DataFrame) -> pd.DataFrame:
    """Rows whose sales say something about demand: store open and family recorded."""
    return panel[~panel["is_closed"] & ~panel["is_unrecorded"]]


def always_recorded(panel: pd.DataFrame) -> pd.DataFrame:
    """Rows of the families recorded in full in every month.

    Totals over these families keep the same make-up over time, so their
    changes from month to month or year to year are changes in sales, not in
    what was recorded.
    """
    gap_families = panel.loc[panel["is_unrecorded"], "family"].unique()
    return panel[~panel["family"].isin(gap_families)]


def incomplete_months(panel: pd.DataFrame) -> list[pd.Period]:
    """Calendar months in which at least one family was not recorded in full."""
    return sorted(panel.loc[panel["is_unrecorded"], "date"].dt.to_period("M").unique())


def _relative_to_month_weekday(values: pd.Series, dates: pd.Series, groups: list | None = None) -> pd.Series:
    """Each value divided by the mean of its year-month and weekday (per group).

    Comparing a day with the same weekday in the same month removes the trend,
    the season and the weekly cycle, so what is left is the effect of that day.
    """
    keys = [dates.dt.to_period("M"), dates.dt.dayofweek] + (groups or [])
    return values / values.groupby(keys, observed=True).transform("mean")


# ------------------------------------------------------------------ trend


def daily_total(panel: pd.DataFrame) -> pd.DataFrame:
    """Total sales per open date with a trailing 28-day moving average.

    Dates when every store was closed (25 December) are left out rather than
    shown as zero.
    """
    totals = open_rows(panel).groupby("date")["sales_model"].sum()
    totals = totals.reindex(pd.date_range(totals.index.min(), totals.index.max(), freq="D"))
    out = totals.rename("total").rename_axis("date").to_frame()
    out["ma28"] = out["total"].rolling(28, min_periods=20).mean()
    return out


def yearly_growth(totals: pd.DataFrame) -> pd.DataFrame:
    """Mean daily total per calendar year and its change on the year before."""
    by_year = totals["total"].groupby(totals.index.year).mean().rename("mean_daily_total")
    out = by_year.to_frame()
    out["change_on_previous_year"] = by_year.pct_change()
    return out


def month_index(totals: pd.DataFrame) -> pd.DataFrame:
    """Mean daily total per month divided by that year's mean (year x month)."""
    t = totals["total"].dropna()
    table = t.groupby([t.index.year, t.index.month]).mean().unstack()
    return table.div(table.mean(axis=1), axis=0).round(3)


# ------------------------------------------------------------ weekly cycle


def weekday_index(panel: pd.DataFrame) -> pd.DataFrame:
    """Mean sales per family and weekday divided by the family's mean (family x weekday)."""
    rows = open_rows(panel)
    means = rows.groupby([rows["family"], rows["date"].dt.dayofweek], observed=True)["sales_model"].mean()
    table = means.unstack()
    table.columns = WEEKDAYS
    return table.div(table.mean(axis=1), axis=0)


# -------------------------------------------------- December and paydays


def december_profile(totals: pd.DataFrame) -> pd.DataFrame:
    """Daily totals in December, divided by the mean daily total of that November."""
    t = totals["total"]
    years = sorted({d.year for d in t.index if d.month == 12})
    columns = {}
    for year in years:
        november = t[(t.index.year == year) & (t.index.month == 11)].mean()
        december = t[(t.index.year == year) & (t.index.month == 12)]
        columns[year] = pd.Series(december.to_numpy() / november, index=december.index.day)
    return pd.DataFrame(columns).rename_axis("day of December")


def day_of_month_effect(totals: pd.DataFrame) -> pd.DataFrame:
    """Mean of each day's total relative to its month and weekday, by day of month."""
    t = totals["total"].dropna()
    dates = pd.Series(t.index, index=t.index)
    ratio = _relative_to_month_weekday(t, dates)
    out = ratio.groupby(t.index.day).agg(["mean", "size"])
    out.columns = ["relative_sales", "days"]
    return out.rename_axis("day of month")


def payday_effect(totals: pd.DataFrame) -> pd.DataFrame:
    """Relative daily total on paydays, the days right after, and other days."""
    t = totals["total"].dropna()
    dates = pd.Series(t.index, index=t.index)
    ratio = _relative_to_month_weekday(t, dates)
    is_15 = dates.dt.day == 15
    is_end = dates.dt.is_month_end
    after = (dates.dt.day.isin([1, 2, 16, 17]))
    label = np.select([is_15, is_end, after], ["payday 15th", "payday month end", "1 to 2 days after a payday"], "other days")
    out = ratio.groupby(label).agg(["mean", "median", "size"])
    out.columns = ["mean_relative_sales", "median_relative_sales", "days"]
    return out


# ---------------------------------------------- holidays and the earthquake


HOLIDAY_ORDER = [
    ("is_earthquake_period", "earthquake period"),
    ("hol_national", "national holiday"),
    ("hol_regional", "regional holiday"),
    ("hol_local", "local holiday"),
    ("hol_additional", "additional day (around Christmas and others)"),
    ("hol_work_day", "make-up work day"),
    ("hol_event", "event"),
]


def holiday_effect(panel: pd.DataFrame) -> pd.DataFrame:
    """Store-day sales relative to the same store, month and weekday, by day kind.

    A store-day with several flags takes the first in HOLIDAY_ORDER.
    """
    rows = open_rows(panel)
    flag_columns = [column for column, _ in HOLIDAY_ORDER]
    store_day = rows.groupby(["store_nbr", "date"], observed=True).agg(
        sales=("sales_model", "sum"), **{c: (c, "max") for c in flag_columns}
    ).reset_index()
    store_day["relative"] = _relative_to_month_weekday(
        store_day["sales"], store_day["date"], [store_day["store_nbr"]]
    )
    conditions = [store_day[c] for c in flag_columns]
    store_day["kind"] = np.select(conditions, [name for _, name in HOLIDAY_ORDER], "ordinary day")
    out = store_day.groupby("kind")["relative"].agg(["mean", "median", "size"])
    out.columns = ["mean_relative_sales", "median_relative_sales", "store_days"]
    return out.sort_values("store_days", ascending=False)


def earthquake_family_change(panel: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    """Mean daily family sales in the earthquake period against the 28 days before it."""
    rows = open_rows(panel)
    before = rows[rows["date"].between(start - pd.Timedelta(days=28), start - pd.Timedelta(days=1))]
    during = rows[rows["date"].between(start, end)]

    def mean_daily(df: pd.DataFrame) -> pd.Series:
        return df.groupby("family", observed=True)["sales_model"].sum() / df["date"].nunique()

    out = pd.DataFrame({"before": mean_daily(before), "during": mean_daily(during)})
    out["change"] = out["during"] / out["before"] - 1
    return out.sort_values("change", ascending=False)


# --------------------------------------------------------------- promotions


def promotion_start(panel: pd.DataFrame) -> pd.Timestamp:
    """First date on which any promotion is recorded."""
    return panel.loc[panel["onpromotion"] > 0, "date"].min()


def promotion_lift_by_family(panel: pd.DataFrame) -> pd.DataFrame:
    """Within each series, relative sales on promotion days over relative sales on other days.

    Sales are first divided by the series' mean in the same month, which
    removes store size and the growth trend (promotions became more common as
    sales grew). Only dates from the first recorded promotion are used, and
    only series with both kinds of day.
    """
    rows = open_rows(panel)
    rows = rows[rows["date"] >= promotion_start(panel)]
    month = rows["date"].dt.to_period("M")
    month_mean = rows.groupby([rows["store_nbr"], rows["family"], month], observed=True)["sales_model"].transform("mean")
    relative = (rows["sales_model"] / month_mean).rename("relative")
    on_promo = (rows["onpromotion"] > 0).rename("promo")
    means = relative.groupby([rows["store_nbr"], rows["family"], on_promo], observed=True).mean().unstack()
    means = means.dropna()
    means = means[means[False] > 0]
    lift = (means[True] / means[False]).rename("lift").reset_index()
    promo_share = on_promo.groupby(rows["family"], observed=True).mean().rename("share_of_days_on_promotion")
    out = lift.groupby("family", observed=True)["lift"].agg(median_lift="median", series="size")
    return out.join(promo_share).sort_values("median_lift", ascending=False)


PROMOTION_BINS = [-0.5, 0.5, 5.5, 10.5, 20.5, 40.5, 80.5, np.inf]
PROMOTION_LABELS = ["0", "1-5", "6-10", "11-20", "21-40", "41-80", "81+"]


def promotion_response(panel: pd.DataFrame, family: str) -> pd.DataFrame:
    """Sales relative to the series' mean in the same month, by number of items on promotion.

    Dividing by the same store's monthly mean puts small and large stores on
    one scale and removes the growth trend, which would otherwise line up with
    promotions becoming more common over the years.
    """
    rows = open_rows(panel)
    rows = rows[(rows["date"] >= promotion_start(panel)) & (rows["family"] == family)]
    month = rows["date"].dt.to_period("M")
    series_mean = rows.groupby([rows["store_nbr"], month])["sales_model"].transform("mean")
    relative = rows["sales_model"] / series_mean
    bins = pd.cut(rows["onpromotion"], PROMOTION_BINS, labels=PROMOTION_LABELS)
    out = relative.groupby(bins, observed=False).agg(["mean", "median", "size"])
    out.columns = ["mean_relative_sales", "median_relative_sales", "store_days"]
    return out.rename_axis("items on promotion")


# ------------------------------------------------- zeros and concentration


def zero_share_by_family(panel: pd.DataFrame) -> pd.Series:
    rows = open_rows(panel)
    return (rows["sales_model"] == 0).groupby(rows["family"], observed=True).mean().sort_values().rename("zero_share")


def sales_share(panel: pd.DataFrame, by: str) -> pd.DataFrame:
    """Share of development sales by family or store, largest first, with the running total."""
    totals = panel.groupby(by, observed=True)["sales_model"].sum().sort_values(ascending=False)
    out = (totals / totals.sum()).rename("share").to_frame()
    out["cumulative_share"] = out["share"].cumsum()
    return out


# ------------------------------------------------------------- series level


def series_profile(panel: pd.DataFrame, status: pd.DataFrame, days: int = PROFILE_DAYS) -> pd.DataFrame:
    """Volume, zero share and weekly strength of every series over its last `days` days.

    weekly_strength is the share of a series' daily variance explained by its
    weekday means: near 1 for a clean weekly cycle, near 0 for none.
    """
    end = panel["date"].max()
    rows = open_rows(panel[panel["date"] > end - pd.Timedelta(days=days)])
    rows = rows.assign(weekday=rows["date"].dt.dayofweek)
    grouped = rows.groupby(SERIES_KEY, observed=True)["sales_model"]
    profile = grouped.agg(volume="sum", mean="mean", variance="var", days="size")
    profile["zero_share"] = (rows["sales_model"] == 0).groupby([rows["store_nbr"], rows["family"]], observed=True).mean()
    weekday_mean = rows.groupby(SERIES_KEY + ["weekday"], observed=True)["sales_model"].transform("mean")
    between = weekday_mean.groupby([rows["store_nbr"], rows["family"]], observed=True).var()
    profile["weekly_strength"] = (between / profile["variance"]).fillna(0)
    profile = profile.reset_index()
    status = status.assign(family=status["family"].astype(str))
    profile["family"] = profile["family"].astype(str)
    return profile.merge(status[SERIES_KEY + ["first_sale", "status"]], on=SERIES_KEY, how="left")


def pick_example_series(profile: pd.DataFrame, dev_end: pd.Timestamp) -> pd.DataFrame:
    """Five series that span the behaviours seen in the data, picked by fixed rules.

    Only series eligible for the statistical models are considered, so every
    example has the full two years of history the diagnostics use.
    """
    active = eligible_series(profile, dev_end)
    regular = active[active["zero_share"] < INTERMITTENT_ZERO_SHARE]
    top_decile = active[active["volume"] >= active["volume"].quantile(0.9)]
    rules = [
        ("smooth: largest volume", active["volume"].idxmax()),
        ("seasonal: strongest weekly cycle in the top volume decile", top_decile["weekly_strength"].idxmax()),
        ("typical: median volume among regular series", (regular["volume"] - regular["volume"].median()).abs().idxmin()),
        ("intermittent: zero share closest to 50%", (active["zero_share"] - 0.5).abs().idxmin()),
        ("sparse: zero share closest to 85%", (active["zero_share"] - 0.85).abs().idxmin()),
    ]
    picked = profile.loc[[index for _, index in rules]].copy()
    picked.insert(0, "role", [role for role, _ in rules])
    return picked.reset_index(drop=True)


def series_for_diagnostics(panel: pd.DataFrame, store: int, family: str, days: int = DIAGNOSTIC_DAYS) -> pd.Series:
    """Daily sales_model of one series over its last `days` days.

    Closed days are filled by linear interpolation, for decomposition and
    tests only: STL and the ACF need an unbroken daily series.
    """
    rows = panel[(panel["store_nbr"] == store) & (panel["family"] == family)]
    rows = rows[rows["date"] > rows["date"].max() - pd.Timedelta(days=days)]
    y = rows.set_index("date")["sales_model"].where(~rows.set_index("date")["is_closed"])
    return y.interpolate(limit_direction="both").asfreq("D")


def stl_decompose(y: pd.Series):
    return STL(y, period=7, robust=True).fit()


def adf_table(series: dict[str, pd.Series]) -> pd.DataFrame:
    """Augmented Dickey-Fuller on each series and on its first difference."""
    rows = []
    for name, y in series.items():
        for label, values in [("level", y), ("first difference", y.diff().dropna())]:
            statistic, p_value, lags, *_ = adfuller(values, autolag="AIC", result_object=False)
            rows.append((name, label, statistic, p_value, lags))
    out = pd.DataFrame(rows, columns=["series", "transform", "adf_statistic", "p_value", "lags_used"])
    out["unit_root_rejected_at_5pct"] = out["p_value"] < 0.05
    return out


def eligible_series(profile: pd.DataFrame, dev_end: pd.Timestamp) -> pd.DataFrame:
    """Active series with DIAGNOSTIC_DAYS of history, placed in selection cells.

    Cells are volume quartile (among eligible series) x regular or intermittent.
    """
    history_start = dev_end - pd.Timedelta(days=DIAGNOSTIC_DAYS - 1)
    eligible = profile[(profile["status"] == "active") & (profile["first_sale"] <= history_start)].copy()
    eligible["volume_group"] = pd.qcut(eligible["volume"], 4, labels=["Q1 low", "Q2", "Q3", "Q4 high"])
    eligible["zero_group"] = np.where(eligible["zero_share"] >= INTERMITTENT_ZERO_SHARE, "intermittent", "regular")
    return eligible


def select_stat_series(profile: pd.DataFrame, dev_end: pd.Timestamp) -> pd.DataFrame:
    """The series fitted by the statistical models, chosen by a fixed sampling rule.

    STAT_SERIES_PER_QUARTILE series are drawn from each volume quartile of
    eligible_series, split evenly over the zero groups present in that quartile
    (intermittent series exist only at low volume), with the project seed.
    """
    eligible = eligible_series(profile, dev_end).sort_values(SERIES_KEY)
    draws = []
    for _, quartile in eligible.groupby("volume_group", observed=True):
        cells = [cell for _, cell in quartile.groupby("zero_group")]
        per_cell = STAT_SERIES_PER_QUARTILE // len(cells)
        draws += [cell.sample(min(len(cell), per_cell), random_state=SEED) for cell in cells]
    chosen = pd.concat(draws)
    columns = SERIES_KEY + ["volume_group", "zero_group", "volume", "zero_share", "weekly_strength"]
    return chosen[columns].sort_values(["volume_group", "zero_group", "store_nbr"]).reset_index(drop=True)


def cell_sizes(profile: pd.DataFrame, dev_end: pd.Timestamp) -> pd.DataFrame:
    """How many eligible series fall in each selection cell."""
    eligible = eligible_series(profile, dev_end)
    return pd.crosstab(eligible["volume_group"], eligible["zero_group"])


# ------------------------------------------------------------------ figures


def _style(ax: plt.Axes, title: str, subtitle: str | None = None) -> None:
    """Recessive axes and grid so the data carries the figure."""
    ax.set_title(title, loc="left", fontsize=12, color=INK, pad=22 if subtitle else 8)
    if subtitle:
        ax.text(0, 1.02, subtitle, transform=ax.transAxes, fontsize=9, color=INK_SECONDARY)
    for side in ["top", "right", "left"]:
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(BASELINE)
    ax.tick_params(colors=INK_SECONDARY, labelsize=9, length=0)
    ax.grid(axis="y", color=GRIDLINE, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.xaxis.label.set_color(INK_SECONDARY)
    ax.yaxis.label.set_color(INK_SECONDARY)


def _millions(value, _position) -> str:
    return f"{value / 1e6:.1f}M"


def _month_spans(months: list[pd.Period]) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    """Merge consecutive calendar months into (start, end) date spans."""
    spans = []
    for month in months:
        start, end = month.start_time, month.end_time.normalize() + pd.Timedelta(days=1)
        if spans and spans[-1][1] == start:
            spans[-1] = (spans[-1][0], end)
        else:
            spans.append((start, end))
    return spans


def plot_total_sales(totals: pd.DataFrame, shaded_months: list[pd.Period] = ()) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(10, 4.2))
    for i, (start, end) in enumerate(_month_spans(list(shaded_months))):
        ax.axvspan(start, end, color=SHADE, linewidth=0, label="months with incomplete records" if i == 0 else None)
    ax.plot(totals.index, totals["total"], color=SERIES_COLORS[0], alpha=0.35, linewidth=0.8, label="daily total")
    ax.plot(totals.index, totals["ma28"], color=SERIES_COLORS[0], linewidth=2, label="28-day moving average")
    ax.yaxis.set_major_formatter(FuncFormatter(_millions))
    ax.set_ylim(bottom=0)
    ax.legend(frameon=False, fontsize=9, labelcolor=INK_SECONDARY, loc="upper left")
    subtitle = "Development data to July 2017. Shaded: some families not recorded, so lower totals there are missing records"
    _style(ax, "Total daily sales, all stores", subtitle)
    fig.tight_layout()
    return fig


def plot_fold_windows(totals: pd.DataFrame, folds: pd.DataFrame, holdout_start: pd.Timestamp) -> plt.Figure:
    """Backtest windows over the development sales level; the holdout only as a line."""
    fig, ax = plt.subplots(figsize=(10, 3.8))
    ax.plot(totals.index, totals["ma28"], color=INK_SECONDARY, linewidth=1.5)
    colors = {"calibration": SERIES_COLORS[1], "evaluation": SERIES_COLORS[0]}
    for role, color in colors.items():
        for i, fold in enumerate(folds[folds["role"] == role].itertuples()):
            ax.axvspan(fold.window_start, fold.window_end + pd.Timedelta(days=1), color=color, alpha=0.6,
                       linewidth=0, label=f"{role} window" if i == 0 else None)
            ax.text(fold.window_start + pd.Timedelta(days=8), 0.97, str(fold.fold), transform=ax.get_xaxis_transform(),
                    fontsize=8, color=INK, ha="center", va="top")
    ax.axvline(holdout_start, color=INK, linewidth=1, linestyle="--", label="holdout starts")
    ax.yaxis.set_major_formatter(FuncFormatter(_millions))
    ax.set_ylim(bottom=0)
    ax.legend(frameon=False, fontsize=9, labelcolor=INK_SECONDARY, loc="lower left")
    _style(ax, "Backtest folds", "16-day forecast windows; line: 28-day mean of daily sales in families recorded every month")
    fig.tight_layout()
    return fig


def plot_weekly_pattern(index: pd.DataFrame, families: list[str]) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(7, 4))
    for color, family in zip(SERIES_COLORS, families):
        values = index.loc[family]
        ax.plot(WEEKDAYS, values, color=color, linewidth=2, marker="o", markersize=5, label=family)
        ax.annotate(family, (6, values.iloc[-1]), xytext=(8, 0), textcoords="offset points",
                    va="center", fontsize=9, color=INK)
    ax.axhline(1, color=BASELINE, linewidth=0.8)
    ax.set_ylabel("sales / family mean")
    ax.set_xlim(-0.3, 8.2)
    ax.legend(frameon=False, fontsize=9, labelcolor=INK_SECONDARY, loc="upper left")
    _style(ax, "Weekly pattern by family", "Mean sales on each weekday divided by the family's mean, open days")
    fig.tight_layout()
    return fig


def plot_december(profile: pd.DataFrame) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(9, 4))
    for color, year in zip(SERIES_COLORS, profile.columns):
        values = profile[year].dropna()
        ax.plot(values.index, values, color=color, linewidth=2, label=str(year))
        ax.annotate(str(year), (values.index[-1], values.iloc[-1]), xytext=(6, 0),
                    textcoords="offset points", va="center", fontsize=9, color=INK)
    ax.axhline(1, color=BASELINE, linewidth=0.8)
    ax.set_xlabel("day of December")
    ax.set_ylabel("daily total / November mean")
    ax.set_xticks([1, 5, 10, 15, 20, 24, 31])
    ax.legend(frameon=False, fontsize=9, labelcolor=INK_SECONDARY, loc="upper left")
    _style(ax, "December across years", "Sales climb to Christmas Eve; 25 December closed; scaled by each year's November")
    fig.tight_layout()
    return fig


def plot_promotion_response(response: pd.DataFrame, family: str) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(8, 4))
    bars = ax.bar(response.index.astype(str), response["mean_relative_sales"], color=SERIES_COLORS[0], width=0.6)
    for bar, n in zip(bars, response["store_days"]):
        ax.annotate(f"n={n:,}", (bar.get_x() + bar.get_width() / 2, bar.get_height()), xytext=(0, 3),
                    textcoords="offset points", ha="center", fontsize=8, color=INK_SECONDARY)
    ax.axhline(1, color=BASELINE, linewidth=0.8)
    ax.set_xlabel("items on promotion that day")
    ax.set_ylabel("sales / store's mean that month")
    _style(ax, f"Promotions and sales: {family}", "Mean sales relative to the same store's mean in the same month, open days since April 2014")
    fig.tight_layout()
    return fig


def plot_zero_share(shares: pd.Series) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(8, 8))
    ax.barh(shares.index.astype(str), shares.to_numpy(), color=SERIES_COLORS[0], height=0.7)
    for y, value in enumerate(shares.to_numpy()):
        ax.annotate(f"{value:.0%}", (value, y), xytext=(4, 0), textcoords="offset points",
                    va="center", fontsize=8, color=INK_SECONDARY)
    ax.xaxis.set_major_formatter(PercentFormatter(1.0))
    ax.set_xlim(0, min(1.0, shares.max() * 1.15))
    _style(ax, "Share of zero-sales days by family", "Open, recorded days of every series in the panel, development data")
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", color=GRIDLINE, linewidth=0.8)
    fig.tight_layout()
    return fig


def plot_series_with_window(totals: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp, title: str) -> plt.Figure:
    """Daily totals around a dated event, with the event period shaded."""
    window = totals.loc[start - pd.Timedelta(days=45): end + pd.Timedelta(days=45)]
    fig, ax = plt.subplots(figsize=(10, 3.5))
    ax.axvspan(start, end, color=SHADE, label="event period")
    ax.plot(window.index, window["total"], color=SERIES_COLORS[0], linewidth=1.5, label="daily total")
    ax.yaxis.set_major_formatter(FuncFormatter(_millions))
    ax.legend(frameon=False, fontsize=9, labelcolor=INK_SECONDARY, loc="upper left")
    _style(ax, title)
    fig.tight_layout()
    return fig


def plot_acf_pacf(series: dict[str, pd.Series], lags: int = 42) -> plt.Figure:
    fig, axes = plt.subplots(len(series), 2, figsize=(11, 2.4 * len(series)))
    for row, (name, y) in zip(axes, series.items()):
        plot_acf(y, lags=lags, ax=row[0], title=f"ACF: {name}", color=SERIES_COLORS[0])
        plot_pacf(y, lags=lags, ax=row[1], title=f"PACF: {name}", color=SERIES_COLORS[0], method="ywm")
        for ax in row:
            ax.title.set_fontsize(9)
            ax.tick_params(labelsize=8)
    fig.tight_layout()
    return fig


def save_figure(fig: plt.Figure, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor="white")
    return path
