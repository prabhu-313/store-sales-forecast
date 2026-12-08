"""Reorder decision: newsvendor costs, quantile orders and policy comparison.

The newsvendor rule orders the demand quantile q* = c_u / (c_u + c_o), where
c_u is the cost of one unit short (lost margin) and c_o the cost of one unit
left over. The data has no prices, margins or shelf life, so every cost here
is an assumption, stated per unit of sales as a share of the retail price.

Each day's order is judged on its own, with no stock carried to the next day.
"""

import numpy as np
import pandas as pd

from src import intervals, metrics

# Cost type of each family. fresh: perishable. packaged: consumable and not
# sparse by the Step 6 group rule. slow: general merchandise or sparse.
FRESH = ["BREAD/BAKERY", "DAIRY", "DELI", "EGGS", "MEATS", "POULTRY", "PREPARED FOODS", "PRODUCE", "SEAFOOD"]
PACKAGED = ["BEVERAGES", "CLEANING", "FROZEN FOODS", "GROCERY I", "GROCERY II", "HOME CARE", "LIQUOR,WINE,BEER",
            "PERSONAL CARE"]
SLOW = [
    # the 11 families that Step 6 found sparse
    "BABY CARE", "BEAUTY", "BOOKS", "HARDWARE", "HOME APPLIANCES", "LADIESWEAR", "LAWN AND GARDEN", "LINGERIE",
    "MAGAZINES", "PET SUPPLIES", "SCHOOL AND OFFICE SUPPLIES",
    # general merchandise that is not sparse
    "AUTOMOTIVE", "CELEBRATION", "HOME AND KITCHEN I", "HOME AND KITCHEN II", "PLAYERS AND ELECTRONICS",
]
COST_TYPES = {**dict.fromkeys(FRESH, "fresh"), **dict.fromkeys(PACKAGED, "packaged"), **dict.fromkeys(SLOW, "slow")}

# Assumed costs per unit, as a share of the retail price: (c_u, c_o).
COSTS = {
    "fresh": (0.40, 0.60),  # lost margin; an unsold unit spoils, less a little markdown recovery
    "packaged": (0.30, 0.10),  # lost margin; an unsold unit only costs capital, space and handling
    "slow": (0.40, 0.40),  # higher margin; leftovers sit for weeks with markdown and obsolescence risk
}

POLICIES = {
    "A_last_week": "order the same weekday last week",
    "B_mean_forecast": "order the LightGBM mean forecast",
    "C_quantile": "order the q* quantile of the cost type",
}
SENSITIVITY_FACTORS = (0.5, 1.0, 1.5)

# Margins of the Step 6 interval rule, reused for the quantile check.
POOLED_MARGIN = 0.05
FOLD_MARGIN = 0.10


# ------------------------------------------------------------- costs


def critical_ratio(c_u: float, c_o: float) -> float:
    """The newsvendor target quantile q* = c_u / (c_u + c_o)."""
    return c_u / (c_u + c_o)


def cost_table(costs: dict = COSTS) -> pd.DataFrame:
    """One row per cost type: c_u, c_o, q* and the number of families."""
    out = pd.DataFrame(costs, index=["c_u", "c_o"]).T
    out["q_star"] = critical_ratio(out["c_u"], out["c_o"])
    out["families"] = pd.Series(COST_TYPES).value_counts()
    out.index.name = "cost_type"
    return out


def cost_type_of(family: pd.Series) -> pd.Series:
    """Cost type of every row's family; every family must have one."""
    out = family.astype(str).map(COST_TYPES)
    assert out.notna().all(), "a family has no cost type"
    return out


def level_name(q: float) -> str:
    """Column name of a quantile level, e.g. q0.750."""
    return f"q{q:.3f}"


# ---------------------------------------------------- order outcomes


def shortage_and_leftover(actual, order) -> tuple[np.ndarray, np.ndarray]:
    actual = np.asarray(actual, dtype="float64")
    order = np.asarray(order, dtype="float64")
    return np.maximum(actual - order, 0.0), np.maximum(order - actual, 0.0)


def newsvendor_cost(actual, order, c_u, c_o) -> np.ndarray:
    """Cost of each order once demand is known: c_u per unit short, c_o per unit left over."""
    short, left = shortage_and_leftover(actual, order)
    return np.asarray(c_u) * short + np.asarray(c_o) * left


def outcome_summary(actual, order, c_u, c_o) -> dict:
    """Total cost, cost relative to sales, fill rate and waste rate of a set of orders.

    Observed sales stand in for demand. Fill rate is the share of actual
    sales the order could serve; waste rate is the share of ordered units
    left over. c_u and c_o may be scalars or one value per row.
    """
    actual = np.asarray(actual, dtype="float64")
    order = np.asarray(order, dtype="float64")
    short, left = shortage_and_leftover(actual, order)
    cost = newsvendor_cost(actual, order, c_u, c_o)
    return {
        "cost": float(cost.sum()),
        "cost_per_sales": float(cost.sum() / actual.sum()),
        "fill_rate": float(np.minimum(order, actual).sum() / actual.sum()),
        "waste_rate": float(left.sum() / order.sum()) if order.sum() > 0 else float("nan"),
        "actual": float(actual.sum()),
        "ordered": float(order.sum()),
        "rows": int(len(actual)),
    }


def policy_outcomes(orders: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    """outcome_summary per policy and group of keys.

    orders: one row per policy and series-day with actual, order, c_u and c_o.
    Rows without a known actual are left out (closed days are not demand).
    """
    scored = orders[orders["actual"].notna()]
    out = scored.groupby(["policy", *keys], observed=True).apply(
        lambda g: pd.Series(outcome_summary(g["actual"], g["order"], g["c_u"], g["c_o"])),
        include_groups=False,
    )
    return out.astype({"rows": int}).reset_index()


# ----------------------------------------------------- quantile orders


def sort_quantiles(values: np.ndarray) -> tuple[np.ndarray, int]:
    """Sort each row of a rows x levels matrix (levels in increasing order).

    Returns the sorted matrix and the number of rows that were out of order,
    so no higher level can ever be below a lower one.
    """
    values = np.asarray(values, dtype="float64")
    crossed = int((np.diff(values, axis=1) < 0).any(axis=1).sum())
    return np.sort(values, axis=1), crossed


def quantile_orders(table: pd.DataFrame, folds: pd.DataFrame, levels: list[float]) -> tuple[pd.DataFrame, int]:
    """Residual-method quantiles of the LightGBM forecast at every level.

    The Step 6 calibration extended to any level: each row's forecast is
    moved by the folds 1 to 4 conformal quantile of the log1p residuals in
    its horizon day x family group cell. table needs forecast, actual, fold
    and the cell keys, on all folds (the calibration folds feed the shifts).
    Returns one column per level, sorted row by row, and the crossing count.
    """
    levels = sorted({round(q, 3) for q in levels})  # the precision of level_name, so names stay unique
    matrix = np.column_stack([intervals.residual_quantile(table, folds, q) for q in levels])
    matrix, crossed = sort_quantiles(matrix)
    return pd.DataFrame(matrix, index=table.index, columns=[level_name(q) for q in levels]), crossed


def pick_level(quantiles: pd.DataFrame, level: pd.Series) -> np.ndarray:
    """Per row, the quantile column of that row's level."""
    columns = level.round(3).map(level_name)
    missing = set(columns) - set(quantiles.columns)
    assert not missing, f"levels not produced: {missing}"
    positions = quantiles.columns.get_indexer(columns)
    return quantiles.to_numpy()[np.arange(len(quantiles)), positions]


def share_range(actual, quantile) -> tuple[float, float]:
    """Share of actuals strictly below and at or below the quantile.

    For demand with ties (many zeros on sparse series) a correct q quantile
    satisfies below <= q <= at_or_below, so the check uses the range.
    """
    actual = np.asarray(actual, dtype="float64")
    quantile = np.asarray(quantile, dtype="float64")
    return float(np.mean(actual < quantile)), float(np.mean(actual <= quantile))


def gap_to_range(q: float, below: float, at_or_below: float) -> float:
    """How far q lies outside [below, at_or_below]; zero inside it."""
    return max(below - q, q - at_or_below, 0.0)


def quantile_check(rows: pd.DataFrame, q: float, quantile: str, mean: str = "forecast") -> dict:
    """The check the residual route must pass for one cost type at level q.

    rows: evaluation rows with a known actual, the quantile column, the mean
    forecast and the fold. Pass: q within POOLED_MARGIN of the pooled share
    range, within FOLD_MARGIN on every fold, and a lower pinball loss than
    the mean forecast used as the q quantile.
    """
    below, at_or_below = share_range(rows["actual"], rows[quantile])
    fold_gaps = [
        gap_to_range(q, *share_range(g["actual"], g[quantile])) for _, g in rows.groupby("fold", observed=True)
    ]
    pinball_quantile = metrics.pinball_loss(rows["actual"], rows[quantile], q)
    pinball_mean = metrics.pinball_loss(rows["actual"], rows[mean], q)
    pooled_gap = gap_to_range(q, below, at_or_below)
    return {
        "q_star": q,
        "share_below": below,
        "share_at_or_below": at_or_below,
        "pooled_gap": pooled_gap,
        "worst_fold_gap": max(fold_gaps),
        "pinball_quantile": pinball_quantile,
        "pinball_mean_forecast": pinball_mean,
        "passes": bool(pooled_gap <= POOLED_MARGIN and max(fold_gaps) <= FOLD_MARGIN and pinball_quantile < pinball_mean),
        "rows": int(len(rows)),
    }


# ---------------------------------------------------------- sensitivity


def sensitivity_grid(costs: dict = COSTS, factors=SENSITIVITY_FACTORS) -> pd.DataFrame:
    """Every cost type with c_u and c_o each multiplied by every factor."""
    out = [
        {"cost_type": t, "c_u_factor": fu, "c_o_factor": fo, "c_u": cu * fu, "c_o": co * fo,
         "q_star": critical_ratio(cu * fu, co * fo)}
        for t, (cu, co) in costs.items() for fu in factors for fo in factors
    ]
    return pd.DataFrame(out)


def policy_orders(rows: pd.DataFrame, quantiles: pd.DataFrame, costs: pd.DataFrame) -> pd.DataFrame:
    """Long table of the three policies' orders for one set of costs.

    rows: one row per series-day with cost_type, actual, forecast (B) and
    last_week (A); quantiles: the matching quantile columns (C).
    costs: one row per cost type with c_u, c_o and q_star.
    """
    per_type = costs.set_index("cost_type")
    base = rows[["date", "store_nbr", "family", "fold", "cost_type", "actual"]].assign(
        c_u=rows["cost_type"].map(per_type["c_u"]).to_numpy(),
        c_o=rows["cost_type"].map(per_type["c_o"]).to_numpy(),
    )
    level = rows["cost_type"].map(per_type["q_star"])
    return pd.concat([
        base.assign(policy="A_last_week", order=rows["last_week"].to_numpy()),
        base.assign(policy="B_mean_forecast", order=rows["forecast"].to_numpy()),
        base.assign(policy="C_quantile", order=pick_level(quantiles, level)),
    ], ignore_index=True)


def sensitivity(rows: pd.DataFrame, quantiles: pd.DataFrame, grid: pd.DataFrame) -> pd.DataFrame:
    """Cost of each policy per cost type in every cell of the grid."""
    out = []
    for (fu, fo), costs in grid.groupby(["c_u_factor", "c_o_factor"]):
        result = policy_outcomes(policy_orders(rows, quantiles, costs), ["cost_type"])
        out.append(result.merge(costs, on="cost_type"))
    return pd.concat(out, ignore_index=True)


# ------------------------------------------------------------- figure


def plot_policy_cost(outcomes: pd.DataFrame, title: str, subtitle: str):
    """Cost relative to sales by cost type, one bar per policy."""
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    from src.exploration import INK, SERIES_COLORS, _style

    types = list(COSTS)
    policies = list(POLICIES)
    width = 0.26
    fig, ax = plt.subplots(figsize=(8, 4.2))
    for i, (color, policy) in enumerate(zip(SERIES_COLORS, policies)):
        values = outcomes[outcomes["policy"] == policy].set_index("cost_type").loc[types, "cost_per_sales"]
        x = np.arange(len(types)) + (i - 1) * width
        bars = ax.bar(x, values.to_numpy(), width=width * 0.92, color=color, label=policy.replace("_", " "))
        ax.bar_label(bars, labels=[f"{v:.1%}" for v in values], fontsize=8, color=INK, padding=2)
    ax.set_xticks(np.arange(len(types)), [f"{t} (q* {critical_ratio(*COSTS[t]):.2f})" for t in types])
    ax.yaxis.set_major_formatter(PercentFormatter(1.0))
    ax.set_ylabel("cost as a share of sales")
    ax.set_ylim(0, outcomes["cost_per_sales"].max() * 1.2)
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    _style(ax, title, subtitle)
    fig.tight_layout()
    return fig
