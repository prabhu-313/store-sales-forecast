"""Streamlit demonstration of the store sales forecast.

Run from the project root, after `.venv\\Scripts\\python.exe -m src.app_data`:

    .venv\\Scripts\\python.exe -m streamlit run app/app.py

The page only reads the precomputed files in data/processed/app/: every
forecast, interval and order was made once from the frozen artifacts, and
nothing is scored while the page runs.
"""

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

# Streamlit puts app/ on the path; the project root holds the src package.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import app_view  # noqa: E402

NOTICE = (
    "Demonstration on public data (the Kaggle Corporacion Favorita store sales data), "
    "not a replenishment system. Every cost is an assumption, and observed sales are not true "
    "demand: a sold-out day looks like low demand."
)


@st.cache_data
def load_app() -> dict:
    return app_view.load()


def view_labels(app: dict) -> tuple[str, str]:
    """Labels of the two views, with the dates taken from the saved files."""
    holdout_dates = app["holdout"]["date"]
    start, end = app["manifest"]["future_window"]
    holdout = (f"Holdout, {holdout_dates.min():%Y-%m-%d} to {holdout_dates.max():%Y-%m-%d}: "
               "sealed forecast against actual sales")
    future = f"Illustrative future, {start} to {end}: no actual sales exist"
    return holdout, future


def shown(value, form: str) -> str:
    return "n/a" if pd.isna(value) else format(value, form)


def backtest_panel(app: dict, store: int, family: str) -> None:
    st.subheader("This series in the backtest")
    scores = app_view.backtest_view(app, store, family)
    if scores is None:
        st.write("Not backtested: the series had no sale before the backtest windows.")
        return
    left, middle, right = st.columns(3)
    left.metric("WAPE", shown(scores["wape"], ".3f"))
    middle.metric("MASE", shown(scores["mase"], ".2f"))
    right.metric("80% interval coverage", shown(scores["coverage"], ".0%"))
    st.caption(f"LightGBM on the evaluation folds {scores['folds']} ({int(scores['days_scored'])} scored days). "
               "MASE is n/a when the series never changed week to week in training; WAPE is n/a when it "
               "sold nothing in those windows.")


def holdout_section(app: dict, store: int, family: str, label: str) -> None:
    window = app_view.holdout_view(app, store, family)
    if window.empty:
        st.info("This series had no sale before the holdout, so it was not forecast there.")
        return
    history = app_view.recent_history(app, store, family, window["date"].min())
    fig = app_view.plot_window(history, window, f"Store {store}, {family}", label)
    st.pyplot(fig)
    st.markdown("**Sealed holdout forecast**: saved before any holdout sale was read, shown unchanged.")
    st.dataframe(window, hide_index=True)


def future_section(app: dict, store: int, family: str, label: str, info: pd.Series) -> None:
    window = app_view.future_view(app, store, family)
    history = app_view.recent_history(app, store, family, window["date"].min())
    fig = app_view.plot_window(history, window, f"Store {store}, {family}", label)
    st.pyplot(fig)
    if window["never_sold"].all():
        st.info("This series never sold up to 2017-08-15, so its forecast and orders are 0.")

    st.sidebar.header("Costs for the order")
    st.sidebar.caption(f"Cost type: {info['cost_type']}. Defaults are the frozen assumptions for this type, "
                       "per unit as a share of the retail price.")
    # The key holds the cost type, so the defaults reset when the type changes.
    c_u = st.sidebar.number_input("c_u: cost of one unit short", min_value=0.01, max_value=5.0,
                                  value=float(info["c_u"]), step=0.05, key=f"c_u_{info['cost_type']}")
    c_o = st.sidebar.number_input("c_o: cost of one unit left over", min_value=0.01, max_value=5.0,
                                  value=float(info["c_o"]), step=0.05, key=f"c_o_{info['cost_type']}")
    q = app_view.critical_ratio(c_u, c_o)
    st.sidebar.metric("Target quantile q* = c_u / (c_u + c_o)", f"{q:.3f}")
    st.sidebar.caption(f"Frozen q* for {info['cost_type']}: {info['q_star']:.3f}. The order at the chosen costs "
                       f"uses the nearest precomputed level, {app_view.grid_level(q):.2f}.")

    st.subheader("Illustrative order quantities")
    orders = app_view.order_table(app, store, family, c_u, c_o)
    st.dataframe(orders.round(2), hide_index=True)
    totals = orders.drop(columns="date").sum()
    st.caption("16-day totals: " + "; ".join(f"{name} {value:,.1f}" for name, value in totals.items())
               + ". Each day is ordered on its own, with no stock carried over, no lead time and no minimum order.")


def main() -> None:
    st.set_page_config(page_title="Store sales forecast demo", layout="wide")
    st.title("Store sales forecast and reorder demo")
    st.warning(NOTICE)
    app = load_app()

    series = app["series"]
    stores = sorted(series["store_nbr"].unique().tolist())
    store = st.sidebar.selectbox("Store", stores, index=stores.index(44))
    families = sorted(series.loc[series["store_nbr"] == store, "family"].tolist())
    family = st.sidebar.selectbox("Family", families, index=families.index("GROCERY I"))
    holdout_label, future_label = view_labels(app)
    view = st.sidebar.radio("View", [holdout_label, future_label])

    info = app_view.series_info(app, store, family)
    st.header(view)
    if view == holdout_label:
        holdout_section(app, store, family, holdout_label)
    else:
        future_section(app, store, family, future_label, info)
    backtest_panel(app, store, family)


main()
