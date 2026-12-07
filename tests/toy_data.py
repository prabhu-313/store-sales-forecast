"""Small toy panel shared by the feature and LightGBM tests.

Three series over 450 days with Poisson sales, random promotion counts,
Christmas closures and a two-day Carnival holiday.
"""

import numpy as np
import pandas as pd

from src import data, features

DATES = pd.date_range("2015-01-01", periods=450, freq="D")
CUTOFF = DATES[400]
LAST_TARGET = CUTOFF + pd.Timedelta(days=features.MIN_LAG)
SERIES = [(1, "A"), (1, "B"), (2, "A")]
CARNIVAL = pd.DatetimeIndex(["2015-02-16", "2015-02-17"])


def toy_panel(seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    frames = []
    for store, family in SERIES:
        frame = pd.DataFrame({"date": DATES, "store_nbr": store, "family": family})
        frame["sales_model"] = rng.poisson(5, len(DATES)).astype("float64")
        frame["onpromotion"] = rng.integers(0, 3, len(DATES))
        frames.append(frame)
    panel = pd.concat(frames, ignore_index=True)
    panel["family"] = pd.Categorical(panel["family"], categories=["A", "B"])
    panel["is_closed"] = panel["date"].dt.strftime("%m-%d").eq("12-25")
    panel["is_unrecorded"] = False
    for column in data.HOLIDAY_FLAGS:
        panel[column] = False
    panel.loc[panel["date"].isin(CARNIVAL), "hol_national"] = True
    data.add_payday_flags(panel)
    panel["is_earthquake_period"] = False
    panel["store_type"] = pd.Categorical(np.where(panel["store_nbr"] == 1, "A", "B"))
    panel["cluster"] = panel["store_nbr"].astype("int16")
    panel["city"] = pd.Categorical(np.where(panel["store_nbr"] == 1, "Quito", "Cuenca"))
    panel["state"] = pd.Categorical(np.where(panel["store_nbr"] == 1, "Pichincha", "Azuay"))
    panel["store_nbr"] = panel["store_nbr"].astype("int16")
    return panel


def toy_calendar(panel: pd.DataFrame) -> pd.DataFrame:
    calendar = panel.groupby(["date", "store_nbr"], as_index=False)["hol_national"].any()
    return calendar.rename(columns={"hol_national": "is_holiday"})


def build(panel: pd.DataFrame) -> pd.DataFrame:
    return features.build_features(panel, toy_calendar(panel), CARNIVAL)
