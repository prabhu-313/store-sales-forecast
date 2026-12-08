"""Checks of the saved panel (data/processed/panel.parquet), read with DuckDB.

Skipped when the panel has not been built (notebook 01).
"""

import duckdb
import pytest

from src import data

pytestmark = pytest.mark.skipif(not data.PANEL_PATH.exists(), reason="panel.parquet is built by notebook 01")
PANEL = data.PANEL_PATH.as_posix()


def query(sql: str):
    with duckdb.connect() as con:
        return con.sql(sql.replace("PANEL", f"read_parquet('{PANEL}')")).fetchall()


def test_one_row_per_date_store_and_family():
    [(rows, distinct)] = query("SELECT COUNT(*), COUNT(DISTINCT (date, store_nbr, family)) FROM PANEL")
    assert rows == distinct


def test_every_series_has_every_day_of_its_active_range():
    last = data.load_holdout_range()[1]
    bad = query(f"""
        SELECT store_nbr, family, MIN(date) AS first, MAX(date) AS last, COUNT(*) AS n
        FROM PANEL GROUP BY store_nbr, family
        HAVING n != date_diff('day', MIN(date), MAX(date)) + 1 OR MAX(date) != DATE '{last:%Y-%m-%d}'
    """)
    assert bad == []


def test_each_series_starts_on_its_first_real_sale():
    # Leading zeros were dropped, so the first row of every series has a sale.
    bad = query("""
        SELECT store_nbr, family FROM PANEL
        QUALIFY date = MIN(date) OVER (PARTITION BY store_nbr, family) AND sales <= 0
    """)
    assert bad == []
