"""Segment SQL must agree with an independent calculation, row for row."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
SEGMENT_SQL = ROOT / "sql" / "02_segments.sql"


@pytest.fixture(scope="module")
def conn(fixture_db):
    connection = sqlite3.connect(fixture_db)
    connection.executescript(SEGMENT_SQL.read_text(encoding="utf-8"))
    yield connection
    connection.close()


def test_every_row_lands_in_every_band(conn):
    counts = {
        "transactions": conn.execute("SELECT COUNT(*) FROM transactions").fetchone()[0],
        "v_txn": conn.execute("SELECT COUNT(*) FROM v_txn").fetchone()[0],
    }
    assert counts["transactions"] == counts["v_txn"]
    for column in ("amt_band", "age_band", "city_size_band", "hour", "is_night"):
        nulls = conn.execute(f"SELECT COUNT(*) FROM v_txn WHERE {column} IS NULL").fetchone()[0]
        assert nulls == 0, f"{column} has nulls"


def test_category_rates_match_pandas(conn):
    segments = pd.read_sql_query(
        "SELECT segment, n, frauds, fraud_rate_pct FROM segments WHERE dimension='category'",
        conn)
    txns = pd.read_sql_query("SELECT category, amt, is_fraud FROM transactions", conn)
    expected = (txns.groupby("category")
                .agg(n=("amt", "size"), frauds=("is_fraud", "sum"))
                .reset_index())

    merged = segments.merge(expected, left_on="segment", right_on="category")
    assert len(merged) == len(expected)
    assert (merged["n_x"] == merged["n_y"]).all()
    assert (merged["frauds_x"] == merged["frauds_y"]).all()
    recomputed = 100 * merged["frauds_x"] / merged["n_x"]
    assert (recomputed - merged["fraud_rate_pct"]).abs().max() < 0.05


def test_value_shares_sum_to_100_within_each_dimension(conn):
    shares = pd.read_sql_query(
        "SELECT dimension, SUM(share_of_fraud_value_pct) AS total FROM segments "
        "GROUP BY dimension", conn)
    assert (shares["total"].sub(100).abs() < 0.5).all(), shares


def test_ranks_start_at_one_and_are_unique(conn):
    ranks = pd.read_sql_query(
        "SELECT dimension, MIN(rnk) lo, MAX(rnk) hi, COUNT(*) n FROM segments "
        "GROUP BY dimension", conn)
    assert (ranks["lo"] == 1).all()
    assert (ranks["hi"] == ranks["n"]).all()


def test_portfolio_is_consistent_with_segments(conn):
    portfolio = pd.read_sql_query("SELECT * FROM portfolio", conn).iloc[0]
    total = pd.read_sql_query("SELECT SUM(n) n, SUM(frauds) f FROM segments "
                              "WHERE dimension='category'", conn).iloc[0]
    assert total["n"] == portfolio["n"]
    assert total["f"] == portfolio["frauds"]


def test_period_split_reports_both_windows(conn):
    periods = pd.read_sql_query(
        "SELECT segment, n FROM segments WHERE dimension='period'", conn)
    assert len(periods) == 2
    assert (periods["n"] > 0).all()
