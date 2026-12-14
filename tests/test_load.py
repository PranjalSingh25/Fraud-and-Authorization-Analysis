"""The loader is where privacy and correctness are won or lost."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pandas as pd
import pytest

from scripts.load_data import epoch_seconds

EXPECTED_COLUMNS = {
    "trans_num", "card_id", "ts", "unix_time", "amt", "category", "merchant",
    "state", "city_pop", "age", "merch_km_from_home", "is_fraud", "split",
    "source_file",
}
FORBIDDEN_COLUMNS = {"cc_num", "first", "last", "street", "zip", "job", "dob",
                     "lat", "long", "merch_lat", "merch_long", "city", "gender"}


@pytest.fixture(scope="module")
def conn(fixture_db):
    connection = sqlite3.connect(fixture_db)
    yield connection
    connection.close()


def test_schema_has_no_pii(conn):
    columns = {row[1] for row in conn.execute("PRAGMA table_info(transactions)")}
    assert columns == EXPECTED_COLUMNS
    assert not (columns & FORBIDDEN_COLUMNS)


def test_every_source_row_is_loaded(conn, fixture_files):
    loaded = conn.execute("SELECT COUNT(*) FROM transactions").fetchone()[0]
    expected = sum(len(pd.read_csv(p)) for p in
                   (fixture_files["train"], fixture_files["test"]))
    assert loaded == expected


def test_fraud_labels_survive(conn, fixture_files):
    loaded = conn.execute("SELECT SUM(is_fraud) FROM transactions").fetchone()[0]
    expected = sum(int(pd.read_csv(p)["is_fraud"].sum()) for p in
                   (fixture_files["train"], fixture_files["test"]))
    assert loaded == expected


def test_card_ids_are_hashed_and_stable(conn, fixture_files):
    raw = pd.read_csv(fixture_files["train"])
    ids = [row[0] for row in conn.execute("SELECT DISTINCT card_id FROM transactions")]
    assert all(len(i) == 16 and all(c in "0123456789abcdef" for c in i) for i in ids)
    assert str(raw["cc_num"].iloc[0]) not in ids
    # Same card number in both files must map to the same hash.
    both = conn.execute(
        "SELECT COUNT(*) FROM (SELECT card_id FROM transactions GROUP BY card_id "
        "HAVING COUNT(DISTINCT split) = 2)"
    ).fetchone()[0]
    assert both > 0


def test_card_index_exists(conn):
    indexes = {row[1] for row in conn.execute("PRAGMA index_list(transactions)")}
    sql = " ".join(str(conn.execute("SELECT sql FROM sqlite_master WHERE name = ?",
                                    (name,)).fetchone()[0]) for name in indexes)
    assert "card_id" in sql and "unix_time" in sql


def test_age_and_distance_are_plausible(conn):
    age_min, age_max = conn.execute("SELECT MIN(age), MAX(age) FROM transactions").fetchone()
    assert 18 <= age_min and age_max <= 100
    dist = conn.execute("SELECT MIN(merch_km_from_home), MAX(merch_km_from_home) "
                        "FROM transactions").fetchone()
    assert 0 <= dist[0] and dist[1] < 20000


def test_split_dates_do_not_overlap(conn):
    max_train = conn.execute("SELECT MAX(ts) FROM transactions WHERE split='train'").fetchone()[0]
    min_test = conn.execute("SELECT MIN(ts) FROM transactions WHERE split='test'").fetchone()[0]
    assert max_train < min_test


def test_load_audit_recorded(conn):
    rows = conn.execute("SELECT source_file, rows_loaded, fraud_rows FROM load_audit").fetchall()
    assert len(rows) == 2
    assert all(r[1] > 0 for r in rows)


def test_epoch_seconds_does_not_depend_on_datetime_resolution():
    ts = pd.to_datetime(["2019-03-01 00:00:00", "2020-06-21 13:45:10"])
    expected = [1551398400, 1592747110]
    for resolution in ("datetime64[s]", "datetime64[ms]", "datetime64[us]", "datetime64[ns]"):
        assert epoch_seconds(ts.astype(resolution)).tolist() == expected

