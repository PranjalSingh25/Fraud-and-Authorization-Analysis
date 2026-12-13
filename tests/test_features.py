"""
The feature table must never look forward.

Two checks matter here:

  * crafted rows compute the documented windows exactly
  * changing a later transaction cannot move an earlier row's features

The second is the one that catches a real leak. A window that ends at
1 PRECEDING fails it immediately.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
FEATURES_SQL = ROOT / "sql" / "03_features.sql"

BASE_COLUMNS = (
    "trans_num", "card_id", "ts", "unix_time", "amt", "category", "merchant",
    "state", "city_pop", "age", "merch_km_from_home", "is_fraud", "split",
    "source_file",
)

# One card, four transactions, plus a second card to prove the partition holds.
#   t1 2020-01-01 00:00:00   $100
#   t2 2020-01-01 00:30:00    $50   (1,800s after t1)
#   t3 2020-01-01 02:00:00   $200   (5,400s after t2)
#   t4 2020-01-02 03:00:00  $1,000  (90,000s after t3, outside 24h)
CRAFTED = [
    ("t1", "cardA", "2020-01-01 00:00:00", 1577836800, 100.0),
    ("t2", "cardA", "2020-01-01 00:30:00", 1577838600, 50.0),
    ("t3", "cardA", "2020-01-01 02:00:00", 1577844000, 200.0),
    ("t4", "cardA", "2020-01-02 03:00:00", 1577934000, 1000.0),
    ("t5", "cardB", "2020-01-01 01:00:00", 1577840400, 999.0),
]

EXPECTED = {
    # trans_num: (txn_last_1h, txn_last_24h, spend_last_24h, n_prior,
    #             avg_prior_amt, secs_since_last, amt_ratio)
    "t1": (0, 0, 0.0, 0, None, None, None),
    "t2": (1, 1, 100.0, 1, 100.0, 1800, 0.5),
    "t3": (0, 2, 150.0, 2, 75.0, 5400, 200.0 / 75.0),
    "t4": (0, 0, 0.0, 3, 350.0 / 3.0, 90000, 1000.0 / (350.0 / 3.0)),
    "t5": (0, 0, 0.0, 0, None, None, None),
}


def make_db(path: Path) -> sqlite3.Connection:
    conn = sqlite3.connect(path)
    conn.executescript((ROOT / "sql" / "01_schema.sql").read_text(encoding="utf-8"))
    conn.executemany(
        f"INSERT INTO transactions ({', '.join(BASE_COLUMNS)}) "
        "VALUES (?, ?, ?, ?, ?, 'grocery_pos', 'm', 'CA', 10000, 35.0, 12.0, 0, 'train', 'crafted.csv')",
        CRAFTED,
    )
    conn.commit()
    return conn


def build(conn: sqlite3.Connection) -> None:
    conn.executescript(FEATURES_SQL.read_text(encoding="utf-8"))
    conn.commit()


def rows(conn: sqlite3.Connection) -> dict[str, tuple]:
    query = """
        SELECT trans_num, txn_last_1h, txn_last_24h, spend_last_24h, n_prior,
               avg_prior_amt, secs_since_last, amt_ratio
        FROM features
        ORDER BY trans_num
    """
    return {row[0]: tuple(row[1:]) for row in conn.execute(query)}


def assert_close(actual: tuple, expected: tuple) -> None:
    for got, want in zip(actual, expected):
        if want is None:
            assert got is None
        else:
            assert got == pytest.approx(want), f"{got} != {want}"


def test_windows_compute_documented_values(tmp_path):
    conn = make_db(tmp_path / "fraud.db")
    build(conn)
    got = rows(conn)
    assert set(got) == set(EXPECTED)
    for trans_num, expected in EXPECTED.items():
        assert_close(got[trans_num], expected)


def test_one_feature_row_per_transaction(tmp_path):
    conn = make_db(tmp_path / "fraud.db")
    build(conn)
    features = conn.execute("SELECT COUNT(*) FROM features").fetchone()[0]
    txns = conn.execute("SELECT COUNT(*) FROM transactions").fetchone()[0]
    assert features == txns


def test_later_transaction_cannot_change_earlier_features(tmp_path):
    db = tmp_path / "fraud.db"
    conn = make_db(db)
    build(conn)
    before = rows(conn)

    # Enlarge the most recent transaction on cardA, then rebuild.
    conn.execute("UPDATE transactions SET amt = 5000 WHERE trans_num = 't4'")
    conn.commit()
    build(conn)
    after = rows(conn)

    for trans_num in ("t1", "t2", "t3"):
        assert_close(after[trans_num], before[trans_num])
    # And the changed row itself must react.
    assert after["t4"][6] != before["t4"][6]

    conn.close()


def test_new_future_transaction_cannot_change_earlier_features(tmp_path):
    db = tmp_path / "fraud.db"
    conn = make_db(db)
    build(conn)
    before = rows(conn)

    conn.execute(
        f"INSERT INTO transactions ({', '.join(BASE_COLUMNS)}) "
        "VALUES ('t6', 'cardA', '2020-01-02 04:00:00', 1577937600, 2500.0, "
        "'grocery_pos', 'm', 'CA', 10000, 35.0, 12.0, 0, 'train', 'crafted.csv')"
    )
    conn.commit()
    build(conn)
    after = rows(conn)

    for trans_num in ("t1", "t2", "t3", "t4"):
        assert_close(after[trans_num], before[trans_num])
    # The new row sees the earlier ones. Only t4 (03:00) falls in the previous
    # 24 hours; t1 to t3 are outside the window.
    assert after["t6"][3] == 4
    assert after["t6"][2] == pytest.approx(1000.0)

    conn.close()


def test_first_transaction_has_no_history(tmp_path):
    conn = make_db(tmp_path / "fraud.db")
    build(conn)
    got = rows(conn)
    for trans_num in ("t1", "t5"):
        assert got[trans_num][0] == 0 and got[trans_num][3] == 0
        assert got[trans_num][4] is None and got[trans_num][6] is None
