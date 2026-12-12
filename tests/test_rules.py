"""Rule decisions must match the stated policy, and the dollar maths must add up."""

from __future__ import annotations

import shutil
import sqlite3
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
RULES = ROOT / "scripts" / "rules.py"

CRAFTED = [
    # trans_num, ts, category, amt, is_fraud, expected flags (r1,r2,r3,r4,declined)
    ("CR1", "2019-06-01 12:00:00", "home", 600.0, 0, (1, 0, 0, 0, 1)),
    ("CR2", "2019-06-01 23:00:00", "home", 600.0, 0, (1, 1, 0, 0, 1)),
    ("CR3", "2019-06-01 23:00:00", "shopping_net", 50.0, 1, (0, 0, 0, 1, 0)),
    ("CR4", "2019-06-01 23:00:00", "home", 300.0, 1, (0, 1, 0, 0, 1)),
    ("CR5", "2019-06-01 12:00:00", "shopping_net", 300.0, 0, (0, 0, 1, 0, 1)),
    ("CR6", "2019-06-01 12:00:00", "grocery_pos", 100.0, 0, (0, 0, 0, 0, 0)),
]


@pytest.fixture(scope="module")
def scored_db(fixture_db, tmp_path_factory):
    db = tmp_path_factory.mktemp("rules") / "fraud.db"
    shutil.copyfile(fixture_db, db)
    with sqlite3.connect(db) as conn:
        conn.executemany(
            """INSERT INTO transactions
               (trans_num, card_id, ts, unix_time, amt, category, merchant, state,
                city_pop, age, merch_km_from_home, is_fraud, split, source_file)
               VALUES (?, '0123456789abcdef', ?, 1559390400, ?, ?, 'm', 'CA', 10000,
                       35.0, 12.0, ?, 'train', 'crafted.csv')""",
            [(t, ts, amt, cat, fraud) for t, ts, cat, amt, fraud, _ in CRAFTED],
        )
    out = tmp_path_factory.mktemp("rules_out")
    result = subprocess.run(
        [sys.executable, str(RULES), "--db", str(db), "--out", str(out)],
        cwd=ROOT, capture_output=True, text=True,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    return db, out


def test_every_transaction_gets_a_decision(scored_db):
    db, _ = scored_db
    with sqlite3.connect(db) as conn:
        decisions = conn.execute("SELECT COUNT(*) FROM decisions").fetchone()[0]
        txns = conn.execute("SELECT COUNT(*) FROM transactions").fetchone()[0]
    assert decisions == txns


def test_policy_is_r1_or_r2_or_r3(scored_db):
    db, _ = scored_db
    with sqlite3.connect(db) as conn:
        bad = conn.execute(
            """SELECT COUNT(*) FROM decisions
               WHERE declined <> (r_amount OR r_night_amount OR r_category_amount)"""
        ).fetchone()[0]
    assert bad == 0


def test_crafted_rules_fire_as_specified(scored_db):
    db, _ = scored_db
    with sqlite3.connect(db) as conn:
        for trans_num, *_rest, expected in CRAFTED:
            row = conn.execute(
                """SELECT r_amount, r_night_amount, r_category_amount,
                          r_category_night, declined
                   FROM decisions WHERE trans_num = ?""", (trans_num,)
            ).fetchone()
            assert tuple(row) == expected, f"{trans_num}: {row} != {expected}"


def test_rejected_rule_is_not_in_policy(scored_db):
    db, _ = scored_db
    with sqlite3.connect(db) as conn:
        # CR3 fires only the rejected rule, so the policy must approve it.
        declined = conn.execute(
            "SELECT declined FROM decisions WHERE trans_num = 'CR3'").fetchone()[0]
    assert declined == 0


def test_money_identity_holds_on_every_row(scored_db):
    _, out = scored_db
    perf = pd.read_csv(out / "tables" / "rule_performance.csv")
    frame = perf[perf["rule"] != "None (do nothing)"]
    diff = (frame["net_savings_usd"]
            - (frame["fraud_loss_avoided_usd"] - frame["false_decline_cost_usd"])).abs()
    assert diff.max() < 0.01


def test_confusion_matrix_balances_to_the_book(scored_db):
    _, out = scored_db
    confusion = pd.read_csv(out / "tables" / "rule_confusion_usd.csv")
    for period, group in confusion.groupby("period"):
        counts = group.set_index(["actual", "decision"])["count"]
        legit = counts.get(("legit", "approved"), 0) + counts.get(("legit", "declined"), 0)
        fraud = counts.get(("fraud", "approved"), 0) + counts.get(("fraud", "declined"), 0)
        assert legit > 0 and fraud > 0
        assert legit + fraud == group["count"].sum()


def test_confusion_matches_performance(scored_db):
    _, out = scored_db
    perf = pd.read_csv(out / "tables" / "rule_performance.csv")
    confusion = pd.read_csv(out / "tables" / "rule_confusion_usd.csv")
    policy = perf[(perf["period"] == "test") & perf["rule"].str.startswith("Policy")]
    if policy.empty:
        pytest.skip("no test period in the fixture")
    row = policy.iloc[0]
    cell = confusion[(confusion["period"] == "test")
                     & (confusion["actual"] == "legit")
                     & (confusion["decision"] == "declined")]
    assert int(cell["count"].sum()) == int(row["false_declines"])
    assert int(cell["count"].sum()) == int(row["declines"] - row["fraud_caught"])
