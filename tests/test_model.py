"""
Model tests: threshold choice, dollar arithmetic, and one end-to-end run.

The end-to-end test builds a small database with a non-empty fit, validation and
test block, so the threshold really is chosen on validation and applied to test.
"""

from __future__ import annotations

import sqlite3
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from model import metrics, threshold_at_fdr  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
COLUMNS = (
    "trans_num", "card_id", "ts", "unix_time", "amt", "category", "merchant",
    "state", "city_pop", "age", "merch_km_from_home", "is_fraud", "split",
    "source_file",
)


def test_threshold_hits_target_false_decline_rate():
    rng = np.random.default_rng(3)
    y = rng.integers(0, 2, 2000)
    scores = np.where(y == 1, rng.beta(5, 2, 2000), rng.beta(1, 8, 2000))
    target = 0.01
    threshold = threshold_at_fdr(y, scores, target)
    fdr = (scores[y == 0] >= threshold).mean()
    assert fdr == pytest.approx(target, abs=0.005)


def test_metrics_add_up():
    y = np.array([1, 1, 1, 0, 0, 0, 0])
    scores = np.array([0.9, 0.8, 0.2, 0.7, 0.6, 0.1, 0.05])
    amt = np.array([100.0, 300.0, 50.0, 400.0, 40.0, 10.0, 20.0])
    costs = {"fraud_loss_share_of_amt": 1.0, "recovery_rate": 0.0,
             "false_decline_margin_pct": 0.018, "false_decline_friction_usd": 4.0}
    result = metrics(y, scores, amt, 0.5, costs)

    assert result["declines"] == result["fraud_caught"] + result["false_declines"]
    assert result["fraud_caught"] == 2
    assert result["false_declines"] == 2
    assert result["fraud_value_caught_usd"] == pytest.approx(400.0)
    assert result["fraud_value_caught_pct"] == pytest.approx(100 * 400 / 450, abs=0.01)
    expected_false_cost = 400 * 0.018 + 4 + 40 * 0.018 + 4
    assert result["false_decline_cost_usd"] == pytest.approx(expected_false_cost, abs=0.01)
    assert result["net_savings_usd"] == pytest.approx(
        result["fraud_loss_avoided_usd"] - result["false_decline_cost_usd"], abs=0.01)


@pytest.fixture(scope="module")
def scored(tmp_path_factory):
    """A tiny database with fit, validation and test blocks, then a full run."""
    rng = np.random.default_rng(11)
    rows = []
    blocks = [("fit", "2020-02-01", 400), ("validation", "2020-05-01", 200),
              ("test", "2020-08-01", 200)]
    for name, start, n in blocks:
        hours = pd.date_range(start, periods=n, freq="3h")
        cards = rng.integers(0, 40, n)
        categories = rng.choice(["grocery_pos", "shopping_net", "misc_net", "gas_transport"], n)
        amounts = np.round(rng.gamma(2.0, 45.0, n) + 5.0, 2)
        night = hours.hour.isin([0, 1, 2, 3, 22, 23])
        online = pd.Series(categories).str.endswith("_net").to_numpy()
        p = np.clip(0.01 + 0.25 * online + 0.20 * night + 0.25 * (amounts > 150), 0, 0.9)
        fraud = (rng.random(n) < p).astype(int)
        for i in range(n):
            rows.append((
                f"{name[:2]}{i:05d}", f"card{cards[i]:03d}", hours[i].strftime("%Y-%m-%d %H:%M:%S"),
                int(hours[i].timestamp()), float(amounts[i]), categories[i], "m", "CA",
                20000, 40.0, 10.0, int(fraud[i]),
                "test" if name == "test" else "train", "synthetic.csv",
            ))

    db = tmp_path_factory.mktemp("model") / "fraud.db"
    conn = sqlite3.connect(db)
    conn.executescript((ROOT / "sql" / "01_schema.sql").read_text(encoding="utf-8"))
    conn.executemany(
        f"INSERT INTO transactions ({', '.join(COLUMNS)}) VALUES ({', '.join('?' * len(COLUMNS))})",
        rows,
    )
    conn.commit()
    conn.close()

    out = tmp_path_factory.mktemp("model_out")
    for script in ("rules.py", "features.py", "model.py"):
        result = subprocess.run(
            [sys.executable, str(ROOT / "scripts" / script), "--db", str(db), "--out", str(out)],
            cwd=ROOT, capture_output=True, text=True,
        )
        assert result.returncode == 0, result.stdout + result.stderr
    return db, out


def test_every_test_row_has_a_score(scored):
    db, _ = scored
    with sqlite3.connect(db) as conn:
        txns = conn.execute(
            "SELECT COUNT(*) FROM transactions WHERE split = 'test'").fetchone()[0]
        for model in ("logistic_regression", "hist_gradient_boosting"):
            scores = conn.execute(
                "SELECT COUNT(*) FROM model_scores WHERE model = ? AND split = 'test'",
                (model,)).fetchone()[0]
            assert scores == txns


def test_threshold_is_set_on_validation(scored):
    _, out = scored
    perf = pd.read_csv(out / "tables" / "model_performance.csv")
    validation = perf[perf["period"] == "validation"]
    assert not validation.empty
    for _, row in validation.iterrows():
        if row["model"] == "rule_policy":
            continue
        assert row["false_decline_rate_pct"] == pytest.approx(1.0, abs=0.35)


def test_performance_columns_are_consistent(scored):
    _, out = scored
    perf = pd.read_csv(out / "tables" / "model_performance.csv")
    frame = perf[perf["model"] != "rule_policy"]
    assert ((frame["fraud_caught_pct"] >= 0) & (frame["fraud_caught_pct"] <= 100)).all()
    assert ((frame["false_decline_rate_pct"] >= 0) & (frame["false_decline_rate_pct"] <= 100)).all()
    assert (frame["net_savings_usd"]
            - (frame["fraud_loss_avoided_usd"] - frame["false_decline_cost_usd"])).abs().max() < 0.01
