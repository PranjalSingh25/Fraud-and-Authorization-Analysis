"""
Drift monitoring tests.

Two layers. The PSI and status helpers are checked on inputs whose answer can be
worked out by hand. Then the script is run on the fixture database and the
monthly table is recomputed from model_scores at the frozen threshold, so a
change in the query or in the aggregation is caught.
"""

from __future__ import annotations

import sqlite3
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import drift  # noqa: E402


@pytest.fixture(scope="module")
def phase6(model_ready, tmp_path_factory):
    db, out = model_ready
    result = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "drift.py"), "--db", str(db), "--out", str(out)],
        cwd=ROOT, capture_output=True, text=True,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    return db, out


def test_psi_is_zero_for_identical_input_and_positive_for_a_shift():
    rng = np.random.default_rng(3)
    base = rng.normal(size=20_000)
    assert drift.psi(base, base) == pytest.approx(0.0, abs=1e-9)
    assert drift.psi(base, base + 1.0) > drift.psi(base, base + 0.1)
    assert drift.psi(base, base + 1.0) > 0.25


def test_psi_is_finite_in_both_directions_and_tolerates_a_constant_feature():
    rng = np.random.default_rng(4)
    left = rng.normal(size=5_000)
    right = rng.normal(0.5, 1.2, size=5_000)
    # PSI bins come from the reference side, so the two directions need not match.
    assert np.isfinite(drift.psi(left, right))
    assert np.isfinite(drift.psi(right, left))
    assert drift.psi(left, right) > 0.10
    assert drift.psi(right, left) > 0.10
    flat = np.zeros(1_000)
    assert drift.psi(flat, flat) == pytest.approx(0.0, abs=1e-9)


def test_categorical_psi_counts_an_unseen_level_as_movement():
    reference = pd.Series(["a"] * 60 + ["b"] * 40)
    assert drift.categorical_psi(reference, reference) == pytest.approx(0.0, abs=1e-9)
    current = pd.Series(["a"] * 30 + ["b"] * 40 + ["c"] * 30)
    moved = drift.categorical_psi(reference, current)
    assert np.isfinite(moved) and moved > 0.10


def test_status_follows_the_documented_bands():
    assert drift.status(0.00) == "stable"
    assert drift.status(0.099) == "stable"
    assert drift.status(0.10) == "warning"
    assert drift.status(0.249) == "warning"
    assert drift.status(0.25) == "drift"
    assert drift.status(1.5) == "drift"


def test_monthly_table_covers_every_test_month(phase6):
    db, out = phase6
    monthly = pd.read_csv(out / "tables" / "drift_monthly.csv")
    with sqlite3.connect(db) as conn:
        test = pd.read_sql_query(
            "SELECT ts FROM transactions WHERE split = 'test'", conn)
    expected = sorted(test["ts"].str.slice(0, 7).unique())
    expected = [month for month in expected if month >= "2020-07"]
    assert monthly["month"].tolist() == expected
    assert monthly["rows"].sum() == int(
        (test["ts"].str.slice(0, 7) >= "2020-07").sum())


def test_operating_point_matches_a_manual_recomputation(phase6):
    db, out = phase6
    monthly = pd.read_csv(out / "tables" / "drift_monthly.csv").set_index("month")
    performance = pd.read_csv(out / "tables" / "model_performance.csv")
    threshold = float(performance.loc[
        (performance["period"] == "validation")
        & (performance["model"] == "hist_gradient_boosting"), "threshold"].iloc[0])
    assert drift.frozen_threshold(out / "tables" / "model_performance.csv") == pytest.approx(
        threshold)

    with sqlite3.connect(db) as conn:
        scores = pd.read_sql_query(
            """SELECT s.ts, s.score, t.amt, t.is_fraud
               FROM model_scores s JOIN transactions t ON t.trans_num = s.trans_num
               WHERE s.model = 'hist_gradient_boosting' AND s.split = 'test'""", conn)
    scores["month"] = scores["ts"].str.slice(0, 7)
    for month, part in scores[scores["month"] >= "2020-07"].groupby("month"):
        flag = part["score"].to_numpy() >= threshold
        fraud = part["is_fraud"].to_numpy() == 1
        caught = fraud & flag
        false = (~fraud) & flag
        row = monthly.loc[month]
        assert row["declines"] == int(flag.sum())
        assert row["fraud_caught_pct"] == pytest.approx(
            100.0 * caught.sum() / fraud.sum(), abs=0.001)
        assert row["false_decline_rate_pct"] == pytest.approx(
            100.0 * false.sum() / (~fraud).sum(), abs=0.001)


def test_feature_table_and_summary_agree_with_the_monthly_rows(phase6):
    _, out = phase6
    monthly = pd.read_csv(out / "tables" / "drift_monthly.csv")
    features = pd.read_csv(out / "tables" / "drift_features.csv")
    summary = pd.read_csv(out / "tables" / "drift_summary.csv").iloc[0]

    monitored = set(drift.NUMERIC_FEATURES) | set(drift.CATEGORICAL_FEATURES)
    assert set(features["feature"]) == monitored
    assert len(features) == len(monthly) * len(monitored)
    for month, group in features.groupby("month"):
        row = monthly.set_index("month").loc[month]
        worst = group.loc[group["psi"].idxmax()]
        assert row["max_feature_psi"] == pytest.approx(worst["psi"], abs=1e-4)
        assert row["feature_at_max"] == worst["feature"]
        assert row["status"] == drift.status(
            max(row["score_psi"], row["max_feature_psi"]))

    assert summary["reference_rows"] > 0
    assert summary["max_psi"] == pytest.approx(monthly["score_psi"].max(), abs=1e-6)
    assert summary["months_in_warning"] == int((monthly["status"] != "stable").sum())


def test_memo_reports_every_month_and_the_limits(phase6):
    _, out = phase6
    memo = (out / "drift_memo.md").read_text(encoding="utf-8")
    monthly = pd.read_csv(out / "tables" / "drift_monthly.csv")
    for month in monthly["month"]:
        assert f"| {month} |" in memo
    assert "PSI is a monitoring convention" in memo
    assert "synthetic" in memo
    assert "drift_memo.md" not in memo
