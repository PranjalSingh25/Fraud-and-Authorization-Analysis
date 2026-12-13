"""
Benchmark and dashboard tests.

The benchmark is checked against a plain pandas recomputation, so the SQL cannot
drift from the arithmetic the README describes. The dashboard test proves the
file is self-contained: no network references, no missing placeholders.
"""

from __future__ import annotations

import re
import shutil
import sqlite3
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def phase5(model_ready, tmp_path_factory):
    db, model_out = model_ready
    out = tmp_path_factory.mktemp("phase5")
    (out / "tables").mkdir(parents=True, exist_ok=True)
    shutil.copy(model_out / "tables" / "model_performance.csv", out / "tables")
    for script in ("report.py", "benchmark.py", "threshold.py", "drift.py",
                   "fairness.py", "replay.py"):
        result = subprocess.run(
            [sys.executable, str(ROOT / "scripts" / script), "--db", str(db), "--out", str(out)],
            cwd=ROOT, capture_output=True, text=True,
        )
        assert result.returncode == 0, result.stdout + result.stderr
    dashboard = out / "fraud_dashboard.html"
    result = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "dashboard.py"),
         "--out", str(out), "--dashboard", str(dashboard)],
        cwd=ROOT, capture_output=True, text=True,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    return db, out, dashboard


def test_excess_matches_a_plain_recomputation(phase5):
    db, _, _ = phase5
    with sqlite3.connect(db) as conn:
        bench = pd.read_sql_query("SELECT * FROM segment_benchmark", conn)
        frame = pd.read_sql_query(
            """SELECT amt, is_fraud, category, state, printf('%02d', hour) AS hour_hh,
                      amt_band, age_band, city_size_band,
                      CASE WHEN is_night = 1 THEN 'night 22-05' ELSE 'day 06-21' END AS time_band
               FROM v_txn""", conn)

    portfolio_amt = frame["amt"].sum()
    portfolio_fraud = frame.loc[frame["is_fraud"] == 1, "amt"].sum()
    rate = portfolio_fraud / portfolio_amt
    frame["fraud_amt"] = frame["amt"] * frame["is_fraud"]

    check = bench.set_index(["dimension", "segment"])
    expected_pairs = {
        "category": "category", "state": "state", "hour": "hour_hh",
        "amt_band": "amt_band", "age_band": "age_band",
        "city_size_band": "city_size_band", "time_band": "time_band",
    }
    for dimension, column in expected_pairs.items():
        grouped = frame.groupby(column)[["amt", "fraud_amt"]].sum()
        for segment, row in grouped.iterrows():
            key = (dimension, str(segment))
            assert key in check.index, key
            expected = row["amt"] * rate
            assert check.loc[key, "expected_fraud_value_usd"] == pytest.approx(expected, abs=0.01)
            assert check.loc[key, "excess_fraud_value_usd"] == pytest.approx(
                row["fraud_amt"] - expected, abs=0.02)
            assert check.loc[key, "lift"] == pytest.approx(
                (row["fraud_amt"] / row["amt"]) / rate, abs=1e-3)


def test_excess_sums_to_zero_within_a_dimension(phase5):
    db, _, _ = phase5
    with sqlite3.connect(db) as conn:
        bench = pd.read_sql_query("SELECT * FROM segment_benchmark", conn)
    totals = bench.groupby("dimension")["excess_fraud_value_usd"].sum()
    assert np.allclose(totals.to_numpy(), 0.0, atol=0.5)


def test_split_excesses_use_the_split_rate(phase5):
    db, _, _ = phase5
    with sqlite3.connect(db) as conn:
        bench = pd.read_sql_query(
            "SELECT dimension, segment, excess_train_usd, excess_test_usd "
            "FROM segment_benchmark WHERE dimension = 'category'", conn)
        frame = pd.read_sql_query(
            "SELECT category, split, amt, is_fraud FROM v_txn", conn)
    frame["fraud_amt"] = frame["amt"] * frame["is_fraud"]
    known = bench.dropna()
    assert len(known) > 0
    totals = frame.groupby("split")[["amt", "fraud_amt"]].sum()
    rates = (totals["fraud_amt"] / totals["amt"]).to_dict()
    grouped = frame.groupby(["category", "split"])[["amt", "fraud_amt"]].sum()
    lookup = {(segment, split): row for (segment, split), row in grouped.iterrows()}
    for _, row in known.iterrows():
        for split, column in (("train", "excess_train_usd"), ("test", "excess_test_usd")):
            part = lookup.get((row["segment"], split))
            expected = 0.0 if part is None else part["fraud_amt"] - part["amt"] * rates[split]
            assert row[column] == pytest.approx(expected, abs=0.02)


def test_priority_lists_only_positive_gaps_in_order(phase5):
    _, out, _ = phase5
    priority = pd.read_csv(out / "tables" / "benchmark_priority.csv")
    assert (priority["excess_fraud_value_usd"] > 0).all()
    for _, group in priority.groupby("dimension"):
        assert group["rank"].tolist() == list(range(1, len(group) + 1))
        assert group["excess_fraud_value_usd"].is_monotonic_decreasing
        assert group["annual_excess_usd"].to_numpy() == pytest.approx(
            group["excess_fraud_value_usd"].to_numpy() / 2.0, abs=0.01)


def test_summary_counts_match_the_segment_table(phase5):
    _, out, _ = phase5
    segments = pd.read_csv(out / "tables" / "benchmark_segments.csv")
    summary = pd.read_csv(out / "tables" / "benchmark_summary.csv").set_index("dimension")
    for dimension, group in segments.groupby("dimension"):
        row = summary.loc[dimension]
        assert int(row["size_ok_segments"]) == int(group["size_ok"].sum())
        assert int(row["positive_segments"]) == int(
            (group["size_ok"] & (group["excess_fraud_value_usd"] > 0)).sum())


def test_dashboard_is_self_contained(phase5):
    _, _, dashboard = phase5
    text = dashboard.read_text(encoding="utf-8")
    assert "<!doctype html>" in text.lower()
    assert not re.search(r'(src|href)="https?://', text)
    assert "data:image/png;base64," in text
    assert "nan%" not in text and "None</" not in text
    assert "src=\"data:image" in text
    for label in ("Merchant category", "State", "Hour of day", "Amount band",
                  "Combined: score or amount"):
        assert label in text


def test_dashboard_numbers_match_the_tables(phase5):
    _, out, dashboard = phase5
    text = dashboard.read_text(encoding="utf-8")
    summary = pd.read_csv(out / "tables" / "phase4_summary.csv").set_index("policy")
    for policy in summary.index:
        value = summary.loc[policy, "test_net_savings_usd"]
        assert f"${value:,.0f}" in text
    benchmark = pd.read_csv(out / "tables" / "benchmark_summary.csv").set_index("dimension")
    assert f"${benchmark.loc['amt_band', 'top3_annual_usd']:,.0f}" in text
