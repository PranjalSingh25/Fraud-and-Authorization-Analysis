"""
Fairness screening tests.

The segment table is recomputed in pandas from the same scores and policy, so the
group-by and the index cannot drift from the definition. The interval helper is
checked on a case whose answer is known, and the age sensitivity is checked to
change the denominator when under-18 rows are removed.
"""

from __future__ import annotations

import math
import sqlite3
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import fairness  # noqa: E402


@pytest.fixture(scope="module")
def fairness_run(model_ready, tmp_path_factory):
    db, out = model_ready
    for script in ("report.py", "threshold.py", "fairness.py"):
        result = subprocess.run(
            [sys.executable, str(ROOT / "scripts" / script), "--db", str(db), "--out", str(out)],
            cwd=ROOT, capture_output=True, text=True,
        )
        assert result.returncode == 0, result.stdout + result.stderr
    return db, out


def test_wilson_interval_brackets_the_share():
    low, high = fairness.wilson(50, 100)
    assert low < 0.5 < high
    assert low == pytest.approx(0.4038, abs=1e-4)
    assert high == pytest.approx(0.5962, abs=1e-4)
    low, high = fairness.wilson(0, 10)
    assert low == pytest.approx(0.0, abs=1e-9)
    assert high == pytest.approx(0.2775, abs=1e-4)
    assert all(math.isnan(value) for value in fairness.wilson(0, 0))


def test_segment_table_matches_a_manual_recomputation(fairness_run):
    db, out = fairness_run
    segments = pd.read_csv(out / "tables" / "fairness_segments.csv")
    performance = pd.read_csv(out / "tables" / "phase4_summary.csv").set_index("policy")
    threshold = float(performance.loc["combined", "validation_threshold"])
    floor = 500.0

    with sqlite3.connect(db) as conn:
        frame = pd.read_sql_query(
            """SELECT v.trans_num, v.amt, v.is_fraud, v.age_band, s.score
               FROM v_txn v JOIN model_scores s ON s.trans_num = v.trans_num
               WHERE s.model = 'hist_gradient_boosting' AND s.split = 'test'""", conn)
    frame["declined"] = (frame["score"] >= threshold) | (frame["amt"] >= floor)
    fraud = frame["is_fraud"] == 1
    book = 100.0 * (frame["declined"] & ~fraud).sum() / (~fraud).sum()

    chosen = segments[(segments["policy"] == "combined")
                      & (segments["dimension"] == "age_band")].set_index("segment")
    for segment, part in frame.groupby("age_band"):
        row = chosen.loc[segment]
        false = int((part["declined"] & (part["is_fraud"] == 0)).sum())
        rate = 100.0 * false / int((part["is_fraud"] == 0).sum())
        assert row["n"] == len(part)
        assert row["false_declines"] == false
        assert row["false_decline_rate_pct"] == pytest.approx(rate, abs=1e-3)
        assert row["fdr_index"] == pytest.approx(rate / book, abs=1e-3)
        assert row["false_decline_low_pct"] <= row["false_decline_rate_pct"]
        assert row["false_decline_high_pct"] >= row["false_decline_rate_pct"]


def test_size_floor_and_flag_only_apply_to_ranked_groups(fairness_run):
    _, out = fairness_run
    segments = pd.read_csv(out / "tables" / "fairness_segments.csv")
    for policy, group in segments.groupby("policy"):
        assert group["flag"].sum() == int((group["size_ok"]
                                           & (group["fdr_index"] > 1.25)).sum())
        assert group.loc[~group["size_ok"], "rank"].isna().all()
        ranked = group[group["size_ok"]]
        for dimension, part in ranked.groupby("dimension"):
            assert part["rank"].tolist() == list(range(1, part["rank"].size + 1))
            ordered = part.sort_values("rank")
            assert ordered["fdr_index"].is_monotonic_decreasing


def test_summary_counts_match_the_segment_rows(fairness_run):
    _, out = fairness_run
    segments = pd.read_csv(out / "tables" / "fairness_segments.csv")
    summary = pd.read_csv(out / "tables" / "fairness_summary.csv")
    for _, row in summary.iterrows():
        group = segments[(segments["policy"] == row["policy"])
                         & (segments["dimension"] == row["dimension"])]
        assert int(row["segments"]) == len(group)
        assert int(row["size_ok_segments"]) == int(group["size_ok"].sum())
        assert int(row["flagged_segments"]) == int(group["flag"].sum())
    for _, group in summary.groupby("policy"):
        assert group["rows"].nunique() == 1


def test_age_sensitivity_changes_the_denominator():
    frame = pd.DataFrame({
        "amt": [100.0, 10.0, 100.0, 100.0],
        "is_fraud": [0, 0, 1, 0],
        "age": [16.0, 20.0, 30.0, 40.0],
        "age_band": ["01 <25", "01 <25", "02 25-34", "03 35-44"],
        "score": [0.9, 0.1, 0.9, 0.9],
    })
    ages = fairness.age_sensitivity(frame, "combined", threshold=0.5,
                                    amount_floor=500.0, min_age=18, index_flag=1.25)
    all_ages = ages[ages["variant"] == "all ages"].iloc[0]
    adults = ages[ages["variant"] == "18 and over"].iloc[0]
    assert all_ages["n"] == 2
    assert adults["n"] == 1
    assert all_ages["book_fdr_pct"] == pytest.approx(66.667, abs=1e-3)
    assert adults["book_fdr_pct"] == pytest.approx(50.0, abs=1e-3)
    assert all_ages["under25_false_decline_rate_pct"] == pytest.approx(50.0, abs=1e-3)
    assert adults["under25_false_decline_rate_pct"] == pytest.approx(0.0, abs=1e-3)
    assert all_ages["under25_index"] == pytest.approx(0.75, abs=1e-3)
    assert adults["under25_index"] == pytest.approx(0.0, abs=1e-3)


def test_memo_states_the_dimensions_and_the_proxy_limit(fairness_run):
    _, out = fairness_run
    memo = (out / "fairness_memo.md").read_text(encoding="utf-8")
    for label in ("Cardholder age", "City size", "State"):
        assert label in memo
    assert "no protected attribute" in memo
    assert "not a fair-lending" in memo
    assert "False-decline cost is modelled" in memo
    assert "nan" not in memo.lower()
