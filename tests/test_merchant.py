"""
Merchant target-encoding tests.

The tests pin the leakage rules before they check the result. The encoding for a
row may only see labels from earlier rows (fit) or from the fit block (validation)
or from fit plus validation (test). The fixture has a single merchant, so the
behaviour of expanding and aggregate rates is checked on small hand-built frames.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import merchant  # noqa: E402


@pytest.fixture(scope="module")
def merchant_run(model_ready, tmp_path_factory):
    db, _ = model_ready
    out = tmp_path_factory.mktemp("merchant")
    (out / "tables").mkdir(parents=True, exist_ok=True)
    result = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "merchant.py"),
         "--db", str(db), "--out", str(out)],
        cwd=ROOT, capture_output=True, text=True,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    return out


def _frame(rows: list[tuple]) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=["merchant", "ts", "is_fraud"])


def test_expanding_rate_never_reads_its_own_label_or_a_later_row():
    frame = _frame([
        ("A", "2020-01-01 00:00:00", 0),
        ("A", "2020-01-01 01:00:00", 0),
        ("A", "2020-01-01 02:00:00", 1),
        ("A", "2020-01-01 03:00:00", 0),
    ])
    global_rate = 0.25
    rate = merchant.expanding_rate(frame, prior_strength=2.0, global_rate=global_rate)
    expected = [(0 + 2 * 0.25) / 2, (0 + 0.5) / 3, (0 + 0.5) / 4, (1 + 0.5) / 5]
    assert rate.tolist() == pytest.approx(expected)
    # A row with one earlier fraud and two earlier legitimate rows sits below the
    # raw earlier rate only because of the smoothing.
    assert rate.iloc[3] < (1 / 3)


def test_aggregate_rate_gives_an_unseen_merchant_the_book_rate():
    stats = pd.DataFrame({"n": [10.0], "fraud": [2.0]}, index=["A"])
    result = merchant.aggregate_rate(stats, pd.Series(["A", "unseen"]),
                                     prior_strength=0.0, global_rate=0.05)
    assert result.iloc[0] == pytest.approx(0.2)
    assert result.iloc[1] == pytest.approx(0.05)


def test_smoothing_pulls_a_thin_merchant_further_toward_the_book_rate():
    stats = pd.DataFrame({"n": [5.0, 500.0], "fraud": [0.0, 0.0]}, index=["thin", "thick"])
    result = merchant.aggregate_rate(stats, pd.Series(["thin", "thick"],
                                                       index=["thin", "thick"]),
                                     prior_strength=100.0, global_rate=0.04)
    # Both observed rates are zero, so smoothing moves them up toward 0.04 and
    # leaves the thinner merchant closer to it.
    assert 0.04 > result.loc["thin"] > result.loc["thick"]
    assert abs(0.04 - result.loc["thin"]) < abs(0.04 - result.loc["thick"])
    assert result.loc["thin"] == pytest.approx((0 + 100 * 0.04) / 105)
    assert result.loc["thick"] == pytest.approx((0 + 100 * 0.04) / 600)


def test_merchant_outputs_cover_the_table_and_the_decision(merchant_run):
    out = merchant_run
    summary = pd.read_csv(out / "tables" / "merchant_summary.csv")
    encoding = pd.read_csv(out / "tables" / "merchant_encoding.csv")
    decision = pd.read_csv(out / "tables" / "merchant_decision.csv")
    assert set(summary["model"]) == {"base", "candidate"}
    assert set(summary["split"]) == {"validation", "test"}
    assert len(summary) == 4
    assert len(decision) == 1
    assert decision.iloc[0]["decision"] in {"adopt the encoding",
                                            "keep it out of the model"}
    assert encoding["size_ok"].eq(encoding["n_test"] >= 200).all()
    assert encoding["rank"].tolist() == list(range(1, len(encoding) + 1))
    assert (out / "figures" / "fig14_merchant.png").exists()
    memo = (out / "merchant_memo.md").read_text(encoding="utf-8")
    assert "Merchant identity as a target encoding" in memo
    assert "no test label is used" in memo


def test_bootstrap_record_has_the_interval_the_decision_reads(merchant_run):
    out = merchant_run
    delta = pd.read_csv(out / "tables" / "merchant_bootstrap.csv").iloc[0]
    decision = pd.read_csv(out / "tables" / "merchant_decision.csv").iloc[0]
    assert int(delta["iterations"]) == 200
    assert delta["low"] <= delta["delta_ap"] <= delta["high"]
    assert decision["bootstrap_mean_ap"] == delta["delta_ap"]
    assert decision["bootstrap_low"] == delta["low"]
    assert decision["bootstrap_high"] == delta["high"]
    summary = pd.read_csv(out / "tables" / "merchant_summary.csv")
    point = (float(summary[(summary["model"] == "candidate")
                           & (summary["split"] == "validation")]["average_precision"].iloc[0])
             - float(summary[(summary["model"] == "base")
                             & (summary["split"] == "validation")]["average_precision"].iloc[0]))
    assert decision["validation_delta_ap"] == pytest.approx(point, abs=0.0001)
    adopted = decision["decision"] == "adopt the encoding"
    assert adopted == (decision["validation_delta_ap"] >= 0.002 and delta["low"] > 0)
