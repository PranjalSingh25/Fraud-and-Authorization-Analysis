"""
Threshold tests: dollar optimum, bootstrap, and the guarantee that the test file
never influences the threshold.

The leakage test reverses the test scores in a copy of the database and checks
that every validation threshold is unchanged, while the test result moves.
"""

from __future__ import annotations

import shutil
import sqlite3
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from threshold import (best_threshold, bootstrap_ci, combined_threshold,  # noqa: E402
                       contributions, evaluate, load_model_frame, load_params)

BASE_COSTS = {"fraud_loss_share_of_amt": 1.0, "recovery_rate": 0.0,
              "false_decline_margin_pct": 0.018, "false_decline_friction_usd": 4.0}


def test_best_threshold_picks_the_profitable_cut():
    y = np.array([1, 0, 0])
    score = np.array([0.9, 0.8, 0.1])
    amt = np.array([100.0, 10.0, 10.0])
    threshold, net = best_threshold(y, score, amt, BASE_COSTS)
    assert threshold == pytest.approx(0.9)
    assert net == pytest.approx(100.0)  # the good-ticket cost is not worth paying


def test_best_threshold_declines_nothing_when_no_cut_pays():
    y = np.array([0, 0, 0])
    score = np.array([0.9, 0.5, 0.1])
    amt = np.array([10.0, 10.0, 10.0])
    threshold, net = best_threshold(y, score, amt, BASE_COSTS)
    assert threshold > score.max()
    assert net == 0.0


def test_combined_threshold_keeps_a_fraud_below_the_score_cut():
    frame = pd.DataFrame({
        "score": [0.01, 0.02, 0.90, 0.95],
        "amt": [600.0, 20.0, 30.0, 900.0],
        "is_fraud": [1, 0, 0, 1],
        "card_id": ["a", "b", "c", "d"],
    })
    threshold, net = combined_threshold(frame, BASE_COSTS, 500.0)
    flag = (frame["score"] >= threshold) | (frame["amt"] >= 500.0)
    # Both remaining rows are legitimate, so the score cut should decline
    # neither; the amount floor still catches the two frauds.
    assert flag.tolist() == [True, False, False, True]
    assert evaluate(frame, flag, BASE_COSTS)["fraud_caught"] == 2
    assert net == pytest.approx(evaluate(frame, flag, BASE_COSTS)["net_savings_usd"])


def test_evaluate_identities():
    frame = pd.DataFrame({"is_fraud": [1, 1, 0, 0], "amt": [100.0, 50.0, 10.0, 20.0]})
    result = evaluate(frame, np.array([True, False, True, False]), BASE_COSTS)
    assert result["declines"] == result["fraud_caught"] + result["false_declines"]
    assert result["net_savings_usd"] == pytest.approx(
        result["fraud_loss_avoided_usd"] - result["false_decline_cost_usd"])
    assert result["false_decline_cost_usd"] == pytest.approx(10 * 0.018 + 4)


def test_bootstrap_of_equal_cards_is_degenerate():
    frame = pd.DataFrame({
        "is_fraud": [1] * 5, "amt": [100.0] * 5, "card_id": [f"c{i}" for i in range(5)],
    })
    values = contributions(frame, np.ones(5, dtype=bool), BASE_COSTS)
    total, low, high = bootstrap_ci(frame, np.ones(5, dtype=bool), BASE_COSTS, 200)
    assert values.sum() == pytest.approx(500.0)
    assert total == pytest.approx(500.0)
    assert low == pytest.approx(500.0) and high == pytest.approx(500.0)


@pytest.fixture(scope="module")
def phase4(model_ready, tmp_path_factory):
    db, _ = model_ready
    out = tmp_path_factory.mktemp("phase4")
    result = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "threshold.py"),
         "--db", str(db), "--out", str(out)],
        cwd=ROOT, capture_output=True, text=True,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    return db, out


def test_summary_covers_four_policies_with_intervals(phase4):
    _, out = phase4
    summary = pd.read_csv(out / "tables" / "phase4_summary.csv").set_index("policy")
    assert set(summary.index) == {
        "rule_policy", "model_fixed_fdr", "model_cost_optimal", "combined"}
    assert (summary["bootstrap_low_usd"] <= summary["bootstrap_high_usd"]).all()
    for policy in ("model_fixed_fdr", "model_cost_optimal", "combined"):
        assert np.isfinite(summary.loc[policy, "validation_threshold"])
    assert pd.isna(summary.loc["rule_policy", "validation_threshold"])


def test_cost_threshold_is_the_validation_optimum(phase4):
    db, out = phase4
    summary = pd.read_csv(out / "tables" / "phase4_summary.csv").set_index("policy")
    threshold = float(summary.loc["model_cost_optimal", "validation_threshold"])
    assert threshold > 0

    params = load_params(ROOT / "config" / "params.yaml")
    with sqlite3.connect(db) as conn:
        frame = load_model_frame(conn, params)
    validation = frame[frame["block"] == "validation"]
    net = evaluate(validation, validation["score"].to_numpy() >= threshold,
                   params["costs"])["net_savings_usd"]
    for factor in (0.5, 1.5):
        other = evaluate(validation, validation["score"].to_numpy() >= threshold * factor,
                         params["costs"])["net_savings_usd"]
        assert net >= other - 1e-6


def test_sensitivity_covers_every_scenario(phase4):
    _, out = phase4
    table = pd.read_csv(out / "tables" / "cost_sensitivity.csv")
    params = load_params(ROOT / "config" / "params.yaml")
    assert set(table["scenario"]) == {s["name"] for s in params["sensitivity"]}
    assert set(table["policy"]) == {
        "rule_policy", "model_fixed_fdr", "model_cost_optimal", "combined"}
    assert len(table) == len(params["sensitivity"]) * 4


def test_thresholds_do_not_use_test_scores(phase4, tmp_path):
    db, out = phase4
    before = pd.read_csv(out / "tables" / "phase4_summary.csv").set_index("policy")

    copy = tmp_path / "fraud.db"
    shutil.copyfile(db, copy)
    with sqlite3.connect(copy) as conn:
        rows = conn.execute(
            "SELECT rowid, score FROM model_scores "
            "WHERE model = 'hist_gradient_boosting' AND split = 'test' ORDER BY rowid"
        ).fetchall()
        reversed_scores = [score for _, score in reversed(rows)]
        conn.executemany("UPDATE model_scores SET score = ? WHERE rowid = ?",
                         [(score, rowid) for (rowid, _), score in zip(rows, reversed_scores)])
        conn.commit()

    second = tmp_path / "out"
    result = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "threshold.py"),
         "--db", str(copy), "--out", str(second)],
        cwd=ROOT, capture_output=True, text=True,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    after = pd.read_csv(second / "tables" / "phase4_summary.csv").set_index("policy")

    for policy in ("model_fixed_fdr", "model_cost_optimal", "combined"):
        assert (after.loc[policy, "validation_threshold"]
                == pytest.approx(before.loc[policy, "validation_threshold"]))
    assert (after.loc["model_cost_optimal", "test_net_savings_usd"]
            != pytest.approx(before.loc["model_cost_optimal", "test_net_savings_usd"]))
