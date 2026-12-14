"""
Model tests: threshold choice, dollar arithmetic, and one end-to-end run.

The end-to-end test builds a small database with a non-empty fit, validation and
test block, so the threshold really is chosen on validation and applied to test.
"""

from __future__ import annotations

import sqlite3
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn import __version__ as SKLEARN_VERSION

from scripts.model import blocks, load_frame, load_params, metrics, threshold_at_fdr

ROOT = Path(__file__).resolve().parents[1]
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


def test_every_test_row_has_a_score(model_ready):
    db, _ = model_ready
    with sqlite3.connect(db) as conn:
        txns = conn.execute(
            "SELECT COUNT(*) FROM transactions WHERE split = 'test'").fetchone()[0]
        for model in ("logistic_regression", "hist_gradient_boosting"):
            scores = conn.execute(
                "SELECT COUNT(*) FROM model_scores WHERE model = ? AND split = 'test'",
                (model,)).fetchone()[0]
            assert scores == txns


def test_threshold_is_set_on_validation(model_ready):
    _, out = model_ready
    perf = pd.read_csv(out / "tables" / "model_performance.csv")
    validation = perf[perf["period"] == "validation"]
    assert not validation.empty
    for _, row in validation.iterrows():
        if row["model"] == "rule_policy":
            continue
        assert row["false_decline_rate_pct"] == pytest.approx(1.0, abs=0.35)


def test_performance_columns_are_consistent(model_ready):
    _, out = model_ready
    perf = pd.read_csv(out / "tables" / "model_performance.csv")
    frame = perf[perf["model"] != "rule_policy"]
    assert ((frame["fraud_caught_pct"] >= 0) & (frame["fraud_caught_pct"] <= 100)).all()
    assert ((frame["false_decline_rate_pct"] >= 0) & (frame["false_decline_rate_pct"] <= 100)).all()
    assert (frame["net_savings_usd"]
            - (frame["fraud_loss_avoided_usd"] - frame["false_decline_cost_usd"])).abs().max() < 0.01


def test_model_artifacts_are_saved_next_to_the_database(model_ready):
    db, _ = model_ready
    params = load_params(ROOT / "config" / "params.yaml")
    for name in ("logistic_regression", "hist_gradient_boosting"):
        path = db.parent / "models" / f"{name}.joblib"
        assert path.exists()
        artifact = joblib.load(path)
        assert artifact["model_name"] == name
        assert artifact["sklearn_version"] == SKLEARN_VERSION
        assert artifact["features"] == params["model"]["features"]
        assert artifact["categorical"] == params["model"]["categorical"]
        assert artifact["fit_rows"] > 0

    artifact = joblib.load(db.parent / "models" / "hist_gradient_boosting.joblib")
    frame = blocks(load_frame(db, params))["test"]
    scores = artifact["pipeline"].predict_proba(frame[artifact["features"]])[:, 1]
    with sqlite3.connect(db) as conn:
        stored = pd.read_sql_query(
            "SELECT trans_num, score FROM model_scores "
            "WHERE model = 'hist_gradient_boosting' AND split = 'test'", conn)
    joined = pd.DataFrame({"trans_num": frame["trans_num"].to_numpy(),
                           "replay": scores}).merge(stored, on="trans_num")
    assert len(joined) == len(stored)
    assert (joined["replay"] - joined["score"]).abs().max() < 1e-9
