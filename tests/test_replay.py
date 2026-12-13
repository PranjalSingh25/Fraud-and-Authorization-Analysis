"""
Decision replay tests.

The fingerprint and the decision hash are checked on crafted inputs, then the
registry is exercised through a version bump and a rollback. Last, the script is
run on the fixture database: every policy is replayed and reconciled against the
Phase 4 summary, and a second run must not add a version.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import replay  # noqa: E402


def spec(threshold: float = 0.01, floor: float = 500.0) -> dict:
    return {
        "policy": "combined",
        "model": "hist_gradient_boosting",
        "threshold": threshold,
        "amount_floor_usd": floor,
        "costs": {"fraud_loss_share_of_amt": 1.0, "recovery_rate": 0.0,
                  "false_decline_margin_pct": 0.018, "false_decline_friction_usd": 4.0},
        "features": ["amt", "hour", "category"],
    }


def metrics(declines: int = 3, net: float = 100.0) -> dict:
    return {"rows": 10, "declines": declines, "fraud_caught": 1,
            "false_declines": declines - 1, "net_savings_usd": net}


def test_fingerprint_is_stable_until_a_recorded_field_changes():
    base = replay.fingerprint(spec())
    assert base == replay.fingerprint(spec())
    assert base != replay.fingerprint(spec(threshold=0.0101))
    assert base != replay.fingerprint(spec(floor=0.0))
    changed = spec()
    changed["costs"]["false_decline_friction_usd"] = 5.0
    assert base != replay.fingerprint(changed)
    changed = spec()
    changed["features"] = list(reversed(changed["features"]))
    assert base != replay.fingerprint(changed)


def test_combined_spec_uses_the_amount_floor_and_model_only_does_not():
    summary = pd.DataFrame(
        {"validation_threshold": {"combined": 0.01, "model_cost_optimal": 0.02}},
        index=["combined", "model_cost_optimal"])
    params = {"rules": {"amount_usd": 500}, "costs": spec()["costs"],
              "model": {"features": ["amt"]}}
    combined = replay.policy_spec("combined", summary, params)
    model = replay.policy_spec("model_cost_optimal", summary, params)
    assert combined["amount_floor_usd"] == 500.0
    assert model["amount_floor_usd"] == 0.0
    assert combined["threshold"] == 0.01
    assert model["threshold"] == 0.02


def test_replay_flags_scores_or_amounts_over_the_line():
    frame = pd.DataFrame({"score": [0.005, 0.02, 0.001, 0.004],
                          "amt": [10.0, 20.0, 700.0, 100.0]})
    assert replay.replay(frame, spec()).tolist() == [False, True, True, False]
    assert replay.replay(frame, spec(floor=0.0)).tolist() == [False, True, False, False]


def test_decision_hash_ignores_row_order_and_changes_with_a_flip():
    frame = pd.DataFrame({"trans_num": ["a", "b", "c"]})
    first = replay.decision_hash(frame, np.array([True, False, True]))
    shuffled = frame.iloc[[2, 0, 1]].reset_index(drop=True)
    assert first == replay.decision_hash(shuffled, np.array([True, True, False]))
    assert first != replay.decision_hash(frame, np.array([True, False, False]))
    assert len(first) == 64


def test_registry_versions_a_change_and_reactivates_a_rollback():
    registry = replay.empty_registry()
    original = spec()
    registry = replay.record(registry, original, metrics(), "hash-a", "2026-01-01T00:00:00Z")
    assert len(registry) == 1
    assert registry.loc[0, "version"] == "v1"
    assert registry.loc[0, "status"] == "active"
    assert json.loads(registry.loc[0, "costs"])["recovery_rate"] == 0.0

    registry = replay.record(registry, original, metrics(4), "hash-a", "2026-01-02T00:00:00Z")
    assert len(registry) == 1
    assert registry.loc[0, "declines"] == 3  # the recorded metrics are not rewritten

    changed = spec(threshold=0.02)
    registry = replay.record(registry, changed, metrics(5, 90.0), "hash-b", "2026-01-03T00:00:00Z")
    assert len(registry) == 2
    assert registry.loc[0, "status"] == "superseded"
    assert registry.loc[1, "version"] == "v2"
    assert registry.loc[1, "status"] == "active"

    registry = replay.record(registry, original, metrics(6), "hash-a", "2026-01-04T00:00:00Z")
    assert len(registry) == 2
    assert registry.loc[0, "status"] == "active"
    assert registry.loc[1, "status"] == "superseded"


@pytest.fixture(scope="module")
def replay_run(model_ready):
    db, out = model_ready
    for script in ("report.py", "threshold.py", "replay.py"):
        result = subprocess.run(
            [sys.executable, str(ROOT / "scripts" / script), "--db", str(db), "--out", str(out)],
            cwd=ROOT, capture_output=True, text=True,
        )
        assert result.returncode == 0, result.stdout + result.stderr
    return db, out


def test_replay_run_reconciles_and_a_second_run_adds_no_version(replay_run):
    db, out = replay_run
    audit = pd.read_csv(out / "tables" / "replay_audit.csv")
    registry = pd.read_csv(out / "tables" / "policy_registry.csv")
    summary = pd.read_csv(out / "tables" / "phase4_summary.csv").set_index("policy")
    assert len(audit) == 3
    assert registry["status"].eq("active").all()
    for row in audit.itertuples():
        assert row.declines == int(summary.loc[row.policy, "test_declines"])
        assert row.fraud_caught == int(summary.loc[row.policy, "test_fraud_caught"])
        assert row.net_savings_usd == pytest.approx(
            float(summary.loc[row.policy, "test_net_savings_usd"]), abs=0.02)
        assert len(row.decision_hash) == 64
        assert len(row.fingerprint) == 64

    result = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "replay.py"), "--db", str(db), "--out", str(out)],
        cwd=ROOT, capture_output=True, text=True,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    again = pd.read_csv(out / "tables" / "policy_registry.csv")
    assert len(again) == len(registry)
    assert (out / "replay_memo.md").exists()
    assert (out / "figures" / "fig13_replay.png").exists()
