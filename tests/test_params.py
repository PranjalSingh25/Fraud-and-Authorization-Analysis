"""Config is the contract: the keys scripts read must exist and stay sane."""

from pathlib import Path

import pytest
import yaml

PARAMS = Path(__file__).resolve().parents[1] / "config" / "params.yaml"


@pytest.fixture(scope="module")
def params() -> dict:
    return yaml.safe_load(PARAMS.read_text(encoding="utf-8"))


def test_top_level_sections(params):
    for key in ("project", "data", "split", "costs", "decisions", "model"):
        assert key in params, f"missing section: {key}"


def test_split_is_ordered_and_contiguous(params):
    split = params["split"]
    assert split["train_end"] < split["valid_start"]
    assert split["valid_end"] <= split["test_start"]
    assert split["train_end"] == "2020-03-31"
    # Observed boundary: the training file ends 2020-06-21 12:13, the test file
    # starts 2020-06-21 12:14. The dataset description says July; the data wins.
    assert split["test_start"] == "2020-06-21"


def test_costs_are_declared_as_assumptions(params):
    costs = params["costs"]
    assert 0 <= costs["recovery_rate"] <= 1
    assert 0 < costs["false_decline_margin_pct"] < 0.2
    assert costs["false_decline_friction_usd"] >= 0
    assert "assumption" in costs["notes"].lower()


def test_thresholds_in_range(params):
    decisions = params["decisions"]
    assert 0 < decisions["model_threshold"] < 1
    assert 0 < decisions["target_false_decline_rate"] < 0.1


def test_hash_salt_present(params):
    assert params["data"]["hash_salt"]
