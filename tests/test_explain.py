"""
Explanation tests.

The path method is checked against the model's own raw score, including rows with
missing values, because the credit has to add up before any reason is shown. The
family grouping and the reason table are checked on crafted inputs whose answer
can be written by hand. Last, the script is run on the fixture database and its
two tables are cross-checked against the scores.
"""

from __future__ import annotations

import sqlite3
import subprocess
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import HistGradientBoostingClassifier

ROOT = Path(__file__).resolve().parents[1]
from scripts import explain


@pytest.fixture(scope="module")
def explain_run(model_ready):
    db, out = model_ready
    for script in ("report.py", "threshold.py", "explain.py"):
        result = subprocess.run(
            [sys.executable, "-m", f"scripts.{Path(script).stem}", "--db", str(db), "--out", str(out)],
            cwd=ROOT, capture_output=True, text=True,
        )
        assert result.returncode == 0, result.stdout + result.stderr
    return db, out


def _small_model():
    rng = np.random.default_rng(5)
    X = pd.DataFrame({
        "a": rng.normal(size=200),
        "b": rng.integers(0, 4, size=200).astype(float),
        "c": rng.normal(size=200),
    })
    X.loc[rng.choice(200, size=15, replace=False), "c"] = np.nan
    y = ((X["a"] > 0.5) | (X["b"] == 2)).astype(int)
    model = HistGradientBoostingClassifier(max_iter=20, random_state=0)
    model.fit(X, y)
    return model, X


def test_path_contributions_add_up_to_the_raw_score():
    model, X = _small_model()
    contributions, base = explain.path_contributions(model, X.to_numpy())
    raw = model.decision_function(X.to_numpy())
    assert np.abs(contributions.sum(axis=1) + base - raw).max() < 1e-6


def test_path_contributions_treat_missing_values_as_the_model_does():
    model, X = _small_model()
    missing = X["c"].isna()
    assert missing.sum() > 0
    contributions, base = explain.path_contributions(model, X.to_numpy())
    raw = model.decision_function(X.to_numpy())
    gap = np.abs(contributions.sum(axis=1) + base - raw)
    assert gap[missing.to_numpy()].max() < 1e-6


def test_family_matrix_sums_the_columns_of_each_family():
    names = ["amt", "log_amt", "amt_ratio", "category_shopping_net", "age"]
    values = np.array([[1.0, 2.0, 3.0, 4.0, 5.0],
                       [-1.0, 1.0, 0.0, 2.0, 0.0]])
    grouped, families = explain.family_matrix(values, names, ["category"])
    assert families == list(explain.FAMILIES)
    amount = families.index("amount")
    category = families.index("merchant category")
    age = families.index("cardholder age")
    assert grouped[:, amount].tolist() == [6.0, 0.0]
    assert grouped[:, category].tolist() == [4.0, 2.0]
    assert grouped[:, age].tolist() == [5.0, 0.0]


def test_reason_table_orders_positive_contributions_and_leaves_gaps_blank():
    frame = pd.DataFrame({
        "trans_num": ["t1", "t2"],
        "ts": ["2020-01-01 00:00:00", "2020-01-02 00:00:00"],
        "amt": [10.0, 20.0],
        "category": ["misc_net", "travel"],
        "hour": [3, 14],
        "merch_km_from_home": [5.0, 6.0],
        "spend_last_24h": [7.0, 8.0],
        "txn_last_24h": [1, 2],
        "city_pop": [1000, 2000],
        "age": [30, 40],
    })
    values = np.zeros((2, len(explain.FAMILIES)))
    values[0, explain_family("amount")] = 2.0
    values[0, explain_family("cardholder age")] = 1.0
    values[0, explain_family("geography")] = -5.0
    values[1, explain_family("cardholder age")] = 3.0
    scores = np.array([0.02, 0.5])
    table = explain.reason_table(frame, values, list(explain.FAMILIES), scores, 0.0098)
    assert table.loc[0, "top_reason_family"] == "amount"
    assert table.loc[0, "reason_2"] == "age 30"
    assert table.loc[0, "reason_3"] == ""
    assert table.loc[1, "top_reason_family"] == "cardholder age"
    assert table.loc[1, "reason_2"] == ""
    assert table.loc[0, "reason_text"] == "amount $10; age 30"


def explain_family(label: str) -> int:
    return list(explain.FAMILIES).index(label)


def test_permutation_table_reports_every_family_and_a_positive_leader():
    rng = np.random.default_rng(9)
    frame = pd.DataFrame({
        "is_fraud": (rng.random(300) < 0.2).astype(int),
        "amt": rng.gamma(2.0, 40.0, 300),
        "log_amt": rng.normal(size=300),
        "amt_ratio": rng.random(300),
        "category": rng.choice(["a", "b", "c"], 300),
        "hour": rng.integers(0, 24, 300),
        "dow": rng.integers(0, 7, 300),
        "is_night": rng.integers(0, 2, 300),
        "txn_last_1h": rng.integers(0, 4, 300),
        "txn_last_24h": rng.integers(0, 8, 300),
        "n_prior": rng.integers(0, 40, 300),
        "secs_since_last": rng.random(300) * 1000,
        "spend_last_24h": rng.random(300) * 500,
        "merch_km_from_home": rng.random(300) * 100,
        "city_pop": rng.integers(1000, 100000, 300),
        "city_size_band": rng.choice(["01 <10k", "02 10k-50k"], 300),
        "age": rng.integers(18, 80, 300).astype(float),
    })
    features = [column for column in frame.columns if column != "is_fraud"]
    from sklearn.pipeline import Pipeline
    from sklearn.compose import ColumnTransformer
    from sklearn.preprocessing import OneHotEncoder

    categorical = ["category", "city_size_band"]
    numeric = [column for column in features if column not in categorical]
    pipeline = Pipeline([
        ("prep", ColumnTransformer([
            ("num", "passthrough", numeric),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical),
        ])),
        ("clf", HistGradientBoostingClassifier(max_iter=15, random_state=0)),
    ]).fit(frame[features], frame["is_fraud"])
    table = explain.permutation_table(pipeline, frame, features, seed=0, repeats=2)
    assert len(table) == len(explain.FAMILIES)
    assert table["mean_drop_ap"].notna().all()
    assert table["rank"].tolist() == list(range(1, len(table) + 1))
    assert table["share_pct"].sum() == pytest.approx(100.0, abs=0.2)


def test_explain_run_writes_tables_that_match_the_declines(explain_run):
    db, out = explain_run
    global_frame = pd.read_csv(out / "tables" / "explain_global.csv")
    reasons = pd.read_csv(out / "tables" / "decline_reasons.csv")
    assert len(global_frame) == len(explain.FAMILIES)
    assert {"reason_family", "mean_drop_ap", "share_pct"} <= set(global_frame.columns)
    with sqlite3.connect(db) as conn:
        test = pd.read_sql_query(
            "SELECT s.trans_num, t.amt, s.score FROM model_scores AS s "
            "JOIN transactions AS t USING (trans_num) "
            "WHERE s.split = 'test' AND s.model = 'hist_gradient_boosting'", conn)
    threshold = float(pd.read_csv(out / "tables" / "phase4_summary.csv")
                      .set_index("policy").loc["combined", "validation_threshold"])
    expected = ((test["score"] >= threshold) | (test["amt"] >= 500.0)).sum()
    assert len(reasons) == expected
    assert set(reasons["trans_num"]) == set(
        test.loc[(test["score"] >= threshold) | (test["amt"] >= 500.0), "trans_num"])
    assert reasons["top_reason_family"].notna().all()
    memo = (out / "explain_memo.md").read_text(encoding="utf-8")
    assert "Additivity check" in memo
    assert "serialized artifact" in memo
    assert "\u2014" not in memo


def test_explain_refuses_an_artifact_from_another_scikit_learn_version(
        explain_run, tmp_path):
    db, out = explain_run
    artifact = joblib.load(db.parent / "models" / "hist_gradient_boosting.joblib")
    artifact["sklearn_version"] = "0.0.0"
    bad = tmp_path / "old.joblib"
    joblib.dump(artifact, bad)
    result = subprocess.run(
        [sys.executable, "-m", "scripts.explain", "--db", str(db),
         "--out", str(out), "--model", str(bad)],
        cwd=ROOT, capture_output=True, text=True,
    )
    assert result.returncode != 0
    assert "scikit-learn 0.0.0" in result.stdout + result.stderr


def test_explain_refuses_a_missing_artifact(explain_run, tmp_path):
    db, out = explain_run
    result = subprocess.run(
        [sys.executable, "-m", "scripts.explain", "--db", str(db), "--out", str(out),
         "--model", str(tmp_path / "missing.joblib")],
        cwd=ROOT, capture_output=True, text=True,
    )
    assert result.returncode != 0
    assert "No model artifact" in result.stdout + result.stderr
