"""
Shared fixtures: a tiny, deterministic stand-in for the Kaggle files.

The real data never enters the test run. The fixture has the same columns, the
same PII, and both date periods, so the loader, the SQL checks and the segment
logic can all be exercised in a second.
"""

from __future__ import annotations

import calendar
import sqlite3
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]

CATEGORIES = ["grocery_pos", "shopping_net", "misc_net", "gas_transport",
              "entertainment", "food_dining"]
STATES = ["CA", "TX", "NY", "FL", "OH", "WA"]
MERCHANTS = [f"fraud_{s}_Merchant_{i}" for i, s in enumerate(STATES)]


def _build_frame(rng: np.random.Generator, start: str, periods: int,
                 prefix: str) -> pd.DataFrame:
    dates = pd.date_range(start, periods=periods, freq="6h")
    cards = rng.choice([4_000_000_000_000_000 + i for i in range(12)], size=periods)
    categories = rng.choice(CATEGORIES, size=periods)
    amounts = np.round(rng.gamma(2.0, 35.0, size=periods) + 3.0, 2)

    # Fraud is planted where the later phases expect to find it: online
    # categories, overnight, larger tickets. Rate stays ~4% in the fixture.
    night = dates.hour.isin([0, 1, 2, 3, 22, 23])
    online = pd.Series(categories).str.endswith("_net").to_numpy()
    score = 0.6 * online + 1.0 * night + 0.4 * (amounts > 120)
    fraud = (rng.random(periods) < 0.02 + 0.30 * score).astype(int)

    return pd.DataFrame({
        "Unnamed: 0": np.arange(periods),
        "trans_date_trans_time": dates.strftime("%Y-%m-%d %H:%M:%S"),
        "cc_num": cards,
        "merchant": rng.choice(MERCHANTS, size=periods),
        "category": categories,
        "amt": amounts,
        "first": "Test",
        "last": "Cardholder",
        "gender": rng.choice(["M", "F"], size=periods),
        "street": "1 Example Street",
        "city": rng.choice(["Springfield", "Riverside"], size=periods),
        "state": rng.choice(STATES, size=periods),
        "zip": 12345,
        "lat": 37.0 + rng.normal(0, 1.5, size=periods),
        "long": -95.0 + rng.normal(0, 1.5, size=periods),
        "city_pop": rng.integers(5_000, 900_000, size=periods),
        "job": "Analyst",
        "dob": pd.Timestamp("1990-01-01") - pd.to_timedelta(
            rng.integers(7000, 15000, size=periods), unit="D"),
        "trans_num": [f"{prefix}{i:06d}" for i in range(periods)],
        "unix_time": [calendar.timegm(t.timetuple()) for t in dates],
        "merch_lat": 37.0 + rng.normal(0, 2.0, size=periods),
        "merch_long": -95.0 + rng.normal(0, 2.0, size=periods),
        "is_fraud": fraud,
    })


@pytest.fixture(scope="session")
def fixture_files(tmp_path_factory) -> dict[str, Path]:
    """Two CSVs shaped like fraudTrain.csv and fraudTest.csv, split on 2020-07-01."""
    base = tmp_path_factory.mktemp("raw")
    rng = np.random.default_rng(7)
    train = _build_frame(rng, "2019-03-01", 160, "TR")
    test = _build_frame(rng, "2020-08-01", 60, "TE")
    train.to_csv(base / "fraudTrain_fixture.csv", index=False)
    test.to_csv(base / "fraudTest_fixture.csv", index=False)
    return {"train": base / "fraudTrain_fixture.csv",
            "test": base / "fraudTest_fixture.csv", "dir": base}


@pytest.fixture(scope="session")
def fixture_db(fixture_files, tmp_path_factory) -> Path:
    """Load the fixture through the real loader, exactly as run_all.py does."""
    db = tmp_path_factory.mktemp("db") / "fraud.db"
    result = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "load_data.py"),
         "--train", str(fixture_files["train"]),
         "--test", str(fixture_files["test"]),
         "--db", str(db)],
        cwd=ROOT, capture_output=True, text=True,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    return db


MODEL_COLUMNS = (
    "trans_num", "card_id", "ts", "unix_time", "amt", "category", "merchant",
    "state", "city_pop", "age", "merch_km_from_home", "is_fraud", "split",
    "source_file",
)


def _synthetic_model_rows() -> list[tuple]:
    """Fit, validation and test blocks with a learnable but noisy fraud signal."""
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
                f"{name[:2]}{i:05d}", f"card{cards[i]:03d}",
                hours[i].strftime("%Y-%m-%d %H:%M:%S"), int(hours[i].timestamp()),
                float(amounts[i]), categories[i], "m", "CA", 20000, 40.0, 10.0,
                int(fraud[i]), "test" if name == "test" else "train", "synthetic.csv",
            ))
    return rows


@pytest.fixture(scope="session")
def model_ready(tmp_path_factory):
    """A database with decisions, features and model scores, plus an output dir."""
    db = tmp_path_factory.mktemp("model") / "fraud.db"
    conn = sqlite3.connect(db)
    conn.executescript((ROOT / "sql" / "01_schema.sql").read_text(encoding="utf-8"))
    conn.executemany(
        f"INSERT INTO transactions ({', '.join(MODEL_COLUMNS)}) "
        f"VALUES ({', '.join('?' * len(MODEL_COLUMNS))})",
        _synthetic_model_rows(),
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
