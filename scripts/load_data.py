"""
load_data.py: Kaggle Sparkov CSVs -> SQLite at data/fraud.db.

    python scripts/load_data.py
    python scripts/load_data.py --train path/a.csv --test path/b.csv --db path/x.db

What this does, in order:
  1. reads both source files and checks the columns are the ones we expect;
  2. replaces the card number with a salted hash and drops every PII column;
  3. parses timestamps, derives age and home-to-merchant distance;
  4. writes one `transactions` table plus a `load_audit` row per file.

The raw CSV is never committed and never leaves data/raw/.
"""

from __future__ import annotations

import argparse
import hashlib
import sqlite3
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]

# Columns we need. Anything else is ignored; anything missing is an error.
REQUIRED = {
    "trans_date_trans_time", "cc_num", "merchant", "category", "amt", "city",
    "state", "zip", "lat", "long", "city_pop", "dob", "trans_num", "unix_time",
    "merch_lat", "merch_long", "is_fraud",
}

# Dropped before the data is written, and why.
PII_DROP = [
    "Unnamed: 0", "cc_num", "first", "last", "gender", "street", "city",
    "zip", "job", "dob", "lat", "long", "merch_lat", "merch_long",
    "trans_date_trans_time",
]

EARTH_RADIUS_KM = 6371.0


def load_params(path: Path) -> dict:
    with open(path, encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def card_hash(cc_num: pd.Series, salt: str) -> pd.Series:
    """Salted SHA-256, truncated to 16 hex chars. Stable across reloads."""
    cards = cc_num.astype("int64")
    # Only ~1,000 distinct cards exist; hash each once, then map.
    mapping = {
        int(cc): hashlib.sha256(f"{salt}:{int(cc)}".encode()).hexdigest()[:16]
        for cc in cards.unique()
    }
    return cards.map(mapping)


def haversine_km(lat1, lon1, lat2, lon2) -> np.ndarray:
    lat1, lon1, lat2, lon2 = (np.radians(np.asarray(v, dtype=float))
                              for v in (lat1, lon1, lat2, lon2))
    dlat, dlon = lat2 - lat1, lon2 - lon1
    a = np.sin(dlat / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2) ** 2
    return 2 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


def read_source(path: Path) -> pd.DataFrame:
    if not path.exists():
        sys.exit(
            f"\nMissing source file: {path}\n"
            "Download the Kaggle dataset 'Credit Card Transactions Fraud Detection\n"
            "Dataset' (kartik2112) and put fraudTrain.csv and fraudTest.csv in\n"
            "data/raw/. The README has the exact steps.\n"
        )
    try:
        df = pd.read_csv(path, low_memory=False)
    except UnicodeDecodeError:
        df = pd.read_csv(path, low_memory=False, encoding="latin-1")

    missing = REQUIRED - set(df.columns)
    if missing:
        sys.exit(
            f"\n{path.name} is missing expected columns: {sorted(missing)}\n"
            f"Found: {sorted(df.columns)}\n"
            "This is not the Sparkov fraud-detection file this project expects.\n"
        )
    return df


def prepare(df: pd.DataFrame, split: str, salt: str, source_name: str) -> pd.DataFrame:
    df = df.copy()

    ts = pd.to_datetime(df["trans_date_trans_time"], format="%Y-%m-%d %H:%M:%S",
                        errors="coerce")
    bad_ts = int(ts.isna().sum())
    if bad_ts:
        sys.exit(f"{source_name}: {bad_ts} rows have an unparseable timestamp.")

    dob = pd.to_datetime(df["dob"], format="%Y-%m-%d", errors="coerce")
    age = (ts - dob).dt.days / 365.25

    # The source carries both a calendar timestamp and epoch seconds. They should
    # agree; if they do not, the ordering features would be built on the wrong clock.
    epoch_gap = (ts.astype("int64") // 10**9 - df["unix_time"]).abs()
    if epoch_gap.median() > 3600:
        print(f"  WARNING {source_name}: unix_time differs from the parsed timestamp "
              f"(median {int(epoch_gap.median())}s). Ordering uses unix_time as given.")

    out = pd.DataFrame({
        "trans_num": df["trans_num"].astype(str),
        "card_id": card_hash(df["cc_num"], salt),
        "ts": ts.dt.strftime("%Y-%m-%d %H:%M:%S"),
        "unix_time": df["unix_time"].astype("int64"),
        "amt": pd.to_numeric(df["amt"], errors="coerce"),
        "category": df["category"].astype(str),
        "merchant": df["merchant"].astype(str),
        "state": df["state"].astype(str),
        "city_pop": pd.to_numeric(df["city_pop"], errors="coerce").astype("Int64"),
        "age": age.round(2),
        "merch_km_from_home": np.round(
            haversine_km(df["lat"], df["long"], df["merch_lat"], df["merch_long"]), 2),
        "is_fraud": pd.to_numeric(df["is_fraud"], errors="coerce").astype("Int64"),
        "split": split,
        "source_file": source_name,
    })

    if out["trans_num"].duplicated().any():
        dupes = int(out["trans_num"].duplicated().sum())
        sys.exit(f"{source_name}: {dupes} duplicate trans_num values inside one file.")

    return out.drop(columns=[c for c in out.columns if c in PII_DROP])


def write_rows(conn: sqlite3.Connection, df: pd.DataFrame, chunk: int = 100_000) -> None:
    cols = ["trans_num", "card_id", "ts", "unix_time", "amt", "category", "merchant",
            "state", "city_pop", "age", "merch_km_from_home", "is_fraud", "split",
            "source_file"]
    placeholders = ", ".join("?" * len(cols))
    sql = f"INSERT INTO transactions ({', '.join(cols)}) VALUES ({placeholders})"

    frame = df[cols].astype(object).where(pd.notna(df[cols]), None)
    rows = list(frame.itertuples(index=False, name=None))
    for start in range(0, len(rows), chunk):
        conn.executemany(sql, rows[start:start + chunk])


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "config" / "params.yaml")
    parser.add_argument("--train", type=Path, default=None)
    parser.add_argument("--test", type=Path, default=None)
    parser.add_argument("--db", type=Path, default=None)
    args = parser.parse_args()

    params = load_params(args.config)
    data_cfg = params["data"]
    raw_dir = ROOT / data_cfg["raw_dir"]
    train_path = args.train or raw_dir / data_cfg["train_file"]
    test_path = args.test or raw_dir / data_cfg["test_file"]
    db_path = args.db or ROOT / data_cfg["db_path"]
    db_path.parent.mkdir(parents=True, exist_ok=True)

    salt = data_cfg["hash_salt"]
    frames = []
    for path, split in ((train_path, "train"), (test_path, "test")):
        print(f"Reading {path} ...")
        raw = read_source(path)
        prepared = prepare(raw, split, salt, path.name)
        print(f"  {len(prepared):,} rows, "
              f"{int(prepared['is_fraud'].sum()):,} fraud, "
              f"{prepared['ts'].min()} -> {prepared['ts'].max()}")
        frames.append(prepared)

    combined = pd.concat(frames, ignore_index=True)
    total = len(combined)
    expected = int(data_cfg["expected_rows"])
    if abs(total - expected) / expected > 0.01:
        print(f"  WARNING row count {total:,} differs from the documented {expected:,} "
              f"by more than 1%. Recorded in load_audit; analysis will continue.")

    if db_path.exists():
        db_path.unlink()

    print(f"Writing {total:,} rows to {db_path} ...")
    conn = sqlite3.connect(db_path)
    try:
        conn.executescript((ROOT / "sql" / "01_schema.sql").read_text(encoding="utf-8"))
        write_rows(conn, combined)
        loaded_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
        audit_rows = [
            (
                loaded_at,
                source_name,
                int(len(group)),
                int(group["is_fraud"].sum()),
                group["ts"].min(),
                group["ts"].max(),
                int(group["card_id"].nunique()),
            )
            for source_name, group in combined.groupby("source_file", sort=True)
        ]
        conn.executemany("INSERT INTO load_audit VALUES (?, ?, ?, ?, ?, ?, ?)", audit_rows)
        conn.commit()
        conn.execute("ANALYZE")
    finally:
        conn.close()

    print(f"Done. {total:,} rows, {combined['card_id'].nunique():,} hashed cards, "
          f"fraud rate {100 * combined['is_fraud'].mean():.3f}%.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
