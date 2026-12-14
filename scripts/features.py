"""
features.py: build the past-only feature table.

    python -m scripts.features

Applies sql/03_features.sql and writes a feature summary. The leakage guarantee
is in the SQL (every window ends at 1 PRECEDING) and is tested in
tests/test_features.py.
"""

from __future__ import annotations

import argparse
import sqlite3
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

SUMMARY_COLUMNS = [
    "txn_last_1h", "txn_last_24h", "spend_last_24h", "avg_prior_amt",
    "n_prior", "secs_since_last", "amt_ratio",
]


def show(path: Path) -> str:
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return str(path)


def summarise(conn: sqlite3.Connection) -> pd.DataFrame:
    rows = []
    total = conn.execute("SELECT COUNT(*) FROM v_model").fetchone()[0]
    for column in SUMMARY_COLUMNS:
        row = conn.execute(
            f"""SELECT COUNT({column}), MIN({column}), MAX({column}), AVG({column})
                FROM v_model"""
        ).fetchone()
        rows.append({
            "feature": column,
            "non_null": row[0],
            "null_share_pct": round(100 * (total - row[0]) / total, 3),
            "min": row[1],
            "max": row[2],
            "mean": None if row[3] is None else round(row[3], 3),
        })
    return pd.DataFrame(rows)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, default=ROOT / "data" / "fraud.db")
    parser.add_argument("--out", type=Path, default=ROOT / "output")
    args = parser.parse_args()

    if not args.db.exists():
        sys.exit(f"No database at {args.db}. Run scripts/load_data.py first.")

    conn = sqlite3.connect(args.db)
    try:
        print("Applying sql/03_features.sql ...")
        conn.executescript((ROOT / "sql" / "03_features.sql").read_text(encoding="utf-8"))
        conn.commit()

        counts = dict(conn.execute(
            "SELECT split, COUNT(*) FROM v_model GROUP BY split").fetchall())
        print(f"  features built for {sum(counts.values()):,} rows: "
              + ", ".join(f"{k}={v:,}" for k, v in sorted(counts.items())))

        summary = summarise(conn)
    finally:
        conn.close()

    tables = args.out / "tables"
    tables.mkdir(parents=True, exist_ok=True)
    summary.to_csv(tables / "feature_summary.csv", index=False)
    print(f"  wrote {show(tables / 'feature_summary.csv')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
