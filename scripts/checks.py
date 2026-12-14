"""
checks.py: run the SQL data-quality gate.

    python -m scripts.checks

Reads sql/05_checks.sql, where every query must return zero rows. Any row is a
defect: the script prints the offending rows and exits non-zero, so run_all.py
stops before a single figure is drawn.

Also writes output/tables/data_quality.csv so the result is auditable.
"""

from __future__ import annotations

import argparse
import re
import sqlite3
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
MARKER = re.compile(r"^--\s*check:\s*(\S+)", re.MULTILINE)


def parse_checks(sql_text: str) -> list[tuple[str, str]]:
    """Split the file into (name, query) pairs using the -- check: markers."""
    parts = MARKER.split(sql_text)
    # parts = [preamble, name1, body1, name2, body2, ...]
    checks = []
    for i in range(1, len(parts), 2):
        name = parts[i].strip()
        body = parts[i + 1]
        # Keep the query; comments are harmless to SQLite.
        if not body.strip():
            sys.exit(f"Check '{name}' has no SQL body.")
        checks.append((name, body.strip().rstrip(";")))
    return checks


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, default=ROOT / "data" / "fraud.db")
    parser.add_argument("--sql", type=Path, default=ROOT / "sql" / "05_checks.sql")
    parser.add_argument("--out", type=Path,
                        default=ROOT / "output" / "tables" / "data_quality.csv")
    args = parser.parse_args()

    if not args.db.exists():
        sys.exit(f"No database at {args.db}. Run scripts/load_data.py first.")

    checks = parse_checks(args.sql.read_text(encoding="utf-8"))
    conn = sqlite3.connect(args.db)
    results, failed = [], 0
    try:
        for name, query in checks:
            try:
                frame = pd.read_sql_query(query, conn)
            except Exception as exc:  # a broken check is a failed check
                print(f"FAIL  {name:<32} query error: {exc}")
                results.append({"check": name, "rows_returned": -1, "status": "error"})
                failed += 1
                continue
            count = len(frame)
            status = "pass" if count == 0 else "fail"
            failed += status == "fail"
            results.append({"check": name, "rows_returned": count, "status": status})
            print(f"{'ok  ' if status == 'pass' else 'FAIL'}  {name:<32} rows={count}")
            if count:
                print(frame.head(5).to_string(index=False))
    finally:
        conn.close()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(results).to_csv(args.out, index=False)

    if failed:
        print(f"\n{failed} check(s) failed. Fix the data before reporting anything.")
        return 1
    print(f"\nAll {len(results)} checks passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
