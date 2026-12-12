"""The data-quality gate must pass on clean data and fail on dirty data."""

from __future__ import annotations

import shutil
import sqlite3
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CHECKS = ROOT / "scripts" / "checks.py"


def run_checks(db: Path, out: Path) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, str(CHECKS), "--db", str(db), "--out", str(out)],
                          cwd=ROOT, capture_output=True, text=True)


def test_clean_fixture_passes(fixture_db):
    result = run_checks(fixture_db, fixture_db.parent / "dq.csv")
    assert result.returncode == 0, result.stdout + result.stderr
    assert "All" in result.stdout and "passed" in result.stdout


def test_negative_amount_is_caught(fixture_db, tmp_path):
    broken = tmp_path / "broken.db"
    shutil.copyfile(fixture_db, broken)
    with sqlite3.connect(broken) as conn:
        conn.execute("UPDATE transactions SET amt = -1.0 "
                     "WHERE trans_num = (SELECT MIN(trans_num) FROM transactions)")

    result = run_checks(broken, tmp_path / "dq.csv")
    assert result.returncode == 1
    assert "amount_not_positive" in result.stdout


def test_bad_fraud_flag_is_caught(fixture_db, tmp_path):
    broken = tmp_path / "broken_flag.db"
    shutil.copyfile(fixture_db, broken)
    with sqlite3.connect(broken) as conn:
        conn.executescript(
            "PRAGMA ignore_check_constraints = ON;"
            "UPDATE transactions SET is_fraud = 2 "
            "WHERE trans_num = (SELECT MIN(trans_num) FROM transactions);"
        )

    result = run_checks(broken, tmp_path / "dq.csv")
    assert result.returncode == 1
    assert "fraud_flag_not_binary" in result.stdout
