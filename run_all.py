"""
run_all.py: rebuild the database and every generated output.

    python run_all.py                 # load, gate, rules, features, models, threshold, report,
                                      # benchmark, drift, fairness, explain, replay, merchant, dashboard
    python run_all.py --report-only   # skip the load (database already built)
    python run_all.py --skip-checks   # NOT for published figures

Stops at the first failing step. The data-quality gate is not optional: if a
check returns rows, no figure is drawn.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
LOAD = ("load_data.py", "raw Kaggle CSVs -> data/fraud.db")
CHECKS = ("checks.py", "data-quality gate (sql/05_checks.sql)")
RULES = ("rules.py", "rule decisions and dollar confusion matrix")
FEATURES = ("features.py", "past-only velocity features")
MODELS = ("model.py", "leakage-safe models and test scores")
THRESHOLD = ("threshold.py", "cost-based threshold and sensitivity")
REPORT = ("report.py", "segments, figures and memo")
BENCHMARK = ("benchmark.py", "segment benchmark against the portfolio")
DRIFT = ("drift.py", "score and feature drift by month")
FAIRNESS = ("fairness.py", "false-decline burden by group")
EXPLAIN = ("explain.py", "reason families and decline reason codes")
REPLAY = ("replay.py", "policy versions and decision replay")
MERCHANT = ("merchant.py", "merchant target encoding and its block comparison")
DASHBOARD = ("dashboard.py", "self-contained HTML dashboard")


def run(script: str, description: str) -> int:
    print(f"\n=== {script} | {description} " + "=" * max(0, 46 - len(description)))
    module = f"scripts.{Path(script).stem}"
    return subprocess.run([sys.executable, "-m", module], cwd=ROOT).returncode


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report-only", action="store_true",
                        help="skip loading; use the existing data/fraud.db")
    parser.add_argument("--skip-checks", action="store_true",
                        help="skip the data-quality gate (do not use for published output)")
    args = parser.parse_args()

    steps = []
    if not args.report_only:
        steps.append(LOAD)
    if not args.skip_checks:
        steps.append(CHECKS)
    steps.append(RULES)
    steps.append(FEATURES)
    steps.append(MODELS)
    steps.append(THRESHOLD)
    steps.append(REPORT)
    steps.append(BENCHMARK)
    steps.append(DRIFT)
    steps.append(FAIRNESS)
    steps.append(EXPLAIN)
    steps.append(REPLAY)
    steps.append(MERCHANT)
    steps.append(DASHBOARD)

    for script, description in steps:
        code = run(script, description)
        if code != 0:
            print(f"\nPipeline stopped at {script} (exit {code}).")
            return code

    print("\nPipeline complete.")
    print("  figures : output/figures/")
    print("  tables  : output/tables/")
    print("  memo    : output/memo.md")
    print("  rules   : output/tables/rule_performance.csv")
    print("  models  : output/tables/model_performance.csv")
    print("  artifacts: data/models/*.joblib")
    print("  phase 4 : output/tables/phase4_summary.csv")
    print("  phase 5 : output/tables/benchmark_summary.csv")
    print("  drift   : output/tables/drift_summary.csv")
    print("  fairness: output/tables/fairness_summary.csv")
    print("  explain : output/tables/decline_reasons.csv")
    print("  replay  : output/tables/replay_audit.csv")
    print("  merchant: output/tables/merchant_decision.csv")
    print("  dash    : dashboard/fraud_dashboard.html")
    return 0


if __name__ == "__main__":
    sys.exit(main())
