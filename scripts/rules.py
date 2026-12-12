"""
rules.py: Phase 2 rule baseline and simulated authorization decisions.

    python scripts/rules.py

Applies sql/04_decisions.sql, writes one decision row per transaction, then scores
the rules on the validation block and on the held-out test file. Thresholds come
from config/params.yaml and were frozen on validation before the test file was read.

Outputs
  output/tables/rule_performance.csv   one row per rule per period, in dollars
  output/tables/rule_confusion_usd.csv the confusion matrix in dollars
  output/figures/fig6_rule_tradeoff.png
"""

from __future__ import annotations

import argparse
import sqlite3
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]

NAVY = "#1b3a5c"
RED = "#b03a2e"
GREY = "#8a8f98"


def show(path: Path) -> str:
    """Repo-relative path for logging, absolute when written outside the repo."""
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return str(path)


def load_params(path: Path) -> dict:
    with open(path, encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def night_sql(hour_col: str, start: int, end: int) -> str:
    return f"(CAST(strftime('%H', {hour_col}) AS INTEGER) >= {start} " \
           f"OR CAST(strftime('%H', {hour_col}) AS INTEGER) <= {end})"


def quote_categories(categories: list[str]) -> str:
    return ", ".join("'" + str(c).replace("'", "''") + "'" for c in categories)


def apply_decisions(conn: sqlite3.Connection, params: dict) -> None:
    rules = params["rules"]
    night = night_sql("t.ts", rules["night_start_hour"], rules["night_end_hour"])
    cats = quote_categories(rules["high_risk_categories"])

    known = {row[0] for row in conn.execute("SELECT DISTINCT category FROM transactions")}
    unknown = sorted(set(rules["high_risk_categories"]) - known)
    if unknown:
        sys.exit(f"rules.high_risk_categories contains unknown categories: {unknown}")

    conn.executescript((ROOT / "sql" / "04_decisions.sql").read_text(encoding="utf-8"))
    conn.execute(
        f"""
        INSERT INTO decisions
        SELECT
            t.trans_num, t.card_id, t.split, t.ts,
            CAST(strftime('%H', t.ts) AS INTEGER) AS hour,
            t.category, t.amt, t.is_fraud,
            CASE WHEN t.amt >= {rules['amount_usd']} THEN 1 ELSE 0 END,
            CASE WHEN {night} AND t.amt >= {rules['night_amount_usd']} THEN 1 ELSE 0 END,
            CASE WHEN t.category IN ({cats}) AND t.amt >= {rules['category_amount_usd']}
                 THEN 1 ELSE 0 END,
            CASE WHEN t.category IN ({cats}) AND {night} THEN 1 ELSE 0 END,
            CASE WHEN t.amt >= {rules['amount_usd']}
                   OR ({night} AND t.amt >= {rules['night_amount_usd']})
                   OR (t.category IN ({cats}) AND t.amt >= {rules['category_amount_usd']})
                 THEN 1 ELSE 0 END,
            '{rules['version']}'
        FROM transactions t
        """
    )
    conn.commit()


def rule_labels(params: dict) -> list[tuple[str, str]]:
    r = params["rules"]
    return [
        ("r_amount", f"R1 amount >= ${r['amount_usd']:,}"),
        ("r_night_amount", f"R2 night & amount >= ${r['night_amount_usd']:,}"),
        ("r_category_amount", f"R3 category & amount >= ${r['category_amount_usd']:,}"),
        ("r_category_night", "R4 category & night (rejected)"),
        ("declined", "Policy: R1 or R2 or R3"),
    ]


def period_clauses(params: dict) -> dict[str, str]:
    split = params["split"]
    return {
        "validation": (
            "split = 'train' "
            f"AND ts >= '{split['valid_start']} 00:00:00' "
            f"AND ts <= '{split['valid_end']} 23:59:59'"
        ),
        "test": "split = 'test'",
    }


def score(conn: sqlite3.Connection, flag: str, where: str, costs: dict) -> dict:
    row = conn.execute(
        f"""
        SELECT COUNT(*),
               COALESCE(SUM(is_fraud), 0),
               COALESCE(SUM(CASE WHEN is_fraud = 0 THEN 1 ELSE 0 END), 0),
               COALESCE(SUM(CASE WHEN {flag} = 1 THEN 1 ELSE 0 END), 0),
               COALESCE(SUM(CASE WHEN is_fraud = 1 AND {flag} = 1 THEN 1 ELSE 0 END), 0),
               COALESCE(SUM(CASE WHEN is_fraud = 1 AND {flag} = 1 THEN amt ELSE 0 END), 0),
               COALESCE(SUM(CASE WHEN is_fraud = 0 AND {flag} = 1 THEN 1 ELSE 0 END), 0),
               COALESCE(SUM(CASE WHEN is_fraud = 0 AND {flag} = 1
                                 THEN amt * ? + ? ELSE 0 END), 0),
               COALESCE(SUM(CASE WHEN is_fraud = 1 THEN amt ELSE 0 END), 0)
        FROM decisions WHERE {where}
        """,
        (costs["false_decline_margin_pct"], costs["false_decline_friction_usd"]),
    ).fetchone()

    n, frauds, legit, declines, caught, caught_value, false_declines, false_cost, fraud_value = row
    share = costs["fraud_loss_share_of_amt"]
    net_of_recovery = share * (1 - costs["recovery_rate"])
    avoided = caught_value * net_of_recovery
    baseline_loss = fraud_value * net_of_recovery
    total_cost = baseline_loss - avoided + false_cost

    pct = lambda a, b: round(100 * a / b, 3) if b else None
    return {
        "n": n,
        "frauds": frauds,
        "declines": declines,
        "decline_rate_pct": pct(declines, n),
        "fraud_caught": caught,
        "fraud_caught_pct": pct(caught, frauds),
        "fraud_value_caught_usd": round(caught_value, 2),
        "fraud_value_caught_pct": pct(caught_value, fraud_value),
        "false_declines": false_declines,
        "false_decline_rate_pct": pct(false_declines, legit),
        "good_declined_per_fraud_caught": round(false_declines / caught, 2) if caught else None,
        "fraud_loss_avoided_usd": round(avoided, 2),
        "false_decline_cost_usd": round(false_cost, 2),
        "total_cost_usd": round(total_cost, 2),
        "net_savings_usd": round(baseline_loss - total_cost, 2),
    }


def build_performance(conn, params) -> pd.DataFrame:
    rows = []
    for period, where in period_clauses(params).items():
        if conn.execute(f"SELECT COUNT(*) FROM decisions WHERE {where}").fetchone()[0] == 0:
            print(f"  period {period} has no rows; skipped")
            continue
        for flag, label in [("0", "None (do nothing)")] + rule_labels(params):
            metrics = score(conn, flag, where, params["costs"])
            rows.append({"period": period, "rule": label, "flag": flag, **metrics})
    return pd.DataFrame(rows)


def build_confusion(conn, params) -> pd.DataFrame:
    costs = params["costs"]
    share = costs["fraud_loss_share_of_amt"] * (1 - costs["recovery_rate"])
    rows = []
    for period, where in period_clauses(params).items():
        frame = conn.execute(
            f"""
            SELECT is_fraud, declined, COUNT(*), COALESCE(SUM(amt), 0),
                   COALESCE(SUM(CASE WHEN is_fraud = 1 AND declined = 0
                                     THEN amt * {share}
                                     WHEN is_fraud = 0 AND declined = 1
                                     THEN amt * {costs['false_decline_margin_pct']}
                                          + {costs['false_decline_friction_usd']}
                                     ELSE 0 END), 0)
            FROM decisions WHERE {where}
            GROUP BY is_fraud, declined
            """,
        ).fetchall()
        for is_fraud, declined, count, amount, cost in frame:
            rows.append({
                "period": period,
                "actual": "fraud" if is_fraud else "legit",
                "decision": "declined" if declined else "approved",
                "count": count,
                "amount_usd": round(amount, 2),
                "cost_usd": round(cost, 2),
            })
    return pd.DataFrame(rows)


def chart_tradeoff(perf: pd.DataFrame, out: Path, params: dict) -> None:
    frame = perf[(perf["period"] == "test") & (perf["rule"] != "None (do nothing)")]
    if frame.empty:
        print("  skipped fig6: no test rows")
        return

    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(12.4, 4.6))

    def short(label: str) -> str:
        return "Policy" if label.startswith("Policy") else label.split(" ")[0]

    sizes = [150 if "Policy" in label else 70 for label in frame["rule"]]
    colors = [RED if "Policy" in label else NAVY for label in frame["rule"]]
    ax.scatter(frame["false_decline_rate_pct"], frame["fraud_value_caught_pct"],
               s=sizes, color=colors, alpha=0.9, zorder=3)
    for _, row in frame.iterrows():
        is_policy = row["rule"].startswith("Policy")
        ax.annotate(short(row["rule"]), (row["false_decline_rate_pct"],
                                         row["fraud_value_caught_pct"]),
                    textcoords="offset points",
                    xytext=(-14, 10) if is_policy else (8, 6),
                    ha="right" if is_policy else "left", fontsize=8.5, color=RED if is_policy else NAVY)
    ax.set_xlabel("False-decline rate, % of legitimate transactions")
    ax.set_ylabel("Share of fraud value caught, %")
    ax.set_title("Rules on the held-out test period")
    ax.grid(alpha=0.5)
    ax.set_axisbelow(True)
    ax.set_xlim(-0.35, frame["false_decline_rate_pct"].max() * 1.18)
    ax.set_ylim(frame["fraud_value_caught_pct"].min() - 6, 103)

    order = frame.sort_values("net_savings_usd", ascending=True)
    bars = ax2.barh([short(r) for r in order["rule"]], order["net_savings_usd"] / 1e3,
                    color=[RED if "Policy" in r else NAVY for r in order["rule"]], height=0.6)
    for bar, value in zip(bars, order["net_savings_usd"] / 1e3):
        ax2.text(bar.get_width() + max(order["net_savings_usd"] / 1e3) * 0.02,
                 bar.get_y() + bar.get_height() / 2, f"${value:,.0f}k",
                 va="center", fontsize=8.5)
    ax2.set_xlabel("Net savings on test, $ thousands")
    ax2.set_title("Net savings under stated cost assumptions")
    ax2.grid(axis="x", alpha=0.5)
    ax2.set_axisbelow(True)
    ax2.margins(x=0.22)

    fig.tight_layout()
    fig.savefig(out / "fig6_rule_tradeoff.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  wrote {show(out / 'fig6_rule_tradeoff.png')}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "config" / "params.yaml")
    parser.add_argument("--db", type=Path, default=ROOT / "data" / "fraud.db")
    parser.add_argument("--out", type=Path, default=ROOT / "output")
    args = parser.parse_args()

    if not args.db.exists():
        sys.exit(f"No database at {args.db}. Run scripts/load_data.py first.")

    params = load_params(args.config)
    tables = args.out / "tables"
    figures = args.out / "figures"
    tables.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)

    conn = sqlite3.connect(args.db)
    try:
        print("Applying rule decisions ...")
        apply_decisions(conn, params)
        counts = conn.execute("SELECT COUNT(*), SUM(declined) FROM decisions").fetchone()
        print(f"  {counts[0]:,} decisions, {counts[1]:,} declines "
              f"({100 * counts[1] / counts[0]:.2f}%)")

        perf = build_performance(conn, params)
        confusion = build_confusion(conn, params)
    finally:
        conn.close()

    perf.to_csv(tables / "rule_performance.csv", index=False)
    confusion.to_csv(tables / "rule_confusion_usd.csv", index=False)
    print(f"  wrote {show(tables / 'rule_performance.csv')}")
    print(f"  wrote {show(tables / 'rule_confusion_usd.csv')}")

    chart_tradeoff(perf, figures, params)

    test = perf[(perf["period"] == "test") & (perf["rule"].str.startswith("Policy"))].iloc[0]
    print("\nTest period, policy R1 or R2 or R3:")
    print(f"  declines            {int(test['declines']):,} "
          f"({test['decline_rate_pct']:.2f}% of transactions)")
    print(f"  fraud caught        {int(test['fraud_caught']):,} "
          f"({test['fraud_caught_pct']:.1f}% by count, "
          f"{test['fraud_value_caught_pct']:.1f}% by value)")
    print(f"  false declines      {int(test['false_declines']):,} "
          f"({test['false_decline_rate_pct']:.2f}% of legitimate)")
    print(f"  good per fraud      {test['good_declined_per_fraud_caught']:.2f}")
    print(f"  net savings         ${test['net_savings_usd']:,.0f} "
          f"under the stated assumptions")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
