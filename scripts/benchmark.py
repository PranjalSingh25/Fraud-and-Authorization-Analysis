"""
benchmark.py: Phase 5 segment benchmark against the portfolio.

    python scripts/benchmark.py

Ranks segments by excess fraud dollars, the amount above what the segment would
carry at the portfolio's fraud-value rate. Applies sql/02_segments.sql and
sql/06_benchmark.sql first, so it runs without a prior report step.

Outputs
  output/tables/benchmark_segments.csv
  output/tables/benchmark_summary.csv
  output/tables/benchmark_priority.csv
  output/figures/fig9_benchmark_gap.png
  output/benchmark_memo.md
"""

from __future__ import annotations

import argparse
import sqlite3
import sys
import textwrap
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]

NAVY = "#1b3a5c"
RED = "#b03a2e"

# The two dimensions a risk team can act on directly. The others are context.
ACTIONABLE = ("category", "state")
LABELS = {
    "category": "Merchant category",
    "state": "State",
    "hour": "Hour of day",
    "amt_band": "Amount band",
    "age_band": "Cardholder age",
    "city_size_band": "City size",
    "time_band": "Time of day",
}


def show(path: Path) -> str:
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return str(path)


def load_params(path: Path) -> dict:
    with open(path, encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def build_tables(conn: sqlite3.Connection) -> None:
    for script in ("02_segments.sql", "06_benchmark.sql"):
        conn.executescript((ROOT / "sql" / script).read_text(encoding="utf-8"))
    conn.commit()


def add_derived(frame: pd.DataFrame, floor: int) -> pd.DataFrame:
    frame = frame.copy()
    frame["size_ok"] = frame["n"] >= floor
    frame["annual_excess_usd"] = frame["excess_fraud_value_usd"] / 2.0
    frame["share_of_dimension_value_pct"] = (
        frame.groupby("dimension")["fraud_value_usd"].transform(
            lambda s: 100.0 * s / s.sum() if s.sum() else 0.0))
    frame["share_of_portfolio_value_pct"] = (
        100.0 * frame["fraud_value_usd"] / frame["fraud_value_usd"].sum())
    return frame


def summarise(frame: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for dimension, group in frame.groupby("dimension", sort=False):
        ranked = group[group["size_ok"]].sort_values(
            "excess_fraud_value_usd", ascending=False)
        positive = ranked[ranked["excess_fraud_value_usd"] > 0]
        top3 = positive.head(3)
        train_test = ranked[["excess_train_usd", "excess_test_usd"]].dropna()
        correlation = (train_test["excess_train_usd"].corr(
            train_test["excess_test_usd"], method="spearman")
            if len(train_test) > 2 else np.nan)
        positive_total = positive["excess_fraud_value_usd"].sum()
        rows.append({
            "dimension": dimension,
            "dimension_label": LABELS.get(dimension, dimension),
            "segments": int(len(group)),
            "size_ok_segments": int(len(ranked)),
            "positive_segments": int(len(positive)),
            "transactions": int(group["n"].sum()),
            "fraud_value_usd": round(group["fraud_value_usd"].sum(), 2),
            "positive_excess_usd": round(positive_total, 2),
            "annual_positive_excess_usd": round(positive_total / 2.0, 2),
            "top3_segments": "; ".join(top3["segment"]),
            "top3_excess_usd": round(top3["excess_fraud_value_usd"].sum(), 2),
            "top3_annual_usd": round(top3["excess_fraud_value_usd"].sum() / 2.0, 2),
            "top3_share_of_positive_pct": (
                round(100.0 * top3["excess_fraud_value_usd"].sum() / positive_total, 1)
                if positive_total > 0 else np.nan),
            "top3_fraud_value_share_pct": round(top3["share_of_dimension_value_pct"].sum(), 1),
            "train_test_rank_corr": (round(float(correlation), 3)
                                     if pd.notna(correlation) else np.nan),
        })
    return pd.DataFrame(rows)


def priority(frame: pd.DataFrame, top_n: int = 5) -> pd.DataFrame:
    rows = []
    for dimension, group in frame.groupby("dimension", sort=False):
        ranked = group[group["size_ok"] & (group["excess_fraud_value_usd"] > 0)].sort_values(
            "excess_fraud_value_usd", ascending=False).head(top_n)
        positive_total = group.loc[
            group["size_ok"] & (group["excess_fraud_value_usd"] > 0),
            "excess_fraud_value_usd"].sum()
        for rank, (_, row) in enumerate(ranked.iterrows(), start=1):
            rows.append({
                "dimension": dimension,
                "dimension_label": LABELS.get(dimension, dimension),
                "rank": rank,
                "segment": row["segment"],
                "transactions": int(row["n"]),
                "fraud_rate_pct": row["fraud_rate_pct"],
                "lift": row["lift"],
                "fraud_value_usd": row["fraud_value_usd"],
                "excess_fraud_value_usd": row["excess_fraud_value_usd"],
                "annual_excess_usd": round(row["excess_fraud_value_usd"] / 2.0, 2),
                "share_of_dimension_value_pct": row["share_of_dimension_value_pct"],
                "share_of_positive_excess_pct": (
                    round(100.0 * row["excess_fraud_value_usd"] / positive_total, 1)
                    if positive_total > 0 else np.nan),
            })
    return pd.DataFrame(rows)


def figure(priority_frame: pd.DataFrame, out: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 4.7))
    for ax, dimension in zip(axes, ACTIONABLE):
        part = priority_frame[priority_frame["dimension"] == dimension].head(6)
        part = part.sort_values("annual_excess_usd", ascending=True)
        bars = ax.barh(part["segment"], part["annual_excess_usd"] / 1e3,
                       color=[RED if i == len(part) - 1 else NAVY
                              for i in range(len(part))], height=0.62)
        for bar, value in zip(bars, part["annual_excess_usd"] / 1e3):
            ax.text(bar.get_width() + max(part["annual_excess_usd"] / 1e3) * 0.02,
                    bar.get_y() + bar.get_height() / 2, f"${value:,.0f}k",
                    va="center", fontsize=8.5)
        ax.set_xlabel("Excess fraud value per year, $ thousands")
        ax.set_title(f"{LABELS.get(dimension, dimension)}: above the portfolio rate")
        ax.grid(axis="x", alpha=0.5)
        ax.set_axisbelow(True)
        ax.margins(x=0.22)
    fig.tight_layout()
    fig.savefig(out / "fig9_benchmark_gap.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  wrote {show(out / 'fig9_benchmark_gap.png')}")


def clean_segment(label: str) -> str:
    """Drop the two-digit sort prefix the band labels carry, for display."""
    text = str(label).strip()
    if len(text) > 3 and text[:2].isdigit() and text[2] == " ":
        return text[3:]
    return text


def segment_list(labels: str) -> str:
    return ", ".join(clean_segment(part) for part in str(labels).split(";"))


def memo(portfolio: dict, summary: pd.DataFrame, priority_frame: pd.DataFrame,
         total_rows: int, floor: int, out: Path) -> None:
    lines = [
        "# Segment benchmark",
        "",
        "Simulated card transactions, Sparkov dataset. The benchmark compares each segment",
        "with the whole portfolio, not with a competitor.",
        "",
        f"- Book: {total_rows:,} transactions, ${portfolio['fraud_value_usd']:,.0f} of fraud.",
        f"- Portfolio fraud-value rate: {portfolio['value_rate_pct']:.3f}% of spend.",
        f"- Size floor for ranking: {floor:,} transactions.",
        f"- Annual figures divide two-year totals by two.",
        "",
        "## Where the dollars sit above the portfolio rate",
        "",
        "| Dimension | Above rate | Top segments | Excess per year | Lift | Share of gap | Corr |",
        "|---|---|---|---|---|---|---|",
    ]
    for _, row in summary.iterrows():
        top = priority_frame[priority_frame["dimension"] == row["dimension"]].head(3)
        lifts = ", ".join(f"{v:.1f}x" for v in top["lift"])
        share = row["top3_share_of_positive_pct"]
        share_text = f"{share:.0f}%" if pd.notna(share) else "n/a"
        corr = row["train_test_rank_corr"]
        corr_text = f"{corr:.2f}" if pd.notna(corr) else "n/a"
        lines.append(
            f"| {row['dimension_label']} | {row['positive_segments']} of "
            f"{row['size_ok_segments']} | {segment_list(row['top3_segments']) or 'none'} | "
            f"${row['top3_annual_usd']:,.0f} | {lifts or 'n/a'} | {share_text} | {corr_text} |")
    lines += [
        "",
        "Lift is the segment's fraud-value rate divided by the portfolio's. Excess is",
        "observed fraud dollars minus what the segment would carry at the portfolio rate.",
        "The two columns need each other: a high lift on a small segment is not a priority.",
        "Corr is the Spearman correlation of the segment ranking between the training and",
        "test periods. A low value means the order would not hold next period.",
        "",
        "## Reading the table",
        "",
        "Closing a segment to the portfolio rate is a ceiling, not a forecast. The",
        "generator created the concentration, so the gap shows where the data is unusual",
        "and where a real issuer would look first, not what a programme would save.",
        "",
        "Amount is the largest gap, and it is already an authorization lever: the $500+",
        "band runs at 21.6% fraud, which is what the Phase 4 $500 override responds to.",
        "Merchant category is the segmentable finding.",
        "",
        "Dimensions overlap. A late-night online purchase appears in the category, hour and",
        "time-band tables. Do not add the per-dimension totals together.",
        "",
        "## Review order",
        "",
    ]
    for number, dimension in enumerate(("amt_band", "category", "hour"), start=1):
        row = summary[summary["dimension"] == dimension]
        if row.empty:
            continue
        row = row.iloc[0]
        share = row["top3_share_of_positive_pct"]
        share_text = f"{share:.0f}%" if pd.notna(share) else "n/a"
        sentence = (f"{row['dimension_label']}. {segment_list(row['top3_segments'])} carry "
                    f"${row['top3_annual_usd']:,.0f} of excess value a year, {share_text} of "
                    f"the positive gap in that dimension.")
        lines.extend(textwrap.fill(sentence, width=88, initial_indent=f"{number}. ",
                                   subsequent_indent="   ").splitlines())
    state_row = summary[summary["dimension"] == "state"]
    if not state_row.empty:
        state_row = state_row.iloc[0]
        sentence = (f"State. The top three carry ${state_row['top3_annual_usd']:,.0f} a year, "
                    f"but the train/test rank correlation is "
                    f"{state_row['train_test_rank_corr']:.2f}, so treat geography as a weak "
                    f"lever.")
        lines.extend(textwrap.fill(sentence, width=88, initial_indent="4. ",
                                   subsequent_indent="   ").splitlines())
    lines += [
        "",
        "## Limits",
        "",
        "- The data is synthetic and generated, so segment gaps are a property of the",
        "  generator as much as of fraud behaviour.",
        "- The train/test rank correlation is in the table above and in",
        "  `output/tables/benchmark_summary.csv`. A low value means the ranking is not stable.",
        "- A segment can be small and still pass the size floor. Check the transaction count",
        "  before acting on a dollar figure.",
        "",
    ]
    (out / "benchmark_memo.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"  wrote {show(out / 'benchmark_memo.md')}")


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
        print("Applying benchmark SQL ...")
        build_tables(conn)
        frame = pd.read_sql_query("SELECT * FROM segment_benchmark", conn)
        total_rows = conn.execute("SELECT COUNT(*) FROM transactions").fetchone()[0]
        portfolio_row = conn.execute(
            """SELECT SUM(amt), SUM(CASE WHEN is_fraud = 1 THEN amt ELSE 0 END),
                      SUM(is_fraud)
               FROM transactions""").fetchone()
    finally:
        conn.close()

    amount, fraud_value, frauds = portfolio_row
    portfolio = {
        "amount_usd": float(amount),
        "fraud_value_usd": float(fraud_value),
        "frauds": int(frauds),
        "value_rate_pct": 100.0 * fraud_value / amount,
        "count_rate_pct": 100.0 * frauds / total_rows,
    }
    floor = max(30, int(0.001 * total_rows))
    frame = add_derived(frame, floor)

    summary = summarise(frame)
    priority_frame = priority(frame)

    frame.to_csv(tables / "benchmark_segments.csv", index=False)
    summary.to_csv(tables / "benchmark_summary.csv", index=False)
    priority_frame.to_csv(tables / "benchmark_priority.csv", index=False)
    for name in ("benchmark_segments.csv", "benchmark_summary.csv", "benchmark_priority.csv"):
        print(f"  wrote {show(tables / name)}")

    figure(priority_frame, figures)
    memo(portfolio, summary, priority_frame, total_rows, floor, args.out)

    print(f"\nPortfolio: {total_rows:,} transactions, "
          f"{portfolio['count_rate_pct']:.3f}% fraud by count, "
          f"{portfolio['value_rate_pct']:.3f}% of spend, "
          f"${portfolio['fraud_value_usd']:,.0f} fraud value.")
    for dimension in ACTIONABLE:
        row = summary[summary["dimension"] == dimension].iloc[0]
        print(f"  {row['dimension_label']}: top 3 = {row['top3_segments']}, "
              f"${row['top3_annual_usd']:,.0f}/year above portfolio rate, "
              f"rank corr train/test {row['train_test_rank_corr']:.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
