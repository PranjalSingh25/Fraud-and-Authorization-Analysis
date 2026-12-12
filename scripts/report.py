"""
report.py: apply the segment SQL, draw the Phase 1 charts, write the memo.

    python scripts/report.py

Inputs : data/fraud.db (built by load_data.py, gated by checks.py)
Outputs: output/tables/*.csv, output/figures/*.png, output/memo.md,
         output/tables/headline_findings.csv

Every number in the memo comes from the database. Nothing is typed in by hand.
"""

from __future__ import annotations

import argparse
import sqlite3
import sys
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
GREY = "#8a8f98"
LIGHT = "#d9dee5"

plt.rcParams.update({
    "figure.dpi": 110,
    "savefig.dpi": 150,
    "font.size": 10,
    "axes.titlesize": 12,
    "axes.titleweight": "bold",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": "#4a4f57",
    "axes.labelcolor": "#2b2f36",
    "text.color": "#2b2f36",
    "xtick.color": "#4a4f57",
    "ytick.color": "#4a4f57",
    "grid.color": LIGHT,
})


def load_params() -> dict:
    with open(ROOT / "config" / "params.yaml", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def read_segments(conn: sqlite3.Connection) -> tuple[pd.DataFrame, pd.Series]:
    segments = pd.read_sql_query("SELECT * FROM segments", conn)
    portfolio = pd.read_sql_query("SELECT * FROM portfolio", conn).iloc[0]
    return segments, portfolio


def dim(segments: pd.DataFrame, name: str) -> pd.DataFrame:
    return segments[segments["dimension"] == name].copy()


def enough_rows(frame: pd.DataFrame, minimum: int) -> pd.DataFrame:
    return frame[frame["n"] >= minimum]


def show(path: Path) -> str:
    """Path for logging: repo-relative when inside the repo, absolute otherwise."""
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return str(path)


def pct_share(value: float) -> str:
    """A share label that does not round a real slice down to zero."""
    return "<1%" if 0 < value < 1 else f"{value:.0f}%"


def save(fig: plt.Figure, path: Path) -> None:
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  wrote {show(path)}")


# ---------------------------------------------------------------------------
# Charts
# ---------------------------------------------------------------------------

def chart_category(seg: pd.DataFrame, out: Path, top_n: int) -> None:
    frame = dim(seg, "category").sort_values("fraud_rate_pct", ascending=False)
    frame = frame.head(top_n).iloc[::-1]

    fig, ax = plt.subplots(figsize=(8.2, 4.6))
    bars = ax.barh(frame["segment"], frame["fraud_rate_pct"], color=NAVY, height=0.68)
    for bar, (_, row) in zip(bars, frame.iterrows()):
        ax.text(bar.get_width() + 0.05, bar.get_y() + bar.get_height() / 2,
                f"{row['fraud_rate_pct']:.2f}%  ({pct_share(row['share_of_fraud_value_pct'])} of fraud $)",
                va="center", fontsize=8.5, color="#2b2f36")
    ax.set_xlabel("Fraud rate (% of transactions)")
    ax.set_title(f"Fraud rate by merchant category, top {top_n}")
    ax.set_xlim(0, frame["fraud_rate_pct"].max() * 1.45)
    ax.grid(axis="x", alpha=0.6)
    ax.set_axisbelow(True)
    save(fig, out / "fig1_category.png")


def chart_hour(seg: pd.DataFrame, out: Path) -> None:
    frame = dim(seg, "hour").copy()
    frame["hour"] = frame["segment"].astype(int)
    frame = frame.sort_values("hour")

    fig, ax = plt.subplots(figsize=(8.6, 4.2))
    ax2 = ax.twinx()
    ax2.bar(frame["hour"], frame["n"] / 1e3, color=LIGHT, width=0.8, label="Transactions")
    ax.plot(frame["hour"], frame["fraud_rate_pct"], color=RED, marker="o", ms=3.5,
            lw=1.8, label="Fraud rate")
    ax.set_xlabel("Hour of day")
    ax.set_ylabel("Fraud rate (%)", color=RED)
    ax2.set_ylabel("Transactions (thousands)", color=GREY)
    ax2.tick_params(axis="y", colors=GREY)
    ax2.spines["top"].set_visible(False)
    ax.set_xticks(range(0, 24, 2))
    ax.set_xlim(-0.8, 23.8)
    ax.set_ylim(0, frame["fraud_rate_pct"].max() * 1.18)
    ax.set_title("Fraud rate by hour of day")
    ax.grid(axis="y", alpha=0.6)
    ax.set_axisbelow(True)
    # Draw the rate line above the twin-axis bars rather than behind them.
    ax.set_zorder(ax2.get_zorder() + 1)
    ax.patch.set_visible(False)
    peak = frame.loc[frame["fraud_rate_pct"].idxmax()]
    ax.annotate(f"peak {int(peak['hour']):02d}:00 ({peak['fraud_rate_pct']:.2f}%)",
                xy=(peak["hour"], peak["fraud_rate_pct"]),
                xytext=(0, 14), textcoords="offset points", ha="center",
                fontsize=8.5, color=RED)
    save(fig, out / "fig2_hour.png")


def chart_amount(seg: pd.DataFrame, out: Path) -> None:
    frame = dim(seg, "amt_band").sort_values("segment")

    fig, ax = plt.subplots(figsize=(8.2, 4.2))
    bars = ax.bar(frame["segment"], frame["fraud_rate_pct"], color=NAVY, width=0.62)
    for bar, (_, row) in zip(bars, frame.iterrows()):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.04,
                f"{pct_share(row['share_of_fraud_value_pct'])} of fraud $",
                ha="center", fontsize=8.5, color="#2b2f36")
    ax.set_ylabel("Fraud rate (%)")
    ax.set_xlabel("Transaction amount band")
    ax.set_title("Fraud rate by transaction amount band")
    ax.set_ylim(0, frame["fraud_rate_pct"].max() * 1.22)
    ax.grid(axis="y", alpha=0.6)
    ax.set_axisbelow(True)
    save(fig, out / "fig3_amount_band.png")


def chart_state(seg: pd.DataFrame, out: Path, top_n: int) -> None:
    frame = dim(seg, "state").sort_values("fraud_amt", ascending=False).head(top_n)
    frame = frame.iloc[::-1]

    fig, ax = plt.subplots(figsize=(8.2, 5.0))
    bars = ax.barh(frame["segment"], frame["share_of_fraud_value_pct"], color=NAVY, height=0.68)
    for bar, (_, row) in zip(bars, frame.iterrows()):
        ax.text(bar.get_width() + 0.08, bar.get_y() + bar.get_height() / 2,
                f"{row['fraud_rate_pct']:.2f}% rate", va="center", fontsize=8.5)
    ax.set_xlabel("Share of total fraud value (%)")
    ax.set_title(f"Top {top_n} states by fraud dollars")
    ax.grid(axis="x", alpha=0.6)
    ax.set_axisbelow(True)
    save(fig, out / "fig4_state.png")


def chart_stability(seg: pd.DataFrame, out: Path, minimum: int) -> None:
    frame = enough_rows(dim(seg, "category"), minimum).dropna(
        subset=["train_rate_pct", "test_rate_pct"])
    if len(frame) < 2:
        print("  skipped fig5: too few categories clear the minimum segment size")
        return

    fig, ax = plt.subplots(figsize=(6.4, 5.6))
    ax.scatter(frame["train_rate_pct"], frame["test_rate_pct"], s=38, color=NAVY, alpha=0.85)
    hi = max(frame["train_rate_pct"].max(), frame["test_rate_pct"].max()) * 1.16
    ax.plot([0, hi], [0, hi], color=GREY, ls="--", lw=1, label="No change")
    for _, row in frame.iterrows():
        if max(row["train_rate_pct"], row["test_rate_pct"]) < 0.35:
            continue
        ax.annotate(row["segment"], (row["train_rate_pct"], row["test_rate_pct"]),
                    textcoords="offset points", xytext=(4, 5), fontsize=8,
                    annotation_clip=False)
    ax.set_xlabel("Fraud rate in training period (%)")
    ax.set_ylabel("Fraud rate in test period (%)")
    ax.set_title("Category fraud rate: training period vs test period")
    if (frame["test_rate_pct"] < frame["train_rate_pct"]).all():
        ax.text(0.98, 0.03, "every category is below the line",
                transform=ax.transAxes, ha="right", fontsize=8.5, color=GREY)
    ax.set_xlim(0, hi)
    ax.set_ylim(0, hi)
    ax.legend(frameon=False, loc="upper left")
    ax.grid(alpha=0.5)
    ax.set_axisbelow(True)
    save(fig, out / "fig5_period_stability.png")


# ---------------------------------------------------------------------------
# Memo
# ---------------------------------------------------------------------------

def fmt_money(value: float) -> str:
    return f"${value:,.0f}"


def build_memo(seg: pd.DataFrame, portfolio: pd.Series, config: dict, out: Path) -> None:
    overall = portfolio["fraud_rate_pct"]
    minimum = max(30, int(portfolio["n"] * 0.001))
    top_n = config["report"]["top_n"]

    cat = enough_rows(dim(seg, "category"), minimum).sort_values("fraud_rate_pct", ascending=False)
    top_cat = cat.head(3)
    hour = dim(seg, "hour").copy()
    hour["h"] = hour["segment"].astype(int)
    hour = hour.sort_values("fraud_rate_pct", ascending=False)
    worst_hours = hour.head(3)["h"].tolist()
    best_hour = hour.iloc[-1]
    amt = dim(seg, "amt_band").sort_values("segment")
    states = dim(seg, "state").sort_values("fraud_amt", ascending=False)
    top_states = states.head(3)
    stab = enough_rows(dim(seg, "category"), minimum).dropna(subset=["train_rate_pct", "test_rate_pct"])
    stable_corr = np.corrcoef(stab["train_rate_pct"], stab["test_rate_pct"])[0, 1] if len(stab) > 2 else np.nan
    biggest_shift = (stab["test_rate_pct"] - stab["train_rate_pct"]).abs().max() if len(stab) else np.nan

    cat_value_top = top_cat["share_of_fraud_value_pct"].sum()

    high = amt[amt["segment"].isin(["05 $250-500", "06 $500+"])]
    high_n_share = 100 * high["n"].sum() / float(portfolio["n"])
    high_value_share = high["share_of_fraud_value_pct"].sum()

    night = dim(seg, "hour")
    night = night[night["segment"].isin({"22", "23", "00", "01", "02", "03"})]
    night_n_share = 100 * night["n"].sum() / float(portfolio["n"])
    night_value_share = night["share_of_fraud_value_pct"].sum()

    age_top = dim(seg, "age_band").sort_values("fraud_rate_pct", ascending=False).iloc[0]
    city = dim(seg, "city_size_band")
    city_lo, city_hi = city["fraud_rate_pct"].min(), city["fraud_rate_pct"].max()

    train_rate = float(portfolio["train_rate_pct"])
    test_rate = float(portfolio["test_rate_pct"])
    level_change = 100 * (test_rate - train_rate) / train_rate

    lines = [
        "# Where fraud concentrates, and what to look at first",
        "",
        "*One page, generated from `data/fraud.db` by `scripts/report.py`. The tables in "
        "`output/tables/` back every number below.*",
        "",
        f"**Synthetic data.** This memo analyses {int(portfolio['n']):,} simulated card "
        f"transactions from the Sparkov dataset ({portfolio['min_ts'][:10]} to "
        f"{portfolio['max_ts'][:10]}). It is not real cardholder data and the fraud labels "
        "are simulated.",
        "",
        "## Headline",
        "",
        f"- {int(portfolio['n']):,} transactions, {int(portfolio['frauds']):,} fraudulent "
        f"({overall:.3f}%), carrying {fmt_money(float(portfolio['fraud_amt']))} of fraud value.",
        f"- The average fraudulent ticket is "
        f"{fmt_money(float(portfolio['fraud_amt']) / max(int(portfolio['frauds']), 1))} "
        f"against {fmt_money(float(portfolio['avg_amt']))} for the book as a whole.",
        "",
        "## Where it concentrates",
        "",
        f"- **Category.** The {min(3, len(top_cat))} highest-rate categories (with at least "
        f"{minimum:,} transactions) are "
        + ", ".join(f"{r.segment} ({r.fraud_rate_pct:.2f}%)" for r in top_cat.itertuples())
        + f". Together they hold {cat_value_top:.0f}% of all fraud value.",
        "- **Hour.** Peak hours are "
        + ", ".join(f"{int(r.h):02d}:00 ({r.fraud_rate_pct:.2f}%)"
                    for r in hour.head(3).itertuples())
        + f"; the quietest is {int(best_hour['h']):02d}:00 ({best_hour['fraud_rate_pct']:.2f}%). "
        f"The six hours from 22:00 to 03:59 hold {night_n_share:.0f}% of transactions but "
        f"{night_value_share:.0f}% of fraud value.",
        f"- **Amount.** Transactions of $250 or more are {high_n_share:.1f}% of the book and "
        f"{high_value_share:.0f}% of fraud value; $500+ alone carries "
        f"{amt.set_index('segment').loc['06 $500+', 'share_of_fraud_value_pct']:.0f}%, at a "
        f"{amt.set_index('segment').loc['06 $500+', 'fraud_rate_pct']:.1f}% fraud rate.",
        f"- **Geography.** {', '.join(r.segment for r in top_states.itertuples())} hold "
        f"{top_states['share_of_fraud_value_pct'].sum():.0f}% of fraud value, but their rates "
        f"({', '.join(f'{r.fraud_rate_pct:.2f}%' for r in top_states.itertuples())}) sit close "
        f"to the {overall:.2f}% portfolio rate. Tiny cells are excluded by the size floor; the "
        f"100% states in `segments.csv` are single-digit counts.",
        f"- **Age and city size are flat.** The highest age band is {age_top['segment'].split(' ', 1)[1]} at "
        f"{age_top['fraud_rate_pct']:.2f}% ({age_top['fraud_rate_pct'] / overall:.1f}x the "
        f"portfolio); city-size bands span {city_lo:.2f}-{city_hi:.2f}%.",
        "",
        "## Does the pattern hold out of sample?",
        "",
        f"- The category ranking is stable (correlation {stable_corr:.2f}), but the level is "
        f"not: the fraud rate is {train_rate:.3f}% in the training period and {test_rate:.3f}% "
        f"in the test period, a {abs(level_change):.0f}% relative "
        f"{'fall' if level_change < 0 else 'rise'}. The largest category "
        f"shift is {biggest_shift:.2f} percentage points.",
        "- Rankings transfer; levels do not. A threshold fitted on the training rate would "
        "decline more of the test book than intended, which is why Phase 4 selects on "
        "validation and reports on test.",
        "",
        "## What to look at first",
        "",
        f"1. Test an overnight rule first: 22:00-03:59 is {night_n_share:.0f}% of transactions "
        f"and {night_value_share:.0f}% of fraud value.",
        f"2. Size is the strongest single lever: $250+ is {high_n_share:.1f}% of transactions "
        f"and {high_value_share:.0f}% of fraud value. A high-value rule catches most of the "
        "money, so the question becomes what it costs in false declines.",
        f"3. Category adds rate on top of that: {top_cat.iloc[0]['segment']} runs at "
        f"{top_cat.iloc[0]['fraud_rate_pct']:.2f}% on an average "
        f"{fmt_money(float(top_cat.iloc[0]['avg_amt']))} ticket.",
        "",
        "## Limitations",
        "",
        "- Synthetic data: fraud here is generated by a known process, so a model may find "
        "it easier than real fraud. Amount bands are especially clean, which real fraud is not.",
        "- No issuer approve/decline record exists. Every authorization decision in this "
        "project is simulated.",
        f"- Segment counts for small states and rare categories are thin; the memo only "
        f"ranks segments with at least {minimum:,} transactions.",
        "",
    ]
    (out / "memo.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"  wrote {show(out / 'memo.md')}")


def write_findings(seg: pd.DataFrame, portfolio: pd.Series, out: Path, config: dict) -> None:
    """Headline numbers in a flat table, so the README and CV bullet can be filled in."""
    minimum = max(30, int(portfolio["n"] * 0.001))
    rows = [
        ("transactions", int(portfolio["n"])),
        ("frauds", int(portfolio["frauds"])),
        ("fraud_rate_pct", float(portfolio["fraud_rate_pct"])),
        ("fraud_value_usd", float(portfolio["fraud_amt"])),
        ("avg_ticket_usd", float(portfolio["avg_amt"])),
    ]
    for name in ("category", "state", "hour", "amt_band", "age_band", "city_size_band"):
        frame = enough_rows(dim(seg, name), minimum).sort_values("fraud_rate_pct", ascending=False)
        if frame.empty:
            continue
        first = frame.iloc[0]
        rows.append((f"{name}_top_segment", first["segment"]))
        rows.append((f"{name}_top_rate_pct", float(first["fraud_rate_pct"])))
        rows.append((f"{name}_top_lift", round(float(first["fraud_rate_pct"]
                                                   / portfolio["fraud_rate_pct"]), 2)))
        rows.append((f"{name}_top_value_share_pct", float(first["share_of_fraud_value_pct"])))
    pd.DataFrame(rows, columns=["metric", "value"]).to_csv(
        out / "tables" / "headline_findings.csv", index=False)
    print(f"  wrote {show(out / 'tables' / 'headline_findings.csv')}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, default=ROOT / "data" / "fraud.db")
    parser.add_argument("--out", type=Path, default=ROOT / "output")
    args = parser.parse_args()

    if not args.db.exists():
        sys.exit(f"No database at {args.db}. Run scripts/load_data.py first.")

    config = load_params()
    figures = args.out / "figures"
    tables = args.out / "tables"
    figures.mkdir(parents=True, exist_ok=True)
    tables.mkdir(parents=True, exist_ok=True)

    conn = sqlite3.connect(args.db)
    try:
        print("Applying sql/02_segments.sql ...")
        conn.executescript((ROOT / "sql" / "02_segments.sql").read_text(encoding="utf-8"))
        segments, portfolio = read_segments(conn)
    finally:
        conn.close()

    if segments.empty:
        sys.exit("segments table is empty; the load or the SQL did not produce rows.")

    segments.to_csv(tables / "segments.csv", index=False)
    pd.DataFrame([portfolio]).to_csv(tables / "portfolio.csv", index=False)
    print(f"  wrote {show(tables / 'segments.csv')}")

    top_n = int(config["report"]["top_n"])
    minimum = max(30, int(portfolio["n"] * 0.001))
    print("Drawing figures ...")
    chart_category(segments, figures, top_n)
    chart_hour(segments, figures)
    chart_amount(segments, figures)
    chart_state(segments, figures, top_n)
    chart_stability(segments, figures, minimum)

    print("Writing memo ...")
    build_memo(segments, portfolio, config, args.out)
    write_findings(segments, portfolio, args.out, config)

    print(f"\nPortfolio: {int(portfolio['n']):,} transactions, "
          f"{float(portfolio['fraud_rate_pct']):.3f}% fraud, "
          f"{fmt_money(float(portfolio['fraud_amt']))} fraud value.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
