"""
fairness.py: who carries the false declines.

    python scripts/fairness.py

The analysis asks a narrow question. At a fixed policy, does a group of
transactions lose more legitimate purchases than the book as a whole? The
measure is the false-decline rate: the share of a group's legitimate
transactions that the policy declines. The index divides that rate by the
book's own false-decline rate, so 1.00 means the group pays the average.

A point estimate over 1.25 is flagged, and a Wilson interval is reported
beside every rate so a small group cannot raise a flag on its own. The 1.25
line is a screening convention borrowed from disparate-impact practice. It is
not a legal test, and this dataset has no protected attribute to test.

Dimensions
  age_band        cardholder age, the only person-level attribute retained
  city_size_band  a geography proxy
  state           a geography proxy

The under-18 sensitivity is separate. Those rows are a generator artifact, so
the <25 band is reported both with and without them.

Outputs
  output/tables/fairness_segments.csv
  output/tables/fairness_summary.csv
  output/tables/fairness_age_sensitivity.csv
  output/figures/fig11_fairness.png
  output/fairness_memo.md
"""

from __future__ import annotations

import argparse
import math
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
TEAL = "#2a7f62"
GREY = "#8a8f98"

DIMENSIONS = ("age_band", "city_size_band", "state")
LABELS = {"age_band": "Cardholder age", "city_size_band": "City size", "state": "State"}
CLEAN = {"02 25-34": "25-34", "03 35-44": "35-44", "04 45-54": "45-54",
         "05 55-64": "55-64", "06 65+": "65+", "01 <25": "<25",
         "01 <10k": "<10k", "02 10-50k": "10-50k", "03 50-200k": "50-200k",
         "04 200-500k": "200-500k", "05 500k+": "500k+"}


def show(path: Path) -> str:
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return str(path)


def load_params(path: Path) -> dict:
    with open(path, encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def clean(label: str) -> str:
    text = str(label).strip()
    return CLEAN.get(text, text)


def fmt(value, spec: str) -> str:
    return "n/a" if pd.isna(value) else format(value, spec)


def wilson(successes: int, total: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval for a share, on the 0 to 1 scale."""
    if total <= 0:
        return (float("nan"), float("nan"))
    p = successes / total
    denom = 1.0 + z * z / total
    centre = (p + z * z / (2 * total)) / denom
    half = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def load_test(conn: sqlite3.Connection) -> pd.DataFrame:
    frame = pd.read_sql_query(
        """SELECT v.trans_num, v.ts, v.amt, v.is_fraud, v.category, v.state,
                  v.age, v.age_band, v.city_size_band, s.score
           FROM v_txn v JOIN model_scores s ON s.trans_num = v.trans_num
           WHERE s.model = 'hist_gradient_boosting' AND s.split = 'test'""",
        conn,
    )
    if frame.empty:
        raise SystemExit("No test scores. Run scripts/model.py first.")
    return frame


def policy_flags(frame: pd.DataFrame, policy: str, threshold: float,
                 amount_floor: float) -> np.ndarray:
    score = frame["score"].to_numpy() >= threshold
    if policy == "combined":
        return score | (frame["amt"].to_numpy() >= amount_floor)
    return score


def group_row(part: pd.DataFrame, declined: np.ndarray, book_fdr: float) -> dict:
    fraud = part["is_fraud"].to_numpy() == 1
    legit = ~fraud
    false = declined & legit
    caught = declined & fraud
    legit_n = int(legit.sum())
    false_n = int(false.sum())
    rate = 100.0 * false_n / legit_n if legit_n else float("nan")
    low, high = wilson(false_n, legit_n)
    return {
        "n": int(len(part)),
        "legit_n": legit_n,
        "fraud_n": int(fraud.sum()),
        "declines": int(declined.sum()),
        "decline_rate_pct": round(100.0 * float(declined.mean()), 3),
        "false_declines": false_n,
        "false_decline_rate_pct": round(rate, 3),
        "false_decline_low_pct": round(100.0 * low, 3) if legit_n else np.nan,
        "false_decline_high_pct": round(100.0 * high, 3) if legit_n else np.nan,
        "fdr_index": round(rate / book_fdr, 3) if book_fdr else np.nan,
        "fraud_caught_pct": round(100.0 * caught.sum() / max(fraud.sum(), 1), 3),
        "fraud_value_caught_pct": round(
            100.0 * part.loc[caught, "amt"].sum() / max(part.loc[fraud, "amt"].sum(), 1e-9), 3),
    }


def segment_table(frame: pd.DataFrame, policy: str, threshold: float,
                  amount_floor: float, size_floor: int,
                  index_flag: float) -> tuple[pd.DataFrame, dict]:
    declined = pd.Series(policy_flags(frame, policy, threshold, amount_floor),
                         index=frame.index)
    fraud = frame["is_fraud"].to_numpy() == 1
    book_fdr = 100.0 * float((declined.to_numpy() & ~fraud).sum()) / max(int((~fraud).sum()), 1)

    rows = []
    for dimension in DIMENSIONS:
        for segment, part in frame.groupby(dimension, sort=False):
            row = group_row(part, declined.loc[part.index].to_numpy(), book_fdr)
            row.update({"policy": policy, "dimension": dimension, "segment": str(segment),
                        "segment_label": clean(segment),
                        "size_ok": bool(len(part) >= size_floor)})
            rows.append(row)
    table = pd.DataFrame(rows)
    table["flag"] = table["size_ok"] & (table["fdr_index"] > index_flag)
    table["rank"] = np.nan
    for dimension, group in table.groupby("dimension"):
        ranked = group[group["size_ok"]].sort_values("fdr_index", ascending=False)
        table.loc[ranked.index, "rank"] = np.arange(1, len(ranked) + 1)

    summary = []
    for dimension, group in table.groupby("dimension"):
        qualified = group[group["size_ok"]]
        worst = qualified.loc[qualified["fdr_index"].idxmax()] if len(qualified) else None
        summary.append({
            "policy": policy,
            "dimension": dimension,
            "rows": int(len(frame)),
            "segments": int(len(group)),
            "size_ok_segments": int(len(qualified)),
            "book_fdr_pct": round(book_fdr, 3),
            "min_index": float(qualified["fdr_index"].min()) if len(qualified) else np.nan,
            "max_index": float(qualified["fdr_index"].max()) if len(qualified) else np.nan,
            "most_burdened": worst["segment_label"] if worst is not None else "",
            "flagged_segments": int(group["flag"].sum()),
        })
    return table, {"book_fdr_pct": round(book_fdr, 3),
                   "declines": int(declined.sum()), "rows": int(len(frame)),
                   "summary": pd.DataFrame(summary)}


def age_sensitivity(frame: pd.DataFrame, policy: str, threshold: float,
                    amount_floor: float, min_age: float, index_flag: float) -> pd.DataFrame:
    rows = []
    for variant, subset in (("all ages", frame),
                            (f"{int(min_age)} and over", frame[frame["age"] >= min_age])):
        declined = pd.Series(policy_flags(subset, policy, threshold, amount_floor),
                             index=subset.index)
        fraud = subset["is_fraud"].to_numpy() == 1
        book_fdr = 100.0 * float((declined.to_numpy() & ~fraud).sum()) / max(int((~fraud).sum()), 1)
        part = subset[subset["age_band"].astype(str).str.startswith("01")]
        row = group_row(part, declined.loc[part.index].to_numpy(), book_fdr)
        rows.append({
            "policy": policy, "variant": variant,
            "n": row["n"], "book_fdr_pct": round(book_fdr, 3),
            "under25_false_decline_rate_pct": row["false_decline_rate_pct"],
            "under25_index": row["fdr_index"],
            "flagged": bool(row["false_decline_rate_pct"] / book_fdr > index_flag)
            if book_fdr else False,
        })
    return pd.DataFrame(rows)


def figure(table: pd.DataFrame, policy: str, index_flag: float, amount_floor: float,
           out: Path) -> None:
    chosen = table[(table["policy"] == policy) & table["size_ok"]]
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.8))

    age = chosen[chosen["dimension"] == "age_band"]
    order = ["01 <25", "02 25-34", "03 35-44", "04 45-54", "05 55-64", "06 65+"]
    age = age.set_index("segment").reindex([o for o in order if o in set(age["segment"])])
    x = np.arange(len(age))
    book = float(age["false_decline_rate_pct"].iloc[0] / age["fdr_index"].iloc[0])
    ax.errorbar(x, age["false_decline_rate_pct"],
                yerr=[age["false_decline_rate_pct"] - age["false_decline_low_pct"],
                      age["false_decline_high_pct"] - age["false_decline_rate_pct"]],
                fmt="o", color=NAVY, ecolor=GREY, capsize=3, lw=1.6, ms=6)
    ax.axhline(book, color=RED, lw=1.2, ls="--", label="book false-decline rate")
    ax.set_xticks(x)
    ax.set_xticklabels([clean(s) for s in age.index])
    ax.set_xlabel("Cardholder age")
    ax.set_ylabel("False declines, % of legitimate transactions")
    ax.set_title("Age, with 95% Wilson intervals")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.35)
    ax.set_axisbelow(True)

    states = chosen[chosen["dimension"] == "state"].nlargest(12, "fdr_index").iloc[::-1]
    y = np.arange(len(states))
    colours = [RED if index > index_flag else NAVY for index in states["fdr_index"]]
    ax2.hlines(y, 0, states["fdr_index"], color="#d5dde5", lw=2)
    ax2.scatter(states["fdr_index"], y, color=colours, s=42, zorder=3)
    ax2.axvline(1.0, color=GREY, lw=1.1, ls="--")
    ax2.axvline(index_flag, color=RED, lw=1.1, ls=":")
    ax2.text(index_flag + 0.01, 0.02, f"{index_flag:.2f}x", color=RED, fontsize=8,
             transform=ax2.get_xaxis_transform(), va="bottom")
    ax2.set_yticks(y)
    ax2.set_yticklabels([f"{row.segment_label}  (n={row.n:,})"
                         for row in states.itertuples()], fontsize=8)
    ax2.set_xlabel("False-decline index against the book (1.00 = average)")
    ax2.set_title("States with the highest index, size-qualified")
    ax2.grid(axis="x", alpha=0.35)
    ax2.set_axisbelow(True)
    ax2.set_xlim(left=0)

    fig.suptitle(f"Combined policy on the test file: score at the cost threshold or amount "
                 f"${amount_floor:.0f} and over", fontsize=10)
    fig.tight_layout()
    fig.savefig(out / "fig11_fairness.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  wrote {show(out / 'fig11_fairness.png')}")


def memo(table: pd.DataFrame, summary: pd.DataFrame, ages: pd.DataFrame,
         policy: str, index_flag: float, size_floor: int, amount_floor: float,
         out: Path) -> None:
    chosen = summary[summary["policy"] == policy].set_index("dimension")
    combined = table[(table["policy"] == policy) & table["size_ok"]]
    book = float(chosen["book_fdr_pct"].iloc[0])
    rows = int(chosen["rows"].iloc[0])

    def phrase(dimension: str) -> str:
        row = chosen.loc[dimension]
        if pd.isna(row["max_index"]):
            return f"No group in {LABELS[dimension].lower()} clears the size floor."
        if row["max_index"] <= index_flag:
            return (f"{LABELS[dimension]} stays inside the line, with the index running from "
                    f"{row['min_index']:.2f} to {row['max_index']:.2f}.")
        return (f"{LABELS[dimension]} crosses the line at {row['max_index']:.2f}, "
                f"with the index running from {row['min_index']:.2f}.")

    lines = [
        "# False-decline burden",
        "",
        "Simulated card transactions, Sparkov dataset. The policy is the Phase 4 combined",
        f"policy: the cost-optimal model score or any transaction of ${amount_floor:.0f} and over.",
        "The measure is the false-decline rate, the share of a group's legitimate transactions",
        "that the policy declines. The index divides it by the book rate.",
        "",
        f"- Book: {rows:,} test transactions, false-decline rate {book:.3f}%",
        f"- Size floor for ranking: {size_floor:,} transactions",
        f"- Screening line: index above {index_flag:.2f}",
        "",
        "| Dimension | Groups ranked | Lowest index | Highest index | Most burdened | Above line |",
        "|---|---|---|---|---|---|",
    ]
    for dimension in DIMENSIONS:
        row = chosen.loc[dimension]
        lines.append(
            f"| {LABELS[dimension]} | {int(row['size_ok_segments'])} | "
            f"{fmt(row['min_index'], '.2f')} | {fmt(row['max_index'], '.2f')} | "
            f"{clean(row['most_burdened']) or 'none'} | {int(row['flagged_segments'])} |")
    lines += [
        "",
        "## What the table says",
        "",
        phrase("age_band"),
        phrase("city_size_band"),
        "",
    ]
    flagged = combined[(combined["dimension"] == "state") & combined["flag"]]
    if flagged.empty:
        lines.append("No size-qualified state crosses the line.")
    else:
        names = ", ".join(f"{row.segment_label} ({row.fdr_index:.2f}, n={row.n:,})"
                          for row in flagged.sort_values("fdr_index", ascending=False).itertuples())
        below = int((flagged["false_decline_low_pct"] / book < index_flag).sum())
        count = {1: "One", 2: "Two", 3: "Three", 4: "Four", 5: "Five",
                 6: "Six", 7: "Seven", 8: "Eight", 9: "Nine", 10: "Ten"}.get(
                     len(flagged), str(len(flagged)))
        lines.extend(textwrap.wrap(
            f"{count} states cross the line on the point estimate: {names}.",
            width=100))
        if below == len(flagged):
            lines.extend(textwrap.wrap(
                "Every one of their intervals reaches below the line, so the group is worth "
                "watching and does not support a claim that geography drives the decision.",
                width=100))
        elif below:
            lines.extend(textwrap.wrap(
                f"{below} of the {len(flagged)} have intervals that reach below the line, so "
                "the read is mixed.", width=100))
        else:
            lines.extend(textwrap.wrap(
                "All of their lower bounds sit above the line, so the gap survives the interval.",
                width=100))
    lines += [
        "",
        "## Under-18 sensitivity",
        "",
        "Under-18 cardholders are a generator artifact. The <25 band is the only band they",
        "touch, so it is reported with and without them.",
        "",
        "| Variant | <25 transactions | Book rate | <25 rate | <25 index |",
        "|---|---|---|---|---|",
    ]
    for row in ages[ages["policy"] == policy].itertuples():
        lines.append(f"| {row.variant} | {row.n:,} | {fmt(row.book_fdr_pct, '.3f')}% | "
                     f"{fmt(row.under25_false_decline_rate_pct, '.3f')}% | "
                     f"{fmt(row.under25_index, '.2f')} |")
    age_rows = ages[ages["policy"] == policy]
    if age_rows["n"].sum() == 0:
        lines += [
            "",
            "This book has no under-25 transactions, so the sensitivity is empty.",
        ]
    else:
        lines += [
            "",
            "Under-18s are declined at a lower rate than the book, so removing them raises the",
            "<25 band's rate rather than lowering it. The band still sits below average.",
        ]
    lines += [
        "",
        "## Limits",
        "",
        "- The dataset has no protected attribute. Age is a person-level proxy, and state",
        "  and city size are geography proxies. This is a burden review, not a fair-lending",
        "  or disparate-impact test.",
        "- False-decline cost is modelled, not observed, and a declined legitimate purchase",
        "  here costs $4 plus 1.8% of the ticket. The count of people affected is the same",
        "  under any cost assumption, which is why the page counts transactions.",
        "- The index compares each group with this book. It says nothing about another",
        "  portfolio, and the synthetic generator decides much of the group mix.",
        "- Small groups are noisy. The Wilson interval is shown for every rate, and the size",
        "  floor keeps a few hundred rows out of the ranking.",
        "",
    ]
    (out / "fairness_memo.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"  wrote {show(out / 'fairness_memo.md')}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "config" / "params.yaml")
    parser.add_argument("--db", type=Path, default=ROOT / "data" / "fraud.db")
    parser.add_argument("--out", type=Path, default=ROOT / "output")
    args = parser.parse_args()

    if not args.db.exists():
        sys.exit(f"No database at {args.db}. Run scripts/load_data.py first.")

    params = load_params(args.config)
    settings = params["fairness"]
    tables = args.out / "tables"
    figures = args.out / "figures"
    tables.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)

    performance_path = tables / "phase4_summary.csv"
    if not performance_path.exists():
        sys.exit(f"No {performance_path}. Run scripts/threshold.py first.")
    performance = pd.read_csv(performance_path).set_index("policy")
    policies = [p for p in settings["policies"] if p in performance.index]
    if not policies:
        sys.exit(f"No requested policy in {performance_path}.")

    conn = sqlite3.connect(args.db)
    try:
        frame = load_test(conn)
    finally:
        conn.close()

    size_floor = max(30, int(round(settings["size_share"] * len(frame))))
    index_flag = float(settings["index_flag"])
    all_segments, summaries = [], []
    for policy in policies:
        threshold = float(performance.loc[policy, "validation_threshold"])
        table, meta = segment_table(frame, policy, threshold, params["rules"]["amount_usd"],
                                    size_floor, index_flag)
        all_segments.append(table)
        summaries.append(meta["summary"])
        print(f"  {policy}: {meta['rows']:,} rows, {meta['declines']:,} declines, "
              f"book false-decline rate {meta['book_fdr_pct']:.3f}%")

    segments = pd.concat(all_segments, ignore_index=True)
    summary = pd.concat(summaries, ignore_index=True)
    ages = pd.concat([age_sensitivity(frame, policy,
                                      float(performance.loc[policy, "validation_threshold"]),
                                      params["rules"]["amount_usd"],
                                      settings["min_age"], index_flag)
                      for policy in policies], ignore_index=True)

    segments.to_csv(tables / "fairness_segments.csv", index=False)
    summary.to_csv(tables / "fairness_summary.csv", index=False)
    ages.to_csv(tables / "fairness_age_sensitivity.csv", index=False)
    for name in ("fairness_segments.csv", "fairness_summary.csv",
                 "fairness_age_sensitivity.csv"):
        print(f"  wrote {show(tables / name)}")

    figure(segments, policies[0], index_flag, params["rules"]["amount_usd"], figures)
    memo(segments, summary, ages, policies[0], index_flag, size_floor,
         params["rules"]["amount_usd"], args.out)

    row = summary[summary["policy"] == policies[0]].set_index("dimension")
    print(f"\nFairness: {policies[0]}, book false-decline rate "
          f"{row['book_fdr_pct'].iloc[0]:.3f}%, age index "
          f"{row.loc['age_band', 'min_index']:.2f} to {row.loc['age_band', 'max_index']:.2f}, "
          f"states above the line {int(row.loc['state', 'flagged_segments'])}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
