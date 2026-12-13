"""
drift.py: Phase 6 monitoring of score and feature drift.

    python scripts/drift.py

The model is frozen at the Phase 3 fit. This script asks whether the rows it is
scored on still look like the validation block. Two measures per month:

  PSI   population stability index over decile bins taken from the reference
  KS    Kolmogorov-Smirnov distance between the reference and month scores

PSI is a convention, not a test: below 0.10 is stable, 0.10 to 0.25 is a warning,
above 0.25 is drift. The monthly table also repeats the operating point at the
frozen Phase 3 threshold, so a score shift shows up as a change in declines,
recall and net savings.

Reference: the validation block (2020-04-01 to 2020-06-21).
Months:    full test months, 2020-07 onward. June is partial and excluded.

Outputs
  output/tables/drift_monthly.csv
  output/tables/drift_features.csv
  output/tables/drift_summary.csv
  output/figures/fig10_drift.png
  output/drift_memo.md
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
from scipy.stats import ks_2samp

ROOT = Path(__file__).resolve().parents[1]

NAVY = "#1b3a5c"
RED = "#b03a2e"
GREY = "#8a8f98"
TEAL = "#2a7f62"

# Features worth monitoring with the score. The velocity columns are not stable
# enough month to month on this book to be useful, and category is handled as a
# distribution rather than a numeric PSI.
NUMERIC_FEATURES = ("log_amt", "hour", "age", "city_pop", "merch_km_from_home",
                    "spend_last_24h")
CATEGORICAL_FEATURES = ("category",)

PSI_BANDS = ((0.10, "stable"), (0.25, "warning"), (float("inf"), "drift"))


def show(path: Path) -> str:
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return str(path)


def load_params(path: Path) -> dict:
    with open(path, encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def status(psi: float) -> str:
    for edge, label in PSI_BANDS:
        if psi < edge:
            return label
    return "drift"


def psi(reference: np.ndarray, current: np.ndarray, bins: int = 10) -> float:
    """Population stability index with reference quantile bins.

    Returns 0.0 when the bins cannot be formed (fewer distinct values than bins
    or an empty side), because a constant feature has not moved.
    """
    reference = np.asarray(reference, dtype=float)
    current = np.asarray(current, dtype=float)
    reference = reference[np.isfinite(reference)]
    current = current[np.isfinite(current)]
    if reference.size == 0 or current.size == 0:
        return 0.0

    edges = np.unique(np.quantile(reference, np.linspace(0, 1, bins + 1)))
    if edges.size < 2:
        return 0.0
    edges[0], edges[-1] = -np.inf, np.inf

    ref_share = np.histogram(reference, bins=edges)[0] / reference.size
    cur_share = np.histogram(current, bins=edges)[0] / current.size
    eps = 1e-6
    ref_share = np.clip(ref_share, eps, None)
    cur_share = np.clip(cur_share, eps, None)
    return float(np.sum((cur_share - ref_share) * np.log(cur_share / ref_share)))


def categorical_psi(reference: pd.Series, current: pd.Series) -> float:
    """PSI over categories, shared alphabet, unseen categories go to 'other'."""
    levels = sorted(set(reference.astype(str)) | set(current.astype(str)))
    ref = reference.astype(str).value_counts(normalize=True).reindex(levels, fill_value=0.0)
    cur = current.astype(str).value_counts(normalize=True).reindex(levels, fill_value=0.0)
    eps = 1e-6
    r = np.clip(ref.to_numpy(), eps, None)
    c = np.clip(cur.to_numpy(), eps, None)
    return float(np.sum((c - r) * np.log(c / r)))


def load_scores(conn: sqlite3.Connection, params: dict) -> pd.DataFrame:
    """Validation reference and monthly test rows for the HGB score."""
    split = params["split"]
    reference = pd.read_sql_query(
        """
        SELECT s.trans_num, s.score, s.ts, t.amt, t.is_fraud
        FROM model_scores s JOIN transactions t ON t.trans_num = s.trans_num
        WHERE s.model = 'hist_gradient_boosting'
          AND s.split = 'train' AND s.ts >= ? AND s.ts <= ?
        """,
        conn, params=[f"{split['valid_start']} 00:00:00",
                      f"{split['valid_end']} 23:59:59"],
    )
    current = pd.read_sql_query(
        """
        SELECT s.trans_num, s.score, s.ts, t.amt, t.is_fraud
        FROM model_scores s JOIN transactions t ON t.trans_num = s.trans_num
        WHERE s.model = 'hist_gradient_boosting' AND s.split = 'test'
        """,
        conn,
    )
    for frame in (reference, current):
        frame["month"] = frame["ts"].str.slice(0, 7)
    current = current[current["month"] >= "2020-07"]
    return reference, current


def load_features(conn: sqlite3.Connection, params: dict) -> pd.DataFrame:
    split = params["split"]
    frame = pd.read_sql_query(
        """SELECT ts, amt, hour, age, city_pop, merch_km_from_home, spend_last_24h,
                  category, split
           FROM v_model""", conn)
    frame["month"] = frame["ts"].str.slice(0, 7)
    frame["log_amt"] = np.log1p(frame["amt"])
    in_validation = ((frame["split"] == "train")
                     & (frame["ts"] >= f"{split['valid_start']} 00:00:00")
                     & (frame["ts"] <= f"{split['valid_end']} 23:59:59"))
    frame["block"] = np.where(in_validation, "validation", "current")
    frame.loc[frame["split"] == "test", "block"] = "current"
    return frame


def frozen_threshold(perf_path: Path) -> float:
    perf = pd.read_csv(perf_path)
    row = perf[(perf["period"] == "validation")
               & (perf["model"] == "hist_gradient_boosting")]
    if row.empty:
        raise SystemExit(f"No validation threshold for the HGB model in {perf_path}.")
    return float(row.iloc[0]["threshold"])


def evaluate(frame: pd.DataFrame, threshold: float, costs: dict) -> dict:
    flag = frame["score"].to_numpy() >= threshold
    fraud = frame["is_fraud"].to_numpy() == 1
    amt = frame["amt"].to_numpy()
    caught = fraud & flag
    false = (~fraud) & flag
    share = costs["fraud_loss_share_of_amt"] * (1 - costs["recovery_rate"])
    false_cost = (amt[false] * costs["false_decline_margin_pct"]
                  + costs["false_decline_friction_usd"]).sum()
    pct = lambda a, b: round(100.0 * a / b, 3) if b else np.nan
    return {
        "declines": int(flag.sum()),
        "decline_rate_pct": pct(flag.sum(), len(flag)),
        "fraud_caught_pct": pct(caught.sum(), fraud.sum()),
        "fraud_value_caught_pct": pct(amt[caught].sum(), amt[fraud].sum()),
        "false_decline_rate_pct": pct(false.sum(), (~fraud).sum()),
        "net_savings_usd": round(float(amt[caught].sum() * share - false_cost), 2),
    }


def monthly_table(reference: pd.DataFrame, current: pd.DataFrame,
                  features: pd.DataFrame, threshold: float, costs: dict):
    ref_scores = reference["score"].to_numpy()
    ref_feat = features[features["block"] == "validation"]
    months = sorted(current["month"].unique())
    rows, feature_rows = [], []
    for month in months:
        part = current[current["month"] == month]
        month_feat = features[(features["block"] == "current")
                              & (features["month"] == month)]
        month_psi = {"score": round(psi(ref_scores, part["score"].to_numpy()), 4)}
        for column in NUMERIC_FEATURES:
            value = psi(ref_feat[column], month_feat[column])
            month_psi[column] = round(value, 4)
            feature_rows.append({"month": month, "feature": column,
                                 "psi": round(value, 4)})
        for column in CATEGORICAL_FEATURES:
            value = categorical_psi(ref_feat[column], month_feat[column])
            month_psi[column] = round(value, 4)
            feature_rows.append({"month": month, "feature": column,
                                 "psi": round(value, 4)})

        max_feature = max(v for k, v in month_psi.items() if k != "score")
        result = evaluate(part, threshold, costs)
        rows.append({
            "month": month,
            "rows": int(len(part)),
            "score_psi": month_psi["score"],
            "score_ks": round(float(ks_2samp(ref_scores, part["score"].to_numpy()).statistic), 4),
            "max_feature_psi": round(max_feature, 4),
            "feature_at_max": max((k for k in month_psi if k != "score"),
                                  key=lambda k: month_psi[k]),
            "status": status(max(month_psi["score"], max_feature)),
            "mean_score": round(float(part["score"].mean()), 5),
            "fraud_rate_pct": round(100.0 * float(part["is_fraud"].mean()), 3),
            **result,
        })
    return pd.DataFrame(rows), pd.DataFrame(feature_rows)


def figure(monthly: pd.DataFrame, features: pd.DataFrame, out: Path) -> None:
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.6))
    months = monthly["month"]

    ax.plot(months, monthly["score_psi"], marker="o", color=NAVY, lw=1.8,
            label="model score")
    worst = features.loc[features.groupby("month")["psi"].idxmax()] if not features.empty else None
    if worst is not None:
        ax.plot(worst["month"], worst["psi"], marker="o", color=TEAL, lw=1.4,
                label="worst feature")
        for position, row in enumerate(worst.itertuples()):
            ax.annotate(row.feature, (row.month, row.psi), textcoords="offset points",
                        xytext=(0, 6 + 7 * (position % 2)), fontsize=7, color=TEAL,
                        ha="center")
    ax.axhspan(0, 0.10, color="#eef3f7", zorder=0)
    ax.axhline(0.10, color=GREY, lw=1, ls="--")
    ax.axhline(0.25, color=RED, lw=1, ls="--")
    ax.text(0.02, 0.105, "warning", transform=ax.get_yaxis_transform(),
            fontsize=8, color=GREY, va="bottom")
    ax.text(0.02, 0.255, "drift", transform=ax.get_yaxis_transform(),
            fontsize=8, color=RED, va="bottom")
    ax.set_ylabel("PSI against the validation block")
    ax.set_title("Population stability by month")
    ax.legend(fontsize=8, loc="upper left")
    ax.grid(axis="y", alpha=0.4)
    ax.set_axisbelow(True)
    ax.tick_params(axis="x", labelrotation=45)

    ax2.plot(months, monthly["fraud_caught_pct"], marker="o", color=TEAL, lw=1.8,
             label="fraud caught, count")
    ax2.plot(months, monthly["fraud_value_caught_pct"], marker="s", color=NAVY, lw=1.4,
             label="fraud caught, value")
    ax2.set_ylabel("Recall at the frozen threshold, %")
    ax2.set_ylim(0, 105)
    ax2b = ax2.twinx()
    ax2b.bar(months, monthly["net_savings_usd"] / 1e3, color="#dbe4ec", width=0.5,
             zorder=0)
    ax2b.set_ylabel("Net savings, $ thousands", color=GREY)
    ax2b.tick_params(axis="y", colors=GREY)
    ax2.set_zorder(ax2b.get_zorder() + 1)
    ax2.patch.set_visible(False)
    ax2.set_title("Operating point at the frozen Phase 3 threshold")
    ax2.legend(fontsize=8, loc="lower left")
    ax2.grid(axis="y", alpha=0.35)
    ax2.set_axisbelow(True)
    ax2.tick_params(axis="x", labelrotation=45)

    fig.tight_layout()
    fig.savefig(out / "fig10_drift.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  wrote {show(out / 'fig10_drift.png')}")


def memo(monthly: pd.DataFrame, summary: pd.DataFrame, out: Path) -> None:
    worst = summary.iloc[0]
    lines = [
        "# Drift check",
        "",
        "The model is frozen at the Phase 3 fit. Each month of the test file is compared",
        "with the validation block on the score and on the features the model uses.",
        "",
        f"- Months checked: {monthly['month'].min()} to {monthly['month'].max()}",
        f"- Reference: validation block, {int(worst['reference_rows']):,} transactions",
        "- Metric: PSI over decile bins, warning at 0.10, drift at 0.25",
        f"- Highest score PSI: {worst['max_psi']:.3f} in {worst['worst_month']}",
        f"- Highest feature PSI: {worst['worst_feature']} at "
        f"{worst['worst_feature_psi']:.3f} in {worst['worst_feature_month']}",
        "",
        "| Month | Rows | Score PSI | KS | Highest feature PSI | Status | Recall | False declines | Net |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for row in monthly.itertuples():
        lines.append(
            f"| {row.month} | {row.rows:,} | {row.score_psi:.3f} | {row.score_ks:.3f} | "
            f"{row.feature_at_max} {row.max_feature_psi:.3f} | {row.status} | "
            f"{row.fraud_caught_pct:.1f}% | {row.false_decline_rate_pct:.2f}% | "
            f"${row.net_savings_usd:,.0f} |")
    lines += [
        "",
        "PSI is a monitoring convention, not a hypothesis test. A value under 0.10 means",
        "the bins still hold roughly the share they held on validation. The test file is",
        "synthetic and drawn from one generator, so a stable month here is weaker evidence",
        "than the same chart would be on real traffic.",
        "",
        "The operating point uses the Phase 3 threshold, frozen at a 1% false-decline rate",
        "on validation. It is shown so that a score shift becomes a change in declines and",
        "recall rather than a number on its own.",
        "",
    ]
    (out / "drift_memo.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"  wrote {show(out / 'drift_memo.md')}")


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
        has_scores = conn.execute(
            "SELECT name FROM sqlite_master WHERE name = 'model_scores'").fetchone()
        has_view = conn.execute(
            "SELECT name FROM sqlite_master WHERE name = 'v_model'").fetchone()
    finally:
        conn.close()
    if not has_scores:
        sys.exit("model_scores missing. Run scripts/model.py first.")
    if not has_view:
        sys.exit("v_model missing. Run scripts/features.py first.")

    threshold = frozen_threshold(tables / "model_performance.csv")
    conn = sqlite3.connect(args.db)
    try:
        reference, current = load_scores(conn, params)
        features = load_features(conn, params)
    finally:
        conn.close()
    if current.empty:
        sys.exit("No test months from 2020-07 onward. Check the split dates.")

    monthly, feature_table = monthly_table(reference, current, features, threshold,
                                           params["costs"])
    summary = pd.DataFrame([{
        "reference_rows": int(len(reference)),
        "months": int(len(monthly)),
        "max_psi": float(monthly["score_psi"].max()),
        "mean_score_psi": round(float(monthly["score_psi"].mean()), 4),
        "worst_month": monthly.loc[monthly["score_psi"].idxmax(), "month"],
        "worst_feature_month": monthly.loc[monthly["max_feature_psi"].idxmax(), "month"],
        "worst_feature": monthly.loc[monthly["max_feature_psi"].idxmax(), "feature_at_max"],
        "worst_feature_psi": float(monthly["max_feature_psi"].max()),
        "threshold": threshold,
        "status": status(float(max(monthly["score_psi"].max(),
                                   monthly["max_feature_psi"].max()))),
        "months_in_warning": int((monthly["status"] != "stable").sum()),
    }])

    monthly.to_csv(tables / "drift_monthly.csv", index=False)
    feature_table.to_csv(tables / "drift_features.csv", index=False)
    summary.to_csv(tables / "drift_summary.csv", index=False)
    for name in ("drift_monthly.csv", "drift_features.csv", "drift_summary.csv"):
        print(f"  wrote {show(tables / name)}")

    figure(monthly, feature_table, figures)
    memo(monthly, summary, args.out)

    row = summary.iloc[0]
    print(f"\nDrift: {row['months']} months, score PSI max {row['max_psi']:.3f} "
          f"({row['worst_month']}), worst feature {row['worst_feature']} "
          f"{row['worst_feature_psi']:.3f} ({row['worst_feature_month']}), "
          f"status {row['status']}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
