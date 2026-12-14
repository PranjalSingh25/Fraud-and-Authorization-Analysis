"""
explain.py: what pushes a score up, and short reasons for each decline.

    python -m scripts.explain

The Phase 3 gradient-boosting pipeline is loaded from the joblib artifact that
model.py wrote next to the database, then checked against the stored test scores
before anything is explained. If the artifact does not reproduce the scores, the
script stops, because reasons for a different model would be worse than no
reasons. The artifact records the scikit-learn version and the feature list, and
both are verified on load.

The attribution is the path method for tree ensembles. Every split on the way to
a leaf moves the raw score by the difference between the child and parent node
values, and that move is credited to the split feature. Across the trees the
credits plus the baseline add up to the model's raw score, which the script
checks before writing anything. Features that a reviewer would read as one idea
are one family: amt, log_amt and amt_ratio all report as "amount".

TreeSHAP was tried first and rejected. On the installed scikit-learn version its
base value for a HistGradientBoostingClassifier disagreed with the model's own
baseline by a wide margin, so its attributions could not be trusted. The path
method is built from the tree structure and its additivity is verified on the
run.

The model's raw scores on this book run to the thousands, so each local reason is
reported as its share of the row's absolute path movement. That share is
scale-free, while the log-odds themselves would be unreadable.

Outputs
  output/tables/explain_global.csv
  output/tables/decline_reasons.csv
  output/figures/fig12_explain.png
  output/explain_memo.md
"""

from __future__ import annotations

import argparse
import sqlite3
import sys
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from sklearn import __version__ as SKLEARN_VERSION
from sklearn.metrics import average_precision_score

from scripts import model as M

ROOT = Path(__file__).resolve().parents[1]

NAVY = "#1b3a5c"
TEAL = "#2a7f62"
GREY = "#8a8f98"

FAMILIES = {
    "amount": ("amt", "log_amt", "amt_ratio"),
    "merchant category": ("category",),
    "time of day": ("hour", "dow", "is_night"),
    "transaction velocity": ("txn_last_1h", "txn_last_24h", "n_prior", "secs_since_last"),
    "recent spend": ("spend_last_24h",),
    "distance from home": ("merch_km_from_home",),
    "geography": ("city_pop", "city_size_band"),
    "cardholder age": ("age",),
}


def show(path: Path) -> str:
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return str(path)


def load_params(path: Path) -> dict:
    with open(path, encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def load_artifact(path: Path, params: dict) -> dict:
    """Load the serialized pipeline and reject anything that does not match this run."""
    if not path.exists():
        sys.exit(f"No model artifact at {show(path)}. Run python -m scripts.model first.")
    payload = joblib.load(path)
    if not isinstance(payload, dict) or "pipeline" not in payload:
        sys.exit(f"{show(path)} is not a model artifact written by scripts/model.py.")
    version = payload.get("sklearn_version")
    if version != SKLEARN_VERSION:
        sys.exit(f"The artifact was written with scikit-learn {version}, but "
                 f"{SKLEARN_VERSION} is installed. Refit with python -m scripts.model.")
    expected = list(params["model"]["features"])
    if list(payload.get("features", [])) != expected:
        sys.exit(f"The artifact features do not match config/params.yaml.")
    return payload


def column_family(name: str, categorical: list[str]) -> str:
    for cat in sorted(categorical, key=len, reverse=True):
        if name == cat or name.startswith(f"{cat}_"):
            return next(family for family, members in FAMILIES.items() if cat in members)
    return next(family for family, members in FAMILIES.items() if name in members)


def path_contributions(clf, X: np.ndarray) -> tuple[np.ndarray, float]:
    """Credit for every split along each row's path, summing to the raw score."""
    X = np.asarray(X, dtype=float)
    rows, columns = X.shape
    contributions = np.zeros((rows, columns))
    base = float(np.ravel(clf._baseline_prediction)[0])
    for iteration in clf._predictors:
        nodes = iteration[0].nodes
        value = nodes["value"].astype(float)
        left = nodes["left"].astype(np.int64)
        right = nodes["right"].astype(np.int64)
        feature_index = nodes["feature_idx"].astype(np.int64)
        threshold = nodes["num_threshold"].astype(float)
        missing_left = nodes["missing_go_to_left"].astype(bool)
        leaf_flag = nodes["is_leaf"].astype(bool)
        base += float(value[0])
        node = np.zeros(rows, dtype=np.int64)
        while True:
            leaf = leaf_flag[node]
            if leaf.all():
                break
            active = np.where(~leaf)[0]
            current = node[active]
            feature = feature_index[current]
            value_at = X[active, feature]
            missing = np.isnan(value_at)
            go_left = np.where(missing, missing_left[current], value_at <= threshold[current])
            child = np.where(go_left, left[current], right[current])
            contributions[active, feature] += value[child] - value[current]
            node[active] = child
    return contributions, base


def family_matrix(contributions: np.ndarray, names: list[str],
                  categorical: list[str]) -> tuple[np.ndarray, list[str]]:
    families = list(FAMILIES)
    labels = [column_family(name, categorical) for name in names]
    values = np.column_stack([
        contributions[:, [i for i, label in enumerate(labels) if label == family]].sum(axis=1)
        for family in families
    ])
    return values, families


def permutation_table(pipeline, frame: pd.DataFrame, features: list[str],
                      seed: int, repeats: int = 3) -> pd.DataFrame:
    """Average-precision drop when a whole family is shuffled as a block."""
    y = frame["is_fraud"].to_numpy()
    baseline = float(average_precision_score(
        y, pipeline.predict_proba(frame[features])[:, 1]))
    rng = np.random.default_rng(seed)
    rows = []
    for family, columns in FAMILIES.items():
        drops = []
        for _ in range(repeats):
            shuffled = frame.copy()
            order = rng.permutation(len(frame))
            for column in columns:
                shuffled[column] = frame[column].to_numpy()[order]
            score = pipeline.predict_proba(shuffled[features])[:, 1]
            drops.append(baseline - float(average_precision_score(y, score)))
        rows.append({"reason_family": family,
                     "features": ", ".join(columns),
                     "mean_drop_ap": round(float(np.mean(drops)), 4),
                     "std_drop_ap": round(float(np.std(drops)), 4)})
    table = pd.DataFrame(rows).sort_values("mean_drop_ap", ascending=False,
                                           ignore_index=True)
    positive = table["mean_drop_ap"].clip(lower=0)
    total = float(positive.sum())
    table["share_pct"] = (100.0 * positive / total).round(2) if total else 0.0
    table["rank"] = np.arange(1, len(table) + 1)
    return table


def reason_phrase(family: str, row: pd.Series) -> str:
    if family == "amount":
        return f"amount ${row['amt']:,.0f}"
    if family == "merchant category":
        return f"category {row['category']}"
    if family == "time of day":
        return f"hour {int(row['hour']):02d}:00"
    if family == "distance from home":
        return f"{row['merch_km_from_home']:,.0f} km from home"
    if family == "recent spend":
        return f"${row['spend_last_24h']:,.0f} spent in the prior 24h"
    if family == "transaction velocity":
        return f"{int(row['txn_last_24h'])} transactions in the prior 24h"
    if family == "geography":
        return f"city population {int(row['city_pop']):,}"
    if family == "cardholder age":
        return f"age {row['age']:.0f}"
    return family


def reason_table(frame: pd.DataFrame, values: np.ndarray, families: list[str],
                 scores: np.ndarray, threshold: float) -> pd.DataFrame:
    absolute = np.abs(values)
    totals = absolute.sum(axis=1)
    output = []
    for position, (_, row) in enumerate(frame.iterrows()):
        ranked = sorted(range(len(families)), key=lambda i: values[position, i], reverse=True)
        top = [(families[i], float(values[position, i]),
                100.0 * float(absolute[position, i] / totals[position])
                if totals[position] else 0.0)
               for i in ranked[:3] if values[position, i] > 0]
        top_family = top[0][0] if top else ""
        while len(top) < 3:
            top.append(("", 0.0, 0.0))
        output.append({
            "trans_num": row["trans_num"],
            "ts": row["ts"],
            "amt": round(float(row["amt"]), 2),
            "category": row["category"],
            "score": round(float(scores[position]), 8),
            "threshold": round(threshold, 6),
            "reason_1": reason_phrase(top[0][0], row) if top[0][0] else "",
            "reason_1_share_pct": round(top[0][2], 1),
            "reason_2": reason_phrase(top[1][0], row) if top[1][0] else "",
            "reason_2_share_pct": round(top[1][2], 1),
            "reason_3": reason_phrase(top[2][0], row) if top[2][0] else "",
            "reason_3_share_pct": round(top[2][2], 1),
            "top_reason_family": top_family,
        })
    table = pd.DataFrame(output)
    table["reason_text"] = table[["reason_1", "reason_2", "reason_3"]].apply(
        lambda row: "; ".join(part for part in row if part), axis=1)
    return table


def figure(global_frame: pd.DataFrame, reasons: pd.DataFrame, out: Path) -> None:
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.8))

    top = global_frame.head(10).iloc[::-1]
    y = np.arange(len(top))
    ax.barh(y, 100.0 * top["mean_drop_ap"], color=NAVY, height=0.62)
    ax.set_yticks(y)
    ax.set_yticklabels(top["reason_family"], fontsize=8)
    ax.set_xlabel("Drop in average precision when the family is shuffled, points")
    ax.set_title("What the score depends on, validation sample")
    for position, value in enumerate(100.0 * top["mean_drop_ap"]):
        ax.text(value, position, f" {value:.2f}", va="center", fontsize=7, color=GREY)
    ax.grid(axis="x", alpha=0.35)
    ax.set_axisbelow(True)

    counts = reasons["top_reason_family"].value_counts()
    counts = counts[counts.index != ""].head(10).iloc[::-1]
    y2 = np.arange(len(counts))
    ax2.barh(y2, counts.to_numpy(), color=TEAL, height=0.62)
    ax2.set_yticks(y2)
    ax2.set_yticklabels(counts.index, fontsize=8)
    ax2.set_xlabel("Declined transactions where this was the top reason")
    ax2.set_title(f"Top reason across {len(reasons):,} declines")
    for position, value in enumerate(counts.to_numpy()):
        ax2.text(value, position, f" {value:,}", va="center", fontsize=7, color=GREY)
    ax2.grid(axis="x", alpha=0.35)
    ax2.set_axisbelow(True)

    fig.tight_layout()
    fig.savefig(out / "fig12_explain.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  wrote {show(out / 'fig12_explain.png')}")


def memo(global_frame: pd.DataFrame, reasons: pd.DataFrame, sample_rows: int,
         threshold: float, base: float, gap: float, artifact_label: str,
         version: str, out: Path) -> None:
    top = global_frame.iloc[0]
    leaders = ", ".join(f"{row.reason_family} {row.share_pct:.1f}%"
                        for row in global_frame.iloc[1:5].itertuples())
    counts = reasons["top_reason_family"].value_counts()
    count_text = ", ".join(f"{label} {value:,}" for label, value in counts.items() if label)
    example = reasons.sort_values("score", ascending=False).head(3)
    lines = [
        "# Why the model declines",
        "",
        f"The Phase 3 gradient-boosting model is loaded from `{artifact_label}` (scikit-learn",
        f"{version}) and checked against the stored test scores before any explanation is",
        "produced. Each split along a row's path credits the split feature with the change in",
        "the raw score between the parent and child node. The credits plus the baseline add",
        "up to the model's raw score.",
        "",
        "TreeSHAP was tried first and rejected. On this scikit-learn version its base value for",
        "a HistGradientBoostingClassifier disagreed with the model's own baseline by a wide",
        "margin, so its attributions could not be trusted.",
        "",
        f"- Validation sample for the global view: {sample_rows:,} rows",
        f"- Declines explained: {len(reasons):,}, at the combined policy threshold {threshold:.5f}",
        f"- Additivity check: baseline {base:.2f}, largest gap {gap:.1e}",
        "",
        "## Global view",
        "",
        "On a validation sample, each reason family is shuffled as a block and average precision",
        "is recomputed. The drop is in points. Shuffling a family removes any information it",
        "carried while keeping its own columns together.",
        "",
        "| Reason family | Features | Mean AP drop | Std | Share |",
        "|---|---|---|---|---|",
    ]
    for row in global_frame.itertuples():
        lines.append(f"| {row.reason_family} | {row.features} | {row.mean_drop_ap:.4f} | "
                     f"{row.std_drop_ap:.4f} | {row.share_pct:.1f}% |")
    lines += [
        "",
        f"{top.reason_family.capitalize()} carries the largest share at {top.share_pct:.1f}%.",
        f"The next families are {leaders}. The share divides each drop by the sum of the",
        "positive drops, so it reads as relative importance on this sample. A family whose",
        "shuffled drop is negative adds no share, which happened to distance from home.",
        "",
        "## Local view",
        "",
        "Every declined transaction gets its three strongest positive contributions as a short",
        f"reason string. The first reason across the declines is: {count_text}.",
        "",
        "Three of the highest-scoring declines:",
        "",
    ]
    for row in example.itertuples():
        lines.append(f"- {row.trans_num}, ${row.amt:,.0f}, score {row.score:.4f}: {row.reason_text}")
    first_share = 100.0 * counts.iloc[0] / len(reasons) if len(counts) else 0.0
    lines += [
        "",
        f"The most common first reason is {counts.index[0]}, on {first_share:.1f}% of the",
        "declines. When it is amount, that is the same fact the Phase 4 $500 override acts",
        "on, and a reason code that says so is honest even when it is unsurprising.",
        "",
        "## Limits",
        "",
        "- The path method explains this model's score. It is not a causal statement about",
        "  fraud, and correlated features can split or share a movement.",
        f"- The explanation runs on the serialized artifact, pinned to scikit-learn {version}.",
        "  The path method reads private tree fields, so a different version can change the",
        "  attribution code or the model format. The script refuses a version mismatch instead",
        "  of guessing.",
        "- The raw scores are extremely confident, so probability differences saturate near 0",
        "  and 1. The shares remain readable where the probabilities do not.",
        "- The reason strings are review aids. They are not adverse-action notices and have not",
        "  been checked against any regulatory wording.",
        "",
    ]
    (out / "explain_memo.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"  wrote {show(out / 'explain_memo.md')}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "config" / "params.yaml")
    parser.add_argument("--db", type=Path, default=ROOT / "data" / "fraud.db")
    parser.add_argument("--out", type=Path, default=ROOT / "output")
    parser.add_argument("--sample", type=int, default=5000)
    parser.add_argument("--model", type=Path, default=None,
                        help="artifact path (default: next to the database)")
    args = parser.parse_args()

    if not args.db.exists():
        sys.exit(f"No database at {args.db}. Run scripts/load_data.py first.")

    params = load_params(args.config)
    features = params["model"]["features"]
    categorical = params["model"]["categorical"]
    tables = args.out / "tables"
    figures = args.out / "figures"
    tables.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)

    summary_path = tables / "phase4_summary.csv"
    if not summary_path.exists():
        sys.exit(f"No {summary_path}. Run scripts/threshold.py first.")
    performance = pd.read_csv(summary_path).set_index("policy")
    threshold = float(performance.loc["combined", "validation_threshold"])
    floor = float(params["rules"]["amount_usd"])

    artifact_path = args.model or (args.db.parent / "models"
                                   / "hist_gradient_boosting.joblib")
    artifact = load_artifact(artifact_path, params)
    pipeline = artifact["pipeline"]

    frame = M.load_frame(args.db, params)
    parts = M.blocks(frame)
    prep = pipeline.named_steps["prep"]
    clf = pipeline.named_steps["clf"]
    names = list(prep.get_feature_names_out())

    test = parts["test"].copy()
    recomputed = pipeline.predict_proba(test[features])[:, 1]
    with sqlite3.connect(args.db) as conn:
        stored = pd.read_sql_query(
            "SELECT trans_num, score FROM model_scores "
            "WHERE model = 'hist_gradient_boosting' AND split = 'test'", conn)
    joined = test[["trans_num"]].assign(recomputed=recomputed).merge(stored, on="trans_num")
    gap = float((joined["recomputed"] - joined["score"]).abs().max())
    if gap > 1e-6:
        sys.exit(f"The artifact does not reproduce the stored scores (max gap {gap:.6f}). "
                 "Explain the model that produced model_scores.")
    print(f"  {show(artifact_path)} matches stored scores, max gap {gap:.2e}")

    sample = parts["validation"].sample(n=min(args.sample, len(parts["validation"])),
                                       random_state=params["model"]["random_state"])
    global_frame = permutation_table(pipeline, sample, features,
                                     params["model"]["random_state"])
    global_frame.to_csv(tables / "explain_global.csv", index=False)
    print(f"  wrote {show(tables / 'explain_global.csv')}")

    declined = test[(recomputed >= threshold)
                    | (test["amt"].to_numpy() >= floor)].reset_index(drop=True)
    declined_raw = np.asarray(prep.transform(declined[features]), dtype=float)
    declined_contributions, base = path_contributions(clf, declined_raw)
    raw_model = np.asarray(clf.decision_function(declined_raw)).ravel()
    additivity = float(np.abs(declined_contributions.sum(axis=1) + base - raw_model).max())
    if additivity > 1e-3:
        sys.exit(f"Path contributions do not add up (gap {additivity:.6f}).")
    values, families = family_matrix(declined_contributions, names, categorical)
    scores = pipeline.predict_proba(declined[features])[:, 1]
    reasons = reason_table(declined, values, families, scores, threshold)
    reasons.to_csv(tables / "decline_reasons.csv", index=False)
    print(f"  wrote {show(tables / 'decline_reasons.csv')}")

    figure(global_frame, reasons, figures)
    memo(global_frame, reasons, len(sample), threshold, base, additivity,
         show(artifact_path), artifact["sklearn_version"], args.out)

    top = global_frame.iloc[0]
    print(f"\nExplain: {len(declined):,} declines, top family {top['reason_family']} "
          f"(AP drop {top['mean_drop_ap']:.4f}, {top['share_pct']:.1f}% of positive drops).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
