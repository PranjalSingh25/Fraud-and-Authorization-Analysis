"""
merchant.py: does merchant identity add anything beyond category?

    python scripts/merchant.py

The open question from Phase 1 is whether the `merchant` field is informative
once `category` is in the model. Merchant is high-cardinality, so it enters as a
target encoding: the smoothed fraud rate of the merchant, learned from past rows
only.

The scheme is time-aware in three places:

  fit        a row sees only earlier fit rows (expanding, shifted by one)
  validation the rate comes from the fit block
  test       the rate comes from fit plus validation, never from test labels

A merchant with no history gets the book rate. Smoothing pulls thin merchants
toward the book rate with `prior_strength` pseudo-rows.

The test is a straight comparison. The Phase 3 model is refit with and without
the encoding, both are scored on validation, and a bootstrap over cards puts an
interval on the average-precision gain. The feature is adopted only if the gain
clears `adopt_gain_ap` and the interval stays above zero. Test scores are
reported for the record; the choice is made on validation.

Outputs
  output/tables/merchant_encoding.csv
  output/tables/merchant_summary.csv
  output/tables/merchant_bootstrap.csv
  output/tables/merchant_decision.csv
  output/figures/fig14_merchant.png
  output/merchant_memo.md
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
import textwrap
import yaml
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import model as M  # noqa: E402

NAVY = "#1b3a5c"
TEAL = "#2a7f62"
GREY = "#8a8f98"


def show(path: Path) -> str:
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return str(path)


def load_params(path: Path) -> dict:
    with open(path, encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def expanding_rate(frame: pd.DataFrame, prior_strength: float,
                   global_rate: float) -> pd.Series:
    """Merchant rate from earlier rows in the same block, shifted past the row."""
    ordered = frame.sort_values("ts", kind="mergesort")
    count = ordered.groupby("merchant").cumcount()
    fraud = ordered.groupby("merchant")["is_fraud"].cumsum() - ordered["is_fraud"]
    rate = (fraud + prior_strength * global_rate) / (count + prior_strength)
    return rate.reindex(frame.index)


def merchant_stats(frame: pd.DataFrame) -> pd.DataFrame:
    stats = frame.groupby("merchant")["is_fraud"].agg(["size", "sum"])
    return stats.rename(columns={"size": "n", "sum": "fraud"})


def aggregate_rate(stats: pd.DataFrame, merchants: pd.Series, prior_strength: float,
                   global_rate: float) -> pd.Series:
    rate = ((stats["fraud"] + prior_strength * global_rate)
            / (stats["n"] + prior_strength))
    return merchants.map(rate).fillna(global_rate).astype(float)


def fit_hgb(features: list[str], categorical: list[str], params: dict):
    model = params["model"]
    numeric = [name for name in features if name not in categorical]
    pipeline = Pipeline([
        ("prep", ColumnTransformer([
            ("num", "passthrough", numeric),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical),
        ], verbose_feature_names_out=False)),
        ("clf", HistGradientBoostingClassifier(
            max_iter=model["max_iter"],
            learning_rate=model["learning_rate"],
            max_leaf_nodes=model["max_leaf_nodes"],
            random_state=model["random_state"],
            early_stopping=False,
        )),
    ])
    return pipeline


def scores_of(pipeline, frame: pd.DataFrame, features: list[str]) -> np.ndarray:
    return pipeline.predict_proba(frame[features])[:, 1]


def metrics(frame: pd.DataFrame, score: np.ndarray) -> dict:
    y = frame["is_fraud"].to_numpy()
    return {
        "rows": int(len(frame)),
        "fraud_rate_pct": round(100.0 * float(y.mean()), 3),
        "average_precision": round(float(average_precision_score(y, score)), 4),
        "roc_auc": round(float(roc_auc_score(y, score)), 4),
    }


def bootstrap_delta(frame: pd.DataFrame, base: np.ndarray, candidate: np.ndarray,
                    cards: np.ndarray, iterations: int, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    unique = pd.unique(cards)
    positions = {card: np.where(cards == card)[0] for card in unique}
    y = frame["is_fraud"].to_numpy()
    deltas = []
    for _ in range(iterations):
        draw = rng.choice(unique, size=len(unique), replace=True)
        index = np.concatenate([positions[card] for card in draw])
        deltas.append(average_precision_score(y[index], candidate[index])
                      - average_precision_score(y[index], base[index]))
    deltas = np.asarray(deltas)
    return {
        "iterations": iterations,
        "cards": int(len(unique)),
        "delta_ap": round(float(deltas.mean()), 4),
        "low": round(float(np.quantile(deltas, 0.025)), 4),
        "high": round(float(np.quantile(deltas, 0.975)), 4),
    }


def encoding_table(fit: pd.DataFrame, validation: pd.DataFrame, test: pd.DataFrame,
                   params: dict) -> pd.DataFrame:
    settings = params["merchant"]
    global_rate = float(fit["is_fraud"].mean())
    prior = pd.concat([fit, validation])
    rows = []
    for merchant in sorted(set(test["merchant"])):
        fit_rows = fit[fit["merchant"] == merchant]
        test_rows = test[test["merchant"] == merchant]
        n_fit = int(len(fit_rows))
        fraud_fit = int(fit_rows["is_fraud"].sum())
        rate = ((fraud_fit + settings["prior_strength"] * global_rate)
                / (n_fit + settings["prior_strength"]))
        n_test = int(len(test_rows))
        fraud_test = int(test_rows["is_fraud"].sum())
        rows.append({
            "merchant": merchant,
            "n_fit": n_fit,
            "fraud_fit": fraud_fit,
            "rate_fit_pct": round(100.0 * (fraud_fit / n_fit if n_fit else global_rate), 3),
            "smoothed_rate_pct": round(100.0 * float(rate), 3),
            "n_test": n_test,
            "fraud_test": fraud_test,
            "rate_test_pct": round(100.0 * (fraud_test / n_test if n_test else np.nan), 3),
            "size_ok": bool(n_test >= settings["min_rows"]),
        })
    table = pd.DataFrame(rows).sort_values("smoothed_rate_pct", ascending=False,
                                           ignore_index=True)
    table["rank"] = np.arange(1, len(table) + 1)
    return table


def figure(encoding: pd.DataFrame, summary: pd.DataFrame, delta: dict,
           out: Path) -> None:
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.8))

    part = encoding[encoding["size_ok"]]
    sizes = 6.0 + 22.0 * np.sqrt(part["n_test"] / part["n_test"].max())
    ax.scatter(part["rate_fit_pct"], part["rate_test_pct"], s=sizes, alpha=0.45,
               color=NAVY, edgecolor="none")
    limit = max(part["rate_fit_pct"].max(), part["rate_test_pct"].max()) * 1.05
    ax.plot([0, limit], [0, limit], color=GREY, linewidth=1, linestyle="--")
    ax.set_xlim(0, limit)
    ax.set_ylim(0, limit)
    ax.set_xlabel("Merchant fraud rate on the fit block, %")
    ax.set_ylabel("Observed fraud rate on test, %")
    ax.set_title(f"Merchant rate, {len(part)} merchants with {int(part['n_test'].min()):,}+ test rows")
    ax.grid(alpha=0.3)
    ax.set_axisbelow(True)

    labels = ["Base model", "With merchant rate"]
    validation = summary[(summary["split"] == "validation")]
    test = summary[(summary["split"] == "test")]
    x = np.arange(2)
    ax2.bar(x - 0.19, validation["average_precision"], 0.36, color=NAVY,
            label="Validation")
    ax2.bar(x + 0.19, test["average_precision"], 0.36, color=TEAL, label="Test")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels)
    ax2.set_ylabel("Average precision")
    ax2.set_title(f"Merchant rate delta on validation: {delta['delta_ap']:+.4f} "
                  f"({delta['low']:+.4f} to {delta['high']:+.4f})")
    for position, value in enumerate(validation["average_precision"]):
        ax2.text(position - 0.19, value, f" {value:.3f}", ha="center", va="bottom",
                 fontsize=7, color=GREY)
    for position, value in enumerate(test["average_precision"]):
        ax2.text(position + 0.19, value, f" {value:.3f}", ha="center", va="bottom",
                 fontsize=7, color=GREY)
    ax2.legend(frameon=False, fontsize=8)
    ax2.grid(axis="y", alpha=0.3)
    ax2.set_axisbelow(True)

    fig.tight_layout()
    fig.savefig(out / "fig14_merchant.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  wrote {show(out / 'fig14_merchant.png')}")


def memo(summary: pd.DataFrame, encoding: pd.DataFrame, delta: dict,
         decision: dict, params: dict, out: Path) -> None:
    base_val = float(summary[(summary["split"] == "validation")
                             & (summary["model"] == "base")]["average_precision"].iloc[0])
    cand_val = float(summary[(summary["split"] == "validation")
                             & (summary["model"] == "candidate")]["average_precision"].iloc[0])
    base_test = float(summary[(summary["split"] == "test")
                              & (summary["model"] == "base")]["average_precision"].iloc[0])
    cand_test = float(summary[(summary["split"] == "test")
                              & (summary["model"] == "candidate")]["average_precision"].iloc[0])
    top = encoding[encoding["size_ok"]].head(5)
    top_text = "; ".join(f"{row.merchant} {row.smoothed_rate_pct:.2f}%"
                         for row in top.itertuples())
    settings = params["merchant"]
    lines = [
        "# Merchant identity as a target encoding",
        "",
        "Phase 1 left one question open: does the `merchant` field add anything once",
        "`category` is in the model? It is high-cardinality, so it enters as a smoothed",
        "target encoding and never as a raw identifier.",
        "",
        "The encoding is time-aware. A fit row sees only earlier fit rows. A validation row",
        "sees the fit block, and a test row sees fit plus validation. No row sees its own",
        "label, and no test label is used to build a feature. A merchant without history",
        "falls back to the book rate, and thinning pulls a merchant toward the book rate",
        f"with {int(settings['prior_strength'])} pseudo-rows.",
        "",
        "## Result",
        "",
        "| Model | Split | Rows | Average precision | ROC AUC |",
        "|---|---|---|---|---|",
    ]
    for row in summary.itertuples():
        lines.append(f"| {row.model} | {row.split} | {int(row.rows):,} | "
                     f"{row.average_precision:.4f} | {row.roc_auc:.4f} |")
    direction = "rises" if cand_val > base_val else "falls"
    disagreement = (cand_test > base_test) != (cand_val > base_val)
    if disagreement:
        reading = ("The validation and test answers point in different directions. The "
                   "encoding is chosen on validation, where it does not pay, and the test "
                   "gain is not evidence for a feature that lost on the block used to "
                   "choose it. The disagreement is itself a reason to be cautious about "
                   "merchant identity on this file, and a second validation window would "
                   "be needed before adopting it.")
    else:
        reading = ("The validation and test answers point the same way, which makes the "
                   "decision less dependent on the choice of block.")
    lines += [
        "",
        f"Validation average precision {direction} from {base_val:.4f} to {cand_val:.4f}, a",
        f"bootstrap mean change of {delta['delta_ap']:+.4f} with an interval of",
        f"{delta['low']:+.4f} to {delta['high']:+.4f} over {delta['iterations']} resamples.",
        f"Test goes from {base_test:.4f} to {cand_test:.4f}.",
        "",
    ]
    lines += textwrap.fill(reading, width=88).splitlines()
    lines += [
        "",
        f"Decision: {decision['decision']}. {decision['reason']}",
        "",
        "## Largest merchants by encoded rate",
        "",
        f"Among merchants with at least {int(settings['min_rows']):,} test rows, the highest",
        f"smoothed rates are {top_text}.",
        "",
        "The scatter compares the fit rate with the observed test rate. Points near the",
        "diagonal would mean the merchant rate carried forward; the spread above and below",
        "it is the part a target encoding cannot know in advance.",
        "",
        "## Limits",
        "",
        "- The merchant list is synthetic. Sparkov assigns a fixed merchant pool and its",
        "  generator decides which merchant sees fraud, so a merchant effect here is partly",
        "  the generator's recipe. A real book needs a merchant master and a stable history.",
        "- A target encoding leaks if it is built carelessly. This page builds it from earlier",
        "  rows only, but a production feature store would need the same discipline and a",
        "  backfill check.",
        "- The comparison is one model class on one validation block. A different encoder or",
        "  a different model could reach a different decision.",
        "",
    ]
    (out / "merchant_memo.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"  wrote {show(out / 'merchant_memo.md')}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "config" / "params.yaml")
    parser.add_argument("--db", type=Path, default=ROOT / "data" / "fraud.db")
    parser.add_argument("--out", type=Path, default=ROOT / "output")
    args = parser.parse_args()

    if not args.db.exists():
        sys.exit(f"No database at {args.db}. Run scripts/load_data.py first.")

    params = load_params(args.config)
    settings = params["merchant"]
    features = list(params["model"]["features"])
    categorical = list(params["model"]["categorical"])
    tables = args.out / "tables"
    figures = args.out / "figures"
    tables.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)

    frame = M.load_frame(args.db, params)
    with sqlite3.connect(args.db) as conn:
        extra = pd.read_sql_query(
            "SELECT trans_num, merchant, card_id FROM transactions", conn)
    frame = frame.merge(extra, on="trans_num", how="left", validate="one_to_one")
    parts = M.blocks(frame)
    fit, validation, test = parts["fit"], parts["validation"], parts["test"]
    global_rate = float(fit["is_fraud"].mean())

    fit_encoding = fit.copy()
    fit_encoding["merchant_rate"] = expanding_rate(fit, settings["prior_strength"],
                                                   global_rate)
    validation_encoding = validation.copy()
    validation_encoding["merchant_rate"] = aggregate_rate(
        merchant_stats(fit), validation["merchant"], settings["prior_strength"],
        global_rate)
    prior = pd.concat([fit, validation])
    test_encoding = test.copy()
    test_encoding["merchant_rate"] = aggregate_rate(
        merchant_stats(prior), test["merchant"], settings["prior_strength"],
        global_rate)

    base = fit_hgb(features, categorical, params).fit(fit[features],
                                                      fit["is_fraud"].to_numpy())
    candidate_features = features + ["merchant_rate"]
    candidate = fit_hgb(candidate_features, categorical, params).fit(
        fit_encoding[candidate_features], fit_encoding["is_fraud"].to_numpy())

    rows = []
    for name, pipeline, columns in (("base", base, features),
                                    ("candidate", candidate, candidate_features)):
        for split, part in (("validation", validation_encoding),
                            ("test", test_encoding)):
            score = scores_of(pipeline, part, columns)
            row = {"model": name, "split": split}
            row.update(metrics(part, score))
            rows.append(row)
    summary = pd.DataFrame(rows)
    summary.to_csv(tables / "merchant_summary.csv", index=False)
    print(f"  wrote {show(tables / 'merchant_summary.csv')}")

    val_base = scores_of(base, validation_encoding, features)
    val_candidate = scores_of(candidate, validation_encoding, candidate_features)
    delta = bootstrap_delta(validation_encoding, val_base, val_candidate,
                            validation_encoding["card_id"].to_numpy(),
                            int(settings["bootstrap_iterations"]),
                            int(params["model"]["random_state"]))
    pd.DataFrame([delta]).to_csv(tables / "merchant_bootstrap.csv", index=False)
    print(f"  wrote {show(tables / 'merchant_bootstrap.csv')}")
    point_change = float(
        average_precision_score(validation_encoding["is_fraud"], val_candidate)
        - average_precision_score(validation_encoding["is_fraud"], val_base))

    adopted = (point_change >= float(settings["adopt_gain_ap"])
               and delta["low"] > 0)
    decision = {
        "decision": "adopt the encoding" if adopted else "keep it out of the model",
        "reason": (f"The validation gain clears the +{settings['adopt_gain_ap']:.4f} bar and "
                   "the bootstrap interval stays above zero."
                   if adopted else
                   f"The validation change is {point_change:+.4f} against a "
                   f"+{settings['adopt_gain_ap']:.4f} bar, and the bootstrap mean is "
                   f"{delta['delta_ap']:+.4f} with an interval that includes zero."),
        "validation_delta_ap": round(point_change, 4),
        "bootstrap_mean_ap": delta["delta_ap"],
        "bootstrap_low": delta["low"],
        "bootstrap_high": delta["high"],
        "adopt_gain_ap": float(settings["adopt_gain_ap"]),
    }
    pd.DataFrame([decision]).to_csv(tables / "merchant_decision.csv", index=False)
    print(f"  wrote {show(tables / 'merchant_decision.csv')}")

    encoding = encoding_table(fit, validation, test, params)
    encoding.to_csv(tables / "merchant_encoding.csv", index=False)
    print(f"  wrote {show(tables / 'merchant_encoding.csv')}")

    figure(encoding, summary, delta, figures)
    memo(summary, encoding, delta, decision, params, args.out)

    print(f"\nMerchant: validation AP change {point_change:+.4f} "
          f"(bootstrap mean {delta['delta_ap']:+.4f}, {delta['low']:+.4f} to "
          f"{delta['high']:+.4f}); {decision['decision']}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
