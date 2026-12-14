"""
model.py: Phase 3 leakage-safe models.

    python -m scripts.model

Fits logistic regression and histogram gradient boosting on the fit block
(through 2020-03-31), picks each model's threshold on the validation block at a
fixed false-decline rate, then scores the test file once.

Each fitted pipeline is written to a joblib artifact next to the database (in
data/models by default) with its feature list, categorical columns, scikit-learn
version and fit row count. Later phases explain the serialized model instead of
refitting it.

The velocity features come from sql/03_features.sql and end at 1 PRECEDING.
tests/test_features.py fails if a future row can move an earlier row's features.

Outputs
  output/tables/model_performance.csv
  output/tables/model_feature_importance.csv
  output/figures/fig7_model_comparison.png
  data/fraud.db -> model_scores (gitignored; Phase 4 reuses the scores)
  data/models/*.joblib (gitignored; explain.py loads the gradient-boosting one)
"""

from __future__ import annotations

import argparse
import sqlite3
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import joblib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from sklearn import __version__ as SKLEARN_VERSION
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[1]

NAVY = "#1b3a5c"
RED = "#b03a2e"
GREY = "#8a8f98"
TEAL = "#2a7f62"

SELECT = """
    SELECT trans_num, split, ts, amt, is_fraud, category, hour, dow, is_night,
           city_size_band, age, city_pop, merch_km_from_home,
           txn_last_1h, txn_last_24h, spend_last_24h, n_prior, avg_prior_amt,
           secs_since_last, amt_ratio
    FROM v_model
"""


def show(path: Path) -> str:
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return str(path)


def load_params(path: Path) -> dict:
    with open(path, encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def load_frame(db: Path, params: dict) -> pd.DataFrame:
    frame = pd.read_sql_query(SELECT, sqlite3.connect(db))
    frame["log_amt"] = np.log1p(frame["amt"])
    frame["is_night"] = frame["is_night"].astype("int8")
    split = params["split"]
    fit = (frame["split"] == "train") & (frame["ts"] <= f"{split['train_end']} 23:59:59")
    valid = ((frame["split"] == "train")
             & (frame["ts"] >= f"{split['valid_start']} 00:00:00")
             & (frame["ts"] <= f"{split['valid_end']} 23:59:59"))
    test = frame["split"] == "test"
    frame["block"] = np.select([fit, valid, test], ["fit", "validation", "test"], "other")
    return frame


def blocks(frame: pd.DataFrame):
    return {name: frame[frame["block"] == name].copy()
            for name in ("fit", "validation", "test")}


def fit_models(fit: pd.DataFrame, params: dict):
    model = params["model"]
    features, cats = model["features"], model["categorical"]
    num = [c for c in features if c not in cats]

    lr = Pipeline([
        ("prep", ColumnTransformer(
            [("num", Pipeline([("impute", SimpleImputer(strategy="median")),
                               ("scale", StandardScaler())]), num),
             ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cats)],
            verbose_feature_names_out=False)),
        ("clf", LogisticRegression(max_iter=1000, random_state=model["random_state"])),
    ])

    hgb = Pipeline([
        ("prep", ColumnTransformer(
            [("num", "passthrough", num),
             ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cats)],
            verbose_feature_names_out=False)),
        ("clf", HistGradientBoostingClassifier(
            max_iter=model["max_iter"],
            learning_rate=model["learning_rate"],
            max_leaf_nodes=model["max_leaf_nodes"],
            random_state=model["random_state"],
            early_stopping=False,
        )),
    ])

    X = fit[features]
    y = fit["is_fraud"].to_numpy()
    models = {}
    for name, estimator in (("logistic_regression", lr), ("hist_gradient_boosting", hgb)):
        started = time.time()
        estimator.fit(X, y)
        models[name] = estimator
        print(f"  {name} fit in {time.time() - started:.1f}s")
    return models


def save_models(models: dict, out_dir: Path, params: dict, fit_rows: int) -> None:
    """Write each fitted pipeline with enough metadata to load and check it."""
    out_dir.mkdir(parents=True, exist_ok=True)
    settings = params["model"]
    trained = datetime.now(timezone.utc).isoformat(timespec="seconds")
    metadata = {
        "features": list(settings["features"]),
        "categorical": list(settings["categorical"]),
        "model_params": {key: value for key, value in settings.items()
                         if key not in ("features", "categorical")},
        "sklearn_version": SKLEARN_VERSION,
        "fit_rows": int(fit_rows),
        "trained_at_utc": trained,
    }
    for name, estimator in models.items():
        payload = {"model_name": name, "pipeline": estimator, **metadata}
        path = out_dir / f"{name}.joblib"
        joblib.dump(payload, path, compress=3)
        print(f"  wrote {show(path)}")


def threshold_at_fdr(y: np.ndarray, scores: np.ndarray, target: float) -> float:
    legit = scores[y == 0]
    if legit.size == 0:
        return 0.5
    return float(np.quantile(legit, 1.0 - target))


def metrics(y, scores, amt, threshold, costs) -> dict:
    flag = scores >= threshold
    fraud = y == 1
    caught = fraud & flag
    false = (~fraud) & flag
    legit = ~fraud

    share = costs["fraud_loss_share_of_amt"] * (1 - costs["recovery_rate"])
    caught_value = amt[caught].sum()
    false_cost = (amt[false] * costs["false_decline_margin_pct"]
                  + costs["false_decline_friction_usd"]).sum()
    fraud_value = amt[fraud].sum()

    pct = lambda a, b: round(100.0 * a / b, 3) if b else None
    caught_n = int(caught.sum())
    return {
        "declines": int(flag.sum()),
        "decline_rate_pct": pct(flag.sum(), len(y)),
        "fraud_caught": caught_n,
        "fraud_caught_pct": pct(caught_n, fraud.sum()),
        "fraud_value_caught_usd": round(float(caught_value), 2),
        "fraud_value_caught_pct": pct(caught_value, fraud_value),
        "false_declines": int(false.sum()),
        "false_decline_rate_pct": pct(false.sum(), legit.sum()),
        "good_declined_per_fraud_caught": round(false.sum() / caught_n, 2) if caught_n else None,
        "fraud_loss_avoided_usd": round(float(caught_value * share), 2),
        "false_decline_cost_usd": round(float(false_cost), 2),
        "net_savings_usd": round(float(caught_value * share - false_cost), 2),
    }


def rule_baseline(conn: sqlite3.Connection, params: dict) -> pd.DataFrame:
    if conn.execute(
        "SELECT name FROM sqlite_master WHERE name = 'decisions'"
    ).fetchone() is None:
        print("  decisions table missing; rule baseline skipped "
              "(run scripts/rules.py to include it)")
        return pd.DataFrame()
    costs = params["costs"]
    split = params["split"]
    periods = {
        "validation": (f"ts >= '{split['valid_start']} 00:00:00' "
                       f"AND ts <= '{split['valid_end']} 23:59:59'"),
        "test": "split = 'test'",
    }
    rows = []
    for period, where in periods.items():
        frame = pd.read_sql_query(
            f"SELECT is_fraud, amt, declined FROM decisions WHERE {where}", conn)
        if frame.empty:
            continue
        result = metrics(frame["is_fraud"].to_numpy(), frame["declined"].to_numpy().astype(float),
                         frame["amt"].to_numpy(), 0.5, costs)
        rows.append({"period": period, "model": "rule_policy", "threshold": None,
                     "pr_auc": None, "roc_auc": None, **result})
    return pd.DataFrame(rows)


def save_scores(conn: sqlite3.Connection, scores: dict[str, pd.DataFrame]) -> None:
    conn.executescript("""
        DROP TABLE IF EXISTS model_scores;
        CREATE TABLE model_scores (
            trans_num TEXT NOT NULL,
            model     TEXT NOT NULL,
            split     TEXT NOT NULL,
            ts        TEXT NOT NULL,
            score     REAL NOT NULL
        );
        CREATE INDEX idx_scores_model_split ON model_scores (model, split);
    """)
    for name, frame in scores.items():
        conn.executemany(
            "INSERT INTO model_scores (trans_num, model, split, ts, score) VALUES (?, ?, ?, ?, ?)",
            [(r.trans_num, name, r.split, r.ts, float(r.score)) for r in frame.itertuples()],
        )
    conn.commit()


def chart(perf: pd.DataFrame, curves: dict, out: Path) -> None:
    test = perf[perf["period"] == "test"]
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.8))

    for name, (recall, precision, ap) in curves.items():
        label = f"{name.replace('_', ' ')} (AP {ap:.3f})"
        ax.plot(recall, precision, color=TEAL if "boost" in name else NAVY, lw=1.8, label=label)
    base = test[test["model"] == "rule_policy"]
    if not base.empty:
        row = base.iloc[0]
        caught = row["fraud_caught"]
        precision = caught / (caught + row["false_declines"])
        ax.scatter(row["fraud_caught_pct"] / 100, precision,
                   s=90, color=RED, zorder=4,
                   label="rule policy at its operating point")
        ax.annotate("rule policy", (row["fraud_caught_pct"] / 100, precision),
                    textcoords="offset points", xytext=(8, -12), fontsize=8, color=RED)
    ax.axhline(0.521 / 100, color=GREY, lw=1, ls="--")
    ax.text(0.01, 0.521 / 100 + 0.02, "portfolio fraud rate", fontsize=8, color=GREY)
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Precision-recall on the held-out test period")
    ax.set_xlim(0, 1.02)
    ax.set_ylim(0, 1.02)
    ax.grid(alpha=0.5)
    ax.set_axisbelow(True)
    ax.legend(fontsize=8, loc="upper right")

    order = test.sort_values("net_savings_usd", ascending=True)
    labels = [m.replace("_", " ") for m in order["model"]]
    colors = [RED if m == "rule_policy" else TEAL if "boost" in m else NAVY for m in order["model"]]
    bars = ax2.barh(labels, order["net_savings_usd"] / 1e3, color=colors, height=0.6)
    for bar, value in zip(bars, order["net_savings_usd"] / 1e3):
        ax2.text(bar.get_width() + max(order["net_savings_usd"] / 1e3) * 0.02,
                 bar.get_y() + bar.get_height() / 2, f"${value:,.0f}k",
                 va="center", fontsize=8.5)
    ax2.set_xlabel("Net savings on test, $ thousands")
    ax2.set_title("Net savings at each model's chosen threshold")
    ax2.grid(axis="x", alpha=0.5)
    ax2.set_axisbelow(True)
    ax2.margins(x=0.24)

    fig.tight_layout()
    fig.savefig(out / "fig7_model_comparison.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  wrote {show(out / 'fig7_model_comparison.png')}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "config" / "params.yaml")
    parser.add_argument("--db", type=Path, default=ROOT / "data" / "fraud.db")
    parser.add_argument("--out", type=Path, default=ROOT / "output")
    parser.add_argument("--models", type=Path, default=None,
                        help="artifact directory (default: next to the database)")
    args = parser.parse_args()

    if not args.db.exists():
        sys.exit(f"No database at {args.db}. Run scripts/load_data.py first.")

    params = load_params(args.config)
    target = params["decisions"]["target_false_decline_rate"]

    conn = sqlite3.connect(args.db)
    try:
        if conn.execute("SELECT name FROM sqlite_master WHERE name = 'v_model'").fetchone() is None:
            sys.exit("v_model missing. Run scripts/features.py first.")
        print("Loading model view ...")
        frame = load_frame(args.db, params)
        parts = blocks(frame)
        print("  blocks: " + ", ".join(f"{k}={len(v):,}" for k, v in parts.items()))

        print("Fitting models ...")
        models = fit_models(parts["fit"], params)
        model_dir = args.models or (args.db.parent / "models")
        save_models(models, model_dir, params, len(parts["fit"]))

        scores, rows, curves = {}, [], {}
        for name, estimator in models.items():
            for block in ("validation", "test"):
                part = parts[block]
                score = estimator.predict_proba(part[params["model"]["features"]])[:, 1]
                scores.setdefault(name, []).append(
                    pd.DataFrame({"trans_num": part["trans_num"], "split": part["split"],
                                  "ts": part["ts"], "score": score}))
                y, amt = part["is_fraud"].to_numpy(), part["amt"].to_numpy()
                if block == "validation":
                    threshold = threshold_at_fdr(y, score, target)
                result = metrics(y, score, amt, threshold, params["costs"])
                rows.append({
                    "period": block, "model": name, "threshold": round(threshold, 6),
                    "pr_auc": round(float(average_precision_score(y, score)), 4),
                    "roc_auc": round(float(roc_auc_score(y, score)), 4),
                    **result,
                })
                if block == "test":
                    precision, recall, _ = precision_recall_curve(y, score)
                    curves[name] = (recall, precision,
                                    float(average_precision_score(y, score)))
                print(f"  {name} {block}: threshold={threshold:.4f} "
                      f"caught={result['fraud_caught_pct']:.1f}% "
                      f"fdr={result['false_decline_rate_pct']:.2f}% "
                      f"net=${result['net_savings_usd']:,.0f}")

        perf = pd.concat([pd.DataFrame(rows), rule_baseline(conn, params)], ignore_index=True)
        perf.to_csv(args.out / "tables" / "model_performance.csv", index=False)
        print(f"  wrote {show(args.out / 'tables' / 'model_performance.csv')}")

        # Feature importance is measured on a validation sample so it never sees test.
        sample = parts["validation"].sample(
            n=min(15000, len(parts["validation"])), random_state=params["model"]["random_state"])
        importance_rows = []
        for name, estimator in models.items():
            result = permutation_importance(
                estimator, sample[params["model"]["features"]],
                sample["is_fraud"].to_numpy(), scoring="average_precision",
                n_repeats=3, random_state=params["model"]["random_state"], n_jobs=-1,
            )
            for feature, mean, std in zip(params["model"]["features"],
                                          result.importances_mean, result.importances_std):
                importance_rows.append({"model": name, "feature": feature,
                                        "importance_mean": round(float(mean), 5),
                                        "importance_std": round(float(std), 5)})
        importance = pd.DataFrame(importance_rows)
        importance.to_csv(args.out / "tables" / "model_feature_importance.csv", index=False)
        print(f"  wrote {show(args.out / 'tables' / 'model_feature_importance.csv')}")

        save_scores(conn, {name: pd.concat(frames, ignore_index=True)
                           for name, frames in scores.items()})
        print(f"  wrote model_scores to {show(args.db)}")

        chart(perf, curves, args.out / "figures")
    finally:
        conn.close()

    test = perf[perf["period"] == "test"].set_index("model")
    rule = test.loc["rule_policy"]
    print("\nTest period, models against the rule policy:")
    for name in ("logistic_regression", "hist_gradient_boosting"):
        row = test.loc[name]
        print(f"  {name:<24} PR AUC {row['pr_auc']:.3f}  "
              f"recall {row['fraud_caught_pct']:.1f}% by count / "
              f"{row['fraud_value_caught_pct']:.1f}% by value  "
              f"FDR {row['false_decline_rate_pct']:.2f}%  "
              f"net ${row['net_savings_usd']:,.0f}")
    print(f"  {'rule_policy':<24} PR AUC n/a    "
          f"recall {rule['fraud_caught_pct']:.1f}% by count / "
          f"{rule['fraud_value_caught_pct']:.1f}% by value  "
          f"FDR {rule['false_decline_rate_pct']:.2f}%  "
          f"net ${rule['net_savings_usd']:,.0f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
