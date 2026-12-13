"""
replay.py: replay a frozen policy, and keep a registry of every version.

    python scripts/replay.py

Phase 4 chose the policy once. This page proves that the choice can be replayed
later: the threshold, the amount floor, the costs and the model name are frozen
into a policy record, the score file is read, and every test decision is
recomputed. The replay is run twice and the two decision hashes must match, then
the counts are reconciled against the Phase 4 summary.

The registry is append-only. A policy whose fingerprint is already recorded
keeps its version label; a changed threshold, floor or cost gets the next
version and the earlier record is marked superseded. A rollback to an old
fingerprint reactivates that record rather than adding a duplicate. Each record
keeps the metrics measured when it was first seen, so history is not rewritten
when the code moves on.

Outputs
  output/tables/policy_registry.csv
  output/tables/replay_audit.csv
  output/figures/fig13_replay.png
  output/replay_memo.md
"""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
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
sys.path.insert(0, str(ROOT / "scripts"))
import threshold as T  # noqa: E402

NAVY = "#1b3a5c"
RED = "#b03a2e"
TEAL = "#2a7f62"
GREY = "#8a8f98"

COST_KEYS = ("fraud_loss_share_of_amt", "recovery_rate",
             "false_decline_margin_pct", "false_decline_friction_usd")

REGISTRY_COLUMNS = [
    "version", "policy", "model", "threshold", "amount_floor_usd",
    "costs", "features_hash", "fingerprint", "status",
    "rows", "declines", "fraud_caught", "false_declines",
    "net_savings_usd", "decision_hash", "recorded_at",
]


def show(path: Path) -> str:
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return str(path)


def load_params(path: Path) -> dict:
    with open(path, encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def policy_spec(policy: str, summary: pd.DataFrame, params: dict) -> dict:
    row = summary.loc[policy]
    floor = float(params["rules"]["amount_usd"]) if policy == "combined" else 0.0
    costs = {key: float(params["costs"][key]) for key in COST_KEYS}
    features = list(params["model"]["features"])
    return {
        "policy": policy,
        "model": "hist_gradient_boosting",
        "threshold": float(row["validation_threshold"]),
        "amount_floor_usd": floor,
        "costs": costs,
        "features": features,
    }


def fingerprint(spec: dict) -> str:
    payload = {key: value for key, value in spec.items() if key != "features"}
    payload["features_hash"] = features_hash(spec["features"])
    text = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def features_hash(features: list[str]) -> str:
    text = "|".join(features)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]


def replay(frame: pd.DataFrame, spec: dict) -> np.ndarray:
    score = frame["score"].to_numpy() >= spec["threshold"]
    if spec["amount_floor_usd"] > 0:
        score = score | (frame["amt"].to_numpy() >= spec["amount_floor_usd"])
    return np.asarray(score, dtype=bool)


def decision_hash(frame: pd.DataFrame, flag: np.ndarray) -> str:
    pairs = sorted(zip(frame["trans_num"].astype(str), np.asarray(flag, dtype=int)))
    text = "\n".join(f"{name},{value}" for name, value in pairs)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def empty_registry() -> pd.DataFrame:
    return pd.DataFrame(columns=REGISTRY_COLUMNS)


def load_registry(path: Path) -> pd.DataFrame:
    if not path.exists():
        return empty_registry()
    registry = pd.read_csv(path)
    for column in REGISTRY_COLUMNS:
        if column not in registry.columns:
            registry[column] = ""
    return registry[REGISTRY_COLUMNS]


def next_version(registry: pd.DataFrame, policy: str) -> str:
    seen = [str(value) for value in registry.loc[registry["policy"] == policy, "version"]]
    numbers = [int(value[1:]) for value in seen if value.startswith("v") and value[1:].isdigit()]
    return f"v{max(numbers, default=0) + 1}"


def record(registry: pd.DataFrame, spec: dict, metrics: dict, digest: str,
           decided: str) -> pd.DataFrame:
    stamped = fingerprint(spec)
    same = registry["fingerprint"] == stamped
    version = next_version(registry, spec["policy"])
    if same.any():
        version = str(registry.loc[same, "version"].iloc[0])
    registry.loc[registry["policy"] == spec["policy"], "status"] = "superseded"
    if same.any():
        registry.loc[same, "status"] = "active"
        return registry
    row = {
        "version": version,
        "policy": spec["policy"],
        "model": spec["model"],
        "threshold": spec["threshold"],
        "amount_floor_usd": spec["amount_floor_usd"],
        "costs": json.dumps(spec["costs"], sort_keys=True, separators=(",", ":")),
        "features_hash": features_hash(spec["features"]),
        "fingerprint": stamped,
        "status": "active",
        "rows": metrics["rows"],
        "declines": metrics["declines"],
        "fraud_caught": metrics["fraud_caught"],
        "false_declines": metrics["false_declines"],
        "net_savings_usd": metrics["net_savings_usd"],
        "decision_hash": digest,
        "recorded_at": decided,
    }
    new = pd.DataFrame([row], columns=REGISTRY_COLUMNS)
    if registry.empty:
        return new
    return pd.concat([registry, new], ignore_index=True)


def reconcile(metrics: dict, row: pd.Series) -> dict:
    checks = {
        "declines": ("test_declines", 0),
        "fraud_caught": ("test_fraud_caught", 0),
        "false_declines": ("test_false_declines", 0),
        "net_savings_usd": ("test_net_savings_usd", 0.02),
    }
    gaps = {}
    for metric, (column, tolerance) in checks.items():
        gap = abs(float(metrics[metric]) - float(row[column]))
        gaps[metric] = gap
        if gap > tolerance:
            raise SystemExit(
                f"Replay does not match the Phase 4 summary for {row.name}: "
                f"{metric} {metrics[metric]} against {row[column]}")
    return gaps


def figure(audit: pd.DataFrame, out: Path) -> None:
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.6))

    order = audit.iloc[::-1]
    y = np.arange(len(order))
    ax.barh(y, order["net_savings_usd"], color=NAVY, height=0.6)
    ax.set_yticks(y)
    ax.set_yticklabels([f"{row.version} {row.policy}" for row in order.itertuples()],
                       fontsize=8)
    ax.set_xlabel("Net savings on the test book, USD")
    ax.set_title("Replayed policy value")
    for position, value in enumerate(order["net_savings_usd"]):
        ax.text(value, position, f" ${value:,.0f}", va="center", fontsize=7, color=GREY)
    ax.grid(axis="x", alpha=0.35)
    ax.set_axisbelow(True)

    ax2.barh(y + 0.2, order["decline_rate_pct"], height=0.34, color=GREY,
             label="all declines")
    ax2.barh(y - 0.2, order["false_decline_rate_pct"], height=0.34, color=RED,
             label="false declines")
    ax2.set_yticks(y)
    ax2.set_yticklabels([f"{row.version} {row.policy}" for row in order.itertuples()],
                        fontsize=8)
    ax2.set_xlabel("Share of test transactions, %")
    ax2.set_title("What the replay declines")
    ax2.legend(frameon=False, fontsize=8, loc="lower right")
    ax2.grid(axis="x", alpha=0.35)
    ax2.set_axisbelow(True)

    fig.tight_layout()
    fig.savefig(out / "fig13_replay.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  wrote {show(out / 'fig13_replay.png')}")


def memo(audit: pd.DataFrame, gaps: dict, out: Path) -> None:
    active = audit.copy()
    lines = [
        "# Replaying the decision policy",
        "",
        "Phase 4 chose a policy and scored the test file once. This page freezes that policy",
        "into a record, replays every test decision from the stored scores, and checks the",
        "result against the Phase 4 summary. The same record is replayed twice and the",
        "decision hashes must match.",
        "",
        "A policy record holds the model name, the threshold, the amount floor, the four cost",
        "assumptions and a hash of the feature list. The registry is append-only: a changed",
        "threshold, floor or cost gets a new version and the older record is marked",
        "superseded, while a rollback to an old fingerprint reactivates its record.",
        "",
        "## Current versions",
        "",
        "| Version | Policy | Threshold | Floor | Declines | False | Net USD | Decision hash |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for row in active.itertuples():
        lines.append(f"| {row.version} | {row.policy} | {row.threshold:.6f} | "
                     f"${row.amount_floor_usd:,.0f} | {row.declines:,} | "
                     f"{row.false_declines:,} | ${row.net_savings_usd:,.0f} | "
                     f"`{row.decision_hash[:12]}` |")
    lines += [
        "",
        "Every replay matched the Phase 4 summary: the largest gap is "
        f"${max(gaps.values()):,.2f} on net savings, and the count gaps are zero.",
        "",
        "## What versioning buys",
        "",
        "A decision is auditable when the policy that made it can be named and rebuilt. The",
        "fingerprint covers the inputs a reviewer would change, and the decision hash covers",
        "the output, so a discrepancy is visible as a different hash rather than a quiet",
        "drift in a report. The registry keeps the metrics from the first run of each record,",
        "so a later run does not rewrite what an earlier policy did.",
        "",
        "## Limits",
        "",
        "- The replay reads stored scores. It checks the decision layer, and it does not prove",
        "  that a refit would recreate the scores; the Phase 3 tests and the explanation page",
        "  cover that part.",
        "- The registry is a CSV in the repository, not an immutable store. It is append-only",
        "  by convention, and a real audit trail would live somewhere that rejects edits.",
        "- This is a simulated book with one held-out period. Replay shows the method, not the",
        "  behaviour of a live authorization system.",
        "",
    ]
    (out / "replay_memo.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"  wrote {show(out / 'replay_memo.md')}")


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

    summary_path = tables / "phase4_summary.csv"
    if not summary_path.exists():
        sys.exit(f"No {summary_path}. Run scripts/threshold.py first.")
    summary = pd.read_csv(summary_path).set_index("policy")

    policies = list(params["replay"]["policies"])
    missing = [policy for policy in policies if policy not in summary.index]
    if missing:
        sys.exit(f"Policies not in the Phase 4 summary: {', '.join(missing)}")

    with sqlite3.connect(args.db) as conn:
        frame = T.load_model_frame(conn, params)
    test = frame[frame["block"] == "test"].reset_index(drop=True)

    registry_path = tables / "policy_registry.csv"
    registry = load_registry(registry_path)
    decided = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    audit_rows = []
    gaps = {}
    for policy in policies:
        spec = policy_spec(policy, summary, params)
        flag = replay(test, spec)
        second = replay(test, spec)
        digest = decision_hash(test, flag)
        if digest != decision_hash(test, second):
            sys.exit(f"Replay is not deterministic for {policy}.")
        metrics = T.evaluate(test, flag, params["costs"])
        metrics["rows"] = len(test)
        gaps.update({f"{policy}.{key}": value for key, value in
                     reconcile(metrics, summary.loc[policy]).items()})
        registry = record(registry, spec, metrics, digest, decided)
        audit_rows.append({
            "version": registry.loc[registry["fingerprint"] == fingerprint(spec),
                                   "version"].iloc[0],
            "policy": policy,
            "model": spec["model"],
            "threshold": spec["threshold"],
            "amount_floor_usd": spec["amount_floor_usd"],
            "rows": metrics["rows"],
            "declines": metrics["declines"],
            "decline_rate_pct": metrics["decline_rate_pct"],
            "fraud_caught": metrics["fraud_caught"],
            "fraud_caught_pct": metrics["fraud_caught_pct"],
            "false_declines": metrics["false_declines"],
            "false_decline_rate_pct": metrics["false_decline_rate_pct"],
            "net_savings_usd": metrics["net_savings_usd"],
            "decision_hash": digest,
            "fingerprint": fingerprint(spec),
        })

    registry.to_csv(registry_path, index=False)
    print(f"  wrote {show(registry_path)}")
    audit = pd.DataFrame(audit_rows)
    audit.to_csv(tables / "replay_audit.csv", index=False)
    print(f"  wrote {show(tables / 'replay_audit.csv')}")

    figure(audit, figures)
    memo(audit, gaps, args.out)

    top = audit.sort_values("net_savings_usd", ascending=False).iloc[0]
    print(f"\nReplay: {len(audit)} active versions, best {top['version']} {top['policy']} "
          f"at ${top['net_savings_usd']:,.0f} net; largest summary gap "
          f"${max(gaps.values()):,.2f}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
