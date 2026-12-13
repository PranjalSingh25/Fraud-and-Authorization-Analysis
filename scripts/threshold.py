"""
threshold.py: Phase 4 cost-based threshold, combined policy and sensitivity.

    python scripts/threshold.py

The threshold is chosen on the validation block by maximising net savings under
the cost assumptions in config/params.yaml. The test file is then scored once at
that threshold. A bootstrap over cards gives an interval that does not assume
transactions are independent.

Policies compared
  rule_policy        Phase 2 rules (no threshold)
  model_fixed_fdr    HGB at the Phase 3 1% false-decline threshold
  model_cost_optimal HGB at the validation dollar optimum
  combined           model_cost_optimal OR amount >= $500

Outputs
  output/tables/phase4_summary.csv
  output/tables/cost_sensitivity.csv
  output/tables/threshold_curve.csv
  output/figures/fig8_threshold_cost.png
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
sys.path.insert(0, str(ROOT / "scripts"))
from model import threshold_at_fdr  # noqa: E402

NAVY = "#1b3a5c"
RED = "#b03a2e"
TEAL = "#2a7f62"
GREY = "#8a8f98"
POLICY_COLORS = {"rule_policy": RED, "model_fixed_fdr": GREY,
                 "model_cost_optimal": NAVY, "combined": TEAL}


def show(path: Path) -> str:
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return str(path)


def load_params(path: Path) -> dict:
    with open(path, encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def net_rate(costs: dict) -> float:
    return costs["fraud_loss_share_of_amt"] * (1 - costs["recovery_rate"])


def load_model_frame(conn: sqlite3.Connection, params: dict) -> pd.DataFrame:
    split = params["split"]
    validation = pd.read_sql_query(
        """
        SELECT s.trans_num, s.score, t.amt, t.is_fraud, t.card_id, t.ts
        FROM model_scores s JOIN transactions t ON t.trans_num = s.trans_num
        WHERE s.model = 'hist_gradient_boosting'
          AND s.split = 'train' AND s.ts >= ? AND s.ts <= ?
        """,
        conn, params=[f"{split['valid_start']} 00:00:00", f"{split['valid_end']} 23:59:59"],
    )
    test = pd.read_sql_query(
        """
        SELECT s.trans_num, s.score, t.amt, t.is_fraud, t.card_id, t.ts
        FROM model_scores s JOIN transactions t ON t.trans_num = s.trans_num
        WHERE s.model = 'hist_gradient_boosting' AND s.split = 'test'
        """,
        conn,
    )
    validation["block"] = "validation"
    test["block"] = "test"
    return pd.concat([validation, test], ignore_index=True)


def attach_rule_flag(frame: pd.DataFrame, conn: sqlite3.Connection) -> pd.DataFrame:
    decisions = pd.read_sql_query(
        "SELECT trans_num, declined FROM decisions", conn)
    return frame.merge(decisions, on="trans_num", how="left")


def evaluate(frame: pd.DataFrame, flag: np.ndarray, costs: dict) -> dict:
    y = frame["is_fraud"].to_numpy()
    amt = frame["amt"].to_numpy()
    fraud = y == 1
    legit = ~fraud
    flag = np.asarray(flag, dtype=bool)

    caught = fraud & flag
    false = legit & flag
    rate = net_rate(costs)
    caught_value = float(amt[caught].sum())
    false_cost = float((amt[false] * costs["false_decline_margin_pct"]
                        + costs["false_decline_friction_usd"]).sum())
    avoided = caught_value * rate

    pct = lambda a, b: round(100.0 * a / b, 3) if b else None
    caught_n = int(caught.sum())
    return {
        "declines": int(flag.sum()),
        "decline_rate_pct": pct(flag.sum(), len(y)),
        "fraud_caught": caught_n,
        "fraud_caught_pct": pct(caught_n, int(fraud.sum())),
        "fraud_value_caught_usd": round(caught_value, 2),
        "fraud_value_caught_pct": pct(caught_value, float(amt[fraud].sum())),
        "false_declines": int(false.sum()),
        "false_decline_rate_pct": pct(false.sum(), int(legit.sum())),
        "good_declined_per_fraud_caught": round(false.sum() / caught_n, 2) if caught_n else None,
        "fraud_loss_avoided_usd": round(avoided, 2),
        "false_decline_cost_usd": round(false_cost, 2),
        "net_savings_usd": round(avoided - false_cost, 2),
    }


def best_threshold(y: np.ndarray, score: np.ndarray, amt: np.ndarray,
                   costs: dict) -> tuple[float, float]:
    """Exact dollar optimum. Returns (threshold, validation net at it).

    Grouping by score handles ties: every transaction at or above the chosen
    score is declined together.
    """
    rate = net_rate(costs)
    frame = pd.DataFrame({
        "score": score,
        "gain": np.where(y == 1, amt * rate, 0.0),
        "cost": np.where(y == 0,
                         amt * costs["false_decline_margin_pct"]
                         + costs["false_decline_friction_usd"], 0.0),
    })
    grouped = frame.groupby("score", sort=True)[["gain", "cost"]].sum()
    grouped = grouped.sort_index(ascending=False)
    net = (grouped["gain"] - grouped["cost"]).cumsum()
    if net.empty or net.max() <= 0:
        return float(np.max(score) + 1.0), 0.0
    threshold = float(net.idxmax())
    return threshold, float(net.max())


def combined_threshold(frame: pd.DataFrame, costs: dict,
                       amount_floor: float) -> tuple[float, float]:
    """Threshold for score OR amount >= floor, chosen on validation."""
    override = frame["amt"].to_numpy() >= amount_floor
    rest = ~override
    if rest.sum() == 0:
        return float(frame["score"].max() + 1.0), 0.0
    threshold, rest_net = best_threshold(
        frame.loc[rest, "is_fraud"].to_numpy(),
        frame.loc[rest, "score"].to_numpy(),
        frame.loc[rest, "amt"].to_numpy(), costs)
    override_net = evaluate(frame.loc[override], np.ones(int(override.sum()), dtype=bool),
                            costs)["net_savings_usd"] if override.any() else 0.0
    return threshold, rest_net + override_net


def contributions(frame: pd.DataFrame, flag: np.ndarray, costs: dict) -> np.ndarray:
    y = frame["is_fraud"].to_numpy()
    amt = frame["amt"].to_numpy()
    flag = np.asarray(flag, dtype=bool)
    rate = net_rate(costs)
    gain = np.where((y == 1) & flag, amt * rate, 0.0)
    cost = np.where((y == 0) & flag,
                    amt * costs["false_decline_margin_pct"]
                    + costs["false_decline_friction_usd"], 0.0)
    return gain - cost


def bootstrap_ci(frame: pd.DataFrame, flag: np.ndarray, costs: dict,
                 iterations: int, seed: int = 42) -> tuple[float, float, float]:
    """Card-level bootstrap. Cards are resampled, not transactions."""
    values = contributions(frame, flag, costs)
    codes, cards = pd.factorize(frame["card_id"])
    per_card = np.bincount(codes, weights=values)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(per_card), size=(iterations, len(per_card)))
    totals = per_card[draws].sum(axis=1)
    return (float(per_card.sum()), float(np.quantile(totals, 0.025)),
            float(np.quantile(totals, 0.975)))


def curve(frame: pd.DataFrame, costs: dict, floor: float,
          points: int = 300) -> pd.DataFrame:
    """Net savings against decline rate, for the model and the combined policy."""
    rows = []
    scores = frame["score"].to_numpy()
    amount = frame["amt"].to_numpy()
    rates = np.concatenate([np.linspace(0.0001, 0.01, points // 3),
                            np.linspace(0.01, 0.12, points - points // 3)])
    for policy in ("model", "combined"):
        rest = amount < floor if policy == "combined" else np.ones(len(frame), dtype=bool)
        base_flag = amount >= floor if policy == "combined" else np.zeros(len(frame), dtype=bool)
        candidates = np.unique([np.quantile(scores[rest], 1 - rate) for rate in rates])
        for threshold in candidates:
            flag = base_flag | (scores >= threshold)
            result = evaluate(frame, flag, costs)
            rows.append({
                "policy": policy,
                "threshold": float(threshold),
                "decline_rate_pct": result["decline_rate_pct"],
                "net_savings_usd": result["net_savings_usd"],
                "fraud_value_caught_pct": result["fraud_value_caught_pct"],
            })
    return pd.DataFrame(rows)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "config" / "params.yaml")
    parser.add_argument("--db", type=Path, default=ROOT / "data" / "fraud.db")
    parser.add_argument("--out", type=Path, default=ROOT / "output")
    args = parser.parse_args()

    if not args.db.exists():
        sys.exit(f"No database at {args.db}. Run scripts/model.py first.")

    params = load_params(args.config)
    costs = params["costs"]
    floor = params["rules"]["amount_usd"]
    iterations = params["decisions"]["bootstrap_iterations"]
    (args.out / "tables").mkdir(parents=True, exist_ok=True)
    (args.out / "figures").mkdir(parents=True, exist_ok=True)

    conn = sqlite3.connect(args.db)
    try:
        if conn.execute(
            "SELECT name FROM sqlite_master WHERE name = 'model_scores'"
        ).fetchone() is None:
            sys.exit("model_scores missing. Run scripts/model.py first.")
        frame = attach_rule_flag(load_model_frame(conn, params), conn)

        validation = frame[frame["block"] == "validation"].reset_index(drop=True)
        test = frame[frame["block"] == "test"].reset_index(drop=True)
        print(f"  validation {len(validation):,} rows, test {len(test):,} rows")

        fixed_threshold = threshold_at_fdr(
            validation["is_fraud"].to_numpy(), validation["score"].to_numpy(),
            params["decisions"]["target_false_decline_rate"])
        cost_threshold, cost_val_net = best_threshold(
            validation["is_fraud"].to_numpy(), validation["score"].to_numpy(),
            validation["amt"].to_numpy(), costs)
        combo_threshold, combo_val_net = combined_threshold(validation, costs, floor)
        print(f"  thresholds on validation: fixed_fdr={fixed_threshold:.5f} "
              f"cost={cost_threshold:.5f} combined={combo_threshold:.5f} "
              f"(validation net ${cost_val_net:,.0f} / ${combo_val_net:,.0f})")

        policies = {
            "rule_policy": lambda f: f["declined"].fillna(0).to_numpy() == 1,
            "model_fixed_fdr": lambda f: f["score"].to_numpy() >= fixed_threshold,
            "model_cost_optimal": lambda f: f["score"].to_numpy() >= cost_threshold,
            "combined": lambda f: ((f["score"].to_numpy() >= combo_threshold)
                                   | (f["amt"].to_numpy() >= floor)),
        }
        thresholds = {"rule_policy": None, "model_fixed_fdr": fixed_threshold,
                      "model_cost_optimal": cost_threshold, "combined": combo_threshold}

        summary_rows = []
        for name, rule in policies.items():
            flag_val = rule(validation)
            flag_test = rule(test)
            val = evaluate(validation, flag_val, costs)
            tst = evaluate(test, flag_test, costs)
            total, low, high = bootstrap_ci(test, flag_test, costs, iterations)
            if name == "combined":
                _, oracle_net = combined_threshold(test, costs, floor)
            elif name.startswith("model"):
                _, oracle_net = best_threshold(
                    test["is_fraud"].to_numpy(), test["score"].to_numpy(),
                    test["amt"].to_numpy(), costs)
            else:
                oracle_net = np.nan
            summary_rows.append({
                "policy": name,
                "validation_threshold": thresholds[name],
                "validation_decline_rate_pct": val["decline_rate_pct"],
                "validation_net_savings_usd": val["net_savings_usd"],
                "test_net_savings_usd": tst["net_savings_usd"],
                "bootstrap_mean_usd": round(total, 2),
                "bootstrap_low_usd": round(low, 2),
                "bootstrap_high_usd": round(high, 2),
                "test_net_at_test_oracle_usd": round(oracle_net, 2),
                "transfer_gap_usd": round(tst["net_savings_usd"] - oracle_net, 2),
                **{f"test_{k}": v for k, v in tst.items() if k != "net_savings_usd"},
            })
        summary = pd.DataFrame(summary_rows)
        summary.to_csv(args.out / "tables" / "phase4_summary.csv", index=False)
        print(f"  wrote {show(args.out / 'tables' / 'phase4_summary.csv')}")

        sensitivity_rows = []
        for scenario in params["sensitivity"]:
            scenario_costs = {k: scenario[k] for k in
                              ("fraud_loss_share_of_amt", "recovery_rate",
                               "false_decline_margin_pct", "false_decline_friction_usd")}
            model_t, _ = best_threshold(
                validation["is_fraud"].to_numpy(), validation["score"].to_numpy(),
                validation["amt"].to_numpy(), scenario_costs)
            combo_t, _ = combined_threshold(validation, scenario_costs, floor)
            scenario_policies = {
                "rule_policy": policies["rule_policy"],
                "model_fixed_fdr": policies["model_fixed_fdr"],
                "model_cost_optimal": lambda f, t=model_t: f["score"].to_numpy() >= t,
                "combined": lambda f, t=combo_t: ((f["score"].to_numpy() >= t)
                                                  | (f["amt"].to_numpy() >= floor)),
            }
            for policy, rule in scenario_policies.items():
                result = evaluate(test, rule(test), scenario_costs)
                sensitivity_rows.append({
                    "scenario": scenario["name"],
                    "policy": policy,
                    "threshold": (None if policy == "rule_policy" else
                                  model_t if policy == "model_cost_optimal" else
                                  combo_t if policy == "combined" else fixed_threshold),
                    "test_decline_rate_pct": result["decline_rate_pct"],
                    "test_fraud_value_caught_pct": result["fraud_value_caught_pct"],
                    "test_false_decline_rate_pct": result["false_decline_rate_pct"],
                    "test_net_savings_usd": result["net_savings_usd"],
                })
        sensitivity = pd.DataFrame(sensitivity_rows)
        sensitivity.to_csv(args.out / "tables" / "cost_sensitivity.csv", index=False)
        print(f"  wrote {show(args.out / 'tables' / 'cost_sensitivity.csv')}")

        curve_frame = curve(validation, costs, floor)
        curve_frame.to_csv(args.out / "tables" / "threshold_curve.csv", index=False)
        print(f"  wrote {show(args.out / 'tables' / 'threshold_curve.csv')}")

        plot(summary, curve_frame, floor, args.out / "figures")
    finally:
        conn.close()

    print("\nTest period, cost-based policies (validation chose the threshold):")
    for _, row in summary.iterrows():
        print(f"  {row['policy']:<20} threshold={row['validation_threshold']} "
              f"declines={row['test_decline_rate_pct']:.2f}% "
              f"value={row['test_fraud_value_caught_pct']:.1f}% "
              f"fdr={row['test_false_decline_rate_pct']:.2f}% "
              f"net=${row['test_net_savings_usd']:,.0f} "
              f"[{row['bootstrap_low_usd']:,.0f}, {row['bootstrap_high_usd']:,.0f}]")
    return 0


def plot(summary, curve_frame, floor, out: Path) -> None:
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(12.8, 4.9))

    for policy, color, label in (("model", NAVY, "model score"),
                                 ("combined", TEAL, f"score or amount >= ${floor:,}")):
        part = curve_frame[curve_frame["policy"] == policy]
        ax.plot(part["decline_rate_pct"], part["net_savings_usd"] / 1e3,
                color=color, lw=1.8, label=label)
    for policy, color in (("model_cost_optimal", NAVY), ("combined", TEAL)):
        row = summary[summary["policy"] == policy].iloc[0]
        ax.scatter(row["validation_decline_rate_pct"], row["validation_net_savings_usd"] / 1e3,
                   s=80, color=color, zorder=4, edgecolor="white")
    ax.axhline(0, color=GREY, lw=1)
    ax.set_xlabel("Decline rate on validation, % of transactions")
    ax.set_ylabel("Validation net savings, $ thousands")
    ax.set_title("Threshold chosen on validation")
    ax.grid(alpha=0.5)
    ax.set_axisbelow(True)
    ax.legend(fontsize=8.5, loc="lower right")

    order = summary.sort_values("test_net_savings_usd", ascending=True)
    labels = [p.replace("_", " ") for p in order["policy"]]
    colors = [POLICY_COLORS[p] for p in order["policy"]]
    bars = ax2.barh(labels, order["test_net_savings_usd"] / 1e3, color=colors, height=0.6)
    lower = (order["test_net_savings_usd"] - order["bootstrap_low_usd"]) / 1e3
    upper = (order["bootstrap_high_usd"] - order["test_net_savings_usd"]) / 1e3
    ax2.errorbar(order["test_net_savings_usd"] / 1e3, labels, xerr=[lower, upper],
                 fmt="none", ecolor="#333333", capsize=4, lw=1.2)
    right_edge = order["bootstrap_high_usd"].max() / 1e3
    for bar, value in zip(bars, order["test_net_savings_usd"] / 1e3):
        ax2.text(right_edge + right_edge * 0.02, bar.get_y() + bar.get_height() / 2,
                 f"${value:,.0f}k", va="center", fontsize=8.5)
    ax2.set_xlabel("Test net savings, $ thousands (bars, 95% card bootstrap)")
    ax2.set_title("Held-out result by policy")
    ax2.grid(axis="x", alpha=0.5)
    ax2.set_axisbelow(True)
    ax2.margins(x=0.28)

    fig.tight_layout()
    fig.savefig(out / "fig8_threshold_cost.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  wrote {show(out / 'fig8_threshold_cost.png')}")


if __name__ == "__main__":
    raise SystemExit(main())
