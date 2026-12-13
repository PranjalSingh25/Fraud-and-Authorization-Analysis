"""
dashboard.py: Phase 5 dashboard.

    python scripts/dashboard.py

Builds a single self-contained HTML file from the generated tables. No CDN, no
fetch calls, so it opens offline from the repository. Images are embedded as
base64. The same tables can feed Power BI; see dashboard/powerbi/README.md.

Output
  dashboard/fraud_dashboard.html
"""

from __future__ import annotations

import argparse
import base64
import html
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

DIMENSION_ORDER = ["category", "state", "hour", "amt_band", "time_band",
                   "age_band", "city_size_band"]

SCENARIO_LABELS = {
    "base": "Base",
    "low_friction": "Low friction",
    "high_friction": "High friction",
    "recovery_25": "Recovery 25%",
    "recovery_50": "Recovery 50%",
    "half_liability": "Half liability",
}


def show(path: Path) -> str:
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return str(path)


def segment_list(labels: str) -> str:
    parts = []
    for part in str(labels).split(";"):
        text = part.strip()
        if len(text) > 3 and text[:2].isdigit() and text[2] == " ":
            text = text[3:]
        if text:
            parts.append(text)
    return ", ".join(parts)


def money(value: float) -> str:
    return f"${value:,.0f}"


def pct(value: float, digits: int = 2) -> str:
    if pd.isna(value):
        return "n/a"
    return f"{value:.{digits}f}%"


def corr(value: float) -> str:
    if pd.isna(value):
        return "n/a"
    return f"{value:.2f}"


def table(headers: list[str], rows: list[list[str]], classes: str = "") -> str:
    head = "".join(f"<th>{html.escape(h)}</th>" for h in headers)
    body = "".join("<tr>" + "".join(f"<td>{cell}</td>" for cell in row) + "</tr>"
                   for row in rows)
    return (f'<table class="{classes}"><thead><tr>{head}</tr></thead>'
            f"<tbody>{body}</tbody></table>")


def image(path: Path, alt: str) -> str:
    if not path.exists():
        return f'<p class="muted">Missing figure: {html.escape(str(path.name))}</p>'
    data = base64.b64encode(path.read_bytes()).decode("ascii")
    return (f'<img class="figure" alt="{html.escape(alt)}" '
            f'src="data:image/png;base64,{data}">')


def load(out: Path) -> dict[str, pd.DataFrame]:
    tables = out / "tables"
    names = ["portfolio", "benchmark_priority", "benchmark_summary",
             "phase4_summary", "cost_sensitivity"]
    frames = {}
    for name in names:
        path = tables / f"{name}.csv"
        if not path.exists():
            sys.exit(f"Missing {show(path)}. Run the earlier phases first.")
        frames[name] = pd.read_csv(path)
    return frames


def kpis(frames: dict[str, pd.DataFrame]) -> str:
    portfolio = frames["portfolio"].iloc[0]
    policy = frames["phase4_summary"].set_index("policy").loc["combined"]
    cards = [
        ("Transactions", f"{int(portfolio['n']):,}"),
        ("Fraud rate", pct(portfolio["fraud_rate_pct"], 3)),
        ("Fraud value", money(portfolio["fraud_amt"])),
        ("Combined policy net", money(policy["test_net_savings_usd"])),
        ("Fraud value caught", pct(policy["test_fraud_value_caught_pct"], 1)),
    ]
    return "".join(
        f'<div class="kpi"><div class="kpi-value">{value}</div>'
        f'<div class="kpi-label">{label}</div></div>'
        for label, value in cards)


def benchmark_tabs(frames: dict[str, pd.DataFrame]) -> str:
    priority = frames["benchmark_priority"]
    summary = frames["benchmark_summary"].set_index("dimension")
    dimensions = [d for d in DIMENSION_ORDER if d in set(summary.index)]
    dimensions += [d for d in summary.index if d not in dimensions]
    buttons, panels = [], []
    for index, dimension in enumerate(dimensions):
        label = summary.loc[dimension, "dimension_label"]
        active = " active" if index == 0 else ""
        buttons.append(
            f'<button class="tab{active}" data-target="panel-{dimension}">{html.escape(label)}</button>')
        part = priority[priority["dimension"] == dimension]
        rows = [
            [html.escape(str(r["segment"])), f"{int(r['transactions']):,}",
             pct(r["fraud_rate_pct"]), f"{r['lift']:.1f}x",
             money(r["annual_excess_usd"]),
             pct(r["share_of_positive_excess_pct"], 0)]
            for _, r in part.iterrows()
        ]
        gaps = summary.loc[dimension]
        note = (f"{int(gaps['positive_segments'])} of {int(gaps['size_ok_segments'])} "
                f"segments sit above the portfolio rate. Train/test rank correlation "
                f"{corr(gaps['train_test_rank_corr'])}." if pd.notna(
                    gaps["train_test_rank_corr"]) else
                f"{int(gaps['positive_segments'])} of {int(gaps['size_ok_segments'])} "
                f"segments sit above the portfolio rate.")
        body = (table(["Segment", "Transactions", "Fraud rate", "Lift",
                       "Excess per year", "Share of gap"], rows)
                if rows else
                '<p class="muted">No segment in this dimension sits above the portfolio '
                'rate once the size floor is applied.</p>')
        panels.append(
            f'<div class="tab-panel{active}" id="panel-{dimension}">'
            + body
            + f'<p class="muted">{html.escape(note)}</p></div>')
    return ("<div class=\"tabs\">" + "".join(buttons) + "</div>"
            + "".join(panels))


def policy_table(frames: dict[str, pd.DataFrame]) -> str:
    labels = {
        "rule_policy": "Rule policy",
        "model_fixed_fdr": "Model, fixed 1% false declines",
        "model_cost_optimal": "Model, cost-optimal",
        "combined": "Combined: score or amount &gt;= $500",
    }
    frame = frames["phase4_summary"].set_index("policy")
    rows = []
    for key, label in labels.items():
        r = frame.loc[key]
        rows.append([
            label, pct(r["test_decline_rate_pct"]), pct(r["test_fraud_caught_pct"], 1),
            pct(r["test_fraud_value_caught_pct"], 1),
            pct(r["test_false_decline_rate_pct"]),
            money(r["test_net_savings_usd"]),
            f"{money(r['bootstrap_low_usd'])} to {money(r['bootstrap_high_usd'])}",
        ])
    return table(["Policy", "Declines", "Fraud caught, count", "Fraud caught, value",
                  "False declines", "Net savings", "95% interval"], rows)


def sensitivity_table(frames: dict[str, pd.DataFrame]) -> str:
    frame = frames["cost_sensitivity"]
    labels = {
        "rule_policy": "Rules",
        "model_fixed_fdr": "Model 1%",
        "model_cost_optimal": "Model cost-optimal",
        "combined": "Combined",
    }
    pivoted = frame.pivot(index="scenario", columns="policy",
                          values="test_net_savings_usd")
    order = [name for name in SCENARIO_LABELS if name in pivoted.index]
    order += [name for name in pivoted.index if name not in order]
    rows = [[html.escape(SCENARIO_LABELS.get(scenario, scenario).replace("_", " "))] +
            [money(pivoted.loc[scenario, key]) for key in labels]
            for scenario in order]
    return table(["Cost scenario"] + list(labels.values()), rows)


def build(frames: dict[str, pd.DataFrame], out: Path) -> str:
    summary = frames["benchmark_summary"].set_index("dimension")
    amount = summary.loc["amt_band"]
    category = summary.loc["category"]
    state = summary.loc["state"]
    hour = summary.loc["hour"]

    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Fraud authorization dashboard</title>
<style>
  :root {{
    --navy: #1b3a5c; --ink: #1d2430; --muted: #5f6b7a; --line: #d9dee5;
    --paper: #f6f7f9; --card: #ffffff; --teal: #2a7f62; --red: #b03a2e;
  }}
  * {{ box-sizing: border-box; }}
  body {{ margin: 0; background: var(--paper); color: var(--ink);
          font-family: "Segoe UI", system-ui, -apple-system, Arial, sans-serif;
          font-size: 14px; line-height: 1.5; }}
  header {{ background: var(--navy); color: #fff; padding: 26px 32px 22px; }}
  header h1 {{ margin: 0 0 6px; font-size: 24px; font-weight: 600; letter-spacing: .2px; }}
  header p {{ margin: 0; color: #c9d6e4; max-width: 900px; }}
  main {{ max-width: 1240px; margin: 0 auto; padding: 24px 20px 56px; }}
  section {{ background: var(--card); border: 1px solid var(--line); border-radius: 8px;
             padding: 20px 22px; margin-bottom: 20px; }}
  h2 {{ margin: 0 0 4px; font-size: 17px; font-weight: 600; }}
  .sub {{ margin: 0 0 14px; color: var(--muted); }}
  .kpis {{ display: grid; grid-template-columns: repeat(5, 1fr); gap: 12px; margin: 18px 0 22px; }}
  .kpi {{ background: var(--card); border: 1px solid var(--line); border-radius: 8px;
          padding: 14px 16px; }}
  .kpi-value {{ font-size: 21px; font-weight: 600; color: var(--navy); }}
  .kpi-label {{ color: var(--muted); font-size: 12px; text-transform: uppercase;
                letter-spacing: .4px; }}
  table {{ width: 100%; border-collapse: collapse; margin: 6px 0 4px; }}
  th {{ text-align: left; font-size: 12px; text-transform: uppercase; letter-spacing: .3px;
        color: var(--muted); border-bottom: 1px solid var(--line); padding: 8px 8px; }}
  td {{ padding: 8px 8px; border-bottom: 1px solid #eef1f4; }}
  tbody tr:hover {{ background: #f3f7fa; }}
  td:nth-child(n+2), th:nth-child(n+2) {{ text-align: right; }}
  .tabs {{ display: flex; flex-wrap: wrap; gap: 8px; margin-bottom: 12px; }}
  .tab {{ border: 1px solid var(--line); background: #fff; color: var(--ink);
          border-radius: 999px; padding: 6px 14px; cursor: pointer; font-size: 13px; }}
  .tab.active {{ background: var(--navy); border-color: var(--navy); color: #fff; }}
  .tab-panel {{ display: none; }}
  .tab-panel.active {{ display: block; }}
  .figure {{ width: 100%; height: auto; border: 1px solid var(--line); border-radius: 6px;
             margin-top: 8px; }}
  .muted {{ color: var(--muted); font-size: 12.5px; }}
  .note {{ border-left: 3px solid var(--teal); padding: 4px 0 4px 12px; margin: 12px 0 0;
           color: var(--muted); }}
  .links a {{ color: var(--navy); margin-right: 14px; font-size: 13px; }}
  footer {{ color: var(--muted); font-size: 12px; text-align: center; padding: 8px 0 0; }}
  @media (max-width: 900px) {{
    .kpis {{ grid-template-columns: repeat(2, 1fr); }}
    header {{ padding: 20px; }}
    main {{ padding: 16px 12px 40px; }}
  }}
</style>
</head>
<body>
<header>
  <h1>Fraud authorization dashboard</h1>
  <p>Sparkov simulated credit-card transactions, 2019 to 2020. Synthetic data: no real
  cardholders, merchants or issuer decisions. Authorization decisions are simulated by
  this project. The benchmark compares segments with the portfolio, never with a competitor.</p>
</header>
<main>
  <div class="kpis">{kpis(frames)}</div>

  <section>
    <h2>Where the dollars sit above the portfolio rate</h2>
    <p class="sub">Excess fraud value is observed fraud dollars minus what the segment would
    carry at the portfolio's fraud-value rate. Annual figures divide two-year totals by two.
    A segment above the rate is offset by segments below it, so do not add dimensions together.</p>
    {benchmark_tabs(frames)}
    {image(out / "figures" / "fig9_benchmark_gap.png", "Excess fraud value by category and state")}
  </section>

  <section>
    <h2>Policy result on the held-out period</h2>
    <p class="sub">Thresholds were chosen on validation. Intervals resample cards, not
    transactions. The four intervals overlap, so the ranking is directional.</p>
    {policy_table(frames)}
    {image(out / "figures" / "fig8_threshold_cost.png", "Threshold choice and policy comparison")}
  </section>

  <section>
    <h2>Cost sensitivity</h2>
    <p class="sub">The threshold is re-chosen on validation under each cost set, then scored on
    test. Net savings on the test period.</p>
    {sensitivity_table(frames)}
    <p class="note">When false declines are expensive, the cheaper model point wins. When they
    are cheap, the combined policy wins. Recovery lowers the value of each caught fraud, so the
    optimal decline rate falls.</p>
  </section>

  <section>
    <h2>What the benchmark says</h2>
    <p class="sub">The three findings that survive the size floor and the train/test check.</p>
    <ul>
      <li>Amount is the strongest lever: the $500+ and $250-500 bands carry
      {money(amount['top3_annual_usd'])} of excess value a year, 100% of the positive gap
      in that dimension, and the ranking correlates at
      {corr(amount['train_test_rank_corr'])} between periods.</li>
      <li>Category is next: {html.escape(segment_list(category['top3_segments']))} carry
      {money(category['top3_annual_usd'])} a year, with a train/test rank correlation of
      {corr(category['train_test_rank_corr'])}.</li>
      <li>Hour holds up at {corr(hour['train_test_rank_corr'])}; geography does not.
      The state ranking correlates at {corr(state['train_test_rank_corr'])} between periods,
      so a state list from this book would not transfer.</li>
    </ul>
    <p class="note">Closing a segment to the portfolio rate is a ceiling, not a forecast. The
    generator created the concentration, and this book has no issuer decisions to learn from.</p>
  </section>

  <section>
    <h2>Sources</h2>
    <p class="links">
      <a href="../output/tables/benchmark_priority.csv">benchmark_priority.csv</a>
      <a href="../output/tables/benchmark_summary.csv">benchmark_summary.csv</a>
      <a href="../output/tables/phase4_summary.csv">phase4_summary.csv</a>
      <a href="../output/tables/cost_sensitivity.csv">cost_sensitivity.csv</a>
      <a href="../output/benchmark_memo.md">benchmark memo</a>
    </p>
    <p class="muted">Generated by scripts/dashboard.py. Open this file directly; it needs no
    server and no network.</p>
  </section>
</main>
<footer>Simulated data, offline analysis. Not a production fraud system.</footer>
<script>
  document.querySelectorAll('.tab').forEach(function (button) {{
    button.addEventListener('click', function () {{
      document.querySelectorAll('.tab').forEach(function (b) {{ b.classList.remove('active'); }});
      document.querySelectorAll('.tab-panel').forEach(function (p) {{ p.classList.remove('active'); }});
      button.classList.add('active');
      document.getElementById(button.dataset.target).classList.add('active');
    }});
  }});
</script>
</body>
</html>
"""


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "output")
    parser.add_argument("--dashboard", type=Path,
                        default=ROOT / "dashboard" / "fraud_dashboard.html")
    args = parser.parse_args()

    frames = load(args.out)
    args.dashboard.parent.mkdir(parents=True, exist_ok=True)
    args.dashboard.write_text(build(frames, args.out), encoding="utf-8")
    print(f"  wrote {show(args.dashboard)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
