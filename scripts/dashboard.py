"""
dashboard.py: Phase 5 and Phase 6 dashboard.

    python -m scripts.dashboard

Builds a single self-contained HTML file from the generated tables. No CDN, no
fetch calls, so it opens offline from the repository. Images are embedded as
base64. Filters run in the page: the segment explorer searches, sorts and hides
thin segments, the fairness page switches policy and dimension, and the drift
page switches month. The same tables can feed Power BI; see
dashboard/powerbi/README.md.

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

FAIRNESS_ORDER = ["age_band", "city_size_band", "state"]

POLICY_LABELS = {"combined": "Combined", "model_cost_optimal": "Model, cost-optimal"}

SCENARIO_LABELS = {
    "base": "Base",
    "low_friction": "Low friction",
    "high_friction": "High friction",
    "recovery_25": "Recovery 25%",
    "recovery_50": "Recovery 50%",
    "half_liability": "Half liability",
}

DRIFT_WARNING = 0.10
DRIFT_DRIFT = 0.25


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


def num(value) -> str:
    return f"{value:.4f}"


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
    names = ["portfolio", "benchmark_summary", "benchmark_segments",
             "phase4_summary", "cost_sensitivity", "drift_monthly",
             "drift_features", "fairness_summary", "fairness_segments",
             "replay_audit"]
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
    drift = frames["drift_monthly"]
    flagged = int((drift["status"] != "stable").sum())
    cards = [
        ("Transactions", f"{int(portfolio['n']):,}"),
        ("Fraud rate", pct(portfolio["fraud_rate_pct"], 3)),
        ("Fraud value", money(portfolio["fraud_amt"])),
        ("Combined policy net", money(policy["test_net_savings_usd"])),
        ("Drift-flagged months", f"{flagged} of {len(drift)}"),
    ]
    return "".join(
        f'<div class="kpi"><div class="kpi-value">{value}</div>'
        f'<div class="kpi-label">{label}</div></div>'
        for label, value in cards)


def segment_explorer(frames: dict[str, pd.DataFrame]) -> str:
    summary = frames["benchmark_summary"].set_index("dimension")
    segments = frames["benchmark_segments"]
    dimensions = [d for d in DIMENSION_ORDER if d in set(summary.index)]
    dimensions += [d for d in summary.index if d not in dimensions]
    buttons, panels = [], []
    for index, dimension in enumerate(dimensions):
        label = summary.loc[dimension, "dimension_label"]
        active = " active" if index == 0 else ""
        buttons.append(
            f'<button class="tab{active}" data-group="segment" '
            f'data-target="panel-{dimension}">{html.escape(label)}</button>')
        part = segments[segments["dimension"] == dimension]
        rows = []
        for _, row in part.sort_values("annual_excess_usd", ascending=False).iterrows():
            qualified = bool(row["size_ok"])
            rows.append(
                f'<tr data-dimension="{dimension}" '
                f'data-segment="{html.escape(segment_list(row["segment"]))}" '
                f'data-excess="{row["annual_excess_usd"]:.2f}" '
                f'data-rate="{row["fraud_rate_pct"]:.4f}" '
                f'data-lift="{row["lift"]:.4f}" '
                f'data-sizeok="{qualified}"'
                + (' class="size-no"' if not qualified else "") + ">"
                + f'<td>{html.escape(segment_list(row["segment"]))}</td>'
                + f'<td>{int(row["n"]):,}</td>'
                + f'<td>{pct(row["fraud_rate_pct"])}</td>'
                + f'<td>{row["lift"]:.2f}x</td>'
                + f'<td>{money(row["annual_excess_usd"])}</td>'
                + f'<td>{"yes" if qualified else "thin"}</td>'
                + "</tr>")
        gaps = summary.loc[dimension]
        note = (f"{int(gaps['positive_segments'])} of {int(gaps['size_ok_segments'])} "
                f"segments sit above the portfolio rate. Train/test rank correlation "
                f"{corr(gaps['train_test_rank_corr'])}." if pd.notna(
                    gaps["train_test_rank_corr"]) else
                f"{int(gaps['positive_segments'])} of {int(gaps['size_ok_segments'])} "
                f"segments sit above the portfolio rate.")
        body = (f'<table class="seg-table"><thead><tr><th>Segment</th><th>Transactions</th>'
                f'<th>Fraud rate</th><th>Lift</th><th>Excess per year</th>'
                f'<th>Size floor</th></tr></thead><tbody>{"".join(rows)}</tbody></table>')
        panels.append(
            f'<div class="tab-panel{active}" data-group="segment" id="panel-{dimension}">'
            + body
            + f'<p class="muted">{html.escape(note)}</p>'
            + f'<p class="muted seg-count">Showing all {len(rows)} segments.</p></div>')
    toolbar = (
        '<div class="toolbar">'
        '<label>Search <input id="segment-search" type="search" '
        'placeholder="segment name"></label>'
        '<label>Minimum excess a year <input id="segment-min" type="number" '
        'value="0" min="0" step="1000"></label>'
        '<label>Sort <select id="segment-sort">'
        '<option value="excess">Excess, high to low</option>'
        '<option value="rate">Fraud rate, high to low</option>'
        '<option value="lift">Lift, high to low</option>'
        '<option value="name">Segment name</option></select></label>'
        '<label class="check"><input id="segment-size" type="checkbox" checked> '
        'Size-qualified only</label>'
        "</div>")
    return (toolbar + '<div class="tabs" data-group="segment">' + "".join(buttons) + "</div>"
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


def drift_panel(frames: dict[str, pd.DataFrame]) -> str:
    monthly = frames["drift_monthly"]
    features = frames["drift_features"]
    options = "".join(
        f'<option value="{row.month}">{row.month}'
        f'{"" if row.status == "stable" else " (" + row.status + ")"}</option>'
        for row in monthly.itertuples())
    panels = []
    for index, row in enumerate(monthly.itertuples()):
        active = " active" if index == 0 else ""
        part = features[features["month"] == row.month].sort_values("psi", ascending=False)
        rows = []
        for feature in part.itertuples():
            status = ("drift" if feature.psi >= DRIFT_DRIFT else
                      "warning" if feature.psi >= DRIFT_WARNING else "stable")
            rows.append([html.escape(str(feature.feature)), num(feature.psi),
                         f'<span class="badge {status}">{status}</span>'])
        badge = ("drift" if row.status == "drift" else
                 "warning" if row.status == "warning" else "stable")
        panels.append(
            f'<div class="drift-panel{active}" data-month="{row.month}">'
            f'<p><strong>{row.month}</strong> '
            f'<span class="badge {badge}">{row.status}</span> '
            f'<span class="muted">{int(row.rows):,} rows, score PSI {num(row.score_psi)}, '
            f'worst feature {html.escape(str(row.feature_at_max))} at '
            f'{num(row.max_feature_psi)}, recall {pct(row.fraud_caught_pct, 1)}</span></p>'
            + table(["Feature", "PSI", "Status"], rows)
            + "</div>")
    return ('<div class="toolbar"><label>Month <select id="drift-month">'
            + options + "</select></label></div>" + "".join(panels))


def fairness_panel(frames: dict[str, pd.DataFrame]) -> str:
    segments = frames["fairness_segments"]
    summary = frames["fairness_summary"].set_index(["policy", "dimension"])
    policies = [p for p in POLICY_LABELS if p in set(segments["policy"])]
    buttons = []
    for index, dimension in enumerate(FAIRNESS_ORDER):
        label = {"age_band": "Cardholder age", "city_size_band": "City size",
                 "state": "State"}.get(dimension, dimension)
        active = " active" if index == 0 else ""
        buttons.append(
            f'<button class="tab{active}" data-group="fair-dim" data-dim="{dimension}">'
            f"{html.escape(label)}</button>")
    policy_options = "".join(
        f'<option value="{policy}">{POLICY_LABELS[policy]}</option>' for policy in policies)
    panels = []
    for policy in policies:
        for dimension in FAIRNESS_ORDER:
            if (policy, dimension) not in summary.index:
                continue
            active = " active" if (policy == policies[0] and dimension == FAIRNESS_ORDER[0]) else ""
            part = segments[(segments["policy"] == policy)
                            & (segments["dimension"] == dimension)
                            & (segments["size_ok"])]
            part = part.sort_values("fdr_index", ascending=False)
            body = []
            for row in part.itertuples():
                flag = ('<span class="badge drift">above line</span>' if row.flag
                        else '<span class="badge stable">inside</span>')
                body.append(
                    f'<tr data-index="{row.fdr_index:.4f}">'
                    + f'<td>{html.escape(str(row.segment_label))}</td>'
                    + f'<td>{int(row.legit_n):,}</td>'
                    + f'<td>{int(row.false_declines):,}</td>'
                    + f'<td>{pct(row.false_decline_rate_pct)}</td>'
                    + f'<td>{pct(row.false_decline_low_pct)} to '
                      f'{pct(row.false_decline_high_pct)}</td>'
                    + f'<td>{row.fdr_index:.2f}</td>'
                    + f'<td>{flag}</td></tr>')
            note = summary.loc[(policy, dimension)]
            panels.append(
                f'<div class="fair-panel{active}" data-policy="{policy}" '
                f'data-dimension="{dimension}">'
                + f'<p class="muted">Book false-decline rate '
                  f'{pct(note["book_fdr_pct"])}, index range '
                  f'{note["min_index"]:.2f} to {note["max_index"]:.2f}, '
                  f'{int(note["flagged_segments"])} above the line.</p>'
                + '<table><thead><tr><th>Group</th><th>Legitimate txns</th>'
                  '<th>False declines</th><th>Rate</th><th>95% interval</th>'
                  '<th>Index</th><th>Flag</th></tr></thead><tbody>'
                + "".join(body) + "</tbody></table>"
                + f'<p class="muted fair-count">Showing all {len(body)} '
                  f'size-qualified groups.</p></div>')
    toolbar = (
        '<div class="toolbar">'
        '<label>Policy <select id="fair-policy">' + policy_options + "</select></label>"
        '<label>Line <input id="fair-line" type="number" value="1.25" min="0.5" '
        'max="3" step="0.05"></label>'
        '<label class="check"><input id="fair-above" type="checkbox"> '
        'Only groups above the line</label>'
        "</div>")
    return (toolbar + '<div class="tabs" data-group="fair-dim">' + "".join(buttons)
            + "</div>" + "".join(panels))


def replay_table(frames: dict[str, pd.DataFrame]) -> str:
    audit = frames["replay_audit"]
    rows = [[html.escape(str(r.version)), html.escape(str(r.policy)),
             f"{r.threshold:.6f}", money(r.amount_floor_usd),
             f"{int(r.declines):,}", f"{int(r.false_declines):,}",
             money(r.net_savings_usd), f"<code>{r.decision_hash[:12]}</code>"]
            for r in audit.itertuples()]
    return table(["Version", "Policy", "Threshold", "Floor", "Declines",
                  "False declines", "Net savings", "Decision hash"], rows)


def build(frames: dict[str, pd.DataFrame], out: Path) -> str:
    summary = frames["benchmark_summary"].set_index("dimension")
    amount = summary.loc["amt_band"]
    category = summary.loc["category"]
    state = summary.loc["state"]
    hour = summary.loc["hour"]
    drift = frames["drift_monthly"]
    flagged = drift[drift["status"] != "stable"]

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
    --amber: #a86b00;
  }}
  * {{ box-sizing: border-box; }}
  body {{ margin: 0; background: var(--paper); color: var(--ink);
          font-family: "Segoe UI", system-ui, -apple-system, Arial, sans-serif;
          font-size: 14px; line-height: 1.5; }}
  header {{ background: var(--navy); color: #fff; padding: 26px 32px 22px; }}
  header h1 {{ margin: 0 0 6px; font-size: 24px; font-weight: 600; letter-spacing: .2px; }}
  header p {{ margin: 0; color: #c9d6e4; max-width: 900px; }}
  nav {{ display: flex; flex-wrap: wrap; gap: 6px; margin-top: 16px; }}
  nav a {{ color: #dbe6f1; text-decoration: none; font-size: 13px;
           border: 1px solid #3d5b7a; border-radius: 999px; padding: 4px 12px; }}
  nav a:hover {{ background: #2a4b6d; }}
  main {{ max-width: 1240px; margin: 0 auto; padding: 24px 20px 56px; }}
  section {{ background: var(--card); border: 1px solid var(--line); border-radius: 8px;
             padding: 20px 22px; margin-bottom: 20px; scroll-margin-top: 12px; }}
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
  tr.size-no td {{ color: var(--muted); }}
  code {{ font-size: 12px; }}
  .tabs {{ display: flex; flex-wrap: wrap; gap: 8px; margin-bottom: 12px; }}
  .tab {{ border: 1px solid var(--line); background: #fff; color: var(--ink);
          border-radius: 999px; padding: 6px 14px; cursor: pointer; font-size: 13px; }}
  .tab.active {{ background: var(--navy); border-color: var(--navy); color: #fff; }}
  .tab-panel, .fair-panel, .drift-panel {{ display: none; }}
  .tab-panel.active, .fair-panel.active, .drift-panel.active {{ display: block; }}
  .toolbar {{ display: flex; flex-wrap: wrap; align-items: end; gap: 14px;
              margin: 0 0 14px; padding: 12px 14px; background: #f8fafc;
              border: 1px solid var(--line); border-radius: 8px; }}
  .toolbar label {{ display: flex; flex-direction: column; gap: 4px;
                    font-size: 12px; color: var(--muted); }}
  .toolbar label.check {{ flex-direction: row; align-items: center; gap: 6px;
                          color: var(--ink); }}
  .toolbar input, .toolbar select {{ border: 1px solid var(--line); border-radius: 6px;
                                     padding: 5px 8px; font: inherit; color: var(--ink);
                                     background: #fff; }}
  .figure {{ width: 100%; height: auto; border: 1px solid var(--line); border-radius: 6px;
             margin-top: 8px; }}
  .muted {{ color: var(--muted); font-size: 12.5px; }}
  .note {{ border-left: 3px solid var(--teal); padding: 4px 0 4px 12px; margin: 12px 0 0;
           color: var(--muted); }}
  .badge {{ display: inline-block; border-radius: 999px; padding: 1px 9px;
            font-size: 11px; text-transform: uppercase; letter-spacing: .3px; }}
  .badge.stable {{ background: #e3f1ea; color: var(--teal); }}
  .badge.warning {{ background: #fbf0dc; color: var(--amber); }}
  .badge.drift {{ background: #f8e3e0; color: var(--red); }}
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
  <nav>
    <a href="#segments">Segments</a>
    <a href="#policies">Policies</a>
    <a href="#drift">Drift</a>
    <a href="#fairness">Fairness</a>
    <a href="#replay">Replay</a>
    <a href="#findings">Findings</a>
  </nav>
</header>
<main>
  <div class="kpis">{kpis(frames)}</div>

  <section id="segments">
    <h2>Where the dollars sit above the portfolio rate</h2>
    <p class="sub">Excess fraud value is observed fraud dollars minus what the segment would
    carry at the portfolio's fraud-value rate. Annual figures divide two-year totals by two.
    A segment above the rate is offset by segments below it, so do not add dimensions together.
    The filters run in this file, and thin segments stay visible only when the size box is
    unchecked.</p>
    {segment_explorer(frames)}
    {image(out / "figures" / "fig9_benchmark_gap.png", "Excess fraud value by category and state")}
  </section>

  <section id="policies">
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

  <section id="drift">
    <h2>Monthly drift against the validation block</h2>
    <p class="sub">PSI compares each full test month with the validation block. Warning at
    {DRIFT_WARNING:.2f}, drift at {DRIFT_DRIFT:.2f}. Feature drift sits beside score drift
    because an input can move without moving the decision.</p>
    {drift_panel(frames)}
    {image(out / "figures" / "fig10_drift.png", "Score and feature drift by month")}
    <p class="note">{len(flagged)} of {len(drift)} months are flagged. December is flagged on
    spend_last_24h while the score stays stable, so the flag is a volume effect in a feature
    the model uses in interactions.</p>
  </section>

  <section id="fairness">
    <h2>False-decline burden by group</h2>
    <p class="sub">The index divides a group's false-decline rate by the book rate, so 1.00 is
    average. The 1.25 line is a screening convention, not a legal test. This file has no
    protected attribute; age, city size and state are proxies.</p>
    {fairness_panel(frames)}
    <p class="muted">The chart below is the headline combined policy, whatever the table
    selector shows.</p>
    {image(out / "figures" / "fig11_fairness.png", "False-decline rate by age and state index")}
    <p class="note">Every group on the state watch list has a Wilson interval that reaches below
    1.25, so the flags are a watch list rather than a finding.</p>
  </section>

  <section id="replay">
    <h2>Named policy versions and decision replay</h2>
    <p class="sub">Each policy is frozen into a record and replayed from the stored scores. The
    replay reconciles to the Phase 4 summary and the decision hashes are checked to be stable.</p>
    {replay_table(frames)}
    {image(out / "figures" / "fig13_replay.png", "Replayed policy value and decline rates")}
    <p class="muted">A changed threshold, floor or cost earns the next version; a rollback
    reactivates the earlier record. The registry is a CSV kept append-only by convention.</p>
  </section>

  <section id="findings">
    <h2>What the analysis says</h2>
    <p class="sub">The findings that survive the size floor and the train/test check.</p>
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
      <a href="../output/tables/benchmark_segments.csv">benchmark_segments.csv</a>
      <a href="../output/tables/benchmark_summary.csv">benchmark_summary.csv</a>
      <a href="../output/tables/phase4_summary.csv">phase4_summary.csv</a>
      <a href="../output/tables/drift_monthly.csv">drift_monthly.csv</a>
      <a href="../output/tables/fairness_segments.csv">fairness_segments.csv</a>
      <a href="../output/tables/replay_audit.csv">replay_audit.csv</a>
    </p>
    <p class="muted">Generated by scripts/dashboard.py. Open this file directly; it needs no
    server and no network.</p>
  </section>
</main>
<footer>Simulated data, offline analysis. Not a production fraud system.</footer>
<script>
  document.querySelectorAll('.tab').forEach(function (button) {{
    button.addEventListener('click', function () {{
      var group = button.dataset.group;
      document.querySelectorAll('.tab[data-group="' + group + '"]').forEach(function (b) {{
        b.classList.toggle('active', b === button);
      }});
      if (group === 'segment') {{
        document.querySelectorAll('.tab-panel[data-group="segment"]').forEach(function (p) {{
          p.classList.toggle('active', p.id === button.dataset.target);
        }});
        applySegments();
      }}
      if (group === 'fair-dim') {{
        currentDimension = button.dataset.dim;
        applyFairness();
      }}
    }});
  }});

  var segSearch = document.getElementById('segment-search');
  var segMin = document.getElementById('segment-min');
  var segSort = document.getElementById('segment-sort');
  var segSize = document.getElementById('segment-size');

  function applySegments() {{
    var text = (segSearch.value || '').trim().toLowerCase();
    var floor = parseFloat(segMin.value) || 0;
    document.querySelectorAll('tr[data-dimension]').forEach(function (row) {{
      var okText = row.dataset.segment.toLowerCase().indexOf(text) !== -1;
      var okSize = !segSize.checked || row.dataset.sizeok === 'True';
      var okMoney = parseFloat(row.dataset.excess) >= floor;
      row.style.display = (okText && okSize && okMoney) ? '' : 'none';
    }});
    document.querySelectorAll('.seg-count').forEach(function (label) {{
      var panel = label.closest('.tab-panel');
      var rows = panel.querySelectorAll('tr[data-dimension]');
      var shown = Array.prototype.filter.call(rows, function (row) {{
        return row.style.display !== 'none';
      }}).length;
      label.textContent = 'Showing ' + shown + ' of ' + rows.length + ' segments.';
    }});
  }}

  function sortSegments() {{
    var key = segSort.value;
    document.querySelectorAll('.seg-table tbody').forEach(function (body) {{
      var rows = Array.prototype.slice.call(body.querySelectorAll('tr'));
      rows.sort(function (a, b) {{
        if (key === 'name') {{
          return a.dataset.segment.localeCompare(b.dataset.segment);
        }}
        return parseFloat(b.dataset[key]) - parseFloat(a.dataset[key]);
      }});
      rows.forEach(function (row) {{ body.appendChild(row); }});
    }});
  }}

  [segSearch, segMin, segSize].forEach(function (control) {{
    control.addEventListener('input', applySegments);
  }});
  segSort.addEventListener('change', function () {{ sortSegments(); applySegments(); }});
  sortSegments();
  applySegments();

  var fairPolicy = document.getElementById('fair-policy');
  var fairLine = document.getElementById('fair-line');
  var fairAbove = document.getElementById('fair-above');
  var currentDimension = '{FAIRNESS_ORDER[0]}';

  function applyFairness() {{
    document.querySelectorAll('.fair-panel').forEach(function (panel) {{
      panel.classList.toggle('active',
        panel.dataset.policy === fairPolicy.value &&
        panel.dataset.dimension === currentDimension);
    }});
    var line = parseFloat(fairLine.value) || 1.25;
    document.querySelectorAll('.fair-panel').forEach(function (panel) {{
      var rows = panel.querySelectorAll('tr[data-index]');
      Array.prototype.forEach.call(rows, function (row) {{
        row.style.display = (!fairAbove.checked ||
          parseFloat(row.dataset.index) >= line) ? '' : 'none';
      }});
      var shown = Array.prototype.filter.call(rows, function (row) {{
        return row.style.display !== 'none';
      }}).length;
      var label = panel.querySelector('.fair-count');
      if (label) {{
        label.textContent = 'Showing ' + shown + ' of ' + rows.length +
          ' size-qualified groups.';
      }}
    }});
  }}

  [fairPolicy, fairLine, fairAbove].forEach(function (control) {{
    control.addEventListener('input', applyFairness);
    control.addEventListener('change', applyFairness);
  }});
  applyFairness();

  var driftMonth = document.getElementById('drift-month');
  function applyDrift() {{
    document.querySelectorAll('.drift-panel').forEach(function (panel) {{
      panel.classList.toggle('active', panel.dataset.month === driftMonth.value);
    }});
  }}
  driftMonth.addEventListener('change', applyDrift);
  applyDrift();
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
