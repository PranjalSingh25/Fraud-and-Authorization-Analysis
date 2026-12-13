"""
Dashboard tests.

The dashboard is generated from the fixture output, then the HTML is read back.
The tests check the filter controls, the row data that the filters act on, one
panel per dimension and month, and that the file stays offline: images are
embedded and nothing is fetched.
"""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import dashboard  # noqa: E402


@pytest.fixture(scope="module")
def dashboard_run(model_ready):
    db, out = model_ready
    target = out / "fraud_dashboard.html"
    for script in ("report.py", "benchmark.py", "threshold.py", "drift.py",
                   "fairness.py", "replay.py", "dashboard.py"):
        command = [sys.executable, str(ROOT / "scripts" / script),
                   "--out", str(out)]
        if script != "dashboard.py":
            command += ["--db", str(db)]
        if script == "dashboard.py":
            command += ["--dashboard", str(target)]
        result = subprocess.run(command, cwd=ROOT, capture_output=True, text=True)
        assert result.returncode == 0, result.stdout + result.stderr
    html = target.read_text(encoding="utf-8")
    return out, html


def test_dashboard_has_every_filter_control(dashboard_run):
    _, html = dashboard_run
    for control in ("segment-search", "segment-min", "segment-sort", "segment-size",
                    "fair-policy", "fair-line", "fair-above", "drift-month"):
        assert f'id="{control}"' in html
    for target in ("#segments", "#policies", "#drift", "#fairness", "#replay"):
        assert f'href="{target}"' in html


def test_segment_rows_carry_the_data_the_filters_read(dashboard_run):
    out, html = dashboard_run
    segments = pd.read_csv(out / "tables" / "benchmark_segments.csv")
    rows = re.findall(r"<tr data-dimension=", html)
    assert len(rows) == len(segments)
    dimension_panels = re.findall(r'class="tab-panel active" data-group="segment"', html)
    assert len(dimension_panels) == 1
    assert html.count('data-group="segment"') >= segments["dimension"].nunique() * 2


def test_fairness_panel_covers_both_policies_and_three_dimensions(dashboard_run):
    out, html = dashboard_run
    panels = re.findall(r'class="fair-panel[^"]*" data-policy="([^"]+)" '
                        r'data-dimension="([^"]+)"', html)
    assert len(panels) == 6
    assert {policy for policy, _ in panels} == {"combined", "model_cost_optimal"}
    assert {dimension for _, dimension in panels} == {"age_band", "city_size_band", "state"}
    fairness = pd.read_csv(out / "tables" / "fairness_segments.csv")
    assert html.count("data-index=") == int(fairness["size_ok"].sum())


def test_drift_panel_has_one_tab_per_month(dashboard_run):
    out, html = dashboard_run
    monthly = pd.read_csv(out / "tables" / "drift_monthly.csv")
    panels = re.findall(r'class="drift-panel[^"]*" data-month="([^"]+)"', html)
    assert panels == monthly["month"].astype(str).tolist()


def test_dashboard_stays_offline_and_embeds_its_figures(dashboard_run):
    _, html = dashboard_run
    assert "<script src" not in html
    assert not re.search(r'(src|href)="https?://', html)
    assert html.count("data:image/png;base64,") >= 5
    assert "fetch(" not in html
