# SPDX-FileCopyrightText: Martijn Govers <martygovers@hotmail.com>
#
# SPDX-License-Identifier: MPL-2.0

"""Report and overview generation on small synthetic campaigns."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from synth import make_campaign

from pgmbench import paths
from pgmbench.analysis import cli as acli
from pgmbench.analysis import overview as O
from pgmbench.analysis import report as R
from pgmbench.analysis import stats as S
from pgmbench.analysis.load import load


def _read(p: Path) -> str:
    return p.read_text(encoding="utf-8")


def test_full_report_with_control(tree) -> None:
    make_campaign("c", control=True)
    out = R.build_report("c", S.Settings())
    assert out == paths.RESULTS / "c" / "report.html"
    html = _read(out)
    assert "pgmbench report: c" in html and "PRELIMINARY" not in html
    assert "At a glance" in html and "A/A change" in html
    assert "Internal A/A control" in html and "No significant A/A shift" in html
    assert "Significance summary" in html and "Regressions</b>" in html
    assert "Iteration / result mismatches: <b>2</b>" in html
    assert "Error trials: <b>1</b>" in html
    assert "plotly" in html.lower()
    details = _read(out.with_name("report-details.html"))
    assert "Absolute cost model" in details and "Per-case significance" in details and "Order effects" in details
    assert "iter_mismatch" in details and "WorkerDied: boom" in details
    csvs = {p.name for p in (paths.RESULTS / "c" / "analysis").glob("*.csv")}
    assert {"cases.csv", "trials.csv", "significance_cases.csv", "aa_summary.csv", "scaling_fit.csv"} <= csvs
    cases = pd.read_csv(paths.RESULTS / "c" / "analysis" / "significance_cases.csv")
    assert {"regression", "improvement", "equivalent"} <= set(cases["verdict"])
    assert not out.with_suffix(".tmp").exists()


def test_report_with_copy_rotation(tree) -> None:
    offsets = {"main-c1": 0.02, "main-c3": -0.02, "branch-c2": 0.01}
    make_campaign("rot", control=True, plan_kw={"copies": 3}, env_offsets=offsets)
    html = _read(R.build_report("rot", S.Settings()))
    assert "copy rotation</b> over 3 file copies" in html and "File copies" in html
    assert "main-c1: +" in html and "for A/A (control and main share their copies)" in html
    off = pd.read_csv(paths.RESULTS / "rot" / "analysis" / "copy_offsets.csv")
    assert set(off["slot"]) == {"main", "branch", "control"} and len(off) == 9
    make_campaign("rot2", plan_kw={"copies": 3}, env_offsets=offsets)  # without a control
    html = _read(R.build_report("rot2", S.Settings()))
    assert "File copies" in html and "for A/A" not in html
    make_campaign("c0")
    assert "File copies" not in _read(R.build_report("c0", S.Settings()))


@pytest.mark.parametrize("metric", ["cycles", "core"])
def test_other_metrics(tree, metric: str) -> None:
    make_campaign("c")
    out = R.build_report("c", S.Settings(metric=metric))
    assert out.name == f"report-{metric}.html"
    html = _read(out)
    assert R.METRIC_TEXT[metric] in html
    # report variants not generated yet are greyed out with the command that makes them
    assert "uv run pgmbench report c --preliminary" in html


def test_preliminary_and_single_trial(tree) -> None:
    make_campaign("one", trials=1, control=True)
    final = _read(R.build_report("one", S.Settings()))
    assert "No case has 3 trials yet" in final
    assert "no A/A trials yet" in final or "too few cases" in final or "A/A check" in final
    prelim_path = R.build_report("one", S.Settings(preliminary=True))
    assert prelim_path.name == "report-prelim.html"
    prelim = _read(prelim_path)
    assert "(PRELIMINARY)" in prelim and "Preliminary report" in prelim
    assert "Preliminary: mostly single trials" in prelim
    # the final report now links the preliminary one in its nav bar (regenerate to see it)
    again = _read(R.build_report("one", S.Settings()))
    assert 'href="report-prelim.html"' in again


def test_aa_campaign_report(tree) -> None:
    make_campaign("aa", aa=True)
    html = _read(R.build_report("aa", S.Settings()))
    assert "A/A control campaign" in html and "A/A false discoveries and resolution" in html
    assert (paths.RESULTS / "aa" / "analysis" / "aa_summary.csv").exists()


def test_platform_notes_and_old_harness(tree) -> None:
    make_campaign("x", platforms=("windows", "wsl"), harness=False, mismatches=False, errors=False)
    html = _read(R.build_report("x", S.Settings()))
    assert "Cross-platform pairing" in html and "older harness version" in html
    assert "Iteration / result mismatches: <b>0</b>" in html and "Error trials: <b>0</b>" in html
    make_campaign("w", platforms=("wsl",), running=True)
    assert "Both slots run inside WSL2" in _read(R.build_report("w", S.Settings()))


def test_report_without_trials(tree) -> None:
    make_campaign("e", trials=0, errors=False)
    html = _read(R.build_report("e", S.Settings()))
    assert "No case has 3 trials yet" in html and "Error trials: <b>0</b>" in html


def test_report_custom_output(tree, tmp_path: Path) -> None:
    make_campaign("c", trials=1)
    out = R.build_report("c", S.Settings(), out=tmp_path / "mine.html")
    assert out.exists() and (tmp_path / "mine-details.html").exists()


def test_small_formatters() -> None:
    s = S.Settings()
    assert R._pct(np.nan) == "" and R._pct(1.05) == "+5.00%"
    assert R._ci(np.nan, 1) == "" and R._ci(0.9, 1.1) == "[-10.00, +10.00]%"
    assert R._q(np.nan, 0.05) == "" and R._q(0.0001, 0.05) == "<b>&lt;0.001</b>" and R._q(0.2, 0.05) == "0.200"
    assert R.fmt_change(1.0, np.nan) == "+1.0%" and "(±2.0)" in R.fmt_change(-1.0, 2.0)
    assert R.change_marker(-5, 2)[0] == "+ faster" and "slower" in R.change_marker(5, 2)[0]
    assert "equal" in R.change_marker(1, 2)[0]
    assert R._table(None) == "<p><i>no data yet</i></p>"
    big = pd.DataFrame({"x": np.arange(5.0)})
    assert "3 more rows" in R._table(big, max_rows=2)
    assert R.sig_table(pd.DataFrame(), ["a"], "n", "n", s) == "<p><i>nothing to test yet</i></p>"
    rows = pd.DataFrame({"label": ["a", "b", "c"], "trials": 3, "ratio": 1.0, "verdict": "equivalent"})
    assert "1 more rows" in R.sig_table(rows, ["label"], "trials", "trials", s, max_rows=2)
    assert R.report_stem("core", True) == "report-core-prelim"
    assert R.glance_order(["sym pf", "asym init (model construction)", "asym pf"]) == [
        "asym pf",
        "asym init (model construction)",
        "sym pf",
    ]
    assert R.glance_rows(pd.DataFrame(), None) is None
    assert R.aa_summary(pd.DataFrame(), s).empty
    assert R._list([1.0, np.inf, np.nan]) == [1.0, None, None]


def test_figures_with_sparse_data() -> None:
    fig = R.fig_scaling(pd.DataFrame(columns=["config"]), pd.DataFrame(columns=["config"]), "seconds")
    assert fig["layout"]["updatemenus"] == [] and "not enough" in fig["layout"]["title"]["text"]


def test_overview(tree) -> None:
    make_campaign("a", control=True)
    make_campaign("b", trials=1, platforms=("wsl",), running=True)
    make_campaign("e", trials=0, errors=False)
    R.build_report("a", S.Settings())
    out = O.build_overview(["a", "b", "e", "missing"], S.Settings(), "ov")
    assert out == paths.RESULTS / "_overview" / "ov.html"
    html = _read(out)
    assert "pgmbench overview: ov" in html and "Change branch vs main, per compiler" in html
    assert "MSVC" in html and "GCC (WSL)" in html
    assert "prelim." in html and "final (≥ 3 trials)" in html and "no data yet" in html
    assert '<a href="../a/report.html">summary</a>' in html and "preliminary: not generated" in html
    assert "A/A" in html and "running" in html and "not started" in html
    assert json.loads((paths.RESULTS / "_overview" / "ov.json").read_text())["campaigns"] == ["a", "b", "e", "missing"]
    # refresh: only overviews that include the campaign
    O.build_overview(["e"], S.Settings(), "other")
    assert O.refresh_overviews("b", S.Settings()) == [out]
    # one definition per name, whatever the metric: the last build defines the campaign list
    cyc = O.build_overview(["a"], S.Settings(metric="cycles"), "ov")
    assert cyc.name == "ov-cycles.html"
    assert O.refresh_overviews("b", S.Settings()) == []
    assert O.refresh_overviews("nobody", S.Settings()) == []


def test_overview_without_data(tree) -> None:
    html = _read(O.build_overview(["missing"], S.Settings(), "empty"))
    assert "No campaign has data yet" in html


def test_compiler_and_progress(tree) -> None:
    make_campaign("p", trials=2)
    camp = load("p")
    assert O._compiler(camp) == "MSVC"
    camp.meta["builds"] = {"main": {"toolchain": "weird"}}
    assert O._compiler(camp) == "weird"
    prog = O._progress(camp)
    assert prog["passes"] == 3 and prog["per_pass"][:2] == [len(camp.cases)] * 2
    assert prog["per_pass"][2] == 1  # the error trial (pass index 2)
    assert prog["full_passes"] == 2 and prog["adaptive_trials"] == 0
    assert prog["state"] == "plan complete"


def test_run_report_cli(tree, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    monkeypatch.setattr(acli.sysinfo, "place_controller", lambda others: None)
    make_campaign("c", trials=1)
    O.build_overview(["c"], S.Settings(), "ov")
    acli.run_report(["c", "missing"], preliminary=True)
    out = capsys.readouterr().out
    assert "report-prelim.html" in out and "&preliminary=true" in out
    assert "overview: " in out and "missing: report failed" in out
    sleeps: list[float] = []

    def stop(sec: float) -> None:
        sleeps.append(sec)
        raise KeyboardInterrupt

    monkeypatch.setattr(acli.time, "sleep", stop)
    with pytest.raises(KeyboardInterrupt):
        acli.run_report(["c"], metric="cycles", keep_noisy=True, watch=0.5)
    assert sleeps == [30.0]


def test_robust_range_ignores_extreme_ci_bars() -> None:
    from pgmbench.analysis.report import _cut_note, robust_range

    pct = np.linspace(-10, 10, 100)
    lo, hi = pct - 3, pct + 3
    hi[0] = 500.0  # one very noisy case
    rng, cut = robust_range(pct, lo, hi, margin=0.02)
    assert rng is not None and rng[1] < 30 and rng[0] < -10
    assert cut == 1 and "1 CI bar " in _cut_note(cut)
    assert _cut_note(0) == ""
    assert robust_range([], [], [], 0.02) == (None, 0)
    rng, cut = robust_range([0.1], [], [], 0.02)  # margin lines stay visible
    assert rng is not None and rng[0] < -2 < 2 < rng[1] and cut == 0
    rng, cut = robust_range([1, 2, 3], [0, 1, 2], [2, 3, 500], 0.02)  # few cases: the outlier bar is still cut
    assert rng is not None and rng[1] < 10 and cut == 1
    nan = float("nan")
    rng, cut = robust_range([1.0, 2.0], [nan, 1.0], [nan, 3.0], 0.02)  # NaN CI bounds: ignored, not counted
    assert rng is not None and cut == 0
    rng, _ = robust_range([0.0], [nan], [nan], 0.0)  # never an empty range
    assert rng is not None and rng[1] > rng[0]
