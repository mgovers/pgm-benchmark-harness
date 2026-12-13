# SPDX-FileCopyrightText: Martijn Govers <martygovers@hotmail.com>
#
# SPDX-License-Identifier: MPL-2.0

"""`pgmbench gate` on small synthetic campaigns (synth.py: pf.newton_raphson is 6% slower in the branch)."""

from __future__ import annotations

import pandas as pd
import pytest
from synth import make_campaign

from pgmbench import cli, paths
from pgmbench.analysis import gate as G


def test_regression_hint_with_control(tree, capsys: pytest.CaptureFixture[str]) -> None:
    make_campaign("c", trials=1, control=True)  # a single pass: preliminary cases count
    t = G.gate_table("c")
    assert {"aa_mean", "aa_z"} <= set(t.columns)
    assert set(t["group"]) == {"pf", "se", "init"}  # init-only cases are their own group
    nr = t[(t["sym"] == "sym") & (t["group"] == "pf") & (t["dim"] == "method") & (t["value"] == "newton_raphson")]
    assert len(nr) == 1 and nr["mean"].iloc[0] == pytest.approx(0.058, abs=0.01) and nr["z"].iloc[0] > 3
    assert (t["n"] >= 5).all()
    assert G.gate(["c"]) == 1
    out = capsys.readouterr().out
    assert "not a verdict" in out and "REGRESSION HINT" in out and "method=newton_raphson" in out
    assert "regression hint(s), 0 A/A drift warning(s)" in out
    assert (paths.RESULTS / "c" / "gate.txt").read_text(encoding="utf-8") in out
    # a higher threshold hides the 6% regression; z = 0 at threshold 0 flags A/A drift too (but never fails on it)
    assert G.gate(["c"], threshold=0.1) == 0
    G.gate(["c"], threshold=0.0, z=0.0)
    assert "A/A drift" in capsys.readouterr().out


def test_no_control_no_regression(tree, capsys: pytest.CaptureFixture[str]) -> None:
    dims = {"calc": ["se"], "symmetric": [True], "topology": ["radial", "heavy"], "n_nodes": [10, 100, 1000]}
    make_campaign("se", trials=2, dims={**dims, "batch": ["single", 1, 10, 100]}, mismatches=False)
    t = G.gate_table("se")
    assert "aa_mean" not in t and set(t["group"]) == {"se"}
    assert G.gate(["se"]) == 0
    out = capsys.readouterr().out
    assert "0 regression hint(s)" in out and "REGRESSION HINT" not in out
    # min_cases larger than any group: nothing to show
    assert G.gate_table("se", min_cases=1000).empty


def test_missing_and_empty_campaigns(tree, capsys: pytest.CaptureFixture[str]) -> None:
    make_campaign("empty", trials=0)
    assert G.gate(["empty"]) == 0
    assert "no usable cases yet" in capsys.readouterr().out
    assert G.gate(["empty", "nope"]) == 2
    assert "nope: no campaign database" in capsys.readouterr().out


def test_control_without_aa_ratios(tree, monkeypatch: pytest.MonkeyPatch) -> None:
    make_campaign("c", trials=1, control=True)
    real = G.stats.case_table
    monkeypatch.setattr(
        G.stats, "case_table", lambda camp, s: (pd.DataFrame(),) * 3 if s.pair[0] == "control" else real(camp, s)
    )
    assert G.gate_table("c").empty  # A/B cases without an A/A ratio cannot be corrected: left out


def test_gate_command(tree) -> None:
    make_campaign("c", trials=1, control=True)
    with pytest.raises(SystemExit) as e:
        cli.main(["gate", "c", "--threshold", "0.2", "--z", "2", "--min-cases", "3"])
    assert e.value.code == 0
    with pytest.raises(SystemExit) as e:
        cli.main(["gate", "c"])
    assert e.value.code == 1
