# SPDX-FileCopyrightText: Martijn Govers <martygovers@hotmail.com>
#
# SPDX-License-Identifier: MPL-2.0

"""`pgmbench gate` on small synthetic campaigns (synth.py: pf.newton_raphson is 6% slower in the branch)."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pandas as pd
import pytest
from synth import make_campaign

from pgmbench import cli, paths
from pgmbench import plan as P
from pgmbench.analysis import gate as G
from pgmbench.analysis.load import load as load_campaign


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


def test_hint_on_either_side(tree, capsys: pytest.CaptureFixture[str]) -> None:
    # the control copy runs 2% fast: corrected = raw + 2%. se / init (raw 0) are hints on the corrected side
    make_campaign("off", trials=1, control=True, control_offset=-0.02)
    t = G.gate_table("off")
    assert {"raw_mean", "raw_se", "raw_z", "case_ids"} <= set(t.columns)
    se = t[(t["sym"] == "sym") & (t["group"] == "se") & (t["dim"] == "all")].iloc[0]
    assert se["raw_mean"] == pytest.approx(0.0, abs=0.003) and se["mean"] == pytest.approx(0.02, abs=0.003)
    assert se["mean"] == pytest.approx(se["raw_mean"] - se["aa_mean"])
    assert G.gate(["off"]) == 1
    out = capsys.readouterr().out
    assert "REGRESSION HINT (raw+corrected)" in out and "REGRESSION HINT (corrected)" in out and "raw change" in out
    data = json.loads((paths.RESULTS / "off" / "gate.json").read_text(encoding="utf-8"))
    by = {(r["sym"], r["group"], r["subset"]): r for r in data["rows"]}
    assert by[("sym", "pf", "method=newton_raphson")]["trigger"] == "raw+corrected"  # raw +6%, corrected +8%
    assert by[("sym", "se", "all")]["trigger"] == "corrected" and ("sym", "init", "all") in by
    assert data["case_ids"] == sorted({c for r in data["rows"] for c in r["case_ids"]})
    # the control copy runs 6% slow: pf.newton_raphson corrected ~0 but raw +6%: still a hint (raw side), as an
    # offset of the control copy must not mask a regression
    make_campaign("slowctl", trials=1, control=True, control_offset=0.06)
    assert G.gate(["slowctl"]) == 1
    assert "REGRESSION HINT (raw)" in capsys.readouterr().out
    rows = json.loads((paths.RESULTS / "slowctl" / "gate.json").read_text(encoding="utf-8"))["rows"]
    assert rows and all(r["trigger"] == "raw" for r in rows)
    assert {r["subset"] for r in rows} >= {"method=newton_raphson"}


def test_is_small() -> None:
    assert G.ub90(0.01, 0.01) == pytest.approx(math.expm1(0.01 + 1.645 * 0.01))
    assert G.ub90(0.0, None) == math.inf and G.ub90(0.0, math.inf) == math.inf
    small = {"raw_mean": 0.0, "raw_se": 0.001, "mean": 0.0, "se": 0.001, "aa_mean": 0.0}
    assert G.is_small(small, 0.02)
    # a mean near zero is not enough: too uncertain (raw or corrected side) -> persists
    assert not G.is_small({**small, "raw_se": 0.02}, 0.02)
    assert not G.is_small({**small, "se": 0.02}, 0.02)
    assert G.is_small({k: v for k, v in {**small, "se": 0.02}.items() if k != "aa_mean"}, 0.02)  # no control
    assert not G.is_small({**small, "raw_mean": 0.019}, 0.02)  # bound above the margin


def test_no_control_raw_is_corrected(tree) -> None:
    make_campaign("nc", trials=2)
    t = G.gate_table("nc")
    assert (t["raw_mean"] == t["mean"]).all() and (t["raw_z"] == t["z"]).all()
    assert G.evaluate("nc").code == 1  # pf.newton_raphson +6%


def _confirm(tmp_path: Path, name: str = "orig", **kw) -> dict:
    make_campaign(name, trials=1, control=True)
    assert G.gate([name]) == 1
    f, n = G.write_confirm_plan(name, tmp_path)
    assert f == tmp_path / f"{name}-confirm.toml" and f.read_bytes().count(b"\r") == 0
    raw = P.load_plan(str(f)).raw
    assert n == len(raw["plan"]["case_ids"]) > 0
    return raw


def test_confirm_plan(tree, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    raw = _confirm(tmp_path)
    gate_data = json.loads((paths.RESULTS / "orig" / "gate.json").read_text(encoding="utf-8"))
    p = P.plan_from_raw(raw)
    assert (p.name, p.passes, p.adaptive, p.confirm_of) == ("orig-confirm", 5, False, "orig")
    assert p.case_ids == gate_data["case_ids"]
    assert [r["case_ids"] for r in p.confirm_rows or []] == [r["case_ids"] for r in gate_data["rows"]]
    # the original's frozen plan otherwise: the same case specs and measurement settings
    orig = P.plan_from_raw(G.load("orig").meta["plan"])
    assert all(getattr(p, k) == getattr(orig, k) for k in G.MEASURE_KEYS) and p.dims == orig.dims
    assert P.expand(p) == [c for c in P.expand(orig) if c["id"] in set(p.case_ids or [])]
    # a .toml path and other passes; CLI
    f, _ = G.write_confirm_plan("orig", tmp_path / "x" / "c.toml", passes=7)
    assert P.load_plan(str(f)).passes == 7
    cli.main(["confirm-plan", "orig", "--out", str(tmp_path / "y")])
    assert "orig-confirm.toml: " in capsys.readouterr().out
    # errors: no gate.json yet, no hints, a confirm campaign itself
    make_campaign("fresh", trials=1)
    with pytest.raises(SystemExit) as e:
        cli.main(["confirm-plan", "fresh", "--out", str(tmp_path)])
    assert e.value.code == 2 and "run `pgmbench gate fresh` first" in capsys.readouterr().out
    with pytest.raises(ValueError, match="no regression hints"):
        G.confirm_raw(raw, {"campaign": "x", "rows": []})
    with pytest.raises(ValueError, match="is a confirm campaign itself"):
        G.confirm_raw(raw, {"campaign": "x", "confirm_of": "orig", "rows": [{}]})


def test_confirm_gate(tree, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    raw = _confirm(tmp_path)
    capsys.readouterr()
    # the regression is real: it persists on the confirm trials (pooled with the original's: same builds, plan)
    make_campaign("orig-confirm", raw=raw, trials=3, control=True, errors=False)
    assert G.gate(["orig-confirm"]) == 1
    out = capsys.readouterr().out
    assert "Confirm gate: the hint rows of orig" in out and "PERSISTS" in out and "pooled" in out
    data = json.loads((paths.RESULTS / "orig-confirm" / "gate.json").read_text(encoding="utf-8"))
    assert data["confirm_of"] == "orig" and data["pooled_with_original"] and data["basis"] == "confirm"
    nr = [r for r in data["checked"] if r["subset"] == "method=newton_raphson"]
    assert nr and all(r["status"] == "persists" for r in nr)
    assert set(data["case_ids"]) >= {c for r in nr for c in r["case_ids"]}
    r = nr[0]
    assert r["confirm"]["n"] == r["original"]["n"] and r["confirm"]["raw_ub90"] > r["confirm"]["raw_mean"] > 0.05
    assert r["pooled"]["mean"] == pytest.approx(r["confirm"]["mean"], abs=0.005)
    assert "ub90" in out
    # gone with more data: no effect in the confirm trials (bounds below the 2% margin). Pooled with the one
    # original trial (+6% on pf.newton_raphson) the mean is ~1.5%: small enough at 2%, not at a 1% margin
    make_campaign("gone", raw=raw, trials=3, control=True, errors=False, effect=lambda c: (0.0, 0.002))
    assert G.gate(["gone"]) == 0
    out = capsys.readouterr().out
    assert "0 hint(s) persist, 0 unresolved (too few cases)" in out and "disappeared with more data" in out
    assert G.evaluate("gone", margin=0.01).code == 0
    assert G.evaluate("gone", pooled=True, margin=0.01).code == 1
    assert "pooled data decides" in G.evaluate("gone", pooled=True).text
    # too few usable cases: unresolved, the chain must stop
    res = G.evaluate("gone", min_cases=1000)
    assert res.code == 1 and "(too few cases)" in res.text and res.data["rows"][0]["status"] == "too few cases"
    # not poolable: other measurement settings, other builds, missing original -> confirm trials only
    other = {**raw, "plan": {**raw["plan"], "reps": 5}}
    make_campaign("other", raw=other, trials=3, control=True, errors=False)
    res = G.evaluate("other", pooled=True)
    assert "not pooled with orig: measurement settings differ (reps)" in res.text
    assert res.data["basis"] == "confirm" and not res.data["pooled_with_original"] and res.code == 1
    meta = G.load("orig-confirm").meta
    assert G.poolable(meta, {**meta, "build_key": {}}) == "the builds differ"
    assert G.poolable(meta, {**meta, "harness": {}}) == "the worker / generator code differs"
    lost = {**raw, "plan": {**raw["plan"], "confirm_of": "nowhere"}}
    make_campaign("lost", raw=lost, trials=3, control=True, errors=False)
    assert "original campaign nowhere not found: confirm trials only" in G.evaluate("lost").text


def test_gate_command_pooled(tree, tmp_path: Path) -> None:
    raw = _confirm(tmp_path)
    make_campaign("gone", raw=raw, trials=3, control=True, errors=False, effect=lambda c: (0.0, 0.002))
    with pytest.raises(SystemExit) as e:
        cli.main(["gate", "gone"])
    assert e.value.code == 0
    with pytest.raises(SystemExit) as e:
        cli.main(["gate", "gone", "--pooled", "--margin", "0.01"])
    assert e.value.code == 1


ENV_OFFSETS = {"main-c1": 0.02, "main-c3": -0.02, "branch-c1": 0.01, "branch-c2": -0.01}


def test_copy_rotation_widens_row_se(tree, capsys: pytest.CaptureFixture[str]) -> None:
    """copies > 1: every row's SE^2 gains the common copy-offset variance (raw and corrected; A/A: 0, control and
    main share their copies); without rotation nothing is added."""
    make_campaign("rot", trials=3, control=True, plan_kw={"copies": 3}, env_offsets=ENV_OFFSETS)
    camp = load_campaign("rot")
    extra = G.copy_vars([camp])  # per case SD of the common offset, per cost tier
    assert (extra["aa"] == 0.0).all()
    assert (extra["raw"] ** 2).median() == pytest.approx((0.02**2 + 0.01**2) / 3, rel=0.5)
    assert (extra["d"] ** 2).median() == pytest.approx((extra["raw"] ** 2).median(), rel=0.3)
    t = G.gate_table("rot")
    t0 = G.rows_table(G.case_values([camp]))
    m = t.merge(t0, on=["sym", "group", "dim", "value"], suffixes=("", "_0"))
    assert len(m) == len(t)
    for key, col in (("raw", "raw_se"), ("d", "se")):
        add = [G._common_var(extra[key], ids) for ids in m["case_ids"]]
        assert (m[col] ** 2).tolist() == pytest.approx((m[f"{col}_0"] ** 2 + add).tolist())
    assert m["aa_se"].tolist() == pytest.approx(m["aa_se_0"].tolist())
    G.gate(["rot"])
    assert "copy rotation: each SE includes" in capsys.readouterr().out
    data = json.loads((paths.RESULTS / "rot" / "gate.json").read_text(encoding="utf-8"))
    assert data["copy_se"]["raw"] == pytest.approx(extra["raw"].max())
    make_campaign("rot2", trials=3, plan_kw={"copies": 3}, env_offsets=ENV_OFFSETS)  # no control: corrected = raw
    e2 = G.copy_vars([load_campaign("rot2")])
    assert e2["d"].equals(e2["raw"]) and (e2["raw"] > 0).all() and (e2["aa"] == 0.0).all()
    make_campaign("plain", trials=3, control=True)
    assert all(v.empty for v in G.copy_vars([load_campaign("plain")]).values())
    assert G._copy_note({k: pd.Series(dtype=float) for k in ("raw", "aa", "d")}) == []
    # a different number of copies measures differently: not pooled
    assert G.poolable(camp.meta, camp.meta) is None
    other = {**camp.meta, "plan": {**camp.meta["plan"], "plan": {**camp.meta["plan"]["plan"], "copies": 2}}}
    assert "copies" in (G.poolable(camp.meta, other) or "")


def _accept(tmp_path: Path, *entries: str) -> Path:
    f = tmp_path / "accept.toml"
    f.write_text(G.ACCEPT_HELP + "".join(f"\n[[accept]]\n{e}\n" for e in entries), encoding="utf-8")
    return f


def test_accepted_rows(tree, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    make_campaign("c", trials=1, control=True)
    row = 'row = "sym  pf method=newton_raphson"\nreason = "layout, see notes"'  # whitespace is normalised
    assert G.load_acceptances(tmp_path / "none.toml") == []
    # the only hint rows are the 6% newton_raphson ones: accept the sym one, the asym one stays a hint
    hints = G.evaluate("c").data["rows"]
    assert {r["subset"] for r in hints} == {"method=newton_raphson"} and {r["sym"] for r in hints} == {"sym", "asym"}
    acc = G.load_acceptances(_accept(tmp_path, f'campaign = "c*"\n{row}\nmax_change = 0.1'))
    res = G.evaluate("c", acceptances=acc)
    assert [r["sym"] for r in res.data["rows"]] == ["asym"] and res.code == 1
    assert [(r["subset"], r["reason"]) for r in res.data["accepted"]] == [
        ("method=newton_raphson", "layout, see notes")
    ]
    assert "accepted regression hint" in res.text and "accepted: sym pf method=newton_raphson (<= 10%)" in res.text
    # both rows accepted (CLI --accept): exit 0, nothing to confirm
    both = 'campaign = "c"\nrow = "asym pf method=newton_raphson"\nreason = "same"\nmax_change = 0.1'
    f = _accept(tmp_path, f'campaign = "c*"\n{row}\nmax_change = 0.1', both)
    with pytest.raises(SystemExit) as e:
        cli.main(["gate", "c", "--accept", str(f)])
    assert e.value.code == 0
    assert json.loads((paths.RESULTS / "c" / "gate.json").read_text(encoding="utf-8"))["case_ids"] == []
    # a row that got worse than max_change (default 3%), another campaign or another row: still a hint
    for entry in (f'campaign = "c"\n{row}', f'campaign = "d*"\n{row}\nmax_change = 0.1'):
        assert len(G.evaluate("c", acceptances=G.load_acceptances(_accept(tmp_path, entry))).data["rows"]) == 2
    # the default file under results/gate-ok; a broken entry is an error (exit 2)
    (paths.RESULTS / "gate-ok").mkdir(exist_ok=True)
    G.accept_file().write_text('[[accept]]\ncampaign = "c"\n', encoding="utf-8")
    capsys.readouterr()
    assert G.gate(["c"]) == 2 and "lacks row, reason" in capsys.readouterr().out
    G.accept_file().write_text("[[accept]\n", encoding="utf-8")
    assert G.gate(["c"]) == 2


def test_accepted_rows_confirm(tree, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    raw = _confirm(tmp_path)
    make_campaign("orig-confirm", raw=raw, trials=3, control=True, errors=False)
    rows = G.evaluate("orig-confirm").data["rows"]
    entries = [
        f'campaign = "orig"\nrow = "{r["sym"]} {r["group"]} {r["subset"]}"\nreason = "known"\nmax_change = 0.1'
        for r in rows
    ]
    capsys.readouterr()
    assert G.gate(["orig-confirm"], accept=_accept(tmp_path, *entries)) == 0
    out = capsys.readouterr().out
    assert "accepted (persists)" in out and f"{len(rows)} persisting row(s) accepted" in out
    data = json.loads((paths.RESULTS / "orig-confirm" / "gate.json").read_text(encoding="utf-8"))
    assert data["rows"] == [] and len(data["accepted"]) == len(rows)
    # matched by the original's name, not the confirm campaign's
    other = [e.replace('"orig"', '"orig-confirm"') for e in entries]
    assert G.gate(["orig-confirm"], accept=_accept(tmp_path, *other)) == 1
