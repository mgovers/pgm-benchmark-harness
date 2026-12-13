# SPDX-FileCopyrightText: Martijn Govers <martygovers@hotmail.com>
#
# SPDX-License-Identifier: MPL-2.0

from __future__ import annotations

from pathlib import Path

import pytest
from synth import SMALL_DIMS, write_build_info, write_plan

from pgmbench import plan as P


def test_shipped_configs_load_and_expand() -> None:
    for name in ("tiny", "smoke", "probe", "overnight", "full"):
        p = P.load_plan(name)
        cases = P.expand(p)
        assert cases, name
        ids = [c["id"] for c in cases]
        assert len(ids) == len(set(ids))
        assert all(c["cost"] <= p.cost_budget for c in cases)


def test_load_plan_missing() -> None:
    with pytest.raises(FileNotFoundError, match="not found"):
        P.load_plan("does-not-exist")


def test_load_plan_from_path_and_defaults(tmp_path: Path) -> None:
    f = write_plan(tmp_path, "mine", {"passes": 2})
    p = P.load_plan(str(f))
    assert p.name == "mine"
    assert p.passes == 2 and p.reps == 3 and p.baseline == "main" and p.candidate == "branch"
    assert p.slots == ("main", "branch")
    assert p.slot_envs == {"main": "main", "branch": "branch"}
    assert not p.unlimited
    assert p.dims == SMALL_DIMS
    # name falls back to the file stem
    f2 = tmp_path / "stem.toml"
    f2.write_text('[plan]\nreps = 3\n[dims]\nn_nodes = [10]\nbatch = ["init"]\n', encoding="utf-8")
    assert P.load_plan(str(f2)).name == "stem"


def test_plan_from_raw_roundtrip(tmp_path: Path) -> None:
    p = P.load_plan(str(write_plan(tmp_path, "rt", {"passes": 0, "seed": 7})))
    q = P.plan_from_raw(p.raw)
    assert (q.name, q.passes, q.seed, q.dims) == ("rt", 0, 7, p.dims)
    assert q.unlimited
    assert P.expand(q) == P.expand(p)
    assert P.plan_from_raw({"dims": SMALL_DIMS}).name == "plan"


@pytest.mark.parametrize(
    ("plan_kw", "msg"),
    [
        ({"aa": 1}, "aa must be true or false"),
        ({"baseline": "bad name"}, "invalid variant name"),
        ({"candidate": "x-aa"}, "reserved"),
        ({"candidate": "main"}, "same variant"),
        ({"control": True, "aa": True, "order": "random"}, "exclude each other"),
        ({"control_env": "../x"}, "invalid variant name"),
        ({"order": "zigzag"}, "order must be one of"),
        ({"control": True}, "needs order"),
        ({"adaptive": True, "passes": 0}, "finite number of base passes"),
        ({"adaptive": True, "passes": 3, "max_trials": 2}, "max_trials must be"),
        ({"adaptive": True, "passes": 3, "target_ci": 1.5}, "max_trials must be"),
        ({"reps": 2}, "reps must be >= 3"),
        ({"core_reps": 1}, "core_reps must be 0 or >= 3"),
        ({"reps": 4}, "must be odd"),
        ({"core_reps": 4}, "must be odd"),
    ],
)
def test_plan_validation(tmp_path: Path, plan_kw: dict, msg: str) -> None:
    with pytest.raises(ValueError, match=msg):
        P.load_plan(str(write_plan(tmp_path, "bad", plan_kw)))


def test_even_reps_allowed_with_random_order(tmp_path: Path) -> None:
    p = P.load_plan(str(write_plan(tmp_path, "ok", {"reps": 4, "core_reps": 4, "order": "random"})))
    assert p.reps == 4


def test_slot_envs_aa_and_control(tmp_path: Path) -> None:
    aa = P.load_plan(str(write_plan(tmp_path, "aa", {"aa": True, "candidate": "main"})))
    assert aa.slot_envs == {"main": "main", "branch": "main-aa"}
    ctl = P.load_plan(str(write_plan(tmp_path, "ctl", {"control": True, "order": "random", "control_env": "other"})))
    assert ctl.slots == ("main", "branch", "control")
    assert ctl.slot_envs["control"] == "other"
    cp = P.load_plan(
        str(
            write_plan(
                tmp_path, "cp", {"control": True, "order": "random", "baseline": "main-gcc", "control_env": "copy"}
            )
        )
    )
    assert cp.slot_envs["control"] == "main-gcc-aa"


def test_default_control_env(tree) -> None:
    assert P.default_control_env("main") == "main-aa"  # not built: assumed Windows
    write_build_info("main", platform="windows")
    assert P.default_control_env("main") == "main-aa"
    write_build_info("main-gcc", platform="wsl")
    assert P.default_control_env("main-gcc") == "main-gcc"


def test_expand_rules(tmp_path: Path) -> None:
    dims = {
        "calc": ["pf", "se", "sc"],
        "symmetric": [True, False],
        "topology": ["radial"],
        "n_nodes": [10],
        "batch": ["init", "single", 5],
        "load_scale": [1.0, 2.0],
    }
    p = P.load_plan(str(write_plan(tmp_path, "x", dims=dims, methods={"pf": ["linear"]})))
    cases = P.expand(p)
    init = [c for c in cases if c["batch"] == "init"]
    # init: method "-", only load_scale 1, no asym pf duplicate
    assert {c["method"] for c in init} == {"-"}
    assert all(c["load_scale"] == 1.0 for c in init)
    assert not any(c["calc"] == "pf" and not c["symmetric"] for c in init)
    assert len(init) == 5  # pf sym, se sym/asym, sc sym/asym
    # [methods] restricts pf; se/sc fall back to all methods
    assert {c["method"] for c in cases if c["calc"] == "pf" and c["batch"] != "init"} == {"linear"}
    assert {c["method"] for c in cases if c["calc"] == "se" and c["batch"] != "init"} == set(P.ALL_METHODS["se"])
    # sorted by (cost, id), iterative flag, ids encode load_scale
    assert [c["cost"] for c in cases] == sorted(c["cost"] for c in cases)
    nr = next(c for c in cases if c["method"] == "newton_raphson")
    assert nr["iterative"] is True
    assert any(c["id"].endswith(".ls2") for c in cases)
    assert all(c["output"] == ["node"] and c["seed"] == p.seed for c in cases)


def test_cost_budget_drops_expensive_cases(tmp_path: Path) -> None:
    dims = {**SMALL_DIMS, "n_nodes": [10, 100000], "batch": [1000]}
    cheap = P.expand(P.load_plan(str(write_plan(tmp_path, "b", {"cost_budget": 1e5}, dims))))
    assert {c["n_nodes"] for c in cheap} == {10}


def test_est_cost_monotone() -> None:
    base = {"calc": "pf", "method": "newton_raphson", "symmetric": True, "topology": "radial", "n_nodes": 100}
    init = P.est_cost(base | {"batch": "init"})
    single = P.est_cost(base | {"batch": "single"})
    batch = P.est_cost(base | {"batch": 100})
    assert init < single < batch
    assert P.est_cost(base | {"batch": "single", "symmetric": False}) > single
    assert (
        P.est_cost(base | {"batch": "single", "topology": "heavy"})
        > P.est_cost(base | {"batch": "single", "topology": "light"})
        > single
    )
    assert P.est_cost(base | {"batch": "single", "load_scale": 4.0}) > single
    assert P.est_cost(base | {"batch": "single", "method": "unknown"}) > 0
    assert P.mesh_factor("radial", 10) == 1.0 and P.mesh_factor("light", 10) == 1.3
    assert P.mesh_factor("heavy", 10000) > P.mesh_factor("heavy", 100) > 1


def test_case_id() -> None:
    c = {
        "calc": "se",
        "method": "nr",
        "symmetric": False,
        "topology": "heavy",
        "n_nodes": 5,
        "batch": 3,
        "threading": -1,
    }
    assert P.case_id(c) == "se.nr.asym.heavy.n5.b3.t-1"
    assert P.case_id(c | {"load_scale": 2.5}) == "se.nr.asym.heavy.n5.b3.t-1.ls2.5"


def test_pass_order_deterministic(tmp_path: Path) -> None:
    p = P.load_plan(str(write_plan(tmp_path, "o", {"seed": 3}, {**SMALL_DIMS, "n_nodes": [10, 20, 30, 40, 50]})))
    cases = P.expand(p)
    first = P.pass_order(p, list(reversed(cases)), 0)
    assert [c["id"] for c in first] == [c["id"] for c in cases]  # cheapest first
    second = P.pass_order(p, cases, 1)
    assert [c["id"] for c in second] == [c["id"] for c in P.pass_order(p, list(reversed(cases)), 1)]
    assert {c["id"] for c in second} == {c["id"] for c in cases}
    assert [c["id"] for c in second] != [c["id"] for c in first]
    assert [c["id"] for c in P.pass_order(p, cases, 2)] != [c["id"] for c in second]


def test_dominates() -> None:
    small = {"calc": "pf", "method": "m", "symmetric": True, "topology": "radial", "threading": -1, "n_nodes": 10}
    assert P.dominates(small | {"batch": 10, "n_nodes": 100}, small | {"batch": "single"})
    assert P.dominates(small | {"batch": "single"}, small | {"batch": "init"})
    assert not P.dominates(small | {"batch": "init"}, small | {"batch": "single"})
    assert not P.dominates(small | {"batch": 10, "n_nodes": 5}, small | {"batch": 1})
    assert not P.dominates(small | {"batch": 10, "calc": "se"}, small | {"batch": 1})
    assert not P.dominates(small | {"batch": 10, "load_scale": 1.0}, small | {"batch": 1, "load_scale": 2.0})
    assert P.dominates(small | {"batch": 10, "load_scale": 2.0}, small | {"batch": 1})


def test_estimate_hours_and_describe(capsys: pytest.CaptureFixture[str]) -> None:
    p = P.load_plan("tiny")
    cases = P.expand(p)
    per_pass, validation = P.estimate_hours(p, cases)
    assert per_pass > 0 and validation > 0
    P.describe_plan("tiny")
    out = capsys.readouterr().out
    assert f"{len(cases)} cases after cost budget" in out
    assert "estimated" in out and "pf.newton_raphson.sym" in out
