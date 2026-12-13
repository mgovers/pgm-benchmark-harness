# SPDX-FileCopyrightText: Martijn Govers <martygovers@hotmail.com>
#
# SPDX-License-Identifier: MPL-2.0

from __future__ import annotations

import tomllib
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
        ({"cost_min": 1e5, "cost_budget": 1e5}, "cost_min must be below cost_budget"),
        ({"sentinels": -1}, "sentinels must be an integer"),
        ({"sentinels": 1.5}, "sentinels must be an integer"),
        ({"cost_budget": 1e5, "sentinel_max_cost": 1e4}, "sentinel_max_cost must be >= cost_budget"),
        ({"case_ids": []}, "case_ids must be a non-empty list"),
        ({"case_ids": "pf.x"}, "case_ids must be a non-empty list"),
        ({"case_ids": [1]}, "case_ids must be a non-empty list"),
        ({"confirm_rows": ["x"]}, "needs confirm_of"),
        ({"confirm_of": "c", "confirm_rows": "x"}, "confirm_rows must be a list"),
        ({"copies": 0}, "copies must be an integer >= 1"),
        ({"copies": 1.5}, "copies must be an integer >= 1"),
        ({"copies": True}, "copies must be an integer >= 1"),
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


def test_extends_merges_tables(tmp_path: Path) -> None:
    write_plan(tmp_path, "base", {"passes": 3, "reps": 5, "seed": 9}, {**SMALL_DIMS, "symmetric": [True, False]})
    write_plan(tmp_path, "nomethods", {"extends": "base", "reps": 7, "name": None}, methods={"pf": ["linear"]})
    f = tmp_path / "child.toml"
    f.write_text('[plan]\nextends = "base"\nreps = 7\n[dims]\nsymmetric = [false]\n', encoding="utf-8")
    p = P.load_plan(str(f))
    assert (p.name, p.reps, p.passes, p.seed) == ("child", 7, 3, 9)  # own name, own keys, the base's others
    assert p.dims == {**SMALL_DIMS, "symmetric": [False]}  # shallow per table
    assert p.raw["plan"]["extends"] == "base" and "methods" not in p.raw
    q = P.plan_from_raw(p.raw)  # the merged snapshot is self-contained
    assert (q.name, q.reps, q.passes, q.dims) == (p.name, p.reps, p.passes, p.dims)
    assert P.expand(q) == P.expand(p)
    m = P.load_plan(str(tmp_path / "nomethods.toml"))
    assert m.methods == {"pf": ["linear"]} and m.name == "nomethods" and m.reps == 7


def test_extends_errors(tmp_path: Path) -> None:
    f = tmp_path / "orphan.toml"
    f.write_text('[plan]\nextends = "nope"\n', encoding="utf-8")
    with pytest.raises(FileNotFoundError, match="nope"):
        P.load_plan(str(f))
    f.write_text('[plan]\nextends = "orphan"\n', encoding="utf-8")
    with pytest.raises(ValueError, match="extends itself"):
        P.load_plan(str(f))


def test_cost_tiers_disjoint(tmp_path: Path) -> None:
    dims = {**SMALL_DIMS, "n_nodes": [10, 100, 1000, 10000], "batch": ["init", "single", 10, 100]}
    tiers = [(0, 2e3), (2e3, 2e4), (2e4, 1e12)]
    parts = [
        P.expand(P.load_plan(str(write_plan(tmp_path, f"t{i}", {"cost_min": lo, "cost_budget": hi}, dims))))
        for i, (lo, hi) in enumerate(tiers)
    ]
    assert all(parts)
    for (lo, hi), cases in zip(tiers, parts):
        assert all(lo < c["cost"] <= hi for c in cases)
    ids = [c["id"] for cases in parts for c in cases]
    everything = P.expand(P.load_plan(str(write_plan(tmp_path, "all", {"cost_budget": 1e12}, dims))))
    assert sorted(ids) == sorted(c["id"] for c in everything)  # disjoint and complete


def test_sentinels(tmp_path: Path) -> None:
    dims = {
        "calc": ["pf", "se"],
        "symmetric": [True, False],
        "topology": ["radial", "heavy"],
        "n_nodes": [10, 100, 1000, 10000],
        "batch": ["single", 1, 10, 100, 1000],
    }
    kw = {"cost_budget": 5e3, "sentinels": 2, "sentinel_max_cost": 5e5}
    p = P.load_plan(str(write_plan(tmp_path, "s", kw, dims, methods={"pf": ["linear", "newton_raphson"]})))
    cases = P.expand(p)
    sent = [c for c in cases if c.get("sentinel")]
    assert sent and all(5e3 < c["cost"] <= 5e5 for c in sent)
    assert all(c["cost"] <= 5e3 and "sentinel" not in c for c in cases if not c.get("sentinel"))
    groups: dict = {}
    for c in sent:
        groups.setdefault((c["calc"], c["method"], c["symmetric"]), []).append(c)
    assert len(groups) == 8 and all(len(g) == 2 for g in groups.values())  # pf: 2 methods, se: all 2; x sym
    assert all(g[0]["id"] != g[1]["id"] for g in groups.values())  # one from each half of the cost range
    assert P.expand(p) == cases  # deterministic
    other = P.expand(P.plan_from_raw({**p.raw, "plan": {**p.raw["plan"], "seed": 1}}))
    assert {c["id"] for c in other if c.get("sentinel")} != {c["id"] for c in sent}  # seeded
    # case ids and stored dims do not change: a sentinel is the same case as in a plan that includes it
    big = {c["id"]: c for c in P.expand(P.plan_from_raw({**p.raw, "plan": {**p.raw["plan"], "cost_budget": 5e5}}))}
    assert all({k: v for k, v in c.items() if k != "sentinel"} == big[c["id"]] for c in sent)
    # fewer candidates than sentinels: all of them; sentinel_max_cost defaults to the budget (none)
    one = P.expand(P.plan_from_raw({**p.raw, "plan": {**p.raw["plan"], "sentinels": 50}}))
    assert sum(1 for c in one if c.get("sentinel")) == sum(1 for c in big.values() if c["cost"] > 5e3)
    none = P.expand(P.plan_from_raw({**p.raw, "plan": {**p.raw["plan"], "sentinel_max_cost": None}}))
    assert not any(c.get("sentinel") for c in none)


def test_stage_configs_split_full() -> None:
    full = P.expand(P.load_plan("full"))
    stages = {n: P.load_plan(n) for n in ("sym-1", "sym-2", "sym-3", "asym")}
    assert all(p.raw["plan"]["extends"] == "full" and p.name == n for n, p in stages.items())
    assert stages["sym-3"].reps == 3 and stages["sym-1"].reps == 10
    tiers = {n: [c for c in P.expand(p) if not c.get("sentinel")] for n, p in stages.items()}
    ids = sorted(c["id"] for cases in tiers.values() for c in cases)
    assert ids == sorted(c["id"] for c in full)  # disjoint, together the full plan
    assert all(c["symmetric"] for n in ("sym-1", "sym-2", "sym-3") for c in tiers[n])
    sent = [c for c in P.expand(stages["sym-1"]) if c.get("sentinel")]
    assert len(sent) == 2 * len({(c["calc"], c["method"]) for c in tiers["sym-1"]})
    assert {c["id"] for c in sent} <= {c["id"] for c in full}


def test_describe_tiers_and_sentinels(capsys: pytest.CaptureFixture[str]) -> None:
    P.describe_plan("sym-1")
    out = capsys.readouterr().out
    assert "sentinels up to 3e+06)" in out and "pf.linear.sym" in out and "+ 2 sentinels" in out
    P.describe_plan("sym-2")
    assert "cost tier (20000, 300000]" in capsys.readouterr().out


def test_case_ids_filter_last(tmp_path: Path) -> None:
    dims = {**SMALL_DIMS, "n_nodes": [10, 100, 1000, 10000]}
    kw = {"cost_budget": 2e3, "sentinels": 1, "sentinel_max_cost": 1e5}
    full = P.expand(P.load_plan(str(write_plan(tmp_path, "all", kw, dims))))
    sentinel = next(c["id"] for c in full if c.get("sentinel"))
    pick = [full[0]["id"], sentinel]
    p = P.load_plan(str(write_plan(tmp_path, "few", {**kw, "case_ids": pick}, dims)))
    assert p.case_ids == pick
    cases = P.expand(p)
    assert cases == [c for c in full if c["id"] in pick]  # the same case dicts, sentinel flag included
    assert P.expand(P.plan_from_raw(p.raw)) == cases  # frozen in the snapshot like every other key
    bad = P.plan_from_raw({**p.raw, "plan": {**p.raw["plan"], "case_ids": [*pick, *(f"nope{i}" for i in range(6))]}})
    with pytest.raises(ValueError, match=r"case_ids not in the plan's cases: nope0, .* \.\.\."):
        P.expand(bad)
    with pytest.raises(ValueError, match="nope0$"):
        P.expand(P.plan_from_raw({**p.raw, "plan": {**p.raw["plan"], "case_ids": ["nope0"]}}))
    # default: no filter (every existing plan expands as before)
    assert P.Plan(name="x").case_ids is None


def test_extends_falls_back_to_configs(tmp_path: Path) -> None:
    f = tmp_path / "gen" / "child.toml"
    f.parent.mkdir()
    f.write_text('[plan]\nextends = "sym-1"\npasses = 5\n', encoding="utf-8")
    p = P.load_plan(str(f))
    assert (p.name, p.reps, p.passes, p.cost_budget) == ("child", 10, 5, 2e4)  # sym-1 extends full in configs/
    assert p.dims == P.load_plan("sym-1").dims


def test_plan_toml_roundtrip() -> None:
    import tomllib

    raw: dict = {
        "plan": {
            "name": "x",
            "reps": 3,
            "cooldown_s": 0.05,
            "control": True,
            "stop_at": None,
            "case_ids": [f"c{i}" for i in range(12)],
            "confirm_rows": [{"group": "pf", "mean": 0.01, "se": float("inf"), "case_ids": ["c1", "c2"]}],
        },
        "dims": {"batch": ["init", "single", 10], "load_scale": [1.0, 20.0]},
        "methods": {"pf": ["linear"]},
    }
    text = P.plan_toml(raw)
    assert "[[plan.confirm_rows]]" in text and "stop_at" not in text
    back = tomllib.loads(text)
    assert back == {**raw, "plan": {k: v for k, v in raw["plan"].items() if v is not None}}
    with pytest.raises(TypeError, match="cannot write dict"):
        P.plan_toml({"plan": {"x": {"nested": 1}}})


def test_describe_case_ids(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    cid = P.expand(P.load_plan(str(write_plan(tmp_path, "all", {}))))[0]["id"]
    P.describe_plan(str(write_plan(tmp_path, "one", {"case_ids": [cid]})))
    assert "1 cases after cost budget 5e+06 us/rep, case_ids filter" in capsys.readouterr().out


# ------------------------------------------------------------------ copy rotation
def test_copies_default_keeps_slots_and_workers(tmp_path: Path) -> None:
    """copies = 1 (also: a snapshot from before the key existed) is exactly the old design: one env and one worker
    per slot, worker id = slot, every trial on copy 0."""
    raw = {"plan": {"name": "old", "control": True, "order": "random"}, "dims": SMALL_DIMS}
    p = P.plan_from_raw(raw)
    assert p.copies == 1 and "copies" not in p.raw["plan"]
    assert p.worker_envs == p.slot_envs == {"main": "main", "branch": "branch", "control": "main-aa"}
    assert p.slot_pools == {"main": ["main"], "branch": ["branch"], "control": ["main-aa"]}
    assert p.trial_workers("c", 4) == {"main": "main", "branch": "branch", "control": "control"}
    assert p.copy_schedule("c", 4) == {"main": 0, "branch": 0, "control": 0}


def test_copies_pools(tmp_path: Path) -> None:
    kw = {"control": True, "order": "random", "copies": 3, "baseline": "main-gcc", "candidate": "branch-gcc"}
    p = P.load_plan(str(write_plan(tmp_path, "r", kw)))
    assert p.raw["plan"]["copies"] == 3  # frozen in the snapshot
    assert P.plan_from_raw(p.raw).copies == 3
    # builds describe the variants; the control shares the baseline's copies
    assert p.slot_envs == {"main": "main-gcc", "branch": "branch-gcc", "control": "main-gcc"}
    assert p.slot_pools["main"] == p.slot_pools["control"] == ["main-gcc-c1", "main-gcc-c2", "main-gcc-c3"]
    assert p.slot_pools["branch"] == ["branch-gcc-c1", "branch-gcc-c2", "branch-gcc-c3"]
    assert list(p.worker_envs) == ["main-gcc-c1", "main-gcc-c2", "main-gcc-c3", *p.slot_pools["branch"]]
    assert all(k == v for k, v in p.worker_envs.items())
    own = P.load_plan(str(write_plan(tmp_path, "o", {**kw, "control_env": "main-clang-b"})))
    assert own.slot_pools["control"] == ["main-clang-b-c1", "main-clang-b-c2", "main-clang-b-c3"]
    aa = P.load_plan(str(write_plan(tmp_path, "aa", {"aa": True, "candidate": "main", "copies": 2})))
    assert aa.slot_envs == {"main": "main", "branch": "main"} and aa.slot_pools["branch"] == ["main-c1", "main-c2"]


@pytest.mark.parametrize("k", [2, 3, 4])
def test_copy_schedule_balanced_and_distinct(tmp_path: Path, k: int) -> None:
    p = P.load_plan(str(write_plan(tmp_path, "r", {"control": True, "order": "random", "copies": k})))
    shifts = set()
    for i in range(40):
        cid = f"case{i}"
        sched = [p.copy_schedule(cid, t) for t in range(2 * k)]
        assert sched == [p.copy_schedule(cid, t) for t in range(2 * k)]  # deterministic
        for slot in p.slots:  # every block of k consecutive passes visits each copy once
            assert sorted(x[slot] for x in sched[:k]) == list(range(k))
            assert [x[slot] for x in sched[k:]] == [x[slot] for x in sched[:k]]
        assert all(x["main"] != x["control"] for x in sched)  # never on the same copy in a trial
        shifts.add((sched[0]["main"], sched[0]["control"], sched[0]["branch"]))
        w = p.trial_workers(cid, 0)
        assert w == {s: p.slot_pools[s][sched[0][s]] for s in p.slots}
    assert len(shifts) > 1  # shifts differ between cases
    other = P.plan_from_raw({**p.raw, "plan": {**p.raw["plan"], "seed": 99}})
    assert [other.copy_schedule(f"case{i}", 0) for i in range(40)] != [
        p.copy_schedule(f"case{i}", 0) for i in range(40)
    ]


def test_copy_schedule_aa_campaign(tmp_path: Path) -> None:
    p = P.load_plan(str(write_plan(tmp_path, "aa", {"aa": True, "candidate": "main", "copies": 2})))
    assert all(
        p.copy_schedule(f"c{i}", t)["main"] != p.copy_schedule(f"c{i}", t)["branch"]
        for i in range(10)
        for t in range(4)
    )


def test_rotation_stage_configs() -> None:
    for n in ("sym-1", "sym-2", "sym-3", "asym"):
        base, rot = P.load_plan(n), P.load_plan(f"{n}r")
        assert rot.name == f"{n}r" and rot.copies == 3 and base.copies == 1 and rot.raw["plan"]["extends"] == n
        assert [c["id"] for c in P.expand(rot)] == [c["id"] for c in P.expand(base)]  # same cases
        assert P.plan_from_raw(tomllib.loads(P.plan_toml(rot.raw))).copies == 3
