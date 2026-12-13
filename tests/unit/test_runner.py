# SPDX-FileCopyrightText: Martijn Govers <martygovers@hotmail.com>
#
# SPDX-License-Identifier: MPL-2.0

"""Runner scheduling, resume and integrity logic, driven by in-process fake workers (see fakes.py)."""

from __future__ import annotations

import datetime as dt
import json
import os
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from fakes import FakeWorker, Script
from synth import SMALL_DIMS, write_build_info, write_plan

from pgmbench import paths, runner
from pgmbench.plan import Plan, expand, load_plan
from pgmbench.runner import Runner, WorkerDied, WorkerError
from pgmbench.store import Store

_real_sleep = time.sleep


@pytest.fixture
def script(monkeypatch: pytest.MonkeyPatch, tree) -> Script:
    s = Script()
    FakeWorker.script = s
    FakeWorker.instances = []
    monkeypatch.setattr(runner, "Worker", FakeWorker)
    monkeypatch.setattr(runner.sysinfo, "pick_benchmark_cpu", lambda: (2, [0, 1, 3]))
    monkeypatch.setattr(runner.sysinfo, "place_controller", lambda others: None)
    monkeypatch.setattr(runner, "time", SimpleNamespace(time=time.time, sleep=lambda x: _real_sleep(min(x, 0.01))))
    write_build_info("main")
    write_build_info("branch", sha="b" * 40)
    return s


def plan_file(tree, name: str = "p", dims: dict | None = None, **plan_kw: Any) -> str:
    return str(write_plan(tree.root / "configs", name, plan_kw, dims))


def run(r: Runner, campaign: str, plan: str | None, stop_at: str | None = None, **kw: Any) -> dict:
    r.start(campaign, plan, stop_at, **kw)
    assert r.thread is not None
    r.thread.join(timeout=60)
    assert not r.running()
    return r.status()


def db(campaign: str) -> Store:
    return Store(paths.RESULTS / campaign / "results.sqlite", read_only=True)


def trials(campaign: str) -> list[tuple]:
    s = db(campaign)
    try:
        return s.db.execute("SELECT case_id, pass_idx, status, note FROM trials ORDER BY trial_id").fetchall()
    finally:
        s.close()


# ------------------------------------------------------------------ pure helpers
def test_harness_equivalent() -> None:
    cur = {"main.py": "374e88d49eaa66b9", "gridgen.py": "g"}
    assert runner.harness_equivalent(None, cur)
    assert runner.harness_equivalent(dict(cur), cur)
    assert runner.harness_equivalent({"main.py": "f0cecfa8ba12ae8f", "gridgen.py": "g"}, cur)  # accepted older hash
    assert not runner.harness_equivalent({"main.py": "f0cecfa8ba12ae8f", "gridgen.py": "other"}, cur)
    assert not runner.harness_equivalent({"main.py": "0000000000000000", "gridgen.py": "g"}, cur)
    assert not runner.harness_equivalent({"main.py": "374e88d49eaa66b9"}, cur)  # different file set
    # the mapping is one-directional: an old current hash does not accept the newer one
    assert not runner.harness_equivalent(cur, {"main.py": "f0cecfa8ba12ae8f", "gridgen.py": "g"})


def test_harness_fingerprint_matches_worker_files() -> None:
    fp = runner.harness_fingerprint()
    assert set(fp) == set(runner.WORKER_FILES)
    assert all(len(h) == 16 for h in fp.values())


def test_worker_env_strips_python_vars(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PYTHONPATH", "x")
    monkeypatch.setenv("pythonhome", "y")
    monkeypatch.setenv("KEEP_ME", "1")
    env = runner._worker_env()
    assert "KEEP_ME" in env and not any(k.upper().startswith("PYTHON") for k in env)


def _plan(**kw: Any) -> Plan:
    p = Plan(name="x", seed=5, reps=3, core_reps=3, warmup=1, **kw)
    return p


def test_rep_orders_abba() -> None:
    p = _plan()
    rounds = runner._rep_orders(p, "case", 0, p.warmup + p.reps + p.core_reps)
    assert len(rounds) == 7
    first = rounds[0]
    assert rounds[1] == first and rounds[2] == first[::-1] and rounds[3] == first
    assert rounds[4] == first and rounds[5] == first[::-1]
    # the first slot alternates between passes of a case
    assert runner._rep_orders(p, "case", 1, 7)[0] == first[::-1]
    assert runner._rep_orders(p, "case", 2, 7)[0] == first
    # every slot gets the same number of "directly after itself" reps over the timed rounds
    with pytest.raises(ValueError, match="two slots only"):
        runner._rep_orders(_plan(control=True), "case", 0, 3)


def test_rep_orders_random() -> None:
    p = _plan(order="random", control=True)
    rounds = runner._rep_orders(p, "case", 0, 50)
    assert all(sorted(r) == ["branch", "control", "main"] for r in rounds)
    assert all(rounds[i][0] != rounds[i - 1][-1] for i in range(1, len(rounds)))  # no back-to-back repeat
    assert len(set(rounds)) > 1
    assert rounds == runner._rep_orders(p, "case", 0, 50)  # deterministic
    assert rounds != runner._rep_orders(p, "case", 1, 50)
    two = runner._rep_orders(_plan(order="random"), "case", 0, 40)
    assert {tuple(r) for r in two} == {("main", "branch"), ("branch", "main")}


def test_trial_summary() -> None:
    ms: list[dict] = [
        {"variant": "main", "init_wall": 1.0, "calc_wall": 1.0},
        {"variant": "main", "init_wall": 1.0, "calc_wall": 3.0},
        {"variant": "branch", "init_wall": 1.0, "calc_wall": 0.0},
        {"variant": "branch", "init_wall": 1.0, "calc_wall": None, "error": "x"},
        {"variant": "control", "init_wall": None, "calc_wall": None, "error": "y"},
    ]
    s = runner._trial_summary("c", ms)
    assert s == {
        "case": "c",
        "branch_median_s": 1.0,
        "control_median_s": None,
        "main_median_s": 3.0,
        "branch/main": 0.3333,
    }


def test_skip_and_dominance(tmp_path: Path) -> None:
    st = Store(tmp_path / "s.sqlite")
    base = {"calc": "pf", "method": "m", "symmetric": True, "topology": "radial", "threading": -1}
    small = base | {"id": "small", "n_nodes": 10, "batch": "single"}
    big = base | {"id": "big", "n_nodes": 100, "batch": 10}
    other = base | {"id": "other", "n_nodes": 100, "batch": 10, "calc": "se"}
    cases = [small, big, other]
    assert not Runner._skip(st, cases, big)
    st.prune("small", "too_slow: median rep")
    assert not Runner._skip(st, cases, small)  # boundary case: kept
    assert Runner._skip(st, cases, big)  # dominates a too-slow case
    assert st.pruned()["big"] == "dominated by small"
    assert not Runner._skip(st, cases, other)
    st.prune("other", "crash: x")
    assert Runner._skip(st, cases, other)
    st.close()


def test_runner_stop_validation_and_idle_status() -> None:
    r = Runner()
    assert r.status() == {"state": "idle"}
    assert not r.running()
    with pytest.raises(ValueError, match="mode"):
        r.stop("later")
    with pytest.raises(ValueError, match="until_pass"):
        r.start("c", None, None, until_pass=0)


def test_status_reports_trial_duration() -> None:
    r = Runner()
    r._set(state="running", trial_started=time.time() - 5)
    assert r.status()["current_trial_seconds"] >= 5


def test_write_and_clear_active(tree) -> None:
    runner._write_active({"main": "main", "branch": "branch", "control": "main"})
    assert json.loads(runner.ACTIVE_FILE.read_text()) == {"pid": os.getpid(), "envs": ["branch", "main"]}
    runner._clear_active()
    assert not runner.ACTIVE_FILE.exists()
    runner._clear_active()  # missing: fine
    runner.ACTIVE_FILE.mkdir(parents=True)  # unwritable: both are best effort
    runner._write_active({"main": "main"})
    runner._clear_active()
    assert runner.ACTIVE_FILE.is_dir()


# ------------------------------------------------------------------ campaign setup
def test_new_campaign_needs_plan(script: Script) -> None:
    with pytest.raises(ValueError, match="a plan is required"):
        Runner().start("nope", None, None)
    assert not (paths.RESULTS / "nope").exists()


def test_new_campaign_overrides(script: Script, tree) -> None:
    pf = plan_file(tree)
    with pytest.raises(ValueError, match="do not also give a candidate"):
        Runner().start("c", pf, None, aa=True, candidate="branch")
    with pytest.raises(ValueError, match="same variant"):
        Runner().start("c", pf, None, baseline="branch")
    with pytest.raises(FileNotFoundError, match="not built"):
        Runner().start("c", pf, None, candidate="other")
    assert not (paths.RESULTS / "c").exists()  # these checks run before anything is created on disk
    with pytest.raises(ValueError, match="cannot parse stop time"):
        Runner().start("c", pf, "tomorrow-ish")
    # note: stop_at is parsed only after the campaign database was created (plan + frozen cases, no trials)
    assert runner.list_campaigns()[0]["trials_complete"] == 0


def test_full_run_and_store_contents(script: Script, tree) -> None:
    pf = plan_file(tree, passes=2, core_reps=3)
    r = Runner()
    st = run(r, "c1", pf)
    assert st["state"] == "finished" and st["end_reason"] == "plan complete"
    assert st["slots"] == {"main": "main", "branch": "branch"}
    assert st["bench_cpu"] == 2 and st["trials_complete"] == 2 * st["cases"]
    assert st["last_trial"]["branch/main"] == pytest.approx(0.95, rel=0.02)
    s = db("c1")
    try:
        assert s.get_meta("plan")["plan"]["name"] == "p"
        assert s.get_meta("harness") == runner.harness_fingerprint()
        assert set(s.get_meta("builds")) == {"main", "branch"}
        assert s.get_meta("build_key")["branch"]["sha"] == "b" * 40
        n = len(s.load_cases())
        # 3 timed + 3 core reps per slot, validation once per case (both variants)
        assert s.db.execute("SELECT COUNT(*) FROM measurements").fetchone()[0] == 2 * n * 3 * 2
        assert s.db.execute("SELECT COUNT(*) FROM core_measurements").fetchone()[0] == 2 * n * 3 * 2
        assert len(s.validated()) == n
        sess = s.db.execute("SELECT end_reason, bench_cpu FROM sessions").fetchall()
        assert sess == [("plan complete", 2)]
    finally:
        s.close()
    # validation only in the first trial of a case; warmup reps are not stored
    assert sum(1 for c in script.calls if c[1] == "validate") == 2 * n
    assert sum(1 for c in script.calls if c[1] == "rep") == 2 * n * 2 * (1 + 3 + 3)
    assert all(w.closed for w in FakeWorker.instances)
    assert not runner.ACTIVE_FILE.exists()
    # the campaign is listed
    lst = runner.list_campaigns()
    assert [(c["campaign"], c["plan"], c["candidate"], c["aa"]) for c in lst] == [("c1", "p", "branch", False)]
    # nothing left: a resume finishes immediately
    st2 = run(Runner(), "c1", None)
    assert st2["end_reason"] == "plan complete"


def test_list_campaigns_empty(tree) -> None:
    assert runner.list_campaigns() == []
    (paths.RESULTS / "not-a-campaign").mkdir(parents=True)
    assert runner.list_campaigns() == []


def test_until_pass_and_resume(script: Script, tree) -> None:
    pf = plan_file(tree, passes=3)
    st = run(Runner(), "c", pf, until_pass=1)
    assert st["state"] == "finished" and st["end_reason"] == "pass limit reached (1 of 3 passes)"
    assert {t[1] for t in trials("c")} == {0}
    st = run(Runner(), "c", None, until_pass=2)
    assert st["end_reason"].startswith("pass limit reached (2 of 3")
    assert {t[1] for t in trials("c")} == {0, 1}
    st = run(Runner(), "c", None, until_pass=9)  # above the plan's passes: ignored
    assert st["end_reason"] == "plan complete"
    assert {t[1] for t in trials("c")} == {0, 1, 2}


def test_until_pass_unlimited_plan(script: Script, tree) -> None:
    st = run(Runner(), "u", plan_file(tree, passes=0), until_pass=2)
    assert st["end_reason"] == "pass limit reached (2 of unlimited passes)"
    assert st["passes"] == "unlimited"


def test_passes_override(script: Script, tree) -> None:
    st = run(Runner(), "o", plan_file(tree, passes=3), passes=1)
    assert st["end_reason"] == "plan complete"
    assert {t[1] for t in trials("o")} == {0}


def test_resume_integrity_checks(script: Script, tree) -> None:
    run(Runner(), "c", plan_file(tree, passes=1), until_pass=1)
    with pytest.raises(ValueError, match="uses plan 'p', not 'other'"):
        Runner().start("c", "other", None)
    with pytest.raises(ValueError, match="aa cannot change"):
        Runner().start("c", None, None, aa=True)
    with pytest.raises(ValueError, match="pairing cannot change"):
        Runner().start("c", None, None, candidate="main")
    with pytest.raises(ValueError, match="pairing cannot change"):
        Runner().start("c", None, None, baseline="branch")
    # rebuilt wheel
    write_build_info("branch", sha="c" * 40)
    with pytest.raises(ValueError, match="wheels differ"):
        Runner().start("c", None, None)
    st = run(Runner(), "c", None, allow_rebuilt=True)
    assert st["state"] == "finished"
    s = db("c")
    try:
        changes = [k for (k,) in s.db.execute("SELECT key FROM meta") if k.startswith("resumed_with_changes_")]
        assert len(changes) == 1
    finally:
        s.close()


def test_resume_harness_check(script: Script, tree) -> None:
    run(Runner(), "h", plan_file(tree, passes=2), until_pass=1)
    w = Store(paths.RESULTS / "h" / "results.sqlite")
    w.set_meta("harness", {"main.py": "0" * 16, "gridgen.py": "1" * 16})
    w.close()
    with pytest.raises(ValueError, match="worker/generator code differs"):
        Runner().start("h", None, None)
    # an accepted older hash (EQUIVALENT_HARNESS) resumes without complaint
    cur = runner.harness_fingerprint()
    old = {f: "old" + f for f in cur}
    w = Store(paths.RESULTS / "h" / "results.sqlite")
    w.set_meta("harness", old)
    w.close()
    eq = {f: {cur[f]: {old[f]}} for f in cur}
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(runner, "EQUIVALENT_HARNESS", eq)
        assert run(Runner(), "h", None)["end_reason"] == "plan complete"


def test_start_while_running_and_graceful_stop(script: Script, tree) -> None:
    r = Runner()
    started: list[int] = []

    def on_call(w: FakeWorker, msg: dict) -> None:
        if msg["cmd"] == "rep" and not started:
            started.append(1)
            with pytest.raises(RuntimeError, match="already running"):
                r.start("c", None, None)
            r.stop("graceful")

    script.on_call = on_call
    st = run(r, "c", plan_file(tree, passes=2))
    assert st["state"] == "stopped" and st["end_reason"] == "stopped (graceful)"
    assert len(trials("c")) == 1  # the running trial was finished, then the run ended
    assert trials("c")[0][2] == "complete"


def test_immediate_stop_discards_trial(script: Script, tree) -> None:
    r = Runner()
    reps = []

    def on_call(w: FakeWorker, msg: dict) -> None:
        if msg["cmd"] == "rep":
            reps.append(1)
            if len(reps) == 3:
                r.stop("immediate")

    script.on_call = on_call
    st = run(r, "c", plan_file(tree))
    assert st["end_reason"] == "stopped (immediate)"
    assert trials("c") == []
    assert any(w.killed for w in FakeWorker.instances)


def test_worker_death_during_immediate_stop(script: Script, tree) -> None:
    r = Runner()

    def on_call(w: FakeWorker, msg: dict) -> None:
        if msg["cmd"] == "validate":
            r.stop("immediate")
            raise WorkerDied("killed by stop")

    script.on_call = on_call
    st = run(r, "c", plan_file(tree))
    assert st["end_reason"] == "stopped (immediate)"
    assert trials("c") == []


def test_stop_time_in_the_past(script: Script, tree) -> None:
    past = (dt.datetime.now() - dt.timedelta(minutes=1)).isoformat(timespec="seconds")
    st = run(Runner(), "c", plan_file(tree), stop_at=past)
    assert st["state"] == "stopped" and st["end_reason"] == "stop time reached"
    assert trials("c") == []


def test_watchdog_cancels_at_deadline(script: Script, tree) -> None:
    r = Runner()

    def slow(w: FakeWorker, msg: dict) -> None:
        if msg["cmd"] == "rep":
            _real_sleep(0.05)

    script.on_call = slow
    deadline = (dt.datetime.now() + dt.timedelta(seconds=0.5)).isoformat()
    st = run(r, "c", plan_file(tree, passes=0), stop_at=deadline)
    assert st["end_reason"] == "stop time reached"
    assert st["stop_mode"] == "immediate"


def test_plan_stop_at_is_used(script: Script, tree) -> None:
    r = Runner()
    r.start("c", plan_file(tree, stop_at="+10h"), None)
    assert r.status()["stop_at"] is not None
    r.stop("graceful")
    assert r.thread is not None
    r.thread.join(30)


def test_crash_is_recorded_retried_and_pruned(script: Script, tree) -> None:
    pf = plan_file(tree, passes=3)
    cases = sorted(c["id"] for c in expand(load_plan(pf)))
    victim = cases[0]
    script.fail[(victim, "rep")] = [WorkerDied("segfault"), WorkerError("bad"), WorkerDied("again")]
    st = run(Runner(), "c", pf)
    assert st["end_reason"] == "plan complete"
    t = [x for x in trials("c") if x[0] == victim]
    # pass 0: crash (retried next pass), pass 1: second crash -> pruned, pass 2: skipped
    assert [(x[1], x[2]) for x in t] == [(0, "error"), (1, "error")]
    assert t[0][3].startswith("WorkerDied: segfault")
    s = db("c")
    try:
        assert s.pruned()[victim].startswith("crash: WorkerError: ") or s.pruned()[victim].startswith("crash:")
        assert s.crash_counts() == {victim: 2}
    finally:
        s.close()
    assert st["last_error"].startswith(victim)
    assert len(FakeWorker.instances) == 2 * 3  # initial spawn + one respawn per crash


def test_timeout_prunes_case_and_dominating_cases(script: Script, tree) -> None:
    pf = plan_file(tree, passes=2)
    victim = "pf.newton_raphson.sym.radial.n10.bsingle.t-1"
    script.fail[(victim, "rep")] = [TimeoutError("no reply within 60s")]
    run(Runner(), "c", pf)
    s = db("c")
    try:
        pruned = s.pruned()
    finally:
        s.close()
    assert pruned[victim].startswith("timeout: ")
    assert pruned["pf.newton_raphson.sym.radial.n100.b10.t-1"] == f"dominated by {victim}"
    assert "pf.newton_raphson.sym.radial.n10.binit.t-1" not in pruned
    t = trials("c")
    assert not any(x[0] == "pf.newton_raphson.sym.radial.n100.b10.t-1" for x in t)


def test_too_slow_boundary_case(script: Script, tree) -> None:
    script.rep_seconds = 0.5
    pf = plan_file(tree, passes=2, max_rep_seconds=0.1)
    st = run(Runner(), "c", pf)
    s = db("c")
    try:
        pruned = s.pruned()
    finally:
        s.close()
    cheapest = min(expand(load_plan(pf)), key=lambda c: c["cost"])
    assert pruned[cheapest["id"]].startswith("too_slow: median rep 0.")
    # the boundary case keeps being measured, everything it dominates is skipped
    measured = {x[0] for x in trials("c")}
    assert cheapest["id"] in measured
    assert sum(1 for x in trials("c") if x[0] == cheapest["id"]) == 2
    assert st["end_reason"] == "plan complete"


def test_nothing_left_to_run(script: Script, tree) -> None:
    script.fail[("*", "prepare")] = [WorkerDied("x") for _ in range(100)]
    st = run(Runner(), "c", plan_file(tree, passes=0, dims={**SMALL_DIMS, "n_nodes": [10], "batch": ["init"]}))
    assert st["end_reason"] == "nothing left to run"
    assert st["state"] == "finished"


def test_fingerprint_mismatches(script: Script, tree) -> None:
    pf = plan_file(tree, passes=2)
    a, b = "pf.-.sym.radial.n10.binit.t-1", "pf.linear.sym.radial.n10.bsingle.t-1"
    script.fingerprints[("branch", a)] = "different"
    run(Runner(), "c", pf, until_pass=1)
    script.fingerprints.clear()
    script.fingerprints[("main", b)] = script.fingerprints[("branch", b)] = "changed"
    run(Runner(), "c", None)
    t = {(x[0], x[1]): (x[2], x[3]) for x in trials("c")}
    assert t[(a, 0)][0] == "error" and "fingerprint mismatch" in t[(a, 0)][1]
    assert t[(b, 1)][0] == "error" and "inputs differ from earlier trials" in t[(b, 1)][1]
    assert t[(b, 0)][0] == "complete"


def test_rep_errors_make_an_error_trial(script: Script, tree) -> None:
    victim = "pf.linear.sym.radial.n10.bsingle.t-1"
    script.rep_error[victim] = "PowerGridError: diverged"
    run(Runner(), "c", plan_file(tree))
    t = {x[0]: x for x in trials("c")}
    assert t[victim][2] == "error" and t[victim][3] == "PowerGridError: diverged"


def test_spawn_failures(script: Script, tree) -> None:
    script.spawn_fail = 2  # third attempt succeeds
    assert run(Runner(), "a", plan_file(tree))["state"] == "finished"
    script.spawn_fail = 3
    st = run(Runner(), "b", plan_file(tree))
    assert st["state"] == "error" and "could not start workers" in st["error"]
    script.worker_files = {"main.py": "x", "gridgen.py": "y"}
    st = run(Runner(), "c", plan_file(tree))
    assert st["state"] == "error" and "worker code changed" in st["error"]
    script.worker_files = None
    script.numpy["branch"] = "1.0"
    st = run(Runner(), "d", plan_file(tree))
    assert st["state"] == "error" and "numpy differs" in st["error"]


def test_unexpected_exception_sets_error_state(script: Script, tree) -> None:
    script.fail[("*", "validate")] = [KeyError("bug")]
    st = run(Runner(), "c", plan_file(tree))
    assert st["state"] == "error" and st["error"] == "KeyError: 'bug'" and "Traceback" in st["traceback"]
    s = db("c")
    try:
        assert s.db.execute("SELECT end_reason FROM sessions").fetchone()[0] == "error"
    finally:
        s.close()


def test_control_slot_and_aa_check(script: Script, tree, monkeypatch: pytest.MonkeyPatch) -> None:
    calls = []

    def fake_ensure(baseline: str) -> dict:
        calls.append(baseline)
        return write_build_info(f"{baseline}-aa")

    monkeypatch.setattr(runner, "ensure_aa_env", fake_ensure)
    dims = {**SMALL_DIMS, "n_nodes": [10, 20, 30], "batch": ["single", 10]}
    st = run(Runner(), "ctl", plan_file(tree, passes=3, control=True, order="random", dims=dims))
    assert calls == ["main"]
    assert st["state"] == "finished" and st["slots"]["control"] == "main-aa"
    assert st["aa_check"]["status"] in ("ok", "shift", "bias suspected", "too few cases")
    s = db("ctl")
    try:
        checks = s.get_meta("aa_checks")
        assert len(checks) == 3 and all("at" in c for c in checks)
        assert s.db.execute("SELECT COUNT(DISTINCT variant) FROM measurements").fetchone()[0] == 3
    finally:
        s.close()
    # resume of a control campaign recreates / checks the A/A env too
    run(Runner(), "ctl", None)
    assert calls == ["main", "main"]


def test_aa_check_failure_is_recorded(script: Script, tree, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(runner, "ensure_aa_env", lambda b: write_build_info(f"{b}-aa"))
    from pgmbench.analysis import stats

    def boom(*a: Any, **k: Any) -> None:
        raise ZeroDivisionError("nope")

    monkeypatch.setattr(stats, "aa_bias", boom)
    st = run(Runner(), "ctl", plan_file(tree, control=True, order="random"))
    assert st["aa_check"]["status"].startswith("check failed: ZeroDivisionError")


def test_aa_campaign(script: Script, tree, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(runner, "ensure_aa_env", lambda b: write_build_info(f"{b}-aa"))
    st = run(Runner(), "aa", plan_file(tree), aa=True)
    assert st["slots"] == {"main": "main", "branch": "main-aa"} and st["aa"] is True
    assert runner.list_campaigns()[0]["candidate"] == "main-aa"


def test_adaptive_phase(script: Script, tree) -> None:
    script.noise = 0.05  # large spread: every bucket needs more trials than the base passes
    dims = {**SMALL_DIMS, "n_nodes": [10, 20], "batch": ["single", 10]}
    pf = plan_file(tree, passes=3, adaptive=True, max_trials=5, target_ci=0.01, dims=dims)
    st = run(Runner(), "ad", pf)
    assert st["state"] == "finished"
    assert st["end_reason"] == "plan complete (adaptive: every case has its planned trials)"
    per_case: dict[str, int] = {}
    for cid, *_ in trials("ad"):
        per_case[cid] = per_case.get(cid, 0) + 1
    assert set(per_case.values()) == {5}
    assert st["phase"] == "adaptive"


def test_adaptive_respects_cost_limit_and_mismatch(script: Script, tree) -> None:
    script.noise = 0.05
    dims = {**SMALL_DIMS, "n_nodes": [10, 20], "batch": ["single", 10]}
    mism = "pf.newton_raphson.sym.radial.n10.bsingle.t-1"
    script.max_iter[("branch", mism)] = 7
    pf = plan_file(tree, passes=3, adaptive=True, max_trials=5, target_ci=0.01, adaptive_max_cost=650.0, dims=dims)
    run(Runner(), "ad", pf)
    counts: dict[str, int] = {}
    for cid, *_ in trials("ad"):
        counts[cid] = counts.get(cid, 0) + 1
    cases = {c["id"]: c for c in expand(load_plan(pf))}
    assert counts[mism] == 3  # not comparable: no extra trials
    for cid, n in counts.items():
        if cases[cid]["cost"] > 650.0:
            assert n == 3
    assert max(counts.values()) == 5


def test_adaptive_stop_and_crash(script: Script, tree) -> None:
    script.noise = 0.05
    dims = {**SMALL_DIMS, "n_nodes": [10, 20], "batch": ["single"]}
    pf = plan_file(tree, passes=3, adaptive=True, max_trials=6, target_ci=0.01, dims=dims)
    run(Runner(), "ad", pf, until_pass=3)  # = passes: stops before the adaptive phase
    assert {x[1] for x in trials("ad")} == {0, 1, 2}
    victim = "pf.linear.sym.radial.n10.bsingle.t-1"
    script.fail[(victim, "rep")] = [TimeoutError("slow")]
    r = Runner()
    n = []

    def on_call(w: FakeWorker, msg: dict) -> None:
        if msg["cmd"] == "prepare":
            n.append(1)
            if len(n) == 2 * 6:  # sixth adaptive trial (two slots)
                r.stop("graceful")

    script.on_call = on_call
    st = run(r, "ad", None)
    assert st["end_reason"] == "stopped (graceful)"
    t = trials("ad")
    assert any(x[0] == victim and x[2] == "error" and x[1] >= 3 for x in t)
    s = db("ad")
    try:
        assert s.pruned()[victim].startswith("timeout")
    finally:
        s.close()
    script.on_call = None
    assert run(Runner(), "ad", None)["end_reason"].startswith("plan complete")


def test_adaptive_cancel_and_crashes(script: Script, tree) -> None:
    script.noise = 0.05
    dims = {**SMALL_DIMS, "n_nodes": [10, 20], "batch": ["single"]}
    pf = plan_file(tree, passes=3, adaptive=True, max_trials=6, target_ci=0.01, dims=dims)
    run(Runner(), "ad", pf, until_pass=3)
    victim = "pf.newton_raphson.sym.radial.n10.bsingle.t-1"
    script.fail[(victim, "prepare")] = [WorkerDied("a"), WorkerDied("b")]
    r = Runner()
    reps = []

    def on_call(w: FakeWorker, msg: dict) -> None:
        if msg["cmd"] == "rep":
            reps.append(1)
            if len(reps) == 100:
                r.stop("immediate")

    script.on_call = on_call
    st = run(r, "ad", None)
    assert st["end_reason"] == "stopped (immediate)"
    s = db("ad")
    try:
        assert s.pruned().get(victim, "").startswith("crash:")
    finally:
        s.close()


def test_run_case_error_during_stop(script: Script, tree) -> None:
    r = Runner()
    r.stop_mode = "immediate"
    store = Store(paths.RESULTS / "x" / "results.sqlite")
    plan = load_plan(plan_file(tree))
    case = expand(plan)[0]
    r.workers = {"main": FakeWorker("main", 0), "branch": FakeWorker("branch", 0)}  # type: ignore[dict-item]
    script.fail[("*", "prepare")] = [WorkerDied("x")]
    assert r._run_case(store, plan, case, 0, 1, 0, {}) == "cancelled"
    assert r._run_case(store, plan, case, 0, 1, 0, {}) == "cancelled"  # Cancelled from _check_cancel
    store.close()


def test_unpinned_host_cooldown_and_runtime_meta(
    script: Script, tree, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """macOS-like host (no CPU pinning): the run goes on unpinned; cooldowns between trials in the base passes
    and the adaptive phase; a store that fails to close at the end is tolerated."""
    monkeypatch.setattr(runner.sysinfo, "pick_benchmark_cpu", lambda: (None, []))
    sleeps: list[float] = []

    def sleep(s: float) -> None:
        sleeps.append(s)
        _real_sleep(min(s, 0.001))

    monkeypatch.setattr(runner, "time", SimpleNamespace(time=time.time, sleep=sleep))
    real_close = Store.close

    def close_then_fail(self: Store) -> None:
        real_close(self)
        raise RuntimeError("disk gone")

    monkeypatch.setattr(runner.Store, "close", close_then_fail)
    script.noise = 0.05
    dims = {**SMALL_DIMS, "n_nodes": [10], "batch": ["single"]}
    pf = plan_file(tree, passes=3, adaptive=True, max_trials=4, target_ci=0.01, cooldown_s=0.25, dims=dims)
    st = run(Runner(), "c", pf)
    monkeypatch.setattr(runner.Store, "close", real_close)
    assert st["state"] == "finished" and st["phase"] == "adaptive"
    assert "workers run unpinned" in capsys.readouterr().out
    assert all(w.bench_cpu is None for w in FakeWorker.instances)
    t = trials("c")
    assert sleeps.count(0.25) == len(t) and any(x[1] >= 3 for x in t)  # one cooldown per trial, also adaptive
    s = db("c")
    try:
        assert set(s.get_meta("runtime")) == {"main", "branch"}
        assert {"machine", "harness_git", "builds"} <= set(s.get_meta("repro"))
    finally:
        s.close()


def test_copy_rotation(script: Script, tree, monkeypatch: pytest.MonkeyPatch) -> None:
    """copies = 3 with a control: 3 file copies per variant (control and main share the baseline's), one worker per
    copy, each trial on the copies Plan.trial_workers names; builds / build key / runtime describe the variants."""
    ensured: list[tuple[str, str]] = []

    def fake_copy(variant: str, name: str) -> dict:
        ensured.append((variant, name))
        return write_build_info(name, sha=("b" if variant == "branch" else "a") * 40)

    monkeypatch.setattr(runner, "ensure_copy_env", fake_copy)
    monkeypatch.setattr(runner, "ensure_aa_env", lambda b: pytest.fail("no -aa env with copy rotation"))
    active: list[dict] = []
    monkeypatch.setattr(runner, "_write_active", active.append)
    prepared: list[tuple[str, str]] = []

    def on_call(w: FakeWorker, msg: dict) -> None:
        if msg["cmd"] == "prepare":
            prepared.append((w.variant, msg["case"]["id"]))

    script.on_call = on_call
    dims = {**SMALL_DIMS, "n_nodes": [10, 20], "batch": ["single"]}
    pf = plan_file(tree, passes=3, control=True, order="random", copies=3, dims=dims)
    st = run(Runner(), "rot", pf)
    assert st["state"] == "finished" and st["copies"] == 3
    assert st["slots"] == {"main": "main", "branch": "branch", "control": "main"}
    copies = [(v, f"{v}-c{i}") for v in ("main", "branch") for i in (1, 2, 3)]
    assert ensured == copies  # each copy once, though main and control share them
    assert {w.env for w in FakeWorker.instances} == {c for _, c in copies} and len(FakeWorker.instances) == 6
    assert set(active[0]) == {c for _, c in copies}
    plan = load_plan(pf)
    s = db("rot")
    try:
        assert {k: b["env"] for k, b in s.get_meta("builds").items()} == st["slots"]
        assert s.get_meta("build_key")["branch"]["sha"] == "b" * 40
        assert set(s.get_meta("runtime")) == {"main", "branch", "control"}
        order = s.db.execute("SELECT case_id, pass_idx FROM trials ORDER BY trial_id").fetchall()
    finally:
        s.close()
    assert len(order) == 3 * len(expand(plan))
    # every trial prepared exactly the workers of its schedule, in slot order
    expected = [(w, cid) for cid, p in order for w in plan.trial_workers(cid, p).values()]
    assert prepared == expected
    script.on_call = None
    run(Runner(), "rot", None)  # resume: the copies are checked again
    assert ensured == copies * 2
