# SPDX-FileCopyrightText: Martijn Govers <martygovers@hotmail.com>
#
# SPDX-License-Identifier: MPL-2.0

"""Port-free run mode: status.json, the STOP file, `pgmbench run / status / stop` and Ctrl+C handling. Ctrl+C
and SIGTERM are simulated (KeyboardInterrupt from the loop's sleep, a captured signal handler): no real signal
is ever sent."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from fakes import FakeWorker, Script
from synth import make_campaign, write_build_info, write_plan

from pgmbench import headless, paths, runner
from pgmbench.store import Store

_real_sleep = time.sleep


def _fast_time(sleep: Any = None) -> SimpleNamespace:
    return SimpleNamespace(
        time=time.time,
        monotonic=time.monotonic,
        strftime=time.strftime,
        sleep=sleep or (lambda s: _real_sleep(min(s, 0.01))),
    )


@pytest.fixture
def no_signals(monkeypatch: pytest.MonkeyPatch) -> list[Any]:
    """Captures the SIGTERM handler that run() installs (never installed for real)."""
    handlers: list[Any] = []
    monkeypatch.setattr(
        headless, "signal", SimpleNamespace(SIGTERM=15, signal=lambda sig, h: handlers.append((sig, h)))
    )
    return handlers


@pytest.fixture
def script(monkeypatch: pytest.MonkeyPatch, tree, no_signals: list[Any]) -> Script:
    s = Script()
    FakeWorker.script = s
    FakeWorker.instances = []
    monkeypatch.setattr(runner, "Worker", FakeWorker)
    monkeypatch.setattr(runner.sysinfo, "pick_benchmark_cpu", lambda: (2, [0, 1, 3]))
    monkeypatch.setattr(runner.sysinfo, "place_controller", lambda others: None)
    monkeypatch.setattr(runner, "time", SimpleNamespace(time=time.time, sleep=lambda x: _real_sleep(min(x, 0.01))))
    monkeypatch.setattr(headless, "time", _fast_time())
    write_build_info("main")
    write_build_info("branch", sha="b" * 40)
    return s


def plan_file(tree, **plan_kw: Any) -> str:
    return str(write_plan(tree.root / "configs", "p", plan_kw))


def _wait_for(cond: Any, timeout: float = 10.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if cond():
            return True
        _real_sleep(0.005)
    return False


class StubRunner:
    """Runner stand-in for the loop / monitor logic (no thread)."""

    def __init__(self, campaign: str | None = "c", state: str = "running") -> None:
        self.isolate_workers = False
        self.stop_mode: str | None = None
        self.is_running = True
        self.stops: list[str] = []
        self.started: list[tuple] = []
        self.fail: Exception | None = None
        self.st: dict[str, Any] = {"state": state, "campaign": campaign, "session": 1}

    def start(self, campaign: str, **kw: Any) -> dict:
        if self.fail:
            raise self.fail
        self.started.append((campaign, kw))
        (paths.RESULTS / campaign).mkdir(parents=True, exist_ok=True)
        return {"state": "starting", "campaign": campaign, "stop_at": None}

    def running(self) -> bool:
        return self.is_running

    def status(self) -> dict:
        return dict(self.st)

    def stop(self, mode: str = "graceful") -> dict:
        self.stops.append(mode)
        self.stop_mode = mode
        self.st["state"] = "stopping"
        return self.status()


# ------------------------------------------------------------------ files
def test_paths_and_describe_start(tree) -> None:
    assert headless.status_path("c") == paths.RESULTS / "c" / "status.json"
    assert headless.stop_path("c") == paths.RESULTS / "c" / "STOP"
    assert headless.describe_start({"stop_at": None}, "c", "smoke", None) == (
        "started campaign 'c' (plan 'smoke'), stop at: never"
    )
    assert headless.describe_start({"aa": True, "stop_at": "07:30"}, "c", None, None) == (
        "started A/A control campaign 'c' (its frozen plan), stop at: 07:30"
    )


def test_start_campaign_removes_stale_stop_file(tree, monkeypatch: pytest.MonkeyPatch) -> None:
    r = StubRunner()
    (paths.RESULTS / "c").mkdir(parents=True)
    headless.request_stop("c")
    assert headless.start_campaign(r, "c", plan_name="p")["state"] == "starting"  # type: ignore[arg-type]
    assert not headless.stop_path("c").exists() and r.started == [("c", {"plan_name": "p"})]

    class Locked:
        def unlink(self, missing_ok: bool = False) -> None:
            raise PermissionError("in use")

    monkeypatch.setattr(headless, "stop_path", lambda campaign: Locked())
    headless.start_campaign(r, "c")  # type: ignore[arg-type]  # tolerated: the run still starts
    assert len(r.started) == 2


def test_write_and_read_status(tree, monkeypatch: pytest.MonkeyPatch) -> None:
    assert not headless.write_status("c", {"state": "running"}, "run")  # no campaign directory
    assert headless.read_status("c") is None
    (paths.RESULTS / "c").mkdir(parents=True)
    assert headless.write_status("c", {"state": "running", "campaign": "c"}, "run")
    s = headless.read_status("c")
    assert s is not None and s["live"] and s["mode"] == "run" and s["pid"] == os.getpid()
    assert [f.name for f in (paths.RESULTS / "c").iterdir()] == ["status.json"]  # no temp file left
    # stale (the writer stopped updating it), ended, or written by a process that is gone: not live
    data = json.loads(headless.status_path("c").read_text(encoding="utf-8"))
    for change in ({"updated": time.time() - 3600}, {"state": "finished"}, {"pid": 4242}):
        headless.status_path("c").write_text(json.dumps({**data, **change}), encoding="utf-8")
        monkeypatch.setattr(headless.psutil, "pid_exists", lambda pid: pid == os.getpid())
        assert headless.read_status("c")["live"] is False  # type: ignore[index]
    headless.status_path("c").write_text("{broken", encoding="utf-8")
    assert headless.read_status("c") is None


def test_write_status_failure_cleans_up(tree, monkeypatch: pytest.MonkeyPatch) -> None:
    (paths.RESULTS / "c").mkdir(parents=True)

    def locked(src: Any, dst: Any) -> None:
        raise PermissionError("target open in another process")

    monkeypatch.setattr(headless.os, "replace", locked)
    assert not headless.write_status("c", {"state": "running"}, "serve")
    assert list((paths.RESULTS / "c").iterdir()) == []  # temp file removed
    real_unlink = Path.unlink

    def failing_unlink(self: Path, missing_ok: bool = False) -> None:
        raise PermissionError("locked")

    monkeypatch.setattr(Path, "unlink", failing_unlink)
    assert not headless.write_status("c", {"state": "running"}, "serve")  # temp file stays: tolerated
    monkeypatch.setattr(Path, "unlink", real_unlink)


def test_request_stop(tree) -> None:
    (paths.RESULTS / "c").mkdir(parents=True)
    f = headless.request_stop("c")
    assert f == headless.stop_path("c") and f.read_text(encoding="utf-8") == "graceful"
    headless.request_stop("c", immediate=True)
    assert f.read_text(encoding="utf-8") == "immediate"
    assert sorted(p.name for p in f.parent.iterdir()) == ["STOP"]


# ------------------------------------------------------------------ Monitor
def test_monitor_writes_status_on_change_and_periodically(tree, monkeypatch: pytest.MonkeyPatch) -> None:
    r = StubRunner(campaign=None)
    m = headless.Monitor(r, "serve")  # type: ignore[arg-type]
    m.tick()  # no campaign yet: nothing to do
    r.st["campaign"] = "c"
    m.tick()  # campaign directory missing: write fails, retried later
    assert m._written is None
    (paths.RESULTS / "c").mkdir(parents=True)
    m.tick()
    f = headless.status_path("c")
    assert json.loads(f.read_text(encoding="utf-8"))["mode"] == "serve"
    f.unlink()
    m.tick()  # unchanged and not due: no write
    assert not f.exists()
    r.st["state"] = "finished"
    r.is_running = False
    m.tick()  # state change: written at once
    assert json.loads(f.read_text(encoding="utf-8"))["state"] == "finished"
    f.unlink()
    monkeypatch.setattr(headless, "STATUS_EVERY_S", 0.0)
    m.tick()  # ended: no periodic rewrite
    assert not f.exists()
    r.st["state"], r.is_running = "running", True
    m.tick()
    f.unlink()
    m.tick()  # due (interval 0) while live: rewritten
    assert f.exists()


@pytest.mark.parametrize("mode", ["graceful", "immediate", "garbage"])
def test_monitor_acts_on_stop_file(tree, mode: str) -> None:
    r = StubRunner()
    (paths.RESULTS / "c").mkdir(parents=True)
    headless.stop_path("c").write_text(f" {mode.upper()}\n", encoding="utf-8")
    logs: list[str] = []
    headless.Monitor(r, "run", log=logs.append).tick()  # type: ignore[arg-type]
    expected = "immediate" if mode == "immediate" else "graceful"
    assert r.stops == [expected] and not headless.stop_path("c").exists()
    assert len(logs) == 1 and f"{expected} stop requested" in logs[0]


def test_monitor_stop_file_edge_cases(tree) -> None:
    r = StubRunner()
    m = headless.Monitor(r, "run", log=lambda s: None)  # type: ignore[arg-type]
    (paths.RESULTS / "c").mkdir(parents=True)
    # already stopping the same way, or immediately (never downgraded): the file is consumed, no new stop
    for current, requested in (("graceful", False), ("immediate", False), ("immediate", True)):
        r.stop_mode = current
        headless.request_stop("c", immediate=requested)
        m.tick()
        assert r.stops == [] and not headless.stop_path("c").exists()
    # graceful -> immediate escalates
    r.stop_mode = "graceful"
    headless.request_stop("c", immediate=True)
    m.tick()
    assert r.stops == ["immediate"]
    # unreadable (here: a directory): retried on the next tick
    headless.stop_path("c").mkdir()
    m.tick()
    assert headless.stop_path("c").is_dir() and r.stops == ["immediate"]
    headless.stop_path("c").rmdir()
    # not running: the stop file is not looked at
    r.is_running, r.stop_mode = False, None
    headless.request_stop("c")
    m.tick()
    assert headless.stop_path("c").exists() and r.stops == ["immediate"]


def test_monitor_run_forever_survives_errors(tree, monkeypatch: pytest.MonkeyPatch) -> None:
    class Done(BaseException):
        pass

    sleeps: list[float] = []

    def sleep(s: float) -> None:
        sleeps.append(s)
        if len(sleeps) == 2:
            raise Done

    def broken_status() -> dict:
        raise RuntimeError("status failed")

    monkeypatch.setattr(headless, "time", _fast_time(sleep))
    r = StubRunner()
    r.status = broken_status  # type: ignore[method-assign]
    with pytest.raises(Done):
        headless.Monitor(r, "serve").run_forever(interval=0.25)  # type: ignore[arg-type]
    assert sleeps == [0.25, 0.25]


def test_progress_line() -> None:
    line = headless.progress_line(
        {
            "campaign": "c",
            "state": "running",
            "pass_total": 8,
            "pass_done": 2,
            "pass_idx": 0,
            "passes": 3,
            "trials_complete": 5,
            "trials_error": 1,
            "current": "pf-x",
            "current_trial_seconds": 12.4,
        }
    )
    assert "c: running" in line and "pass 1/3: 2/8 (25%)" in line
    assert "trials 5 ok / 1 error" in line and "now pf-x (12 s)" in line
    line = headless.progress_line(
        {"state": "stopping", "phase": "adaptive", "pass_total": 4, "pass_done": 4, "pass_idx": 1}
    )
    assert "?: stopping" in line and "adaptive round 2: 4/4 (100%)" in line and "now" not in line
    line = headless.progress_line({"campaign": "c", "state": "finished", "pass_total": 4, "end_reason": "done"})
    assert "pass" not in line and "end: done" in line


# ------------------------------------------------------------------ pgmbench status / stop
def test_campaign_status(tree) -> None:
    with pytest.raises(FileNotFoundError, match="no campaign 'nope'"):
        headless.campaign_status("nope")
    make_campaign("a", trials=1)
    s = headless.campaign_status("a")
    assert s["plan"] == "a" and s["passes"] == 3 and s["slots"] == {"main": "main", "branch": "branch"}
    assert s["trials_per_pass"][1]["complete"] > 0 and s["trials_per_pass"][2] == {"error": 1}
    assert s["sessions"][0]["end_reason"] == "plan complete" and s["live"] is None
    # a database without a stored plan (created, never started)
    Store(paths.RESULTS / "empty" / "results.sqlite").close()
    e = headless.campaign_status("empty")
    assert e["plan"] is None and e["passes"] is None and e["sessions"] == []


def test_show_status(tree, capsys: pytest.CaptureFixture[str]) -> None:
    assert headless.show_status(None) == 0  # no campaigns at all
    assert capsys.readouterr().out == ""
    assert headless.show_status("nope") == 1
    assert "no campaign 'nope'" in capsys.readouterr().out
    make_campaign("a", trials=1)
    make_campaign("b", trials=1, running=True)  # killed: session without end reason
    st = Store(paths.RESULTS / "a" / "results.sqlite")
    st.end_session(st.start_session(None, {"hostname": "t"}, 2), "stopped (graceful)")
    st.close()
    Store(paths.RESULTS / "empty" / "results.sqlite").close()
    assert headless.show_status(None) == 0
    out = capsys.readouterr().out
    assert "a: plan a (3 passes), main=main vs branch=branch" in out
    assert "last session #2" in out and "stopped (graceful)" in out
    assert "(no end reason: killed?)" in out and "empty: plan None" in out and "per pass: -" in out
    assert headless.show_status("a") == 0
    assert "session #1" in capsys.readouterr().out  # older sessions with a campaign name
    headless.write_status("b", {"state": "running", "campaign": "b", "pass_total": 2, "pass_done": 1}, "run")
    headless.show_status("b")
    assert "RUNNING (run, pid " in capsys.readouterr().out
    assert headless.show_status("b", as_json=True) == 0
    one = json.loads(capsys.readouterr().out)
    assert one["campaign"] == "b" and one["live"]["live"] is True
    headless.show_status(None, as_json=True)
    assert [r["campaign"] for r in json.loads(capsys.readouterr().out)] == ["a", "b", "empty"]


def test_stop_command(tree, capsys: pytest.CaptureFixture[str]) -> None:
    assert headless.stop_command("c", immediate=False) == 1
    assert "not running here" in capsys.readouterr().out
    (paths.RESULTS / "c").mkdir(parents=True)
    headless.write_status("c", {"state": "running", "campaign": "c"}, "run")
    assert headless.stop_command("c", immediate=True) == 0
    assert "immediate stop requested" in capsys.readouterr().out
    assert headless.stop_path("c").read_text(encoding="utf-8") == "immediate"
    headless.write_status("c", {"state": "stopped", "campaign": "c"}, "run")
    assert headless.stop_command("c", immediate=False) == 1


def test_sigterm_is_ctrl_c(no_signals: list[Any]) -> None:
    headless._sigterm_as_ctrl_c()
    (sig, handler), *_ = no_signals
    assert sig == 15
    with pytest.raises(KeyboardInterrupt):
        handler(sig, None)


# ------------------------------------------------------------------ pgmbench run (loop with a stub runner)
def _run_with(monkeypatch: pytest.MonkeyPatch, r: StubRunner, on_sleep: Any, **kw: Any) -> int:
    monkeypatch.setattr(headless, "Runner", lambda: r)
    monkeypatch.setattr(headless, "time", _fast_time(on_sleep))
    return headless.run("c", **kw)


def test_run_start_failure(tree, no_signals: list[Any], monkeypatch: pytest.MonkeyPatch, capsys) -> None:
    r = StubRunner()
    r.fail = ValueError("a plan is required")
    assert _run_with(monkeypatch, r, None) == 2
    assert "could not start: a plan is required" in capsys.readouterr().out
    assert r.isolate_workers and len(no_signals) == 1


def test_run_three_ctrl_c_abandon(tree, no_signals: list[Any], monkeypatch: pytest.MonkeyPatch, capsys) -> None:
    def ctrl_c(s: float) -> None:
        raise KeyboardInterrupt

    r = StubRunner()
    assert _run_with(monkeypatch, r, ctrl_c, plan="p", stop_at="07:30", until_pass=2) == 130
    assert r.stops == ["graceful", "immediate"]
    assert r.started == [
        (
            "c",
            {"plan_name": "p", "stop_at": "07:30", "aa": None, "baseline": None, "candidate": None, "until_pass": 2},
        )
    ]
    out = capsys.readouterr().out
    assert "stopping after the current trial" in out and "stopping now" in out and "exiting without waiting" in out
    assert "pgmbench stop c [--immediate]" in out


def test_run_ctrl_c_then_ends(tree, no_signals: list[Any], monkeypatch: pytest.MonkeyPatch, capsys) -> None:
    r = StubRunner()
    r.st.update(pass_total=4, pass_done=1, last_error="pf-1: WorkerDied: boom")
    calls: list[int] = []

    def sleep(s: float) -> None:
        calls.append(1)
        if len(calls) == 1:
            raise KeyboardInterrupt
        r.is_running = False
        r.st.update(state="error", error="RuntimeError: x", traceback="Traceback ...")

    assert _run_with(monkeypatch, r, sleep, progress_every=0.0) == 0
    assert r.stops == ["graceful"]
    out = capsys.readouterr().out
    assert "trial error: pf-1: WorkerDied: boom" in out and out.count("trial error") == 1
    assert "error: RuntimeError: x\nTraceback ..." in out
    status = json.loads(headless.status_path("c").read_text(encoding="utf-8"))
    assert status["state"] == "error" and status["mode"] == "run"


def test_run_ctrl_c_after_the_run_ended(tree, no_signals: list[Any], monkeypatch: pytest.MonkeyPatch) -> None:
    r = StubRunner()

    def sleep(s: float) -> None:
        r.is_running = False
        r.st["state"] = "finished"
        raise KeyboardInterrupt

    assert _run_with(monkeypatch, r, sleep) == 0
    assert r.stops == []  # stop() would overwrite the final state


# ------------------------------------------------------------------ pgmbench run (real runner, fake workers)
def test_run_real_runner_to_the_end(script: Script, tree, capsys: pytest.CaptureFixture[str]) -> None:
    assert headless.run("c", plan=plan_file(tree), progress_every=0.0) == 0
    assert FakeWorker.instances and all(w.own_group for w in FakeWorker.instances)  # Ctrl+C isolated
    s = headless.read_status("c")
    assert s is not None and s["state"] == "finished" and s["mode"] == "run" and not s["live"]
    out = capsys.readouterr().out
    assert "started campaign 'c'" in out and "c: finished" in out
    assert headless.campaign_status("c")["trials_complete"] > 0


@pytest.mark.parametrize("immediate", [False, True])
def test_run_real_runner_stop_file(script: Script, tree, immediate: bool) -> None:
    stop = headless.stop_path("c")

    def on_call(w: FakeWorker, msg: dict) -> None:
        if msg["cmd"] == "rep" and not stop.parent.joinpath("asked").exists():
            stop.parent.joinpath("asked").touch()
            headless.request_stop("c", immediate=immediate)
            assert _wait_for(lambda: not stop.exists())  # the monitor in the run loop consumed it
            if immediate:
                assert _wait_for(lambda: w.killed)
            else:
                _real_sleep(0.05)  # runner.stop() follows the unlink

    script.on_call = on_call
    assert headless.run("c", plan=plan_file(tree, passes=3)) == 0
    s = headless.read_status("c")
    assert s is not None and s["state"] == "stopped"
    assert s["end_reason"] == f"stopped ({'immediate' if immediate else 'graceful'})"
    db = Store(paths.RESULTS / "c" / "results.sqlite", read_only=True)
    try:
        n = db.db.execute("SELECT COUNT(*) FROM trials").fetchone()[0]
    finally:
        db.close()
    assert n == 0 if immediate else n >= 1
