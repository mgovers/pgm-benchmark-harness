# SPDX-FileCopyrightText: Martijn Govers <martygovers@hotmail.com>
#
# SPDX-License-Identifier: MPL-2.0

"""The real ``runner.Worker`` (subprocess + reader threads) against a stdlib-only fake worker script."""

from __future__ import annotations

import os
import shutil
import sys
import time
from pathlib import Path

import pytest
from synth import write_build_info

from pgmbench import paths, runner
from pgmbench.runner import Worker, WorkerDied, WorkerError

HERE = Path(__file__).resolve().parent


@pytest.fixture
def fake_worker(tree, monkeypatch: pytest.MonkeyPatch) -> Path:
    wdir = tree.root / "worker"
    wdir.mkdir()
    shutil.copy(HERE / "fake_worker_proc.py", wdir / "main.py")
    (wdir / "gridgen.py").write_text("# dummy generator\n", encoding="utf-8")
    monkeypatch.setattr(paths, "WORKER_MAIN", wdir / "main.py")
    monkeypatch.setattr(paths, "env_python", lambda env: Path(sys.executable))
    write_build_info("main")
    pgm = paths.ENVS / "main" / "Lib" / "site-packages" / "power_grid_model" / "__init__.py"
    monkeypatch.setenv("FAKEWORKER_PGM_FILE", str(pgm))
    return wdir


def test_hello_call_and_close(fake_worker: Path) -> None:
    w = Worker("main", None)
    try:
        h = w.hello()
        assert h["placement"]["ok"] and w.pid == h["pid"]
        assert h["worker_files"] == runner.harness_fingerprint()
        assert w.call({"cmd": "prepare", "case": {"id": "c1"}}, timeout=30)["fingerprint"] == "fp-c1"
        r = w.call({"cmd": "garbage"}, timeout=30)
        assert r["after"] == "garbage"
        assert any(line.startswith("bad reply: @@{not json") for line in w.stderr_tail)
        with pytest.raises(WorkerError, match=r"main: ValueError: nope"):
            w.call({"cmd": "fail"}, timeout=30)
        with pytest.raises(WorkerError, match="unknown error"):
            w.call({"cmd": "fail_empty"}, timeout=30)
    finally:
        w.close()
    assert w.proc.poll() is not None


def test_hello_rejects_foreign_power_grid_model(fake_worker: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FAKEWORKER_PGM_FILE", str(paths.ENVS / "branch" / "power_grid_model" / "__init__.py"))
    w = Worker("main", None)
    try:
        with pytest.raises(WorkerError, match="imported power_grid_model from"):
            w.hello()
    finally:
        w.close()


def test_hello_placement_failure(fake_worker: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(runner.sysinfo, "place_worker", lambda pid, lp: None)
    monkeypatch.setattr(runner.sysinfo, "check_placement", lambda pid, lp: {"ok": False, "affinity": [0]})
    w = Worker("main", 1)
    try:
        with pytest.raises(WorkerError, match="placement failed"):
            w.hello()
    finally:
        w.close()


def test_worker_death(fake_worker: Path) -> None:
    w = Worker("main", None)
    try:
        with pytest.raises(WorkerDied, match="dying on purpose"):
            w.call({"cmd": "die"}, timeout=30)
    finally:
        w.kill()


def test_timeout_kills_worker(fake_worker: Path) -> None:
    w = Worker("main", None)
    w.hello()
    t0 = time.time()
    with pytest.raises(TimeoutError, match="no reply within"):
        w.call({"cmd": "hang"}, timeout=0.5)
    assert time.time() - t0 < 20
    assert w.proc.poll() is not None
    w.close()  # closing a dead worker is harmless


def test_call_after_kill_is_worker_died(fake_worker: Path) -> None:
    w = Worker("main", None)
    w.kill()
    with pytest.raises(WorkerDied):
        w.call({"cmd": "rep"}, timeout=5)


# ------------------------------------------------------------------ WSL variant (command line, checks)
class _FakeProc:
    def __init__(self, cmd: list[str], **kw: object) -> None:
        self.cmd = cmd
        self.pid = 999999
        self.stdin = _Sink()
        self.stdout: list[str] = []
        self.stderr: list[str] = []
        self.returncode: int | None = None

    def poll(self) -> int | None:
        return self.returncode

    def wait(self, timeout: float | None = None) -> int:
        self.returncode = 0
        return 0


def _no_process(pid: int) -> None:
    raise runner.psutil.NoSuchProcess(pid)  # never touch a real process with a made-up pid


class _Sink:
    def write(self, s: str) -> None:
        pass

    def flush(self) -> None:
        pass

    def close(self) -> None:
        pass


def test_wsl_worker(tree, monkeypatch: pytest.MonkeyPatch) -> None:
    write_build_info(
        "main-gcc",
        platform="wsl",
        python_path="/home/u/pgmbench/envs/main-gcc/bin/python",
        env_root="/home/u/pgmbench/envs/main-gcc",
        ld_library_path="/brew/lib",
        wsl_distro="Ubuntu",
    )
    procs: list[_FakeProc] = []
    runs: list[list[str]] = []

    def popen(cmd: list[str], **kw: object) -> _FakeProc:
        procs.append(_FakeProc(cmd))
        return procs[-1]

    monkeypatch.setattr(runner.subprocess, "Popen", popen)
    monkeypatch.setattr(runner.subprocess, "run", lambda cmd, **kw: runs.append(cmd))
    monkeypatch.setattr(runner, "to_wsl_path", lambda p: "/mnt/c/worker/main.py")
    monkeypatch.setattr(runner.sysinfo, "place_worker", lambda pid, lp: None)
    monkeypatch.setattr(runner.psutil, "Process", _no_process)
    w = Worker("main", 3, env="main-gcc")
    assert w.wsl
    cmd = procs[0].cmd
    assert cmd[:3] == ["wsl.exe", "-d", "Ubuntu"]
    assert cmd[cmd.index("--exec") + 1 :] == [
        "env",
        "LD_LIBRARY_PATH=/brew/lib",
        "taskset",
        "-c",
        "3",
        "/home/u/pgmbench/envs/main-gcc/bin/python",
        "-u",
        "-I",
        "/mnt/c/worker/main.py",
        w.tag,
    ]
    good = {"pid": 7, "pgm_file": "/home/u/pgmbench/envs/main-gcc/lib/pgm/__init__.py", "platform": "linux"}
    monkeypatch.setattr(w, "call", lambda msg, timeout=None: dict(good, affinity=[3]))
    h = w.hello()
    assert h["placement"] == {"ok": True, "affinity": [3], "priority": "normal (wsl)", "wsl": True}
    monkeypatch.setattr(w, "call", lambda msg, timeout=None: dict(good, affinity=[0, 1]))
    with pytest.raises(WorkerError, match="WSL worker placement failed"):
        w.hello()
    monkeypatch.setattr(w, "call", lambda msg, timeout=None: dict(good, platform="win32", affinity=[3]))
    with pytest.raises(WorkerError, match="imported power_grid_model"):
        w.hello()

    def raising_place(pid: int, lp: int | None) -> None:
        raise OSError("access denied")

    monkeypatch.setattr(runner.sysinfo, "place_worker", raising_place)
    monkeypatch.setattr(w, "call", lambda msg, timeout=None: dict(good, affinity=[3]))
    assert w.hello()["placement"]["ok"]
    # kill: pkill by tag inside WSL, never psutil on the Linux pid
    w.kill()
    assert runs and runs[0][-4:] == ["pkill", "-9", "-f", w.tag]

    def raising_run(cmd: list[str], **kw: object) -> None:
        raise OSError("no wsl")

    monkeypatch.setattr(runner.subprocess, "run", raising_run)
    procs[0].returncode = None
    w.kill()  # best effort


def test_kill_tolerates_hanging_wait(tree, monkeypatch: pytest.MonkeyPatch) -> None:
    write_build_info("main")

    class Stuck(_FakeProc):
        def wait(self, timeout: float | None = None) -> int:
            raise runner.subprocess.TimeoutExpired("x", timeout or 0)

    class BadStdin(_Sink):
        def close(self) -> None:
            raise OSError("broken pipe")

    def popen(cmd: list[str], **kw: object) -> Stuck:
        p = Stuck(cmd)
        p.stdin = BadStdin()
        return p

    monkeypatch.setattr(runner.subprocess, "Popen", popen)
    monkeypatch.setattr(runner.psutil, "Process", _no_process)
    w = Worker("main", None)
    w.pid = 123
    w.kill()  # psutil cannot find pid 999999, wait times out, stdin close fails: all tolerated


def test_native_worker_env_and_process_group(tree, monkeypatch: pytest.MonkeyPatch) -> None:
    """Native Linux/macOS build with a non-system compiler runtime: LD_LIBRARY_PATH for the worker; `pgmbench run`
    puts the workers in their own process group / session (out of reach of the console's Ctrl+C)."""
    write_build_info("main-gcc", platform="linux", toolchain="gcc", ld_library_path="/opt/gcc/lib64")
    write_build_info("main")
    kws: list[dict] = []

    def popen(cmd: list[str], **kw: object) -> _FakeProc:
        kws.append(kw)
        return _FakeProc(cmd)

    monkeypatch.setattr(runner.subprocess, "Popen", popen)
    monkeypatch.setattr(runner.psutil, "Process", _no_process)
    w = Worker("main", None, env="main-gcc", own_group=True)
    assert not w.wsl and kws[0]["env"]["LD_LIBRARY_PATH"] == "/opt/gcc/lib64"  # type: ignore[index]
    group_key = "creationflags" if sys.platform == "win32" else "start_new_session"
    assert kws[0][group_key] == runner._OWN_PROCESS_GROUP[group_key]
    w2 = Worker("main", None)
    assert "LD_LIBRARY_PATH" not in kws[1]["env"] or kws[1]["env"]["LD_LIBRARY_PATH"] == os.environ.get(  # type: ignore[index,operator]
        "LD_LIBRARY_PATH"
    )
    assert group_key not in kws[1]
    for x in (w, w2):
        x.proc.returncode = 0
