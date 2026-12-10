# SPDX-FileCopyrightText: Martijn Govers <martygovers@hotmail.com>
#
# SPDX-License-Identifier: MPL-2.0

"""REST endpoints through FastAPI's TestClient (no port is opened). Report jobs never start a real process."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any, ClassVar

import pytest
from fakes import FakeWorker, Script
from fastapi.testclient import TestClient
from synth import make_campaign, write_build_info, write_plan

from pgmbench import paths, runner, server


class FakePopen:
    """Stands in for the `pgmbench report` / `overview` subprocess."""

    instances: ClassVar[list[FakePopen]] = []

    def __init__(self, args: list[str], **kw: Any) -> None:
        self.args = args
        self.kw = kw
        self.pid = 999_999
        self.rc: int | None = None
        FakePopen.instances.append(self)

    def poll(self) -> int | None:
        return self.rc


class StubRunner:
    def __init__(self, running: bool = False, campaign: str | None = None) -> None:
        self._running = running
        self.campaign = campaign
        self.started: list[tuple] = []
        self.stopped: list[str] = []
        self.fail: Exception | None = None

    def running(self) -> bool:
        return self._running

    def status(self) -> dict:
        return {"state": "running" if self._running else "idle", "campaign": self.campaign}

    def start(self, *args: Any, **kw: Any) -> dict:
        if self.fail:
            raise self.fail
        self.started.append((args, kw))
        return {"state": "starting", "campaign": args[0], "stop_at": None}

    def stop(self, mode: str = "graceful") -> dict:
        self.stopped.append(mode)
        self._running = False
        return {"state": "stopping", "stop_mode": mode}


def _no_process(pid: int) -> None:
    raise server.psutil.NoSuchProcess(pid)


@pytest.fixture
def stub(monkeypatch: pytest.MonkeyPatch, tree) -> StubRunner:
    r = StubRunner()
    monkeypatch.setattr(server, "runner", r)
    monkeypatch.setattr(server, "reports", server.ReportJobs())
    FakePopen.instances = []
    monkeypatch.setattr(server.subprocess, "Popen", FakePopen)
    monkeypatch.setattr(server.psutil, "Process", _no_process)
    return r


@pytest.fixture
def local(stub: StubRunner) -> TestClient:
    return TestClient(server.app, follow_redirects=False)


@pytest.fixture
def remote(stub: StubRunner) -> TestClient:
    return TestClient(server.app, client=("192.168.1.50", 5000), follow_redirects=False)


# ------------------------------------------------------------------ read-only middleware
def test_remote_clients_are_read_only(remote: TestClient, local: TestClient) -> None:
    assert remote.get("/status").status_code == 200
    assert remote.head("/status").status_code in (200, 405)
    for method, url in (
        ("post", "/stop"),
        ("post", "/start"),
        ("post", "/shutdown"),
        ("put", "/status"),
        ("delete", "/status"),
    ):
        r = remote.request(method.upper(), url, json={})
        assert r.status_code == 403, (method, url)
        assert "read-only" in r.json()["detail"]
    # loopback is allowed (409: nothing running)
    assert local.post("/stop", json={"mode": "graceful"}).status_code == 409


def test_remote_exception_overview_refresh(remote: TestClient) -> None:
    # the stored definition only: passes the middleware (404 = no such overview yet)
    assert remote.post("/overview/full/refresh").status_code == 404
    # a new campaign list is a change: refused
    assert remote.post("/overview/full/refresh?campaigns=a").status_code == 403


def test_remote_exception_preliminary_report(remote: TestClient, stub: StubRunner) -> None:
    make_campaign("run1", trials=1)
    make_campaign("other", trials=1)
    url = "/report/run1/refresh?preliminary=true"
    assert remote.post(url).status_code == 403  # nothing running
    stub._running, stub.campaign = True, "run1"
    r = remote.post(url)
    assert r.status_code == 200 and r.json()["preliminary"] is True
    assert remote.post("/report/run1/refresh").status_code == 403  # final report: no
    assert remote.post("/report/run1/refresh?preliminary=false").status_code == 403
    assert remote.post("/report/other/refresh?preliminary=1").status_code == 403  # not the running campaign


# ------------------------------------------------------------------ control endpoints
def test_start_stop(local: TestClient, stub: StubRunner) -> None:
    r = local.post("/start", json={"campaign": "c1", "plan": "smoke", "until_pass": 2, "aa": True})
    assert r.status_code == 200 and r.json()["campaign"] == "c1"
    assert stub.started[0] == (
        ("c1",),
        {
            "plan_name": "smoke",
            "stop_at": None,
            "passes": None,
            "allow_rebuilt": False,
            "aa": True,
            "baseline": None,
            "candidate": None,
            "until_pass": 2,
        },
    )
    stub.fail = ValueError("campaign 'c1' cannot be resumed")
    r = local.post("/start", json={"campaign": "c1"})
    assert r.status_code == 409 and "cannot be resumed" in r.json()["detail"]
    assert local.post("/start", json={}).status_code == 422
    stub._running = True
    assert local.post("/stop", json={"mode": "immediate"}).json()["stop_mode"] == "immediate"
    assert stub.stopped == ["immediate"]
    stub._running = True
    assert local.post("/stop", json={"mode": "soon"}).status_code == 422


def test_status_campaigns_plans(local: TestClient, stub: StubRunner) -> None:
    assert local.get("/status").json() == {"state": "idle", "campaign": None}
    make_campaign("c", trials=1)
    camps = local.get("/campaigns").json()
    assert [c["campaign"] for c in camps] == ["c"] and camps[0]["trials_complete"] > 0
    p = local.get("/plans/tiny").json()
    assert p["n_cases"] > 0 and "tiny" in p["available"] and p["plan"]["name"] == "tiny"
    assert local.get("/plans/nope").status_code == 404


def test_index_page(local: TestClient, stub: StubRunner) -> None:
    page = local.get("/").text
    assert "pgmbench: idle" in page and "/docs" in page and "overview</a>" not in page
    make_campaign("c", trials=1)
    (paths.RESULTS / "c" / "report.html").write_text("r", encoding="utf-8")
    (paths.RESULTS / "c" / "report-prelim.html").write_text("p", encoding="utf-8")
    (paths.RESULTS / "_overview").mkdir(parents=True)
    (paths.RESULTS / "_overview" / "ov.html").write_text("o", encoding="utf-8")
    stub._running, stub.campaign = True, "c"
    stub.status = lambda: {  # type: ignore[method-assign]
        "state": "running",
        "campaign": "c",
        "pass_total": 10,
        "pass_done": 4,
        "pass_idx": 1,
        "traceback": "Trace <b>",
    }
    page = local.get("/").text
    assert "40.0% of pass 2" in page and "analysis report" in page and "refresh preliminary" in page
    assert "preliminary report" in page and "overview</a>" in page and "Trace &lt;b&gt;" in page
    server.reports.job = {"campaign": "c"}
    server.reports.proc = FakePopen([])  # type: ignore[assignment]
    assert "report being generated" in local.get("/").text


def test_shutdown(local: TestClient, stub: StubRunner, monkeypatch: pytest.MonkeyPatch) -> None:
    exits: list[int] = []
    monkeypatch.setattr(server, "os", SimpleNamespace(_exit=exits.append))
    monkeypatch.setattr(
        server, "threading", SimpleNamespace(Thread=lambda target, daemon: SimpleNamespace(start=target))
    )
    stub._running = True
    assert local.post("/shutdown").json() == {"ok": True}
    assert stub.stopped == ["immediate"] and exits == [0]


# ------------------------------------------------------------------ reports and overviews
def test_report_pages(local: TestClient) -> None:
    assert local.get("/report/nope").status_code == 404
    assert local.get("/report/..%2F..%2Fx").status_code == 404
    make_campaign("c", trials=1)
    r = local.get("/report/c?metric=cycles")
    assert r.status_code == 404 and "--metric cycles" in r.json()["detail"]
    (paths.RESULTS / "c" / "report-cycles-prelim.html").write_text("<html>x</html>", encoding="utf-8")
    r = local.get("/report/c?metric=cycles&preliminary=true")
    assert r.status_code == 307 and r.headers["location"] == "/report/c/report-cycles-prelim.html"
    f = local.get("/report/c/report-cycles-prelim.html")
    assert f.status_code == 200 and f.text == "<html>x</html>" and "x-report-generated" in f.headers
    assert local.get("/report/c/results.sqlite").status_code == 404
    assert local.get("/report/c/report-details.html").status_code == 404


def test_report_refresh_jobs(local: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    make_campaign("c", trials=1)
    assert local.post("/report/nope/refresh").status_code == 404
    job = local.post("/report/c/refresh?metric=core").json()
    assert job["state"] == "running" and job["url"] == "/report/c?metric=core"
    p = FakePopen.instances[-1]
    assert p.args[-4:] == ["report", "c", "--metric", "core"] and p.kw["cwd"] == str(paths.ROOT)
    assert local.get("/report-job").json()["state"] == "running"
    # one job at a time
    r = local.post("/report/c/refresh?preliminary=true")
    assert r.status_code == 409
    assert local.post("/report/c/refresh?preliminary=true&redirect=true").headers["location"] == "/"
    p.rc = 1
    assert local.get("/report-job").json()["state"] == "failed"
    p.rc = 0
    (paths.RESULTS / "c" / "report-core.html").write_text("x", encoding="utf-8")
    done = local.get("/report-job").json()
    assert done["state"] == "done" and done["exit_code"] == 0 and "generated" in done
    # rate limit per (campaign, metric)
    r = local.post("/report/c/refresh?metric=core")
    assert r.status_code == 429 and int(r.headers["retry-after"]) > 0
    r = local.post("/report/c/refresh?redirect=true")
    assert r.status_code == 303 and r.headers["location"] == "/"
    assert FakePopen.instances[-1].args[-4:] == ["report", "c", "--metric", "wall"]


def test_report_job_idle_and_missing_file(local: TestClient) -> None:
    assert local.get("/report-job").json() == {"state": "idle"}
    make_campaign("c", trials=1)
    local.post("/report/c/refresh")
    FakePopen.instances[-1].rc = 0
    assert "generated" not in local.get("/report-job").json()  # no report file written


def test_overview_endpoints(local: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    assert local.get("/overview?html=false").json() == {}
    assert "none yet" in local.get("/overview").text
    assert local.get("/overview/bad!name").status_code == 404
    assert local.get("/overview/ov").status_code == 404
    assert local.post("/overview/ov/refresh").status_code == 404
    assert local.post("/overview/ov/refresh?campaigns=a%20b").status_code == 422
    job = local.post("/overview/ov/refresh?campaigns=a&campaigns=b&metric=cycles").json()
    assert job["campaigns"] == ["a", "b"] and job["url"] == "/report/_overview/ov-cycles.html"
    assert FakePopen.instances[-1].args[-7:] == ["overview", "a", "b", "--name", "ov", "--metric", "cycles"]
    d = paths.RESULTS / "_overview"
    (d / "ov.json").write_text(json.dumps({"campaigns": ["a", "b"]}), encoding="utf-8")
    (d / "broken.json").write_text("{", encoding="utf-8")
    (d / "ov.html").write_text("<p>ov</p>", encoding="utf-8")
    listing = local.get("/overview?html=false").json()
    assert listing["ov"]["campaigns"] == ["a", "b"] and listing["ov"]["generated"]
    assert local.get("/overview").headers["location"] == "/report/_overview/ov.html"  # a single overview
    (d / "two.json").write_text(json.dumps({"campaigns": ["c"]}), encoding="utf-8")
    assert "two</a>: c" in local.get("/overview").text
    assert local.get("/overview?html=false").json()["two"]["generated"] is None
    assert local.get("/overview/ov").headers["location"] == "/report/_overview/ov.html"
    assert local.get("/report/_overview/ov.html").text == "<p>ov</p>"
    assert local.get("/report/_overview/none.html").status_code == 404
    assert local.get("/report/_overview/x.txt").status_code == 404
    # busy (job running): the button redirects back, the API reports 409
    r = local.post("/overview/ov/refresh?redirect=true")
    assert r.status_code == 303 and r.headers["location"] == "/report/_overview/ov.html"
    assert local.post("/overview/ov/refresh").status_code == 409
    FakePopen.instances[-1].rc = 0
    r = local.post("/overview/ov/refresh?redirect=true")
    assert r.status_code == 303
    FakePopen.instances[-1].rc = 0
    s = local.get("/report-job").json()
    assert s["overview"] == "ov" and s["state"] == "done" and "generated" in s


def test_overview_view_triggers_refresh_when_stale(local: TestClient) -> None:
    make_campaign("a", trials=1)
    d = paths.RESULTS / "_overview"
    d.mkdir(parents=True)
    (d / "ov.json").write_text(json.dumps({"campaigns": ["a"]}), encoding="utf-8")
    page = d / "ov-core.html"
    page.write_text("x", encoding="utf-8")
    old = time.time() - 3600
    os.utime(page, (old, old))
    assert local.get("/report/_overview/ov-core.html").status_code == 200
    assert FakePopen.instances[-1].args[-5:] == ["a", "--name", "ov", "--metric", "core"]
    assert FakePopen.instances[-1].args[-2:] == ["--metric", "core"]
    n = len(FakePopen.instances)
    assert local.get("/report/_overview/ov-core.html").status_code == 200  # job busy: no second one
    assert len(FakePopen.instances) == n
    (d / "lonely.html").write_text("x", encoding="utf-8")  # no definition: nothing to refresh
    assert local.get("/report/_overview/lonely.html").status_code == 200
    assert len(FakePopen.instances) == n


def test_report_job_affinity(stub: StubRunner, monkeypatch: pytest.MonkeyPatch) -> None:
    pinned: list[list[int]] = []
    monkeypatch.setattr(server.psutil, "Process", lambda pid: SimpleNamespace(cpu_affinity=pinned.append))
    monkeypatch.setattr(server.sysinfo, "pick_benchmark_cpu", lambda: (2, [0, 1, 3]))
    make_campaign("c", trials=1)
    server.reports.start("c", "wall")
    assert pinned == [[0, 1, 3]]


# ------------------------------------------------------------------ serve()
def test_serve(stub: StubRunner, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    runs: list[tuple] = []
    threads: list[Any] = []
    monkeypatch.setattr(server, "uvicorn", SimpleNamespace(run=lambda app, **kw: runs.append(kw)))
    monkeypatch.setattr(
        server,
        "threading",
        SimpleNamespace(Thread=lambda target, daemon, name=None: SimpleNamespace(start=lambda: threads.append(target))),
    )
    server.serve("127.0.0.1", 9999, start="c", plan="smoke", stop_at="07:30", until_pass=1, exit_when_done=True)
    out = capsys.readouterr().out
    assert "http://127.0.0.1:9999/docs" in out and "started campaign 'c'" in out
    assert stub.started[0][1]["until_pass"] == 1
    assert runs == [{"host": "127.0.0.1", "port": 9999, "log_level": "warning", "access_log": False}]
    # the status.json / STOP-file monitor of the server's runner, then the exit watch
    assert len(threads) == 2 and threads[1] == server._exit_watch
    monitor = threads[0].__self__
    assert isinstance(monitor, server.Monitor) and monitor.runner is stub and monitor.mode == "serve"
    server.serve("0.0.0.0", 9998, aa=True)
    assert "read-only for other devices" in capsys.readouterr().out
    monkeypatch.setattr("socket.gethostbyname", _raise_oserror)
    server.serve("::", 9997)
    assert "<this machine's address>" in capsys.readouterr().out
    stub.fail = RuntimeError("busy")
    server.serve("127.0.0.1", 9996, start="c")
    assert "could not start: busy" in capsys.readouterr().out
    with pytest.raises(SystemExit) as e:
        server.serve("127.0.0.1", 9995, start="c", exit_when_done=True)
    assert e.value.code == 2


def _raise_oserror(*a: Any) -> str:
    raise OSError("no dns")


def test_exit_watch(stub: StubRunner, monkeypatch: pytest.MonkeyPatch) -> None:
    class Exited(Exception):
        pass

    def fake_exit(code: int) -> None:
        raise Exited(code)

    states = iter(["running", "finished"])
    stub.status = lambda: {"state": next(states)}  # type: ignore[method-assign]
    monkeypatch.setattr(server, "os", SimpleNamespace(_exit=fake_exit))
    monkeypatch.setattr(server, "time", SimpleNamespace(sleep=lambda s: None, time=time.time))
    with pytest.raises(Exited):
        server._exit_watch()


# ------------------------------------------------------------------ the real runner behind /start
def test_start_real_runner_with_fake_workers(tree, monkeypatch: pytest.MonkeyPatch) -> None:
    FakeWorker.script = Script()
    FakeWorker.instances = []
    monkeypatch.setattr(runner, "Worker", FakeWorker)
    monkeypatch.setattr(runner.sysinfo, "pick_benchmark_cpu", lambda: (2, [0, 1, 3]))
    monkeypatch.setattr(runner.sysinfo, "place_controller", lambda others: None)
    write_build_info("main")
    write_build_info("branch", sha="b" * 40)
    r = runner.Runner()
    monkeypatch.setattr(server, "runner", r)
    client = TestClient(server.app)
    write_plan(tree.root / "configs", "p", {"passes": 1})
    monkeypatch.setattr(paths, "CONFIGS", tree.root / "configs")
    # the API takes plan names in configs/ only, never a path
    assert (
        client.post("/start", json={"campaign": "c", "plan": str(tree.root / "configs" / "p.toml")}).status_code == 422
    )
    st = client.post("/start", json={"campaign": "c", "plan": "p"}).json()
    assert st["campaign"] == "c"
    assert r.thread is not None
    r.thread.join(30)
    assert client.get("/status").json()["state"] == "finished"
    assert client.post("/stop", json={}).status_code == 409
    assert client.get("/campaigns").json()[0]["trials_complete"] > 0
    assert Path(paths.RESULTS / "c" / "results.sqlite").exists()


# ------------------------------------------------------------------ security: names, Host, cross-site, headers
@pytest.mark.parametrize(
    "name",
    ["..", "a..b", "a/b", "a\\b", "\\\\host\\share", "//host/share", "C:x", "-rf", ".hidden", "a b", "é"],
)
def test_invalid_campaign_names(local: TestClient, stub: StubRunner, name: str) -> None:
    r = local.post("/start", json={"campaign": name, "plan": "smoke"})
    assert r.status_code == 422 and "invalid campaign name" in r.json()["detail"]
    assert stub.started == []  # rejected before the runner (or the file system) sees it


@pytest.mark.parametrize("plan", ["smoke.toml", "..\\x", "C:/plans/p", "\\\\host\\share\\p", "-p", "a.b"])
def test_invalid_plan_names(local: TestClient, stub: StubRunner, plan: str) -> None:
    r = local.post("/start", json={"campaign": "c", "plan": plan})
    assert r.status_code == 422 and "invalid plan name" in r.json()["detail"]
    assert stub.started == []


def test_names_checked_before_file_access(local: TestClient) -> None:
    assert local.get("/plans/a.b").status_code == 422
    assert local.get("/report/-x").status_code == 422
    assert local.get("/report/a..b/report.html").status_code == 422
    assert local.post("/report/-x/refresh").status_code == 422
    r = local.post("/overview/ov/refresh?campaigns=a&campaigns=..")
    assert r.status_code == 422 and "invalid campaign name '..'" in r.json()["detail"]
    assert FakePopen.instances == []
    assert server._check_name("v1.2-final_x") == "v1.2-final_x"


def test_overview_defs_skip_unservable_names(local: TestClient) -> None:
    d = paths.RESULTS / "_overview"
    d.mkdir(parents=True)
    (d / "ok.json").write_text(json.dumps({"campaigns": ["a"]}), encoding="utf-8")
    (d / "not.servable.json").write_text(json.dumps({"campaigns": ["a"]}), encoding="utf-8")
    assert server._overview_defs() == {"ok": ["a"]}


@pytest.mark.parametrize(
    ("host", "allowed"),
    [
        ("", True),  # HTTP/1.0 client without Host
        ("127.0.0.1:8000", True),
        ("192.168.1.20", True),
        ("[::1]:8000", True),
        ("[fe80::1]", True),
        ("localhost:8000", True),
        ("LOCALHOST", True),
        ("app.localhost", True),
        ("testserver", True),
        ("evil.example", False),
        ("evil.example:8000", False),
        ("localhost.evil.example", False),
        ("127.0.0.1.nip.io", False),
    ],
)
def test_host_allowed(host: str, allowed: bool) -> None:
    assert server._host_allowed(host) is allowed


def test_host_allowed_own_name_and_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(server.socket, "gethostname", lambda: "Bench-PC.corp.example")
    assert server._host_allowed("bench-pc:8000") and server._host_allowed("bench-pc.corp.example")
    assert not server._host_allowed("bench.example")
    monkeypatch.setenv("PGMBENCH_ALLOWED_HOSTS", " bench.example , ,Other.Example")
    assert server._host_allowed("bench.example:8765") and server._host_allowed("other.example")
    assert not server._host_allowed("third.example")


def test_unknown_host_is_refused(local: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    for method in ("GET", "POST"):
        r = local.request(method, "/status", headers={"Host": "evil.example"})
        assert r.status_code == 403 and "PGMBENCH_ALLOWED_HOSTS" in r.json()["detail"]
    monkeypatch.setenv("PGMBENCH_ALLOWED_HOSTS", "evil.example")
    assert local.get("/status", headers={"Host": "evil.example"}).status_code == 200


def test_cross_site_post_is_refused(local: TestClient, stub: StubRunner) -> None:
    for headers in (
        {"Origin": "http://evil.example"},
        {"Origin": "null"},  # sandboxed iframe / file: page
        {"Origin": "http://testserver:8765"},  # another port is another origin
        {"Sec-Fetch-Site": "cross-site"},
        {"Sec-Fetch-Site": "same-site"},
    ):
        r = local.post("/shutdown", headers=headers)
        assert r.status_code == 403 and r.json() == {"detail": "cross-site request refused"}, headers
    assert stub.stopped == []
    # same origin (the server's own forms / Swagger UI), a typed URL, or a non-browser client: passes (409: idle)
    for headers in (
        {"Origin": "http://testserver"},
        {"Origin": "HTTP://TestServer"},
        {"Sec-Fetch-Site": "same-origin"},
        {"Sec-Fetch-Site": "none"},
        {},
    ):
        assert local.post("/stop", json={}, headers=headers).status_code == 409, headers
    # reading cross-site is not a state change
    assert local.get("/status", headers={"Origin": "http://evil.example"}).status_code == 200


def test_cross_site_form_post_from_progress_page(local: TestClient) -> None:
    make_campaign("c", trials=1)
    r = local.post(
        "/report/c/refresh?redirect=true",
        headers={"Origin": "http://testserver", "Sec-Fetch-Site": "same-origin"},
    )
    assert r.status_code == 303 and len(FakePopen.instances) == 1
    r = local.post("/report/c/refresh?redirect=true", headers={"Origin": "http://evil.example"})
    assert r.status_code == 403 and len(FakePopen.instances) == 1


def test_security_headers(local: TestClient) -> None:
    for r in (local.get("/"), local.get("/status"), local.post("/stop", json={})):
        assert r.headers["x-frame-options"] == "DENY" and r.headers["x-content-type-options"] == "nosniff"


def test_shutdown_waits_for_the_runner(local: TestClient, stub: StubRunner, monkeypatch: pytest.MonkeyPatch) -> None:
    exits: list[int] = []
    sleeps: list[float] = []
    monkeypatch.setattr(server, "os", SimpleNamespace(_exit=exits.append))
    monkeypatch.setattr(
        server, "threading", SimpleNamespace(Thread=lambda target, daemon: SimpleNamespace(start=target))
    )
    still = iter([True, True, True, False])  # running before the stop, then for two more checks
    stub.running = lambda: next(still)  # type: ignore[method-assign]
    stub.stop = lambda mode="graceful": stub.stopped.append(mode)  # type: ignore[method-assign,assignment,return-value]
    monkeypatch.setattr(server, "time", SimpleNamespace(time=time.time, sleep=sleeps.append))
    assert local.post("/shutdown").json() == {"ok": True}
    assert stub.stopped == ["immediate"] and sleeps == [0.2, 0.2] and exits == [0]
