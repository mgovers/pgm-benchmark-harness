# SPDX-FileCopyrightText: Martijn Govers <martygovers@hotmail.com>
#
# SPDX-License-Identifier: MPL-2.0

"""REST control server.

``uv run pgmbench serve`` prints two URLs: the minimal progress page and the interactive API docs
(Swagger UI) where every endpoint has pre-filled example requests ("Try it out" -> edit -> "Execute").

The server is deliberately cheap: status is served from memory (no DB queries), the progress page
refreshes at most every 30 s, and the process runs off the benchmark core at below-normal priority.
"""

from __future__ import annotations

import datetime as dt
import html
import ipaddress
import json
import os
import re
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Annotated, Literal
from urllib.parse import urlsplit

import psutil
import uvicorn
from fastapi import Body, FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, RedirectResponse
from pydantic import BaseModel, Field

from pgmbench import paths, sysinfo
from pgmbench.headless import Monitor, describe_start, start_campaign
from pgmbench.plan import expand, load_plan
from pgmbench.runner import Runner, list_campaigns
from pgmbench.theme import THEME_BODY, THEME_CSS, THEME_HEAD

runner = Runner()
app = FastAPI(
    title="pgmbench",
    description="A/B runtime benchmark of power-grid-model `main` vs the checked-out branch. "
    "Start/resume with **POST /start**, stop with **POST /stop**, watch **GET /status** or the page at `/`.",
    version="0.1.0",
)
_exit_when_done = False

_LOCAL = {"127.0.0.1", "::1", "localhost", "testclient"}
_SAFE_METHODS = ("GET", "HEAD", "OPTIONS")
# campaign / plan / overview names: one plain path component (no separators, drive letters, UNC prefixes, '..'
# or a leading '-' that the report CLI would parse as an option)
_NAME_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]*")


def _check_name(name: str, what: str = "campaign", dots: bool = True) -> str:
    if not re.fullmatch(_NAME_RE if dots else r"[A-Za-z0-9][A-Za-z0-9_-]*", name) or ".." in name:
        raise HTTPException(422, f"invalid {what} name {name!r} (letters, digits, - _{' .' if dots else ''})")
    return name


def _host_allowed(host_header: str) -> bool:
    """DNS-rebinding guard: a web page on evil.example whose DNS name is re-pointed to 127.0.0.1 reaches this
    server same-origin, with ``Host: evil.example``. Accept only IP literals, localhost, this machine's own
    name (also as ``<name>.<domain>``) and the names in env PGMBENCH_ALLOWED_HOSTS (comma-separated)."""
    host = host_header.strip().lower()
    if not host:
        return True  # HTTP/1.0 client without Host: not a browser
    host = host[1:].split("]", 1)[0] if host.startswith("[") else host.rsplit(":", 1)[0] if ":" in host else host
    try:
        ipaddress.ip_address(host)
        return True
    except ValueError:
        pass
    if host in ("localhost", "testserver") or host.endswith(".localhost"):
        return True
    if host.split(".", 1)[0] == socket.gethostname().lower().split(".", 1)[0]:
        return True
    extra = os.environ.get("PGMBENCH_ALLOWED_HOSTS", "")
    return host in {h.strip().lower() for h in extra.split(",") if h.strip()}


def _cross_site(request) -> bool:
    """CSRF guard for state-changing requests: a page on another origin (any web site open in a browser on
    this machine) may POST to http://127.0.0.1:<port>/shutdown etc. Browsers send Origin with every POST
    (and Sec-Fetch-Site); the server's own pages (progress / overview buttons, Swagger UI) are same-origin.
    Non-browser clients (curl, Invoke-RestMethod, scripts) send neither and are not affected."""
    origin = request.headers.get("origin")
    if origin is not None:
        return origin == "null" or urlsplit(origin).netloc.lower() != request.headers.get("host", "").lower()
    return request.headers.get("sec-fetch-site", "same-origin") not in ("same-origin", "none")


@app.middleware("http")
async def _read_only_for_remote(request, call_next):
    """With --host 0.0.0.0 other devices can watch progress and reports, but only this machine may change
    anything: every non-GET request (start, stop, shutdown, other refreshes) from a non-loopback client gets a
    403. Exceptions, both bounded by the report job slot and its 5-minute limit: refreshing an existing
    overview (its stored campaign list) and the preliminary report of the running campaign.
    For every client: unknown Host names (DNS rebinding) and cross-site state-changing requests (CSRF) get a
    403 as well."""
    if not _host_allowed(request.headers.get("host", "")):
        return JSONResponse(
            {"detail": "unknown Host name (add it to env PGMBENCH_ALLOWED_HOSTS to allow it)"}, status_code=403
        )
    if request.method not in _SAFE_METHODS and _cross_site(request):
        return JSONResponse({"detail": "cross-site request refused"}, status_code=403)
    client = request.client.host if request.client else ""
    if request.method not in _SAFE_METHODS and client not in _LOCAL and not _remote_ok(request):
        return JSONResponse(
            {
                "detail": "read-only from other devices: start / stop / refresh only from the "
                "benchmark machine itself (except the overview refresh and the running "
                "campaign's preliminary report)"
            },
            status_code=403,
        )
    response = await call_next(request)
    response.headers.setdefault("X-Frame-Options", "DENY")  # no clickjacking of the POST buttons
    response.headers.setdefault("X-Content-Type-Options", "nosniff")
    return response


def _remote_ok(request) -> bool:
    if request.method != "POST":
        return False
    q = request.query_params
    if re.fullmatch(r"/overview/[A-Za-z0-9_.-]+/refresh", request.url.path):
        return "campaigns" not in q
    m = re.fullmatch(r"/report/([A-Za-z0-9_.-]+)/refresh", request.url.path)
    return bool(
        m
        and runner.running()
        and m.group(1) == runner.status().get("campaign")
        and q.get("preliminary", "").lower() in ("true", "1")
    )


REPORT_MIN_INTERVAL_S = 300  # at most one on-demand report per (campaign, metric) per 5 minutes


class ReportJobs:
    """On-demand report generation in a *separate* process (the `pgmbench report` CLI): below-normal priority
    from birth, moved off the benchmark core, read-only DB access. Never inside the server process, where pandas
    / plotly would compete for the GIL with the runner thread. At most one job at a time."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.proc: subprocess.Popen | None = None
        self.job: dict = {}
        self.last_start: dict[tuple[str, str], float] = {}

    def _running(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def state(self) -> dict:
        with self.lock:
            if not self.job:
                return {"state": "idle"}
            rc = self.proc.poll() if self.proc else None
            return {
                **self.job,
                "state": "running" if rc is None else ("done" if rc == 0 else "failed"),
                "exit_code": rc,
            }

    def start(self, campaign: str, metric: str, preliminary: bool = False) -> dict:
        return self._start_job(
            ("report", campaign, metric, preliminary),
            f"report for {campaign!r} ({metric})",
            ["report", campaign, "--metric", metric] + (["--preliminary"] if preliminary else []),
            paths.RESULTS / campaign / f"report-job-{metric}.log",
            {
                "campaign": campaign,
                "metric": metric,
                "preliminary": preliminary,
                "url": _report_url(campaign, metric, preliminary),
            },
        )

    def start_overview(self, name: str, campaigns: list[str], metric: str) -> dict:
        d = paths.RESULTS / "_overview"
        d.mkdir(parents=True, exist_ok=True)
        return self._start_job(
            ("overview", name, metric),
            f"overview {name!r} ({metric})",
            ["overview", *campaigns, "--name", name, "--metric", metric],
            d / f"{name}-job-{metric}.log",
            {"overview": name, "campaigns": campaigns, "metric": metric, "url": _overview_url(name, metric)},
        )

    def _start_job(self, key: tuple, what: str, args: list[str], log: Path, info: dict) -> dict:
        with self.lock:
            if self._running():
                raise HTTPException(409, f"a report job is already running: {self.job}")
            wait = self.last_start.get(key, 0) + REPORT_MIN_INTERVAL_S - time.time()
            if wait > 0:
                raise HTTPException(
                    429,
                    f"{what} was requested less than {REPORT_MIN_INTERVAL_S // 60} min ago; retry in {wait:.0f} s",
                    headers={"Retry-After": str(int(wait) + 1)},
                )
            flags = 0
            if sys.platform == "win32":
                flags = subprocess.BELOW_NORMAL_PRIORITY_CLASS | subprocess.CREATE_NO_WINDOW
            with log.open("w", encoding="utf-8") as fh:
                self.proc = subprocess.Popen(
                    [sys.executable, "-c", "from pgmbench.cli import main; main()", *args],
                    stdout=fh,
                    stderr=subprocess.STDOUT,
                    stdin=subprocess.DEVNULL,
                    cwd=str(paths.ROOT),
                    creationflags=flags,
                )
            try:  # off the benchmark core right away (the CLI also does this itself once imported)
                _, others = sysinfo.pick_benchmark_cpu()
                if others:
                    psutil.Process(self.proc.pid).cpu_affinity(others)
            except psutil.Error, OSError:
                pass
            self.last_start[key] = time.time()
            self.job = {
                **info,
                "pid": self.proc.pid,
                "started_at": dt.datetime.now().isoformat(timespec="seconds"),
                "log": str(log),
            }
            return {**self.job, "state": "running"}


reports = ReportJobs()


def _campaign_dir(campaign: str):
    _check_name(campaign)  # before any file system access (a UNC path would make Windows contact that host)
    d = (paths.RESULTS / campaign).resolve()
    if paths.RESULTS.resolve() not in d.parents or not (d / "results.sqlite").exists():
        raise HTTPException(404, f"no campaign {campaign!r}")
    return d


def _report_file(campaign: str, metric: str, preliminary: bool = False):
    suffix = ("" if metric == "wall" else f"-{metric}") + ("-prelim" if preliminary else "")
    return _campaign_dir(campaign) / f"report{suffix}.html"


def _overview_file(name: str, metric: str = "wall") -> Path:
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", name):
        raise HTTPException(404, f"invalid overview name {name!r}")
    return paths.RESULTS / "_overview" / f"{name}{'' if metric == 'wall' else '-' + metric}.html"


def _overview_url(name: str, metric: str = "wall") -> str:
    return f"/report/_overview/{_overview_file(name, metric).name}"


def _report_url(campaign: str, metric: str, preliminary: bool = False) -> str:
    return f"/report/{campaign}?metric={metric}" + ("&preliminary=true" if preliminary else "")


class StartRequest(BaseModel):
    campaign: str = Field(description="campaign name (results/<campaign>/); an existing campaign is resumed")
    plan: str | None = Field(None, description="plan in configs/ (required for a new campaign, optional on resume)")
    stop_at: str | None = Field(
        None,
        description="'07:30' (next occurrence), '+8h', '+90m', ISO datetime or 'never'; "
        "default: the plan's stop_at, if any",
    )
    passes: int | None = Field(None, description="override the plan's number of passes (0 = until stopped)")
    until_pass: int | None = Field(
        None,
        description="end this run after pass N (the campaign's plan is unchanged; "
        "resume later without it to continue): advance several campaigns pass by pass",
    )
    allow_rebuilt: bool = Field(False, description="resume even though the wheels changed (not apples-to-apples!)")
    aa: bool | None = Field(
        None,
        description="A/A control campaign: run the baseline build in both slots "
        "(new campaigns only; default: the plan's aa)",
    )
    baseline: str | None = Field(
        None,
        description="baseline variant (configs/variants.toml; new campaigns only; "
        "default: the plan's baseline, else 'main')",
    )
    candidate: str | None = Field(
        None, description="candidate variant (new campaigns only; default: the plan's candidate, else 'branch')"
    )


class StopRequest(BaseModel):
    mode: Literal["graceful", "immediate"] = Field(
        "graceful", description="graceful: finish the current trial; immediate: cancel and discard it"
    )


@app.get("/", response_class=HTMLResponse, summary="Minimal progress page")
def index() -> str:
    s = runner.status()
    rows = "".join(
        f"<tr><td>{html.escape(str(k))}</td><td>{html.escape(str(v))}</td></tr>"
        for k, v in s.items()
        if k not in ("traceback",)
    )
    pct = ""
    if s.get("pass_total"):
        pct = f"{100 * s.get('pass_done', 0) / s['pass_total']:.1f}% of pass {s.get('pass_idx', 0) + 1}"
    tb = f"<pre>{html.escape(s['traceback'])}</pre>" if s.get("traceback") else ""
    camp = s.get("campaign")
    report_link = ""
    if camp:
        f = paths.RESULTS / camp / "report.html"
        c = html.escape(camp)
        if f.exists():
            age = (time.time() - f.stat().st_mtime) / 60
            report_link = f' &middot; <a href="/report/{c}">analysis report</a> ({age:.0f} min old)'
        if reports.state().get("state") == "running":
            report_link += " &middot; report being generated..."
        else:  # plain forms, so the page can POST without Swagger
            report_link += (
                f' <form method="post" action="/report/{c}/refresh?redirect=true" '
                'style="display:inline"><button>refresh report</button></form>'
            )
            if runner.running():  # also allowed from other devices
                report_link += (
                    f' <form method="post" action="/report/{c}/refresh?preliminary=true&redirect=true"'
                    ' style="display:inline"><button>refresh preliminary</button></form>'
                )
        fp = paths.RESULTS / camp / "report-prelim.html"
        if fp.exists():
            report_link += (
                f' &middot; <a href="/report/{c}?preliminary=true">preliminary report</a> '
                f"({(time.time() - fp.stat().st_mtime) / 60:.0f} min old)"
            )

    return f"""<!doctype html><html><head><meta charset="utf-8"><meta http-equiv="refresh" content="30">
<title>pgmbench: {html.escape(str(s.get("state")))}</title>
<style>{THEME_CSS}
body{{font:14px system-ui;margin:2em;max-width:60em}}td{{padding:2px 10px;border-bottom:1px solid var(--line);
vertical-align:top}}td:first-child{{color:var(--muted)}}</style>{THEME_HEAD}</head><body>
<h2>pgmbench: {html.escape(str(s.get("state")))} {html.escape(pct)}</h2>
<p><a href="/docs">API (start / stop / resume)</a> &middot; <a href="/status">status JSON</a> &middot;
<a href="/campaigns">campaigns</a>{report_link}{' &middot; <a href="/overview">overview</a>' if any((paths.RESULTS / "_overview").glob("*.html")) else ""} &middot; refreshes every 30 s</p>
<table>{rows}</table>{tb}{THEME_BODY}</body></html>"""


@app.get("/status", summary="Current runner status (served from memory)")
def status() -> dict:
    return runner.status()


@app.post("/start", summary="Start a new campaign or resume an existing one")
def start(
    req: Annotated[
        StartRequest,
        Body(
            openapi_examples={
                "smoke (quick, small grids)": {"value": {"campaign": "smoke-1", "plan": "smoke", "stop_at": None}},
                "overnight": {
                    "value": {"campaign": "overnight-1", "plan": "overnight", "stop_at": "07:30", "passes": 0}
                },
                "resume overnight next evening": {"value": {"campaign": "overnight-1", "stop_at": "07:30"}},
                "A/A control (main vs main)": {"value": {"campaign": "smoke-aa-1", "plan": "smoke", "aa": True}},
                "Other toolchain (WSL gcc: main vs branch)": {
                    "value": {
                        "campaign": "gcc-smoke-1",
                        "plan": "smoke",
                        "baseline": "main-gcc",
                        "candidate": "branch-gcc",
                    }
                },
                "Same commit, two compilers (MSVC vs clang-cl)": {
                    "value": {
                        "campaign": "msvc-vs-clangcl-1",
                        "plan": "smoke",
                        "baseline": "main",
                        "candidate": "main-clangcl",
                    }
                },
            }
        ),
    ],
) -> dict:
    _check_name(req.campaign)
    if req.plan is not None:  # a plan *name* in configs/ (the CLI also takes a path; the API does not)
        _check_name(req.plan, "plan", dots=False)
    try:
        return start_campaign(
            runner,
            req.campaign,
            plan_name=req.plan,
            stop_at=req.stop_at,
            passes=req.passes,
            allow_rebuilt=req.allow_rebuilt,
            aa=req.aa,
            baseline=req.baseline,
            candidate=req.candidate,
            until_pass=req.until_pass,
        )
    except (RuntimeError, ValueError, FileNotFoundError) as e:
        raise HTTPException(409, str(e)) from e


@app.post("/stop", summary="Stop the running campaign (it can be resumed later with /start)")
def stop(
    req: Annotated[
        StopRequest,
        Body(
            openapi_examples={
                "graceful (finish current trial)": {"value": {"mode": "graceful"}},
                "immediate (cancel current trial)": {"value": {"mode": "immediate"}},
            }
        ),
    ],
) -> dict:
    if not runner.running():
        raise HTTPException(409, "nothing is running")
    return runner.stop(req.mode)


@app.get("/campaigns", summary="List campaigns with progress counters")
def campaigns() -> list[dict]:
    return list_campaigns()


@app.get("/plans/{plan}", summary="Dry run: number of cases a plan expands to")
def plan_info(plan: str) -> dict:
    _check_name(plan, "plan", dots=False)
    try:
        p = load_plan(plan)
    except FileNotFoundError as e:
        raise HTTPException(404, str(e)) from e
    cases = expand(p)
    return {
        "plan": p.raw.get("plan"),
        "dims": p.dims,
        "n_cases": len(cases),
        "available": sorted(x.stem for x in paths.CONFIGS.glob("*.toml")),
    }


@app.get("/report/{campaign}", summary="Latest generated analysis report (refresh: POST /report/{campaign}/refresh)")
def report(campaign: str, metric: Literal["wall", "cycles", "core"] = "wall", preliminary: bool = False):
    f = _report_file(campaign, metric, preliminary)
    if not f.exists():
        raise HTTPException(
            404,
            f"no {metric} report for {campaign!r} yet: POST /report/{campaign}/refresh"
            f"?metric={metric}, or run: uv run pgmbench report {campaign} --metric {metric}",
        )
    # redirect to the file URL, so the report's relative link to its details page resolves
    return RedirectResponse(f"/report/{campaign}/{f.name}", status_code=307)


@app.get("/report/_overview/{fname}", summary="A combined overview of several campaigns (pgmbench overview)")
def overview_file(fname: str):
    if not re.fullmatch(r"[A-Za-z0-9_.-]+\.html", fname):
        raise HTTPException(404, "not an overview page")
    f = paths.RESULTS / "_overview" / fname
    if not f.exists():
        raise HTTPException(404, f"no overview {fname!r}: uv run pgmbench overview <campaigns...> --name <name>")
    _refresh_if_stale(f)
    return FileResponse(f, media_type="text/html")


def _refresh_if_stale(f: Path) -> None:
    """An overview is a snapshot; viewing it starts a background refresh once any of its campaigns' data is
    newer (a campaign started, a pass ran on). Bounded by the job slot and the 5-minute limit; the viewer sees
    the current snapshot and gets the new one on the next reload."""
    m = re.fullmatch(r"(.+?)(?:-(cycles|core))?\.html", f.name)
    camps = _overview_defs().get(m.group(1)) if m else None
    if not camps:
        return
    assert m is not None  # camps is only set when m matched
    newest = max((g.stat().st_mtime for c in camps for g in (paths.RESULTS / c).glob("results.sqlite*")), default=0.0)
    if newest > f.stat().st_mtime + 60:
        try:
            reports.start_overview(m.group(1), camps, m.group(2) or "wall")
        except HTTPException:  # another job running, or refreshed recently
            pass


def _overview_defs() -> dict[str, list[str]]:
    d = paths.RESULTS / "_overview"
    out = {}
    for f in sorted(d.glob("*.json")) if d.exists() else []:
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", f.stem):  # not servable (see _overview_file)
            continue
        try:
            out[f.stem] = json.loads(f.read_text(encoding="utf-8")).get("campaigns", [])
        except OSError, ValueError:
            pass
    return out


@app.get("/overview", summary="List of combined overviews (name -> campaigns, url)")
def overviews(html_page: bool = Query(True, alias="html", description="HTML page (false: JSON)")):
    defs = _overview_defs()
    if not html_page:
        return {
            n: {
                "campaigns": c,
                "url": _overview_url(n),
                "generated": (
                    dt.datetime.fromtimestamp(_overview_file(n).stat().st_mtime).isoformat(timespec="seconds")
                    if _overview_file(n).exists()
                    else None
                ),
            }
            for n, c in defs.items()
        }
    if len(defs) == 1:
        return RedirectResponse(_overview_url(next(iter(defs))), status_code=307)
    items = "".join(
        f'<li><a href="{_overview_url(n)}">{html.escape(n)}</a>: {html.escape(", ".join(map(str, c)))}</li>'
        for n, c in defs.items()
    )
    return HTMLResponse(f"<h1>overviews</h1><ul>{items or '<li>none yet</li>'}</ul>")


@app.get("/overview/{name}", summary="Latest generated combined overview (refresh: POST /overview/{name}/refresh)")
def overview(name: str, metric: Literal["wall", "cycles", "core"] = "wall"):
    f = _overview_file(name, metric)
    if not f.exists():
        raise HTTPException(404, f"no overview {name!r} ({metric}) yet: POST /overview/{name}/refresh")
    return RedirectResponse(_overview_url(name, metric), status_code=307)


@app.post("/overview/{name}/refresh", summary="Generate a combined overview in a low-priority background process")
def overview_refresh(
    name: str,
    campaigns: Annotated[
        list[str] | None, Query(description="campaigns in display order; default: the overview's existing list")
    ] = None,
    metric: Literal["wall", "cycles", "core"] = "wall",
    redirect: bool = False,
):
    """Starts `pgmbench overview <campaigns> --name <name>` as a separate process (below-normal priority, off
    the benchmark core). It reads each campaign's database and computes its at-a-glance numbers (final where
    cases have 3 trials, else preliminary); it does not regenerate the campaigns' own reports. Without
    `campaigns` the existing definition is reused (every `pgmbench report <campaign>` also refreshes the
    overviews that include it). Same job slot and limits as the report refresh; poll GET /report-job."""
    _overview_file(name, metric)  # validates the name
    camps = campaigns or _overview_defs().get(name)
    if not camps:
        raise HTTPException(
            404, f"no overview {name!r} yet: pass the campaigns, e.g. ?campaigns=ctl-msvc-1&campaigns=ctl-gcc-1"
        )
    for c in camps:
        _check_name(c)
    try:
        job = reports.start_overview(name, camps, metric)
    except HTTPException:
        if redirect:  # the button on the overview page: back to it (busy / refreshed recently)
            return RedirectResponse(_overview_url(name, metric), status_code=303)
        raise
    return RedirectResponse(_overview_url(name, metric), status_code=303) if redirect else job


@app.get("/report/{campaign}/{fname}", summary="A report page by file name (summary or details)")
def report_file(campaign: str, fname: str):
    if not re.fullmatch(r"report(-[a-z]+)*\.html", fname):
        raise HTTPException(404, "not a report page")
    f = _campaign_dir(campaign) / fname
    if not f.exists():
        raise HTTPException(404, f"{fname} does not exist for {campaign!r} (yet)")
    generated = dt.datetime.fromtimestamp(f.stat().st_mtime).isoformat(timespec="seconds")
    return FileResponse(f, media_type="text/html", headers={"X-Report-Generated": generated})


@app.post("/report/{campaign}/refresh", summary="Generate a fresh report in a low-priority background process")
def report_refresh(
    campaign: str, metric: Literal["wall", "cycles", "core"] = "wall", preliminary: bool = False, redirect: bool = False
):
    """Starts `pgmbench report <campaign> --metric <metric>` as a separate process: below-normal priority, off
    the benchmark core, read-only on the database. Takes seconds to a minute depending on the amount of data.
    The measurements see at most a little extra noise (shared cache / memory bandwidth), equally for both
    variants. One job at a time (409 otherwise), at most once per 5 minutes per campaign and metric (429).
    Poll GET /report-job, then open its url."""
    _campaign_dir(campaign)
    try:
        job = reports.start(campaign, metric, preliminary)
    except HTTPException:
        if redirect:  # from the progress page: go back, the page shows the job state
            return RedirectResponse("/", status_code=303)
        raise
    return RedirectResponse("/", status_code=303) if redirect else job


@app.get("/report-job", summary="State of the last on-demand report job")
def report_job() -> dict:
    s = reports.state()
    if s.get("state") in ("done", "failed"):
        try:
            f = (
                _overview_file(s["overview"], s["metric"])
                if "overview" in s
                else _report_file(s["campaign"], s["metric"], s.get("preliminary", False))
            )
            s["generated"] = dt.datetime.fromtimestamp(f.stat().st_mtime).isoformat(timespec="seconds")
        except OSError, HTTPException:
            pass
    return s


@app.post("/shutdown", summary="Stop immediately (if running) and exit the server")
def shutdown() -> dict:
    if runner.running():
        runner.stop("immediate")

    def _exit():
        deadline = time.time() + 30
        while runner.running() and time.time() < deadline:
            time.sleep(0.2)
        os._exit(0)

    threading.Thread(target=_exit, daemon=True).start()
    return {"ok": True}


def _exit_watch():
    while True:
        time.sleep(2)
        if runner.status().get("state") in ("finished", "stopped", "error") and not runner.running():
            time.sleep(1)
            os._exit(0)


def serve(
    host: str,
    port: int,
    start: str | None = None,
    plan: str | None = None,
    stop_at: str | None = None,
    aa: bool | None = None,
    baseline: str | None = None,
    candidate: str | None = None,
    exit_when_done: bool = False,
    until_pass: int | None = None,
) -> None:
    base = f"http://{'127.0.0.1' if host in ('0.0.0.0', '::') else host}:{port}"
    print(f"\n  progress page : {base}/\n  API (Swagger) : {base}/docs\n  status JSON   : {base}/status\n", flush=True)
    if host not in ("127.0.0.1", "localhost", "::1"):
        try:
            ip = socket.gethostbyname(socket.gethostname())
        except OSError:
            ip = "<this machine's address>"
        print(f"  on the network: http://{ip}:{port}/  (read-only for other devices)\n", flush=True)
    if start:
        try:
            st = start_campaign(
                runner,
                start,
                plan_name=plan,
                stop_at=stop_at,
                aa=aa,
                baseline=baseline,
                candidate=candidate,
                until_pass=until_pass,
            )
            print(
                f"  {describe_start(st, start, plan, aa)}\n"
                "  stop: POST /stop (see /docs), pgmbench stop <campaign>, or Ctrl+C (the running trial is "
                "discarded)\n",
                flush=True,
            )
        except (RuntimeError, ValueError, FileNotFoundError) as e:
            print(f"  could not start: {e}\n", flush=True)
            if exit_when_done:
                raise SystemExit(2) from e
    # results/<campaign>/status.json + results/<campaign>/STOP, as in `pgmbench run` (see headless.py)
    threading.Thread(target=Monitor(runner, "serve").run_forever, name="monitor", daemon=True).start()
    if exit_when_done:
        threading.Thread(target=_exit_watch, daemon=True).start()
    uvicorn.run(app, host=host, port=port, log_level="warning", access_log=False)
