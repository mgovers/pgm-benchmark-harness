"""REST control server.

``uv run pgmbench serve`` prints two URLs: the minimal progress page and the interactive API docs
(Swagger UI) where every endpoint has pre-filled example requests ("Try it out" -> edit -> "Execute").

The server is deliberately cheap: status is served from memory (no DB queries), the progress page
refreshes at most every 30 s, and the process runs off the benchmark core at below-normal priority.
"""

from __future__ import annotations

import html
import os
import threading
import time
from typing import Literal

import uvicorn
from fastapi import Body, FastAPI, HTTPException
from fastapi.responses import FileResponse, HTMLResponse
from pydantic import BaseModel, Field

from pgmbench import paths
from pgmbench.plan import expand, load_plan
from pgmbench.runner import Runner, list_campaigns

runner = Runner()
app = FastAPI(
    title="pgmbench",
    description="A/B runtime benchmark of power-grid-model `main` vs the checked-out branch. "
    "Start/resume with **POST /start**, stop with **POST /stop**, watch **GET /status** or the page at `/`.",
    version="0.1.0",
)
_exit_when_done = False


class StartRequest(BaseModel):
    campaign: str = Field(description="campaign name (results/<campaign>/); an existing campaign is resumed")
    plan: str | None = Field(None, description="plan in configs/ (required for a new campaign, optional on resume)")
    stop_at: str | None = Field(None, description="'07:30' (next occurrence), '+8h', '+90m', ISO datetime or 'never'; "
                                "default: the plan's stop_at, if any")
    passes: int | None = Field(None, description="override the plan's number of passes (0 = until stopped)")
    allow_rebuilt: bool = Field(False, description="resume even though the wheels changed (not apples-to-apples!)")
    aa: bool | None = Field(None, description="A/A control campaign: run the main build in both slots "
                            "(new campaigns only; default: the plan's aa)")


class StopRequest(BaseModel):
    mode: Literal["graceful", "immediate"] = Field(
        "graceful", description="graceful: finish the current trial; immediate: cancel and discard it")


@app.get("/", response_class=HTMLResponse, summary="Minimal progress page")
def index() -> str:
    s = runner.status()
    rows = "".join(f"<tr><td>{html.escape(str(k))}</td><td>{html.escape(str(v))}</td></tr>"
                   for k, v in s.items() if k not in ("traceback",))
    pct = ""
    if s.get("pass_total"):
        pct = f"{100 * s.get('pass_done', 0) / s['pass_total']:.1f}% of pass {s.get('pass_idx', 0) + 1}"
    tb = f"<pre>{html.escape(s['traceback'])}</pre>" if s.get("traceback") else ""
    camp = s.get("campaign")
    report_link = ""
    if camp and (paths.RESULTS / camp / "report.html").exists():
        report_link = f' &middot; <a href="/report/{html.escape(camp)}">analysis report</a>'

    return f"""<!doctype html><html><head><meta charset="utf-8"><meta http-equiv="refresh" content="30">
<title>pgmbench: {html.escape(str(s.get('state')))}</title>
<style>body{{font:14px system-ui;margin:2em;max-width:60em}}td{{padding:2px 10px;border-bottom:1px solid #ddd;
vertical-align:top}}td:first-child{{color:#666}}</style></head><body>
<h2>pgmbench: {html.escape(str(s.get('state')))} {html.escape(pct)}</h2>
<p><a href="/docs">API (start / stop / resume)</a> &middot; <a href="/status">status JSON</a> &middot;
<a href="/campaigns">campaigns</a>{report_link} &middot; refreshes every 30 s</p>
<table>{rows}</table>{tb}</body></html>"""


@app.get("/status", summary="Current runner status (served from memory)")
def status() -> dict:
    return runner.status()


@app.post("/start", summary="Start a new campaign or resume an existing one")
def start(req: StartRequest = Body(openapi_examples={
    "smoke (quick, small grids)": {"value": {"campaign": "smoke-1", "plan": "smoke", "stop_at": None}},
    "overnight": {"value": {"campaign": "overnight-1", "plan": "overnight", "stop_at": "07:30", "passes": 0}},
    "resume overnight next evening": {"value": {"campaign": "overnight-1", "stop_at": "07:30"}},
    "A/A control (main vs main)": {"value": {"campaign": "smoke-aa-1", "plan": "smoke", "aa": True}},
})) -> dict:
    try:
        return runner.start(req.campaign, req.plan, req.stop_at, req.passes, req.allow_rebuilt, req.aa)
    except (RuntimeError, ValueError, FileNotFoundError) as e:
        raise HTTPException(409, str(e)) from e


@app.post("/stop", summary="Stop the running campaign (it can be resumed later with /start)")
def stop(req: StopRequest = Body(openapi_examples={
    "graceful (finish current trial)": {"value": {"mode": "graceful"}},
    "immediate (cancel current trial)": {"value": {"mode": "immediate"}},
})) -> dict:
    if not runner.running():
        raise HTTPException(409, "nothing is running")
    return runner.stop(req.mode)


@app.get("/campaigns", summary="List campaigns with progress counters")
def campaigns() -> list[dict]:
    return list_campaigns()


@app.get("/plans/{plan}", summary="Dry run: number of cases a plan expands to")
def plan_info(plan: str) -> dict:
    try:
        p = load_plan(plan)
    except FileNotFoundError as e:
        raise HTTPException(404, str(e)) from e
    cases = expand(p)
    return {"plan": p.raw.get("plan"), "dims": p.dims, "n_cases": len(cases),
            "available": sorted(x.stem for x in paths.CONFIGS.glob("*.toml"))}


@app.get("/report/{campaign}", summary="Latest analysis report (generate with `uv run pgmbench report <campaign>`)")
def report(campaign: str, metric: Literal["wall", "cycles", "core"] = "wall"):
    f = (paths.RESULTS / campaign / ("report.html" if metric == "wall" else f"report-{metric}.html")).resolve()
    if paths.RESULTS.resolve() not in f.parents or not f.exists():
        raise HTTPException(404, f"no report for {campaign!r}; run: uv run pgmbench report {campaign} --watch 30")
    return FileResponse(f, media_type="text/html")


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


def serve(host: str, port: int, start: str | None = None, plan: str | None = None, stop_at: str | None = None,
          aa: bool | None = None,
          exit_when_done: bool = False) -> None:
    base = f"http://{host}:{port}"
    print(f"\n  progress page : {base}/\n  API (Swagger) : {base}/docs\n  status JSON   : {base}/status\n", flush=True)
    if start:
        try:
            st = runner.start(start, plan, stop_at, aa=aa)
            print(f"  started {'A/A control ' if st.get('aa') or aa else ''}campaign {start!r} (plan {plan!r}), stop at: {st.get('stop_at') or 'never'}\n"
                  "  stop: POST /stop (see /docs) or Ctrl+C (the running trial is discarded)\n", flush=True)
        except (RuntimeError, ValueError, FileNotFoundError) as e:
            print(f"  could not start: {e}\n", flush=True)
            if exit_when_done:
                raise SystemExit(2) from e
    if exit_when_done:
        threading.Thread(target=_exit_watch, daemon=True).start()
    uvicorn.run(app, host=host, port=port, log_level="warning", access_log=False)
