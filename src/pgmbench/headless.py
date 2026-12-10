# SPDX-FileCopyrightText: Martijn Govers <martygovers@hotmail.com>
#
# SPDX-License-Identifier: MPL-2.0

"""Port-free campaign control, for machines where nothing may listen on a port.

``uv run pgmbench run <campaign> ...`` runs a campaign in the foreground, like ``serve --start ...
--exit-when-done`` but without the server. Both modes share the files below, so a campaign can be watched and
stopped from another shell without any network access:

* ``results/<campaign>/status.json``: the runner status (the same dict as GET /status), rewritten atomically
  every few seconds while the campaign runs and once when it ends. ``pgmbench status <campaign>`` shows it.
* ``results/<campaign>/STOP``: stop request, written by ``pgmbench stop <campaign> [--immediate]``; content
  ``graceful`` (default: finish the current trial) or ``immediate`` (cancel and discard it). It is removed once
  acted upon, and a stale one is removed when a run starts. ``results/STOP`` remains the chain scripts' flag
  ("do not start the next campaign") and does not stop a running campaign.

Ctrl+C in ``pgmbench run``: the first one stops gracefully, the second immediately, a third exits without
waiting. The workers run in their own process group / session, so the console's Ctrl+C does not reach them.
"""

from __future__ import annotations

import json
import os
import signal
import time
from collections.abc import Callable
from pathlib import Path

import psutil

from pgmbench import paths
from pgmbench.plan import plan_from_raw
from pgmbench.runner import Runner, list_campaigns
from pgmbench.store import Store

STATUS_FILE = "status.json"
STOP_FILE = "STOP"
LIVE_STATES = ("starting", "running", "stopping")
STATUS_EVERY_S = 10.0  # status.json refresh interval while running
STALE_AFTER_S = 120.0  # status.json older than this (while 'running') = the writing process is gone


def status_path(campaign: str) -> Path:
    return paths.RESULTS / campaign / STATUS_FILE


def stop_path(campaign: str) -> Path:
    return paths.RESULTS / campaign / STOP_FILE


def start_campaign(runner: Runner, campaign: str, **kwargs) -> dict:
    """runner.start(), after removing a stop file left over from an earlier run (it would stop this one)."""
    try:
        stop_path(campaign).unlink(missing_ok=True)
    except OSError:
        pass
    return runner.start(campaign, **kwargs)


def describe_start(st: dict, campaign: str, plan: str | None, aa: bool | None) -> str:
    kind = "A/A control " if st.get("aa") or aa else ""
    what = f"plan {plan!r}" if plan else "its frozen plan"
    return f"started {kind}campaign {campaign!r} ({what}), stop at: {st.get('stop_at') or 'never'}"


def write_status(campaign: str, status: dict, mode: str) -> bool:
    """Atomic (temp file + rename): a reader never sees a half-written file. False if it could not be written
    (e.g. on Windows while another process has the file open: the next tick retries)."""
    f = status_path(campaign)
    if not f.parent.is_dir():
        return False
    tmp = f.with_name(f".{f.name}.{os.getpid()}.tmp")
    data = {**status, "mode": mode, "pid": os.getpid(), "updated": time.time()}
    try:
        tmp.write_text(json.dumps(data, indent=1, default=str), encoding="utf-8")
        os.replace(tmp, f)
        return True
    except OSError:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        return False


def read_status(campaign: str) -> dict | None:
    """The last status.json, with ``live``: True if its process is still running the campaign."""
    try:
        s = json.loads(status_path(campaign).read_text(encoding="utf-8"))
    except OSError, ValueError:
        return None
    fresh = time.time() - float(s.get("updated", 0)) < STALE_AFTER_S
    s["live"] = bool(s.get("state") in LIVE_STATES and fresh and psutil.pid_exists(int(s.get("pid", 0))))
    return s


def request_stop(campaign: str, immediate: bool = False) -> Path:
    f = stop_path(campaign)
    tmp = f.with_name(f".{f.name}.{os.getpid()}.tmp")  # atomic: the watcher never reads a half-written mode
    tmp.write_text("immediate" if immediate else "graceful", encoding="utf-8")
    os.replace(tmp, f)
    return f


class Monitor:
    """Watches a Runner from the outside: writes status.json and acts on the stop file. ``tick()`` is cheap
    (one stat while nothing changes); `pgmbench run` calls it from its main loop, `serve` from a thread."""

    def __init__(self, runner: Runner, mode: str, log: Callable[[str], None] = print):
        self.runner = runner
        self.mode = mode
        self.log = log
        self._written: tuple | None = None  # (campaign, state, session) of the last write
        self._next_write = 0.0

    def tick(self) -> None:
        s = self.runner.status()
        camp = s.get("campaign")
        if not camp:
            return
        if self.runner.running():
            self._check_stop(camp)
        key = (camp, s.get("state"), s.get("session"))
        due = s.get("state") in LIVE_STATES and time.monotonic() >= self._next_write
        if (key != self._written or due) and write_status(camp, s, self.mode):
            self._written = key
            self._next_write = time.monotonic() + STATUS_EVERY_S

    def _check_stop(self, campaign: str) -> None:
        f = stop_path(campaign)
        if not f.exists():
            return
        try:
            mode = f.read_text(encoding="utf-8").strip().lower()
            f.unlink()
        except OSError:
            return  # being written / locked: next tick
        mode = "immediate" if mode == "immediate" else "graceful"
        if self.runner.stop_mode != "immediate" and self.runner.stop_mode != mode:
            self.log(f"[{time.strftime('%H:%M:%S')}] {f}: {mode} stop requested")
            self.runner.stop(mode)

    def run_forever(self, interval: float = 1.0) -> None:
        while True:
            try:
                self.tick()
            except Exception:  # noqa: BLE001, S110 - monitoring must never take the server down
                pass
            time.sleep(interval)


def progress_line(s: dict) -> str:
    parts = [f"[{time.strftime('%H:%M:%S')}] {s.get('campaign', '?')}: {s.get('state')}"]
    if s.get("pass_total") and s.get("state") in LIVE_STATES:
        done, total = s.get("pass_done", 0), s["pass_total"]
        phase = "adaptive round" if s.get("phase") == "adaptive" else "pass"
        of = "" if s.get("phase") == "adaptive" else f"/{s.get('passes', '?')}"
        parts.append(f"{phase} {s.get('pass_idx', 0) + 1}{of}: {done}/{total} ({100 * done / total:.0f}%)")
    if "trials_complete" in s:
        parts.append(f"trials {s['trials_complete']} ok / {s.get('trials_error', 0)} error")
    if s.get("current") and s.get("state") == "running":
        parts.append(f"now {s['current']} ({s.get('current_trial_seconds', 0):.0f} s)")
    if s.get("end_reason"):
        parts.append(f"end: {s['end_reason']}")
    return "  ".join(parts)


def campaign_status(campaign: str) -> dict:
    """What GET /status and /campaigns tell about a campaign, read from its database (read-only, safe next to a
    running campaign) plus the live status.json if a run is active."""
    db = paths.RESULTS / campaign / "results.sqlite"
    if not db.exists():
        raise FileNotFoundError(f"no campaign {campaign!r} in {paths.RESULTS}")
    store = Store(db, read_only=True)
    try:
        raw = store.get_meta("plan")
        plan = plan_from_raw(raw) if raw else None
        per_pass: dict[int, dict[str, int]] = {}
        for p, st, n in store.db.execute("SELECT pass_idx, status, COUNT(*) FROM trials GROUP BY 1, 2"):
            per_pass.setdefault(p + 1, {})[st] = n
        cols = ("session", "started_at", "ended_at", "end_reason", "stop_at")
        sessions = [
            dict(zip(cols, r, strict=True))
            for r in store.db.execute(
                "SELECT session_id, started_at, ended_at, end_reason, stop_at FROM sessions ORDER BY session_id DESC"
            )
        ]
        out = {
            "campaign": campaign,
            "plan": plan.name if plan else None,
            "passes": (("unlimited" if plan.unlimited else plan.passes) if plan else None),
            "adaptive": plan.adaptive if plan else None,
            "aa": plan.aa if plan else None,
            "slots": plan.slot_envs if plan else None,
            "created_at": store.get_meta("created_at"),
            **store.counts(),
            "trials_per_pass": per_pass,
            "sessions": sessions,
        }
    finally:
        store.close()
    out["live"] = read_status(campaign)
    return out


def show_status(campaign: str | None, as_json: bool = False) -> int:
    names = [campaign] if campaign else [c["campaign"] for c in list_campaigns()]
    try:
        rows = [campaign_status(c) for c in names]
    except FileNotFoundError as e:
        print(e)
        return 1
    if as_json:
        print(json.dumps(rows[0] if campaign else rows, indent=1, default=str))
        return 0
    for r in rows:
        last = r["sessions"][0] if r["sessions"] else {}
        live = r["live"] if r["live"] and r["live"]["live"] else None
        slots = " vs ".join(f"{k}={v}" for k, v in (r["slots"] or {}).items())
        print(
            f"{r['campaign']}: plan {r['plan']} ({r['passes']} passes{', adaptive' if r['adaptive'] else ''}), {slots}"
        )
        print(
            f"  {r['cases']} cases, {r['pruned']} pruned; trials {r['trials_complete']} complete / "
            f"{r['trials_error']} error; per pass: "
            + (", ".join(f"{p}: {sum(d.values())}" for p, d in sorted(r["trials_per_pass"].items())) or "-")
        )
        if live:
            print(f"  RUNNING ({live.get('mode')}, pid {live.get('pid')}): {progress_line(live)}")
        elif last:
            print(
                f"  last session #{last['session']} {last['started_at']} .. {last['ended_at'] or '?'}: "
                f"{last['end_reason'] or '(no end reason: killed?)'}"
            )
        if campaign:
            for sess in r["sessions"][1:6]:
                print(
                    f"  session #{sess['session']} {sess['started_at']} .. {sess['ended_at'] or '?'}: "
                    f"{sess['end_reason'] or '(none)'}"
                )
    return 0


def stop_command(campaign: str, immediate: bool) -> int:
    s = read_status(campaign)
    if not (s and s["live"]):
        print(f"{campaign!r} is not running here (no live {status_path(campaign)}): nothing to stop")
        return 1
    f = request_stop(campaign, immediate)
    print(f"{'immediate' if immediate else 'graceful'} stop requested: {f} (pid {s.get('pid')} acts on it within ~1 s)")
    return 0


def _sigterm_as_ctrl_c() -> None:
    """SIGTERM (`kill <pid>`, a service manager) is handled like Ctrl+C. Harmless on Windows, which never
    delivers it."""

    def handler(signum, frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, handler)


def run(
    campaign: str,
    plan: str | None = None,
    stop_at: str | None = None,
    aa: bool | None = None,
    baseline: str | None = None,
    candidate: str | None = None,
    until_pass: int | None = None,
    progress_every: float = 60.0,
) -> int:
    """Run one campaign in the foreground until it ends. Exit codes as `serve --start ... --exit-when-done`:
    2 if it could not start, else 0 whatever the end reason (the chain scripts read it from the DB);
    130 if a third Ctrl+C abandons the run."""
    runner = Runner()
    runner.isolate_workers = True
    _sigterm_as_ctrl_c()
    try:
        st = start_campaign(
            runner,
            campaign,
            plan_name=plan,
            stop_at=stop_at,
            aa=aa,
            baseline=baseline,
            candidate=candidate,
            until_pass=until_pass,
        )
    except (RuntimeError, ValueError, FileNotFoundError) as e:
        print(f"  could not start: {e}", flush=True)
        return 2
    print(
        f"  {describe_start(st, campaign, plan, aa)}\n"
        f"  status: {status_path(campaign)} (or: pgmbench status {campaign})\n"
        f"  stop:   Ctrl+C = after the current trial, twice = now (current trial discarded);\n"
        f"          from another shell: pgmbench stop {campaign} [--immediate]\n",
        flush=True,
    )
    monitor = Monitor(runner, "run")
    interrupts = 0
    shown: tuple | None = None  # a line on every change of state / pass, else every progress_every seconds
    next_line = 0.0
    last_error = None
    while runner.running():
        try:
            monitor.tick()
            s = runner.status()
            key = (s.get("state"), s.get("phase"), s.get("pass_idx"))
            if key != shown or time.monotonic() >= next_line:
                print(progress_line(s), flush=True)
                shown, next_line = key, time.monotonic() + progress_every
            if s.get("last_error") != last_error:
                last_error = s.get("last_error")
                print(f"  trial error: {last_error}", flush=True)
            time.sleep(0.5)
        except KeyboardInterrupt:
            interrupts += 1
            if interrupts > 2:
                print("\n  Ctrl+C: exiting without waiting (this session gets no end reason)", flush=True)
                return 130
            if runner.running():  # stop() after the run ended would overwrite its final state
                if interrupts == 1:
                    print("\n  Ctrl+C: stopping after the current trial (Ctrl+C again: stop now)", flush=True)
                    runner.stop("graceful")
                else:
                    print("\n  Ctrl+C: stopping now, the current trial is discarded", flush=True)
                    runner.stop("immediate")
    monitor.tick()  # final status.json
    s = runner.status()
    if (s.get("state"), s.get("phase"), s.get("pass_idx")) != shown:
        print(progress_line(s), flush=True)
    if s.get("state") == "error":
        print(f"  error: {s.get('error')}\n{s.get('traceback', '')}", flush=True)
    return 0
