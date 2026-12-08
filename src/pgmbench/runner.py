"""Campaign runner (orchestrator).

Design choices to suppress noise from other Windows processes rather than wait for a quiet window:

* both variants run in persistent worker processes pinned to the SAME performance core at HIGH priority;
  the controller/REST server is kept off that core at below-normal priority;
* paired design: within a trial the variants alternate per repetition in ABBA order (random first variant),
  so slow drifts and bursts of background load hit both variants nearly equally;
* many short trials spread over the night (passes), instead of many repetitions in one go: the analysis can
  use per-trial paired ratios and robust estimators (median / trimmed mean) and discard noisy trials using
  the recorded wall-vs-CPU time and system-wide CPU utilisation;
* breadth-first passes: every case gets measured once before any case is measured twice, so stopping
  early still covers the whole search space.
"""

from __future__ import annotations

import datetime as dt
import json
import queue
import random
import subprocess
import threading
import time
from pathlib import Path

import psutil

from pgmbench import paths, sysinfo
from pgmbench.build import load_build_infos
from pgmbench.plan import Plan, dominates, expand, load_plan, pass_order, plan_from_raw
from pgmbench.store import Store, now

VARIANTS = ("main", "branch")


class WorkerDied(RuntimeError):
    pass


class Cancelled(RuntimeError):
    pass


class Worker:
    def __init__(self, variant: str, bench_cpu: int | None):
        self.variant = variant
        self.proc = subprocess.Popen(
            [str(paths.env_python(variant)), "-u", str(paths.WORKER_MAIN)],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, bufsize=1,
            cwd=str(paths.ROOT),
        )
        self.q: queue.Queue = queue.Queue()
        self.stderr_tail: list[str] = []
        threading.Thread(target=self._read_out, daemon=True).start()
        threading.Thread(target=self._read_err, daemon=True).start()
        sysinfo.place_worker(self.proc.pid, bench_cpu)

    def _read_out(self):
        for line in self.proc.stdout:
            if line.startswith("@@"):
                self.q.put(json.loads(line[2:]))
        self.q.put(None)

    def _read_err(self):
        for line in self.proc.stderr:
            self.stderr_tail = (self.stderr_tail + [line.rstrip()])[-30:]

    def call(self, msg: dict, timeout: float | None = None) -> dict:
        try:
            self.proc.stdin.write(json.dumps(msg) + "\n")
            self.proc.stdin.flush()
        except OSError as e:
            raise WorkerDied(f"{self.variant} worker not accepting input: {e}") from e
        try:
            r = self.q.get(timeout=timeout)
        except queue.Empty:
            self.kill()
            raise TimeoutError(f"{self.variant}: no reply within {timeout:.0f}s")
        if r is None:
            raise WorkerDied(f"{self.variant} worker exited: {' | '.join(self.stderr_tail[-5:])}")
        if not r.get("ok"):
            raise RuntimeError(f"{self.variant}: {r.get('error')}")
        return r

    def kill(self):
        try:
            self.proc.kill()
        except OSError:
            pass

    def close(self):
        try:
            self.call({"cmd": "exit"}, timeout=5)
        except Exception:  # noqa: BLE001
            pass
        self.kill()


class Runner:
    """Runs one campaign in a background thread; controlled through start/stop and observed via status()."""

    def __init__(self):
        self.lock = threading.Lock()
        self.thread: threading.Thread | None = None
        self.stop_mode: str | None = None  # None | graceful | immediate
        self.workers: dict[str, Worker] = {}
        self._status: dict = {"state": "idle"}

    # ------------------------------------------------------------------ control
    def status(self) -> dict:
        with self.lock:
            s = dict(self._status)
        if s.get("state") == "running" and s.get("trial_started"):
            s["current_trial_seconds"] = round(time.time() - s["trial_started"], 1)
        return s

    def _set(self, **kw):
        with self.lock:
            self._status.update(kw)

    def running(self) -> bool:
        return self.thread is not None and self.thread.is_alive()

    def start(self, campaign: str, plan_name: str | None, stop_at: str | None, passes: int | None = None,
              allow_rebuilt: bool = False) -> dict:
        if self.running():
            raise RuntimeError("a campaign is already running; stop it first")
        store, plan = self._open_campaign(campaign, plan_name, allow_rebuilt)  # validation errors -> caller
        try:  # explicit stop_at wins; otherwise the plan's pre-configured one (if any)
            stop_dt = sysinfo.parse_stop_at(stop_at or plan.raw.get("plan", {}).get("stop_at"))
        except ValueError:
            store.close()
            raise
        if passes is not None:
            plan.passes = passes
        self.stop_mode = None
        self._status = {"state": "starting", "campaign": campaign,
                        "stop_at": stop_dt.isoformat(timespec="minutes") if stop_dt else None}
        self.thread = threading.Thread(target=self._run_safe, name="runner", daemon=True,
                                       args=(campaign, store, plan, stop_dt))
        self.thread.start()
        return self.status()

    def stop(self, mode: str = "graceful") -> dict:
        if mode not in ("graceful", "immediate"):
            raise ValueError("mode must be 'graceful' or 'immediate'")
        self.stop_mode = mode
        self._set(state="stopping", stop_mode=mode)
        if mode == "immediate":
            for w in list(self.workers.values()):
                w.kill()  # the running trial is cancelled and discarded; finished trials stay valid
        return self.status()

    # ------------------------------------------------------------------ campaign setup
    def _open_campaign(self, campaign: str, plan_name: str | None, allow_rebuilt: bool) -> tuple[Store, Plan]:
        db_path = paths.RESULTS / campaign / "results.sqlite"
        if not db_path.exists():  # validate before creating anything on disk
            if not plan_name:
                raise ValueError(f"campaign {campaign!r} does not exist: a plan is required to create it")
            load_plan(plan_name)
        builds = load_build_infos(list(VARIANTS))
        store = Store(db_path)
        build_key = {v: {"sha": b["sha"], "wheel_sha256": b["wheel_sha256"]} for v, b in builds.items()}
        stored_plan = store.get_meta("plan")
        if stored_plan is None:
            if not plan_name:
                raise ValueError(f"campaign {campaign!r} is new: a plan is required")
            plan = load_plan(plan_name)
            store.set_meta("plan", plan.raw)
            store.set_meta("builds", builds)
            store.set_meta("build_key", build_key)
            store.set_meta("created_at", now())
        else:
            plan = plan_from_raw(stored_plan)
            old = store.get_meta("build_key")
            if plan_name and plan_name != plan.name:
                store.close()
                raise ValueError(f"campaign {campaign!r} uses plan {plan.name!r}, not {plan_name!r}")
            if old != build_key and not allow_rebuilt:
                store.close()
                raise ValueError(f"campaign {campaign!r} was measured with different builds {old} != {build_key}; "
                                 "start a new campaign (or pass allow_rebuilt=true if you know what you are doing)")
        store.upsert_cases(expand(plan))
        return store, plan

    # ------------------------------------------------------------------ main loop
    def _run_safe(self, campaign, store, plan, stop_dt):
        try:
            self._run(campaign, store, plan, stop_dt)
        except Exception as e:  # noqa: BLE001
            import traceback

            self._set(state="error", error=f"{type(e).__name__}: {e}", traceback=traceback.format_exc()[-3000:])
        finally:
            for w in self.workers.values():
                w.close()
            self.workers = {}

    def _spawn(self, bench_cpu):
        for w in self.workers.values():
            w.kill()
        self.workers = {v: Worker(v, bench_cpu) for v in VARIANTS}
        hello = {v: w.call({"cmd": "hello"}, timeout=120) for v, w in self.workers.items()}
        if hello["main"]["numpy_version"] != hello["branch"]["numpy_version"]:
            raise RuntimeError(f"numpy differs between variant envs: {hello}")
        return hello

    def _stop_reason(self, stop_dt) -> str | None:
        if self.stop_mode:
            return f"stopped ({self.stop_mode})"
        if stop_dt and dt.datetime.now() >= stop_dt:
            return "stop time reached"
        return None

    def _run(self, campaign, store: Store, plan: Plan, stop_dt):
        bench_cpu, others = sysinfo.pick_benchmark_cpu()
        sysinfo.place_controller(others)
        host = sysinfo.host_info()
        session = store.start_session(stop_dt.isoformat() if stop_dt else None, host, bench_cpu)
        cases = expand(plan)
        hello = self._spawn(bench_cpu)
        self._set(state="running", campaign=campaign, plan=plan.name, session=session, bench_cpu=bench_cpu,
                  n_cases=len(cases), passes=plan.passes if plan.passes > 0 else "unlimited",
                  workers={v: h["pid"] for v, h in hello.items()}, started_at=now(), **store.counts())

        # stop-time watchdog: cancels the running trial at the deadline
        if stop_dt:
            def watchdog():
                while self.running() and self.stop_mode is None:
                    if dt.datetime.now() >= stop_dt:
                        self.stop("immediate")
                        return
                    time.sleep(1.0)
            threading.Thread(target=watchdog, daemon=True).start()

        reason = "plan complete"
        pass_idx = 0
        done = store.done_keys()
        crashes: dict[str, int] = {}
        psutil.cpu_percent()  # prime
        while plan.unlimited or pass_idx < plan.passes:
            order = pass_order(plan, cases, pass_idx)
            todo = [c for c in order if (c["id"], pass_idx) not in done]
            for i, case in enumerate(todo):
                if (r := self._stop_reason(stop_dt)):
                    reason = r
                    break
                if self._skip(store, cases, case):
                    continue
                self._set(pass_idx=pass_idx, pass_done=len(order) - len(todo) + i, pass_total=len(order),
                          current=case["id"], trial_started=time.time())
                try:
                    self._trial(store, plan, case, pass_idx, session, bench_cpu)
                    done.add((case["id"], pass_idx))
                except Cancelled:
                    reason = self._stop_reason(stop_dt) or "cancelled"
                    break
                except (WorkerDied, TimeoutError) as e:
                    if self.stop_mode:
                        reason = self._stop_reason(stop_dt) or "cancelled"
                        break
                    crashes[case["id"]] = crashes.get(case["id"], 0) + 1
                    self._set(last_error=f"{case['id']}: {e}")
                    if isinstance(e, TimeoutError) or crashes[case["id"]] >= 2:
                        store.prune(case["id"], f"too_slow_or_crash: {e}"[:300])
                    self._spawn(bench_cpu)
                self._set(**store.counts(), last_trial=self._status.get("last_trial"))
                if plan.cooldown_s:
                    time.sleep(plan.cooldown_s)
            else:
                pass_idx += 1
                continue
            break
        store.end_session(session, reason)
        self._set(state="finished" if reason == "plan complete" else "stopped", end_reason=reason,
                  current=None, ended_at=now(), **store.counts())
        store.close()

    @staticmethod
    def _skip(store: Store, cases: list[dict], case: dict) -> bool:
        """Cases marked 'too_slow:' are the boundary: they keep being measured in later passes. Cases that
        crashed/timed out, and every case dominating a too-slow or crashed case, are skipped."""
        pruned = store.pruned()
        reason = pruned.get(case["id"])
        if reason is not None:
            return not reason.startswith("too_slow:")
        for c in cases:
            if c["id"] != case["id"] and c["id"] in pruned and not pruned[c["id"]].startswith("dominated") \
                    and dominates(case, c):
                store.prune(case["id"], f"dominated by {c['id']}")
                return True
        return False

    # ------------------------------------------------------------------ one trial
    def _check_cancel(self):
        if self.stop_mode == "immediate":
            raise Cancelled()

    def _trial(self, store: Store, plan: Plan, case: dict, pass_idx: int, session: int, bench_cpu):
        timeout_prepare = 600.0
        started = now()
        fps = {v: w.call({"cmd": "prepare", "case": case}, timeout=timeout_prepare)["fingerprint"]
               for v, w in self.workers.items()}
        self._check_cancel()
        trial = {"case_id": case["id"], "pass_idx": pass_idx, "session_id": session, "started_at": started,
                 "fingerprint": fps["main"]}
        if fps["main"] != fps["branch"]:
            trial.update(status="error", note=f"input fingerprint mismatch {fps}")
            store.save_trial(trial, [])
            return

        rep_timeout = max(60.0, plan.max_rep_seconds * plan.rep_timeout_factor)
        if case["id"] not in store.validated():
            for v, w in self.workers.items():
                val = w.call({"cmd": "validate", "samples": plan.validate_samples}, timeout=rep_timeout * 20)
                store.save_validation(case["id"], v, val)
                self._check_cancel()

        rng = random.Random(f"{plan.seed}-{case['id']}-{pass_idx}")
        first = rng.choice(VARIANTS)
        second = VARIANTS[1] if first == VARIANTS[0] else VARIANTS[0]
        trial["first_variant"] = first

        for _ in range(plan.warmup):
            for v in (first, second):
                self.workers[v].call({"cmd": "rep"}, timeout=rep_timeout)
                self._check_cancel()

        ms: list[dict] = []
        seq = 0
        slow = False
        for rep in range(plan.reps):
            pair = (first, second) if rep % 2 == 0 else (second, first)  # ABBA...
            for v in pair:
                psutil.cpu_percent()
                t_start = now()
                r = self.workers[v].call({"cmd": "rep"}, timeout=rep_timeout)
                self._check_cancel()
                m = {"variant": v, "rep": rep, "seq": seq, "sys_cpu_pct": psutil.cpu_percent(), "started_at": t_start,
                     **{k: r.get(k) for k in ("init_wall", "init_cpu", "calc_wall", "calc_cpu", "init_cycles", "calc_cycles",
                                                 "error")}}
                ms.append(m)
                seq += 1
                if (m.get("init_wall") or 0) + (m.get("calc_wall") or 0) > plan.max_rep_seconds:
                    slow = True
        errors = {m["error"] for m in ms if m.get("error")}
        trial["status"] = "complete" if not errors else "error"
        if errors:
            trial["note"] = "; ".join(sorted(errors))[:500]
        store.save_trial(trial, ms)
        if slow:
            store.prune(case["id"], f"too_slow: rep > {plan.max_rep_seconds}s (measured, kept)")
            # the measured trial stays valid; only larger (dominating) cases and further passes are skipped
        self._set(last_trial=_trial_summary(case["id"], ms))


def _trial_summary(case_id: str, ms: list[dict]) -> dict:
    def med(xs):
        xs = sorted(xs)
        return xs[len(xs) // 2] if xs else None

    out = {"case": case_id}
    for v in VARIANTS:
        tot = [(m.get("init_wall") or 0) + (m.get("calc_wall") or 0) for m in ms if m["variant"] == v and not m.get("error")]
        out[f"{v}_median_s"] = med(tot)
    if out.get("main_median_s") and out.get("branch_median_s"):
        out["branch/main"] = round(out["branch_median_s"] / out["main_median_s"], 4)
    return out


def list_campaigns() -> list[dict]:
    out = []
    if not paths.RESULTS.exists():
        return out
    for d in sorted(paths.RESULTS.iterdir()):
        db = d / "results.sqlite"
        if db.exists():
            s = Store(db)
            out.append({"campaign": d.name, "plan": (s.get_meta("plan") or {}).get("plan", {}).get("name"),
                        "created_at": s.get_meta("created_at"), **s.counts()})
            s.close()
    return out


def campaign_path(campaign: str) -> Path:
    return paths.RESULTS / campaign / "results.sqlite"
