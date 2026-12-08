"""Campaign runner (orchestrator).

Design choices to suppress noise from other Windows processes rather than wait for a quiet window:

* both variants run in persistent worker processes pinned to the SAME logical processor of a performance
  core at HIGH priority. The venv ``python.exe`` is only a launcher that starts the real interpreter as a
  child, so placement is applied to (and verified on) the real interpreter process reported by the worker.
  The controller/REST server is kept off that physical core at below-normal priority. Limitation: Windows
  gives no way to reserve the SMT sibling of the benchmark core; other processes may still run there;
* paired design: within a trial the variants alternate per repetition in ABBA order (random first variant),
  so slow drifts and bursts of background load hit both variants nearly equally;
* many short trials spread over the night (passes) instead of many repetitions in one go; the analysis uses
  per-trial paired ratios as the unit, so a noisy period affects a few trials rather than a whole case;
* breadth-first passes: every case gets measured once before any case is measured twice, so stopping
  early still covers the whole search space.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import os
import queue
import random
import statistics
import subprocess
import threading
import zlib
import time
from pathlib import Path

import psutil

from pgmbench import paths, sysinfo
from pgmbench.build import AA_ENV, ensure_aa_env, load_build_infos
from pgmbench.plan import Plan, dominates, expand, load_plan, pass_order, plan_from_raw
from pgmbench.store import SCHEMA_VERSION, Store, now

VARIANTS = ("main", "branch")
WORKER_FILES = ("main.py", "gridgen.py")


class WorkerDied(RuntimeError):
    pass


class WorkerError(RuntimeError):
    """The worker replied with an error (e.g. an exception while generating data)."""


class Cancelled(RuntimeError):
    pass


def harness_fingerprint() -> dict:
    """Hashes of the code that determines the inputs and the measurement (worker side)."""
    out = {}
    for f in WORKER_FILES:
        data = (paths.WORKER_MAIN.parent / f).read_bytes().replace(b"\r\n", b"\n")
        out[f] = hashlib.sha256(data).hexdigest()[:16]
    return out


def _worker_env() -> dict:
    """Environment without PYTHON* variables, so e.g. a PYTHONPATH cannot make a worker import the other
    variant's power_grid_model."""
    return {k: v for k, v in os.environ.items() if not k.upper().startswith("PYTHON")}


class Worker:
    def __init__(self, variant: str, bench_cpu: int | None, env: str | None = None):
        self.variant = variant  # measurement slot (main / branch)
        self.env = env or variant  # build whose venv runs in this slot (A/A: main in both)
        self.bench_cpu = bench_cpu
        self.proc = subprocess.Popen(
            [str(paths.env_python(self.env)), "-u", "-I", str(paths.WORKER_MAIN)],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, bufsize=1,
            cwd=str(paths.ROOT), env=_worker_env(),
        )
        self.q: queue.Queue = queue.Queue()
        self.stderr_tail: list[str] = []
        self.pid: int | None = None
        threading.Thread(target=self._read_out, daemon=True).start()
        threading.Thread(target=self._read_err, daemon=True).start()

    def _read_out(self):
        for line in self.proc.stdout:
            if line.startswith("@@"):
                try:
                    self.q.put(json.loads(line[2:]))
                except json.JSONDecodeError:
                    self.stderr_tail.append(f"bad reply: {line[:200]}")
        self.q.put(None)

    def _read_err(self):
        for line in self.proc.stderr:
            self.stderr_tail = (self.stderr_tail + [line.rstrip()])[-30:]

    def hello(self) -> dict:
        h = self.call({"cmd": "hello"}, timeout=120)
        expected = (paths.ENVS / self.env).resolve()
        if expected not in Path(h["pgm_file"]).resolve().parents:
            raise WorkerError(f"{self.variant} worker imported power_grid_model from {h['pgm_file']}, "
                              f"not from {expected}")
        self.pid = h["pid"]
        # place the launcher and the real interpreter (different pids for a venv launcher)
        for pid in {self.proc.pid, self.pid}:
            sysinfo.place_worker(pid, self.bench_cpu)
        h["placement"] = sysinfo.check_placement(self.pid, self.bench_cpu)
        if not h["placement"]["ok"]:
            raise WorkerError(f"{self.variant} worker placement failed: {h['placement']}")
        return h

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
            lines = [ln for ln in str(r.get("error", "")).splitlines() if ln.strip()]
            raise WorkerError(f"{self.variant}: {lines[-1] if lines else 'unknown error'}")
        return r

    def kill(self):
        for pid in {self.pid, self.proc.pid} - {None}:
            try:
                psutil.Process(pid).kill()
            except (psutil.Error, OSError):
                pass
        try:
            self.proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            pass
        # close our end of stdin now: otherwise the garbage collector later tries to flush it into the dead
        # pipe and prints "Exception ignored while finalizing file ... OSError: [Errno 22]" (harmless, noisy)
        try:
            self.proc.stdin.close()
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
        self.start_lock = threading.Lock()
        self.thread: threading.Thread | None = None
        self.stop_mode: str | None = None  # None | graceful | immediate
        self.workers: dict[str, Worker] = {}
        self._status: dict = {"state": "idle"}
        self._token = 0  # identifies the current run (stale watchdogs must not act on a newer run)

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
              allow_rebuilt: bool = False, aa: bool | None = None) -> dict:
        with self.start_lock:  # two quick /start calls must not start two runner threads
            return self._start(campaign, plan_name, stop_at, passes, allow_rebuilt, aa)

    def _start(self, campaign, plan_name, stop_at, passes, allow_rebuilt, aa) -> dict:
        if self.running():
            raise RuntimeError("a campaign is already running; stop it first")
        store, plan, cases = self._open_campaign(campaign, plan_name, allow_rebuilt, aa)  # errors -> caller
        try:  # explicit stop_at wins; otherwise the plan's pre-configured one (if any)
            stop_dt = sysinfo.parse_stop_at(stop_at or plan.stop_at)
        except ValueError:
            store.close()
            raise
        if passes is not None:
            plan.passes = passes
        self.stop_mode = None
        self._token += 1
        self._status = {"state": "starting", "campaign": campaign,
                        "stop_at": stop_dt.isoformat(timespec="minutes") if stop_dt else None}
        self.thread = threading.Thread(target=self._run_safe, name="runner", daemon=True,
                                       args=(campaign, store, plan, cases, stop_dt, self._token))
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
    def _open_campaign(self, campaign: str, plan_name: str | None, allow_rebuilt: bool,
                       aa: bool | None = None) -> tuple[Store, Plan, list[dict]]:
        db_path = paths.RESULTS / campaign / "results.sqlite"
        if not db_path.exists():  # validate before creating anything on disk
            if not plan_name:
                raise ValueError(f"campaign {campaign!r} does not exist: a plan is required to create it")
            new_plan = load_plan(plan_name)
            if aa is not None:  # --aa / "aa": true overrides the plan file, frozen into the campaign
                new_plan.aa = aa
                new_plan.raw.setdefault("plan", {})["aa"] = aa
            slot_envs = new_plan.slot_envs
            if new_plan.aa:
                ensure_aa_env()
        else:
            peek = Store(db_path, read_only=True)
            try:
                stored = peek.get_meta("plan")
            finally:
                peek.close()
            slot_envs = plan_from_raw(stored).slot_envs if stored else Plan(name="?").slot_envs
            if slot_envs["branch"] == AA_ENV:
                ensure_aa_env()
        builds = {slot: info | {"env": env} for slot, (env, info) in
                  zip(VARIANTS, ((e, load_build_infos([e])[e]) for e in (slot_envs[v] for v in VARIANTS)))}
        build_key = {v: {"sha": b["sha"], "wheel_sha256": b["wheel_sha256"]}  # env follows from the frozen plan
                     for v, b in builds.items()}
        harness = harness_fingerprint()
        store = Store(db_path)
        try:
            stored_plan = store.get_meta("plan")
            if stored_plan is None:
                plan = new_plan
                cases = expand(plan)
                store.set_meta("plan", plan.raw)
                store.set_meta("builds", builds)
                store.set_meta("build_key", build_key)
                store.set_meta("harness", harness)
                store.set_meta("schema_version", SCHEMA_VERSION)
                store.set_meta("created_at", now())
                store.insert_cases(cases)  # frozen case list
            else:
                plan = plan_from_raw(stored_plan)
                if plan_name and plan_name != plan.name:
                    raise ValueError(f"campaign {campaign!r} uses plan {plan.name!r}, not {plan_name!r}")
                if aa is not None and aa != plan.aa:
                    raise ValueError(f"campaign {campaign!r} is {'an' if plan.aa else 'not an'} A/A campaign; "
                                     "aa cannot change on resume")
                problems = []
                if store.get_meta("build_key") != build_key:
                    problems.append(f"wheels differ: {store.get_meta('build_key')} != {build_key}")
                if store.get_meta("harness") not in (None, harness):
                    problems.append(f"worker/generator code differs: {store.get_meta('harness')} != {harness}")
                if problems and not allow_rebuilt:
                    raise ValueError(f"campaign {campaign!r} cannot be resumed apples-to-apples: "
                                     + "; ".join(problems) + ". Start a new campaign (or pass allow_rebuilt=true"
                                     " if you know what you are doing).")
                if problems:
                    store.set_meta(f"resumed_with_changes_{now()}", problems)
                cases = store.load_cases()  # frozen at creation: plan/cost-model edits do not apply
        except BaseException:
            store.close()
            raise
        return store, plan, cases

    # ------------------------------------------------------------------ main loop
    def _run_safe(self, campaign, store, plan, cases, stop_dt, token):
        try:
            self._run(campaign, store, plan, cases, stop_dt, token)
        except Exception as e:  # noqa: BLE001
            import traceback

            self._set(state="error", error=f"{type(e).__name__}: {e}", traceback=traceback.format_exc()[-3000:])
        finally:
            for w in self.workers.values():
                w.close()
            self.workers = {}
            try:
                store.close()
            except Exception:  # noqa: BLE001
                pass

    def _spawn(self, bench_cpu, slot_envs: dict[str, str], attempts: int = 3) -> dict:
        last: Exception | None = None
        for _ in range(attempts):
            for w in self.workers.values():
                w.kill()
            self.workers = {}
            try:
                self.workers = {v: Worker(v, bench_cpu, slot_envs[v]) for v in VARIANTS}
                hello = {v: w.hello() for v, w in self.workers.items()}
                if hello["main"]["numpy_version"] != hello["branch"]["numpy_version"]:
                    raise RuntimeError(f"numpy differs between variant envs: {hello}")
                return hello
            except (WorkerDied, TimeoutError, OSError) as e:
                last = e
                time.sleep(2)
        raise RuntimeError(f"could not start workers: {last}")

    def _stop_reason(self, stop_dt) -> str | None:
        if stop_dt and dt.datetime.now() >= stop_dt:  # first: the watchdog also sets stop_mode at the deadline
            return "stop time reached"
        if self.stop_mode:
            return f"stopped ({self.stop_mode})"
        return None

    def _start_watchdog(self, stop_dt, token):
        """Cancels the running trial at the deadline, also after a graceful stop request. Bound to one run."""
        def watchdog():
            while self.running() and self._token == token:
                if dt.datetime.now() >= stop_dt:
                    if self.stop_mode != "immediate":
                        self.stop("immediate")
                    return
                time.sleep(1.0)
        threading.Thread(target=watchdog, daemon=True).start()

    def _run(self, campaign, store: Store, plan: Plan, cases: list[dict], stop_dt, token):
        bench_cpu, others = sysinfo.pick_benchmark_cpu()
        sysinfo.place_controller(others)
        host = sysinfo.host_info()
        session = store.start_session(stop_dt.isoformat() if stop_dt else None, host, bench_cpu)
        reason = "error"
        try:
            hello = self._spawn(bench_cpu, plan.slot_envs)
            if {v: h["worker_files"] for v, h in hello.items()} != {v: harness_fingerprint() for v in VARIANTS}:
                raise RuntimeError("worker code changed while starting")
            self._set(state="running", campaign=campaign, plan=plan.name, aa=plan.aa, session=session, bench_cpu=bench_cpu,
                      n_cases=len(cases), passes=plan.passes if plan.passes > 0 else "unlimited",
                      workers={v: {"pid": h["pid"], **h["placement"]} for v, h in hello.items()},
                      started_at=now(), **store.counts())
            if stop_dt:
                self._start_watchdog(stop_dt, token)
            reason = self._loop(store, plan, cases, session, bench_cpu, stop_dt)
        finally:
            store.end_session(session, reason)
            self._set(state="finished" if reason in ("plan complete", "nothing left to run") else
                      ("error" if reason == "error" else "stopped"),
                      end_reason=reason, current=None, ended_at=now(), **store.counts())

    def _loop(self, store, plan, cases, session, bench_cpu, stop_dt) -> str:
        pass_idx = 0
        done = store.done_keys()
        crashes: dict[str, int] = store.crash_counts()  # persisted: survives resume
        while plan.unlimited or pass_idx < plan.passes:
            order = pass_order(plan, cases, pass_idx)
            todo = [c for c in order if (c["id"], pass_idx) not in done]
            ran = 0
            for i, case in enumerate(todo):
                if (r := self._stop_reason(stop_dt)):
                    return r
                if self._skip(store, cases, case):
                    continue
                self._set(pass_idx=pass_idx, pass_done=len(order) - len(todo) + i, pass_total=len(order),
                          current=case["id"], trial_started=time.time())
                try:
                    self._trial(store, plan, case, pass_idx, session, bench_cpu)
                    done.add((case["id"], pass_idx))
                    ran += 1
                except Cancelled:
                    return self._stop_reason(stop_dt) or "cancelled"
                except (WorkerDied, TimeoutError, WorkerError, OSError) as e:
                    if self.stop_mode:
                        return self._stop_reason(stop_dt) or "cancelled"
                    crashes[case["id"]] = crashes.get(case["id"], 0) + 1
                    self._set(last_error=f"{case['id']}: {e}"[:1000])
                    # record the failure for this pass (the case is retried in the next pass)
                    store.save_trial({"case_id": case["id"], "pass_idx": pass_idx, "session_id": session,
                                      "status": "error", "started_at": now(), "note": f"{type(e).__name__}: {e}"[:500]},
                                     [])
                    done.add((case["id"], pass_idx))
                    if isinstance(e, TimeoutError):
                        store.prune(case["id"], f"timeout: {e}"[:300])
                    elif crashes[case["id"]] >= 2:
                        store.prune(case["id"], f"crash: {e}"[:300])
                    self._spawn(bench_cpu, plan.slot_envs)
                self._set(**store.counts())
                if plan.cooldown_s:
                    time.sleep(plan.cooldown_s)
            # every case of the plan is skipped (crashed / dominated): stop instead of spinning through empty passes
            if ran == 0 and all(self._skip(store, cases, c) for c in order):
                return "nothing left to run"
            pass_idx += 1
        return "plan complete"

    @staticmethod
    def _skip(store: Store, cases: list[dict], case: dict) -> bool:
        """Cases marked 'too_slow:' are boundary cases: they keep being measured in later passes. Cases that
        crashed or timed out are skipped. Every case dominating a too-slow or timed-out case (at least as large
        along n_nodes and batch) is skipped too; a crash says nothing about larger cases."""
        pruned = store.pruned()
        reason = pruned.get(case["id"])
        if reason is not None:
            return not reason.startswith("too_slow:")
        for c in cases:
            if c["id"] != case["id"] and pruned.get(c["id"], "").startswith(("too_slow:", "timeout:")) \
                    and dominates(case, c):
                store.prune(case["id"], f"dominated by {c['id']}")
                return True
        return False

    # ------------------------------------------------------------------ one trial
    def _check_cancel(self):
        if self.stop_mode == "immediate":
            raise Cancelled()

    def _rep(self, variant: str, seq: int, rep: int, timeout: float, bench_cpu, core: bool) -> dict:
        psutil.cpu_percent(percpu=True)
        t_start = now()
        r = self.workers[variant].call({"cmd": "rep", "core": core}, timeout=timeout)
        self._check_cancel()
        per = psutil.cpu_percent(percpu=True)
        others = [p for i, p in enumerate(per) if i != bench_cpu]
        keys = ("init_wall", "calc_wall", "init_cycles", "calc_cycles", "error") + \
            (("init_core", "calc_core") if core else ())
        return {"variant": variant, "rep": rep, "seq": seq, "started_at": t_start,
                "sys_cpu_pct": sum(others) / max(len(others), 1), **{k: r.get(k) for k in keys}}

    def _trial(self, store: Store, plan: Plan, case: dict, pass_idx: int, session: int, bench_cpu):
        started = now()
        fps = {v: w.call({"cmd": "prepare", "case": case}, timeout=900)["fingerprint"]
               for v, w in self.workers.items()}
        self._check_cancel()
        trial = {"case_id": case["id"], "pass_idx": pass_idx, "session_id": session, "started_at": started,
                 "fingerprint": fps["main"]}
        if fps["main"] != fps["branch"]:
            trial.update(status="error", note=f"input fingerprint mismatch between variants {fps}")
            store.save_trial(trial, [])
            return
        first_fp = store.first_fingerprint(case["id"])
        if first_fp is not None and first_fp != fps["main"]:
            trial.update(status="error", note=f"inputs differ from earlier trials of this case ({first_fp})")
            store.save_trial(trial, [])
            return

        rep_timeout = max(60.0, plan.max_rep_seconds * plan.rep_timeout_factor)
        if case["id"] not in store.validated():
            for v, w in self.workers.items():
                val = w.call({"cmd": "validate", "samples": plan.validate_samples},
                             timeout=rep_timeout * (plan.validate_samples + 2))
                store.save_validation(case["id"], v, val)
                self._check_cancel()

        # balanced order: the first variant alternates between passes of a case (start seeded by the case),
        # so a first-mover / warm-cache effect cancels over pairs of trials instead of by chance
        first = VARIANTS[(zlib.crc32(f"{plan.seed}-{case['id']}".encode()) + pass_idx) % 2]
        second = VARIANTS[1] if first == VARIANTS[0] else VARIANTS[0]
        trial["first_variant"] = first

        for _ in range(plan.warmup):
            for v in (first, second):
                self.workers[v].call({"cmd": "rep"}, timeout=rep_timeout)
                self._check_cancel()

        ms: list[dict] = []
        core: list[dict] = []
        seq = 0
        for rep in range(plan.reps):
            for v in ((first, second) if rep % 2 == 0 else (second, first)):  # ABBA...
                ms.append(self._rep(v, seq, rep, rep_timeout, bench_cpu, core=False))
                seq += 1
        for rep in range(plan.core_reps):
            for v in ((first, second) if rep % 2 == 0 else (second, first)):
                core.append(self._rep(v, seq, rep, rep_timeout, bench_cpu, core=True))
                seq += 1

        errors = {m["error"] for m in ms + core if m.get("error")}
        trial["status"] = "complete" if not errors else "error"
        if errors:
            trial["note"] = "; ".join(sorted(errors))[:500]
        store.save_trial(trial, ms, core)

        # boundary detection on the MEDIAN rep per variant (a single noisy rep must not prune a case)
        med = [statistics.median((m.get("init_wall") or 0) + (m.get("calc_wall") or 0)
                                 for m in ms if m["variant"] == v and not m.get("error")) for v in VARIANTS
               if any(m["variant"] == v and not m.get("error") for m in ms)]
        if med and max(med) > plan.max_rep_seconds:
            store.prune(case["id"], f"too_slow: median rep {max(med):.2f}s > {plan.max_rep_seconds}s "
                                    "(measured, kept; dominating cases skipped)")
        self._set(last_trial=_trial_summary(case["id"], ms))


def _trial_summary(case_id: str, ms: list[dict]) -> dict:
    out = {"case": case_id}
    for v in VARIANTS:
        tot = [(m.get("init_wall") or 0) + (m.get("calc_wall") or 0) for m in ms if m["variant"] == v and not m.get("error")]
        out[f"{v}_median_s"] = statistics.median(tot) if tot else None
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
            s = Store(db, read_only=True)  # never write to (or lock) a live campaign from a request thread
            try:
                plan = s.get_meta("plan") or {}
                out.append({"campaign": d.name, "plan": plan.get("plan", {}).get("name"),
                            "aa": bool(plan.get("plan", {}).get("aa", False)),
                            "created_at": s.get_meta("created_at"), **s.counts()})
            finally:
                s.close()
    return out
