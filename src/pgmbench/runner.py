# SPDX-FileCopyrightText: Martijn Govers <martygovers@hotmail.com>
#
# SPDX-License-Identifier: MPL-2.0

"""Campaign runner (orchestrator).

Design choices to suppress noise from other Windows processes rather than wait for a quiet window:

* both variants run in persistent worker processes pinned to the SAME logical processor of a performance
  core at HIGH priority. The venv ``python.exe`` is only a launcher that starts the real interpreter as a
  child, so placement is applied to (and verified on) the real interpreter process reported by the worker.
  The controller/REST server is kept off that physical core at below-normal priority. Limitation: Windows
  gives no way to reserve the SMT sibling of the benchmark core; other processes may still run there;
* paired design: within a trial the variants alternate per repetition, in ABBA order (legacy plans) or in a
  fresh random permutation of the slots per round (``order = "random"``: no fixed pattern that branch
  predictors, caches or frequency governors could lock on to), so slow drifts and bursts of background load
  hit all variants nearly equally;
* internal A/A control (``control = true``): a third slot runs the baseline build in its own process in every
  trial; its ratio to the baseline slot measures the bias of the setup itself, checked after every pass;
* copy rotation (``copies = k``): each slot's trials rotate over k byte-identical file copies of its build's env
  (one persistent worker per copy, see Plan.copy_schedule), so the timing offset of a single file copy (layout /
  physical page placement of the shared library, up to ~2% on cheap cases) averages out instead of becoming a
  fixed slot bias;
* adaptive trials (``adaptive = true``): after the base passes, every case gets the number of trials its cost
  bucket needs for a CI half-width of ``target_ci`` (spread pooled over the bucket's cases and over A/B and
  A/A; see stats.planned_trials), cheapest first. Never the direction of an effect, the comparison, or (to a
  good approximation) the case's own results decide how often it is measured;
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
import sys
import threading
import time
import uuid
import zlib
from pathlib import Path
from typing import Any

import psutil

from pgmbench import paths, repro, sysinfo
from pgmbench.build import (
    ACTIVE_FILE,
    aa_env_name,
    check_variant_name,
    ensure_aa_env,
    ensure_copy_env,
    load_build_infos,
    to_wsl_path,
    wsl_distro,
)
from pgmbench.plan import Plan, dominates, expand, load_plan, pass_order, plan_from_raw
from pgmbench.store import SCHEMA_VERSION, Store, now

VARIANTS = ("main", "branch")  # the A/B pair; plan.slots adds 'control' for campaigns with an internal A/A
WORKER_FILES = ("main.py", "gridgen.py")


class WorkerDied(RuntimeError):
    pass


class WorkerError(RuntimeError):
    """The worker replied with an error (e.g. an exception while generating data)."""


class Cancelled(RuntimeError):
    pass


# Worker-code hashes recorded by earlier campaigns that measure *identically* to the current code, so those
# campaigns can still be resumed apples-to-apples: current hash -> accepted older hashes.
#   main.py f0cecfa8ba12ae8f -> current: only added the non-Windows _cycles() branch and extra hello fields
#   (platform, affinity, cycles_unit); the Windows input generation and timing path are unchanged.
# current hash -> earlier hashes of the same file whose differences were reviewed as behaviour-neutral
# (374e88d4: comment-only; 32ef858a / 41a5030d: ruff format, SPDX headers, unused variable, int(len()) -> len())
EQUIVALENT_HARNESS: dict[str, dict[str, set[str]]] = {
    "main.py": {
        "374e88d49eaa66b9": {"f0cecfa8ba12ae8f"},
        "32ef858ab8881c54": {"374e88d49eaa66b9", "f0cecfa8ba12ae8f"},
    },
    "gridgen.py": {"41a5030dff28010c": {"15dc268b4b9ce276"}},
}


def harness_equivalent(stored: dict | None, current: dict) -> bool:
    if stored is None or stored == current:
        return True
    if set(stored) != set(current):
        return False
    return all(
        stored[f] == current[f] or stored[f] in EQUIVALENT_HARNESS.get(f, {}).get(current[f], set()) for f in current
    )


def harness_fingerprint() -> dict:
    """Hashes of the code that determines the inputs and the measurement (worker side)."""
    out = {}
    for f in WORKER_FILES:
        data = (paths.WORKER_MAIN.parent / f).read_bytes().replace(b"\r\n", b"\n")
        out[f] = hashlib.sha256(data).hexdigest()[:16]
    return out


# Popen options that put a worker in its own process group (Windows) / session (POSIX), out of reach of the
# console's Ctrl+C: `pgmbench run` turns the first Ctrl+C into a graceful stop, which needs the workers alive.
_OWN_PROCESS_GROUP: dict = (
    {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP} if sys.platform == "win32" else {"start_new_session": True}
)


def _worker_env() -> dict:
    """Environment without PYTHON* variables, so e.g. a PYTHONPATH cannot make a worker import the other
    variant's power_grid_model."""
    return {k: v for k, v in os.environ.items() if not k.upper().startswith("PYTHON")}


class Worker:
    """One benchmark process. Windows variants: the env's python.exe, pinned to ``bench_cpu`` at HIGH
    priority. WSL variants: ``wsl.exe --exec taskset -c <cpu> <env>/bin/python`` inside the WSL VM, pinned to
    that *virtual* CPU (Hyper-V may run a vCPU on any host core) at normal priority. ``self.pid`` is a Linux
    pid for WSL workers and must never be passed to psutil (it would address an unrelated Windows process).
    Native Linux / macOS variants: like Windows, the env's bin/python (pinned where the OS can; priority best
    effort, see sysinfo)."""

    def __init__(self, variant: str, bench_cpu: int | None, env: str | None = None, own_group: bool = False):
        self.variant = variant  # worker id: the measurement slot (main / branch), with copy rotation its env
        self.env = env or variant  # build whose venv runs in this slot (A/A: the baseline in both)
        self.bench_cpu = bench_cpu
        self.info = load_build_infos([self.env])[self.env]
        self.wsl = self.info["platform"] == "wsl"
        # unique tag on the Linux command line: lets kill() find the process even before hello reported its pid
        self.tag = f"pgmbench-worker-{uuid.uuid4().hex}"
        if self.wsl:
            pin = ["taskset", "-c", str(bench_cpu)] if bench_cpu is not None else []
            lib = self.info.get("ld_library_path")
            if lib:  # Homebrew compiler runtime (see build.WSL_RUNTIME_LIB)
                pin = ["env", f"LD_LIBRARY_PATH={lib}", *pin]
            cmd = [
                "wsl.exe",
                "-d",
                self.info.get("wsl_distro", wsl_distro()),
                "--cd",
                "/",
                "--exec",
                *pin,
                self.info["python_path"],
                "-u",
                "-I",
                to_wsl_path(paths.WORKER_MAIN),
                self.tag,
            ]
        else:
            cmd = [str(paths.env_python(self.env)), "-u", "-I", str(paths.WORKER_MAIN)]
        proc_env = _worker_env()
        if not self.wsl and self.info.get("ld_library_path"):  # native build with a non-system compiler runtime
            proc_env["LD_LIBRARY_PATH"] = self.info["ld_library_path"]
        self.proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
            cwd=str(paths.ROOT),
            env=proc_env,
            **(_OWN_PROCESS_GROUP if own_group else {}),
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
        self.pid = h["pid"]
        if self.wsl:
            root = self.info["env_root"].rstrip("/") + "/"
            if not h["pgm_file"].startswith(root) or h.get("platform") != "linux":
                raise WorkerError(
                    f"{self.variant} worker imported power_grid_model from {h['pgm_file']}, not from {root}"
                )
            try:  # the wsl.exe relay itself: keep it off the other cores' way is not needed, but HIGH is harmless
                sysinfo.place_worker(self.proc.pid, None)
            except psutil.Error, OSError:
                pass
            aff = h.get("affinity")
            ok = self.bench_cpu is None or aff == [self.bench_cpu]
            h["placement"] = {"ok": ok, "affinity": aff, "priority": "normal (wsl)", "wsl": True}
            if not ok:
                raise WorkerError(f"{self.variant} WSL worker placement failed: {h['placement']}")
            return h
        expected = (paths.ENVS / self.env).resolve()
        if expected not in Path(h["pgm_file"]).resolve().parents:
            raise WorkerError(
                f"{self.variant} worker imported power_grid_model from {h['pgm_file']}, not from {expected}"
            )
        # place the launcher and the real interpreter (different pids for a venv launcher)
        for pid in {self.proc.pid, self.pid}:
            sysinfo.place_worker(pid, self.bench_cpu)
        h["placement"] = sysinfo.check_placement(self.pid, self.bench_cpu)
        if not h["placement"]["ok"]:
            raise WorkerError(f"{self.variant} worker placement failed: {h['placement']}")
        return h

    def call(self, msg: dict, timeout: float | None = None) -> dict:
        assert self.proc.stdin is not None  # spawned with stdin=PIPE
        try:
            self.proc.stdin.write(json.dumps(msg) + "\n")
            self.proc.stdin.flush()
        except (OSError, ValueError) as e:  # ValueError: stdin already closed by kill()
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
        if self.wsl and self.proc.poll() is None:  # Linux process: kill it inside WSL by its tag, never via psutil
            try:
                subprocess.run(
                    [
                        "wsl.exe",
                        "-d",
                        self.info.get("wsl_distro", wsl_distro()),
                        "--exec",
                        "pkill",
                        "-9",
                        "-f",
                        self.tag,
                    ],
                    capture_output=True,
                    timeout=30,
                    check=False,
                )
            except OSError, subprocess.TimeoutExpired:
                pass
        for pid in ({self.proc.pid} if self.wsl else {self.pid, self.proc.pid}) - {None}:
            try:
                psutil.Process(pid).kill()
            except psutil.Error, OSError:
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
        except Exception:  # noqa: BLE001, S110
            pass
        self.kill()


class Runner:
    """Runs one campaign in a background thread; controlled through start/stop and observed via status()."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.start_lock = threading.Lock()
        self.thread: threading.Thread | None = None
        self.stop_mode: str | None = None  # None | graceful | immediate
        self.workers: dict[str, Worker] = {}
        self._status: dict = {"state": "idle"}
        self._token = 0  # identifies the current run (stale watchdogs must not act on a newer run)
        self._harness: dict | None = None  # worker-code hashes at the start of the current run
        self.until_pass: int | None = None  # run limit (passes), not part of the frozen plan
        self.isolate_workers = False  # True: workers ignore the console's Ctrl+C (the caller handles it)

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

    def start(
        self,
        campaign: str,
        plan_name: str | None,
        stop_at: str | None,
        passes: int | None = None,
        allow_rebuilt: bool = False,
        aa: bool | None = None,
        baseline: str | None = None,
        candidate: str | None = None,
        until_pass: int | None = None,
    ) -> dict:
        """until_pass: end this run once passes 1..until_pass are complete (reason 'pass limit reached'),
        without changing the campaign's frozen plan; a later run without it continues (and does the adaptive
        phase once all base passes are done; until_pass = passes stops before it). Lets several campaigns
        advance breadth-first, pass by pass. A limit above the plan's passes is ignored."""
        if until_pass is not None and until_pass < 1:
            raise ValueError("until_pass must be >= 1")
        with self.start_lock:  # two quick /start calls must not start two runner threads
            return self._start(campaign, plan_name, stop_at, passes, allow_rebuilt, aa, baseline, candidate, until_pass)

    def _start(
        self, campaign, plan_name, stop_at, passes, allow_rebuilt, aa, baseline=None, candidate=None, until_pass=None
    ) -> dict:
        if self.running():
            raise RuntimeError("a campaign is already running; stop it first")
        store, plan, cases = self._open_campaign(
            campaign, plan_name, allow_rebuilt, aa, baseline, candidate
        )  # errors -> caller
        try:  # explicit stop_at wins; otherwise the plan's pre-configured one (if any)
            stop_dt = sysinfo.parse_stop_at(stop_at or plan.stop_at)
        except ValueError:
            store.close()
            raise
        if passes is not None:
            plan.passes = passes
        self.until_pass = until_pass
        self.stop_mode = None
        self._token += 1
        self._status = {
            "state": "starting",
            "campaign": campaign,
            "stop_at": stop_dt.isoformat(timespec="minutes") if stop_dt else None,
        }
        self.thread = threading.Thread(
            target=self._run_safe, name="runner", daemon=True, args=(campaign, store, plan, cases, stop_dt, self._token)
        )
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
    def _open_campaign(
        self,
        campaign: str,
        plan_name: str | None,
        allow_rebuilt: bool,
        aa: bool | None = None,
        baseline: str | None = None,
        candidate: str | None = None,
    ) -> tuple[Store, Plan, list[dict]]:
        db_path = paths.RESULTS / campaign / "results.sqlite"
        if not db_path.exists():  # validate before creating anything on disk
            if not plan_name:
                raise ValueError(f"campaign {campaign!r} does not exist: a plan is required to create it")
            new_plan = load_plan(plan_name)
            if aa is not None:  # --aa / "aa": true overrides the plan file, frozen into the campaign
                new_plan.aa = aa
                new_plan.raw.setdefault("plan", {})["aa"] = aa
            for key, val in (("baseline", baseline), ("candidate", candidate)):
                if val is not None:  # --baseline/--candidate override the plan file, frozen likewise
                    setattr(new_plan, key, val)
                    new_plan.raw.setdefault("plan", {})[key] = val
            if new_plan.aa and candidate is not None:
                raise ValueError("an A/A campaign runs the baseline in both slots: do not also give a candidate")
            if new_plan.baseline == new_plan.candidate and not new_plan.aa:
                raise ValueError("baseline and candidate are the same variant: use aa for an A/A control")
            busy_check(new_plan)
            slot_envs = new_plan.slot_envs
            slots = new_plan.slots
            _ensure_copies(new_plan)
        else:
            peek = Store(db_path, read_only=True)
            try:
                stored = peek.get_meta("plan")
            finally:
                peek.close()
            stored_plan_obj = plan_from_raw(stored) if stored else Plan(name="?")
            slot_envs = stored_plan_obj.slot_envs
            slots = stored_plan_obj.slots
            _ensure_copies(stored_plan_obj)
            if (
                baseline is not None
                and baseline != stored_plan_obj.baseline
                or candidate is not None
                and candidate != stored_plan_obj.candidate
            ):
                raise ValueError(
                    f"campaign {campaign!r} compares {stored_plan_obj.baseline} vs "
                    f"{stored_plan_obj.candidate}; the pairing cannot change on resume"
                )
        builds = {
            slot: load_build_infos([slot_envs[slot]])[slot_envs[slot]] | {"env": slot_envs[slot]} for slot in slots
        }
        build_key = {
            v: {"sha": b["sha"], "wheel_sha256": b["wheel_sha256"]}  # env follows from the frozen plan
            for v, b in builds.items()
        }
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
                store.set_meta("repro", repro.campaign_record(builds))  # report-only: machine, tools, git
                store.insert_cases(cases)  # frozen case list
            else:
                plan = plan_from_raw(stored_plan)
                if plan_name and plan_name != plan.name:
                    raise ValueError(f"campaign {campaign!r} uses plan {plan.name!r}, not {plan_name!r}")
                if aa is not None and aa != plan.aa:
                    raise ValueError(
                        f"campaign {campaign!r} is {'an' if plan.aa else 'not an'} A/A campaign; "
                        "aa cannot change on resume"
                    )
                problems = []
                if store.get_meta("build_key") != build_key:
                    problems.append(f"wheels differ: {store.get_meta('build_key')} != {build_key}")
                if not harness_equivalent(store.get_meta("harness"), harness):
                    problems.append(f"worker/generator code differs: {store.get_meta('harness')} != {harness}")
                if problems and not allow_rebuilt:
                    raise ValueError(
                        f"campaign {campaign!r} cannot be resumed apples-to-apples: "
                        + "; ".join(problems)
                        + ". Start a new campaign (or pass allow_rebuilt=true"
                        " if you know what you are doing)."
                    )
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
            except Exception:  # noqa: BLE001, S110
                pass

    def _spawn(self, bench_cpu, worker_envs: dict[str, str], attempts: int = 3) -> dict:
        """One worker per entry of worker_envs (id -> env; Plan.worker_envs), all pinned to the benchmark CPU."""
        last: Exception | None = None
        for _ in range(attempts):
            for w in self.workers.values():
                w.kill()
            self.workers = {}
            try:
                self.workers = {v: Worker(v, bench_cpu, env, self.isolate_workers) for v, env in worker_envs.items()}
                hello = {v: w.hello() for v, w in self.workers.items()}
                current = harness_fingerprint()  # also on every respawn: the code on disk may have changed
                if any(h["worker_files"] != current for h in hello.values()) or any(
                    h["worker_files"] != self._harness for h in hello.values()
                ):
                    raise RuntimeError(
                        f"worker code changed since the run started: "
                        f"{[h['worker_files'] for h in hello.values()]} != {self._harness}"
                    )
                if len({h["numpy_version"] for h in hello.values()}) > 1:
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
        if bench_cpu is None:
            print("WARNING: this OS cannot pin processes to a CPU; workers run unpinned (cpu_pinning: false)")
        sysinfo.place_controller(others)
        host = sysinfo.host_info()
        session = store.start_session(stop_dt.isoformat() if stop_dt else None, host, bench_cpu)
        reason = "error"
        self._harness = harness_fingerprint()
        _write_active(plan.worker_envs)
        try:
            hello = self._spawn(bench_cpu, plan.worker_envs)
            if store.get_meta("repro") is not None and store.get_meta("runtime") is None:  # new campaigns only
                runtime_keys = ("python", "numpy_version", "pgm_version", "platform")
                first = {s: plan.slot_pools[s][0] if plan.copies > 1 else s for s in plan.slots}  # per slot
                store.set_meta("runtime", {s: {k: hello[w].get(k) for k in runtime_keys} for s, w in first.items()})
            self._set(
                state="running",
                campaign=campaign,
                plan=plan.name,
                aa=plan.aa,
                slots=plan.slot_envs,
                copies=plan.copies,
                order=plan.order,
                adaptive=plan.adaptive,
                aa_check=store.get_meta("aa_check"),
                session=session,
                bench_cpu=bench_cpu,
                n_cases=len(cases),
                passes=plan.passes if plan.passes > 0 else "unlimited",
                workers={v: {"pid": h["pid"], **h["placement"]} for v, h in hello.items()},
                started_at=now(),
                **store.counts(),
            )
            if stop_dt:
                self._start_watchdog(stop_dt, token)
            reason = self._loop(store, plan, cases, session, bench_cpu, stop_dt)
        finally:
            _clear_active()
            store.end_session(session, reason)
            self._set(
                state="finished"
                if reason.startswith(("plan complete", "nothing left to run", "pass limit reached"))
                else ("error" if reason == "error" else "stopped"),
                end_reason=reason,
                current=None,
                ended_at=now(),
                **store.counts(),
            )

    def _loop(self, store, plan, cases, session, bench_cpu, stop_dt) -> str:
        pass_idx = 0
        done = store.done_keys()
        crashes: dict[str, int] = store.crash_counts()  # persisted: survives resume
        limit = self.until_pass  # run limit: base passes 1..limit only (pass_idx < limit)
        last: int | None
        if limit is not None and (plan.unlimited or limit <= plan.passes):  # = passes: stop before adaptive
            last = limit
        else:
            last, limit = (None if plan.unlimited else plan.passes), None
        while (last is None) or pass_idx < last:
            order = pass_order(plan, cases, pass_idx)
            todo = [c for c in order if (c["id"], pass_idx) not in done]
            ran = 0
            for i, case in enumerate(todo):
                if r := self._stop_reason(stop_dt):
                    return r
                if self._skip(store, cases, case):
                    continue
                self._set(
                    pass_idx=pass_idx,
                    pass_done=len(order) - len(todo) + i,
                    pass_total=len(order),
                    current=case["id"],
                    trial_started=time.time(),
                )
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
                    store.save_trial(
                        {
                            "case_id": case["id"],
                            "pass_idx": pass_idx,
                            "session_id": session,
                            "status": "error",
                            "started_at": now(),
                            "note": f"{type(e).__name__}: {e}"[:500],
                        },
                        [],
                    )
                    done.add((case["id"], pass_idx))
                    if isinstance(e, TimeoutError):
                        store.prune(case["id"], f"timeout: {e}"[:300])
                    elif crashes[case["id"]] >= 2:
                        store.prune(case["id"], f"crash: {e}"[:300])
                    self._spawn(bench_cpu, plan.worker_envs)
                self._set(**store.counts())
                if plan.cooldown_s:
                    time.sleep(plan.cooldown_s)
            # every case of the plan is skipped (crashed / dominated): stop instead of spinning through empty passes
            if ran == 0 and all(self._skip(store, cases, c) for c in order):
                return "nothing left to run"
            if ran:
                self._aa_check(store, plan)
            pass_idx += 1
        if limit is not None:
            return f"pass limit reached ({limit} of {'unlimited' if plan.unlimited else plan.passes} passes)"
        if plan.adaptive:
            return self._adaptive(store, plan, cases, session, bench_cpu, stop_dt, pass_idx)
        return "plan complete"

    def _run_case(self, store, plan, case, pass_idx, session, bench_cpu, crashes) -> str | None:
        """One trial with crash/timeout bookkeeping. Returns a stop reason when the run must end."""
        try:
            self._trial(store, plan, case, pass_idx, session, bench_cpu)
        except Cancelled:
            return "cancelled"
        except (WorkerDied, TimeoutError, WorkerError, OSError) as e:
            if self.stop_mode:
                return "cancelled"
            crashes[case["id"]] = crashes.get(case["id"], 0) + 1
            self._set(last_error=f"{case['id']}: {e}"[:1000])
            store.save_trial(
                {
                    "case_id": case["id"],
                    "pass_idx": pass_idx,
                    "session_id": session,
                    "status": "error",
                    "started_at": now(),
                    "note": f"{type(e).__name__}: {e}"[:500],
                },
                [],
            )
            if isinstance(e, TimeoutError):
                store.prune(case["id"], f"timeout: {e}"[:300])
            elif crashes[case["id"]] >= 2:
                store.prune(case["id"], f"crash: {e}"[:300])
            self._spawn(bench_cpu, plan.worker_envs)
        return None

    def _adaptive(self, store, plan, cases, session, bench_cpu, stop_dt, first_round: int) -> str:
        """Extra rounds for cases that have fewer trials than planned (see _adaptive_needs). Round k uses pass
        index first_round + k. On resume the plan is recomputed, so a case may be filled into an earlier round
        index than in an uninterrupted run (harmless: pass indices only keep trials unique)."""
        crashes: dict[str, int] = store.crash_counts()
        by_id = {c["id"]: c for c in cases}
        pass_idx = first_round
        ran_in_round = False
        while True:
            done = store.done_keys()
            need = [
                by_id[cid]
                for cid in self._adaptive_needs(store, plan)
                if cid in by_id and (cid, pass_idx) not in done and not self._skip(store, cases, by_id[cid])
            ]
            if not need:
                if any(k[1] == pass_idx for k in done):  # this round is finished: recompute for the next one
                    if ran_in_round:
                        self._aa_check(store, plan)
                    ran_in_round = False
                    pass_idx += 1
                    continue
                return "plan complete (adaptive: every case has its planned trials)"
            for i, case in enumerate(need):
                if r := self._stop_reason(stop_dt):
                    return r
                self._set(
                    pass_idx=pass_idx,
                    phase="adaptive",
                    pass_done=i,
                    pass_total=len(need),
                    current=case["id"],
                    trial_started=time.time(),
                )
                if r := self._run_case(store, plan, case, pass_idx, session, bench_cpu, crashes):
                    return self._stop_reason(stop_dt) or r
                ran_in_round = True
                self._set(**store.counts())
                if plan.cooldown_s:
                    time.sleep(plan.cooldown_s)

    def _adaptive_needs(self, store, plan) -> list[str]:
        """Case ids that get another trial: fewer trials than planned for their cost bucket (all trials count,
        errors included, so a failing case cannot loop past max_trials), cheap enough, and comparable (cases
        with an iteration / result mismatch are not tested, so more trials would not help). Cheapest first."""
        from pgmbench.analysis import load as aload
        from pgmbench.analysis.stats import Settings, planned_trials

        camp = aload.load(store.path.parent.name)
        pairs = [("branch", "main")] + ([("control", "main")] if plan.control else [])
        plan_t = planned_trials(camp, Settings(), pairs, plan.target_ci, plan.max_trials)
        comp = dict(zip(camp.comparable["case_id"], camp.comparable["comparability"])) if len(camp.comparable) else {}
        out = [
            cid
            for cid, row in plan_t.iterrows()
            if row["trials_all"] < row["planned"]
            and row["cost"] <= plan.adaptive_max_cost
            and comp.get(cid, "comparable") == "comparable"
        ]
        return sorted(out, key=lambda c: (plan_t.at[c, "cost"], c))

    def _aa_check(self, store, plan) -> None:
        """Internal A/A bias check (control vs main), stored per check in meta 'aa_checks' and shown in status."""
        if not plan.control:
            return
        try:
            import dataclasses

            from pgmbench.analysis import load as aload
            from pgmbench.analysis.stats import Settings, aa_bias, case_table, copy_bias_var

            s = Settings()
            camp = aload.load(store.path.parent.name)
            ct, _, _ = case_table(camp, dataclasses.replace(s, pair=("control", "main")))
            extra = copy_bias_var(camp, s, ("control", "main"))
            res = aa_bias(ct, s, extra) | {"at": now(), "trials": int((camp.trials["status"] == "complete").sum())}
        except Exception as e:  # noqa: BLE001 - a failing check must not stop the benchmark
            res = {"at": now(), "status": f"check failed: {type(e).__name__}: {e}"[:300]}
        store.set_meta("aa_check", res)
        store.set_meta("aa_checks", (store.get_meta("aa_checks") or []) + [res])
        self._set(aa_check=res)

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
            if (
                c["id"] != case["id"]
                and pruned.get(c["id"], "").startswith(("too_slow:", "timeout:"))
                and dominates(case, c)
            ):
                store.prune(case["id"], f"dominated by {c['id']}")
                return True
        return False

    # ------------------------------------------------------------------ one trial
    def _check_cancel(self):
        if self.stop_mode == "immediate":
            raise Cancelled()

    def _rep(self, worker: Worker, variant: str, seq: int, rep: int, timeout: float, bench_cpu, core: bool) -> dict:
        psutil.cpu_percent(percpu=True)
        t_start = now()
        r = worker.call({"cmd": "rep", "core": core}, timeout=timeout)
        self._check_cancel()
        per = psutil.cpu_percent(percpu=True)
        others = [p for i, p in enumerate(per) if i != bench_cpu]
        keys = ("init_wall", "calc_wall", "init_cycles", "calc_cycles", "error") + (
            ("init_core", "calc_core") if core else ()
        )
        return {
            "variant": variant,
            "rep": rep,
            "seq": seq,
            "started_at": t_start,
            "sys_cpu_pct": sum(others) / max(len(others), 1),
            **{k: r.get(k) for k in keys},
        }

    def _trial(self, store: Store, plan: Plan, case: dict, pass_idx: int, session: int, bench_cpu):
        started = now()
        # slot -> worker of this trial (copy rotation: the slot's copy for this trial; else the slot's own worker)
        ws = {slot: self.workers[w] for slot, w in plan.trial_workers(case["id"], pass_idx).items()}
        fps = {v: w.call({"cmd": "prepare", "case": case}, timeout=900)["fingerprint"] for v, w in ws.items()}
        self._check_cancel()
        trial = {
            "case_id": case["id"],
            "pass_idx": pass_idx,
            "session_id": session,
            "started_at": started,
            "fingerprint": fps["main"],
        }
        if len(set(fps.values())) > 1:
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
            for v, w in ((v, ws[v]) for v in VARIANTS):  # control = baseline build: not validated again
                val = w.call(
                    {"cmd": "validate", "samples": plan.validate_samples},
                    timeout=rep_timeout * (plan.validate_samples + 2),
                )
                store.save_validation(case["id"], v, val)
                self._check_cancel()

        rounds = _rep_orders(plan, case["id"], pass_idx, plan.warmup + plan.reps + plan.core_reps)
        trial["first_variant"] = rounds[plan.warmup][0]

        for k in range(plan.warmup):
            for v in rounds[k]:
                ws[v].call({"cmd": "rep"}, timeout=rep_timeout)
                self._check_cancel()

        ms: list[dict] = []
        core: list[dict] = []
        seq = 0
        for rep in range(plan.reps):
            for v in rounds[plan.warmup + rep]:
                ms.append(self._rep(ws[v], v, seq, rep, rep_timeout, bench_cpu, core=False))
                seq += 1
        for rep in range(plan.core_reps):
            for v in rounds[plan.warmup + plan.reps + rep]:
                core.append(self._rep(ws[v], v, seq, rep, rep_timeout, bench_cpu, core=True))
                seq += 1

        errors = {m["error"] for m in ms + core if m.get("error")}
        trial["status"] = "complete" if not errors else "error"
        if errors:
            trial["note"] = "; ".join(sorted(errors))[:500]
        store.save_trial(trial, ms, core)

        # boundary detection on the MEDIAN rep per variant (a single noisy rep must not prune a case)
        med = [
            statistics.median(
                (m.get("init_wall") or 0) + (m.get("calc_wall") or 0)
                for m in ms
                if m["variant"] == v and not m.get("error")
            )
            for v in plan.slots
            if any(m["variant"] == v and not m.get("error") for m in ms)
        ]  # all slots
        if med and max(med) > plan.max_rep_seconds:
            store.prune(
                case["id"],
                f"too_slow: median rep {max(med):.2f}s > {plan.max_rep_seconds}s "
                "(measured, kept; dominating cases skipped)",
            )
        self._set(last_trial=_trial_summary(case["id"], ms))


def _rep_orders(plan: Plan, case_id: str, pass_idx: int, rounds: int) -> list[tuple[str, ...]]:
    """Slot order per round (warmup, reps, core reps) of one trial, deterministic per (seed, case, pass).
    abba (2 slots only): the first slot alternates between passes of a case (start seeded by the case), then
    AB BA AB ... within the trial. random: a random permutation of all slots per round. With 3+ slots a round
    never starts with the slot that ended the previous one: a rep directly after a rep of the same process runs
    measurably faster (warm caches), so back-to-back repeats would add noise. With 2 slots that rule would force
    strict alternation (a fixed pattern again), so there every permutation is allowed."""
    slots = plan.slots
    if plan.order == "random":
        rng = random.Random(f"{plan.seed}-{case_id}-{pass_idx}-order")
        out: list[tuple[str, ...]] = []
        for _ in range(rounds):
            perm = tuple(rng.sample(slots, len(slots)))
            while len(slots) > 2 and out and perm[0] == out[-1][-1]:
                perm = tuple(rng.sample(slots, len(slots)))
            out.append(perm)
        return out
    if len(slots) != 2:
        raise ValueError("order 'abba' supports two slots only; use order = 'random' with control = true")
    first = VARIANTS[(zlib.crc32(f"{plan.seed}-{case_id}".encode()) + pass_idx) % 2]
    second = VARIANTS[1] if first == VARIANTS[0] else VARIANTS[0]
    warm: list[tuple[str, ...]] = [(first, second)] * plan.warmup
    timed: list[tuple[str, ...]] = [((first, second) if r % 2 == 0 else (second, first)) for r in range(plan.reps)]
    core: list[tuple[str, ...]] = [((first, second) if r % 2 == 0 else (second, first)) for r in range(plan.core_reps)]
    return warm + timed + core


def _trial_summary(case_id: str, ms: list[dict]) -> dict:
    out: dict[str, Any] = {"case": case_id}
    for v in sorted({m["variant"] for m in ms}):
        tot = [
            (m.get("init_wall") or 0) + (m.get("calc_wall") or 0)
            for m in ms
            if m["variant"] == v and not m.get("error")
        ]
        out[f"{v}_median_s"] = statistics.median(tot) if tot else None
    for v in ("branch", "control"):
        if out.get("main_median_s") and out.get(f"{v}_median_s"):
            out[f"{v}/main"] = round(out[f"{v}_median_s"] / out["main_median_s"], 4)
    return out


def _ensure_copies(plan: Plan) -> None:
    """Create (or check, reusing valid ones) the file-copy envs the plan's slots run on: with copy rotation the
    pools' <variant>-c<i>, else the <baseline>-aa copy of an A/A campaign or of a control that uses it."""
    if plan.copies > 1:
        pools = plan.slot_pools  # slots on the same variant share its copies: create each once
        for variant, env in dict.fromkeys((plan.slot_envs[s], e) for s, pool in pools.items() for e in pool):
            ensure_copy_env(variant, env)
    elif plan.aa or (plan.control and plan.slot_envs["control"] == aa_env_name(plan.baseline)):
        ensure_aa_env(plan.baseline)


def _write_active(envs: dict) -> None:
    """Tell `pgmbench build` (another process) which envs are in use, so it refuses to replace them."""
    try:
        paths.RESULTS.mkdir(parents=True, exist_ok=True)
        ACTIVE_FILE.write_text(json.dumps({"pid": os.getpid(), "envs": sorted(set(envs.values()))}))
    except OSError:
        pass


def _clear_active() -> None:
    try:
        ACTIVE_FILE.unlink(missing_ok=True)
    except OSError:
        pass


def busy_check(plan: Plan) -> None:
    for name in (plan.baseline, plan.candidate, plan.control_env or plan.baseline):
        check_variant_name(name)


def list_campaigns() -> list[dict]:
    out: list[dict] = []
    if not paths.RESULTS.exists():
        return out
    for d in sorted(paths.RESULTS.iterdir()):
        db = d / "results.sqlite"
        if db.exists():
            s = Store(db, read_only=True)  # never write to (or lock) a live campaign from a request thread
            try:
                plan = s.get_meta("plan") or {}
                out.append(
                    {
                        "campaign": d.name,
                        "plan": plan.get("plan", {}).get("name"),
                        "aa": bool(plan.get("plan", {}).get("aa", False)),
                        "baseline": plan.get("plan", {}).get("baseline", "main"),
                        "candidate": plan_from_raw(plan).slot_envs["branch"] if plan else None,
                        "created_at": s.get_meta("created_at"),
                        **s.counts(),
                    }
                )
            finally:
                s.close()
    return out
