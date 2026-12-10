# SPDX-FileCopyrightText: Martijn Govers <martygovers@hotmail.com>
#
# SPDX-License-Identifier: MPL-2.0

"""Benchmark worker: runs inside ONE variant environment (main or branch) and executes commands sent by
the orchestrator as JSON lines on stdin. Replies are JSON lines prefixed with ``@@`` on a private copy of
file descriptor 1; fd 1 itself is redirected to stderr so that C-level writes from the core cannot corrupt
the protocol channel.

Only depends on numpy and power_grid_model so that it runs in the bare variant venvs.

Timing protocol of one repetition (``rep``):
    gc.collect(); gc.disable()
    init  = PowerGridModel(input_data)                         wall time + process CPU cycles
    calc  = model.calculate_*(update_data=..., threading=...)  wall time + process CPU cycles
    gc.enable()
``rep`` with ``core=true`` additionally registers PGM's benchmark logger and reports the C++-side totals
(event 1000 build_model; 1200 total batch calculation in thread, or prepare+math+output phases
(2000+3000+4000) for a single calculation), i.e. the runtime without the
Python wrapper. Those reps are reported separately and never mixed with the plain wall-time reps.
"""

from __future__ import annotations

import gc
import json
import os
import sys
import time
import traceback

# --- protocol channel: keep a private dup of fd 1, then point fd 1 (and sys.stdout) at stderr
_proto_fd = os.dup(1)
os.dup2(2, 1)
_OUT = os.fdopen(_proto_fd, "w", buffering=1, encoding="utf-8")
sys.stdout = sys.stderr

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gridgen
import power_grid_model as pgm
from power_grid_model import CalculationMethod, ComponentType, PowerGridModel

try:  # opt-in benchmark logger (iteration counts + per-phase timings)
    from power_grid_model._core.logger import Logger, LoggerType
except ImportError:  # pragma: no cover
    Logger = LoggerType = None


def reply(obj: dict) -> None:
    _OUT.write("@@" + json.dumps(obj) + "\n")
    _OUT.flush()


class State:
    case: dict | None = None
    input_data: dict | None = None
    update_data: dict | None = None
    grid_key: tuple | None = None
    grid: dict | None = None


S = State()


def _calc_kwargs(case: dict) -> dict:
    kw: dict = {"threading": case.get("threading", -1)}
    if case["calc"] != "sc":
        kw["symmetric"] = case["symmetric"]
        kw["calculation_method"] = CalculationMethod[case["method"]]
    else:
        kw["calculation_method"] = CalculationMethod.iec60909
    out = case.get("output", ["node"])
    if out is not None:
        kw["output_component_types"] = {ComponentType[c] for c in out}
    return kw


def _calculate(model: PowerGridModel, case: dict, update: dict | None):
    kw = _calc_kwargs(case)
    if update is not None:
        kw["update_data"] = update
    if case["calc"] == "pf":
        return model.calculate_power_flow(**kw)
    if case["calc"] == "se":
        return model.calculate_state_estimation(**kw)
    if case["calc"] == "sc":
        return model.calculate_short_circuit(**kw)
    raise ValueError(case["calc"])


def cmd_hello(_: dict) -> dict:
    return {
        "pgm_version": pgm.__version__,
        "numpy_version": np.__version__,
        "pid": os.getpid(),
        "python": sys.version.split()[0],
        "executable": sys.executable,
        "prefix": sys.prefix,
        "pgm_file": pgm.__file__,
        "has_logger": Logger is not None,
        "platform": sys.platform,
        "affinity": sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None,
        "cycles_unit": "tsc" if sys.platform == "win32" else "ns",
        "worker_files": {
            f: gridgen.file_hash(os.path.join(os.path.dirname(os.path.abspath(__file__)), f))
            for f in ("main.py", "gridgen.py")
        },
    }


def cmd_prepare(msg: dict) -> dict:
    case = msg["case"]
    t0 = time.perf_counter()
    load_scale = float(case.get("load_scale", 1.0))
    gkey = (case["topology"], case["n_nodes"], case["calc"], case["symmetric"], case["seed"], load_scale)
    if gkey != S.grid_key:
        S.grid, S.grid_key = None, None
        gc.collect()
        S.grid = gridgen.generate_input(
            case["topology"], case["n_nodes"], case["calc"], case["symmetric"], case["seed"], load_scale=load_scale
        )
        S.grid_key = gkey
    batch = case["batch"]
    S.update_data = None
    if isinstance(batch, int):
        S.update_data = gridgen.generate_update(S.grid, case["calc"], case["symmetric"], batch, case["seed"])
    S.case, S.input_data = case, S.grid
    gc.collect()
    return {
        "fingerprint": gridgen.fingerprint(S.input_data, S.update_data),
        "gen_seconds": time.perf_counter() - t0,
        "n_lines": len(S.input_data[ComponentType.line]),
    }


if sys.platform == "win32":
    import ctypes

    _k32 = ctypes.WinDLL("kernel32")
    _k32.GetCurrentProcess.restype = ctypes.c_void_p  # pseudo-handle -1 must not be truncated to a 32-bit int
    _k32.QueryProcessCycleTime.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_ulonglong)]
    _hproc = _k32.GetCurrentProcess()
    _cyc = ctypes.c_ulonglong()

    def _cycles() -> int:
        """CPU time of this process in reference cycles (QueryProcessCycleTime, which counts at the constant
        TSC rate, not the actual core clock). It only advances while a thread of the process runs, so
        cycles / (wall x TSC rate) estimates the fraction of the wall time the process was scheduled."""
        _k32.QueryProcessCycleTime(_hproc, ctypes.byref(_cyc))
        return _cyc.value
else:

    def _cycles() -> int:
        """Linux (WSL): CPU time of this process in nanoseconds. Not comparable to Windows TSC cycles in
        absolute terms; the analysis estimates the rate per variant, so the scheduled fraction still works."""
        return time.process_time_ns()


def _timed(fn):
    y0 = _cycles()
    w0 = time.perf_counter()
    result = fn()
    w1 = time.perf_counter()
    y1 = _cycles()
    return result, w1 - w0, (y1 - y0) if y0 is not None else None


CORE_INIT = "1000"  # build_model
CORE_BATCH = "1200"  # total_batch_calculation_in_thread
CORE_SINGLE_PHASES = ("2000", "3000", "4000")  # prepare + math_calculation + produce_output


def cmd_rep(msg: dict) -> dict:
    case = S.case
    core = bool(msg.get("core")) and Logger is not None
    res: dict = {"core": core}
    model = None
    gc.collect()
    gc.disable()
    try:
        if core:
            with Logger(LoggerType.benchmark) as log:
                model, res["init_wall"], res["init_cycles"] = _timed(lambda: PowerGridModel(S.input_data))
                if case["batch"] != "init":
                    out, res["calc_wall"], res["calc_cycles"] = _timed(lambda: _calculate(model, case, S.update_data))
                    del out
            parsed = _parse_benchmark_log(log.output)
            res["init_core"] = parsed.get(CORE_INIT)
            if case["batch"] != "init":
                if S.update_data is not None:
                    res["calc_core"] = parsed.get(CORE_BATCH)
                else:  # single calculations do not log a per-thread total: sum the core phases
                    phases = [parsed[k] for k in CORE_SINGLE_PHASES if k in parsed]
                    res["calc_core"] = sum(phases) if phases else None
        else:
            model, res["init_wall"], res["init_cycles"] = _timed(lambda: PowerGridModel(S.input_data))
            if case["batch"] != "init":
                out, res["calc_wall"], res["calc_cycles"] = _timed(lambda: _calculate(model, case, S.update_data))
                del out
    except Exception as e:  # noqa: BLE001 - a failing calculation is a result, not a crash
        res["error"] = f"{type(e).__name__}: {str(e).splitlines()[0][:300] if str(e) else ''}"
    finally:
        gc.enable()
        del model
    return res


def _parse_benchmark_log(text: str) -> dict:
    """Benchmark logger output: lines '<event code>\\t<value>'."""
    out: dict = {}
    for line in text.splitlines():
        parts = line.split("\t")
        if len(parts) < 2:
            continue
        try:
            code, value = int(parts[0].strip()), float(parts[-1].strip())
        except ValueError:
            continue
        out[str(code)] = value
    return out


def _run_logged(case: dict, update: dict | None):
    with Logger(LoggerType.benchmark) as log:
        model = PowerGridModel(S.input_data)
        result = _calculate(model, case, update)
    text = log.output
    return result, _parse_benchmark_log(text), text


ITER_EVENTS = ("3253", "3252")  # iterative_pf_solver_max_num_iter, max_num_iter (SE); max over the batch


def _max_iter(parsed: dict | None):
    if not parsed:
        return None
    vals = [parsed[k] for k in ITER_EVENTS if k in parsed]
    return int(max(vals)) if vals else None


def _slice_update(update: dict, idx: int) -> dict:
    return {k: v[idx : idx + 1] for k, v in update.items()}


def _u(result: dict, scenario: int | None) -> np.ndarray:
    node = result[ComponentType.node]
    if scenario is not None and node.ndim == 2:
        node = node[scenario]
    return np.asarray(node["u_pu"], dtype=float).ravel()


def cmd_validate(msg: dict) -> dict:
    """Untimed apples-to-apples data for the orchestrator/analysis:

    * ``max_iter``: max iteration count over the whole batch (benchmark logger, event 3252/3253);
    * ``samples``: per-scenario iteration counts, each scenario run on its own. If the batch has at most
      ``samples`` scenarios, ALL scenarios are checked; otherwise a seeded random sample (always incl. 0);
    * ``summary``: u_pu of scenario 0 (first 48 values, mean, min) and per checked scenario the mean u_pu,
      so the analysis can also compare result values between the variants (within a tolerance).
    """
    case = S.case
    if case["batch"] == "init":
        return {"skipped": "init-only case"}
    if Logger is None:
        return {"error": "benchmark logger not available in this PGM version"}
    out: dict = {}
    try:
        result, parsed, raw = _run_logged(case, S.update_data)
        out["max_iter"] = _max_iter(parsed)
        out["phases"] = parsed
        out["raw_log_head"] = raw[:2000] if raw else None
        u0 = _u(result, 0 if S.update_data is not None else None)
        out["summary"] = {
            "u_pu_head": u0[:48].tolist(),
            "u_pu_mean": float(np.nanmean(u0)),
            "u_pu_min": float(np.nanmin(u0)),
        }
        del result
        samples = []
        if S.update_data is not None:
            batch = case["batch"]
            n_samples = int(msg.get("samples", 32))
            if batch <= n_samples:
                picks = list(range(batch))
            else:
                rng = np.random.default_rng([case["seed"], batch, 99])
                picks = sorted(set(rng.choice(batch, size=n_samples - 1, replace=False).tolist()) | {0})
            for i in picks:
                r, p, _ = _run_logged(case, _slice_update(S.update_data, i))
                samples.append({"scenario": int(i), "iter": _max_iter(p), "u_pu_mean": float(np.nanmean(_u(r, 0)))})
        out["samples"] = samples
        out["all_scenarios_checked"] = S.update_data is None or len(samples) == case["batch"]
    except Exception as e:  # noqa: BLE001
        out["error"] = f"{type(e).__name__}: {str(e).splitlines()[0][:300] if str(e) else ''}"
    return out


COMMANDS = {"hello": cmd_hello, "prepare": cmd_prepare, "rep": cmd_rep, "validate": cmd_validate}


def main() -> None:
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        msg = json.loads(line)
        if msg.get("cmd") == "exit":
            reply({"ok": True})
            return
        try:
            reply({"ok": True, **COMMANDS[msg["cmd"]](msg)})
        except Exception:  # noqa: BLE001
            reply({"ok": False, "error": traceback.format_exc()[-2000:]})


if __name__ == "__main__":
    main()
