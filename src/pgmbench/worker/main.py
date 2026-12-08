"""Benchmark worker: runs inside ONE variant environment (main or branch) and executes commands sent by
the orchestrator as JSON lines on stdin. Replies are JSON lines prefixed with ``@@`` on stdout.

Only depends on numpy and power_grid_model so that it runs in the bare variant venvs.

Timing protocol of one repetition (``rep``):
    gc.collect(); gc.disable()
    init  = PowerGridModel(input_data)                         (wall + process CPU time)
    calc  = model.calculate_*(update_data=..., threading=...)  (wall + process CPU time)
    gc.enable()
CPU time vs wall time per phase is reported so that preempted (noisy) repetitions can be detected.
"""

from __future__ import annotations

import gc
import json
import os
import sys
import time
import traceback

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gridgen  # noqa: E402

import power_grid_model as pgm  # noqa: E402
from power_grid_model import CalculationMethod, ComponentType, PowerGridModel  # noqa: E402

try:  # opt-in benchmark logger (iteration counts + per-phase timings); absent in old versions
    from power_grid_model._core.logger import Logger, LoggerType  # noqa: E402
except ImportError:  # pragma: no cover
    Logger = LoggerType = None

_OUT = sys.stdout
sys.stdout = sys.stderr  # anything else printed must not corrupt the protocol channel


def reply(obj: dict) -> None:
    _OUT.write("@@" + json.dumps(obj) + "\n")
    _OUT.flush()


class State:
    case: dict | None = None
    key: tuple | None = None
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
    return {"pgm_version": pgm.__version__, "numpy_version": np.__version__, "pid": os.getpid(),
            "python": sys.version.split()[0], "pgm_file": pgm.__file__, "has_logger": Logger is not None}


def cmd_prepare(msg: dict) -> dict:
    case = msg["case"]
    t0 = time.perf_counter()
    gkey = (case["topology"], case["n_nodes"], case["calc"], case["symmetric"], case["seed"])
    if gkey != S.grid_key:
        S.grid, S.grid_key = None, None
        gc.collect()
        S.grid = gridgen.generate_input(case["topology"], case["n_nodes"], case["calc"], case["symmetric"],
                                        case["seed"])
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
        "n_lines": int(len(S.input_data[ComponentType.line])),
    }


if sys.platform == "win32":
    import ctypes

    _k32 = ctypes.WinDLL("kernel32")
    _k32.GetCurrentProcess.restype = ctypes.c_void_p  # pseudo-handle -1 must not be truncated to a 32-bit int
    _k32.QueryProcessCycleTime.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_ulonglong)]
    _hproc = _k32.GetCurrentProcess()
    _cyc = ctypes.c_ulonglong()

    def _cycles() -> int:
        """CPU cycles consumed by this process (QueryProcessCycleTime). Unlike process_time (15.6 ms ticks on
        Windows) this is exact, and it does not advance while the process is descheduled."""
        _k32.QueryProcessCycleTime(_hproc, ctypes.byref(_cyc))
        return _cyc.value
else:  # pragma: no cover
    def _cycles() -> int | None:
        return None


def _timed(fn):
    c0 = time.process_time()
    y0 = _cycles()
    w0 = time.perf_counter()
    result = fn()
    w1 = time.perf_counter()
    y1 = _cycles()
    c1 = time.process_time()
    return result, w1 - w0, c1 - c0, (y1 - y0) if y0 is not None else None


def cmd_rep(_: dict) -> dict:
    case = S.case
    res: dict = {}
    model = None
    gc.collect()
    gc.disable()
    try:
        model, res["init_wall"], res["init_cpu"], res["init_cycles"] = _timed(lambda: PowerGridModel(S.input_data))
        if case["batch"] != "init":
            out, res["calc_wall"], res["calc_cpu"], res["calc_cycles"] = _timed(
                lambda: _calculate(model, case, S.update_data))
            del out
    except Exception as e:  # noqa: BLE001 - a failing calculation is a result, not a crash
        res["error"] = f"{type(e).__name__}: {str(e).splitlines()[0][:300] if str(e) else ''}"
    finally:
        gc.enable()
        del model
    return res


def _parse_benchmark_log(text: str) -> dict:
    """Benchmark logger output: lines '<event code>\\t<value>' (possibly with extra columns)."""
    out: dict = {}
    for line in text.splitlines():
        parts = line.replace(",", "\t").split("\t")
        nums = []
        for p in parts:
            try:
                nums.append(float(p.strip()))
            except ValueError:
                pass
        if len(nums) >= 2 and float(nums[0]).is_integer():
            out[str(int(nums[0]))] = nums[-1]
    return out


def _run_logged(case: dict, update: dict | None):
    if Logger is None:
        model = PowerGridModel(S.input_data)
        return _calculate(model, case, update), None, None
    with Logger(LoggerType.benchmark) as log:
        model = PowerGridModel(S.input_data)
        result = _calculate(model, case, update)
    text = log.output
    return result, _parse_benchmark_log(text), text


ITER_EVENTS = ("3253", "3252")  # iterative_pf_solver_max_num_iter, max_num_iter (SE)


def _max_iter(parsed: dict | None):
    if not parsed:
        return None
    vals = [parsed[k] for k in ITER_EVENTS if k in parsed]
    return int(max(vals)) if vals else None


def _slice_update(update: dict, idx: int) -> dict:
    return {k: v[idx : idx + 1] for k, v in update.items()}


def _summary(result: dict, scenario: int | None) -> dict:
    node = result[ComponentType.node]
    if scenario is not None and node.ndim == 2:
        node = node[scenario]
    u = np.asarray(node["u_pu"], dtype=float)
    return {"u_pu_head": np.round(u.ravel()[:48], 12).tolist(), "u_pu_mean": float(np.nanmean(u)),
            "u_pu_min": float(np.nanmin(u))}


def cmd_validate(msg: dict) -> dict:
    """Untimed run with the benchmark logger: iteration counts (batch max and per sampled scenario),
    per-phase core timings and a small numeric summary of the results."""
    case = S.case
    if case["batch"] == "init":
        return {"skipped": "init-only case"}
    out: dict = {}
    try:
        result, parsed, raw = _run_logged(case, S.update_data)
        out["max_iter"] = _max_iter(parsed)
        out["phases"] = parsed
        out["raw_log_head"] = raw[:2000] if raw else None
        out["summary"] = _summary(result, 0 if S.update_data is not None else None)
        del result
        samples = []
        if S.update_data is not None:
            batch = case["batch"]
            n_samples = min(msg.get("samples", 8), batch)
            rng = np.random.default_rng([case["seed"], batch, 99])
            picks = sorted(set(rng.choice(batch, size=n_samples, replace=False).tolist()) | {0})
            for i in picks:
                r, p, _ = _run_logged(case, _slice_update(S.update_data, i))
                samples.append({"scenario": int(i), "iter": _max_iter(p), "u_pu_mean": _summary(r, 0)["u_pu_mean"]})
        out["samples"] = samples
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
