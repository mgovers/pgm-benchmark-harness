# SPDX-FileCopyrightText: Martijn Govers <martygovers@hotmail.com>
#
# SPDX-License-Identifier: MPL-2.0

"""Memory-bandwidth benchmark: child process, run with a variant env's python (power_grid_model + numpy).

JSON lines on stdin / stdout. Commands:
  {"cmd": "prepare", "case": {...}}            generate grid + batch update (gridgen, same as the harness worker)
  {"cmd": "run", "threading": N, "reps": R}     R timed calls of the prepared batch calculation (after 1 warm-up)
  {"cmd": "stream", "seconds": S, "mb": M}      numpy triad on M MB arrays for S seconds: GB/s (bandwidth hog / probe)
  {"cmd": "quit"}
The driver sets this process's CPU affinity between commands; the child itself does not pin.
"""

from __future__ import annotations

import gc
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src" / "pgmbench" / "worker"))
import gridgen  # type: ignore[import-not-found]
from power_grid_model import CalculationMethod, ComponentType, PowerGridModel  # type: ignore[import-not-found]

S: dict = {}


def prepare(case: dict) -> dict:
    t0 = time.perf_counter()
    S.clear()
    gc.collect()
    grid = gridgen.generate_input(case["topology"], case["n_nodes"], case["calc"], case["symmetric"], case["seed"])
    update = gridgen.generate_update(grid, case["calc"], case["symmetric"], case["batch"], case["seed"])
    S.update(case=case, model=PowerGridModel(grid), update=update)
    return {"gen_seconds": time.perf_counter() - t0, "fingerprint": gridgen.fingerprint(grid, update)}


def _calculate(threading: int):
    c, m = S["case"], S["model"]
    kw = {"threading": threading, "update_data": S["update"], "output_component_types": {ComponentType.node}}
    if c["calc"] == "sc":
        return m.calculate_short_circuit(calculation_method=CalculationMethod.iec60909, **kw)
    kw.update(symmetric=c["symmetric"], calculation_method=CalculationMethod[c["method"]])
    fn = m.calculate_power_flow if c["calc"] == "pf" else m.calculate_state_estimation
    return fn(**kw)


def run(threading: int, reps: int) -> dict:
    _calculate(threading)  # warm-up: thread pool, caches, page faults of the output buffers
    wall, cpu = [], []
    for _ in range(reps):
        gc.collect()
        c0, t0 = time.process_time(), time.perf_counter()
        _calculate(threading)
        wall.append(time.perf_counter() - t0)
        cpu.append(time.process_time() - c0)
    return {"wall": wall, "cpu": cpu}


def stream(seconds: float, mb: int, ready: bool = False) -> dict:
    n = int(mb * 1024 * 1024) // 8
    a, b, c = np.zeros(n), np.ones(n), np.full(n, 2.0)
    if ready:  # hog: tell the driver it is running, after allocation and a first pass
        np.multiply(c, 3.0, out=a)
        sys.stdout.write(json.dumps({"ready": True}) + "\n")
        sys.stdout.flush()
    moved, t0 = 0, time.perf_counter()
    while time.perf_counter() - t0 < seconds:
        np.multiply(c, 3.0, out=a)
        np.add(a, b, out=a)  # triad in two passes: 5 x 8 bytes per element (3 reads, 2 writes)
        moved += 5 * 8 * n
    return {"gbps": moved / (time.perf_counter() - t0) / 1e9}


def main() -> None:
    for line in sys.stdin:
        msg = json.loads(line)
        try:
            if msg["cmd"] == "quit":
                break
            cmd = msg["cmd"]
            if cmd == "prepare":
                out = prepare(msg["case"])
            elif cmd == "run":
                out = run(msg["threading"], msg["reps"])
            else:
                out = stream(msg["seconds"], msg["mb"], msg.get("ready", False))
            out["ok"] = True
        except Exception as e:  # noqa: BLE001 -- reported to the driver
            out = {"ok": False, "error": f"{type(e).__name__}: {e}"}
        sys.stdout.write(json.dumps(out) + "\n")
        sys.stdout.flush()


if __name__ == "__main__":
    main()
