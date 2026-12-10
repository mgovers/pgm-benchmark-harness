# SPDX-FileCopyrightText: Martijn Govers <martygovers@hotmail.com>
#
# SPDX-License-Identifier: MPL-2.0

"""Host introspection and process placement (Windows-first, degrades gracefully elsewhere)."""

from __future__ import annotations

import ctypes
import datetime as dt
import os
import platform
import struct
import sys

import psutil


def cpu_sets() -> list[dict]:
    """Logical processors with their physical core index and efficiency class (Windows only).

    On hybrid Intel CPUs, P-cores have a higher EfficiencyClass than E-cores. Pinning both variants to
    the same P-core removes the largest single source of run-to-run variance on such machines.
    """
    if sys.platform != "win32":
        return [{"lp": i, "core": i, "eff": 0} for i in range(os.cpu_count() or 1)]
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    needed = ctypes.c_ulong(0)
    k32.GetSystemCpuSetInformation(None, 0, ctypes.byref(needed), None, 0)
    buf = ctypes.create_string_buffer(needed.value)
    if not k32.GetSystemCpuSetInformation(buf, needed, ctypes.byref(needed), None, 0):
        return [{"lp": i, "core": i, "eff": 0} for i in range(os.cpu_count() or 1)]
    raw = buf.raw[: needed.value]
    out, off = [], 0
    while off < len(raw):
        size, typ = struct.unpack_from("<II", raw, off)
        if size == 0:
            break
        if typ == 0:  # CpuSetInformation
            _id, group, lp, core, _llc, _numa, eff, _flags = struct.unpack_from("<IHBBBBBB", raw, off + 8)
            if group == 0:
                out.append({"lp": lp, "core": core, "eff": eff})
        off += size
    return out


def pick_benchmark_cpu() -> tuple[int, list[int]]:
    """Return (benchmark logical processor, all other logical processors).

    Picks a performance core that is not physical core 0 (which takes most interrupts/DPCs), and the
    first logical processor of it.
    """
    sets = cpu_sets()
    if not sets:
        return 0, []
    best_eff = max(s["eff"] for s in sets)
    p_cores = sorted({s["core"] for s in sets if s["eff"] == best_eff})
    candidates = [c for c in p_cores if c != 0] or p_cores
    core = candidates[len(candidates) // 2]  # a P-core in the middle of the range
    lp = min(s["lp"] for s in sets if s["core"] == core)
    siblings = {s["lp"] for s in sets if s["core"] == core}
    others = sorted(s["lp"] for s in sets if s["lp"] not in siblings)
    return lp, others


def low_impact_self() -> None:
    """Idle priority and every logical processor except the benchmark core's (inherited by child processes,
    i.e. the whole compiler tree on Windows)."""
    lp, others = pick_benchmark_cpu()
    p = psutil.Process()
    if others:
        p.cpu_affinity(others)
    if sys.platform == "win32":
        p.nice(psutil.IDLE_PRIORITY_CLASS)
    print(f"low impact: idle priority, logical processors {others} (benchmark core LP {lp} excluded)")


def place_worker(pid: int, lp: int | None) -> None:
    p = psutil.Process(pid)
    if lp is not None:
        p.cpu_affinity([lp])
    if sys.platform == "win32":
        p.nice(psutil.HIGH_PRIORITY_CLASS)


def check_placement(pid: int, lp: int | None) -> dict:
    """Verify affinity and priority of the process that actually runs the benchmark."""
    p = psutil.Process(pid)
    aff = p.cpu_affinity()
    prio = p.nice()
    ok = (lp is None or aff == [lp]) and (sys.platform != "win32" or prio == psutil.HIGH_PRIORITY_CLASS)
    return {"ok": ok, "affinity": aff, "priority": int(prio)}


def place_controller(others: list[int]) -> None:
    """Keep the controller/REST server off the benchmark core and at lower priority."""
    p = psutil.Process()
    try:
        if others:
            p.cpu_affinity(others)
        if sys.platform == "win32":
            p.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    except psutil.Error, OSError:
        pass


def host_info() -> dict:
    vm = psutil.virtual_memory()
    sets = cpu_sets()
    return {
        "hostname": platform.node(),
        "platform": platform.platform(),
        "processor": platform.processor(),
        "logical_cpus": psutil.cpu_count(),
        "physical_cpus": psutil.cpu_count(logical=False),
        "efficiency_classes": sorted({s["eff"] for s in sets}),
        "memory_gb": round(vm.total / 2**30, 1),
        "power_plugged": getattr(psutil.sensors_battery(), "power_plugged", None)
        if hasattr(psutil, "sensors_battery")
        else None,
    }


def parse_stop_at(value: str | None, now: dt.datetime | None = None) -> dt.datetime | None:
    """'never' -> None; '07:30' or '07:30:00' -> next occurrence (local time); '+8h' / '+90m' relative (unit
    required); anything else must be an ISO datetime."""
    if not value:
        return None
    now = now or dt.datetime.now()
    value = value.strip()
    if value.lower() in ("never", "none", ""):
        return None
    if value.startswith("+"):
        unit = value[-1].lower()
        if unit not in ("h", "m"):
            raise ValueError(f"relative stop time needs a unit: '+8h' or '+90m', got {value!r}")
        num = float(value[1:-1])
        return now + (dt.timedelta(hours=num) if unit == "h" else dt.timedelta(minutes=num))
    if "T" not in value and "-" not in value and ":" in value:
        parts = [int(x) for x in value.split(":")]
        if len(parts) not in (2, 3):
            raise ValueError(f"cannot parse stop time {value!r}")
        h, m, sec = (parts + [0])[:3]
        t = now.replace(hour=h, minute=m, second=sec, microsecond=0)
        return t if t > now else t + dt.timedelta(days=1)
    try:
        return dt.datetime.fromisoformat(value)
    except ValueError as e:
        raise ValueError(f"cannot parse stop time {value!r}: use 07:30, +8h, +90m, ISO datetime or never") from e
