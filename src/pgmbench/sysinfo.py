# SPDX-FileCopyrightText: Martijn Govers <martygovers@hotmail.com>
#
# SPDX-License-Identifier: MPL-2.0

"""Host introspection and process placement (Windows-first, degrades gracefully elsewhere).

Capabilities per host: Windows pins to a chosen P-core and sets priority classes (errors are fatal, as the
measurement relies on them). Linux pins with sched_setaffinity (psutil) and sets nice values best effort
(raising priority needs privileges). macOS has no CPU affinity API: workers are not pinned (bench_cpu None,
recorded as ``cpu_pinning: false`` in the session's host info) and nice values are set best effort.
"""

from __future__ import annotations

import ctypes
import datetime as dt
import os
import platform
import struct

import psutil

from pgmbench.paths import HOST

WINDOWS = HOST == "windows"
CAN_PIN = hasattr(psutil.Process, "cpu_affinity")  # Windows, Linux; not macOS
# priority level -> Windows priority class (psutil attribute name) / POSIX nice value
_PRIORITY = {
    "idle": ("IDLE_PRIORITY_CLASS", 19),
    "below_normal": ("BELOW_NORMAL_PRIORITY_CLASS", 10),
    "high": ("HIGH_PRIORITY_CLASS", -10),
}
_warned: set[str] = set()


def set_priority(p: psutil.Process, level: str) -> None:
    """Windows: priority class (errors propagate). POSIX: nice value, best effort: lowering is always
    allowed, raising needs root/CAP_SYS_NICE, so a refusal only warns (once per level)."""
    win_class, nice = _PRIORITY[level]
    if WINDOWS:
        p.nice(getattr(psutil, win_class))
        return
    try:
        p.nice(nice)
    except psutil.AccessDenied:
        if level not in _warned:
            _warned.add(level)
            print(f"WARNING: no permission to set nice {nice} ({level}); processes keep their nice value")


def cpu_sets() -> list[dict]:
    """Logical processors with their physical core index and efficiency class (Windows only).

    On hybrid Intel CPUs, P-cores have a higher EfficiencyClass than E-cores. Pinning both variants to
    the same P-core removes the largest single source of run-to-run variance on such machines.
    """
    if not WINDOWS:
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


def pick_benchmark_cpu() -> tuple[int | None, list[int]]:
    """Return (benchmark logical processor, all other logical processors); (None, []) if this OS cannot pin.

    Picks a performance core that is not physical core 0 (which takes most interrupts/DPCs), and the
    first logical processor of it. Outside Windows every logical processor counts as its own core (no SMT
    sibling or E-core detection).
    """
    if not CAN_PIN:
        return None, []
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
    set_priority(p, "idle")
    print(f"low impact: idle priority, logical processors {others} (benchmark core LP {lp} excluded)")


def place_worker(pid: int, lp: int | None) -> None:
    p = psutil.Process(pid)
    if lp is not None:
        p.cpu_affinity([lp])
    set_priority(p, "high")


def check_placement(pid: int, lp: int | None) -> dict:
    """Verify affinity and priority of the process that actually runs the benchmark (the priority is only
    enforced on Windows; elsewhere it is recorded as the nice value)."""
    p = psutil.Process(pid)
    aff = p.cpu_affinity() if CAN_PIN else None
    prio = p.nice()
    ok = (lp is None or aff == [lp]) and (not WINDOWS or prio == psutil.HIGH_PRIORITY_CLASS)
    return {"ok": ok, "affinity": aff, "priority": int(prio)}


def place_controller(others: list[int]) -> None:
    """Keep the controller/REST server off the benchmark core and at lower priority (Windows only: a POSIX
    nice value is inherited by the workers it spawns, and raising it back needs privileges)."""
    p = psutil.Process()
    try:
        if others:
            p.cpu_affinity(others)
        if WINDOWS:
            set_priority(p, "below_normal")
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
        "cpu_pinning": CAN_PIN,
        "memory_gb": round(vm.total / 2**30, 1),
        "power_plugged": getattr(psutil.sensors_battery(), "power_plugged", None)
        if hasattr(psutil, "sensors_battery")
        else None,
    }


def parse_stop_at(value: str | None, now: dt.datetime | None = None) -> dt.datetime | None:
    """'never' -> None; '07:30' or '07:30:00' -> next occurrence (local time); '+8h' / '+90m' relative (unit
    required); anything else must be an ISO datetime.

    A clock time is today if it is not strictly in the past, else tomorrow (overnight use: start 22:00, stop 07:00).
    'HH:MM' compares at minute resolution, so starting anywhere within minute HH:MM yields today's HH:MM, i.e. "stop
    immediately", instead of rolling over to tomorrow. 'HH:MM:SS' compares at second resolution."""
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
        ref = now if len(parts) == 3 else now.replace(second=0, microsecond=0)
        return t if t >= ref else t + dt.timedelta(days=1)
    try:
        return dt.datetime.fromisoformat(value)
    except ValueError as e:
        raise ValueError(f"cannot parse stop time {value!r}: use 07:30, +8h, +90m, ISO datetime or never") from e
