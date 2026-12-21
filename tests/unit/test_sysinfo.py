# SPDX-FileCopyrightText: Martijn Govers <martygovers@hotmail.com>
#
# SPDX-License-Identifier: MPL-2.0

from __future__ import annotations

import datetime as dt
import os
import sys
from types import SimpleNamespace
from typing import Any

import psutil
import pytest

from pgmbench import sysinfo

NOW = dt.datetime(2026, 12, 10, 22, 15, 0)


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (None, None),
        ("", None),
        ("never", None),
        (" None ", None),
        ("07:30", dt.datetime(2026, 12, 11, 7, 30)),  # next occurrence: tomorrow
        ("23:00:30", dt.datetime(2026, 12, 10, 23, 0, 30)),  # later today
        ("+8h", NOW + dt.timedelta(hours=8)),
        ("+90m", NOW + dt.timedelta(minutes=90)),
        ("+1.5H", NOW + dt.timedelta(hours=1.5)),
        ("2026-12-11T06:00", dt.datetime(2026, 12, 11, 6, 0)),
    ],
)
def test_parse_stop_at(value: str | None, expected: dt.datetime | None) -> None:
    assert sysinfo.parse_stop_at(value, now=NOW) == expected


@pytest.mark.parametrize(
    ("now", "value", "expected"),
    [
        (dt.datetime(2026, 12, 10, 7, 30, 0), "07:30", dt.datetime(2026, 12, 10, 7, 30)),  # exactly HH:MM: today
        (dt.datetime(2026, 12, 10, 7, 30, 42), "07:30", dt.datetime(2026, 12, 10, 7, 30)),  # within the minute: today
        (dt.datetime(2026, 12, 10, 7, 31, 0), "07:30", dt.datetime(2026, 12, 11, 7, 30)),  # past: tomorrow
        (dt.datetime(2026, 12, 10, 7, 29, 59), "07:30", dt.datetime(2026, 12, 10, 7, 30)),  # future: today
        (dt.datetime(2026, 12, 10, 22, 0, 0), "07:00", dt.datetime(2026, 12, 11, 7, 0)),  # overnight
        (dt.datetime(2026, 12, 10, 7, 30, 0), "07:30:00", dt.datetime(2026, 12, 10, 7, 30)),
        (dt.datetime(2026, 12, 10, 7, 30, 1), "07:30:00", dt.datetime(2026, 12, 11, 7, 30)),
    ],
)
def test_parse_stop_at_clock_boundaries(now: dt.datetime, value: str, expected: dt.datetime) -> None:
    assert sysinfo.parse_stop_at(value, now=now) == expected


@pytest.mark.parametrize(
    ("value", "msg"), [("+8", "needs a unit"), ("7:30:00:00", "cannot parse"), ("tomorrow", "cannot parse")]
)
def test_parse_stop_at_errors(value: str, msg: str) -> None:
    with pytest.raises(ValueError, match=msg):
        sysinfo.parse_stop_at(value, now=NOW)


def test_parse_stop_at_default_now() -> None:
    t = sysinfo.parse_stop_at("+1m")
    assert t is not None and t > dt.datetime.now()


def test_cpu_sets_real() -> None:
    sets = sysinfo.cpu_sets()
    assert sets and all({"lp", "core", "eff"} <= set(s) for s in sets)
    lp, others = sysinfo.pick_benchmark_cpu()
    assert lp not in others and lp in {s["lp"] for s in sets}


def test_cpu_sets_non_windows(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sysinfo, "WINDOWS", False)
    assert sysinfo.cpu_sets() == [{"lp": i, "core": i, "eff": 0} for i in range(os.cpu_count() or 1)]


@pytest.mark.skipif(sys.platform != "win32", reason="Windows CPU set API")
def test_cpu_sets_api_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    class K32:
        def GetSystemCpuSetInformation(self, *a: Any) -> int:
            return 0

    monkeypatch.setattr(sysinfo.ctypes, "WinDLL", lambda *a, **k: K32())
    assert len(sysinfo.cpu_sets()) == (os.cpu_count() or 1)


def test_pick_benchmark_cpu_hybrid(monkeypatch: pytest.MonkeyPatch) -> None:
    # P-cores 0..3 (eff 1, two LPs each), E-cores 4..7 (eff 0)
    sets = [{"lp": 2 * c + k, "core": c, "eff": 1} for c in range(4) for k in range(2)]
    sets += [{"lp": 8 + c, "core": 4 + c, "eff": 0} for c in range(4)]
    monkeypatch.setattr(sysinfo, "cpu_sets", lambda: sets)
    lp, others = sysinfo.pick_benchmark_cpu()
    assert lp == 4  # core 2: the middle of P-cores 1..3 (core 0 takes the interrupts)
    assert 5 not in others and lp not in others and len(others) == len(sets) - 2
    monkeypatch.setattr(sysinfo, "cpu_sets", lambda: [{"lp": 0, "core": 0, "eff": 0}])
    assert sysinfo.pick_benchmark_cpu() == (0, [])
    monkeypatch.setattr(sysinfo, "cpu_sets", list)
    assert sysinfo.pick_benchmark_cpu() == (0, [])


class FakeProc:
    def __init__(
        self, aff: list[int] | None = None, nice: int = psutil.NORMAL_PRIORITY_CLASS if sys.platform == "win32" else 0
    ) -> None:
        self.aff = aff or [0, 1]
        self.prio = nice
        self.fail = False

    def cpu_affinity(self, cpus: list[int] | None = None) -> list[int] | None:
        if self.fail:
            raise psutil.AccessDenied(1)
        if cpus is None:
            return self.aff
        self.aff = cpus
        return None

    def nice(self, value: int | None = None) -> int | None:
        if value is None:
            return self.prio
        self.prio = value
        return None


def test_placement_helpers(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    proc = FakeProc()
    monkeypatch.setattr(sysinfo.psutil, "Process", lambda pid=None: proc)
    monkeypatch.setattr(sysinfo, "pick_benchmark_cpu", lambda: (2, [0, 1, 3]))
    sysinfo.place_worker(123, 2)
    assert proc.aff == [2]
    ok = sysinfo.check_placement(123, 2)
    assert ok["ok"] and ok["affinity"] == [2]
    assert not sysinfo.check_placement(123, 3)["ok"]
    sysinfo.place_worker(123, None)
    sysinfo.place_controller([0, 1])
    assert proc.aff == [0, 1]
    proc.fail = True
    sysinfo.place_controller([0, 1])  # tolerated
    proc.fail = False
    sysinfo.low_impact_self()
    assert proc.aff == [0, 1, 3] and "low impact" in capsys.readouterr().out
    monkeypatch.setattr(sysinfo, "pick_benchmark_cpu", lambda: (0, []))
    sysinfo.place_controller([])
    sysinfo.low_impact_self()


def test_placement_non_windows(monkeypatch: pytest.MonkeyPatch) -> None:
    proc = FakeProc(nice=0)
    monkeypatch.setattr(sysinfo.psutil, "Process", lambda pid=None: proc)
    monkeypatch.setattr(sysinfo, "WINDOWS", False)
    sysinfo.place_worker(1, 0)
    assert proc.prio == -10 and sysinfo.check_placement(1, 0)["ok"]  # POSIX: nice value, priority not enforced


def test_check_placement_real_process() -> None:
    p = sysinfo.check_placement(os.getpid(), None)
    assert set(p) == {"ok", "affinity", "priority"} and p["affinity"]


def test_host_info(monkeypatch: pytest.MonkeyPatch) -> None:
    h = sysinfo.host_info()
    assert h["logical_cpus"] >= 1 and h["memory_gb"] > 0 and h["efficiency_classes"]
    monkeypatch.setattr(sysinfo.psutil, "sensors_battery", lambda: SimpleNamespace(power_plugged=True))
    assert sysinfo.host_info()["power_plugged"] is True
    monkeypatch.delattr(sysinfo.psutil, "sensors_battery")
    assert sysinfo.host_info()["power_plugged"] is None


@pytest.mark.skipif(sys.platform != "win32", reason="Windows CPU set API")
def test_cpu_sets_parses_records(monkeypatch: pytest.MonkeyPatch) -> None:
    import ctypes
    import struct

    def record(typ: int, group: int, lp: int, core: int, eff: int) -> bytes:
        body = struct.pack("<IHBBBBBB", 256 + lp, group, lp, core, 0, 0, eff, 0)
        return struct.pack("<II", 32, typ) + body + bytes(32 - 8 - len(body))

    raw = record(0, 0, 0, 0, 1) + record(0, 0, 1, 0, 1) + record(1, 0, 9, 9, 9) + record(0, 1, 2, 2, 1)
    raw += struct.pack("<II", 0, 0) + record(0, 0, 3, 1, 0)  # size 0 ends the list

    class K32:
        def GetSystemCpuSetInformation(self, buf: Any, length: Any, needed: Any, process: Any, flags: int) -> int:
            needed._obj.value = len(raw)
            if buf is None:
                return 0
            ctypes.memmove(buf, raw, len(raw))
            return 1

    monkeypatch.setattr(sysinfo.ctypes, "WinDLL", lambda *a, **k: K32())
    # other record types and processor groups are skipped; a zero size ends the walk
    assert sysinfo.cpu_sets() == [{"lp": 0, "core": 0, "eff": 1}, {"lp": 1, "core": 0, "eff": 1}]


def test_no_pinning_host(monkeypatch: pytest.MonkeyPatch) -> None:
    """macOS: no CPU affinity API, workers are not pinned."""
    proc = FakeProc(nice=0)
    monkeypatch.setattr(sysinfo, "CAN_PIN", False)
    monkeypatch.setattr(sysinfo, "WINDOWS", False)
    monkeypatch.setattr(sysinfo.psutil, "Process", lambda pid=None: proc)
    assert sysinfo.pick_benchmark_cpu() == (None, [])
    sysinfo.place_worker(1, None)
    assert sysinfo.check_placement(1, None) == {"ok": True, "affinity": None, "priority": -10}
    monkeypatch.setattr(sysinfo.psutil, "virtual_memory", lambda: SimpleNamespace(total=2**30))
    assert sysinfo.host_info()["cpu_pinning"] is False


def test_set_priority_posix(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    monkeypatch.setattr(sysinfo, "WINDOWS", False)
    monkeypatch.setattr(sysinfo, "_warned", set())
    proc = FakeProc(nice=0)
    sysinfo.set_priority(proc, "idle")  # type: ignore[arg-type]
    assert proc.prio == 19
    sysinfo.set_priority(proc, "below_normal")  # type: ignore[arg-type]
    assert proc.prio == 10

    class Unprivileged(FakeProc):
        def nice(self, value: int | None = None) -> int | None:
            if value is not None and value < 0:
                raise psutil.AccessDenied(1)
            return super().nice(value)

    p = Unprivileged(nice=0)
    sysinfo.set_priority(p, "high")  # type: ignore[arg-type]
    sysinfo.set_priority(p, "high")  # type: ignore[arg-type]
    out = capsys.readouterr().out
    assert p.prio == 0 and out.count("WARNING: no permission to set nice -10 (high)") == 1  # warned once
    # the controller keeps its nice value on POSIX (the workers would inherit it)
    monkeypatch.setattr(sysinfo.psutil, "Process", lambda pid=None: p)
    sysinfo.place_controller([0, 1])
    assert p.aff == [0, 1] and p.prio == 0


def test_set_priority_windows(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sysinfo, "WINDOWS", True)
    monkeypatch.setattr(sysinfo.psutil, "HIGH_PRIORITY_CLASS", 128, raising=False)
    proc = FakeProc()
    sysinfo.set_priority(proc, "high")  # type: ignore[arg-type]
    assert proc.prio == 128
