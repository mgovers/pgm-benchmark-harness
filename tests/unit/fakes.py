# SPDX-FileCopyrightText: Martijn Govers <martygovers@hotmail.com>
#
# SPDX-License-Identifier: MPL-2.0

"""In-process stand-in for ``runner.Worker``: answers the worker protocol (hello / prepare / validate / rep)
with deterministic synthetic timings, and lets a test inject failures per (case, command)."""

from __future__ import annotations

import math
import random
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, ClassVar

from pgmbench import runner


@dataclass
class Script:
    """Behaviour of all fake workers of one test."""

    effect: dict[str, float] = field(default_factory=lambda: {"main": 1.0, "branch": 0.95, "control": 1.0})
    noise: float = 0.001  # SD of the log of every rep time
    rep_seconds: float | None = None  # fixed rep time (default: from the case's cost estimate)
    # (case_id or "*", cmd) -> exceptions to raise, consumed one per matching call
    fail: dict[tuple[str, str], list[BaseException]] = field(default_factory=dict)
    fingerprints: dict[tuple[str, str], str] = field(default_factory=dict)  # (slot, case_id) -> fingerprint
    rep_error: dict[str, str] = field(default_factory=dict)  # case_id -> error text of every rep
    max_iter: dict[tuple[str, str], int] = field(default_factory=dict)  # (slot, case_id) -> iterations
    spawn_fail: int = 0  # number of Worker() constructions that raise OSError
    worker_files: dict | None = None  # reported by hello (default: the harness fingerprint)
    numpy: dict[str, str] = field(default_factory=dict)  # env -> numpy version
    on_call: Callable[[FakeWorker, dict], None] | None = None
    calls: list[tuple[str, str, str | None]] = field(default_factory=list)  # (slot, cmd, case id)


class FakeWorker:
    script: ClassVar[Script] = Script()
    instances: ClassVar[list[FakeWorker]] = []

    def __init__(self, variant: str, bench_cpu: int | None, env: str | None = None, own_group: bool = False):
        self.variant = variant
        self.env = env or variant
        self.bench_cpu = bench_cpu
        self.own_group = own_group
        self.case: dict | None = None
        self.killed = False
        self.closed = False
        self.rng = random.Random(f"{variant}-{len(FakeWorker.instances)}")
        FakeWorker.instances.append(self)
        if self.script.spawn_fail > 0:
            self.script.spawn_fail -= 1
            raise OSError("cannot start the worker")

    def hello(self) -> dict:
        files = self.script.worker_files if self.script.worker_files is not None else runner.harness_fingerprint()
        return {
            "pid": 4242,
            "placement": {"ok": True, "affinity": [self.bench_cpu], "priority": 128},
            "worker_files": files,
            "numpy_version": self.script.numpy.get(self.env, "2.5.5"),
        }

    def _raise_if_scripted(self, cmd: str) -> None:
        cid = self.case["id"] if self.case else None
        for key in ((cid, cmd), ("*", cmd)):
            pending = self.script.fail.get(key)  # type: ignore[arg-type]
            if pending:
                raise pending.pop(0)

    def call(self, msg: dict, timeout: float | None = None) -> dict[str, Any]:
        cmd = msg["cmd"]
        if cmd == "prepare":
            self.case = msg["case"]
        cid = self.case["id"] if self.case else None
        self.script.calls.append((self.variant, cmd, cid))
        if self.script.on_call:
            self.script.on_call(self, msg)
        self._raise_if_scripted(cmd)
        if self.case is None or cid is None:
            return {"ok": True}  # hello / exit
        case: dict = self.case
        if cmd == "prepare":
            return {"ok": True, "fingerprint": self.script.fingerprints.get((self.variant, cid), f"fp-{cid}")}
        if cmd == "validate":
            if case["batch"] == "init":
                return {"ok": True, "skipped": "init-only case"}
            it = self.script.max_iter.get((self.variant, cid), 3 if case["iterative"] else None)
            return {
                "ok": True,
                "max_iter": it,
                "summary": {"u_pu_mean": 1.0},
                "samples": [{"scenario": 0, "iter": it, "u_pu_mean": 1.0}],
                "all_scenarios_checked": True,
            }
        if cmd == "rep":
            base = self.script.rep_seconds if self.script.rep_seconds is not None else case["cost"] * 1e-6
            t = base * self.script.effect.get(self.variant, 1.0) * math.exp(self.rng.gauss(0, self.script.noise))
            init = case["batch"] == "init"
            out: dict[str, Any] = {
                "ok": True,
                "init_wall": t if init else 1e-6,
                "calc_wall": None if init else t,
                "init_cycles": int(3e9 * (t if init else 1e-6)),
                "calc_cycles": None if init else int(3e9 * t),
            }
            if msg.get("core"):
                out.update(init_core=0.9 * out["init_wall"], calc_core=None if init else 0.9 * t)
            if cid in self.script.rep_error:
                out["error"] = self.script.rep_error[cid]
            return out
        return {"ok": True}

    def kill(self) -> None:
        self.killed = True

    def close(self) -> None:
        self.closed = True
