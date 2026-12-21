# SPDX-FileCopyrightText: Martijn Govers <martygovers@hotmail.com>
#
# SPDX-License-Identifier: MPL-2.0

"""Is PGM limited by memory bandwidth? Three experiments, Windows builds (MSVC / clang-cl) only.

  stream     k = 1..all concurrent numpy triads (one per core): the machine's bandwidth ceiling (GB/s)
  scaling    batch calculation with threading = 1, 2, 4, 6 on P-cores: speed-up per grid size
  interfere  threading = 1 on one P-core while k other cores run a hog:
               - bw hog:    triad on 256 MB arrays (DRAM traffic)
               - cpu hog:   the same triad on 16 KB arrays (stays in L1: no DRAM traffic, same core load / clock)
             bandwidth-bound PGM slows with the bw hog but hardly with the cpu hog; the cpu hog isolates the
             turbo / clock drop that more busy cores cause.

Run:   uv run python tools/membw/run.py --variants final noeig2 [--rounds 3] [--quick]
Out:   results/membw/<stamp>.jsonl (one record per measurement), summary printed by tools/membw/report.py.
Refuses to start on battery; stops between measurements when the machine goes on battery.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import random
import subprocess
import sys
import time
from pathlib import Path

import psutil

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from pgmbench import paths, sysinfo
from pgmbench.build import load_build_infos, to_wsl_path

CHILD = Path(__file__).with_name("child.py")

# Grid sizes from cache-resident to DRAM-sized; batch chosen so each calculation takes roughly 0.2-1 s single-threaded.
CASES = [
    {"calc": "pf", "method": "newton_raphson", "symmetric": False, "topology": "light", "n_nodes": 100, "batch": 2000},
    {"calc": "pf", "method": "newton_raphson", "symmetric": False, "topology": "light", "n_nodes": 10000, "batch": 20},
    {"calc": "pf", "method": "newton_raphson", "symmetric": True, "topology": "light", "n_nodes": 100, "batch": 4000},
    {"calc": "pf", "method": "newton_raphson", "symmetric": True, "topology": "light", "n_nodes": 10000, "batch": 40},
    {"calc": "pf", "method": "linear", "symmetric": False, "topology": "light", "n_nodes": 10000, "batch": 50},
    {"calc": "se", "method": "newton_raphson", "symmetric": False, "topology": "light", "n_nodes": 1000, "batch": 100},
    {"calc": "se", "method": "iterative_linear", "symmetric": True, "topology": "light", "n_nodes": 10000, "batch": 20},
]
QUICK_CASES = [dict(CASES[0], batch=50), dict(CASES[1], n_nodes=1000, batch=5)]
SEED = 20261208


def case_id(c: dict) -> str:
    return f"{c['calc']}.{c['method']}.{'sym' if c['symmetric'] else 'asym'}.n{c['n_nodes']}.b{c['batch']}"


def topology() -> tuple[list[int], list[int]]:
    """(P-core logical processors, one per physical core, the benchmark core first; E-core logical processors)."""
    bench, _ = sysinfo.pick_benchmark_cpu()
    sets = sysinfo.cpu_sets()
    best = max(s["eff"] for s in sets)
    first: dict[int, dict] = {}
    for s in sorted(sets, key=lambda s: s["lp"]):
        first.setdefault(s["core"], s)
    p = [s["lp"] for s in first.values() if s["eff"] == best]
    e = [s["lp"] for s in first.values() if s["eff"] != best]
    p.sort(key=lambda lp: (lp != bench, lp == 0, abs(lp - (bench or 0))))  # bench first, core 0 (interrupts) last
    return p, e


def on_mains() -> bool:
    b = psutil.sensors_battery()
    return b is None or bool(b.power_plugged)


class Child:
    def __init__(self, variant: str, cpus: list[int], high: bool = True):
        info = load_build_infos([variant])[variant]
        self.wsl = info.get("platform") == "wsl"
        if self.wsl:  # Linux process in the WSL VM: pinned to virtual CPUs with taskset, at launch only
            env = [f"LD_LIBRARY_PATH={info['ld_library_path']}"] if info.get("ld_library_path") else []
            cmd = [
                "wsl.exe",
                "-d",
                info.get("wsl_distro", "Ubuntu"),
                "--cd",
                "/",
                "--exec",
                "env",
                *env,
                "taskset",
                "-c",
                ",".join(map(str, cpus)),
                info["python_path"],
                "-I",
                to_wsl_path(CHILD),
            ]
        else:
            cmd = [str(paths.env_python(variant)), "-I", str(CHILD)]
        self.p: subprocess.Popen[str] = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
            cwd=str(ROOT),
        )
        if not self.wsl:
            self.ps = psutil.Process(self.p.pid)
            self.pin(cpus)
            if high:
                sysinfo.set_priority(self.ps, "high")

    def pin(self, cpus: list[int]) -> None:
        assert not self.wsl, "WSL children are pinned at launch"
        self.ps.cpu_affinity(cpus)

    def readline(self) -> str:
        assert self.p.stdout is not None
        return self.p.stdout.readline()

    def send(self, msg: dict) -> None:
        assert self.p.stdin is not None
        self.p.stdin.write(json.dumps(msg) + "\n")
        self.p.stdin.flush()

    def ask(self, msg: dict) -> dict:
        self.send(msg)
        out = json.loads(self.readline())
        if not out.get("ok"):
            raise RuntimeError(out.get("error"))
        return out

    def close(self) -> None:
        if self.p.poll() is None:
            self.p.kill()
            self.p.wait()


class Hogs:
    """k hog processes, one per given logical processor, running until stopped."""

    def __init__(self, variant: str, cpus: list[int], mb: float):
        self.kids = [Child(variant, [lp], high=False) for lp in cpus]
        for k in self.kids:
            k.send({"cmd": "stream", "seconds": 1e9, "mb": mb, "ready": True})
        for k in self.kids:  # all hogs running before the measurement: process start-up takes seconds
            assert json.loads(k.readline()).get("ready")
        time.sleep(0.5 if cpus else 0)

    def stop(self) -> None:
        for k in self.kids:
            k.close()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", nargs="+", default=["final", "noeig2"])
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--quick", action="store_true", help="tiny smoke run: checks the plumbing, numbers meaningless")
    ap.add_argument(
        "--no-pin",
        action="store_true",
        help="scaling: every thread count may use every (v)CPU; the OS places the threads",
    )
    ap.add_argument("--only", nargs="+", choices=["stream", "scaling", "interfere"])
    a = ap.parse_args()
    if not on_mains():
        sys.exit("on battery: not starting (timing on battery is not comparable)")
    for v in a.variants:
        if sysinfo.WINDOWS and not paths.env_python(v).exists() and load_build_infos([v])[v].get("platform") != "wsl":
            sys.exit(f"{v}: no env")
    pcores, ecores = topology()
    bench = pcores[0]
    cases = QUICK_CASES if a.quick else CASES
    reps = 1 if a.quick else a.reps
    rounds = 1 if a.quick else a.rounds
    # PGM's own batch threading on (threads, logical processors): P-cores one per core, then with their
    # hyperthreads, then all physical cores (P and E), then every logical processor
    all_lps = sorted(s["lp"] for s in sysinfo.cpu_sets())
    p_ht = sorted(
        s["lp"]
        for s in sysinfo.cpu_sets()
        if s["lp"] in pcores or s["core"] in {c["core"] for c in sysinfo.cpu_sets() if c["lp"] in pcores}
    )
    base_cfg = [(t, pcores[:t]) for t in (1, 2, 4, 6) if t <= len(pcores)]
    base_cfg += [(len(p_ht), p_ht), (len(pcores + ecores), pcores + ecores), (len(all_lps), all_lps)]
    configs: list[tuple[int, tuple[int, ...]]] = list(dict.fromkeys((t, tuple(c)) for t, c in base_cfg))
    # WSL: virtual CPUs (Hyper-V places them on host cores), so only the thread count is controlled
    n_vcpu = (
        int(subprocess.run(["wsl.exe", "--exec", "nproc"], check=False, capture_output=True, text=True).stdout or 0)
        if any(load_build_infos([v])[v].get("platform") == "wsl" for v in a.variants)
        else 0
    )
    configs_wsl = [(t, tuple(range(t))) for t in (1, 2, 4, 6, 8, 12, 16) if t <= n_vcpu] + (
        [(n_vcpu, tuple(range(n_vcpu)))] if n_vcpu > 16 else []
    )

    # WSL children are pinned with taskset to virtual CPUs 0..n_vcpu-1, not to Windows logical processors
    def is_wsl(v: str) -> bool:
        return load_build_infos([v])[v].get("platform") == "wsl"

    wsl_others = [x for x in range(n_vcpu) if x != bench]
    # other cores (one logical processor each), then the hyperthread siblings, the benchmark core's own last
    sibling = {s["lp"]: s["core"] for s in sysinfo.cpu_sets()}
    rest = sorted((lp for lp in sibling if lp not in pcores + ecores), key=lambda lp: sibling[lp] == sibling[bench])
    others = pcores[1:] + ecores + rest
    ks = [0, 1, 3, len(pcores) - 1, len(pcores) - 1 + len(ecores), len(others)] if not a.quick else [0, 1]
    ks = sorted({k for k in ks if k <= len(others)})
    exps = a.only or ["stream", "scaling", "interfere"]

    out_dir = ROOT / "results" / "membw"
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"{dt.datetime.now():%Y%m%d-%H%M}{'-quick' if a.quick else ''}.jsonl"
    host = {"pcores": pcores, "ecores": ecores, "bench": bench, "host": sysinfo.host_info()}
    f = out.open("a")

    def rec(**kw) -> None:
        kw["t"] = dt.datetime.now().isoformat(timespec="seconds")
        f.write(json.dumps(kw) + "\n")
        f.flush()

    rec(kind="meta", args=vars(a), **host)
    print(f"P-cores {pcores} (bench {bench}), E-cores {ecores} -> {out}", flush=True)
    sysinfo.low_impact_self()
    rng = random.Random(SEED)
    t_start = time.time()

    def guard() -> None:
        while not on_mains():
            print("on battery: waiting", flush=True)
            time.sleep(60)

    for r in range(rounds):
        # stream ceiling: k triads on k distinct cores (P first, then E)
        if "stream" in exps:
            for k in range(1, len(pcores + ecores) + 1) if not a.quick else (1, 2):
                guard()
                cpus = list(range(k)) if is_wsl(a.variants[0]) else (pcores + ecores)[:k]
                if len(cpus) < k:
                    break
                kids = [Child(a.variants[0], [lp]) for lp in cpus]
                for kid in kids:
                    kid.send({"cmd": "stream", "seconds": 2.0 if a.quick else 6.0, "mb": 256})
                gbps = [json.loads(kid.readline())["gbps"] for kid in kids]
                for kid in kids:
                    kid.close()
                rec(kind="stream", round=r, k=k, cpus=cpus, gbps=gbps, total=sum(gbps))
                print(f"r{r} stream k={k}: {sum(gbps):.1f} GB/s", flush=True)

        jobs = [(v, c) for v in a.variants for c in cases]
        rng.shuffle(jobs)
        for v, c in jobs:
            guard()
            if "scaling" in exps:
                cfg = configs_wsl if load_build_infos([v])[v].get("platform") == "wsl" else configs
                if a.no_pin:  # thread counts only; all (v)CPUs allowed, as a user runs PGM
                    allowed = tuple(range(n_vcpu)) if cfg is configs_wsl else tuple(all_lps)
                    cfg = [(t, allowed) for t, _ in cfg]
                for t, lps in rng.sample(cfg, len(cfg)):
                    # fresh process pinned before the model is built: re-pinning a process afterwards
                    # leaves PGM's batch threads on the old core (Windows), so no speed-up
                    sk = Child(v, list(lps))
                    try:
                        prep = sk.ask({"cmd": "prepare", "case": dict(c, seed=SEED)})
                        res = sk.ask({"cmd": "run", "threading": t, "reps": reps})
                    finally:
                        sk.close()
                    base = {"round": r, "variant": v, "case": case_id(c), "fingerprint": prep["fingerprint"]}
                    rec(kind="scaling", threads=t, cpus=list(lps), pinned=not a.no_pin, **base, **res)
                    print(f"r{r} {v} {case_id(c)} t={t}: {min(res['wall']):.3f}s", flush=True)
            if "interfere" not in exps:
                continue
            kid = Child(v, [bench])
            try:
                prep = kid.ask({"cmd": "prepare", "case": dict(c, seed=SEED)})
                base = {"round": r, "variant": v, "case": case_id(c), "fingerprint": prep["fingerprint"]}
                if "interfere" in exps:
                    for hog, k in rng.sample([(h, k) for h in ("bw", "cpu") for k in ks], 2 * len(ks)):
                        if hog == "cpu" and k == 0:
                            continue  # same as bw k=0
                        hog_cpus = (wsl_others if is_wsl(v) else others)[:k]
                        if len(hog_cpus) < k:
                            continue  # fewer virtual CPUs in WSL than host logical processors
                        hogs = Hogs(v, hog_cpus, 256 if hog == "bw" else 1 / 64)
                        try:
                            res = kid.ask({"cmd": "run", "threading": 1, "reps": reps})
                        finally:
                            hogs.stop()
                        rec(kind="interfere", hog=hog if k else "none", k=k, **base, **res)
                        print(f"r{r} {v} {case_id(c)} {hog} k={k}: {min(res['wall']):.3f}s", flush=True)
            finally:
                kid.close()
        print(f"round {r} done after {(time.time() - t_start) / 60:.1f} min", flush=True)
    f.close()
    print(f"done: {out}")


if __name__ == "__main__":
    main()
