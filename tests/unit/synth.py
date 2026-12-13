# SPDX-FileCopyrightText: Martijn Govers <martygovers@hotmail.com>
#
# SPDX-License-Identifier: MPL-2.0

"""Synthetic campaigns and build infos for the tests (no PGM build, no worker process).

``make_campaign`` writes a campaign database through the real ``Store`` API with known, seeded effects per case
family, so the statistics have a ground truth:

* ``pf.linear``          branch 6% faster  -> improvement
* ``pf.newton_raphson``  branch 6% slower  -> regression
* ``se.*``               no difference     -> equivalent
* init-only cases        no difference
* ``noisy`` cases (radial, n=10, single) get a 5% trial-to-trial SD -> inconclusive
"""

from __future__ import annotations

import datetime as dt
import json
import math
import random
from pathlib import Path
from typing import Any

from pgmbench import paths
from pgmbench.plan import expand, plan_from_raw
from pgmbench.store import SCHEMA_VERSION, Store

TSC_HZ = 3.0e9

DIMS: dict[str, Any] = {
    "calc": ["pf", "se"],
    "symmetric": [True, False],
    "topology": ["radial", "heavy"],
    "n_nodes": [10, 100, 1000, 10000],
    "batch": ["init", "single", 1, 10, 100],
    "threading": [-1],
}
METHODS = {"pf": ["newton_raphson", "linear"], "se": ["iterative_linear"], "sc": ["iec60909"]}


def toml_value(v: Any) -> str:
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, str):
        return json.dumps(v)
    if isinstance(v, list):
        return "[" + ", ".join(toml_value(x) for x in v) + "]"
    return repr(v)


def write_plan(
    folder: Path, name: str, plan: dict | None = None, dims: dict | None = None, methods: dict | None = None
) -> Path:
    """A plan TOML file (load_plan accepts its path)."""
    plan = {"name": name, "reps": 3, "core_reps": 0, "warmup": 1, "passes": 1, "cooldown_s": 0.0, **(plan or {})}
    lines = ["[plan]"] + [f"{k} = {toml_value(v)}" for k, v in plan.items() if v is not None]
    lines += ["", "[dims]"] + [f"{k} = {toml_value(v)}" for k, v in (dims or SMALL_DIMS).items()]
    if methods is not None:
        lines += ["", "[methods]"] + [f"{k} = {toml_value(v)}" for k, v in methods.items()]
    folder.mkdir(parents=True, exist_ok=True)
    p = folder / f"{name}.toml"
    p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return p


SMALL_DIMS: dict[str, Any] = {
    "calc": ["pf"],
    "symmetric": [True],
    "topology": ["radial"],
    "n_nodes": [10, 100],
    "batch": ["init", "single", 10],
}


def write_build_info(name: str, platform: str = "windows", sha: str = "a" * 40, **extra: Any) -> dict:
    info = {
        "variant": name,
        "ref": "main",
        "sha": sha,
        "subject": f"subject of {name}",
        "wheel": "power_grid_model-1.0-py3-none-win_amd64.whl",
        "wheel_sha256": "f" * 64,
        "toolchain": "msvc" if platform == "windows" else "wsl-gcc",
        "platform": platform,
        "pgm_version": "1.0",
        **extra,
    }
    p = paths.build_info_path(name)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(info), encoding="utf-8")
    return info


def plan_raw(name: str = "synth", dims: dict | None = None, **plan_kw: Any) -> dict:
    return {
        "plan": {"name": name, "reps": 3, "core_reps": 3, "warmup": 1, "passes": 3, "cost_budget": 1e12, **plan_kw},
        "dims": dims or DIMS,
        "methods": METHODS,
    }


def effect_of(case: dict) -> tuple[float, float]:
    """(true log-ratio branch/main, trial-to-trial SD of the log-ratio) per case."""
    if case["n_nodes"] == 10 and case["batch"] == "single" and case["topology"] == "radial":
        return 0.0, 0.05  # noisy: inconclusive
    if case["batch"] == "init":
        return 0.0, 0.002
    if case["calc"] == "pf" and case["method"] == "linear":
        return math.log(0.94), 0.003
    if case["calc"] == "pf":
        return math.log(1.06), 0.003
    return 0.0, 0.002


def make_campaign(
    name: str,
    *,
    trials: int = 3,
    control: bool = False,
    aa: bool = False,
    core: bool = True,
    platforms: tuple[str, ...] = ("windows", "windows"),
    harness: bool = True,
    dims: dict | None = None,
    mismatches: bool = True,
    errors: bool = True,
    running: bool = False,
    noisy_reps: bool = True,
    seed: int = 1,
    plan_kw: dict | None = None,
    control_offset: float = 0.0,
    effect: Any = None,
    raw: dict | None = None,
    env_offsets: dict[str, float] | None = None,
) -> Path:
    """`plan_kw`: extra plan keys; `control_offset`: log offset of the control slot (a file copy's own offset);
    `effect`: case -> (log-ratio, SD) instead of `effect_of`; `raw`: the plan snapshot instead of `plan_raw`'s;
    `env_offsets`: env -> log offset of every rep run on it (copy rotation: the copy envs, e.g. "main-c2"; the env
    of a slot in a trial comes from Plan.trial_workers, as in the runner)."""
    raw = raw or plan_raw(
        name, dims, aa=aa, control=control, **({"order": "random"} if control else {}), **(plan_kw or {})
    )
    plan = plan_from_raw(raw)
    cases = expand(plan)
    db = paths.RESULTS / name / "results.sqlite"
    st = Store(db)
    slots = list(plan.slots)
    builds = {}
    for i, slot in enumerate(slots):
        platform = platforms[min(i, len(platforms) - 1)]
        builds[slot] = {
            "sha": ("b" if slot == "branch" and not aa else "a") * 40,
            "subject": f"commit for {slot}",
            "wheel_sha256": str(i) * 64,
            "toolchain": "msvc" if platform == "windows" else "wsl-gcc",
            "platform": platform,
            "env": plan.slot_envs[slot],
        }
    st.set_meta("plan", raw)
    st.set_meta("builds", builds)
    st.set_meta("build_key", {k: {"sha": b["sha"], "wheel_sha256": b["wheel_sha256"]} for k, b in builds.items()})
    if harness:
        st.set_meta("harness", {"main.py": "0" * 16, "gridgen.py": "1" * 16})
    st.set_meta("schema_version", SCHEMA_VERSION)
    st.set_meta("created_at", "2026-12-01T20:00:00")
    st.insert_cases(cases)
    session = st.start_session(None, {"hostname": "test"}, 2)

    rng = random.Random(seed)
    t0 = dt.datetime(2026, 12, 1, 20, 0, 0)
    clock = [t0]

    def tick() -> str:
        clock[0] += dt.timedelta(seconds=1)
        return clock[0].isoformat()

    by_id = {c["id"]: c for c in cases}
    mismatch_iter = next((c["id"] for c in cases if c["calc"] == "se" and c["batch"] == 10), None)
    mismatch_result = next((c["id"] for c in cases if c["method"] == "linear" and c["batch"] == 10), None)
    val_error = next((c["id"] for c in cases if c["method"] == "linear" and c["batch"] == 100), None)

    for cid, c in by_id.items():
        for v in ("main", "branch"):
            if c["batch"] == "init":
                st.save_validation(cid, v, {"skipped": "init-only case"})
                continue
            it = 3 if c["iterative"] else None
            u = 1.0
            if mismatches and v == "branch" and cid == mismatch_iter:
                it = 4
            if mismatches and v == "branch" and cid == mismatch_result:
                u = 1.1
            val: dict[str, Any] = {
                "max_iter": it,
                "summary": {"u_pu_head": [u], "u_pu_mean": u, "u_pu_min": u},
                "samples": [{"scenario": 0, "iter": it, "u_pu_mean": u}],
                "all_scenarios_checked": True,
                "phases": {"1000": 1.0},
                "raw_log_head": "log",
            }
            if mismatches and cid == val_error and v == "branch":
                val = {"error": "RuntimeError: diverged"}
            st.save_validation(cid, v, val)

    for p in range(trials):
        for c in cases:
            eff, sd = (effect or effect_of)(c)
            base = c["cost"] * 1e-6
            trial_eff = {"main": 0.0, "branch": eff + rng.gauss(0, sd)}
            if control:
                trial_eff["control"] = control_offset + rng.gauss(0, 0.002)
            if env_offsets:
                envs = plan.worker_envs
                for slot, w in plan.trial_workers(c["id"], p).items():
                    trial_eff[slot] += env_offsets.get(envs[w], 0.0)
            ms, cm = [], []
            seq = 0
            for kind in ("plain", "core") if core else ("plain",):
                for rep in range(3):
                    for v in slots:
                        t = base * math.exp(trial_eff[v] + rng.gauss(0, 0.001))
                        sched = 0.5 if noisy_reps and rep == 0 and v == "main" and p == 0 and base > 0.05 else 1.0
                        is_init = c["batch"] == "init"
                        m: dict[str, Any] = {
                            "variant": v,
                            "rep": rep,
                            "seq": seq,
                            "started_at": tick(),
                            "init_wall": t if is_init else base * 0.01,
                            "calc_wall": None if is_init else t,
                            "init_cycles": int((t if is_init else base * 0.01) * TSC_HZ * sched),
                            "calc_cycles": None if is_init else int(t * TSC_HZ * sched),
                            "sys_cpu_pct": 1.0,
                        }
                        if kind == "core":
                            m["init_core"] = 0.9 * m["init_wall"]
                            m["calc_core"] = None if is_init else 0.9 * t
                            cm.append(m)
                        else:
                            ms.append(m)
                        seq += 1
            st.save_trial(
                {
                    "case_id": c["id"],
                    "pass_idx": p,
                    "session_id": session,
                    "status": "complete",
                    "started_at": clock[0].isoformat(),
                    "first_variant": "main",
                    "fingerprint": "fp-" + c["id"],
                },
                ms,
                cm,
            )
    if errors and cases:
        st.save_trial(
            {
                "case_id": cases[0]["id"],
                "pass_idx": trials,
                "session_id": session,
                "status": "error",
                "started_at": tick(),
                "note": "WorkerDied: boom",
            },
            [],
        )
        st.prune(cases[-1]["id"], "too_slow: median rep 9.00s > 5s (measured, kept; dominating cases skipped)")
        st.prune(cases[-2]["id"], "crash: WorkerDied: boom")
    if not running:
        st.end_session(session, "plan complete")
    if control:
        st.set_meta("aa_check", {"at": "2026-12-01T21:00:00", "status": "ok", "cases": 3})
        st.set_meta("aa_checks", [{"at": "2026-12-01T21:00:00", "status": "ok", "cases": 3, "trials": 9}])
    st.close()
    return db
