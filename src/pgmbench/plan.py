"""Benchmark plans: a TOML file in ``configs/`` expands into a deterministic list of cases.

A case is one point in the search space::

    calc (pf|se|sc) x method x symmetric x topology (radial|light|heavy) x n_nodes x batch x threading

``batch`` is ``"init"`` (model construction only), ``"single"`` (no update dataset) or an int (batch
calculation with that many scenarios). Init-only cases do not depend on the calculation method, so
they are de-duplicated (method ``"-"``).

The full factorial is unmanageable for large / heavily meshed grids with many scenarios, so cases whose
estimated cost exceeds ``cost_budget`` are dropped at plan time. The remaining set still spans the
(n_nodes x batch) plane per (calc, method, symmetry, topology), which is what the scaling model
``t ~ a + b*n + c*n*s (+ mesh terms)`` needs. In addition, the runner prunes at run time: once a case
exceeds ``max_rep_seconds`` per repetition, every case that dominates it (same everything, larger or
equal n_nodes and batch) is skipped.
"""

from __future__ import annotations

import itertools
import json
import math
import random
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

from pgmbench import paths

ALL_METHODS = {
    "pf": ["newton_raphson", "iterative_current", "linear", "linear_current"],
    "se": ["iterative_linear", "newton_raphson"],
    "sc": ["iec60909"],
}
ITERATIVE = {("pf", "newton_raphson"), ("pf", "iterative_current"), ("se", "iterative_linear"),
             ("se", "newton_raphson")}


@dataclass
class Plan:
    name: str
    seed: int = 20261208
    reps: int = 3
    warmup: int = 1
    passes: int = 1  # 0 = keep looping until stopped / stop time
    cooldown_s: float = 0.25
    max_rep_seconds: float = 30.0
    rep_timeout_factor: float = 10.0
    validate_samples: int = 8
    cost_budget: float = 2e6
    dims: dict = field(default_factory=dict)
    methods: dict = field(default_factory=lambda: dict(ALL_METHODS))
    raw: dict = field(default_factory=dict)

    @property
    def unlimited(self) -> bool:
        return self.passes <= 0


def load_plan(name_or_path: str) -> Plan:
    p = Path(name_or_path)
    if not p.suffix:
        p = paths.CONFIGS / f"{name_or_path}.toml"
    raw = tomllib.loads(p.read_text())
    cfg = raw.get("plan", {})
    plan = Plan(name=cfg.get("name", p.stem), raw=raw)
    for k in ("seed", "reps", "warmup", "passes", "cooldown_s", "max_rep_seconds", "rep_timeout_factor",
              "validate_samples", "cost_budget"):
        if k in cfg:
            setattr(plan, k, cfg[k])
    if plan.reps < 3:
        raise ValueError("reps must be >= 3")
    plan.dims = raw["dims"]
    if "methods" in raw:
        plan.methods = raw["methods"]
    return plan


def plan_from_raw(raw: dict) -> Plan:
    """Rebuild a plan from the snapshot stored in a campaign (so resumes never depend on edited configs)."""
    cfg = raw.get("plan", {})
    plan = Plan(name=cfg.get("name", "plan"), raw=raw)
    for k, v in cfg.items():
        if k != "name" and hasattr(plan, k):
            setattr(plan, k, v)
    plan.dims = raw["dims"]
    if "methods" in raw:
        plan.methods = raw["methods"]
    return plan


def mesh_factor(topology: str, n_nodes: int) -> float:
    if topology == "heavy":
        return 1.0 + math.sqrt(n_nodes) / 2.0  # fill-in of a lattice grows super-linearly (calibrated at n=1000)
    if topology == "light":
        return 1.3
    return 1.0


METHOD_FACTOR = {"newton_raphson": 4.0, "iterative_current": 3.0, "linear": 1.0, "linear_current": 1.0,
                 "iterative_linear": 4.0, "iec60909": 1.0, "-": 0.5}

CALC_FACTOR = {"pf": 1.0, "se": 2.0, "sc": 0.5}
# one cost unit is roughly 1 microsecond of single-thread calculation time on the dev machine (P-core)
SECONDS_PER_UNIT = 1.0e-6


def est_cost(case: dict) -> float:
    b = case["batch"]
    scen = 1 if b in ("init", "single") else max(int(b), 1)
    phase = 3.0 if not case["symmetric"] else 1.0
    calc = CALC_FACTOR.get(case["calc"], 1.0)
    return case["n_nodes"] * scen * mesh_factor(case["topology"], case["n_nodes"]) * \
        METHOD_FACTOR.get(case["method"], 2.0) * phase * calc


def case_id(c: dict) -> str:
    sym = "sym" if c["symmetric"] else "asym"
    return f"{c['calc']}.{c['method']}.{sym}.{c['topology']}.n{c['n_nodes']}.b{c['batch']}.t{c['threading']}"


def expand(plan: Plan) -> list[dict]:
    d = plan.dims
    calcs = d.get("calc", ["pf", "se", "sc"])
    cases: dict[str, dict] = {}
    for calc, sym, topo, n, batch, thr in itertools.product(
        calcs, d.get("symmetric", [True, False]), d.get("topology", ["radial", "light", "heavy"]),
        d["n_nodes"], d["batch"], d.get("threading", [-1]),
    ):
        methods = ["-"] if batch == "init" else plan.methods.get(calc, ALL_METHODS[calc])
        for method in methods:
            c = {"calc": calc, "method": method, "symmetric": bool(sym), "topology": topo, "n_nodes": int(n),
                 "batch": batch, "threading": int(thr), "seed": int(plan.seed), "output": d.get("output", ["node"])}
            c["iterative"] = (calc, method) in ITERATIVE
            c["cost"] = est_cost(c)
            if c["cost"] > plan.cost_budget:
                continue
            c["id"] = case_id(c)
            cases[c["id"]] = c
    return sorted(cases.values(), key=lambda c: (c["cost"], c["id"]))


def pass_order(plan: Plan, cases: list[dict], pass_idx: int) -> list[dict]:
    """Pass 0 runs cheapest-first (fast coverage + effective dominance pruning); later passes are shuffled
    with a pass-specific seed (deterministic, so resuming reproduces the same order)."""
    if pass_idx == 0:
        return list(cases)
    order = list(cases)
    random.Random(f"{plan.seed}-{pass_idx}").shuffle(order)
    return order


def dominates(big: dict, small: dict) -> bool:
    """True if `big` is at least as expensive as `small` along n_nodes and batch, all else equal."""
    keys = ("calc", "method", "symmetric", "topology", "threading")
    if any(big[k] != small[k] for k in keys):
        return False

    def bval(b):
        return {"init": -1, "single": 0}.get(b, b) if isinstance(b, str) else int(b)

    return big["n_nodes"] >= small["n_nodes"] and bval(big["batch"]) >= bval(small["batch"])


def describe_plan(name: str) -> None:
    plan = load_plan(name)
    cases = expand(plan)
    print(json.dumps({k: v for k, v in plan.raw.get("plan", {}).items()}, indent=1))
    print(f"{len(cases)} cases after cost budget {plan.cost_budget:g}")
    by = {}
    for c in cases:
        by.setdefault((c["calc"], c["method"], "sym" if c["symmetric"] else "asym"), 0)
        by[(c["calc"], c["method"], "sym" if c["symmetric"] else "asym")] += 1
    for k, v in sorted(by.items()):
        print(f"  {'.'.join(k):40s} {v}")
    units = sum(c["cost"] for c in cases)
    # per trial: (warmup + reps) x 2 variants, plus a one-off validation (~1 full + samples x single scenario)
    per_pass = units * SECONDS_PER_UNIT * (plan.warmup + plan.reps) * 2
    validation = units * SECONDS_PER_UNIT * 2 * 1.2
    print(f"total estimated cost units: {units:.3g} -> ~{per_pass / 3600:.2f} h per pass "
          f"(+ ~{validation / 3600:.2f} h one-off validation in pass 1), excluding Python/init overhead")
