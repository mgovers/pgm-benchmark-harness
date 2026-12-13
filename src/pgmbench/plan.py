# SPDX-FileCopyrightText: Martijn Govers <martygovers@hotmail.com>
#
# SPDX-License-Identifier: MPL-2.0

"""Benchmark plans: a TOML file in ``configs/`` expands into a deterministic list of cases.

A case is one point in the search space::

    calc (pf|se|sc) x method x symmetric x topology (radial|light|heavy) x n_nodes x batch x threading
    x load_scale

``batch`` is ``"init"`` (model construction only), ``"single"`` (no update dataset) or an int (batch
calculation with that many scenarios). Init-only cases do not depend on the calculation method (method ``"-"``).

The full factorial is unmanageable for large / heavily meshed grids with many scenarios, so cases whose
*estimated time per repetition* exceeds ``cost_budget`` (microseconds) are dropped at plan time. The
remaining set still spans the (n_nodes x batch) plane per configuration. At run time a case whose
median repetition exceeds ``max_rep_seconds`` is kept as a boundary case, and every case that dominates it
(same everything, larger or equal n_nodes and batch) is skipped.

``cost_min`` also drops the cheap cases, so plans with adjacent (cost_min, cost_budget] tiers split the search
space into disjoint stages; a few ``sentinels`` per (calc, method, symmetric) from the tiers above give an early
look at larger cases. ``case_ids`` keeps only the listed cases (applied last): a *confirm* campaign
(``pgmbench confirm-plan``) re-measures the cases of a gate's regression hints with more trials.

A plan can extend another one (``extends = "full"`` in ``[plan]``; a bare name is looked up next to the child,
then in ``configs/``): the child's ``[plan]``, ``[dims]`` and ``[methods]`` keys replace the base's, table by table. ``Plan.raw`` is the merged result, so a campaign's frozen
snapshot never depends on the base file.

When a campaign is created, the expanded case list is frozen into its database; resumes run exactly that
list, so later edits of this cost model or of a config never change a running campaign.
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
ITERATIVE = {
    ("pf", "newton_raphson"),
    ("pf", "iterative_current"),
    ("se", "iterative_linear"),
    ("se", "newton_raphson"),
}

PLAN_KEYS = (
    "seed",
    "reps",
    "core_reps",
    "warmup",
    "passes",
    "cooldown_s",
    "max_rep_seconds",
    "rep_timeout_factor",
    "validate_samples",
    "cost_budget",
    "cost_min",
    "sentinels",
    "sentinel_max_cost",
    "stop_at",
    "aa",
    "baseline",
    "candidate",
    "control",
    "control_env",
    "copies",
    "order",
    "adaptive",
    "max_trials",
    "target_ci",
    "adaptive_max_cost",
    "case_ids",
    "confirm_of",
    "confirm_rows",
)
ORDERS = ("abba", "random")


@dataclass
class Plan:
    name: str
    seed: int = 20261208
    reps: int = 3  # timed wall-clock reps per variant per trial (>= 3)
    core_reps: int = 0  # extra reps per variant with PGM's benchmark logger (C++ core time, no Python wrapper)
    warmup: int = 1
    passes: int = 1  # 0 = keep looping until stopped / stop time
    cooldown_s: float = 0.25
    max_rep_seconds: float = 30.0
    rep_timeout_factor: float = 10.0
    validate_samples: int = 32
    cost_budget: float = 5e6  # microseconds per repetition (estimated)
    cost_min: float = 0.0  # cases estimated at or below this are dropped (cost tiers (cost_min, cost_budget])
    # sentinels: this many extra cases per (calc, method, symmetric) from (cost_budget, sentinel_max_cost],
    # spread over their cost range (an early look at larger cases; default: none)
    sentinels: int = 0
    sentinel_max_cost: float | None = None  # None = cost_budget
    stop_at: str | None = None
    aa: bool = False  # A/A control: the 'branch' slot runs the baseline build too (calibrates false positives)
    baseline: str = "main"  # variant (configs/variants.toml) measured in slot 'main'
    candidate: str = "branch"  # variant measured in slot 'branch'
    # internal A/A control: a third slot 'control' runs the baseline build in its own process in every trial, so
    # each trial yields an A/B ratio (branch/main) and an A/A ratio (control/main) under identical conditions
    control: bool = False
    # env for the control slot (default: <baseline>-aa copy; WSL: the baseline itself). "copy": the <baseline>-aa
    # file copy also on WSL, where it is not the default so that existing campaigns resume unchanged
    control_env: str | None = None
    # copy rotation: every slot rotates over `copies` byte-identical file copies of its build's env (see
    # copy_schedule); 1 = no rotation (each slot runs one env, as in campaigns from before this key)
    copies: int = 1
    # rep order within a trial: "abba" (legacy: alternating pairs) or "random" (a fresh seeded random permutation
    # of the slots per round: no fixed pattern a branch predictor / cache / frequency governor can lock on to)
    order: str = "abba"
    # adaptive trials: after `passes` full passes, every case gets the number of trials its *cost bucket* needs
    # for a 90% CI half-width of `target_ci`, cheapest first, up to `max_trials`. The spread per bucket is pooled
    # over many cases and over A/B and A/A, so a case's own results hardly influence how often it is measured
    # (blind to direction, to the comparison, and nearly to the case itself).
    adaptive: bool = False
    max_trials: int = 12
    target_ci: float = 0.02
    adaptive_max_cost: float = 2e6  # estimated us per rep above which a case gets no extra trials
    # only these cases (applied after cost tiers and sentinels; default None: all)
    case_ids: list[str] | None = None
    # confirm campaign (`pgmbench confirm-plan`): the campaign whose gate hints it re-measures, and those hint rows
    # (group, subset, original values, case ids). Only `pgmbench gate` reads them; they do not change the cases.
    confirm_of: str | None = None
    confirm_rows: list[dict] | None = None
    dims: dict = field(default_factory=dict)
    methods: dict = field(default_factory=lambda: dict(ALL_METHODS))
    raw: dict = field(default_factory=dict)

    @property
    def unlimited(self) -> bool:
        return self.passes <= 0

    @property
    def slots(self) -> tuple[str, ...]:
        return ("main", "branch", "control") if self.control else ("main", "branch")

    @property
    def slot_envs(self) -> dict[str, str]:
        """Measurement slot -> variant build. Slots keep their names ('main' = baseline, 'branch' =
        candidate, 'control' = baseline again) so the analysis is identical for every pairing. With copy
        rotation (copies > 1) the variant itself (its trials run on its file copies, see slot_pools): the control
        and an A/A campaign's second slot share the baseline's copies, an explicit control_env has its own."""
        if self.copies > 1:
            out = {"main": self.baseline, "branch": self.baseline if self.aa else self.candidate}
            if self.control:
                out["control"] = self.baseline if self.control_env in (None, "copy") else self.control_env
            return out
        out = {"main": self.baseline, "branch": f"{self.baseline}-aa" if self.aa else self.candidate}
        if self.control:
            if self.control_env == "copy":
                out["control"] = f"{self.baseline}-aa"
            else:
                out["control"] = self.control_env or default_control_env(self.baseline)
        return out

    @property
    def slot_pools(self) -> dict[str, list[str]]:
        """Slot -> the envs its trials rotate over: copies > 1: <variant>-c1 .. <variant>-c<copies> (file copies,
        build.ensure_copy_env; the variant's own env is not used, so every env is a separate copy-mode install);
        copies = 1: its one env."""
        if self.copies == 1:
            return {s: [e] for s, e in self.slot_envs.items()}
        from pgmbench.build import copy_env_name

        return {s: [copy_env_name(v, i) for i in range(1, self.copies + 1)] for s, v in self.slot_envs.items()}

    @property
    def worker_envs(self) -> dict[str, str]:
        """Worker id -> env, one persistent worker process each. copies = 1: one per slot (id = slot; a WSL
        control on the baseline env still gets its own process). copies > 1: one per env of the pools (id = env),
        serving whichever slot copy_schedule assigns to it in a trial."""
        if self.copies == 1:
            return self.slot_envs
        return {e: e for pool in self.slot_pools.values() for e in pool}

    def copy_schedule(self, case_id: str, pass_idx: int) -> dict[str, int]:
        """Slot -> index into slot_pools[slot] in the trial (case_id, pass_idx): copy (pass_idx + shift) mod copies,
        with a seeded shift per (case, variant pool); slots sharing a pool (main and the control, or both slots of an
        A/A campaign) get distinct shifts, so they are never on the same copy in a trial. Over any `copies`
        consecutive passes of a case every slot visits each of its copies exactly once (balanced), and the shifts
        differ between cases, so copy offsets average out of the slot means instead of becoming a fixed slot bias.

        Schema-free record: the trials table has no column for the copy, so the analysis recomputes it with this
        function from the campaign's frozen plan (stats.copy_offsets). Changing it changes the meaning of the trials
        of existing copy-rotation campaigns: keep it as it is (or version it by a new plan key)."""
        k = self.copies
        if k == 1:
            return dict.fromkeys(self.slots, 0)
        rng = random.Random(f"{self.seed}-{case_id}-copies")
        by_variant: dict[str, list[str]] = {}
        for slot, variant in self.slot_envs.items():
            by_variant.setdefault(variant, []).append(slot)
        out: dict[str, int] = {}
        for slots in by_variant.values():
            for slot, shift in zip(slots, rng.sample(range(k), len(slots))):
                out[slot] = (pass_idx + shift) % k
        return {s: out[s] for s in self.slots}

    def trial_workers(self, case_id: str, pass_idx: int) -> dict[str, str]:
        """Slot -> worker id (a key of worker_envs) in the trial (case_id, pass_idx)."""
        if self.copies == 1:
            return {s: s for s in self.slots}
        pools = self.slot_pools
        return {s: pools[s][i] for s, i in self.copy_schedule(case_id, pass_idx).items()}


def default_control_env(baseline: str) -> str:
    """Windows, native Linux / macOS: the byte-identical file copy envs/<baseline>-aa (separate DLL / shared
    object pages, like A/B). WSL: the baseline env itself, in its own process; it shares the baseline's code
    pages, so the candidate alone loads other files and the A/A check cannot see what that costs. New WSL
    campaigns should set control_env = "copy"."""
    from pgmbench.build import aa_env_name, load_build_infos

    try:
        platform = load_build_infos([baseline])[baseline]["platform"]
    except FileNotFoundError:
        platform = "windows"
    return baseline if platform == "wsl" else aa_env_name(baseline)


def _apply(plan: Plan, raw: dict) -> Plan:
    cfg = raw.get("plan", {})
    for k in PLAN_KEYS:
        if k in cfg:
            setattr(plan, k, cfg[k])
    if not isinstance(plan.aa, bool):
        raise ValueError("aa must be true or false")  # noqa: TRY004 - callers handle ValueError
    from pgmbench.build import check_variant_name

    check_variant_name(plan.baseline)
    check_variant_name(plan.candidate)
    if plan.baseline == plan.candidate and not plan.aa:
        raise ValueError("baseline and candidate are the same variant: use aa = true for an A/A control")
    if plan.aa and plan.control:
        raise ValueError("aa (whole-campaign A/A) and control (internal A/A slot) exclude each other")
    if plan.control_env not in (None, "copy"):
        check_variant_name(plan.control_env)
    if isinstance(plan.copies, bool) or not isinstance(plan.copies, int) or plan.copies < 1:
        raise ValueError("copies must be an integer >= 1")
    if plan.order not in ORDERS:
        raise ValueError(f"order must be one of {ORDERS}")
    if plan.control and plan.order != "random":
        raise ValueError('control = true needs order = "random" (the ABBA pattern is defined for two slots)')
    if plan.adaptive and plan.passes <= 0:
        raise ValueError("adaptive needs a finite number of base passes (passes >= 3)")
    if plan.adaptive and (plan.max_trials < max(plan.passes, 3) or not 0 < plan.target_ci < 1):
        raise ValueError("adaptive: max_trials must be >= passes (and >= 3) and 0 < target_ci < 1")
    if plan.reps < 3:
        raise ValueError("reps must be >= 3")
    if not plan.cost_min < plan.cost_budget:
        raise ValueError("cost_min must be below cost_budget")
    if not isinstance(plan.sentinels, int) or plan.sentinels < 0:
        raise ValueError("sentinels must be an integer >= 0")
    if plan.sentinel_max_cost is not None and plan.sentinel_max_cost < plan.cost_budget:
        raise ValueError("sentinel_max_cost must be >= cost_budget")
    if plan.case_ids is not None and (
        not isinstance(plan.case_ids, list) or not plan.case_ids or not all(isinstance(c, str) for c in plan.case_ids)
    ):
        raise ValueError("case_ids must be a non-empty list of case ids")
    if plan.confirm_rows is not None and (not plan.confirm_of or not isinstance(plan.confirm_rows, list)):
        raise ValueError("confirm_rows must be a list and needs confirm_of (the campaign it confirms)")
    if plan.core_reps not in (0,) and plan.core_reps < 3:
        raise ValueError("core_reps must be 0 or >= 3")
    if plan.order == "abba" and (plan.reps % 2 == 0 or (plan.core_reps and plan.core_reps % 2 == 0)):
        raise ValueError(
            "reps and core_reps must be odd: ABAB.. pairs with alternating order then give both "
            "variants the same number of reps that directly follow a rep of the same variant"
        )
    plan.dims = raw["dims"]
    if "methods" in raw:
        plan.methods = raw["methods"]
    return plan


def _read_raw(name_or_path: str, folder: Path, seen: tuple[Path, ...] = ()) -> dict:
    """A plan file as a dict, with its `extends` chain merged in (a bare name is looked up in `folder`, then in
    configs/, so that a generated plan elsewhere can extend a shipped one)."""
    p = Path(name_or_path)
    if not p.suffix:
        p = folder / f"{name_or_path}.toml"
        if not p.exists():
            p = paths.CONFIGS / f"{name_or_path}.toml"
    if not p.exists():
        raise FileNotFoundError(f"plan {name_or_path!r} not found ({p})")
    if p.resolve() in seen:
        raise ValueError(f"plan {name_or_path!r} extends itself")
    raw = tomllib.loads(p.read_text(encoding="utf-8"))
    raw.setdefault("plan", {}).setdefault("name", p.stem)
    base = raw["plan"].get("extends")
    if base is None:
        return raw
    merged = _read_raw(base, p.parent, (*seen, p.resolve()))
    for table in ("plan", "dims", "methods"):
        if table in raw:
            merged[table] = {**merged.get(table, {}), **raw[table]}
    return merged


def load_plan(name_or_path: str) -> Plan:
    raw = _read_raw(name_or_path, paths.CONFIGS)
    return _apply(Plan(name=raw["plan"]["name"], raw=raw), raw)


def plan_from_raw(raw: dict) -> Plan:
    """Rebuild a plan from the snapshot stored in a campaign (so resumes never depend on edited configs)."""
    return _apply(Plan(name=raw.get("plan", {}).get("name", "plan"), raw=raw), raw)


# ----------------------------------------------------------------------------------------------- cost model
# Calibrated on the dev machine (P-core, MSVC release) from measured dev runs; unit = microseconds per rep.
CALL_OVERHEAD_US = 300.0  # Python wrapper + dataset conversion per calculate call (dominates tiny grids)
INIT_US_PER_NODE = 0.5
# per node per scenario, symmetric, radial
WORK_US = {
    ("pf", "linear"): 0.36,
    ("pf", "linear_current"): 0.36,
    ("pf", "newton_raphson"): 0.85,
    ("pf", "iterative_current"): 0.6,
    ("se", "iterative_linear"): 1.8,
    ("se", "newton_raphson"): 3.5,
    ("sc", "iec60909"): 0.3,
}
ASYM_FACTOR = {"pf": 4.0, "se": 3.0, "sc": 3.0}


def mesh_factor(topology: str, n_nodes: int) -> float:
    if topology == "heavy":
        return 1.0 + n_nodes**0.7 / 7.5  # lattice fill-in (fitted at n = 1000 and 10000)
    if topology == "light":
        return 1.3
    return 1.0


def est_cost(case: dict) -> float:
    """Estimated microseconds for one repetition (model construction + calculation)."""
    n = case["n_nodes"]
    init = CALL_OVERHEAD_US + INIT_US_PER_NODE * n * (1.3 if case["topology"] == "heavy" else 1.0)
    if case["batch"] == "init":
        return init
    scen = 1 if case["batch"] == "single" else max(int(case["batch"]), 1)
    per = WORK_US.get((case["calc"], case["method"]), 2.0)
    if not case["symmetric"]:
        per *= ASYM_FACTOR.get(case["calc"], 3.0)
    load = 1.0 + 0.1 * max(math.log2(case.get("load_scale", 1.0)), 0.0)  # more iterations when loaded
    return init + CALL_OVERHEAD_US + n * scen * per * mesh_factor(case["topology"], n) * load


SECONDS_PER_UNIT = 1.0e-6


def case_id(c: dict) -> str:
    sym = "sym" if c["symmetric"] else "asym"
    ls = "" if c.get("load_scale", 1.0) == 1.0 else f".ls{c['load_scale']:g}"
    return f"{c['calc']}.{c['method']}.{sym}.{c['topology']}.n{c['n_nodes']}.b{c['batch']}.t{c['threading']}{ls}"


def expand(plan: Plan) -> list[dict]:
    d = plan.dims
    cases: dict[str, dict] = {}
    above: dict[str, dict] = {}  # sentinel candidates: (cost_budget, sentinel_max_cost]
    sentinel_max = plan.cost_budget if plan.sentinel_max_cost is None else plan.sentinel_max_cost
    for calc, sym, topo, n, batch, thr, ls in itertools.product(
        d.get("calc", ["pf", "se", "sc"]),
        d.get("symmetric", [True, False]),
        d.get("topology", ["radial", "light", "heavy"]),
        d["n_nodes"],
        d["batch"],
        d.get("threading", [-1]),
        d.get("load_scale", [1.0]),
    ):
        if batch == "init" and float(ls) != 1.0:
            continue  # model construction does not depend on the loading
        if batch == "init" and calc == "pf" and not sym:
            continue  # pf inputs do not depend on `symmetric`: the asym init case would duplicate the sym one
        methods = ["-"] if batch == "init" else plan.methods.get(calc, ALL_METHODS[calc])
        for method in methods:
            c = {
                "calc": calc,
                "method": method,
                "symmetric": bool(sym),
                "topology": topo,
                "n_nodes": int(n),
                "batch": batch,
                "threading": int(thr),
                "load_scale": float(ls),
                "seed": int(plan.seed),
                "output": d.get("output", ["node"]),
            }
            c["iterative"] = (calc, method) in ITERATIVE
            c["cost"] = est_cost(c)
            c["id"] = case_id(c)
            if plan.cost_min < c["cost"] <= plan.cost_budget:
                cases[c["id"]] = c
            elif plan.cost_budget < c["cost"] <= sentinel_max:
                above[c["id"]] = c
    if plan.sentinels:
        cases.update({c["id"]: c for c in pick_sentinels(plan, list(above.values()))})
    if plan.case_ids is not None:
        missing = sorted(set(plan.case_ids) - cases.keys())
        if missing:
            raise ValueError(f"case_ids not in the plan's cases: {', '.join(missing[:5])}{' ...' * (len(missing) > 5)}")
        keep = set(plan.case_ids)
        cases = {k: c for k, c in cases.items() if k in keep}
    return sorted(cases.values(), key=lambda c: (c["cost"], c["id"]))


def _toml_value(v) -> str:
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, str):
        return json.dumps(v)  # a JSON string is a valid TOML basic string
    if isinstance(v, int | float):
        return repr(v)  # TOML spells inf / nan like Python
    if isinstance(v, list):
        items = [_toml_value(x) for x in v]
        if len(items) > 8:
            return "[\n" + "".join(f"  {x},\n" for x in items) + "]"
        return "[" + ", ".join(items) + "]"
    raise TypeError(f"cannot write {type(v).__name__} to a plan file")


def plan_toml(raw: dict) -> str:
    """A plan snapshot (``Plan.raw``) as TOML text that loads back to the same dict. A list of tables in a table
    (``confirm_rows``) becomes an array of tables; None values are left out."""
    lines: list[str] = []
    arrays: list[tuple[str, list[dict]]] = []
    for table, body in raw.items():
        lines.append(f"[{table}]")
        for k, v in body.items():
            if isinstance(v, list) and v and all(isinstance(x, dict) for x in v):
                arrays.append((f"{table}.{k}", v))
            elif v is not None:
                lines.append(f"{k} = {_toml_value(v)}")
        lines.append("")
    for key, items in arrays:
        for item in items:
            lines.append(f"[[{key}]]")
            lines += [f"{k} = {_toml_value(v)}" for k, v in item.items() if v is not None]
            lines.append("")
    return "\n".join(lines)


def pick_sentinels(plan: Plan, candidates: list[dict]) -> list[dict]:
    """`plan.sentinels` cases per (calc, method, symmetric): one seeded random pick from each of that many
    equal slices of the group's cost-sorted candidates (spread from just above the budget to the top)."""
    rng = random.Random(f"{plan.seed}-sentinels")
    groups: dict[tuple, list[dict]] = {}
    for c in sorted(candidates, key=lambda c: (c["cost"], c["id"])):
        groups.setdefault((c["calc"], c["method"], c["symmetric"]), []).append(c)
    out = []
    for _, g in sorted(groups.items()):
        k = min(plan.sentinels, len(g))
        for i in range(k):
            c = rng.choice(g[i * len(g) // k : (i + 1) * len(g) // k])
            out.append(c | {"sentinel": True})
    return out


def pass_order(plan: Plan, cases: list[dict], pass_idx: int) -> list[dict]:
    """Pass 0 runs cheapest-first (fast coverage + effective dominance pruning); later passes are shuffled
    with a pass-specific seed (deterministic, so resuming reproduces the same order)."""
    order = sorted(cases, key=lambda c: (c["cost"], c["id"]))
    if pass_idx > 0:
        random.Random(f"{plan.seed}-{pass_idx}").shuffle(order)
    return order


def _bval(b) -> int:
    return {"init": -1, "single": 0}[b] if isinstance(b, str) else int(b)


def dominates(big: dict, small: dict) -> bool:
    """True if `big` is at least as expensive as `small` along n_nodes, batch and load_scale (more load ->
    at least as many iterations), all else equal."""
    keys = ("calc", "method", "symmetric", "topology", "threading")
    if any(big[k] != small[k] for k in keys) or big.get("load_scale", 1.0) < small.get("load_scale", 1.0):
        return False
    return big["n_nodes"] >= small["n_nodes"] and _bval(big["batch"]) >= _bval(small["batch"])


def estimate_hours(plan: Plan, cases: list[dict]) -> tuple[float, float]:
    """(hours per pass, one-off validation hours in pass 1)."""
    per_rep = sum(c["cost"] for c in cases) * SECONDS_PER_UNIT
    per_pass = per_rep * (plan.warmup + plan.reps + plan.core_reps) * len(plan.slots) + len(cases) * plan.cooldown_s
    validation = 0.0
    for c in cases:
        if c["batch"] == "init":
            continue
        scen = 1 if c["batch"] == "single" else int(c["batch"])
        one = c["cost"] * SECONDS_PER_UNIT
        per_scen = (c["cost"] - CALL_OVERHEAD_US) / max(scen, 1) * SECONDS_PER_UNIT + CALL_OVERHEAD_US * 2e-6
        validation += 2 * (one + min(scen, plan.validate_samples) * per_scen)
    return per_pass / 3600, validation / 3600


def describe_plan(name: str) -> None:
    plan = load_plan(name)
    cases = expand(plan)
    print(json.dumps(plan.raw.get("plan", {}), indent=1))
    n_sent = sum(1 for c in cases if c.get("sentinel"))
    tier = f"cost budget {plan.cost_budget:g}"
    if plan.cost_min:
        tier = f"cost tier ({plan.cost_min:g}, {plan.cost_budget:g}]"
    sent = f" ({len(cases) - n_sent} + {n_sent} sentinels up to {plan.sentinel_max_cost:g})" if n_sent else ""
    only = ", case_ids filter" if plan.case_ids is not None else ""
    print(f"{len(cases)} cases after {tier} us/rep{sent}{only}")
    by: dict = {}
    for c in cases:
        k = (c["calc"], c["method"], "sym" if c["symmetric"] else "asym")
        by.setdefault(k, [0, 0])[bool(c.get("sentinel"))] += 1
    for k, (n, s) in sorted(by.items()):
        print(f"  {'.'.join(k):40s} {n}" + (f" + {s} sentinels" if s else ""))
    h_pass, h_val = estimate_hours(plan, cases)
    print(f"estimated ~{h_pass:.2f} h per pass (+ ~{h_val:.2f} h one-off validation in pass 1)")
