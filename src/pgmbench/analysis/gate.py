# SPDX-FileCopyrightText: Martijn Govers <martygovers@hotmail.com>
#
# SPDX-License-Identifier: MPL-2.0

"""`pgmbench gate`: a quick between-stages check for hints of a regression (staged, fail-fast runs).

Per case: raw = ln(A/B ratio) (branch vs main), with an internal control also aa = ln(A/A ratio) (control vs main
from the same trials) and corrected d = raw - aa; without a control d = raw. Cases are grouped by (symmetric,
calc), model construction (init-only cases) being its own group "init", and within a group by each value of
method, topology, n_nodes, batch and load_scale with at least `min_cases` cases. A row is a *regression hint*
only when both its raw and its corrected mean change are above `threshold`, each with z = mean / SE >= `z`: each
file copy of a build can carry its own offset of ~1-2% on cheap cases, so a corrected change alone can be the
control copy's offset (and a raw change alone the candidate's, which the control would have shown). A/A rows
with |change| > threshold at |z| >= `z` are reported as *A/A drift* (environment suspect), without failing.

The flagged rows and their cases go to results/<campaign>/gate.json; `pgmbench confirm-plan` turns them into
a *confirm* campaign that re-measures only those cases with more trials. The gate of a confirm campaign
re-evaluates the same rows (the same cases) on its own trials, and pooled with the original's trials where
both measured the same way; the chain stops only on a hint that persists.

This is a hint to investigate, not a verdict: within a single pass the per-case SE misses run-wide offsets
(~2% seen between two identical runs), so z is too optimistic. The report has the verdicts.
"""

from __future__ import annotations

import copy
import dataclasses
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from pgmbench import paths
from pgmbench.analysis import stats
from pgmbench.analysis.load import Campaign, load
from pgmbench.plan import expand, plan_from_raw, plan_toml

DIMS = ("method", "topology", "n_nodes", "batch", "load_scale")
CASE_COLS = ["calc", "method", "symmetric", "topology", "n_nodes", "batch", "load_scale"]
CONFIRM_PASSES = 5
# plan settings that change what a trial measures: a confirm campaign is pooled with its original only if these,
# the builds and the worker code are the same (confirm-plan copies the original's frozen plan, so they are)
MEASURE_KEYS = (
    "seed",
    "reps",
    "core_reps",
    "warmup",
    "cooldown_s",
    "max_rep_seconds",
    "rep_timeout_factor",
    "aa",
    "baseline",
    "candidate",
    "control",
    "control_env",
    "order",
)
HEADER = (
    "Gate: hints of a regression, branch vs main. raw = the A/B change; with an internal A/A control also A/A =\n"
    "control vs main (same trials) and corrected = raw minus A/A. A regression hint needs both raw and corrected\n"
    "above the threshold, each at z >= zmin: each file copy of a build can carry its own ~1-2% offset on cheap\n"
    "cases, so one of them alone can be a copy's offset. A hint to investigate, not a verdict: within a pass the\n"
    "per-case SE misses run-wide offsets, so z is optimistic. Change = geometric mean over the cases of the row\n"
    "(+-SE), z = mean / SE, n = cases."
)
CONFIRM_HEADER = (
    "Confirm gate: the hint rows of {orig}, re-measured here with more trials ({basis} decides).\n"
    "A row persists if raw and corrected are both still above the threshold, each at z >= zmin; else it\n"
    "disappeared with more data. 'too few cases' (fewer usable cases than min_cases) counts as not resolved."
)
S = stats.Settings(preliminary=True)


def _row(x: np.ndarray) -> tuple[float, float, float]:
    """(mean, SE, z) of log values."""
    m = float(np.mean(x))
    se = max(float(np.std(x, ddof=1)) / math.sqrt(len(x)), 1e-12) if len(x) > 1 else math.inf
    return m, se, m / se


def _fmt(m: float, se: float) -> str:
    return f"{100 * math.expm1(m):+.1f}% (±{100 * se:.1f})"


def _usable_trials(camp: Campaign, pair: tuple[str, str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(per-trial log-ratios, per-case table) of the usable cases of one comparison."""
    ct = stats.case_table(camp, dataclasses.replace(S, pair=pair))
    ok = stats.usable(ct[0])
    if ok.empty:
        return pd.DataFrame({"case_id": pd.Series(dtype=str), "log_ratio": pd.Series(dtype=float)}), ok
    tr = ct[1]
    return tr.loc[tr["case_id"].isin(ok["case_id"]), ["case_id", "log_ratio"]], ok


def case_values(camps: list[Campaign]) -> pd.DataFrame:
    """Per case: raw = mean ln(branch/main) over its trials in all `camps` (pooled: concatenated per case), aa = the
    same for control/main with a control (cases without A/A trials are left out), d = raw - aa (raw without a
    control). A case contributes a campaign's trials where it is usable in that campaign."""
    ab, aa, dims = [], [], []
    has_control = False
    for camp in camps:
        t, ok = _usable_trials(camp, ("branch", "main"))
        ab.append(t)
        dims.append(ok)
        if "control" in (camp.meta.get("builds") or {}):
            has_control = True
            aa.append(_usable_trials(camp, ("control", "main"))[0])
    dims = [d for d in dims if not d.empty]
    if not dims:
        return pd.DataFrame()
    c = pd.concat(dims).drop_duplicates("case_id").set_index("case_id")[CASE_COLS].copy()
    trials = pd.concat([t for t in ab if len(t)]).groupby("case_id")["log_ratio"]
    c["raw"], c["trials"] = trials.mean(), trials.size()
    c["d"] = c["raw"]
    if has_control:
        aa = [t for t in aa if len(t)]
        c["aa"] = pd.concat(aa).groupby("case_id")["log_ratio"].mean().reindex(c.index) if aa else np.nan
        c = c[c["aa"].notna()].copy()
        c["d"] = c["raw"] - c["aa"]
    c["sym"] = np.where(c["symmetric"], "sym", "asym")
    c["group"] = np.where(c["batch"] == "init", "init", c["calc"])
    return c


def _stats(g: pd.DataFrame) -> dict:
    row: dict = {"n": len(g)}
    row["mean"], row["se"], row["z"] = _row(g["d"].to_numpy())
    row["raw_mean"], row["raw_se"], row["raw_z"] = _row(g["raw"].to_numpy())
    if "aa" in g:
        row["aa_mean"], row["aa_se"], row["aa_z"] = _row(g["aa"].to_numpy())
    return row


def rows_table(c: pd.DataFrame, min_cases: int = 5) -> pd.DataFrame:
    """One row per (group, dimension, value) of the per-case values (`case_values`), with the row's case ids."""
    if c.empty:
        return pd.DataFrame()
    rows = []
    for (sym, grp), g in c.groupby(["sym", "group"]):
        subsets = [("all", "", g)] + [(d, v, gg) for d in DIMS for v, gg in g.groupby(d) if g[d].nunique() > 1]
        for dim, val, gg in subsets:
            if len(gg) < min_cases:
                continue
            rows.append(
                {"sym": sym, "group": grp, "dim": dim, "value": str(val), **_stats(gg), "case_ids": sorted(gg.index)}
            )
    return pd.DataFrame(rows)


def gate_table(campaign: str, min_cases: int = 5) -> pd.DataFrame:
    """One row per (group, dimension, value): corrected change (mean / se / z), raw A/B change (raw_*) and, with
    a control, the A/A change (aa_*)."""
    return rows_table(case_values([load(campaign)]), min_cases)


def is_hint(r, threshold: float, z: float) -> bool:
    """Raw and corrected change both above the threshold, each at z >= `z` (a row / dict of `_stats`)."""
    return bool(
        math.expm1(r["mean"]) > threshold and r["z"] >= z and math.expm1(r["raw_mean"]) > threshold and r["raw_z"] >= z
    )


def _flags(t: pd.DataFrame, threshold: float, z: float) -> pd.DataFrame:
    t = t.copy()
    corrected = (np.expm1(t["mean"]) > threshold) & (t["z"] >= z)
    raw = (np.expm1(t["raw_mean"]) > threshold) & (t["raw_z"] >= z)
    t["regression"] = corrected & raw
    # one of the two alone: informative, not failing (with a control; without one raw = corrected)
    t["corrected_only"] = corrected & ~raw
    t["raw_only"] = raw & ~corrected
    t["drift"] = False
    if "aa_mean" in t:
        t["drift"] = (np.abs(np.expm1(t["aa_mean"])) > threshold) & (np.abs(t["aa_z"]) >= z)
    return t


def _subset(r) -> str:
    return "all" if r["dim"] == "all" else f"{r['dim']}={r['value']}"


def _clean(v):
    """JSON-safe: numpy scalars -> Python, non-finite floats -> None."""
    if isinstance(v, np.generic):
        v = v.item()
    if isinstance(v, float) and not math.isfinite(v):
        return None
    return v


def _row_json(r: dict) -> dict:
    keys = ("sym", "group", "dim", "value", "n", "mean", "se", "z", "raw_mean", "raw_se", "raw_z")
    out = {k: _clean(r[k]) for k in (*keys, "aa_mean", "aa_se", "aa_z") if k in r and not pd.isna(r[k])}
    out["subset"] = _subset(r)
    out["case_ids"] = list(r["case_ids"])
    return out


def _union(rows: list[dict]) -> list[str]:
    return sorted({cid for r in rows for cid in r["case_ids"]})


@dataclasses.dataclass
class GateResult:
    text: str
    data: dict  # what goes to gate.json
    code: int  # 0 = no hints, 1 = hint(s) (confirm: a hint persists or is unresolved)


def evaluate(
    name: str, threshold: float = 0.01, z: float = 3.0, min_cases: int = 5, pooled: bool = False
) -> GateResult:
    """The gate of one campaign, without writing anything (FileNotFoundError if there is no campaign)."""
    camp = load(name)
    rule = f"threshold {100 * threshold:g}%, z >= {z:g}, >= {min_cases} cases per row"
    data: dict = {"campaign": name, "threshold": threshold, "z": z, "min_cases": min_cases}
    if (camp.meta.get("plan") or {}).get("plan", {}).get("confirm_of"):
        return _evaluate_confirm(camp, data, rule, pooled)
    lines = [f"== {name}", HEADER, ""]
    t = rows_table(case_values([camp]), min_cases)
    data.update(rows=[], case_ids=[], drift=0)
    if t.empty:
        lines.append("no usable cases yet")
        return GateResult("\n".join(lines) + "\n", data, 0)
    t = _flags(t, threshold, z)
    has_aa = "aa_mean" in t
    show = t[(t["dim"] == "all") | t["regression"] | t["corrected_only"] | t["raw_only"] | t["drift"]]
    lines.append(
        f"{'group':12} {'subset':24} {'raw change':>16} {'z':>6}  {'A/A':>16} {'z':>6}  "
        f"{'corrected':>16} {'z':>6} {'n':>5}  flag"
    )
    for r in show.to_dict("records"):
        aa = f"{_fmt(r['aa_mean'], r['aa_se']):>16} {r['aa_z']:6.1f}" if has_aa else f"{'':16} {'':6}"
        flags = (
            ("REGRESSION HINT", r["regression"]),
            ("corrected only", r["corrected_only"]),
            ("raw only", r["raw_only"]),
            ("A/A drift", r["drift"]),
        )
        flag = ", ".join(f for f, on in flags if on)
        lines.append(
            f"{r['sym'] + ' ' + r['group']:12} {_subset(r):24} {_fmt(r['raw_mean'], r['raw_se']):>16} "
            f"{r['raw_z']:6.1f}  {aa}  {_fmt(r['mean'], r['se']):>16} {r['z']:6.1f} {r['n']:5d}  {flag}".rstrip()
        )
    hints = [_row_json(r) for r in t[t["regression"]].to_dict("records")]
    n_drift = int(t["drift"].sum())
    data.update(rows=hints, case_ids=_union(hints), drift=n_drift)
    lines += ["", f"{len(hints)} regression hint(s), {n_drift} A/A drift warning(s) ({rule})"]
    if hints:
        lines.append(f"{len(data['case_ids'])} case(s) in the hint rows (gate.json; `pgmbench confirm-plan {name}`)")
    return GateResult("\n".join(lines) + "\n", data, 1 if hints else 0)


def poolable(a: dict, b: dict) -> str | None:
    """None if the trials of the campaigns with meta `a` and `b` measure the same thing (same builds, worker code
    and measurement settings), else the reason why not."""
    if a.get("build_key") != b.get("build_key"):
        return "the builds differ"
    if a.get("harness") != b.get("harness"):
        return "the worker / generator code differs"
    pa, pb = plan_from_raw(a["plan"]), plan_from_raw(b["plan"])
    diff = [k for k in MEASURE_KEYS if getattr(pa, k) != getattr(pb, k)]
    return f"measurement settings differ ({', '.join(diff)})" if diff else None


def _evaluate_confirm(camp: Campaign, data: dict, rule: str, pooled: bool) -> GateResult:
    threshold, z, min_cases = data["threshold"], data["z"], data["min_cases"]
    plan = camp.meta["plan"]["plan"]
    orig_name, orig_rows = plan["confirm_of"], plan.get("confirm_rows") or []
    own = case_values([camp])
    both, note = None, ""
    try:
        orig = load(orig_name)
    except FileNotFoundError:
        note = f"original campaign {orig_name} not found: confirm trials only"
    else:
        why = poolable(orig.meta, camp.meta)
        if why is None:
            both = case_values([orig, camp])
        else:
            note = f"not pooled with {orig_name}: {why}"
    basis = "pooled" if pooled and both is not None else "confirm"
    lines = [f"== {camp.name}", CONFIRM_HEADER.format(orig=orig_name, basis=f"{basis} data"), ""]
    if note:
        lines += [note, ""]
    lines.append(
        f"{'group':12} {'subset':24} {'':9} {'raw change':>16} {'z':>6}  {'corrected':>16} {'z':>6} {'n':>5}  result"
    )
    out_rows = []
    for o in orig_rows:
        ids = set(o["case_ids"])
        res = {k: o[k] for k in ("sym", "group", "dim", "value", "subset", "case_ids")}
        res["original"] = {k: o.get(k) for k in ("n", "mean", "se", "z", "raw_mean", "raw_se", "raw_z")}
        for label, c in (("confirm", own), ("pooled", both)):
            sub = c[c.index.isin(ids)] if c is not None and not c.empty else None
            if sub is not None and len(sub) >= min_cases:
                res[label] = {k: _clean(v) for k, v in _stats(sub).items()}
        decide = res.get(basis)
        res["status"] = (
            "too few cases" if decide is None else "persists" if is_hint(decide, threshold, z) else "disappeared"
        )
        out_rows.append(res)
        head = f"{o['sym'] + ' ' + o['group']:12} {o['subset']:24}"
        for i, label in enumerate(("original", "confirm", "pooled")):
            r = res.get(label)
            if label == "pooled" and both is None:
                continue
            cells = "  (too few cases)"
            if r is not None:
                se, raw_se = (r.get("se") or math.inf), (r.get("raw_se") or math.inf)
                cells = (
                    f" {_fmt(r['raw_mean'], raw_se):>16} {r['raw_z']:6.1f}  {_fmt(r['mean'], se):>16} {r['z']:6.1f}"
                    f" {r['n']:5d}"
                )
            tail = f"  {'PERSISTS' if res['status'] == 'persists' else res['status']}" if i == 0 else ""
            lines.append(f"{head if i == 0 else '':37} {label:9}{cells}{tail}")
    persist = [r for r in out_rows if r["status"] != "disappeared"]
    data.update(
        confirm_of=orig_name,
        basis=basis,
        pooled_with_original=both is not None,
        rows=persist,
        checked=out_rows,
        case_ids=_union(persist),
    )
    n_p = sum(r["status"] == "persists" for r in out_rows)
    n_u = len(persist) - n_p
    n_d = len(out_rows) - len(persist)
    lines += ["", f"{n_p} hint(s) persist, {n_u} unresolved (too few cases), {n_d} disappeared with more data ({rule})"]
    return GateResult("\n".join(lines) + "\n", data, 1 if persist else 0)


def gate(
    campaigns: list[str], threshold: float = 0.01, z: float = 3.0, min_cases: int = 5, pooled: bool = False
) -> int:
    """Print (and write to results/<campaign>/gate.txt and gate.json) the gate of each campaign. Exit code 1 if any
    campaign has a regression hint (a confirm campaign: a hint that persists or is unresolved), 2 if a campaign
    cannot be read, else 0."""
    code = 0
    for name in campaigns:
        try:
            res = evaluate(name, threshold, z, min_cases, pooled)
        except FileNotFoundError as e:
            print(f"{name}: no campaign database ({e})")
            code = max(code, 2)
            continue
        print(res.text)
        folder = paths.RESULTS / name
        (folder / "gate.txt").write_bytes(res.text.encode("utf-8"))
        (folder / "gate.json").write_bytes((json.dumps(res.data, indent=1) + "\n").encode("utf-8"))
        code = max(code, res.code)
    return code


def confirm_raw(snapshot: dict, gate_data: dict, passes: int = CONFIRM_PASSES) -> dict:
    """The plan snapshot of a confirm campaign: the original campaign's frozen plan (so its cases and measurement
    settings are the same), restricted to the cases of the gate's hint rows, `passes` fixed passes, no adaptive
    phase, with the rows to re-evaluate."""
    if gate_data.get("confirm_of"):
        raise ValueError(f"{gate_data['campaign']} is a confirm campaign itself")
    if not gate_data.get("rows"):
        raise ValueError(f"the gate of {gate_data['campaign']} has no regression hints to confirm")
    raw = copy.deepcopy(snapshot)
    p = raw["plan"]
    for k in ("extends", "stop_at"):
        p.pop(k, None)
    p.update(
        name=f"{p.get('name', 'plan')}-confirm",
        passes=passes,
        adaptive=False,
        case_ids=list(gate_data["case_ids"]),
        confirm_of=gate_data["campaign"],
        confirm_rows=[{k: v for k, v in r.items() if v is not None} for r in gate_data["rows"]],
    )
    expand(plan_from_raw(raw))  # validates (every case id is one of the plan's)
    return raw


def write_confirm_plan(campaign: str, out: Path, passes: int = CONFIRM_PASSES) -> tuple[Path, int]:
    """Write the confirm plan of `campaign` (from its results/<campaign>/gate.json) to `out` (a .toml file, or a
    folder: <folder>/<campaign>-confirm.toml). Returns (path, number of cases)."""
    from pgmbench.store import Store

    folder = paths.RESULTS / campaign
    gate_json = folder / "gate.json"
    if not gate_json.exists():
        raise FileNotFoundError(f"no gate result for {campaign} ({gate_json}): run `pgmbench gate {campaign}` first")
    st = Store(folder / "results.sqlite", read_only=True)
    try:
        snapshot = st.get_meta("plan")
    finally:
        st.close()
    raw = confirm_raw(snapshot, json.loads(gate_json.read_text(encoding="utf-8")), passes)
    if out.suffix != ".toml":
        out = out / f"{campaign}-confirm.toml"
    out.parent.mkdir(parents=True, exist_ok=True)
    n = len(raw["plan"]["case_ids"])
    head = (
        f"# Confirm plan for {campaign} (generated by `pgmbench confirm-plan`): its frozen plan, restricted to the\n"
        f"# {n} case(s) of the gate's regression hints, {passes} passes, no adaptive phase. `pgmbench gate` on the\n"
        f"# confirm campaign re-evaluates the rows below on its trials.\n"
    )
    out.write_bytes((head + plan_toml(raw)).encode("utf-8"))
    return out, n
