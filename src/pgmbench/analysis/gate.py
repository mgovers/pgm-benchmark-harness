# SPDX-FileCopyrightText: Martijn Govers <martygovers@hotmail.com>
#
# SPDX-License-Identifier: MPL-2.0

"""`pgmbench gate`: a quick between-stages check for hints of a regression (staged, fail-fast runs).

Per case: raw = ln(A/B ratio) (branch vs main), with an internal control also aa = ln(A/A ratio) (control vs main
from the same trials) and corrected d = raw - aa; without a control d = raw. Cases are grouped by (symmetric,
calc), model construction (init-only cases) being its own group "init", and within a group by each value of
method, topology, n_nodes, batch and load_scale with at least `min_cases` cases. A row is a *regression hint*
when its raw or its corrected mean change is above `threshold` with z = mean / SE >= `z` (either side): each
file copy of a build can carry its own offset of up to ~2% on cheap cases, so requiring both would let a copy's
offset mask a real regression (raw +2%, corrected -0.4%). A/A rows with |change| > threshold at |z| >= `z` are
reported as *A/A drift* (environment suspect), without failing.

The flagged rows and their cases go to results/<campaign>/gate.json; `pgmbench confirm-plan` turns them into
a *confirm* campaign that re-measures only those cases with more trials. The gate of a confirm campaign
re-evaluates the same rows (the same cases) on its own trials (or pooled with the original's, where both
measured the same way), with the burden of proof reversed: a row *disappeared* only if the upper 90% bound
(mean + 1.645 SE over its cases) of its raw and of its corrected change are both below `margin`; otherwise it
persists and the chain stops.

This is a hint to investigate, not a verdict: within a single pass the per-case SE misses run-wide offsets
(~2% seen between two identical runs), so z is too optimistic. The report has the verdicts.

Accepted rows: a hint that was investigated and found harmless (e.g. a code-layout effect) can be accepted per row
in results/gate-ok/accept.toml (`ACCEPT_HELP`), so that it does not stop every later step of a staged run. An
accepted row is still shown (flag "accepted"), but does not count as a hint, and only while its raw and corrected
change stay at or below the entry's `max_change`: a known row that gets worse is a hint again, and any other row
is unaffected.

Copy rotation (plan key ``copies`` > 1): a row's SE is the SD across its cases / sqrt(n), which cannot see an
offset common to all cases. The mean offset of each slot's k file copies is one (stats.copy_bias_var), so it is
added in quadrature: SE^2 = SD^2 / n + var_copies, with var_copies per value (raw: branch vs main, A/A: control vs
main = 0 as they share their copies, corrected: branch vs control). Without rotation nothing is added (the offset
of a single copy is not estimable from the data).
"""

from __future__ import annotations

import copy
import dataclasses
import fnmatch
import json
import math
import tomllib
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
    "copies",
    "order",
)
HEADER = (
    "Gate: hints of a regression, branch vs main. raw = the A/B change; with an internal A/A control also A/A =\n"
    "control vs main (same trials) and corrected = raw minus A/A. A regression hint is raw OR corrected above\n"
    "the threshold at z >= zmin (the flag says which): each file copy of a build can carry its own offset of up\n"
    "to ~2% on cheap cases, which could mask a regression on one side. A hint to investigate, not a verdict:\n"
    "within a pass the per-case SE misses run-wide offsets, so z is optimistic. Change = geometric mean over the\n"
    "cases of the row (+-SE), z = mean / SE, n = cases."
)
CONFIRM_HEADER = (
    "Confirm gate: the hint rows of {orig}, re-measured here with more trials ({basis} decides).\n"
    "A row disappeared with more data only if it is shown small: the upper 90% bound (ub90 = mean + 1.645 SE\n"
    "over its cases) of raw and of corrected are both below the margin; otherwise it PERSISTS. 'too few cases'\n"
    "(fewer usable cases than min_cases) counts as not resolved."
)
ACCEPT_HELP = """\
# Gate rows accepted after an investigation (`pgmbench gate`). One [[accept]] table per row:
#   campaign   = glob on the campaign name (a confirm campaign matches by its original's name)
#   row        = "<sym> <group> <subset>", as the gate prints it, e.g. "sym sc topology=heavily meshed"
#   max_change = accepted only while the raw and the corrected change are at or below this (0.03 = 3%)
#   reason     = why (shown in gate.txt; keep the evidence here or in a file next to this one)
"""
DEFAULT_MAX_CHANGE = 0.03
S = stats.Settings(preliminary=True)
Z90 = 1.645  # one-sided 90% normal quantile: upper bound of a row's mean change in the confirm round


def _row(x: np.ndarray, extra_var: float = 0.0) -> tuple[float, float, float]:
    """(mean, SE, z) of log values; `extra_var`: variance of an offset common to all values, added to SE^2."""
    m = float(np.mean(x))
    se = max(math.sqrt(float(np.var(x, ddof=1)) / len(x) + extra_var), 1e-12) if len(x) > 1 else math.inf
    return m, se, m / se


def _pct(x: float) -> str:
    return f"{100 * x:+.1f}%" if math.isfinite(x) else "inf"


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


def copy_vars(camps: list[Campaign]) -> dict[str, pd.Series]:
    """Per case, the SD (log) of the common copy offset (stats.copy_sigma_by_case: per cost tier) of each per-case
    value: raw (branch vs main), aa (control vs main) and d (corrected: branch vs control; raw without a control).
    The largest over `camps` (pooled campaigns run the same plan); empty without copy rotation."""
    out = {"raw": pd.Series(dtype=float), "aa": pd.Series(dtype=float), "d": pd.Series(dtype=float)}
    for camp in camps:
        has_control = "control" in (camp.meta.get("builds") or {})
        pairs = {"raw": ("branch", "main"), "aa": ("control", "main"), "d": ("branch", "control")}
        if not has_control:
            pairs["d"] = pairs["raw"]
        for key, pair in pairs.items():
            sd = stats.copy_sigma_by_case(camp, S, pair)
            out[key] = sd if out[key].empty else pd.concat([out[key], sd], axis=1).max(axis=1)
    return out


def _common_var(sd: pd.Series | None, ids) -> float:
    """Variance (log^2) of the mean copy offset of the cases `ids`: their tiers' offsets taken as fully correlated
    (an upper bound), i.e. the square of their mean SD; 0 without copy rotation."""
    if sd is None or sd.empty:
        return 0.0
    return float(sd.reindex(ids).fillna(0.0).mean()) ** 2


def _stats(g: pd.DataFrame, extra: dict[str, pd.Series] | None = None) -> dict:
    """(n, mean / se / z) of the corrected (d), raw and A/A values of the cases `g`; `extra`: copy_vars."""
    extra = extra or {}
    row: dict = {"n": len(g)}
    row["mean"], row["se"], row["z"] = _row(g["d"].to_numpy(), _common_var(extra.get("d"), g.index))
    row["raw_mean"], row["raw_se"], row["raw_z"] = _row(g["raw"].to_numpy(), _common_var(extra.get("raw"), g.index))
    if "aa" in g:
        row["aa_mean"], row["aa_se"], row["aa_z"] = _row(g["aa"].to_numpy(), _common_var(extra.get("aa"), g.index))
    return row


def rows_table(c: pd.DataFrame, min_cases: int = 5, extra: dict[str, pd.Series] | None = None) -> pd.DataFrame:
    """One row per (group, dimension, value) of the per-case values (`case_values`), with the row's case ids.
    `extra`: copy_vars of the campaign(s), added to every row's SE^2."""
    if c.empty:
        return pd.DataFrame()
    rows = []
    for (sym, grp), g in c.groupby(["sym", "group"]):
        subsets = [("all", "", g)] + [(d, v, gg) for d in DIMS for v, gg in g.groupby(d) if g[d].nunique() > 1]
        for dim, val, gg in subsets:
            if len(gg) < min_cases:
                continue
            rows.append(
                {
                    "sym": sym,
                    "group": grp,
                    "dim": dim,
                    "value": str(val),
                    **_stats(gg, extra),
                    "case_ids": sorted(gg.index),
                }
            )
    return pd.DataFrame(rows)


def gate_table(campaign: str, min_cases: int = 5) -> pd.DataFrame:
    """One row per (group, dimension, value): corrected change (mean / se / z), raw A/B change (raw_*) and, with
    a control, the A/A change (aa_*)."""
    camp = load(campaign)
    return rows_table(case_values([camp]), min_cases, copy_vars([camp]))


def ub90(mean: float, se: float | None) -> float:
    """Upper 90% bound of a row's mean change (as a change, not a log): mean + 1.645 SE (SE None = infinite)."""
    return math.expm1(mean + Z90 * se) if se is not None and math.isfinite(se) else math.inf


def is_small(r, margin: float) -> bool:
    """The confirm round's criterion (a dict of `_stats`): the upper 90% bounds of the raw and, with a control, the
    corrected change are both below `margin`."""
    small = ub90(r["raw_mean"], r.get("raw_se")) < margin
    return bool(small and ("aa_mean" not in r or ub90(r["mean"], r.get("se")) < margin))


def _flags(t: pd.DataFrame, threshold: float, z: float) -> pd.DataFrame:
    t = t.copy()
    t["hint_corrected"] = (np.expm1(t["mean"]) > threshold) & (t["z"] >= z)
    t["hint_raw"] = (np.expm1(t["raw_mean"]) > threshold) & (t["raw_z"] >= z)
    t["regression"] = t["hint_corrected"] | t["hint_raw"]
    t["drift"] = False
    if "aa_mean" in t:
        t["drift"] = (np.abs(np.expm1(t["aa_mean"])) > threshold) & (np.abs(t["aa_z"]) >= z)
    return t


def _trigger(r, has_aa: bool, fmt: str = "{}") -> str:
    """Which side(s) raised a hint: "raw", "corrected" or "raw+corrected" ("" without a control: raw = corrected)."""
    if not has_aa:
        return ""
    return fmt.format("+".join(k for k, on in (("raw", r["hint_raw"]), ("corrected", r["hint_corrected"])) if on))


def _subset(r) -> str:
    return "all" if r["dim"] == "all" else f"{r['dim']}={r['value']}"


@dataclasses.dataclass(frozen=True)
class Acceptance:
    campaign: str
    row: str
    max_change: float
    reason: str


def accept_file() -> Path:
    return paths.RESULTS / "gate-ok" / "accept.toml"


def load_acceptances(path: Path | None = None) -> list[Acceptance]:
    """The [[accept]] entries of `path` (default results/gate-ok/accept.toml; none if it does not exist). ValueError
    on an entry without campaign, row or reason."""
    path = path or accept_file()
    if not path.exists():
        return []
    out = []
    for i, e in enumerate(tomllib.loads(path.read_text(encoding="utf-8")).get("accept", [])):
        missing = [k for k in ("campaign", "row", "reason") if not e.get(k)]
        if missing:
            raise ValueError(f"{path}: accept entry {i + 1} lacks {', '.join(missing)}")
        row = " ".join(str(e["row"]).split())
        out.append(Acceptance(str(e["campaign"]), row, float(e.get("max_change", DEFAULT_MAX_CHANGE)), e["reason"]))
    return out


def _row_key(r) -> str:
    return f"{r['sym']} {r['group']} {_subset(r)}"


def accepted(acc: list[Acceptance], campaign: str, r) -> Acceptance | None:
    """The acceptance that covers row `r` (a dict with sym / group / dim / value, raw_mean and mean as logs) of
    `campaign`, if its raw and corrected change are within the entry's max_change; else None."""
    key = _row_key(r)
    for a in acc:
        if a.row == key and fnmatch.fnmatchcase(campaign, a.campaign):
            changes = [math.expm1(r[k]) for k in ("raw_mean", "mean") if r.get(k) is not None]
            if all(c <= a.max_change for c in changes):
                return a
    return None


def _accept_lines(rows: list[tuple[dict, Acceptance]]) -> list[str]:
    return [f"accepted: {_row_key(r)} (<= {100 * a.max_change:g}%): {a.reason}" for r, a in rows]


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
    name: str,
    threshold: float = 0.01,
    z: float = 3.0,
    min_cases: int = 5,
    pooled: bool = False,
    margin: float = 0.02,
    acceptances: list[Acceptance] | None = None,
) -> GateResult:
    """The gate of one campaign, without writing anything (FileNotFoundError if there is no campaign).
    `acceptances`: accepted rows (`load_acceptances`); None = none."""
    acc = acceptances or []
    camp = load(name)
    rule = f"threshold {100 * threshold:g}%, z >= {z:g}, >= {min_cases} cases per row"
    data: dict = {"campaign": name, "threshold": threshold, "z": z, "min_cases": min_cases}
    if (camp.meta.get("plan") or {}).get("plan", {}).get("confirm_of"):
        data["margin"] = margin
        rule = f"ub90 < margin {100 * margin:g}%, >= {min_cases} cases per row"
        return _evaluate_confirm(camp, data, rule, pooled, acc)
    lines = [f"== {name}", HEADER, ""]
    extra = copy_vars([camp])
    lines += _copy_note(extra)
    t = rows_table(case_values([camp]), min_cases, extra)
    data.update(rows=[], case_ids=[], drift=0, copy_se={k: float(v.max()) if len(v) else 0.0 for k, v in extra.items()})
    if t.empty:
        lines.append("no usable cases yet")
        return GateResult("\n".join(lines) + "\n", data, 0)
    t = _flags(t, threshold, z)
    t["accepted"] = [accepted(acc, name, r) if r["regression"] else None for r in t.to_dict("records")]
    t["hint"] = t["regression"] & t["accepted"].isna()
    has_aa = "aa_mean" in t
    show = t[(t["dim"] == "all") | t["regression"] | t["drift"]]
    lines.append(
        f"{'group':12} {'subset':24} {'raw change':>16} {'z':>6}  {'A/A':>16} {'z':>6}  "
        f"{'corrected':>16} {'z':>6} {'n':>5}  flag"
    )
    for r in show.to_dict("records"):
        aa = f"{_fmt(r['aa_mean'], r['aa_se']):>16} {r['aa_z']:6.1f}" if has_aa else f"{'':16} {'':6}"
        hint = "REGRESSION HINT" + _trigger(r, has_aa, " ({})")
        flags = ((hint, r["hint"]), (f"accepted {hint.lower()}", r["accepted"] is not None), ("A/A drift", r["drift"]))
        flag = ", ".join(f for f, on in flags if on)
        lines.append(
            f"{r['sym'] + ' ' + r['group']:12} {_subset(r):24} {_fmt(r['raw_mean'], r['raw_se']):>16} "
            f"{r['raw_z']:6.1f}  {aa}  {_fmt(r['mean'], r['se']):>16} {r['z']:6.1f} {r['n']:5d}  {flag}".rstrip()
        )
    hints = [_row_json(r) | {"trigger": _trigger(r, has_aa)} for r in t[t["hint"]].to_dict("records")]
    acc_rows = [(r, r["accepted"]) for r in t[t["accepted"].notna()].to_dict("records")]
    n_drift = int(t["drift"].sum())
    data.update(
        rows=hints,
        case_ids=_union(hints),
        drift=n_drift,
        accepted=[_row_json(r) | {"reason": a.reason, "max_change": a.max_change} for r, a in acc_rows],
    )
    lines += ["", f"{len(hints)} regression hint(s), {n_drift} A/A drift warning(s) ({rule})"]
    if acc_rows:
        lines += [f"{len(acc_rows)} hint row(s) accepted ({accept_file()}):", *_accept_lines(acc_rows)]
    if hints:
        lines.append(f"{len(data['case_ids'])} case(s) in the hint rows (gate.json; `pgmbench confirm-plan {name}`)")
    return GateResult("\n".join(lines) + "\n", data, 1 if hints else 0)


def _copy_note(extra: dict[str, pd.Series]) -> list[str]:
    span = {k: (v.min(), v.max()) for k, v in extra.items() if len(v) and v.max() > 0}
    if not span:
        return []
    se = ", ".join(f"{k} ±{100 * lo:.2f}..{100 * hi:.2f}%" for k, (lo, hi) in span.items())
    return [
        f"copy rotation: each SE includes the common offset of the slots' file-copy means, per cost tier ({se})",
        "",
    ]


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


def _evaluate_confirm(camp: Campaign, data: dict, rule: str, pooled: bool, acc: list[Acceptance]) -> GateResult:
    margin, min_cases = data["margin"], data["min_cases"]
    plan = camp.meta["plan"]["plan"]
    orig_name, orig_rows = plan["confirm_of"], plan.get("confirm_rows") or []
    own, extra = case_values([camp]), {"confirm": copy_vars([camp])}
    both, note = None, ""
    try:
        orig = load(orig_name)
    except FileNotFoundError:
        note = f"original campaign {orig_name} not found: confirm trials only"
    else:
        why = poolable(orig.meta, camp.meta)
        if why is None:
            both = case_values([orig, camp])
            extra["pooled"] = copy_vars([orig, camp])
        else:
            note = f"not pooled with {orig_name}: {why}"
    basis = "pooled" if pooled and both is not None else "confirm"
    lines = [f"== {camp.name}", CONFIRM_HEADER.format(orig=orig_name, basis=f"{basis} data"), ""]
    if note:
        lines += [note, ""]
    lines += _copy_note(extra[basis])
    lines.append(
        f"{'group':12} {'subset':24} {'':9} {'raw change':>16} {'z':>6} {'ub90':>7}  {'corrected':>16} {'z':>6}"
        f" {'ub90':>7} {'n':>5}  result"
    )
    out_rows: list[dict] = []
    acc_rows: list[tuple[dict, Acceptance]] = []
    for o in orig_rows:
        ids = set(o["case_ids"])
        res = {k: o[k] for k in ("sym", "group", "dim", "value", "subset", "case_ids")}
        res["original"] = {k: o.get(k) for k in ("n", "mean", "se", "z", "raw_mean", "raw_se", "raw_z")}
        for label, c in (("confirm", own), ("pooled", both)):
            sub = c[c.index.isin(ids)] if c is not None and not c.empty else None
            if sub is not None and len(sub) >= min_cases:
                st = _stats(sub, extra[label])
                st["raw_ub90"], st["ub90"] = ub90(st["raw_mean"], st["raw_se"]), ub90(st["mean"], st["se"])
                res[label] = {k: _clean(v) for k, v in st.items()}
        decide = res.get(basis)
        res["status"] = "too few cases" if decide is None else "disappeared" if is_small(decide, margin) else "persists"
        a = accepted(acc, orig_name, res | (decide or {})) if res["status"] == "persists" else None
        if a is not None:
            res.update(status="accepted", reason=a.reason, max_change=a.max_change)
            acc_rows.append((res, a))
        out_rows.append(res)
        head = f"{o['sym'] + ' ' + o['group']:12} {o['subset']:24}"
        for i, label in enumerate(("original", "confirm", "pooled")):
            r = res.get(label)
            if label == "pooled" and both is None:
                continue
            cells = "  (too few cases)"
            if r is not None:
                se, raw_se = (r.get("se") or math.inf), (r.get("raw_se") or math.inf)
                raw_ub, ub = (_pct(ub90(r["raw_mean"], r.get("raw_se"))), _pct(ub90(r["mean"], r.get("se"))))
                cells = (
                    f" {_fmt(r['raw_mean'], raw_se):>16} {r['raw_z']:6.1f} {raw_ub:>7}  {_fmt(r['mean'], se):>16}"
                    f" {r['z']:6.1f} {ub:>7} {r['n']:5d}"
                )
            tail = f"  {'PERSISTS' if res['status'] == 'persists' else res['status']}" if i == 0 else ""
            tail += " (persists)" if i == 0 and res["status"] == "accepted" else ""
            lines.append(f"{head if i == 0 else '':37} {label:9}{cells}{tail}")
    persist = [r for r in out_rows if r["status"] not in ("disappeared", "accepted")]
    data.update(
        confirm_of=orig_name,
        basis=basis,
        pooled_with_original=both is not None,
        rows=persist,
        checked=out_rows,
        case_ids=_union(persist),
        accepted=[
            {k: r[k] for k in ("sym", "group", "dim", "value", "subset", "reason", "max_change")} for r, _ in acc_rows
        ],
    )
    n_p = sum(r["status"] == "persists" for r in out_rows)
    n_u = len(persist) - n_p
    n_d = sum(r["status"] == "disappeared" for r in out_rows)
    lines += ["", f"{n_p} hint(s) persist, {n_u} unresolved (too few cases), {n_d} disappeared with more data ({rule})"]
    if acc_rows:
        lines += [f"{len(acc_rows)} persisting row(s) accepted ({accept_file()}):", *_accept_lines(acc_rows)]
    return GateResult("\n".join(lines) + "\n", data, 1 if persist else 0)


def gate(
    campaigns: list[str],
    threshold: float = 0.01,
    z: float = 3.0,
    min_cases: int = 5,
    pooled: bool = False,
    margin: float = 0.02,
    accept: Path | None = None,
) -> int:
    """Print (and write to results/<campaign>/gate.txt and gate.json) the gate of each campaign. Exit code 1 if any
    campaign has a regression hint that is not accepted (a confirm campaign: a hint that persists or is unresolved),
    2 if a campaign or the acceptance file (`accept`, default results/gate-ok/accept.toml) cannot be read, else 0."""
    try:
        acc = load_acceptances(accept)
    except (ValueError, tomllib.TOMLDecodeError) as e:
        print(f"gate: {e}")
        return 2
    code = 0
    for name in campaigns:
        try:
            res = evaluate(name, threshold, z, min_cases, pooled, margin, acc)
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
