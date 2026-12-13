# SPDX-FileCopyrightText: Martijn Govers <martygovers@hotmail.com>
#
# SPDX-License-Identifier: MPL-2.0

"""`pgmbench gate`: a quick between-stages check for hints of a regression (staged, fail-fast runs).

Per case d = log(A/B ratio) - log(A/A ratio) (branch vs main, minus control vs main from the same trials; just
the A/B log-ratio without an internal control). Cases are grouped by (symmetric, calc), model construction
(init-only cases) being its own group "init", and within a group by each value of method, topology, n_nodes,
batch and load_scale with at least `min_cases` cases. A row is a *regression hint* when its mean change is above
`threshold` with z = mean / SE >= `z`. A/A rows with |change| > threshold at |z| >= `z` are reported as *A/A
drift* (environment suspect), without failing the gate.

This is a hint to investigate, not a verdict: within a single pass the per-case SE misses run-wide offsets
(~2% seen between two identical runs), so z is too optimistic. The report has the verdicts.
"""

from __future__ import annotations

import dataclasses
import math

import numpy as np
import pandas as pd

from pgmbench import paths
from pgmbench.analysis import stats
from pgmbench.analysis.load import load

DIMS = ("method", "topology", "n_nodes", "batch", "load_scale")
HEADER = (
    "Gate: hints of a regression (branch vs main, minus the internal A/A control vs main where there is one).\n"
    "A hint to investigate, not a verdict: within a pass the per-case SE misses run-wide offsets, so z is\n"
    "optimistic. Change = geometric mean over the cases of the row (+-SE), z = mean / SE, n = cases."
)


def _row(x: np.ndarray) -> tuple[float, float, float]:
    """(mean, SE, z) of log values."""
    m = float(np.mean(x))
    se = max(float(np.std(x, ddof=1)) / math.sqrt(len(x)), 1e-12) if len(x) > 1 else math.inf
    return m, se, m / se


def _fmt(m: float, se: float) -> str:
    return f"{100 * math.expm1(m):+.1f}% (±{100 * se:.1f})"


def gate_table(campaign: str, min_cases: int = 5) -> pd.DataFrame:
    """One row per (group, dimension, value): A/B-minus-A/A change and, with a control, the A/A change."""
    camp = load(campaign)
    s = stats.Settings(preliminary=True)
    ab = stats.usable(stats.case_table(camp, s)[0])
    if ab.empty:
        return pd.DataFrame()
    c = ab.set_index("case_id")
    c["d"] = np.log(c["ratio"])
    has_control = "control" in (camp.meta.get("builds") or {})
    if has_control:
        aa = stats.usable(stats.case_table(camp, dataclasses.replace(s, pair=("control", "main")))[0])
        aa_ratio = aa.set_index("case_id")["ratio"] if len(aa) else pd.Series(dtype=float)
        c["aa"] = np.log(aa_ratio).reindex(c.index)
        c = c[c["aa"].notna()]
        c["d"] -= c["aa"]
    c["sym"] = np.where(c["symmetric"], "sym", "asym")
    c["group"] = np.where(c["batch"] == "init", "init", c["calc"])
    rows = []
    for (sym, grp), g in c.groupby(["sym", "group"]):
        subsets = [("all", "", g)] + [(d, v, gg) for d in DIMS for v, gg in g.groupby(d) if g[d].nunique() > 1]
        for dim, val, gg in subsets:
            if len(gg) < min_cases:
                continue
            row = {"sym": sym, "group": grp, "dim": dim, "value": str(val), "n": len(gg)}
            row["mean"], row["se"], row["z"] = _row(gg["d"].to_numpy())
            if has_control:
                row["aa_mean"], row["aa_se"], row["aa_z"] = _row(gg["aa"].to_numpy())
            rows.append(row)
    return pd.DataFrame(rows)


def gate(campaigns: list[str], threshold: float = 0.01, z: float = 3.0, min_cases: int = 5) -> int:
    """Print (and write to results/<campaign>/gate.txt) the gate of each campaign. Exit code 1 if any campaign
    has a regression hint, 2 if a campaign cannot be read, else 0."""
    code = 0
    for name in campaigns:
        try:
            t = gate_table(name, min_cases)
        except FileNotFoundError as e:
            print(f"{name}: no campaign database ({e})")
            code = max(code, 2)
            continue
        lines = [f"== {name}", HEADER, ""]
        if t.empty:
            lines.append("no usable cases yet")
        else:
            t["regression"] = (np.expm1(t["mean"]) > threshold) & (t["z"] >= z)
            t["drift"] = False
            if "aa_mean" in t:
                t["drift"] = (np.abs(np.expm1(t["aa_mean"])) > threshold) & (np.abs(t["aa_z"]) >= z)
            show = t[(t["dim"] == "all") | t["regression"] | t["drift"]]
            lines.append(f"{'group':12} {'subset':24} {'change':>16} {'z':>6} {'n':>5}  {'A/A':>16} {'z':>6}  flag")
            for r in show.itertuples():
                aa = f"{_fmt(r.aa_mean, r.aa_se):>16} {r.aa_z:6.1f}" if "aa_mean" in t else f"{'':16} {'':6}"
                flag = ", ".join(f for f, on in (("REGRESSION HINT", r.regression), ("A/A drift", r.drift)) if on)
                subset = "all" if r.dim == "all" else f"{r.dim}={r.value}"
                lines.append(
                    f"{r.sym + ' ' + r.group:12} {subset:24} {_fmt(r.mean, r.se):>16} {r.z:6.1f} {r.n:5d}  {aa}  {flag}"
                )
            n_reg, n_drift = int(t["regression"].sum()), int(t["drift"].sum())
            rule = f"threshold {100 * threshold:g}%, z >= {z:g}, >= {min_cases} cases per row"
            lines += ["", f"{n_reg} regression hint(s), {n_drift} A/A drift warning(s) ({rule})"]
            if n_reg:
                code = max(code, 1)
        text = "\n".join(lines) + "\n"
        print(text)
        (paths.RESULTS / name / "gate.txt").write_bytes(text.encode("utf-8"))
    return code
