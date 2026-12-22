# SPDX-FileCopyrightText: Martijn Govers <martygovers@hotmail.com>
#
# SPDX-License-Identifier: MPL-2.0

"""Compute tools/overview/data/final.json: the 21-22 December headline tables (3-pass asym #2 vs main and #4 vs #2,
broad symmetric #4 vs #2) from the campaign databases. Run from the repo root: uv run python tools/overview/final_tables.py"""

import json
from pathlib import Path
from typing import Any

import numpy as np

import pgmbench.analysis.gate as G
from pgmbench.analysis.load import load

K = ["msvc", "gcc", "clang", "clangcl"]
SETS = {
    "p2_asym": ("n-p2h-asym-{}", "asym"),
    "p4_asym": ("n-p4h-asym-{}", "asym"),
    "p4_sym": ("s-p4h-sym-{}", "sym"),
}
GROUPS = ["pf", "sc", "se", "init"]


def stat(d):
    ch = 100 * np.expm1(d)  # per-case change; the mean is geometric (as in `pgmbench gate`), the SD is across cases
    return {
        "mean": float(100 * np.expm1(d.mean())),
        "sd": float(ch.std(ddof=1)) if len(ch) > 1 else 0.0,
        "n": len(ch),
    }


out: dict[str, dict] = {}
vals: dict[tuple, Any] = {}
for key, (pat, sym) in SETS.items():
    out[key] = {}
    for k in K:
        c = G.case_values([load(pat.format(k))])
        c = c[c["sym"] == sym]
        vals[key, k] = c
        row = {g: stat(c[c["group"] == g]["d"]) for g in GROUPS}
        row["all"] = stat(c[c["group"] != "init"]["d"])
        out[key][k] = row
out["p4_vs_main_asym"] = {}  # composed per case: #2 vs main plus #4 vs #2, on the cases both measured
for k in K:
    a, b = vals["p2_asym", k], vals["p4_asym", k]
    c = b.join(a["d"].rename("d2"), how="inner")
    c["d"] = c["d"] + c["d2"]
    row = {g: stat(c[c["group"] == g]["d"]) for g in GROUPS}
    row["all"] = stat(c[c["group"] != "init"]["d"])
    out["p4_vs_main_asym"][k] = row
Path("tools/overview/data/final.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
for key, v in out.items():
    print(key)
    for k, r in v.items():
        print(" ", k, {g: f"{s['mean']:+.1f} ({s['sd']:.1f}) n={s['n']}" for g, s in r.items()})
