# SPDX-FileCopyrightText: Martijn Govers <martygovers@hotmail.com>
#
# SPDX-License-Identifier: MPL-2.0

"""Summary of a tools/membw/run.py result file: uv run python tools/membw/report.py [results/membw/<file>.jsonl]

Per measurement the minimum wall time over its reps, then the median over rounds.
  stream     total GB/s per k cores
  scaling    speed-up vs threading=1 and parallel efficiency (speed-up / threads)
  interfere  slowdown vs no hog, bw hog and cpu hog side by side; "bw only" = bw minus cpu: the part a
             bandwidth limit explains (the cpu hog takes the same clock drop without the DRAM traffic)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]


def main() -> None:
    files = sorted((ROOT / "results" / "membw").glob("*.jsonl"))
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else files[-1]
    rows = [json.loads(line) for line in path.open()]
    df = pd.DataFrame(rows)
    meta = df[df.kind == "meta"].iloc[0]
    print(f"{path.name}: P-cores {meta.pcores}, E-cores {meta.ecores}, bench {meta.bench}\n")
    pd.set_option("display.width", 200)

    s = df[df.kind == "stream"]
    if len(s):
        t = s.groupby("k")["total"].median()
        print("## stream: total GB/s\n" + t.round(1).to_frame().T.to_string(index=False) + "\n")

    for kind in ("scaling", "interfere"):
        d = df[df.kind == kind].copy()
        if not len(d):
            continue
        d["best"] = d["wall"].apply(min)
        d["cpu_frac"] = d.apply(lambda r: sum(r.cpu) / sum(r.wall), axis=1)
        if kind == "scaling":
            m = d.groupby(["variant", "case", "threads"])["best"].median().unstack()
            sp = m.rdiv(m[1], axis=0)
            eff = sp / sp.columns.to_numpy()
            print("## scaling: speed-up vs 1 thread\n" + sp.round(2).to_string() + "\n")
            print("## scaling: parallel efficiency (1.00 = linear)\n" + eff.round(2).to_string() + "\n")
        else:
            m = d.groupby(["variant", "case", "hog", "k"])["best"].median()
            none = m.xs("none", level="hog").droplevel("k")
            tab = {}
            for hog in ("bw", "cpu"):
                x = m.xs(hog, level="hog").unstack("k")
                tab[hog] = (x.div(none, axis=0) - 1) * 100
            both = pd.concat(tab, axis=1)
            print(
                "## interfere: slowdown % vs no hog, by hog type and number of hog cores\n"
                + both.round(1).to_string()
                + "\n"
            )
            diff = tab["bw"] - tab["cpu"]
            print("## interfere: bw only (bw minus cpu hog), % points\n" + diff.round(1).to_string() + "\n")


if __name__ == "__main__":
    main()
