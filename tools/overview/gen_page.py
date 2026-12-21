# SPDX-FileCopyrightText: Martijn Govers <martygovers@hotmail.com>
#
# SPDX-License-Identifier: MPL-2.0

"""Regenerate docs/overview/index.html from page.tpl.html + data/*.json. Run from the repo root.

The data JSONs are the composed benchmark numbers (compose/se/htables/vs2tables); the thread-scaling section is static
HTML inside the template."""

import json
from pathlib import Path


def jload(name):
    return json.loads(Path(P + name + ".json").read_text(encoding="utf-8"))


P = "tools/overview/data/"
J = jload("compose")
SE = jload("se")
T = jload("htables")
K = ["msvc", "gcc", "clang", "clangcl"]
KN = ["MSVC", "GCC", "clang", "clang-cl"]
L = [("pr2", "main + #2"), ("pr3", "main + #2 + #3"), ("noeig", "main + #2 + no-Eigen")]


def bars(row, plan="pmaddr"):
    out = []
    for k, kn in zip(K, KN):
        out.append(f'<div class="bk"><h4>{kn}</h4>')
        for l, n in L:
            c = J[plan][row].get(l, {}).get(k)
            if c is None:
                out.append(
                    f'<div class="br"><span class="bl">{n.replace("main + ", "")}</span><span class="tr"></span><b class="na">not run</b></div>'
                )
                continue
            m = c["mean"]
            w = min(abs(m), 32) / 32 * 50
            side = "neg" if m < 0 else "pos"
            e = SE.get(row, {}).get(l, {}).get(k)
            x = lambda v: max(0.0, min(100.0, 50 + v / 32 * 50))
            wh = (
                f'<i class="wh" style="left:{x(m - 2 * e["se"]):.1f}%;width:{x(m + 2 * e["se"]) - x(m - 2 * e["se"]):.1f}%"></i>'
                if e
                else ""
            )
            tip = f' title="±{e["se"]:.1f} SE, {e["n"]} cases; whisker ±2 SE"' if e else ""
            out.append(
                f'<div class="br"{tip}><span class="bl">{n.replace("main + ", "")}</span><span class="tr"><span class="{side} {l}" style="width:{w:.1f}%"></span>{wh}</span><b class="{side}t">{m:+.1f}%</b></div>'
            )
        out.append("</div>")
    return "".join(out).replace(">-", ">−")


page = Path("tools/overview/page.tpl.html").read_text(encoding="utf-8")
page = (
    page.replace("@@BARS_ALL@@", bars("asym|all|all"))
    .replace("@@BARS_NRSE@@", bars("asym|se|newton_raphson"))
    .replace("@@BARS_SYM@@", bars("sym|all|all", "pmadd-symr"))
)
page = (
    page.replace("@@T_VS2@@", jload("vs2tables")["h"])
    .replace("@@T_ASYM@@", T["asym"])
    .replace("@@T_SYM@@", T["sym"])
    .replace("@@T_SYMR@@", T["symr"])
)
Path("docs/overview/index.html").write_text(page, encoding="utf-8")
print("ok", len(page))
