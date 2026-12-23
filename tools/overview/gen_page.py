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


FN = jload("final")
GN = [
    ("all", "All (excl. construction)"),
    ("pf", "Power flow"),
    ("sc", "Short circuit"),
    ("se", "State estimation"),
    ("init", "Model construction"),
]


C6 = jload("change6")
C6_CONFIRM = [
    ("all", "All symmetric"),
    ("pfi", "PF iterative current"),
    ("pfl", "PF linear current"),
    ("sc", "Short circuit"),
]
C6_BROAD = [
    ("sym_all", "Symmetric, all (excl. construction)"),
    ("pf", "Power flow"),
    ("sc", "Short circuit"),
    ("se", "State estimation"),
    ("asym_all", "Asymmetric, all (excl. construction)"),
]


def ftable(caption, keys, rows=GN, data=FN):
    """Heat-map table for the 21-23 December runs: one column group per (data key, title) in `keys`, one row per `rows`."""
    h = ['<div class="scroll"><table><caption>' + caption + "</caption><thead><tr><th></th>"]
    h += [f'<th colspan="4" class="grp">{t}</th>' for _, t in keys]
    h.append("</tr><tr><th></th>" + "".join(f"<th>{n}</th>" for _ in keys for n in KN) + "</tr></thead><tbody>")
    for g, name in rows:
        h.append(f'<tr class="tot"><th>{name}</th>' if g in ("all", "sym_all") else f"<tr><th>{name}</th>")
        for key, _ in keys:
            for j, k in enumerate(K):
                c = data[key][k][g]
                m = c["mean"]
                a = min(0.95, 0.04 * abs(m))
                bg = "var(--n0)" if abs(m) < 1 else f"rgb(var(--{'g' if m < 0 else 'r'}) / calc(var(--amp) * {a:.2f}))"
                fg = "var(--si)" if a > 0.6 and m < 0 else "inherit"
                cls = ' class="g0"' if j == 0 else ""
                tip = f"{m:+.1f}% ± {c['sd']:.1f} (SD over {c['n']} cases)"
                h.append(
                    f'<td{cls} style="background:{bg};color:{fg}" title="{tip}">{m:+.1f}% <small>(±{c["sd"]:.1f})</small></td>'
                )
        h.append("</tr>")
    h.append("</tbody></table></div>")
    return "".join(h).replace(">-", ">−")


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
    .replace(
        "@@T_FINAL_ASYM@@",
        ftable(
            "Asymmetric, broad run, 3 passes (849 cases): #2 vs main, #4 vs #2, #4 vs main",
            [("p2_asym", "#2 vs main"), ("p4_asym", "#4 vs #2"), ("p4_vs_main_asym", "#4 vs main")],
        ),
    )
    .replace(
        "@@T_FINAL_SYM@@",
        ftable("Symmetric, broad run, 1 pass (937 planned, 924 completed cases): #4 vs #2", [("p4_sym", "#4 vs #2")]),
    )
)
page = page.replace(
    "@@T_C6_CONFIRM@@",
    ftable(
        "Change 6, symmetric confirm rounds, 311 cases, 2 passes: with vs without",
        [("confirm_sym", "#4 with change 6 vs #4 without")],
        C6_CONFIRM,
        C6,
    ),
).replace(
    "@@T_C6_BROAD@@",
    ftable(
        "Change 6, broad runs (symmetric 3 passes, asymmetric 1 pass): with vs without",
        [("broad", "#4 with change 6 vs #4 without")],
        C6_BROAD,
        C6,
    ),
)
Path("docs/overview/index.html").write_text(page, encoding="utf-8")
print("ok", len(page))
