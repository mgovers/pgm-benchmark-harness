# SPDX-FileCopyrightText: Martijn Govers <martygovers@hotmail.com>
#
# SPDX-License-Identifier: MPL-2.0

"""Combined overview of several campaigns (e.g. one per compiler): progress, the at-a-glance changes side by side,
and links to each campaign's own reports. `pgmbench report <campaign>` refreshes the overviews that include it. Written to results/_overview/<name>.html, so the links
(../<campaign>/report.html) work from the file system and from the server (/report/_overview/<name>.html)."""

from __future__ import annotations

import dataclasses
import datetime as dt
import html
import json
from pathlib import Path

import numpy as np
import pandas as pd

from pgmbench import paths, repro
from pgmbench.analysis import stats
from pgmbench.analysis.load import load
from pgmbench.analysis.report import (
    METRIC_TEXT,
    _write_html,
    change_marker,
    fmt_change,
    glance_order,
    glance_rows,
    report_stem,
)

OVERVIEW_DIR = "_overview"


def _compiler(camp) -> str:
    b = camp.meta.get("builds", {})
    cand: dict = b.get("branch") or next(iter(b.values()), {})
    tc = cand.get("toolchain", "?")
    return {"msvc": "MSVC", "wsl-gcc": "GCC (WSL)", "wsl-clang": "clang (WSL)", "clang-cl": "clang-cl"}.get(tc, tc)


def _progress(camp) -> dict:
    plan = camp.meta.get("plan", {}).get("plan", {})
    passes = int(plan.get("passes", 0) or 0)
    n = len(camp.cases)
    t = camp.trials
    done = t[t["status"].isin(["complete", "error"])] if len(t) else t
    per_pass = done.groupby("pass_idx")["case_id"].nunique() if len(done) else pd.Series(dtype=int)
    base = [int(per_pass.get(p, 0)) for p in range(passes)] if passes else list(per_pass.astype(int))
    n_pruned = len(camp.pruned)
    full = sum(1 for k in base if k >= n - n_pruned) if n else 0
    extra = int((done["pass_idx"] >= passes).sum()) if passes and len(done) else 0
    last = camp.sessions.sort_values("session_id").iloc[-1] if len(camp.sessions) else None
    state = (
        "running"
        if last is not None and pd.isna(last["ended_at"])
        else (str(last["end_reason"]) if last is not None else "not started")
    )
    return {
        "cases": n,
        "pruned": n_pruned,
        "passes": passes,
        "per_pass": base,
        "full_passes": full,
        "adaptive_trials": extra,
        "state": state,
        "aa": (camp.meta.get("aa_check") or {}).get("status", ""),
    }


def _campaign_block(name: str, s: stats.Settings) -> dict:
    if not (paths.RESULTS / name / "results.sqlite").exists():
        return {
            "name": name,
            "compiler": "",  # unknown until the campaign has started (its builds are recorded then)
            "cases": 0,
            "pruned": 0,
            "passes": 0,
            "per_pass": [],
            "full_passes": 0,
            "adaptive_trials": 0,
            "state": "not started",
            "aa": "",
            "glance": None,
            "basis": "no data yet",
            "prelim": True,
        }
    camp = load(name)
    machine = {lab: v for lab, v, _ in repro.describe_machine(camp.meta, camp.sessions)}
    info = {
        "name": name,
        "compiler": _compiler(camp),
        **_progress(camp),
        "repro": repro.overview_line(camp.meta),
        "machine": " · ".join(str(machine.get(k) or "?") for k in ("CPU", "cores / threads", "RAM", "OS")),
    }
    has_control = "control" in camp.meta.get("builds", {})
    for prelim in (False, True):  # final where any case has enough trials, else preliminary
        sv = dataclasses.replace(s, preliminary=prelim)
        ct = stats.case_table(camp, sv)[0]
        aa = stats.case_table(camp, dataclasses.replace(sv, pair=("control", "main")))[0] if has_control else None
        g = glance_rows(ct, aa)
        if g is not None:
            info.update(
                glance=g,
                basis="preliminary (1+ trials)" if prelim else f"final (≥ {stats.MIN_TRIALS} trials)",
                prelim=prelim,
            )
            break
    else:
        info.update(glance=None, basis="no data yet", prelim=True)
    return info


def _links(name: str, folder: Path, metric: str) -> str:
    out = []
    for prelim, label in ((False, "final"), (True, "preliminary")):
        stem = report_stem(metric, prelim)
        if (folder / name / f"{stem}.html").exists():
            n = html.escape(name)  # campaign names come from the command line
            out.append(
                f'{label}: <a href="../{n}/{stem}.html">summary</a> · <a href="../{n}/{stem}-details.html">details</a>'
            )
        else:
            out.append(f"<span style='color:var(--muted)'>{label}: not generated</span>")
    return "<br>".join(out)


def build_overview(campaigns: list[str], s: stats.Settings, name: str = "overview") -> Path:
    folder = paths.RESULTS
    out_dir = folder / OVERVIEW_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"{name}{'' if s.metric == 'wall' else '-' + s.metric}.html"
    blocks = [_campaign_block(c, s) for c in campaigns]
    gen = dt.datetime.now().isoformat(timespec="seconds")
    m = 100 * s.margin

    parts = [
        (
            f"<h1>pgmbench overview: {html.escape(name)}</h1><p class=small>generated {gen} &middot; "
            f"{len(campaigns)} campaigns &middot; metric: <b>{METRIC_TEXT[s.metric]}</b> &middot; "
            f"margin ±{m:g}%"
            # works when served by `pgmbench serve` (also from other devices); a no-op as a local file
            f' &middot; <form method="post" action="/overview/{html.escape(name)}/refresh?metric={s.metric}'
            '&redirect=true" style="display:inline"><button>refresh</button></form> (takes ~10 s, then reload)</p>'
        )
    ]

    # progress
    rows = []
    for b in blocks:
        pp = " / ".join(f"{k}" for k in b["per_pass"]) or "–"
        started = b["cases"] > 0
        label = (
            f"<b>{html.escape(b['compiler'])}</b><br><span class=small>{html.escape(b['name'])}</span>"
            if b["compiler"]
            else f"<b>{html.escape(b['name'])}</b>"
        )
        passes = f"{b['full_passes']} of {b['passes']}" if started else "–"
        per_pass = f"{pp} <span style='color:var(--muted)'>of {b['cases'] - b['pruned']}</span>" if started else "–"
        rows.append(
            f"<tr><td style='text-align:left'>{label}</td>"
            f"<td>{passes}</td>"
            f"<td class=small>{per_pass}</td>"
            f"<td>{b['adaptive_trials'] or ''}</td>"
            f"<td class=small style='text-align:left'>{html.escape(b['state'])}</td>"
            f"<td class=small>{html.escape(b['aa'] or '')}</td>"
            f"<td class=small style='text-align:left'>{html.escape(b['basis'])}</td>"
            f"<td class=small style='text-align:left'>{_links(b['name'], folder, s.metric)}</td></tr>"
        )
    parts.append(
        "<h2>Campaigns</h2><table class=tbl><thead><tr><th>compiler</th><th>base passes<br>complete</th>"
        "<th>cases done per pass</th><th>adaptive<br>trials</th><th>last session</th><th>A/A check</th>"
        "<th>basis of the<br>numbers below</th><th>reports</th></tr></thead><tbody>"
        + "".join(rows)
        + "</tbody></table>"
    )
    repro_lines = [
        f"<b>{html.escape(b['compiler'])}</b> ({html.escape(b['name'])}): {html.escape(b['repro'])}"
        + f"<br><span style='color:var(--muted)'>machine: {html.escape(b['machine'])}</span>"
        for b in blocks
        if b.get("repro")
    ]
    if repro_lines:
        parts.append(
            "<p class=small><b>Reproducibility</b> (PGM commits, compiler, Python / numpy, harness commit; "
            "? = not recorded, ≈ = inferred; full record on each campaign's report):<br>"
            + "<br>".join(repro_lines)
            + "</p>"
        )

    # changes side by side
    with_data = [b for b in blocks if b["glance"] is not None]
    if with_data:
        groups = glance_order({k for b in with_data for k in b["glance"].index})
        labels = [b["compiler"] for b in with_data]
        head = "".join(
            f"<th>{html.escape(b['compiler'])}<br><span class=small>"
            # the same compiler twice (e.g. two generations of the branch): also name the campaign
            + (f"{html.escape(b['name'])}<br>" if labels.count(b["compiler"]) > 1 else "")
            + f"{int(b['glance']['cases'].sum())} cases{', prelim.' if b['prelim'] else ''}</span></th>"
            for b in with_data
        )
        body = []
        for k in groups:
            cells = []
            for b in with_data:
                g = b["glance"]
                if k not in g.index:
                    cells.append("<td></td>")
                    continue
                r = g.loc[k]
                _sign, color = change_marker(r["gm"], m)
                aa = (
                    f"<br><span class=small style='color:var(--muted)'>A/A {r['aa_gm']:+.1f}% (±{r['aa_sd']:.1f})</span>"
                    if np.isfinite(r["aa_gm"])
                    else ""
                )
                ver = (
                    f"<br><span class=small>{int(r['faster'])}↓ {int(r['slower'])}↑ of {int(r['tested'])} sig.</span>"
                    if r["tested"]
                    else ""
                )
                cells.append(
                    f"<td title='{int(r['cases'])} cases'><b style='color:{color}'>"
                    f"{fmt_change(r['gm'], r['sd'])}</b>{aa}{ver}</td>"
                )
            body.append(f"<tr><td style='text-align:left'>{html.escape(k)}</td>{''.join(cells)}</tr>")
        parts.append(
            "<h2>Change branch vs main, per compiler</h2><table class=tbl><thead><tr><th>group</th>"
            + head
            + "</tr></thead><tbody>"
            + "".join(body)
            + "</tbody></table>"
            "<p class=small>Geometric mean over cases of branch/main (&lt; 0 = branch faster; green / red "
            f"beyond the ±{m:g}% margin), (±) = standard deviation of the per-case change across the "
            "cases of the row. Grey: the internal A/A control (baseline vs itself, own process), which "
            "should stay near 0. ↓ / ↑: cases significantly faster / slower (BH-adjusted), once cases "
            f"have {stats.MIN_TRIALS} trials. Columns marked prelim. are mostly single trials: descriptive "
            "only. Compilers are separate campaigns with their own baseline build: compare the "
            "changes, not absolute times.</p>"
        )
    else:
        parts.append("<p><i>No campaign has data yet.</i></p>")
    _write_html(out, f"pgmbench overview {html.escape(name)}", parts)
    # remember the definition, so `pgmbench report <campaign>` refreshes every overview that includes it
    (out_dir / f"{name}.json").write_text(json.dumps({"campaigns": campaigns}), encoding="utf-8")
    return out


def refresh_overviews(campaign: str, s: stats.Settings) -> list[Path]:
    """Rebuild the overviews (same metric) that include `campaign`."""
    out = []
    for f in sorted((paths.RESULTS / OVERVIEW_DIR).glob("*.json")):
        camps = json.loads(f.read_text(encoding="utf-8")).get("campaigns", [])
        if campaign in camps:
            out.append(build_overview(camps, dataclasses.replace(s, preliminary=False), f.stem))
    return out
