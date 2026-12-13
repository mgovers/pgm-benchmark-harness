# SPDX-FileCopyrightText: Martijn Govers <martygovers@hotmail.com>
#
# SPDX-License-Identifier: MPL-2.0

"""Self-contained HTML report (plotly) + CSV exports for one campaign."""

from __future__ import annotations

import datetime as dt
import html
import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio
from plotly.subplots import make_subplots

from pgmbench import paths, repro
from pgmbench.analysis import scaling, stats
from pgmbench.analysis.load import Campaign, batch_order, load, topology_key
from pgmbench.theme import THEME_BODY, THEME_CSS, THEME_HEAD

PCT = lambda r: 100 * (r - 1)
METRIC_SHORT = {"wall": "wall-clock", "cycles": "CPU cycles", "core": "C++ core time"}
METRIC_TEXT = {
    "wall": "wall-clock time of the Python API call (no logger registered)",
    "cycles": "process CPU time in TSC reference cycles (excludes time descheduled)",
    "core": "C++ core time from PGM's benchmark logger (excludes the Python wrapper)",
}


def _fig_html(fig: go.Figure | dict, first: list[bool]) -> str:
    """Large figures are built as plain dicts and written without plotly's per-object validation, which
    otherwise dominates report generation time (thousands of traces / points)."""
    inc = first[0]
    first[0] = False
    return pio.to_html(
        fig,
        full_html=False,
        include_plotlyjs=inc,
        validate=not isinstance(fig, dict),
        config={"displaylogo": False, "responsive": True},
    )


def _list(x) -> list:
    return [None if (isinstance(v, float) and not np.isfinite(v)) else v for v in np.asarray(x).tolist()]


def _table(df: pd.DataFrame | None, floatfmt: str = "{:.4g}", max_rows: int = 400) -> str:
    if df is None or df.empty:
        return "<p><i>no data yet</i></p>"
    d = df.head(max_rows).copy()
    for c in d.columns:
        if pd.api.types.is_float_dtype(d[c]):
            d[c] = d[c].map(lambda x: "" if pd.isna(x) else floatfmt.format(x))
    more = f"<p><i>{len(df) - max_rows} more rows in the CSV export</i></p>" if len(df) > max_rows else ""
    return d.to_html(index=False, escape=True, classes="tbl", border=0) + more


def _row_label(df: pd.DataFrame) -> pd.Series:
    sym = np.where(df["symmetric"], "sym", "asym")
    extra = np.where(df["load_scale"] == 1.0, "", " ls=" + df["load_scale"].map("{:g}".format))
    extra = extra + np.where(df["threading"] == -1, "", " thr=" + df["threading"].astype(str))
    return df["calc"] + "." + df["method"] + " " + sym + " " + df["topology"] + extra


# ------------------------------------------------------------------ figures
def fig_coverage(camp: Campaign) -> go.Figure:
    pc = camp.cases.copy()
    pc["config"] = _row_label(pc)
    pc["col"] = pc["n_nodes"].astype(str) + " / " + pc["batch"]  # n_nodes / batch (short: one column each)
    t = camp.trials
    done = t[t["status"] == "complete"].groupby("case_id").size() if len(t) else pd.Series(dtype=int)
    err = t[t["status"] == "error"].groupby("case_id").size() if len(t) else pd.Series(dtype=int)
    pruned = camp.pruned.set_index("case_id")["reason"] if len(camp.pruned) else pd.Series(dtype=str)
    comp = camp.comparable.set_index("case_id")["comparability"] if len(camp.comparable) else pd.Series(dtype=str)
    pc["trials"] = pc["case_id"].map(done).fillna(0).astype(int)
    pc["errors"] = pc["case_id"].map(err).fillna(0).astype(int)
    pc["pruned"] = pc["case_id"].map(pruned)
    pc["comp"] = pc["case_id"].map(comp)

    def mark(r):
        if isinstance(r["pruned"], str) and not r["pruned"].startswith("too_slow:"):
            return "skip"
        s = str(r["trials"]) if r["trials"] else ""
        if r["comp"] in ("iter_mismatch", "result_mismatch", "iter_unknown"):
            s += "M"
        if r["errors"] or r["comp"] == "error":
            s += "E"
        if isinstance(r["pruned"], str):
            s += "*"
        return s

    pc["mark"] = pc.apply(mark, axis=1)
    pc["z"] = np.where(pc["mark"] == "skip", -1, pc["trials"])
    cols = [f"{n} / {b}" for n in sorted(pc["n_nodes"].unique()) for b in batch_order(pc["batch"])]
    cols = [c for c in cols if c in set(pc["col"])]
    rows = sorted(pc["config"].unique())
    z = pc.pivot_table(index="config", columns="col", values="z", aggfunc="max").reindex(index=rows, columns=cols)
    text = pc.pivot_table(index="config", columns="col", values="mark", aggfunc="first").reindex(
        index=rows, columns=cols
    )
    zmax = max(3, int(np.nanmax(z.to_numpy())) if np.isfinite(np.nanmax(z.to_numpy())) else 3)
    lo = 0.5 / (zmax + 1)
    fig = go.Figure(
        go.Heatmap(
            z=z.to_numpy(),
            x=cols,
            y=rows,
            text=text.fillna("").to_numpy(),
            texttemplate="%{text}",
            textfont={"size": 8},
            zmin=-1,
            zmax=zmax,
            xgap=1,
            ygap=1,
            colorscale=[[0, "#f5b7b1"], [lo, "#f5b7b1"], [lo, "#fdfefe"], [3 * lo, "#d6eaf8"], [1, "#1b4f72"]],
            colorbar={"title": {"text": "trials", "side": "right"}},
            hovertemplate="%{y}<br>%{x}<br>trials: %{z}<br>%{text}<extra></extra>",
        )
    )
    fig.update_layout(
        title="Search-space coverage: completed trials per case<br><sup>blank = not in the campaign "
        "(over cost budget) · red = skipped (crashed / dominated by a too-slow case) ·"
        " * = slow boundary case · M = iteration/result mismatch · E = error"
        f" · verdicts need ≥ {stats.MIN_TRIALS} trials</sup>",
        height=max(400, 15 * len(rows) + 240),
        xaxis={"tickangle": -90, "tickfont": {"size": 9}, "title": {"text": "n_nodes / batch"}},
        yaxis={"tickfont": {"size": 9}, "autorange": "reversed"},
        margin={"l": 300},
    )
    return fig


def fig_pass_progress(camp: Campaign) -> go.Figure:
    skipped = int((~camp.pruned["reason"].str.startswith("too_slow:")).sum()) if len(camp.pruned) else 0
    eligible = max(len(camp.cases) - skipped, 1)
    per_pass = camp.trials.groupby("pass_idx").size()
    fig = go.Figure(
        go.Bar(
            x=[f"pass {p + 1}" for p in per_pass.index],
            y=100 * per_pass / eligible,
            text=[f"{v}/{eligible}" for v in per_pass.to_numpy()],
            textposition="auto",
        )
    )
    fig.update_layout(
        title="Progress per pass (% of non-skipped cases)", yaxis={"range": [0, 100], "title": "%"}, height=280
    )
    return fig


def fig_verdicts(ct: pd.DataFrame) -> go.Figure:
    c = ct.copy()
    c["group"] = np.where(c["symmetric"], "sym", "asym") + " " + np.where(c["batch"] == "init", "init", c["calc"])
    not_comp = c["comparability"] != "comparable"
    c.loc[not_comp, "verdict"] = c.loc[not_comp, "comparability"].map(
        {
            "iter_mismatch": "mismatch (separate)",
            "result_mismatch": "mismatch (separate)",
            "error": "error",
            "unvalidated": "unvalidated",
            "iter_unknown": "iterations unknown",
        }
    )
    order = stats.VERDICT_ORDER + [
        "insufficient trials",
        "mismatch (separate)",
        "iterations unknown",
        "error",
        "unvalidated",
    ]
    colors = stats.VERDICT_COLOR | {
        "mismatch (separate)": "#8e44ad",
        "unvalidated": "#eeeeee",
        "iterations unknown": "#5d6d7e",
    }
    cnt = c.groupby(["group", "verdict"]).size().unstack(fill_value=0)
    fig = go.Figure()
    for v in order:
        if v in cnt:
            fig.add_bar(name=v, x=cnt.index, y=cnt[v], marker_color=colors.get(v))
    fig.update_layout(
        barmode="stack",
        title="Case verdicts (BH-adjusted, FDR 5%) per symmetry and calculation type",
        height=380,
        yaxis_title="cases",
    )
    return fig


def fig_box(ct: pd.DataFrame, dim: str, margin: float, min_trials: int = stats.MIN_TRIALS) -> go.Figure:
    """Box (distribution over cases) + every case as a point (hover = case details). Trial-level comparable
    calculation cases only."""
    c = stats.usable(ct)
    c = c[c["batch"] != "init"].copy()
    c["pct"] = PCT(c["ratio"])
    c["x"] = (c["calc"] + "." + c["method"]) if dim == "method" else c[dim].astype(str)
    if dim == "batch":
        order = batch_order(c["x"])
    elif dim in ("n_nodes", "load_scale"):
        order = sorted(c["x"].unique(), key=float)
    elif dim == "topology":
        order = sorted(c["x"].unique(), key=topology_key)
    else:
        order = sorted(c["x"].unique())
    fig = go.Figure()
    for sym, name, color in ((False, "asym", "#c0392b"), (True, "sym", "#2471a3")):
        g = c[c["symmetric"] == sym]
        if g.empty:
            continue
        fig.add_box(
            x=g["x"],
            y=g["pct"],
            name=name,
            marker_color=color,
            boxpoints="all",
            jitter=0.4,
            pointpos=0,
            marker={"size": 4, "opacity": 0.6},
            line={"width": 1},
            customdata=np.stack(
                [g["label"], g["verdict"], g["trials"], PCT(g["ci90_lo"]).round(2), PCT(g["ci90_hi"]).round(2)], axis=-1
            ),
            hovertemplate="%{customdata[0]}<br>%{y:.2f}% [90% CI %{customdata[3]}, %{customdata[4]}]"
            "<br>%{customdata[1]}, trials=%{customdata[2]}<extra></extra>",
        )
    for y in (-100 * margin, 0, 100 * margin):
        fig.add_hline(y=y, line={"dash": "dot" if y else "solid", "color": "#555", "width": 1})
    fig.update_layout(
        boxmode="group",
        title=f"Runtime change branch vs main by {dim}<br><sup>points = cases with ≥ "
        f"{min_trials} trial{'s' if min_trials != 1 else ''}; dotted = ±{100 * margin:g}% margin; < 0 = branch faster</sup>",
        yaxis_title="% change (geometric mean over trials)",
        height=440,
        xaxis={"categoryorder": "array", "categoryarray": order, "type": "category"},
    )
    return fig


def robust_range(pct, lo, hi, margin: float, q: float = 0.02, pad: float = 0.08) -> tuple[list[float] | None, int]:
    """Axis range (in %) for a change plot with CI bars, and how many bars it cuts off.

    Every point stays visible; the CI bars only widen the range up to their 2% / 98% quantiles. Without this a
    handful of very short, noisy cases (CI of +100% or, with 2 trials, +500%) set the scale and squash the rest
    of the plot into a thin band. Bars beyond the range are cut off at the edge (plotly clips them)."""
    pct, lo, hi = (pd.Series(v, dtype=float).dropna() for v in (pct, lo, hi))
    if pct.empty:
        return None, 0
    # no interpolation: with few cases an interpolated 98% quantile lands (almost) on the extreme bar itself
    a = min(pct.min(), lo.quantile(q, interpolation="higher") if len(lo) else pct.min(), -100 * margin)
    b = max(pct.max(), hi.quantile(1 - q, interpolation="lower") if len(hi) else pct.max(), 100 * margin)
    p = max(pad * (b - a), 1.0)  # never an empty range (all values equal and margin 0)
    rng = [float(a - p), float(b + p)]
    return rng, int((lo < rng[0]).sum() + (hi > rng[1]).sum())


def _cut_note(n: int) -> str:
    return f"; {n} CI bar{'s' if n != 1 else ''} cut off at the axis (very noisy cases, see hover)" if n else ""


def fig_ratio_vs_work(ct: pd.DataFrame, margin: float) -> go.Figure:
    c = stats.usable(ct)
    c = c[c["batch"] != "init"].copy()
    c["work"] = c["n_nodes"] * c["scenarios"].clip(lower=1)
    c["pct"] = PCT(c["ratio"])
    fig = make_subplots(rows=1, cols=3, shared_yaxes=True, subplot_titles=["pf", "se", "sc"])
    for i, calc in enumerate(["pf", "se", "sc"], start=1):
        for sym, name, color in ((False, "asym", "#c0392b"), (True, "sym", "#2471a3")):
            g = c[(c["calc"] == calc) & (c["symmetric"] == sym)]
            if g.empty:
                continue
            fig.add_scatter(
                x=g["work"],
                y=g["pct"],
                mode="markers",
                name=name,
                legendgroup=name,
                showlegend=i == 1,
                marker={
                    "color": color,
                    "size": 6,
                    "opacity": 0.7,
                    "symbol": g["topology"].map(
                        {"radial": "circle", "lightly meshed": "diamond", "heavily meshed": "square"}
                    ),
                },
                error_y={
                    "type": "data",
                    "symmetric": False,
                    "array": PCT(g["ci90_hi"]) - g["pct"],
                    "arrayminus": g["pct"] - PCT(g["ci90_lo"]),
                    "thickness": 0.6,
                    "width": 0,
                },
                customdata=np.stack([g["label"], PCT(g["ci90_lo"]).round(1), PCT(g["ci90_hi"]).round(1)], axis=-1),
                hovertemplate="%{customdata[0]}<br>%{y:.2f}% [90% CI %{customdata[1]}, %{customdata[2]}]<extra></extra>",
                row=1,
                col=i,
            )
        for y in (-100 * margin, 100 * margin):
            fig.add_hline(y=y, line={"dash": "dot", "color": "#555", "width": 1}, row=1, col=i)
    rng, cut = robust_range(c["pct"], PCT(c["ci90_lo"]), PCT(c["ci90_hi"]), margin)
    fig.update_xaxes(type="log", title="work = n_nodes x max(scenarios, 1)")
    fig.update_yaxes(title="% change", col=1)
    fig.update_yaxes(range=rng)
    fig.update_layout(
        title="Does the difference grow with problem size?<br><sup>circle radial, diamond lightly meshed, "
        f"square heavily meshed; bars = 90% CI{_cut_note(cut)}; see the trend table for the test</sup>",
        height=470,
    )
    return fig


def fig_forest(ct: pd.DataFrame, sym: bool, margin: float, min_trials: int = stats.MIN_TRIALS) -> go.Figure:
    c = stats.usable(ct)
    c = c[c["symmetric"] == sym].sort_values("ratio").copy()
    c["pct"] = PCT(c["ratio"])
    lo, hi = PCT(c["ci90_lo"]).fillna(c["pct"]), PCT(c["ci90_hi"]).fillna(c["pct"])
    fig = go.Figure(
        go.Scatter(
            x=c["pct"],
            y=c["label"],
            mode="markers",
            marker={"color": c["verdict"].map(stats.VERDICT_COLOR), "size": 5},
            error_x={
                "type": "data",
                "symmetric": False,
                "array": hi - c["pct"],
                "arrayminus": c["pct"] - lo,
                "thickness": 1,
                "width": 0,
            },
            customdata=np.stack([c["verdict"], c["trials"], lo.round(1), hi.round(1)], axis=-1) if len(c) else None,
            hovertemplate="%{y}<br>%{x:.2f}% [90% CI %{customdata[2]}, %{customdata[3]}]"
            "<br>%{customdata[0]} (trials=%{customdata[1]})<extra></extra>",
        )
    )
    for x in (-100 * margin, 0, 100 * margin):
        fig.add_vline(x=x, line={"dash": "dot" if x else "solid", "color": "#555", "width": 1})
    rng, cut = robust_range(c["pct"], lo, hi, margin)
    fig.update_layout(
        title=f"Forest plot, {'symmetric' if sym else 'asymmetric'} cases (≥ {min_trials} trial{'s' if min_trials != 1 else ''}):"
        f" % change with 90% CI, colour = verdict{f'<br><sup>{_cut_note(cut)[2:]}</sup>' if cut else ''}",
        height=max(300, 11 * len(c) + 140),
        yaxis={"tickfont": {"size": 8}},
        xaxis={"title": {"text": "% change (branch vs main)"}, "range": rng},
        margin={"l": 340},
    )
    return fig


def fig_scaling(pts: pd.DataFrame, coef: pd.DataFrame, unit: str) -> dict:
    """Median per measured (n, s) point vs scenarios, both variants, with the indicative fitted model. One
    configuration visible at a time (dropdown). Built as a plain dict: ~1500 traces."""
    data: list[dict] = []
    configs = list(coef["config"])
    vis_map = {}
    for config in configs:
        g = pts[pts["config"] == config]
        row = coef[coef["config"] == config].iloc[0]
        start = len(data)
        for (n, v), gv in g.groupby(["n_nodes", "variant"]):
            color = {"main": "#2471a3", "branch": "#c0392b"}[v]
            gv = gv.sort_values("scenarios")
            data.append(
                {
                    "type": "scatter",
                    "x": _list(gv["scenarios"]),
                    "y": _list(gv["value"]),
                    "mode": "markers",
                    "name": f"{v} n={n}",
                    "visible": False,
                    "legendgroup": f"{v}{n}",
                    "marker": {"color": color, "size": 7, "symbol": "circle" if v == "main" else "x"},
                }
            )
            s = np.logspace(0, np.log10(max(gv["scenarios"].max(), 1)), 20)
            data.append(
                {
                    "type": "scatter",
                    "x": _list(s),
                    "y": _list(scaling.curve(row, v, n, s)),
                    "mode": "lines",
                    "visible": False,
                    "showlegend": False,
                    "legendgroup": f"{v}{n}",
                    "hoverinfo": "skip",
                    "line": {"color": color, "dash": "solid" if v == "main" else "dash", "width": 1},
                }
            )
        vis_map[config] = (start, len(data))
    k = len(data)
    buttons = [
        {
            "label": c,
            "method": "update",
            "args": [{"visible": [a <= i < b for i in range(k)]}, {"title.text": f"Scaling: {c}"}],
        }
        for c, (a, b) in vis_map.items()
    ]
    if vis_map:
        a, b = next(iter(vis_map.values()))
        for i in range(a, b):
            data[i]["visible"] = True
    layout = {
        "updatemenus": [{"buttons": buttons, "x": 0, "y": 1.02, "xanchor": "left", "yanchor": "bottom"}]
        if buttons
        else [],
        "margin": {"t": 130},
        "height": 580,
        "title": {"text": f"Scaling: {configs[0] if configs else '(not enough batch data yet)'}"},
        "xaxis": {"type": "log", "title": {"text": "scenarios"}, "dtick": "D2"},
        "yaxis": {"type": "log", "title": {"text": unit}, "dtick": "D2"},
    }
    return {"data": data, "layout": layout}


def fig_noise(tr: pd.DataFrame, reps: pd.DataFrame, ct: pd.DataFrame, s: stats.Settings) -> dict:
    """Per-trial change and per-rep scheduled fraction over time (WebGL scatter, plain dict: many points)."""
    sym = ct.set_index("case_id")["symmetric"] if len(ct) else pd.Series(dtype=bool)
    t = tr.copy()
    t["sym"] = t["case_id"].map(sym).map({True: "sym", False: "asym"})
    iso = lambda x: [v.isoformat() for v in pd.to_datetime(x)]
    data = []
    for name, color in (("asym", "#c0392b"), ("sym", "#2471a3")):
        g = t[t["sym"] == name]
        data.append(
            {
                "type": "scattergl",
                "x": iso(g["started"]),
                "y": _list(100 * (np.exp(g["log_ratio"]) - 1)),
                "mode": "markers",
                "name": name,
                "text": _list(g["case_id"]),
                "xaxis": "x",
                "yaxis": "y",
                "marker": {"size": 3, "color": color, "opacity": 0.5},
            }
        )
    r = reps.dropna(subset=["sched_frac"]) if "sched_frac" in reps else reps.iloc[0:0]
    if len(r) > 20000:
        r = r.sample(20000, random_state=0)
    data.append(
        {
            "type": "scattergl",
            "x": iso(r["started"]),
            "y": _list(r["sched_frac"]),
            "mode": "markers",
            "name": "scheduled fraction",
            "xaxis": "x2",
            "yaxis": "y2",
            "marker": {"size": 3, "opacity": 0.6, "color": _list(np.where(r["noisy"], "#e74c3c", "#7f8c8d"))},
        }
    )
    layout = {
        "height": 620,
        "title": {
            "text": "Noise diagnostics<br><sup>top: change per trial (branch vs main) over time · bottom: "
            f"scheduled fraction per rep (reps ≥ {s.noise_min_rep_s * 1e3:g} ms; red = dropped as "
            "noisy)</sup>"
        },
        "margin": {"t": 90},
        "xaxis": {"anchor": "y", "matches": "x2", "showticklabels": False, "type": "date"},
        "yaxis": {"title": {"text": "% change"}, "range": [-30, 30], "domain": [0.55, 1.0]},
        "xaxis2": {"anchor": "y2", "type": "date", "title": {"text": "time"}, "ticklabelstandoff": 6},
        "yaxis2": {"title": {"text": "sched. fraction"}, "domain": [0.0, 0.45], "anchor": "x2"},
        "legend": {"orientation": "h", "y": -0.15, "x": 0.5, "xanchor": "center", "yanchor": "top"},
    }
    return {"data": data, "layout": layout}


def aa_summary(ct: pd.DataFrame, s: stats.Settings) -> pd.DataFrame:
    """A/A control: every significant verdict is a false discovery. Also reports the resolution: the 90% CI
    half-width per case, i.e. roughly the smallest effect the same design can resolve."""
    u = stats.usable(ct)
    if u.empty:
        return pd.DataFrame()
    u = u.assign(
        group=np.where(u["symmetric"], "sym", "asym") + " " + np.where(u["batch"] == "init", "init", u["calc"]),
        half=100 * (np.log(u["ci90_hi"]) - np.log(u["ci90_lo"])) / 2,
    )
    sig = u["verdict"].isin(["regression", "possible regression", "improvement", "possible improvement"])
    rows = []
    for g, d in [("all", u)] + list(u.groupby("group")):
        m = sig.loc[d.index]
        rows.append(
            {
                "group": g,
                "cases": len(d),
                "false_discoveries": int(m.sum()),
                "false_disc_pct": 100 * m.mean(),
                "equivalent_pct": 100 * (d["verdict"] == "equivalent").mean(),
                "abs_pct_median": float(np.median(np.abs(PCT(d["ratio"])))),
                "ci90_halfwidth_pct_median": float(d["half"].median()),
                "ci90_halfwidth_pct_p90": float(d["half"].quantile(0.9)),
            }
        )
    return pd.DataFrame(rows)


_AA_CACHE: dict = {}


def _aa_table(camp: Campaign, s: stats.Settings) -> pd.DataFrame:
    """Per-case table of the internal A/A comparison (control vs main), computed once per report."""
    import dataclasses

    key = (id(camp), repr(s))
    if key not in _AA_CACHE:
        _AA_CACHE.clear()
        _AA_CACHE[key] = stats.case_table(camp, dataclasses.replace(s, pair=("control", "main")))[0]
    return _AA_CACHE[key]


def glance_key(df: pd.DataFrame) -> np.ndarray:
    return (
        np.where(df["symmetric"], "sym", "asym")
        + " "
        + np.where(df["batch"] == "init", "init (model construction)", df["calc"])
    )


def glance_order(keys) -> list[str]:
    return sorted(keys, key=lambda k: (k.split(" ", 1)[0] != "asym", "init" in k, k))


def _gm(r) -> float:
    return 100 * (np.exp(np.log(r).mean()) - 1)


def _sd(r) -> float:  # spread of the per-case change across cases, in % (SD of the log-ratio)
    return 100 * float(np.std(np.log(r), ddof=1)) if len(r) > 1 else float("nan")


def fmt_change(gm: float, sd: float) -> str:
    return f"{gm:+.1f}% <span class=small>(±{sd:.1f})</span>" if np.isfinite(sd) else f"{gm:+.1f}%"


def glance_rows(ct: pd.DataFrame, ct_aa: pd.DataFrame | None) -> pd.DataFrame | None:
    """Per symmetry x calculation type (model construction separately): cases, geometric-mean change A/B and
    A/A with their SD across cases, and the per-case verdict counts. None when no case is usable yet."""
    u = stats.usable(ct) if len(ct) else ct
    if u is None or u.empty:
        return None
    u = u.assign(_k=glance_key(u))
    ua = stats.usable(ct_aa) if ct_aa is not None and len(ct_aa) else None
    aa = ua.assign(_k=glance_key(ua)).groupby("_k")["ratio"] if ua is not None and len(ua) else None
    rows = []
    for k in glance_order(u["_k"].unique()):
        g = u[u["_k"] == k]
        v = g["verdict"]
        a = aa.get_group(k) if aa is not None and k in aa.groups else None
        rows.append(
            {
                "group": k,
                "cases": len(g),
                "gm": _gm(g["ratio"]),
                "sd": _sd(g["ratio"]),
                "aa_gm": _gm(a) if a is not None else np.nan,
                "aa_sd": _sd(a) if a is not None else np.nan,
                "faster": int(v.isin(["improvement", "possible improvement"]).sum()),
                "slower": int(v.isin(["regression", "possible regression"]).sum()),
                "tested": int((~g["low_n"]).sum()),
            }
        )
    return pd.DataFrame(rows).set_index("group")


def change_marker(gm: float, margin_pct: float) -> tuple[str, str]:
    if gm < -margin_pct:
        return "+ faster", "var(--good)"
    if gm > margin_pct:
        return "&minus; slower", "var(--bad)"
    return "&plusmn; about equal", "var(--neutral)"


def glance_section(ct: pd.DataFrame, ct_aa: pd.DataFrame | None, s: stats.Settings) -> str:
    """At a glance: one row per symmetry x calculation type (model construction separately), the cross-case
    geometric mean change A/B and (with an internal control) A/A side by side, the per-case verdict counts and a
    plain +/- marker. Same case selection as the aggregates (comparable; >= MIN_TRIALS trials, or >= 1 in the
    preliminary report)."""
    g = glance_rows(ct, ct_aa)
    if g is None:
        return (
            "<h2>At a glance</h2><p><i>No case has "
            + (f"{stats.MIN_TRIALS} trials" if not s.preliminary else "a trial")
            + " yet"
            + ("" if s.preliminary else "; the preliminary report shows the single trials so far")
            + ".</i></p>"
        )
    has_aa = ct_aa is not None and g["aa_gm"].notna().any()
    m = 100 * s.margin
    rows = []
    for k, r in g.iterrows():
        sign, color = change_marker(r["gm"], m)
        aa_txt = fmt_change(r["aa_gm"], r["aa_sd"]) if np.isfinite(r["aa_gm"]) else ""
        verdicts = (
            f"{int(r['faster'])} faster / {int(r['slower'])} slower of {int(r['tested'])}"
            if r["tested"]
            else "not tested yet"
        )
        rows.append(
            f"<tr><td style='text-align:left'>{html.escape(k)}</td><td>{r['cases']}</td>"
            f"<td><b>{fmt_change(r['gm'], r['sd'])}</b></td>"
            f"<td style='color:{color};text-align:left'><b>{sign}</b></td>"
            + (f"<td>{aa_txt}</td>" if has_aa else "")
            + f"<td>{verdicts}</td></tr>"
        )
    head = (
        "<tr><th>group</th><th>cases</th><th>A/B change</th><th></th>"
        + ("<th>A/A change<br>(control vs main)</th>" if has_aa else "")
        + "<th>per-case verdicts<br>(significant)</th></tr>"
    )
    note = (
        f"<p class=small>Geometric mean over cases of branch/main (&lt; 0 = branch faster), with (±) the "
        "standard deviation of the per-case change across the cases of the row; "
        f"+ / &minus; when beyond the ±{m:g}% margin. "
        + ("A/A should stay near 0: it is the same build in two processes. " if has_aa else "")
        + ("Preliminary: mostly single trials, descriptive only. " if s.preliminary else "")
        + "Details and tests in the sections below.</p>"
    )
    return f"<h2>At a glance</h2><table class=tbl><thead>{head}</thead><tbody>{''.join(rows)}</tbody></table>" + note


def control_section(camp: Campaign, s: stats.Settings, out_dir: Path, spread: pd.DataFrame | None = None) -> str:
    """Internal A/A: control vs main (both the baseline build, separate processes) in the same trials as A/B.
    `spread`: copy_offsets' copy-to-copy SD per slot (copy rotation), for the cross-case bias check's SE."""

    ct_aa = _aa_table(camp, s)
    out = [
        (
            "<h2>Internal A/A control &mdash; <i>control</i> vs <i>main</i> (both the baseline build)</h2>"
            "<p class=small>Measured in the same trials as the A/B comparison, with the same rules. There is no true "
            "difference here: a cross-case shift or more significant cases than the FDR allows point to a bias of "
            "the setup (slot, process, order), which would affect the A/B verdicts below in the same way. "
            "The CI half-width is the resolution of this campaign.</p>"
        )
    ]
    if ct_aa.empty:
        return "".join(out) + "<p><i>no A/A trials yet</i></p>"
    bias = stats.aa_bias(ct_aa, s, stats.copy_bias_var(camp, s, ("control", "main"), spread))
    if bias.get("status") == "ok":
        out.append(
            f"<p><b>No significant A/A shift</b> over {bias['cases']} cases: mean A/A ratio "
            f"{_pct(bias['mean_ratio'])} {_ci(bias['ci90_lo'], bias['ci90_hi'])}, "
            f"{bias['significant']} significant A/A cases, median CI90 half-width "
            f"{bias['median_ci90_halfwidth_pct']:.2f}%.</p>"
        )
    elif bias.get("status") == "shift":
        out.append(
            "<p class=warn><b>Small A/A shift</b>: "
            + "; ".join(html.escape(f) for f in bias["flags"])
            + f" over {bias['cases']} cases. The setup itself favours one process by about this much: A/B "
            "differences of a similar size (and 'possible' verdicts) are not reliable.</p>"
        )
    elif bias.get("status") == "bias suspected":
        out.append(
            "<p class=warn><b>Bias suspected</b>: "
            + "; ".join(html.escape(f) for f in bias["flags"])
            + ". Treat A/B verdicts of a similar size with caution.</p>"
        )
    else:
        out.append(f"<p><i>A/A check: {html.escape(str(bias.get('status')))}</i></p>")
    aa = aa_summary(ct_aa, s)
    out.append(_table(aa, "{:.3g}"))
    hist = camp.meta.get("aa_checks") or []
    if hist:
        h = pd.DataFrame(hist)
        out.append(
            "<details><summary>A/A checks during the run (after every pass / adaptive round)</summary>"
            + _table(
                h[
                    [
                        c
                        for c in (
                            "at",
                            "trials",
                            "cases",
                            "status",
                            "mean_ratio",
                            "ci90_lo",
                            "ci90_hi",
                            "significant",
                            "median_ci90_halfwidth_pct",
                        )
                        if c in h.columns
                    ]
                ],
                "{:.4g}",
            )
            + "</details>"
        )
    sig = ct_aa[ct_aa["verdict"].isin(SIGNIFICANT)]
    if len(sig):
        out.append(
            f"<details><summary>{len(sig)} significant A/A cases (false discoveries)</summary>"
            + sig_table(sig.sort_values("ratio"), ["label"], "trials", "trials", s)
            + "</details>"
        )
    aa.to_csv(out_dir / "aa_summary.csv", index=False)
    ct_aa.to_csv(out_dir / "aa_cases.csv", index=False)
    return "".join(out)


def copies_section(camp: Campaign, s: stats.Settings, out_dir: Path) -> tuple[str, pd.DataFrame]:
    """Copy rotation (plan key copies > 1): per slot and file copy the mean log time offset relative to the slot
    mean (pooled over cases, +-SE), the copy-to-copy SD per slot, and what enters the aggregates' SE. Returns
    (html, spread) ("" and an empty frame without rotation)."""
    off, spread = stats.copy_offsets(camp, s)
    if off.empty:
        return "", spread
    k = int(spread["copies"].max())
    v_ab = stats.copy_bias_var(camp, s, s.pair, spread)
    v_aa = stats.copy_bias_var(camp, s, ("control", "main"), spread)
    has_control = "control" in set(off["slot"])
    out = [
        f"<h2>File copies &mdash; copy rotation over {k} copies per build</h2>"
        "<p class=small>Every slot's trials cycle over byte-identical file copies of its build's env (balanced per "
        "case, never main and control on the same copy), so the persistent timing offset of a single copy "
        "averages out instead of biasing a slot. Offset = mean ln(time) of the slot's trials on that copy relative "
        "to the slot's mean, with trial and case effects removed, averaged over the cases that visited every copy "
        "(± SE across them); SD = copy-to-copy SD estimated from the offsets (minus their noise). Per-case SEs "
        "include the copy variation within a case; the mean offset of a slot's copies is common to all cases "
        "(variance SD² / copies) and is added to the SE of the cross-case aggregates"
        + f": ±{100 * np.sqrt(v_ab):.2f}% for A/B"
        + (
            f", ±{100 * np.sqrt(v_aa):.2f}% for A/A" + (" (control and main share their copies)" if not v_aa else "")
            if has_control
            else ""
        )
        + ".</p>"
    ]
    tab = off.pivot(index="slot", columns="copy", values="offset_pct")
    se = off.pivot(index="slot", columns="copy", values="se_pct")
    env = off.pivot(index="slot", columns="copy", values="env")
    cells = tab.copy().astype(object)
    for c in tab.columns:
        cells[c] = [f"{env.at[r, c]}: {tab.at[r, c]:+.2f}% (±{se.at[r, c]:.2f})" for r in tab.index]
    cells.columns = [f"copy {c + 1}" for c in tab.columns]
    cells["copy-to-copy SD"] = spread.set_index("slot")["sd_pct"].reindex(cells.index).map(lambda v: f"{v:.2f}%")
    out.append(_table(cells.reset_index()))
    off.to_csv(out_dir / "copy_offsets.csv", index=False)
    return "".join(out), spread


# ------------------------------------------------------------------ significance tables
SIGNIFICANT = ["regression", "possible regression", "possible improvement", "improvement"]
_DARK = {"regression", "improvement", "equivalent", "error"}


def _pct(r) -> str:
    return "" if pd.isna(r) else f"{100 * (r - 1):+.2f}%"


def _ci(lo, hi) -> str:
    return "" if pd.isna(lo) or pd.isna(hi) else f"[{100 * (lo - 1):+.2f}, {100 * (hi - 1):+.2f}]%"


def _q(q, alpha) -> str:
    if pd.isna(q):
        return ""
    txt = "&lt;0.001" if q < 0.001 else f"{q:.3f}"
    return f"<b>{txt}</b>" if q < alpha else txt


def _verdict_cell(v: str) -> str:
    color = stats.VERDICT_COLOR.get(v, "#eeeeee")
    fg = "#fff" if v in _DARK else "#222"
    return f'<td style="background:{color};color:{fg};text-align:center;white-space:nowrap">{html.escape(v)}</td>'


def sig_table(
    df: pd.DataFrame,
    label_cols: list[str],
    n_col: str,
    n_label: str,
    s: stats.Settings,
    extra: list[str] | None = None,
    max_rows: int = 600,
) -> str:
    """Significance table: change and 90% CI in %, BH q-values per hypothesis (bold = significant), verdict."""
    if df is None or df.empty:
        return "<p><i>nothing to test yet</i></p>"
    extra = extra or []
    head = "".join(f"<th>{html.escape(c)}</th>" for c in label_cols) + (
        f"<th>{n_label}</th><th>change</th><th>90% CI</th><th>q H_reg<br>(slower)</th><th>q H_imp<br>(faster)</th>"
        f"<th>q H_equiv<br>(|Δ| &lt; {100 * s.margin:g}%)</th><th>verdict</th>"
        + "".join(f"<th>{html.escape(c)}</th>" for c in extra)
    )
    rows = []
    for _, r in df.head(max_rows).iterrows():
        cells = "".join(f"<td style='text-align:left'>{html.escape(str(r[c]))}</td>" for c in label_cols)
        cells += (
            f"<td>{r[n_col]}</td><td>{_pct(r.get('ratio'))}</td><td style='white-space:nowrap'>{_ci(r.get('ci90_lo'), r.get('ci90_hi'))}"
            f"</td><td>{_q(r.get('q_regression'), s.alpha)}</td><td>{_q(r.get('q_improvement'), s.alpha)}</td>"
            f"<td>{_q(r.get('q_equivalence'), s.alpha)}</td>{_verdict_cell(str(r.get('verdict')))}"
        )
        cells += "".join(f"<td>{html.escape(str(r[c]))}</td>" for c in extra)
        rows.append(f"<tr>{cells}</tr>")
    more = f"<p><i>{len(df) - max_rows} more rows in the CSV export</i></p>" if len(df) > max_rows else ""
    return f"<table class=tbl><thead><tr>{head}</tr></thead><tbody>{''.join(rows)}</tbody></table>{more}"


def _verdict_counts(g: pd.DataFrame) -> str:
    c = g["verdict"].value_counts()
    return ", ".join(f"{int(c[v])} {v}" for v in stats.VERDICT_ORDER if c.get(v, 0)) or "-"


def significance_section(camp: Campaign, ct: pd.DataFrame, dims: pd.DataFrame, s: stats.Settings) -> str:
    """Readiness, headline decisions (sym/asym x calculation type), significant findings."""
    out = ["<h2>Significance summary &mdash; A/B: candidate (<i>branch</i>) vs baseline (<i>main</i>)</h2>"]
    measured = ct if len(ct) else pd.DataFrame(columns=["low_n", "comparability", "trials"])
    comparable = measured[measured["comparability"] == "comparable"]
    tested = comparable[~comparable["low_n"]]
    n_cases = len(camp.cases)
    plotted = stats.usable(ct) if len(ct) else ct
    tdist = measured["trials"].value_counts().sort_index() if len(measured) else pd.Series(dtype=int)
    tdist_txt = ", ".join(f"{int(k)} trial{'s' if k != 1 else ''}: {int(v)}" for k, v in tdist.items()) or "none"
    out.append(
        f"<p><b>{len(tested)}</b> of {n_cases} cases are tested (comparable and ≥ {stats.MIN_TRIALS} trials; "
        f"one trial per case per pass). Measured cases by trials so far: {tdist_txt}. "
        f"{len(measured) - len(comparable)} measured cases are not comparable (iteration / result mismatch, "
        "error) and are reported separately.</p>"
    )
    if tested.empty and not s.preliminary:
        out.append(
            f"<p class=warn>No case has {stats.MIN_TRIALS} trials yet, so no hypothesis can be tested: "
            f"verdicts appear after pass {stats.MIN_TRIALS}. The figures further down that need trial-level "
            "data stay empty until then. For descriptive plots from the single trials so far, generate the "
            "preliminary report: <code>uv run pgmbench report &lt;campaign&gt; --preliminary</code>.</p>"
        )
        return "".join(out)
    if s.preliminary:
        out.append(
            f"<p class=warn><b>Preliminary report</b>: {len(plotted)} comparable cases with ≥ 1 trial enter "
            "the aggregates, models and plots, most with a single trial. Per-case verdicts still need "
            f"{stats.MIN_TRIALS} trials. The per-dimension tests below use cases as units, so they are "
            "computable, but single-trial cases are noisy (on sub-millisecond grids about ±10%) and the "
            "first pass covers the cheap cases first: treat everything here as descriptive, not as a "
            "decision.</p>"
        )
        tested = plotted

    out.append(
        f"<h3>Headline: symmetric vs asymmetric, per calculation type</h3><p class=small>Cases as units: "
        f"the change is the geometric mean over the tested cases of the row, with its 90% CI across cases. "
        f"q-values are BH-adjusted p-values of the one-sided tests (bold = significant at "
        f"{100 * s.alpha:g}% FDR); the verdict follows the decision rule below. The last column counts "
        "the per-case verdicts in the row.</p>"
    )
    head = dims[dims["dimension"].isin(["sym", "sym x calc"])].copy() if len(dims) else pd.DataFrame()
    if len(head):
        head["group"] = head["value"].str.replace(" / ", " · ")
        head = head.assign(_init=head["part"].str.startswith("init")).sort_values(
            ["_init", "group"], kind="stable"
        )  # calculation rows first, then model construction
        head["per-case verdicts"] = [
            _verdict_counts(
                tested[
                    (np.where(tested["symmetric"], "sym", "asym") == r["value"].split(" / ")[0])
                    & ((tested["batch"] == "init") == r["part"].startswith("init"))
                    & ((r["dimension"] == "sym") | (tested["calc"] == r["value"].split(" / ")[-1]))
                ]
            )
            for _, r in head.iterrows()
        ]
        out.append(sig_table(head, ["part", "group"], "cases", "cases", s, extra=["per-case verdicts"]))

    sig_dims = dims[dims["verdict"].isin(SIGNIFICANT)] if len(dims) else dims
    out.append(
        f"<h3>Significant findings</h3><p>Dimension rows with a significant regression or improvement: "
        f"<b>{len(sig_dims)}</b> of {len(dims)} &middot; cases: <b>"
        f"{int(tested['verdict'].isin(['regression', 'possible regression']).sum())}</b> (possible) "
        f"regressions, <b>{int(tested['verdict'].isin(['improvement', 'possible improvement']).sum())}</b> "
        f"(possible) improvements, <b>{int((tested['verdict'] == 'equivalent').sum())}</b> equivalent, "
        f"<b>{int((tested['verdict'] == 'inconclusive').sum())}</b> inconclusive, of {len(tested)} tested "
        "cases.</p>"
    )
    reg = tested[tested["verdict"].isin(["regression", "possible regression"])].sort_values("ratio", ascending=False)
    if len(reg):
        out.append("<p><b>Regressions</b> (slowest first; all in the per-case table below):</p>")
        out.append(sig_table(reg, ["label"], "trials", "trials", s, max_rows=20))
    else:
        out.append("<p>No case shows a significant regression.</p>")
    return "".join(out)


# ------------------------------------------------------------------ reproducibility
# rows of the compact (summary) tables; the details page shows every field
REPRO_SUMMARY_SLOT = (
    "env [toolchain]",
    "PGM ref",
    "PGM commit",
    "source state",
    "compiler",
    "build type / generator",
    "wheel sha256",
    "PGM version",
    "Python",
    "numpy",
)
REPRO_SUMMARY_MACHINE = (
    "hostname",
    "OS",
    "OS version",
    "WSL",
    "CPU",
    "cores / threads",
    "max clock (OS-reported; base clock on Windows)",
    "RAM",
    "harness commit",
    "WARNING",
)


def _repro_cell(value: str | None, note: str, short: bool = False) -> str:
    if value is None:
        cell = "<i style='color:var(--muted)'>unknown (not recorded)</i>"
    elif value == "":
        cell = "<i style='color:var(--muted)'>(empty)</i>"
    else:
        cell = html.escape(value[:12] + "…" if short and len(value) == 64 else value)  # sha256 in the summary
    if note:
        cell += f"<br><span class=small>{html.escape(note)}</span>"
    return cell


def _repro_tables(camp: Campaign, full: bool) -> str:
    builds = camp.meta.get("builds", {})
    role = {"main": "baseline", "branch": "candidate", "control": "control (baseline, own process)"}
    slots = {slot: repro.describe_slot(camp.meta, slot) for slot in builds}
    left = "style='text-align:left;vertical-align:top'"
    rows = []
    for i, (lab, _, _) in enumerate(next(iter(slots.values()), [])):  # every slot has the same labels
        if not full and lab not in REPRO_SUMMARY_SLOT:
            continue
        cells = "".join(
            f"<td {left}>{_repro_cell(fields[i][1], fields[i][2], short=not full)}</td>" for fields in slots.values()
        )
        rows.append(f"<tr><th {left}>{html.escape(lab)}</th>{cells}</tr>")
    head = "".join(f"<th {left}>{html.escape(s)}: {role.get(s, s)}</th>" for s in slots)
    out = f"<table class=tbl><thead><tr><th></th>{head}</tr></thead><tbody>{''.join(rows)}</tbody></table>"
    machine = [f for f in repro.describe_machine(camp.meta, camp.sessions) if full or f[0] in REPRO_SUMMARY_MACHINE]
    out += "<h3>Machine and harness</h3><table class=tbl><tbody>" + "".join(
        f"<tr><th {left}>{html.escape(lab)}</th><td {left}>{_repro_cell(v, note)}</td></tr>" for lab, v, note in machine
    )
    return out + "</tbody></table>"


def reproducibility_section(camp: Campaign, details_name: str) -> str:
    return (
        "<h2>Reproducibility</h2>"
        + _repro_tables(camp, full=False)
        + "<p class=small>Recorded at build / campaign start where available; older campaigns show what can be "
        "derived and verified (a build log counts only if its wheel hash matches the campaign's wheel), the rest "
        f'as unknown. Compiler paths, C++ flags, build tools and per-session hosts: <a href="{details_name}">details '
        "page</a>.</p>"
    )


def reproducibility_details(camp: Campaign) -> str:
    hosts = camp.sessions[["session_id", "started_at", "bench_cpu", "host"]] if len(camp.sessions) else None
    raw = {k: camp.meta.get(k) for k in ("builds", "build_key", "harness", "repro", "runtime") if k in camp.meta}
    return (
        "<h2>Reproducibility</h2>"
        + _repro_tables(camp, full=True)
        + "<h3>Host per session</h3>"
        + _table(hosts)
        + "<details><summary>raw campaign metadata</summary><pre style='white-space:pre-wrap;font-size:12px'>"
        + html.escape(json.dumps(raw, indent=2))
        + "</pre></details>"
    )


# ------------------------------------------------------------------ report
def report_stem(metric: str, preliminary: bool) -> str:
    return "report" + ("" if metric == "wall" else f"-{metric}") + ("-prelim" if preliminary else "")


def nav_bar(campaign: str, folder: Path, metric: str, preliminary: bool, details: bool) -> str:
    """Links between all report variants of a campaign: final / preliminary x metric, each with its details
    page. The current page is bold; variants not generated yet are greyed out with the command that makes them
    (the server also generates them: POST /report/<campaign>/refresh?metric=...&preliminary=...)."""
    cells = []
    for prelim in (False, True):
        row = []
        for m in METRIC_TEXT:
            stem = report_stem(m, prelim)
            here = m == metric and prelim == preliminary
            exists = here or (folder / f"{stem}.html").exists()
            if exists:
                summ = "<b>summary</b>" if here and not details else f'<a href="{stem}.html">summary</a>'
                det = "<b>details</b>" if here and details else f'<a href="{stem}-details.html">details</a>'
                row.append(f"<td>{METRIC_SHORT[m]}: {summ} · {det}</td>")
            else:
                cmd = (
                    f"uv run pgmbench report {campaign}"
                    + ("" if m == "wall" else f" --metric {m}")
                    + (" --preliminary" if prelim else "")
                )
                row.append(
                    f"<td style='color:var(--muted)' title='{html.escape(cmd)}'>{METRIC_SHORT[m]}: not generated</td>"
                )
        label = "preliminary (from 1 trial)" if prelim else "final (≥ 3 trials)"
        cells.append(f"<tr><th style='text-align:left'>{label}</th>{''.join(row)}</tr>")
    return (
        f"<table class='tbl nav'>{''.join(cells)}</table><p class=small>Hover over a greyed-out entry for the "
        "command that generates it.</p>"
    )


CSS = (
    THEME_CSS
    + """
body{font:14px system-ui,sans-serif;margin:1.5em auto;max-width:1500px;padding:0 1em}
h1{margin-bottom:0}h2{border-bottom:2px solid var(--rule);padding-bottom:4px;margin-top:2em}
.tbl{border-collapse:collapse;font-size:12px}.tbl td,.tbl th{border-bottom:1px solid var(--line);padding:2px 8px;
text-align:right}.tbl th{background:var(--head);position:sticky;top:0}.small{color:var(--muted);font-size:12px}
.kpi{display:inline-block;margin:0 1.5em 0.5em 0}.kpi b{font-size:20px;display:block}
.warn{background:var(--warnbg);border-left:4px solid #e67e22;padding:6px 10px}
details{margin:0.5em 0}summary{cursor:pointer;font-weight:600}
.nav td,.nav th{text-align:left;padding:2px 12px 2px 0}.nav{margin:0.4em 0}"""
)


def build_report(campaign: str, s: stats.Settings, out: Path | None = None) -> Path:
    camp = load(campaign)
    suffix = ("" if s.metric == "wall" else f"-{s.metric}") + ("-prelim" if s.preliminary else "")
    out_dir = paths.RESULTS / campaign / f"analysis{suffix}"
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out or (paths.RESULTS / campaign / f"report{suffix}.html")

    ct, tr, reps = stats.case_table(camp, s)
    first = [True]
    parts: list[str] = []
    det: list[str] = []  # details page: per-case figures/tables, cost model, noise, errors
    first_det = [True]
    details = out.with_name(out.stem + "-details.html")
    builds = camp.meta.get("builds", {})
    btxt = " &middot; ".join(
        f"{html.escape(v)}{' = <b>' + html.escape(b['env']) + '</b>' if b.get('env') and b.get('env') != v else ''} "
        f"[{html.escape(b.get('toolchain', 'msvc'))}]: <code>{html.escape(b.get('sha', '')[:10])}</code> "
        f"{html.escape(b.get('subject', ''))}"
        for v, b in builds.items()
    )
    gen = dt.datetime.now().isoformat(timespec="seconds")
    n_trials = int((camp.trials["status"] == "complete").sum()) if len(camp.trials) else 0
    parts.append(
        f"<h1>pgmbench report: {html.escape(campaign)}{' (PRELIMINARY)' if s.preliminary else ''}</h1><p class=small>generated {gen} &middot; plan "
        f"<b>{html.escape(str(camp.meta.get('plan', {}).get('plan', {}).get('name')))}</b> &middot; {btxt}"
        f"<br>metric: <b>{METRIC_TEXT[s.metric]}</b> &middot; margin ±{100 * s.margin:g}% &middot; "
        f"FDR {100 * s.alpha:g}% (BH) &middot; noisy reps {'dropped' if s.drop_noisy else 'kept'}</p>"
    )
    parts.append(nav_bar(campaign, out.parent, s.metric, s.preliminary, details=False))
    plan_raw = camp.meta.get("plan", {}).get("plan", {})
    is_aa = bool(plan_raw.get("aa", False))
    has_control = "control" in builds
    order = plan_raw.get("order", "abba")
    adaptive = bool(plan_raw.get("adaptive", False))
    role = {
        "main": "baseline",
        "branch": "baseline copy (A/A campaign)" if is_aa else "candidate",
        "control": "baseline again, own process (internal A/A)",
    }
    parts.append(
        "<p class=small>Slots: "
        + " &middot; ".join(f"<b>{html.escape(v)}</b> = {html.escape(role.get(v, v))}" for v in builds)
        + (
            f" &middot; <b>copy rotation</b> over {plan_raw['copies']} file copies per build"
            if int(plan_raw.get("copies", 1)) > 1
            else ""
        )
        + f" &middot; rep order within a trial: <b>{order}</b>"
        + (
            " (independent random permutation of the slots per round)"
            if order == "random"
            else " (alternating pairs, first slot alternating between passes)"
        )
        + (
            f" &middot; <b>adaptive</b> trials: extra trials while a 90% CI half-width exceeds "
            f"{100 * float(plan_raw.get('target_ci', 0.02)):g}%, up to {plan_raw.get('max_trials', 12)} trials per case, "
            "cheapest cases first (blind: decided on the spread only, for A/B and A/A alike)"
            if adaptive
            else ""
        )
        + "</p>"
    )
    if is_aa:
        parts.append(
            "<p class=warn><b>A/A control campaign</b>: both slots ran the <b>baseline</b> build (separate "
            "processes; the second slot uses a byte-identical file copy of its env). There is no true difference: every regression / improvement verdict "
            "below is a false discovery, and the CI widths show the resolution of this setup. 'branch' "
            "means the second slot.</p>"
        )
    platforms = {b.get("platform", "windows") for b in builds.values()}
    if len(platforms) > 1:
        parts.append(
            "<p class=warn><b>Cross-platform pairing</b> (Windows vs WSL): verdicts are <b>biased</b> by "
            "placement, not only noisier: the Windows slot runs on a chosen P-core at HIGH priority, the WSL "
            "slot on a virtual CPU that Hyper-V may run on any host core (E-core, core 0) at normal priority; "
            "OS and Python runtime differ too. Read wall-time differences as indicative only; the "
            "<i>cycles</i> metric is not comparable (TSC cycles vs CPU ns).</p>"
        )
    elif platforms == {"wsl"}:
        parts.append(
            "<p class=small>Both slots run inside WSL2: pinned to one virtual CPU (taskset) at normal "
            "priority; Hyper-V may move that vCPU between host cores, so expect more noise than on Windows. "
            "<i>cycles</i> = process CPU time in ns. The noise screen is ineffective here: guest CPU time "
            "keeps counting while Hyper-V deschedules the vCPU, so host-side preemption is not flagged.</p>"
        )
    if camp.meta.get("harness") is None:
        parts.append(
            "<p class=warn>This campaign was recorded by an older harness version (no worker code "
            "fingerprint). Its SE inputs had a wrong source-sensor sign and its lightly meshed topology differed.</p>"
        )
    usable = stats.usable(ct)
    kpis = {
        "cases": len(camp.cases),
        "cases measured": int(camp.trials["case_id"].nunique()) if n_trials else 0,
        f"cases with ≥ {stats.MIN_TRIALS} trials": int((~ct["low_n"]).sum()) if len(ct) else 0,
        "comparable & usable": len(usable),
        "completed trials": n_trials,
        "reps (this metric)": len(reps),
        "dropped noisy": f"{100 * reps['noisy'].mean():.1f}%" if len(reps) and "noisy" in reps else "-",
        "sessions": len(camp.sessions),
    }
    parts.append("".join(f"<div class=kpi><b>{v}</b>{k}</div>" for k, v in kpis.items()))
    parts.append(glance_section(ct, _aa_table(camp, s) if has_control else None, s))
    parts.append(
        f"<p>Per-case forest plots and table, absolute cost model, mismatches, noise diagnostics, "
        f'errors and sessions: <a href="{details.name}">details page</a> (CSV exports in '
        f"<code>analysis{suffix}/</code>).</p>"
    )

    copies_html, spread = copies_section(camp, s, out_dir)
    v_ab = stats.copy_bias_var(camp, s, s.pair, spread)  # common copy offset: into the aggregates' SE
    dims = stats.dimension_table(ct, s, v_ab) if len(ct) else pd.DataFrame()
    if has_control:
        parts.append(control_section(camp, s, out_dir, spread))
    parts.append(copies_html)
    parts.append(significance_section(camp, ct, dims, s))

    a, d = f"{100 * s.alpha:g}%", f"{100 * s.margin:g}%"
    rule = [
        (
            "equivalent",
            (
                f"q H_equiv &lt; {s.alpha:g} and the 90% CI inside ±{d} (checked first: a tiny but "
                "significant difference is still practically equivalent)"
            ),
        ),
        ("regression", f"q H_reg &lt; {s.alpha:g} and the 90% CI entirely above +{d}"),
        ("possible regression", f"q H_reg &lt; {s.alpha:g}, but the 90% CI reaches below +{d}"),
        ("improvement", f"q H_imp &lt; {s.alpha:g} and the 90% CI entirely below −{d}"),
        ("possible improvement", f"q H_imp &lt; {s.alpha:g}, but the 90% CI reaches above −{d}"),
        ("equivalent", f"otherwise, if q H_equiv &lt; {s.alpha:g}"),
        ("inconclusive", "otherwise: the data cannot decide yet (more trials narrow the CI)"),
        ("insufficient trials", f"fewer than {stats.MIN_TRIALS} trials: not tested"),
    ]
    rule_rows = "".join(f"<tr>{_verdict_cell(v)}<td style='text-align:left'>{c}</td></tr>" for v, c in rule)
    parts.append(f"""<h2>Hypotheses and decision rule</h2><p>Per case, the unit is the <b>trial</b>: the paired
    log-ratio ln(branch/main) of the medians of its interleaved reps (one trial per pass). Over the trials of a case,
    one-sided t-tests give p-values for <b>H_reg</b>: branch slower, <b>H_imp</b>: branch faster and <b>H_equiv</b>:
    |change| &lt; δ = {d} (TOST, the larger of two one-sided p-values). Each hypothesis family is
    Benjamini-Hochberg adjusted across all tested cases of the same comparability class, giving q-values that
    control the false discovery rate at {a}. The verdict is the first matching rule:</p>
    <table class=tbl style="margin-left:1em">{rule_rows}</table>
    <p>The same rule decides each dimension row, with cases as units and BH across the rows. Only cases with
    identical iteration counts (batch max and every checked scenario) and identical results (relative difference of
    mean u_pu ≤ 1e-6) in both builds are <i>comparable</i> and tested; mismatches are listed separately.</p>""")

    parts.append("<h2>Progress</h2>")
    if len(camp.trials):
        parts.append(_fig_html(fig_pass_progress(camp), first))
    parts.append(_fig_html(fig_coverage(camp), first))

    if not ct.empty:
        parts.append("<h2>Verdicts</h2>")
        parts.append(_fig_html(fig_verdicts(ct), first))
        if is_aa:
            aa = aa_summary(ct, s)
            parts.append(
                "<h3>A/A false discoveries and resolution</h3><p class=small>With BH at "
                f"FDR {100 * s.alpha:g}% per family (regression, improvement) and no true effect, the "
                f"expected share of significant cases is at most about {200 * s.alpha:g}% (typically far "
                "less). A clearly higher share means the "
                "noise model is wrong (e.g. the slots are not exchangeable). The CI half-width is about the "
                "smallest effect the same design resolves per case; effects in a real A/B run below "
                "it are not resolvable.</p>"
            )
            parts.append(_table(aa, "{:.3g}"))
            aa.to_csv(out_dir / "aa_summary.csv", index=False)
        parts.append(
            "<h3>Significance per dimension (H_reg / H_imp / H_equiv)</h3><p class=small>Cases as units "
            f"(comparable, ≥ {stats.MIN_TRIALS} trials): geometric mean change with 90% CI across cases, "
            "one-sided tests, BH across all rows, verdict by the decision rule. The population is the set "
            "of measured cases of this design, not all possible grids. A mean close to 0 can hide opposite "
            "effects in sub-groups: read the per-case verdict counts alongside.</p>"
        )
        if len(dims):
            dv = dims.copy()
            dv["per-case verdicts"] = dv.apply(
                lambda r: ", ".join(f"{int(r['#' + v])} {v}" for v in stats.VERDICT_ORDER if r.get("#" + v, 0)) or "-",
                axis=1,
            )
            parts.append(
                sig_table(dv, ["part", "dimension", "value"], "cases", "cases", s, extra=["per-case verdicts"])
            )
        else:
            parts.append("<p><i>nothing to test yet</i></p>")

        if len(usable):
            parts.append("<h2>Distributions per dimension</h2>")
            for dim in ("method", "topology", "n_nodes", "batch", "load_scale"):
                parts.append(_fig_html(fig_box(ct, dim, s.margin, s.plot_min_trials), first))
            parts.append(_fig_html(fig_ratio_vs_work(ct, s.margin), first))

            eff = stats.effects_model(ct)
            parts.append(
                "<h3>Which dimension drives the difference?</h3><p class=small>OLS of per-case log-ratios "
                "on the case dimensions (main effects), separately for sym and asym, HC1-robust 95% CIs, "
                "cases equally weighted. Effects are % change of the branch/main ratio relative to the "
                "reference level; log terms are per decade (n, s) or per doubling (load).</p>"
            )
            parts.append(_table(eff))
            eff.to_csv(out_dir / "effects.csv", index=False)

            parts.append("<h2>Scaling</h2>")
            trn = scaling.trend(tr, stats.usable(ct))
            parts.append(
                "<h3>Effect-size trend per configuration</h3><p class=small>Regression of per-trial "
                "log-ratios on log10(n_nodes) and log10(scenarios), standard errors clustered by case. "
                "Slopes: % change of the branch/main ratio per decade. Interpolation only.</p>"
            )
            parts.append(_table(trn))
            trn.to_csv(out_dir / "scaling_trend.csv", index=False)
            coef, pts = scaling.fit_all(reps[reps["variant"].isin(s.pair)], ct, s.column)  # A/B slots only
            det.append(
                "<h2>Absolute cost model (indicative)</h2><p class=small>"
                + html.escape(scaling.__doc__.split("2. ")[1].split("Only comparable")[0].strip())
                + "</p>"
            )
            if not coef.empty:
                unit = "CPU cycles" if s.metric == "cycles" else "seconds"
                det.append(_fig_html(fig_scaling(pts, coef, unit), first_det))
                rc = (
                    ["config", "points"]
                    + [c for c in coef.columns if c.endswith("_ratio") or c.startswith("ratio@")]
                    + ["rms_rel_err_main", "rms_rel_err_branch"]
                )
                det.append(_table(coef[[c for c in rc if c in coef.columns]]))
                coef.to_csv(out_dir / "scaling_fit.csv", index=False)
            else:
                det.append("<p><i>not enough batch cases measured yet</i></p>")

            det.append("<h2>Per-case results</h2>")
            for sym in (False, True):
                det.append(_fig_html(fig_forest(ct, sym, s.margin, s.plot_min_trials), first_det))

        tested = usable.copy()
        if len(tested):
            rank = {
                v: i for i, v in enumerate(SIGNIFICANT[:2] + ["inconclusive", "equivalent"] + SIGNIFICANT[2:][::-1])
            }
            tested["_r"] = tested["verdict"].map(rank).fillna(99)
            tested = tested.sort_values(["_r", "ratio"], ascending=[True, False])
            tested["main"] = tested["main_s"].map(lambda x: f"{1e3 * x:.3g} ms")
            tested["branch"] = tested["branch_s"].map(lambda x: f"{1e3 * x:.3g} ms")
            tested["iter check"] = tested["iter_check"].fillna("")
        det.append(
            f"<h2>Per-case significance</h2><p>{len(tested)} tested cases: regressions first, then "
            "inconclusive, equivalent, improvements.</p>"
            + sig_table(tested, ["label"], "trials", "trials", s, extra=["main", "branch", "iter check"], max_rows=5000)
        )
        sig_cols = [
            "case_id",
            "label",
            "verdict",
            "ratio",
            "ci90_lo",
            "ci90_hi",
            "trials",
            "p_regression",
            "p_improvement",
            "p_equivalence",
            "q_regression",
            "q_improvement",
            "q_equivalence",
            "sd_pct",
            "main_s",
            "branch_s",
            "comparability",
            "iter_check",
        ]
        ct[[c for c in sig_cols if c in ct.columns]].to_csv(out_dir / "significance_cases.csv", index=False)
        if len(dims):
            dims.to_csv(out_dir / "significance_dimensions.csv", index=False)

        mm = ct[ct["comparability"].isin(["iter_mismatch", "result_mismatch"])]
        det.append(f"<h2>Iteration / result mismatches ({len(mm)} cases, analysed separately)</h2>")
        parts.append(f"<p>Iteration / result mismatches: <b>{len(mm)}</b> cases (listed on the details page).</p>")
        if len(mm):
            v = camp.validation.pivot(index="case_id", columns="variant", values=["max_iter", "sample_iters"])
            v.columns = [f"{a}_{b}" for a, b in v.columns]
            mm = mm.join(v, on="case_id")
            det.append(
                _table(
                    mm[
                        [
                            c
                            for c in [
                                "case_id",
                                "comparability",
                                "ratio",
                                "ci90_lo",
                                "ci90_hi",
                                "trials",
                                "result_max_rel_diff",
                                "max_iter_main",
                                "max_iter_branch",
                                "sample_iters_main",
                                "sample_iters_branch",
                            ]
                            if c in mm.columns
                        ]
                    ]
                )
            )

        det.append("<h2>Noise diagnostics</h2>")
        det.append(_fig_html(fig_noise(tr, reps, ct, s), first_det))
        oe = stats.order_effects(reps, s)
        det.append(
            "<h3>Order effects</h3><p class=small>Each usable rep relative to the median of its slot in its "
            "trial (mean, in %, with standard error), by position within its round (0 = measured first) and "
            "by the slot measured directly before it. With a random order these effects average out of the "
            "ratios; with a fixed pattern (ABBA) a position or carry-over effect can bias them.</p>"
        )
        det.append(_table(oe, "{:.3g}"))
        if len(oe):
            oe.to_csv(out_dir / "order_effects.csv", index=False)

        ct.to_csv(out_dir / "cases.csv", index=False)
        dims.to_csv(out_dir / "dimensions.csv", index=False)
        tr.to_csv(out_dir / "trials.csv", index=False)

    errs = None
    if len(camp.trials):
        e = camp.trials[camp.trials["status"] != "complete"]
        if len(e):  # condensed: one row per (case, error), not one per trial
            errs = (
                e.assign(note=e["note"].fillna("").str.slice(0, 160))
                .groupby(["case_id", "note"])
                .agg(trials=("pass_idx", "size"), passes=("pass_idx", lambda x: ",".join(map(str, sorted(set(x))))))
                .reset_index()
                .sort_values("trials", ascending=False)
            )
    n_err = 0 if errs is None else int(errs["trials"].sum())
    parts.append(
        f"<p>Error trials: <b>{n_err}</b> in {0 if errs is None else len(errs)} cases &middot; skipped "
        f"(pruned) cases: <b>{len(camp.pruned)}</b> &middot; sessions: <b>{len(camp.sessions)}</b> (details "
        "page).</p>"
    )
    det.append("<h2>Errors and skipped cases</h2>")
    det.append(_table(errs))
    det.append(_table(camp.pruned))
    det.append("<h2>Sessions</h2>" + _table(camp.sessions.drop(columns=["host"], errors="ignore")))
    parts.append(reproducibility_section(camp, details.name))
    det.append(reproducibility_details(camp))

    title = f"pgmbench {html.escape(campaign)}"
    _write_html(out, title, parts)
    _write_html(
        details,
        title + " (details)",
        [
            (
                f"<h1>pgmbench report details: {html.escape(campaign)}</h1><p class=small>generated {gen} &middot; "
                f'metric: <b>{METRIC_TEXT[s.metric]}</b> &middot; <a href="{out.name}">back to the summary</a></p>'
            ),
            nav_bar(campaign, out.parent, s.metric, s.preliminary, details=True),
        ]
        + det,
    )
    return out


def _write_html(path: Path, title: str, parts: list[str]) -> None:
    doc = (
        f"<!doctype html><html><head><meta charset=utf-8><title>{title}</title>"
        f"<style>{CSS}</style>{THEME_HEAD}</head><body>{''.join(parts)}{THEME_BODY}</body></html>"
    )
    tmp = path.with_suffix(".tmp")
    tmp.write_text(doc, encoding="utf-8")
    tmp.replace(path)  # atomic: the server never serves a half-written report
