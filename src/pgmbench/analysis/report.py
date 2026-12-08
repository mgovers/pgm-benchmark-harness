"""Self-contained HTML report (plotly) + CSV exports for one campaign."""

from __future__ import annotations

import datetime as dt
import html
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from pgmbench import paths
from pgmbench.analysis import scaling, stats
from pgmbench.analysis.load import BATCH_ORDER, Campaign, load

PCT = lambda r: 100 * (r - 1)  # noqa: E731


def _fig_html(fig: go.Figure, first: list[bool]) -> str:
    inc = first[0]
    first[0] = False
    return fig.to_html(full_html=False, include_plotlyjs=inc, config={"displaylogo": False, "responsive": True})


def _table(df: pd.DataFrame, floatfmt: str = "{:.4g}", max_rows: int = 400) -> str:
    if df is None or df.empty:
        return "<p><i>no data yet</i></p>"
    d = df.head(max_rows).copy()
    for c in d.columns:
        if pd.api.types.is_float_dtype(d[c]):
            d[c] = d[c].map(lambda x: "" if pd.isna(x) else floatfmt.format(x))
    more = f"<p><i>{len(df) - max_rows} more rows in the CSV export</i></p>" if len(df) > max_rows else ""
    return d.to_html(index=False, escape=True, classes="tbl", border=0) + more


def _config(df: pd.DataFrame) -> pd.Series:
    sym = np.where(df["symmetric"], "sym", "asym")
    return df["calc"] + "." + df["method"] + " " + sym + " " + df["topology"]


# ------------------------------------------------------------------ figures
def fig_coverage(camp: Campaign, ct: pd.DataFrame) -> go.Figure:
    pc = camp.plan_cases.copy()
    pc["config"] = _config(pc)
    pc["col"] = "n=" + pc["n_nodes"].astype(str) + " b=" + pc["batch"]
    done = camp.trials[camp.trials["status"] == "complete"].groupby("case_id").size()
    err = camp.trials[camp.trials["status"] == "error"].groupby("case_id").size()
    pruned = camp.pruned.set_index("case_id")["reason"] if len(camp.pruned) else pd.Series(dtype=str)
    comp = camp.comparable.set_index("case_id")["comparability"] if len(camp.comparable) else pd.Series(dtype=str)
    pc["trials"] = pc["case_id"].map(done).fillna(0).astype(int)
    pc["errors"] = pc["case_id"].map(err).fillna(0).astype(int)
    pc["pruned"] = pc["case_id"].map(pruned)
    pc["comp"] = pc["case_id"].map(comp)

    def mark(r):
        if isinstance(r["pruned"], str) and not r["pruned"].startswith("too_slow:"):
            return "skip"
        t = str(r["trials"]) if r["trials"] else ""
        if r["comp"] == "iter_mismatch":
            t += "M"
        if r["errors"] or r["comp"] == "error":
            t += "E"
        if isinstance(r["pruned"], str):
            t += "*"
        return t

    pc["mark"] = pc.apply(mark, axis=1)
    pc["z"] = np.where(pc["mark"] == "skip", -1, pc["trials"])
    n_order = sorted(pc["n_nodes"].unique())
    b_order = [b for b in BATCH_ORDER if b in set(pc["batch"])]
    cols = [f"n={n} b={b}" for n in n_order for b in b_order]
    rows = sorted(pc["config"].unique())
    z = pc.pivot(index="config", columns="col", values="z").reindex(index=rows, columns=cols)
    text = pc.pivot(index="config", columns="col", values="mark").reindex(index=rows, columns=cols)
    zmax = max(int(np.nanmax(z.to_numpy())) if np.isfinite(np.nanmax(z.to_numpy())) else 1, 3)
    fig = go.Figure(go.Heatmap(
        z=z.to_numpy(), x=cols, y=rows, text=text.fillna("").to_numpy(), texttemplate="%{text}",
        textfont={"size": 8}, zmin=-1, zmax=zmax, xgap=1, ygap=1,
        colorscale=[[0, "#f5b7b1"], [0.5 / (zmax + 1), "#f5b7b1"], [0.5 / (zmax + 1), "#fdfefe"],
                    [1.5 / (zmax + 1), "#d6eaf8"], [1, "#1b4f72"]],
        colorbar={"title": "trials"},
        hovertemplate="%{y}<br>%{x}<br>trials: %{z}<br>%{text}<extra></extra>"))
    fig.update_layout(title="Search-space coverage: completed trials per case<br><sup>blank = not in plan (over cost "
                            "budget) &middot; red = skipped (dominated / crashed) &middot; * = slow boundary case &middot;"
                            " M = iteration mismatch &middot; E = error</sup>",
                      height=max(400, 16 * len(rows) + 200), xaxis={"tickangle": -60, "tickfont": {"size": 9}},
                      yaxis={"tickfont": {"size": 9}, "autorange": "reversed"}, margin={"l": 280})
    return fig


def fig_pass_progress(camp: Campaign) -> go.Figure:
    eligible = len(camp.plan_cases) - (camp.pruned["reason"].str.startswith(("dominated", "too_slow_or")).sum()
                                       if len(camp.pruned) else 0)
    per_pass = camp.trials.groupby("pass_idx").size()
    fig = go.Figure(go.Bar(x=[f"pass {p + 1}" for p in per_pass.index], y=100 * per_pass / max(eligible, 1),
                           text=[f"{v}/{eligible}" for v in per_pass.to_numpy()], textposition="auto"))
    fig.update_layout(title="Progress per pass (% of eligible cases)", yaxis={"range": [0, 100], "title": "%"},
                      height=280)
    return fig


def fig_verdicts(ct: pd.DataFrame) -> go.Figure:
    c = ct.copy()
    c["group"] = np.where(c["symmetric"], "sym", "asym") + " " + c["calc"]
    c.loc[c["comparability"] != "comparable", "verdict"] = c["comparability"].map(
        {"iter_mismatch": "iter mismatch (separate)", "error": "error", "unvalidated": "unvalidated"})
    order = stats.VERDICT_ORDER + ["iter mismatch (separate)", "error", "unvalidated"]
    colors = stats.VERDICT_COLOR | {"iter mismatch (separate)": "#8e44ad", "unvalidated": "#d5d8dc"}
    cnt = c.groupby(["group", "verdict"]).size().unstack(fill_value=0)
    fig = go.Figure()
    for v in order:
        if v in cnt:
            fig.add_bar(name=v, x=cnt.index, y=cnt[v], marker_color=colors.get(v))
    fig.update_layout(barmode="stack", title="Case verdicts per symmetry and calculation type", height=380,
                      yaxis_title="cases")
    return fig


def fig_box(ct: pd.DataFrame, dim: str, margin: float) -> go.Figure:
    """Box (distribution over cases) + every case as a point (hover = case details)."""
    c = ct[(ct["comparability"] == "comparable") & ct["ratio"].notna()].copy()
    c["pct"] = PCT(c["ratio"])
    c["x"] = (c["calc"] + "." + c["method"]) if dim == "method" else c[dim].astype(str)
    order = sorted(c["x"].unique(), key=lambda v: (BATCH_ORDER.index(v) if v in BATCH_ORDER else 99,
                                                   int(v) if v.isdigit() else 0, v))
    fig = go.Figure()
    for sym, name, color in ((False, "asym", "#c0392b"), (True, "sym", "#2471a3")):
        g = c[c["symmetric"] == sym]
        if g.empty:
            continue
        fig.add_box(x=g["x"], y=g["pct"], name=name, marker_color=color, boxpoints="all", jitter=0.4, pointpos=0,
                    marker={"size": 4, "opacity": 0.6}, line={"width": 1},
                    customdata=np.stack([g["label"], g["verdict"], g["trials"],
                                         PCT(g["ci90_lo"]).round(2), PCT(g["ci90_hi"]).round(2)], axis=-1),
                    hovertemplate="%{customdata[0]}<br>%{y:.2f}% [90% CI %{customdata[3]}, %{customdata[4]}]"
                                  "<br>%{customdata[1]}, trials=%{customdata[2]}<extra></extra>")
    for y in (-100 * margin, 0, 100 * margin):
        fig.add_hline(y=y, line={"dash": "dot" if y else "solid", "color": "#555", "width": 1})
    fig.update_layout(boxmode="group", title=f"Per-case runtime change branch vs main by {dim} "
                      f"(points = cases; dotted = ±{100 * margin:g}% margin; < 0 = branch faster)",
                      yaxis_title="% change (geometric mean over trials)", height=430,
                      xaxis={"categoryorder": "array", "categoryarray": order})
    return fig


def fig_ratio_vs_work(ct: pd.DataFrame, margin: float) -> go.Figure:
    c = ct[(ct["comparability"] == "comparable") & ct["ratio"].notna()].copy()
    c["work"] = c["n_nodes"] * c["scenarios"].clip(lower=1)
    c["pct"] = PCT(c["ratio"])
    fig = make_subplots(rows=1, cols=3, shared_yaxes=True, subplot_titles=["pf", "se", "sc"])
    for i, calc in enumerate(["pf", "se", "sc"], start=1):
        for sym, name, color in ((False, "asym", "#c0392b"), (True, "sym", "#2471a3")):
            g = c[(c["calc"] == calc) & (c["symmetric"] == sym)]
            if g.empty:
                continue
            fig.add_scatter(x=g["work"], y=g["pct"], mode="markers", name=name, legendgroup=name, showlegend=i == 1,
                            marker={"color": color, "size": 6, "opacity": 0.7,
                                    "symbol": g["topology"].map({"radial": "circle", "light": "diamond",
                                                                 "heavy": "square"})},
                            error_y={"type": "data", "symmetric": False, "array": PCT(g["ci90_hi"]) - g["pct"],
                                     "arrayminus": g["pct"] - PCT(g["ci90_lo"]), "thickness": 0.6, "width": 0},
                            text=g["label"], hovertemplate="%{text}<br>%{y:.2f}%<extra></extra>", row=1, col=i)
        for y in (-100 * margin, 100 * margin):
            fig.add_hline(y=y, line={"dash": "dot", "color": "#555", "width": 1}, row=1, col=i)
    fig.update_xaxes(type="log", title="work = n_nodes x max(scenarios, 1)")
    fig.update_yaxes(title="% change", col=1)
    fig.update_layout(title="Does the difference grow with problem size? (circle radial, diamond light, square "
                            "heavy; bars = 90% CI)", height=460)
    return fig


def fig_forest(ct: pd.DataFrame, sym: bool, margin: float) -> go.Figure:
    c = ct[(ct["comparability"] == "comparable") & ct["ratio"].notna() & (ct["symmetric"] == sym)].copy()
    c = c.sort_values("ratio")
    c["pct"] = PCT(c["ratio"])
    lo = PCT(c["ci90_lo"]).fillna(c["pct"])
    hi = PCT(c["ci90_hi"]).fillna(c["pct"])
    fig = go.Figure(go.Scatter(
        x=c["pct"], y=c["label"], mode="markers",
        marker={"color": c["verdict"].map(stats.VERDICT_COLOR), "size": 5},
        error_x={"type": "data", "symmetric": False, "array": hi - c["pct"], "arrayminus": c["pct"] - lo,
                 "thickness": 1, "width": 0},
        customdata=np.stack([c["verdict"], c["trials"], c["level"]], axis=-1),
        hovertemplate="%{y}<br>%{x:.2f}%<br>%{customdata[0]} (trials=%{customdata[1]}, %{customdata[2]}-level)"
                      "<extra></extra>"))
    for x in (-100 * margin, 0, 100 * margin):
        fig.add_vline(x=x, line={"dash": "dot" if x else "solid", "color": "#555", "width": 1})
    fig.update_layout(title=f"Forest plot, {'symmetric' if sym else 'asymmetric'} cases: % change with 90% CI "
                            "(colour = verdict)", height=max(300, 11 * len(c) + 120),
                      yaxis={"tickfont": {"size": 8}}, xaxis_title="% change (branch vs main)", margin={"l": 330})
    return fig


def fig_scaling(pts: pd.DataFrame, coef: pd.DataFrame) -> go.Figure:
    """Measured median calc time vs scenarios per grid size, both variants, with the fitted model; dropdown per
    configuration."""
    fig = go.Figure()
    configs = [c for c in coef["config"] if not str(c).startswith("init ")]
    buttons, idx = [], 0
    vis_map = {}
    for config in configs:
        g = pts[pts["config"] == config]
        row = coef[coef["config"] == config].iloc[0]
        start = idx
        for (n, v), gv in g.groupby(["n_nodes", "variant"]):
            dash = "solid" if v == "main" else "dash"
            color = {"main": "#2471a3", "branch": "#c0392b"}[v]
            gv = gv.sort_values("scenarios")
            fig.add_scatter(x=gv["scenarios"], y=gv["calc_wall"], mode="markers", name=f"{v} n={n}",
                            marker={"color": color, "size": 7, "symbol": "circle" if v == "main" else "x"},
                            visible=False, legendgroup=f"{v}{n}")
            s = np.logspace(0, np.log10(max(gv["scenarios"].max(), 1)), 20)
            fig.add_scatter(x=s, y=scaling.curve(row, v, n, s), mode="lines", line={"color": color, "dash": dash,
                            "width": 1}, name=f"fit {v} n={n}", visible=False, showlegend=False,
                            legendgroup=f"{v}{n}", hoverinfo="skip")
            idx += 2
        vis_map[config] = (start, idx)
    for config, (a, b) in vis_map.items():
        vis = [a <= i < b for i in range(idx)]
        buttons.append({"label": config, "method": "update", "args": [{"visible": vis}, {"title": f"Scaling: {config}"}]})
    if vis_map:
        a, b = next(iter(vis_map.values()))
        for i in range(a, b):
            fig.data[i].visible = True
    fig.update_layout(updatemenus=[{"buttons": buttons, "x": 1.0, "y": 1.12, "xanchor": "right", "yanchor": "bottom"}]
                      if buttons else [], margin={"t": 110},
                      title=f"Scaling: {configs[0] if configs else '(no batch data yet)'} (pick a configuration on the "
                            "right; markers = measured median, lines = fitted model)", height=560,
                      xaxis={"type": "log", "title": "scenarios"}, yaxis={"type": "log", "title": "calc time [s]"})
    return fig


def fig_noise(tr: pd.DataFrame, reps: pd.DataFrame, ct: pd.DataFrame) -> go.Figure:
    sym = ct.set_index("case_id")["symmetric"] if len(ct) else pd.Series(dtype=bool)
    t = tr.copy()
    t["sym"] = t["case_id"].map(sym).map({True: "sym", False: "asym"})
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.08,
                        subplot_titles=["per-trial % change over time (paired design should keep this flat)",
                                        "effective clock per rep [GHz] (drops = descheduled / throttled; red = flagged"
                                        " noisy)"])
    for name, color in (("asym", "#c0392b"), ("sym", "#2471a3")):
        g = t[t["sym"] == name]
        fig.add_scatter(x=g["started"], y=100 * (np.exp(g["log_ratio"]) - 1), mode="markers", name=name,
                        marker={"size": 3, "color": color, "opacity": 0.5}, text=g["case_id"], row=1, col=1)
    r = reps.dropna(subset=["ghz"])
    if len(r) > 20000:
        r = r.sample(20000, random_state=0)
    fig.add_scatter(x=r["started"], y=r["ghz"], mode="markers", name="rep clock",
                    marker={"size": 2, "color": np.where(r["noisy"], "#e74c3c", "#7f8c8d"), "opacity": 0.5},
                    row=2, col=1)
    fig.update_yaxes(title="%", range=[-30, 30], row=1, col=1)
    fig.update_yaxes(title="GHz", row=2, col=1)
    fig.update_layout(height=560, title="Noise diagnostics")
    return fig


# ------------------------------------------------------------------ report
CSS = """body{font:14px system-ui,sans-serif;margin:1.5em auto;max-width:1500px;padding:0 1em;color:#222}
h1{margin-bottom:0}h2{border-bottom:2px solid #ddd;padding-bottom:4px;margin-top:2em}
.tbl{border-collapse:collapse;font-size:12px}.tbl td,.tbl th{border-bottom:1px solid #e5e5e5;padding:2px 8px;
text-align:right}.tbl th{background:#f4f6f7;position:sticky;top:0}.small{color:#666;font-size:12px}
.kpi{display:inline-block;margin:0 1.5em 0.5em 0}.kpi b{font-size:20px;display:block}
details{margin:0.5em 0}summary{cursor:pointer;font-weight:600}"""


def build_report(campaign: str, s: stats.Settings, out: Path | None = None) -> Path:
    camp = load(campaign)
    suffix = "" if s.metric == "t" else "-cycles"  # the wall-time report is the default one
    out_dir = paths.RESULTS / campaign / f"analysis{suffix}"
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out or (paths.RESULTS / campaign / f"report{suffix}.html")

    ct, tr, reps = stats.case_table(camp, s) if len(camp.reps) else (pd.DataFrame(), pd.DataFrame(), camp.reps)
    first = [True]
    parts: list[str] = []
    builds = camp.meta.get("builds", {})
    btxt = " &middot; ".join(f"{v}: <code>{b.get('sha', '')[:10]}</code> {html.escape(b.get('subject', ''))}"
                             for v, b in builds.items())
    gen = dt.datetime.now().isoformat(timespec="seconds")
    n_trials = int((camp.trials["status"] == "complete").sum()) if len(camp.trials) else 0
    parts.append(f"<h1>pgmbench report: {html.escape(campaign)}</h1><p class=small>generated {gen} &middot; "
                 f"plan <b>{html.escape(str(camp.meta.get('plan', {}).get('plan', {}).get('name')))}</b> &middot; {btxt}"
                 f"<br>metric: <b>{'wall time' if s.metric == 't' else 'CPU cycles'}</b> &middot; margin ±{100 * s.margin:g}% "
                 f"&middot; noisy reps {'excluded' if s.drop_noisy else 'kept'} (clock < {s.noise_ghz_frac:g} x case "
                 f"median) &middot; trials need ≥ {stats.MIN_TRIALS} for trial-level CIs</p>")

    kpis = {"cases in plan": len(camp.plan_cases), "cases measured": int(camp.trials["case_id"].nunique()) if n_trials else 0,
            "completed trials": n_trials, "timed reps": len(camp.reps),
            "noisy reps": f"{100 * reps['noisy'].mean():.1f}%" if "noisy" in reps and len(reps) else "-",
            "sessions": len(camp.sessions)}
    parts.append("".join(f"<div class=kpi><b>{v}</b>{k}</div>" for k, v in kpis.items()))

    parts.append("""<h2>Hypotheses and decision rule</h2><p>Per case, the paired per-trial log-ratio
    ln(branch/main) is averaged over trials (geometric mean ratio) and a 90% t-CI is formed; this equals
    one-sided tests at α = 0.05. Verdicts: <b>regression</b> (CI entirely above 1+δ: branch slower by more than the
    margin) &middot; <b>improvement</b> (CI entirely below 1−δ) &middot; <b>equivalent</b> (CI inside ±δ, TOST)
    &middot; <b>possible regression / improvement</b> (significant, but the CI crosses the margin) &middot;
    <b>inconclusive</b> (more trials needed). Only cases with identical iteration counts in both builds
    (<i>comparable</i>) enter the comparisons; iteration mismatches are reported separately. p-values are
    BH-adjusted across cases (q columns in the CSV).</p>""")

    parts.append("<h2>Progress</h2>")
    if len(camp.trials):
        parts.append(_fig_html(fig_pass_progress(camp), first))
    parts.append(_fig_html(fig_coverage(camp, ct), first))

    if not ct.empty:
        parts.append("<h2>Verdicts</h2>")
        parts.append(_fig_html(fig_verdicts(ct), first))
        dims = stats.dimension_table(ct, s)
        parts.append("<h3>Aggregates per dimension (cases as units, comparable cases only)</h3>")
        show = dims[["dimension", "value", "cases", "ratio", "ci90_lo", "ci90_hi", "verdict"]
                    + [c for c in dims.columns if c.startswith("#")]] if not dims.empty else dims
        parts.append(_table(show))

        parts.append("<h2>Distributions per dimension</h2>")
        for dim in ("method", "topology", "n_nodes", "batch"):
            parts.append(_fig_html(fig_box(ct, dim, s.margin), first))
        parts.append(_fig_html(fig_ratio_vs_work(ct, s.margin), first))

        eff = stats.effects_model(ct)
        parts.append("<h3>Which dimension drives the difference? (weighted least squares on per-case log-ratios, "
                     "main effects, separately for sym and asym)</h3>")
        parts.append("<p class=small>Effects are % change of the branch/main ratio relative to the reference "
                     "level (intercept = reference: first method/topology alphabetically at n=1, s=0); "
                     "log10 terms are per decade.</p>")
        parts.append(_table(eff))

        parts.append("<h2>Scaling model</h2><p class=small>" + html.escape(scaling.__doc__.strip().split("\n\n")[0])
                     + "</p>")
        coef, pts = scaling.fit_all(reps)
        if not coef.empty:
            parts.append(_fig_html(fig_scaling(pts, coef), first))
            rcols = ["config", "points"] + [c for c in coef.columns if c.endswith("_ratio") or c.startswith("ratio@")] \
                + ["rms_rel_err_main", "rms_rel_err_branch"]
            parts.append("<h3>Per-term ratios branch/main and predicted ratios</h3>")
            parts.append(_table(coef[[c for c in rcols if c in coef.columns]]))
            coef.to_csv(out_dir / "scaling.csv", index=False)
        else:
            parts.append("<p><i>not enough batch cases measured yet</i></p>")

        parts.append("<h2>Per-case results</h2>")
        for sym in (False, True):
            parts.append(_fig_html(fig_forest(ct, sym, s.margin), first))
        cols = ["case_id", "verdict", "ratio", "ci90_lo", "ci90_hi", "trials", "level", "q_regression",
                "q_improvement", "main_s", "branch_s", "noisy_frac", "comparability"]
        notable = ct[~ct["verdict"].isin(["equivalent"])].sort_values("ratio", ascending=False)
        parts.append("<details><summary>Non-equivalent cases (sorted, slowest branch first)</summary>"
                     + _table(notable[[c for c in cols if c in ct.columns]]) + "</details>")

        mm = ct[ct["comparability"] == "iter_mismatch"]
        parts.append(f"<h2>Iteration mismatches (analysed separately: {len(mm)} cases)</h2>")
        if len(mm):
            v = camp.validation.pivot(index="case_id", columns="variant", values=["max_iter", "sample_iters"])
            v.columns = [f"{a}_{b}" for a, b in v.columns]
            mm = mm.join(v, on="case_id")
            parts.append(_table(mm[[c for c in ["case_id", "ratio", "ci90_lo", "ci90_hi", "verdict", "max_iter_main",
                                                 "max_iter_branch", "sample_iters_main", "sample_iters_branch"]
                                    if c in mm.columns]]))
            agg = stats.summarize(np.log(mm["ratio"].dropna().to_numpy()), s)
            parts.append(f"<p>Pooled over mismatch cases: ratio {agg.get('ratio', np.nan):.4f} "
                         f"[{agg.get('ci90_lo', np.nan):.4f}, {agg.get('ci90_hi', np.nan):.4f}] ({agg.get('verdict')})</p>")

        parts.append("<h2>Noise diagnostics</h2>")
        parts.append(_fig_html(fig_noise(tr, reps, ct), first))

        ct.to_csv(out_dir / "cases.csv", index=False)
        dims.to_csv(out_dir / "dimensions.csv", index=False)
        eff.to_csv(out_dir / "effects.csv", index=False)
        tr.to_csv(out_dir / "trials.csv", index=False)

    parts.append("<h2>Errors and skipped cases</h2>")
    errs = camp.trials[camp.trials["status"] != "complete"][["case_id", "pass_idx", "note"]] if len(camp.trials) else None
    parts.append(_table(errs))
    parts.append(_table(camp.pruned))
    parts.append("<h2>Sessions</h2>" + _table(camp.sessions.drop(columns=["host"], errors="ignore")))

    doc = (f"<!doctype html><html><head><meta charset=utf-8><title>pgmbench {html.escape(campaign)}</title>"
           f"<style>{CSS}</style></head><body>{''.join(parts)}</body></html>")
    tmp = out.with_suffix(".tmp")
    tmp.write_text(doc, encoding="utf-8")
    tmp.replace(out)  # atomic: the server never serves a half-written report
    return out
