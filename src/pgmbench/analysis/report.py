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
from pgmbench.analysis.load import Campaign, batch_order, load

PCT = lambda r: 100 * (r - 1)  # noqa: E731
METRIC_TEXT = {"wall": "wall-clock time of the Python API call (no logger registered)",
               "cycles": "process CPU time in TSC reference cycles (excludes time descheduled)",
               "core": "C++ core time from PGM's benchmark logger (excludes the Python wrapper)"}


def _fig_html(fig: go.Figure, first: list[bool]) -> str:
    inc = first[0]
    first[0] = False
    return fig.to_html(full_html=False, include_plotlyjs=inc, config={"displaylogo": False, "responsive": True})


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
    pc["col"] = "n=" + pc["n_nodes"].astype(str) + " b=" + pc["batch"]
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
    cols = [f"n={n} b={b}" for n in sorted(pc["n_nodes"].unique()) for b in batch_order(pc["batch"])]
    cols = [c for c in cols if c in set(pc["col"])]
    rows = sorted(pc["config"].unique())
    z = pc.pivot_table(index="config", columns="col", values="z", aggfunc="max").reindex(index=rows, columns=cols)
    text = pc.pivot_table(index="config", columns="col", values="mark", aggfunc="first").reindex(index=rows,
                                                                                                 columns=cols)
    zmax = max(3, int(np.nanmax(z.to_numpy())) if np.isfinite(np.nanmax(z.to_numpy())) else 3)
    lo = 0.5 / (zmax + 1)
    fig = go.Figure(go.Heatmap(
        z=z.to_numpy(), x=cols, y=rows, text=text.fillna("").to_numpy(), texttemplate="%{text}",
        textfont={"size": 8}, zmin=-1, zmax=zmax, xgap=1, ygap=1,
        colorscale=[[0, "#f5b7b1"], [lo, "#f5b7b1"], [lo, "#fdfefe"], [3 * lo, "#d6eaf8"], [1, "#1b4f72"]],
        colorbar={"title": "trials"}, hovertemplate="%{y}<br>%{x}<br>trials: %{z}<br>%{text}<extra></extra>"))
    fig.update_layout(title="Search-space coverage: completed trials per case<br><sup>blank = not in the campaign "
                            "(over cost budget) &middot; red = skipped (crashed / dominated by a too-slow case) &middot;"
                            " * = slow boundary case &middot; M = iteration/result mismatch &middot; E = error"
                            f" &middot; verdicts need ≥ {stats.MIN_TRIALS} trials</sup>",
                      height=max(400, 15 * len(rows) + 220), xaxis={"tickangle": -60, "tickfont": {"size": 9}},
                      yaxis={"tickfont": {"size": 9}, "autorange": "reversed"}, margin={"l": 300})
    return fig


def fig_pass_progress(camp: Campaign) -> go.Figure:
    skipped = int((~camp.pruned["reason"].str.startswith("too_slow:")).sum()) if len(camp.pruned) else 0
    eligible = max(len(camp.cases) - skipped, 1)
    per_pass = camp.trials.groupby("pass_idx").size()
    fig = go.Figure(go.Bar(x=[f"pass {p + 1}" for p in per_pass.index], y=100 * per_pass / eligible,
                           text=[f"{v}/{eligible}" for v in per_pass.to_numpy()], textposition="auto"))
    fig.update_layout(title="Progress per pass (% of non-skipped cases)", yaxis={"range": [0, 100], "title": "%"},
                      height=280)
    return fig


def fig_verdicts(ct: pd.DataFrame) -> go.Figure:
    c = ct.copy()
    c["group"] = np.where(c["symmetric"], "sym", "asym") + " " + np.where(c["batch"] == "init", "init", c["calc"])
    not_comp = c["comparability"] != "comparable"
    c.loc[not_comp, "verdict"] = c.loc[not_comp, "comparability"].map(
        {"iter_mismatch": "mismatch (separate)", "result_mismatch": "mismatch (separate)", "error": "error",
         "unvalidated": "unvalidated", "iter_unknown": "iterations unknown"})
    order = stats.VERDICT_ORDER + ["insufficient trials", "mismatch (separate)", "iterations unknown", "error",
                                   "unvalidated"]
    colors = stats.VERDICT_COLOR | {"mismatch (separate)": "#8e44ad", "unvalidated": "#eeeeee",
                                    "iterations unknown": "#5d6d7e"}
    cnt = c.groupby(["group", "verdict"]).size().unstack(fill_value=0)
    fig = go.Figure()
    for v in order:
        if v in cnt:
            fig.add_bar(name=v, x=cnt.index, y=cnt[v], marker_color=colors.get(v))
    fig.update_layout(barmode="stack", title="Case verdicts (BH-adjusted, FDR 5%) per symmetry and calculation type",
                      height=380, yaxis_title="cases")
    return fig


def fig_box(ct: pd.DataFrame, dim: str, margin: float) -> go.Figure:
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
    else:
        order = sorted(c["x"].unique())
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
    fig.update_layout(boxmode="group", title=f"Runtime change branch vs main by {dim}<br><sup>points = cases with ≥ "
                      f"{stats.MIN_TRIALS} trials; dotted = ±{100 * margin:g}% margin; < 0 = branch faster</sup>",
                      yaxis_title="% change (geometric mean over trials)", height=440,
                      xaxis={"categoryorder": "array", "categoryarray": order, "type": "category"})
    return fig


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
            fig.add_scatter(x=g["work"], y=g["pct"], mode="markers", name=name, legendgroup=name,
                            showlegend=i == 1,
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
    fig.update_layout(title="Does the difference grow with problem size?<br><sup>circle radial, diamond light, "
                            "square heavy; bars = 90% CI; see the trend table for the test</sup>", height=470)
    return fig


def fig_forest(ct: pd.DataFrame, sym: bool, margin: float) -> go.Figure:
    c = stats.usable(ct)
    c = c[c["symmetric"] == sym].sort_values("ratio").copy()
    c["pct"] = PCT(c["ratio"])
    lo, hi = PCT(c["ci90_lo"]).fillna(c["pct"]), PCT(c["ci90_hi"]).fillna(c["pct"])
    fig = go.Figure(go.Scatter(
        x=c["pct"], y=c["label"], mode="markers", marker={"color": c["verdict"].map(stats.VERDICT_COLOR), "size": 5},
        error_x={"type": "data", "symmetric": False, "array": hi - c["pct"], "arrayminus": c["pct"] - lo,
                 "thickness": 1, "width": 0},
        customdata=np.stack([c["verdict"], c["trials"]], axis=-1) if len(c) else None,
        hovertemplate="%{y}<br>%{x:.2f}%<br>%{customdata[0]} (trials=%{customdata[1]})<extra></extra>"))
    for x in (-100 * margin, 0, 100 * margin):
        fig.add_vline(x=x, line={"dash": "dot" if x else "solid", "color": "#555", "width": 1})
    fig.update_layout(title=f"Forest plot, {'symmetric' if sym else 'asymmetric'} cases (≥ {stats.MIN_TRIALS} trials):"
                            " % change with 90% CI, colour = verdict", height=max(300, 11 * len(c) + 140),
                      yaxis={"tickfont": {"size": 8}}, xaxis_title="% change (branch vs main)", margin={"l": 340})
    return fig


def fig_scaling(pts: pd.DataFrame, coef: pd.DataFrame, unit: str) -> go.Figure:
    """Median per measured (n, s) point vs scenarios, both variants, with the indicative fitted model."""
    fig = go.Figure()
    configs = list(coef["config"])
    buttons, idx, vis_map = [], 0, {}
    for config in configs:
        g = pts[pts["config"] == config]
        row = coef[coef["config"] == config].iloc[0]
        start = idx
        for (n, v), gv in g.groupby(["n_nodes", "variant"]):
            color = {"main": "#2471a3", "branch": "#c0392b"}[v]
            gv = gv.sort_values("scenarios")
            fig.add_scatter(x=gv["scenarios"], y=gv["value"], mode="markers", name=f"{v} n={n}", visible=False,
                            marker={"color": color, "size": 7, "symbol": "circle" if v == "main" else "x"},
                            legendgroup=f"{v}{n}")
            s = np.logspace(0, np.log10(max(gv["scenarios"].max(), 1)), 20)
            fig.add_scatter(x=s, y=scaling.curve(row, v, n, s), mode="lines", visible=False, showlegend=False,
                            line={"color": color, "dash": "solid" if v == "main" else "dash", "width": 1},
                            legendgroup=f"{v}{n}", hoverinfo="skip")
            idx += 2
        vis_map[config] = (start, idx)
    for config, (a, b) in vis_map.items():
        buttons.append({"label": config, "method": "update",
                        "args": [{"visible": [a <= i < b for i in range(idx)]}, {"title.text": f"Scaling: {config}"}]})
    if vis_map:
        a, b = next(iter(vis_map.values()))
        for i in range(a, b):
            fig.data[i].visible = True
    fig.update_layout(updatemenus=[{"buttons": buttons, "x": 1.0, "y": 1.12, "xanchor": "right", "yanchor": "bottom"}]
                      if buttons else [], margin={"t": 110}, height=560,
                      title=f"Scaling: {configs[0] if configs else '(not enough batch data yet)'}",
                      xaxis={"type": "log", "title": "scenarios"}, yaxis={"type": "log", "title": unit})
    return fig


def fig_noise(tr: pd.DataFrame, reps: pd.DataFrame, ct: pd.DataFrame, s: stats.Settings) -> go.Figure:
    sym = ct.set_index("case_id")["symmetric"] if len(ct) else pd.Series(dtype=bool)
    t = tr.copy()
    t["sym"] = t["case_id"].map(sym).map({True: "sym", False: "asym"})
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.1,
                        subplot_titles=["per-trial % change over time (the paired design should keep this flat)",
                                        f"scheduled fraction per rep ≥ {s.noise_min_rep_s * 1e3:g} ms (red = dropped as"
                                        " noisy)"])
    for name, color in (("asym", "#c0392b"), ("sym", "#2471a3")):
        g = t[t["sym"] == name]
        fig.add_scatter(x=g["started"], y=100 * (np.exp(g["log_ratio"]) - 1), mode="markers", name=name,
                        marker={"size": 3, "color": color, "opacity": 0.5}, text=g["case_id"], row=1, col=1)
    r = reps.dropna(subset=["sched_frac"]) if "sched_frac" in reps else reps.iloc[0:0]
    if len(r) > 20000:
        r = r.sample(20000, random_state=0)
    fig.add_scatter(x=r["started"], y=r["sched_frac"], mode="markers", name="scheduled fraction",
                    marker={"size": 3, "color": np.where(r["noisy"], "#e74c3c", "#7f8c8d"), "opacity": 0.6},
                    row=2, col=1)
    fig.update_yaxes(title="%", range=[-30, 30], row=1, col=1)
    fig.update_yaxes(title="fraction", row=2, col=1)
    fig.update_layout(height=580, title="Noise diagnostics")
    return fig


def aa_summary(ct: pd.DataFrame, s: stats.Settings) -> pd.DataFrame:
    """A/A control: every significant verdict is a false discovery. Also reports the resolution: the 90% CI
    half-width per case, i.e. roughly the smallest effect the same design can resolve."""
    u = stats.usable(ct)
    if u.empty:
        return pd.DataFrame()
    u = u.assign(group=np.where(u["symmetric"], "sym", "asym") + " "
                 + np.where(u["batch"] == "init", "init", u["calc"]),
                 half=100 * (np.log(u["ci90_hi"]) - np.log(u["ci90_lo"])) / 2)
    sig = u["verdict"].isin(["regression", "possible regression", "improvement", "possible improvement"])
    rows = []
    for g, d in [("all", u)] + list(u.groupby("group")):
        m = sig.loc[d.index]
        rows.append({"group": g, "cases": len(d), "false_discoveries": int(m.sum()),
                     "false_disc_pct": 100 * m.mean(),
                     "equivalent_pct": 100 * (d["verdict"] == "equivalent").mean(),
                     "abs_pct_median": float(np.median(np.abs(PCT(d["ratio"])))),
                     "ci90_halfwidth_pct_median": float(d["half"].median()),
                     "ci90_halfwidth_pct_p90": float(d["half"].quantile(0.9))})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ report
CSS = """body{font:14px system-ui,sans-serif;margin:1.5em auto;max-width:1500px;padding:0 1em;color:#222}
h1{margin-bottom:0}h2{border-bottom:2px solid #ddd;padding-bottom:4px;margin-top:2em}
.tbl{border-collapse:collapse;font-size:12px}.tbl td,.tbl th{border-bottom:1px solid #e5e5e5;padding:2px 8px;
text-align:right}.tbl th{background:#f4f6f7;position:sticky;top:0}.small{color:#666;font-size:12px}
.kpi{display:inline-block;margin:0 1.5em 0.5em 0}.kpi b{font-size:20px;display:block}
.warn{background:#fef5e7;border-left:4px solid #e67e22;padding:6px 10px}
details{margin:0.5em 0}summary{cursor:pointer;font-weight:600}"""


def build_report(campaign: str, s: stats.Settings, out: Path | None = None) -> Path:
    camp = load(campaign)
    suffix = "" if s.metric == "wall" else f"-{s.metric}"
    out_dir = paths.RESULTS / campaign / f"analysis{suffix}"
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out or (paths.RESULTS / campaign / f"report{suffix}.html")

    ct, tr, reps = stats.case_table(camp, s)
    first = [True]
    parts: list[str] = []
    builds = camp.meta.get("builds", {})
    btxt = " &middot; ".join(f"{v}: <code>{b.get('sha', '')[:10]}</code> {html.escape(b.get('subject', ''))}"
                             for v, b in builds.items())
    gen = dt.datetime.now().isoformat(timespec="seconds")
    n_trials = int((camp.trials["status"] == "complete").sum()) if len(camp.trials) else 0
    parts.append(f"<h1>pgmbench report: {html.escape(campaign)}</h1><p class=small>generated {gen} &middot; plan "
                 f"<b>{html.escape(str(camp.meta.get('plan', {}).get('plan', {}).get('name')))}</b> &middot; {btxt}"
                 f"<br>metric: <b>{METRIC_TEXT[s.metric]}</b> &middot; margin ±{100 * s.margin:g}% &middot; "
                 f"FDR {100 * s.alpha:g}% (BH) &middot; noisy reps {'dropped' if s.drop_noisy else 'kept'}</p>")
    is_aa = bool(camp.meta.get("plan", {}).get("plan", {}).get("aa", False))
    if is_aa:
        parts.append("<p class=warn><b>A/A control campaign</b>: both slots ran the <b>main</b> build (separate "
                     "processes; the second slot uses envs/main-aa, a byte-identical file copy). There is no true difference: every regression / improvement verdict "
                     "below is a false discovery, and the CI widths show the resolution of this setup. 'branch' "
                     "means the second slot.</p>")
    if camp.meta.get("harness") is None:
        parts.append("<p class=warn>This campaign was recorded by an older harness version (no worker code "
                     "fingerprint). Its SE inputs had a wrong source-sensor sign and its light topology differed.</p>")
    usable = stats.usable(ct)
    kpis = {"cases": len(camp.cases), "cases measured": int(camp.trials["case_id"].nunique()) if n_trials else 0,
            f"cases with ≥ {stats.MIN_TRIALS} trials": int((~ct["low_n"]).sum()) if len(ct) else 0,
            "comparable & usable": len(usable), "completed trials": n_trials,
            "reps (this metric)": len(reps), "dropped noisy": f"{100 * reps['noisy'].mean():.1f}%"
            if len(reps) and "noisy" in reps else "-", "sessions": len(camp.sessions)}
    parts.append("".join(f"<div class=kpi><b>{v}</b>{k}</div>" for k, v in kpis.items()))

    parts.append(f"""<h2>Hypotheses and decision rule</h2><p>Per case, the unit is the <b>trial</b>: the paired
    log-ratio ln(branch/main) of the medians of its interleaved reps. Over the trials of a case, one-sided t-tests
    give p-values for <b>H_reg</b> (branch slower), <b>H_imp</b> (branch faster) and <b>H_equiv</b> (|change| &lt; δ,
    TOST). These are Benjamini-Hochberg adjusted across all trial-level cases of the same comparability class
    (false discovery rate {100 * s.alpha:g}% per hypothesis family). Verdicts, in this order:
    <b>equivalent</b> (significant TOST and the 90% CI inside ±δ, even if a tiny difference is also significant)
    &middot; <b>regression</b> / <b>improvement</b> (significant and the 90% CI beyond ±δ) &middot; <b>possible
    regression / improvement</b> (significant, CI reaches inside ±δ) &middot; <b>equivalent</b> (significant TOST)
    &middot; <b>inconclusive</b>. The same decision is made per dimension row, with cases as units and BH across
    the rows. Cases with fewer than {stats.MIN_TRIALS}
    trials get <b>insufficient trials</b> and are excluded from aggregates, models and plots. Only cases with identical
    iteration counts (batch max and every checked scenario) and identical results (relative difference of mean u_pu
    ≤ 1e-6) in both builds are <i>comparable</i>; mismatches are listed separately.</p>""")

    parts.append("<h2>Progress</h2>")
    if len(camp.trials):
        parts.append(_fig_html(fig_pass_progress(camp), first))
    parts.append(_fig_html(fig_coverage(camp), first))

    if not ct.empty:
        parts.append("<h2>Verdicts</h2>")
        parts.append(_fig_html(fig_verdicts(ct), first))
        if is_aa:
            aa = aa_summary(ct, s)
            parts.append("<h3>A/A false discoveries and resolution</h3><p class=small>With BH at "
                         f"FDR {100 * s.alpha:g}% per family (regression, improvement) and no true effect, the "
                         f"expected share of significant cases is at most about {200 * s.alpha:g}% (typically far "
                         "less). A clearly higher share means the "
                         "noise model is wrong (e.g. the slots are not exchangeable). The CI half-width is about the "
                         "smallest effect the same design resolves per case; effects in a real A/B run below "
                         "it are not resolvable.</p>")
            parts.append(_table(aa, "{:.3g}"))
            aa.to_csv(out_dir / "aa_summary.csv", index=False)
        dims = stats.dimension_table(ct, s)
        parts.append("<h3>H_reg / H_imp / H_equiv per dimension</h3><p class=small>Cases as units "
                     f"(comparable, ≥ {stats.MIN_TRIALS} trials): geometric mean ratio with 90% CI across cases, "
                     "one-sided tests, BH across the rows, verdict as for cases. The population is the set of "
                     "measured cases of this design, not all possible grids. A mean close to 1 can hide opposite "
                     "effects in sub-groups: read the per-case verdict counts (#...) alongside.</p>")
        parts.append(_table(dims))

        if len(usable):
            parts.append("<h2>Distributions per dimension</h2>")
            for dim in ("method", "topology", "n_nodes", "batch", "load_scale"):
                parts.append(_fig_html(fig_box(ct, dim, s.margin), first))
            parts.append(_fig_html(fig_ratio_vs_work(ct, s.margin), first))

            eff = stats.effects_model(ct)
            parts.append("<h3>Which dimension drives the difference?</h3><p class=small>OLS of per-case log-ratios "
                         "on the case dimensions (main effects), separately for sym and asym, HC1-robust 95% CIs, "
                         "cases equally weighted. Effects are % change of the branch/main ratio relative to the "
                         "reference level; log terms are per decade (n, s) or per doubling (load).</p>")
            parts.append(_table(eff))
            eff.to_csv(out_dir / "effects.csv", index=False)

            parts.append("<h2>Scaling</h2>")
            trn = scaling.trend(tr, ct[~ct["low_n"]])
            parts.append("<h3>Effect-size trend per configuration</h3><p class=small>Regression of per-trial "
                         "log-ratios on log10(n_nodes) and log10(scenarios), standard errors clustered by case. "
                         "Slopes: % change of the branch/main ratio per decade. Interpolation only.</p>")
            parts.append(_table(trn))
            trn.to_csv(out_dir / "scaling_trend.csv", index=False)
            coef, pts = scaling.fit_all(reps, ct, s.column)
            parts.append("<h3>Absolute cost model (indicative)</h3><p class=small>"
                         + html.escape(scaling.__doc__.split("2. ")[1].split("Only comparable")[0].strip()) + "</p>")
            if not coef.empty:
                unit = "CPU cycles" if s.metric == "cycles" else "seconds"
                parts.append(_fig_html(fig_scaling(pts, coef, unit), first))
                rc = ["config", "points"] + [c for c in coef.columns if c.endswith("_ratio") or c.startswith("ratio@")] \
                    + ["rms_rel_err_main", "rms_rel_err_branch"]
                parts.append(_table(coef[[c for c in rc if c in coef.columns]]))
                coef.to_csv(out_dir / "scaling_fit.csv", index=False)
            else:
                parts.append("<p><i>not enough batch cases measured yet</i></p>")

            parts.append("<h2>Per-case results</h2>")
            for sym in (False, True):
                parts.append(_fig_html(fig_forest(ct, sym, s.margin), first))

        cols = ["case_id", "verdict", "ratio", "ci90_lo", "ci90_hi", "trials", "q_regression", "q_improvement",
                "q_equivalence", "main_s", "branch_s", "noisy_frac", "comparability", "iter_check"]
        notable = ct[ct["verdict"].isin(["regression", "possible regression", "improvement",
                                         "possible improvement"])].sort_values("ratio", ascending=False)
        parts.append(f"<details><summary>Significant cases ({len(notable)}), slowest branch first</summary>"
                     + _table(notable[[c for c in cols if c in ct.columns]]) + "</details>")

        mm = ct[ct["comparability"].isin(["iter_mismatch", "result_mismatch"])]
        parts.append(f"<h2>Iteration / result mismatches ({len(mm)} cases, analysed separately)</h2>")
        if len(mm):
            v = camp.validation.pivot(index="case_id", columns="variant", values=["max_iter", "sample_iters"])
            v.columns = [f"{a}_{b}" for a, b in v.columns]
            mm = mm.join(v, on="case_id")
            parts.append(_table(mm[[c for c in ["case_id", "comparability", "ratio", "ci90_lo", "ci90_hi", "trials",
                                                 "result_max_rel_diff", "max_iter_main", "max_iter_branch",
                                                 "sample_iters_main", "sample_iters_branch"] if c in mm.columns]]))

        parts.append("<h2>Noise diagnostics</h2>")
        parts.append(_fig_html(fig_noise(tr, reps, ct, s), first))

        ct.to_csv(out_dir / "cases.csv", index=False)
        dims.to_csv(out_dir / "dimensions.csv", index=False)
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
