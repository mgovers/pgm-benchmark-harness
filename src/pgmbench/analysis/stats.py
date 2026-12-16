# SPDX-FileCopyrightText: Martijn Govers <martygovers@hotmail.com>
#
# SPDX-License-Identifier: MPL-2.0

"""Paired A/B statistics.

Unit of analysis
----------------
A *trial* (one case in one pass) contains interleaved ABBA repetitions of both variants, measured within
seconds of each other on the same pinned core. Its paired log-ratio

    r = ln( median_reps(branch) / median_reps(main) )

cancels most slow drift and background load. Trials of the same case are spread over the night(s) and are the
replicates. Reps inside one trial are NOT independent replicates, so a case gets a verdict only once it has
at least ``MIN_TRIALS`` trials. Below that it is reported as ``insufficient trials`` with a point estimate
only, and it is excluded from every aggregate, model and plot of verdicts.

Hypotheses per case (margin delta, e.g. 2%), one-sided t-tests on the trial log-ratios:

* H_reg:   the branch is slower    (mean log-ratio > 0)
* H_imp:   the branch is faster    (mean log-ratio < 0)
* H_equiv: |change| < delta        (TOST)

p-values are Benjamini-Hochberg adjusted within the family of trial-level cases of the same comparability
class, controlling the false discovery rate at alpha (0.05) across the many cases. Verdicts:

* ``regression`` / ``improvement``: BH-significant AND the 90% CI lies entirely beyond the margin
* ``possible regression`` / ``possible improvement``: BH-significant, but the CI reaches inside the margin
* ``equivalent``: BH-significant TOST
* ``inconclusive``: none of the above (more trials needed, or a true effect close to the margin)

The 90% CI shown for magnitude is not multiplicity-adjusted.

Noise screening
---------------
``QueryProcessCycleTime`` counts at the constant TSC rate while the process runs, so for a rep of at least
``noise_min_rep_s`` the *scheduled fraction* cycles / (wall x TSC rate) shows time lost to being
descheduled. Reps below ``noise_sched_frac`` are dropped. It cannot see contention that does not
deschedule the process (e.g. a busy SMT sibling, memory bandwidth); the paired design and trial-level
replication are the defence against that. Sub-``noise_min_rep_s`` reps are never screened (the cycle
counter is too coarse there).

File copies (copy rotation)
---------------------------
Each separate file copy of a build carries its own persistent timing offset (layout / physical page placement of
the shared library; up to ~2% on cheap cases). With one env per slot that offset is a fixed slot bias, common to
every case: it is in no SE. With ``copies = k`` (plan.Plan.copy_schedule) every slot's trials cycle over k copies,
balanced per case, with shifts that differ between cases. What that means for the uncertainty:

* per case, the trial-to-trial spread of the log-ratio now includes the copy offsets (trials on different copies
  differ by them), so the per-case SE covers the copy-to-copy variation *within* the k copies;
* not the mean offset of a slot's k copies: a draw with variance sigma_c^2 / k (sigma_c = copy-to-copy SD), common
  to every case of the campaign. ``copy_offsets`` estimates sigma_c per slot; ``copy_bias_var`` turns it into that
  common variance for a comparison, which the cross-case aggregates (``dimension_table``, ``aa_bias``, the gate's
  rows) add to their SE. Slots sharing a pool (main and the control) average over the same copies, so in their A/A
  ratio the pool mean cancels (variance 0 when balanced). Per-case CIs and verdicts do not add it (a common offset
  of sigma_c * sqrt(2 / k) per comparison; read effects of that size on single cases with care);
* trial counts that are not a multiple of k (adaptive trials, error trials) weight the copies unevenly within a
  case; with random shifts that imbalance varies between cases and ends up in the cross-case spread;
* with ``copies = 1`` nothing changes (sigma_c is not estimable, nothing is added).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats

from pgmbench.analysis.load import topology_key
from pgmbench.plan import plan_from_raw

MIN_TRIALS = 3
VERDICT_ORDER = [
    "regression",
    "possible regression",
    "inconclusive",
    "equivalent",
    "possible improvement",
    "improvement",
]
VERDICT_COLOR = {
    "regression": "#c0392b",
    "possible regression": "#e67e22",
    "inconclusive": "#95a5a6",
    "equivalent": "#2e86c1",
    "possible improvement": "#58d68d",
    "improvement": "#1e8449",
    "insufficient trials": "#d5d8dc",
    "error": "#000000",
}


@dataclass
class Settings:
    metric: str = "wall"  # wall | cycles | core
    margin: float = 0.02
    alpha: float = 0.05
    noise_sched_frac: float = 0.9
    noise_min_rep_s: float = 0.02
    drop_noisy: bool = True
    # preliminary: cases enter aggregates, models and plots from 1 trial on (per-case tests still need
    # MIN_TRIALS). Descriptive only, written to report-prelim*.html.
    preliminary: bool = False
    # comparison (numerator slot, denominator slot): A/B = ("branch", "main"); internal A/A = ("control", "main")
    pair: tuple[str, str] = ("branch", "main")

    @property
    def plot_min_trials(self) -> int:
        return 1 if self.preliminary else MIN_TRIALS

    @property
    def column(self) -> str:
        return "cycles" if self.metric == "cycles" else "t"


def screen_noise(reps: pd.DataFrame, s: Settings) -> pd.DataFrame:
    reps = reps.copy()
    reps["sched_frac"] = np.nan
    reps["noisy"] = False
    wall = reps["t_wall"] if "t_wall" in reps else reps["t"]  # core reps: screen on their wall time
    if "cycles" in reps and reps["cycles"].notna().any():
        # eligibility is decided per trial from the pooled median wall time of both variants: a per-rep
        # threshold would screen only the slower variant of a case near the threshold and bias the ratio
        trial_wall = wall.groupby(reps["trial_id"]).transform("median")
        long = (trial_wall >= s.noise_min_rep_s) & reps["cycles"].notna() & (wall > 0)
        if long.sum() >= 10:
            # one pooled rate (the TSC rate is a machine constant), unless the slots count in different units:
            # Windows workers count TSC cycles (GHz), Linux (WSL) workers CPU nanoseconds (1e9/s) -> per slot
            r = reps.loc[long, "cycles"] / wall[long]
            rate = r.groupby(reps.loc[long, "variant"]).median()
            if len(rate) > 1 and rate.max() / rate.min() < 1.5:
                rate[:] = float(np.median(r))
            hz = reps["variant"].map(rate)
            reps.loc[long, "sched_frac"] = reps.loc[long, "cycles"] / (wall[long] * hz[long])
            reps["noisy"] = long & (reps["sched_frac"] < s.noise_sched_frac)
    ok = reps["error"].isna() & reps[s.column].notna() & (reps[s.column] > 0)
    reps["use"] = ok & (~reps["noisy"] if s.drop_noisy else True)
    return reps


def trial_ratios(reps: pd.DataFrame, s: Settings) -> pd.DataFrame:
    """One row per completed trial: per-variant median of the usable reps and the paired log-ratio."""
    num, den = s.pair
    empty = pd.DataFrame(columns=["trial_id", "case_id", "pass_idx", "main", "branch", "log_ratio", "started"])
    r = reps[reps["use"] & reps["variant"].isin(s.pair)]
    if r.empty:
        return empty
    med = r.pivot_table(index=["trial_id", "case_id", "pass_idx"], columns="variant", values=s.column, aggfunc="median")
    if not {num, den} <= set(med.columns):
        return empty
    # columns 'main' / 'branch' always mean denominator / numerator of the comparison
    med = med[[den, num]].dropna().reset_index().rename(columns={den: "main", num: "branch"})
    med.columns.name = None
    med["log_ratio"] = np.log(med["branch"] / med["main"])
    med["started"] = med["trial_id"].map(reps.groupby("trial_id")["started"].min())
    return med


def bh(p) -> np.ndarray:
    p = np.asarray(p, dtype=float)
    out = np.full_like(p, np.nan)
    ok = ~np.isnan(p)
    if ok.sum() == 0:
        return out
    pv = p[ok]
    order = np.argsort(pv)
    ranked = pv[order] * len(pv) / (np.arange(len(pv)) + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    q = np.empty_like(pv)
    q[order] = np.minimum(ranked, 1.0)
    out[ok] = q
    return out


def summarize(x, s: Settings, extra_var: float = 0.0) -> dict:
    """Mean of log-ratios with t-based 90% / 95% CIs and one-sided p-values (no verdict). `extra_var`: variance
    (log^2) of an offset common to all values, added to the SE^2 (cross-case aggregates: see copy_bias_var)."""
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    n = len(x)
    out: dict = {"n": n}
    if n == 0:
        return out
    m = float(np.mean(x))
    out["ratio"] = float(np.exp(m))
    out["median_ratio"] = float(np.exp(np.median(x)))
    if n < 2:
        return out
    d = np.log1p(s.margin)
    sd = float(np.std(x, ddof=1))
    se = max(float(np.sqrt(sd**2 / n + extra_var)), 1e-12)
    df = n - 1
    t90, t95 = stats.t.ppf(1 - s.alpha, df), stats.t.ppf(0.975, df)
    out.update(
        sd_pct=100 * sd,
        ci90_lo=float(np.exp(m - t90 * se)),
        ci90_hi=float(np.exp(m + t90 * se)),
        ci95_lo=float(np.exp(m - t95 * se)),
        ci95_hi=float(np.exp(m + t95 * se)),
        p_regression=float(stats.t.sf(m / se, df)),
        p_improvement=float(stats.t.cdf(m / se, df)),
        p_equivalence=float(max(stats.t.sf((m + d) / se, df), stats.t.cdf((m - d) / se, df))),
    )
    return out


def verdict(row, s: Settings) -> str:
    d = np.log1p(s.margin)
    if pd.isna(row.get("q_regression")):
        return "insufficient trials"
    lo, hi = np.log(row["ci90_lo"]), np.log(row["ci90_hi"])
    # a precise, tiny but significant difference is still practically equivalent: the CI decides first
    if row["q_equivalence"] < s.alpha and -d < lo and hi < d:
        return "equivalent"
    if row["q_regression"] < s.alpha:
        return "regression" if lo > d else "possible regression"
    if row["q_improvement"] < s.alpha:
        return "improvement" if hi < -d else "possible improvement"
    if row["q_equivalence"] < s.alpha:
        return "equivalent"
    return "inconclusive"


def case_table(camp, s: Settings) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Returns (per-case statistics, per-trial ratios, screened reps) for the selected metric."""
    src = camp.core if s.metric == "core" else camp.reps
    if src is None or len(src) == 0:
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame()
    reps = screen_noise(src, s)
    tr = trial_ratios(reps, s)
    rows = []
    for cid, g in tr.groupby("case_id"):
        res = summarize(g["log_ratio"].to_numpy(), s)
        res["trials"] = len(g)
        res["low_n"] = len(g) < MIN_TRIALS  # per-case hypothesis tests
        res["in_plots"] = len(g) >= s.plot_min_trials  # aggregates, models, plots
        rows.append({"case_id": cid, **res})
    ct = pd.DataFrame(rows)
    # with only single-trial cases summarize() returns no spread statistics: keep the schema stable anyway
    for col in (
        "ratio",
        "median_ratio",
        "sd_pct",
        "ci90_lo",
        "ci90_hi",
        "ci95_lo",
        "ci95_hi",
        "p_regression",
        "p_improvement",
        "p_equivalence",
    ):
        if col not in ct:
            ct[col] = np.nan
    if ct.empty:
        return ct, tr, reps
    dims = [
        "calc",
        "method",
        "symmetric",
        "topology",
        "n_nodes",
        "batch",
        "scenarios",
        "threading",
        "load_scale",
        "iterative",
    ]
    ct = ct.join(camp.cases.set_index("case_id")[dims], on="case_id")
    comp = camp.comparable.set_index("case_id") if len(camp.comparable) else pd.DataFrame()
    ct["comparability"] = ct["case_id"].map(comp["comparability"]) if "comparability" in comp else np.nan
    ct["comparability"] = ct["comparability"].fillna("unvalidated")
    for col in ("iter_check", "result_max_rel_diff"):
        ct[col] = ct["case_id"].map(comp[col]) if col in comp else np.nan
    ct["noisy_frac"] = ct["case_id"].map(reps.groupby("case_id")["noisy"].mean())
    medt = reps[reps["use"]].groupby(["case_id", "variant"])["t"].median().unstack()
    ct["main_s"] = ct["case_id"].map(medt.get(s.pair[1]))
    ct["branch_s"] = ct["case_id"].map(medt.get(s.pair[0]))

    # BH within each comparability class, over trial-level cases only
    for col in ("q_regression", "q_improvement", "q_equivalence"):
        ct[col] = np.nan
    eligible = ~ct["low_n"] & ct["p_regression"].notna() if "p_regression" in ct else pd.Series(False, ct.index)
    for idx in ct[eligible].groupby("comparability").groups.values():
        for p, qcol in (
            ("p_regression", "q_regression"),
            ("p_improvement", "q_improvement"),
            ("p_equivalence", "q_equivalence"),
        ):
            ct.loc[idx, qcol] = bh(ct.loc[idx, p].to_numpy())
    ct["verdict"] = ct.apply(lambda r: verdict(r, s), axis=1)
    ct["label"] = ct.apply(case_label, axis=1)
    return ct, tr, reps


def case_label(r) -> str:
    sym = "sym" if r["symmetric"] else "asym"
    extra = "" if r.get("load_scale", 1.0) == 1.0 else f" ls={r['load_scale']:g}"
    extra += "" if r.get("threading", -1) == -1 else f" thr={r['threading']}"
    return f"{r['calc']}.{r['method']} {sym} {r['topology']} n={r['n_nodes']} b={r['batch']}{extra}"


def usable(ct: pd.DataFrame) -> pd.DataFrame:
    """Cases that may enter comparisons: comparable and trial-level."""
    if ct.empty:
        return ct
    gate = ct["in_plots"] if "in_plots" in ct else ~ct["low_n"]
    return ct[(ct["comparability"] == "comparable") & gate & ct["ratio"].notna()]


def dimension_table(ct: pd.DataFrame, s: Settings, extra_var: float = 0.0) -> pd.DataFrame:
    """Aggregates with cases as units (comparable, trial-level). Model construction (init-only cases) is a
    different quantity and is aggregated separately. The cross-case geometric mean can hide opposite effects
    in sub-groups: always read it together with the verdict counts. `extra_var`: the comparison's common
    copy-offset variance (copy_bias_var), added to every row's SE^2."""
    c = usable(ct).copy()
    if c.empty:
        return pd.DataFrame()
    c["log_ratio"] = np.log(c["ratio"])
    c["sym"] = np.where(c["symmetric"], "sym", "asym")
    c["part"] = np.where(c["batch"] == "init", "init (model construction)", "calculation")
    # ordered categories: groupby lists radial first, then lightly / heavily meshed
    c["topology"] = pd.Categorical(c["topology"], sorted(c["topology"].unique(), key=topology_key), ordered=True)
    rows = []
    groups = [["part", "sym"]] + [
        ["part", "sym", d] for d in ("calc", "method", "topology", "n_nodes", "batch", "load_scale")
    ]
    for keys in groups:
        for vals, g in c.groupby(keys, observed=True):
            if vals[0].startswith("init") and keys[-1] in ("method", "batch", "load_scale"):
                continue
            res = summarize(g["log_ratio"].to_numpy(), s, extra_var)
            counts = g["verdict"].value_counts().to_dict()
            rows.append(
                {
                    "dimension": " x ".join(keys[1:]) or "sym",
                    "value": " / ".join(map(str, vals[1:])),
                    "part": vals[0],
                    "cases": len(g),
                    **{
                        k: v
                        for k, v in res.items()
                        if k
                        in ("ratio", "ci90_lo", "ci90_hi", "sd_pct", "p_regression", "p_improvement", "p_equivalence")
                    },
                    **{f"#{v}": counts.get(v, 0) for v in VERDICT_ORDER},
                }
            )
    out = pd.DataFrame(rows)
    # Per-dimension decision: one-sided tests over the cases of the row (population = the measured cases of
    # this design), BH across all rows. Rows overlap (each case appears once per dimension), so the BH
    # adjustment is approximate (positively dependent tests, for which BH remains valid).
    for p, q in (
        ("p_regression", "q_regression"),
        ("p_improvement", "q_improvement"),
        ("p_equivalence", "q_equivalence"),
    ):
        out[q] = bh(out[p].to_numpy()) if p in out else np.nan
    out["verdict"] = out.apply(lambda r: verdict(r, s) if r["cases"] >= MIN_TRIALS else "insufficient cases", axis=1)
    lead = [
        "dimension",
        "value",
        "part",
        "cases",
        "verdict",
        "ratio",
        "ci90_lo",
        "ci90_hi",
        "q_regression",
        "q_improvement",
        "q_equivalence",
        "sd_pct",
    ]
    return out[lead + [c for c in out.columns if c.startswith("#")]]


def effects_model(ct: pd.DataFrame) -> pd.DataFrame:
    """OLS of the per-case log-ratio on the case dimensions (main effects), separately for sym and asym, with
    heteroscedasticity-robust (HC1) standard errors. Cases are equally weighted (no single precise case can
    dominate). Calculation cases only (comparable, trial-level)."""
    c = usable(ct)
    c = c[c["batch"] != "init"]
    out = []
    for sym, g in c.groupby("symmetric"):
        cm = g["calc"] + "." + g["method"]
        cols = {
            "intercept": np.ones(len(g)),
            "log10(n_nodes)": np.log10(g["n_nodes"].to_numpy(float)),
            "log10(scenarios)": np.log10(g["scenarios"].clip(lower=1).to_numpy(float)),
            "log2(load_scale)": np.log2(g["load_scale"].to_numpy(float)),
        }
        for lvl in sorted(cm.unique())[1:]:
            cols[f"[{lvl}]"] = (cm == lvl).to_numpy(float)
        topos = sorted(g["topology"].unique(), key=topology_key)  # reference level: radial
        for lvl in topos[1:]:
            cols[f"[{lvl}]"] = (g["topology"] == lvl).to_numpy(float)
        cols = {k: v for k, v in cols.items() if k == "intercept" or np.ptp(v) > 0}
        X = np.column_stack(list(cols.values()))
        if len(g) < X.shape[1] + 5:
            continue
        y = np.log(g["ratio"].to_numpy())
        beta, *_ = np.linalg.lstsq(X, y, rcond=None)
        e = y - X @ beta
        n, k = X.shape
        xtx_inv = np.linalg.pinv(X.T @ X)
        cov = xtx_inv @ (X.T * e**2) @ X @ xtx_inv * n / max(n - k, 1)  # HC1
        bse = np.sqrt(np.clip(np.diag(cov), 0, None))
        tcrit = stats.t.ppf(0.975, max(n - k, 1))
        ref = f"{min(cm.unique())} / {topos[0]}"
        for name, b, se in zip(cols, beta, bse):
            out.append(
                {
                    "subset": "sym" if sym else "asym",
                    "term": name,
                    "effect_pct": 100 * (np.exp(b) - 1),
                    "ci95_lo_pct": 100 * (np.exp(b - tcrit * se) - 1),
                    "ci95_hi_pct": 100 * (np.exp(b + tcrit * se) - 1),
                    "cases": n,
                    "reference": ref,
                }
            )
    return pd.DataFrame(out)


# ---------------------------------------------------------------------------------- internal A/A and blinding
def slots_in(camp) -> list[str]:
    src = camp.reps
    return sorted(src["variant"].unique()) if src is not None and len(src) else []


def aa_bias(ct_aa: pd.DataFrame, s: Settings, extra_var: float = 0.0) -> dict:
    """On-the-fly bias check from the internal A/A comparison (control vs main, same build). Any systematic
    difference is a bias of the setup (slot, process, order), not of the code: it shows up as (a) a cross-case
    mean A/A ratio away from 1 and (b) more significant A/A verdicts than the FDR allows. `extra_var`: common
    copy-offset variance of the A/A comparison (copy_bias_var; 0 when control and main share their copies)."""
    c = ct_aa[~ct_aa["low_n"] & ct_aa["ratio"].notna()] if len(ct_aa) else ct_aa
    if c is None or len(c) < MIN_TRIALS:
        return {"cases": 0 if c is None else len(c), "status": "too few cases"}
    res = summarize(np.log(c["ratio"].to_numpy()), s, extra_var)
    sig = c["verdict"].isin(["regression", "possible regression", "improvement", "possible improvement"])
    flags, warnings = [], []
    d = np.log1p(s.margin / 2)  # half the margin: a setup bias this large would visibly shift A/B verdicts
    lo, hi = res.get("ci90_lo", 1), res.get("ci90_hi", 1)
    shift = f"mean A/A ratio {100 * (res['ratio'] - 1):+.2f}% (90% CI {100 * (lo - 1):+.2f} to {100 * (hi - 1):+.2f}%)"
    if lo > np.exp(d) or hi < np.exp(-d):
        flags.append(f"systematic A/A shift beyond +/-{100 * (np.exp(d) - 1):.1f}%: {shift}")
    elif lo > 1 or hi < 1:  # significant but small: A/B effects of this size are suspect
        warnings.append(f"small but significant A/A shift: {shift}")
    # with BH at alpha the expected number of false discoveries is small; > max(2, alpha * cases) is suspicious
    if sig.sum() > max(2, s.alpha * len(c)):
        flags.append(f"{int(sig.sum())} of {len(c)} A/A cases significant (expected <= {max(2, s.alpha * len(c)):.0f})")
    hw = 100 * (np.sqrt(c["ci90_hi"] / c["ci90_lo"]) - 1)
    status = "bias suspected" if flags else ("shift" if warnings else "ok")
    return {
        "cases": len(c),
        "mean_ratio": res.get("ratio"),
        "ci90_lo": lo,
        "ci90_hi": hi,
        "significant": int(sig.sum()),
        "median_ci90_halfwidth_pct": float(np.median(hw)) if len(hw) else None,
        "status": status,
        "flags": flags + warnings,
    }


def _group_mean(codes: np.ndarray, x: np.ndarray, n: int) -> np.ndarray:
    return np.bincount(codes, x, n) / np.maximum(np.bincount(codes, minlength=n), 1)


def copy_offsets(camp, s: Settings) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Per-copy timing offsets of a copy-rotation campaign (plan key ``copies`` > 1; else two empty frames).

    Per completed trial and slot, y = ln(median of the slot's usable reps). Least squares (backfitting) of
        y = a[case, slot] + b[trial] + o[slot, copy]
    removes the case level of each slot (a: includes the true effect) and everything a trial's slots share (b:
    drift, background load); o is centred per slot (relative to the slot mean), the copy of each (trial, slot)
    coming from plan.copy_schedule (recomputed, not stored). Then per (slot, copy, case) the mean of y - a - b over
    the case's trials on that copy; the offset is the mean of those over the cases, its SE their SD / sqrt(cases).

    Returns (offsets: one row per slot and copy: env, offset_pct, se_pct, cases, trials; spread: one row per slot:
    copies, sd_pct = the copy-to-copy SD sigma_c, from the variance of the slot's offsets minus their mean squared
    SE (0 if not above the noise), var = sigma_c^2 in log^2). sigma_c is estimated from k offsets (k - 1 degrees
    of freedom): rough for small k."""
    parts = _copy_parts(camp, s)
    if parts is None:
        return pd.DataFrame(), pd.DataFrame()
    return _offsets(*parts)


def _copy_parts(camp, s: Settings):
    """copy_offsets' fit: (per (slot, case, copy) mean of y - a - b, trials per (slot, copy), plan) or None."""
    plan = plan_from_raw(camp.meta["plan"]) if camp.meta.get("plan") else None
    src = camp.core if s.metric == "core" else camp.reps
    if plan is None or plan.copies == 1 or src is None or len(src) == 0:
        return None
    r = screen_noise(src, s)
    r = r[r["use"]]
    d = r.groupby(["trial_id", "case_id", "pass_idx", "variant"])[s.column].median().reset_index()
    if d.empty:
        return None
    sched = {k: plan.copy_schedule(*k) for k in set(zip(d["case_id"], d["pass_idx"]))}
    d["copy"] = [sched[(c, p)][v] for c, p, v in zip(d["case_id"], d["pass_idx"], d["variant"])]
    y = np.log(d[s.column].to_numpy(float))
    cs, cs_keys = pd.factorize(d["case_id"] + "|" + d["variant"])
    tt, tt_keys = pd.factorize(d["trial_id"])
    n_cs, n_tt = len(cs_keys), len(tt_keys)
    sc = d["variant"] + "|" + d["copy"].astype(str)
    oc, oc_keys = pd.factorize(sc)
    oc_slot = pd.factorize(pd.Series(oc_keys).str.split("|").str[0])[0]  # slot of each (slot, copy) level
    a, b, o = np.zeros(n_cs), np.zeros(n_tt), np.zeros(len(oc_keys))
    for _ in range(200):
        a = _group_mean(cs, y - b[tt] - o[oc], n_cs)
        b = _group_mean(tt, y - a[cs] - o[oc], n_tt)
        o_new = _group_mean(oc, y - a[cs] - b[tt], len(oc_keys))
        o_new -= _group_mean(oc_slot, o_new, oc_slot.max() + 1)[oc_slot]  # centred per slot
        done = np.max(np.abs(o_new - o)) < 1e-10
        o = o_new
        if done:
            break
    d["part"] = y - a[cs] - b[tt]  # = o[slot, copy] + residual
    per_case = d.groupby(["variant", "case_id", "copy"])["part"].mean()
    # only cases whose trials of the slot visited every copy (with fewer, the fit leaves no information in them)
    full = per_case.groupby(level=["variant", "case_id"]).transform("size") == plan.copies
    return per_case[full], d.groupby(["variant", "copy"]).size(), plan


def _offsets(per_case: pd.Series, trials: pd.Series, plan) -> tuple[pd.DataFrame, pd.DataFrame]:
    """copy_offsets' (offsets, spread) from the per (slot, case, copy) values of the cases to use."""
    if per_case.empty:
        return pd.DataFrame(), pd.DataFrame()
    pools = plan.slot_pools
    rows = []
    for (slot, copy), g in per_case.groupby(level=["variant", "copy"]):
        rows.append(
            {
                "slot": slot,
                "copy": int(copy),
                "env": pools[slot][int(copy)] if slot in pools else str(copy),
                "offset": float(g.mean()),
                "se": float(np.std(g, ddof=1) / np.sqrt(len(g))) if len(g) > 1 else np.nan,
                "cases": len(g),
                "trials": int(trials[(slot, copy)]),
            }
        )
    off = pd.DataFrame(rows)
    off["offset"] -= off.groupby("slot")["offset"].transform("mean")  # relative to the slot mean
    spread = []
    for slot, g in off.groupby("slot"):
        var = float(np.var(g["offset"], ddof=1) - np.mean(g["se"] ** 2)) if len(g) > 1 else np.nan
        var = max(var, 0.0) if np.isfinite(var) else np.nan
        spread.append({"slot": slot, "copies": len(g), "sd_pct": 100 * np.sqrt(var), "var": var})
    off["offset_pct"], off["se_pct"] = 100 * off.pop("offset"), 100 * off.pop("se")
    return off, pd.DataFrame(spread)


def copy_bias_var(camp, s: Settings, pair: tuple[str, str], spread: pd.DataFrame | None = None) -> float:
    """Variance (log^2) of the copy offset common to all cases of comparison `pair` (numerator, denominator): each
    slot's trials average over its k copies, whose mean offset is a draw with variance sigma_c^2 / k (sigma_c per
    slot from copy_offsets, or `spread`); slots on the same variant share their copies, so their pool means cancel.
    0 without copy rotation, without an estimate, or for slots sharing their copies (control vs main)."""
    plan = plan_from_raw(camp.meta["plan"]) if camp.meta.get("plan") else None
    if plan is None or plan.copies == 1:
        return 0.0
    envs = plan.slot_envs
    num, den = pair
    if num not in envs or den not in envs or envs[num] == envs[den]:
        return 0.0
    if spread is None:
        spread = copy_offsets(camp, s)[1]
    if spread.empty:
        return 0.0
    var = spread.set_index("slot")["var"]
    total = sum(float(var.get(slot, np.nan)) for slot in pair)
    return total / plan.copies if np.isfinite(total) else 0.0


COST_TIERS = (1e-3, 1e-2, 1e-1)  # s: bounds of the cost tiers whose copy offsets are fitted separately


def copy_sigma_by_case(camp, s: Settings, pair: tuple[str, str], min_cases: int = 5) -> pd.Series:
    """Per case: SD (log) of the common copy offset of comparison `pair` (sqrt of copy_bias_var), with sigma_c
    fitted over the cases of the case's cost tier (median time of the denominator slot, COST_TIERS): the offsets
    grow with cost (memory-heavy cases), so one sigma_c over all cases understates them on heavy cases. A tier
    with fewer than `min_cases` cases with offsets uses sigma_c over all cases. Empty without copy rotation."""
    parts = _copy_parts(camp, s)
    if parts is None:
        return pd.Series(dtype=float)
    per_case, trials, plan = parts
    r = screen_noise(camp.core if s.metric == "core" else camp.reps, s)
    cost = r[r["use"] & (r["variant"] == pair[1])].groupby("case_id")[s.column].median()
    tier = pd.Series(np.searchsorted(COST_TIERS, cost.to_numpy()), index=cost.index)
    overall = np.sqrt(copy_bias_var(camp, s, pair, _offsets(per_case, trials, plan)[1]))
    with_offsets = set(per_case.index.get_level_values("case_id"))
    out = pd.Series(overall, index=tier.index)
    for _, ids in tier.groupby(tier):
        ids = [c for c in ids.index if c in with_offsets]
        if len(ids) >= min_cases:
            spread = _offsets(per_case[per_case.index.get_level_values("case_id").isin(ids)], trials, plan)[1]
            out[tier.index[tier == tier[ids[0]]]] = np.sqrt(copy_bias_var(camp, s, pair, spread))
    return out


def order_effects(reps: pd.DataFrame, s: Settings) -> pd.DataFrame:
    """Position and carry-over effects, from the measurement sequence of each trial. Each usable rep is
    expressed relative to the median of its slot in its trial (log), then averaged per position within the
    round (0 = measured first) and per predecessor slot (the slot measured directly before it; 'start' for the
    first rep of a trial). With a random order these effects average out of the ratios; with a fixed pattern a
    non-zero effect biases them. Shown per slot; values in percent."""
    if reps.empty or "seq" not in reps:
        return pd.DataFrame()
    # position and predecessor from the full sequence (dropped reps still ran), then keep the usable reps.
    # 'start' = first timed rep of the trial (it follows the untimed warmup round)
    allr = reps.sort_values(["trial_id", "seq"])
    position = allr.groupby(["trial_id", "rep"]).cumcount()
    predecessor = allr.groupby("trial_id")["variant"].shift(1).fillna("start")
    r = allr[allr["use"]].copy()
    if r.empty:
        return pd.DataFrame()
    col = s.column
    r["dev"] = np.log(r[col] / r.groupby(["trial_id", "variant"])[col].transform("median"))
    r["position"] = position.loc[r.index]
    r["predecessor"] = predecessor.loc[r.index]
    rows = []
    for kind in ("position", "predecessor"):
        for (slot, val), g in r.groupby(["variant", kind]):
            x = g["dev"].to_numpy()
            se = np.std(x, ddof=1) / np.sqrt(len(x)) if len(x) > 1 else np.nan
            rows.append(
                {
                    "effect": kind,
                    "slot": slot,
                    "value": str(val),
                    "reps": len(x),
                    "mean_dev_pct": 100 * float(np.mean(x)),
                    "se_pct": 100 * float(se),
                }
            )
    return pd.DataFrame(rows)


def planned_trials(
    camp,
    s: Settings,
    pairs: list[tuple[str, str]],
    target_ci: float,
    max_trials: int,
    min_trials: int = MIN_TRIALS,
    min_bucket: int = 8,
) -> pd.DataFrame:
    """Adaptive allocation: trials each case should get. Cases are bucketed by estimated cost per rep (one bucket
    per decade, merged downwards until it holds `min_bucket` measured cases); per bucket the per-trial SD of the
    log-ratio is pooled (root mean variance) over its cases and over all comparisons, and the bucket needs
    n = (t_0.95(n-1) * sd / ln(1 + target_ci))^2 trials, between min_trials and max_trials.

    Why pooled: stopping a case when *its own* sample SD happens to be small selects under-estimated SDs and
    inflates its false-positive rate (simulated: ~5% -> ~7.5% at sd ~ target). With an SD pooled over many cases
    a single case barely moves its own allocation, and A/B and A/A are treated alike (blind to the comparison and
    to the direction of any effect). Noise depends mainly on the run time, hence buckets by cost."""
    import dataclasses

    out = camp.trials.groupby("case_id").size().rename("trials_all").to_frame()
    cost = camp.cases.set_index("case_id")["est_cost"]
    out["cost"] = cost.reindex(out.index)
    var = []
    for num, den in pairs:
        ss = dataclasses.replace(s, pair=(num, den))
        if not len(camp.reps):
            break
        tr = trial_ratios(screen_noise(camp.reps, ss), ss)
        g = tr.groupby("case_id")["log_ratio"]
        v = g.var(ddof=1)[g.count() >= 2]
        var.append(v.rename(f"{num}/{den}"))
    v = pd.concat(var, axis=1).mean(axis=1) if var else pd.Series(dtype=float)  # mean variance over comparisons
    decade = np.floor(np.log10(cost.clip(lower=1))).astype(int)
    out["bucket"] = decade.reindex(out.index)
    measured = decade.reindex(v.index)
    sd_by_bucket = {}
    for b in sorted(decade.unique()):
        lo = b
        while lo > decade.min() and (measured.between(lo, b)).sum() < min_bucket:
            lo -= 1  # merge with cheaper buckets (noisier: errs on the side of more trials)
        vv = v[measured.between(lo, b)]
        if len(vv) < 2:
            vv = v  # too little data: pool over everything
        sd_by_bucket[b] = float(np.sqrt(vv.mean())) if len(vv) else np.nan
    out["pooled_sd"] = out["bucket"].map(sd_by_bucket)
    d = np.log1p(target_ci)

    def need(sd: float) -> int:
        if not np.isfinite(sd):
            return max_trials
        for n in range(min_trials, max_trials + 1):
            if stats.t.ppf(1 - s.alpha, n - 1) * sd / np.sqrt(n) <= d:
                return n
        return max_trials

    out["planned"] = out["pooled_sd"].map(need)
    return out
