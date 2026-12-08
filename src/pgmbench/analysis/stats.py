"""Paired A/B statistics.

Unit of analysis
----------------
A *trial* (one case in one pass) contains interleaved ABBA repetitions of both variants, measured within
seconds of each other on the same pinned core. Its paired log-ratio

    r = ln( median_reps(branch) / median_reps(main) )

cancels most slow drift and background load. Trials of the same case are spread over the night(s) and are
treated as independent replicates. With fewer than ``MIN_TRIALS`` trials, the analysis falls back to
rep-level pairs (rep i of main vs rep i of branch inside the same ABBA block). That is optimistic
(pseudo-replication), and such cases are flagged ``low_n``.

Hypotheses per case (margin delta, e.g. 2%), decided from the 90% CI of the geometric-mean ratio, which is
equivalent to one-sided tests at alpha = 0.05 (TOST for equivalence):

* ``regression``           CI entirely above 1 + delta     (branch is slower by more than the margin)
* ``improvement``          CI entirely below 1 - delta     (branch is faster by more than the margin)
* ``equivalent``           CI inside [1 - delta, 1 + delta]
* ``possible regression``  CI above 1 but reaching beyond 1 + delta (significant, size unclear)
* ``possible improvement`` CI below 1 but reaching beyond 1 - delta
* ``inconclusive``         otherwise: needs more trials

p-values of the one-sided tests are BH-adjusted across cases (``q_regression``, ``q_improvement``).

Noise screening
---------------
A rep is flagged noisy when its effective clock (process CPU cycles / wall time) is below
``noise_ghz_frac`` x the case median. Time passed while the process was descheduled shows up as wall time
without cycles. Noisy reps are excluded (configurable); the fraction is reported.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats

MIN_TRIALS = 3
VERDICT_ORDER = ["regression", "possible regression", "inconclusive", "equivalent", "possible improvement",
                 "improvement"]
VERDICT_COLOR = {"regression": "#c0392b", "possible regression": "#e67e22", "inconclusive": "#95a5a6",
                 "equivalent": "#2e86c1", "possible improvement": "#58d68d", "improvement": "#1e8449",
                 "error": "#000000"}
DIMS = ["calc", "method", "symmetric", "topology", "n_nodes", "batch"]


@dataclass
class Settings:
    metric: str = "t"  # t (wall seconds) | cycles
    margin: float = 0.02
    alpha: float = 0.05
    noise_ghz_frac: float = 0.85
    drop_noisy: bool = True


def screen_noise(reps: pd.DataFrame, s: Settings) -> pd.DataFrame:
    reps = reps.copy()
    med = reps.groupby("case_id")["ghz"].transform("median")
    reps["noisy"] = reps["ghz"] < s.noise_ghz_frac * med
    reps["use"] = reps["error"].isna() & (~reps["noisy"] if s.drop_noisy else True)
    return reps


def trial_ratios(reps: pd.DataFrame, s: Settings) -> pd.DataFrame:
    """One row per completed trial: per-variant median of the usable reps and the paired log-ratio."""
    r = reps[reps["use"]]
    med = r.pivot_table(index=["trial_id", "case_id", "pass_idx"], columns="variant", values=s.metric,
                        aggfunc="median")
    med = med.dropna(subset=["main", "branch"]).reset_index()
    med["log_ratio"] = np.log(med["branch"] / med["main"])
    when = reps.groupby("trial_id")["started"].min()
    med["started"] = med["trial_id"].map(when)
    return med


def rep_pairs(reps: pd.DataFrame, s: Settings) -> pd.DataFrame:
    r = reps[reps["use"]]
    p = r.pivot_table(index=["trial_id", "case_id", "rep"], columns="variant", values=s.metric).dropna()
    p = p.reset_index()
    p["log_ratio"] = np.log(p["branch"] / p["main"])
    return p


def _bh(p: np.ndarray) -> np.ndarray:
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


def summarize(x: np.ndarray, s: Settings) -> dict:
    """Mean of log-ratios with t-based 90% (decision) and 95% CIs, one-sided p-values and a verdict."""
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    n = len(x)
    d = np.log1p(s.margin)
    out = {"n": n}
    if n == 0:
        return out | {"verdict": "error"}
    m = float(np.mean(x))
    out["ratio"] = float(np.exp(m))
    out["median_ratio"] = float(np.exp(np.median(x)))
    if n < 2:
        return out | {"verdict": "inconclusive"}
    sd = float(np.std(x, ddof=1))
    se = max(sd / np.sqrt(n), 1e-12)
    df = n - 1
    t90 = stats.t.ppf(1 - s.alpha, df)
    t95 = stats.t.ppf(0.975, df)
    lo, hi = m - t90 * se, m + t90 * se
    out.update(cv_pct=100 * sd, ci90_lo=float(np.exp(lo)), ci90_hi=float(np.exp(hi)),
               ci95_lo=float(np.exp(m - t95 * se)), ci95_hi=float(np.exp(m + t95 * se)),
               p_regression=float(stats.t.sf(m / se, df)),
               p_improvement=float(stats.t.cdf(m / se, df)),
               p_equivalence=float(max(stats.t.sf((m + d) / se, df), stats.t.cdf((m - d) / se, df))))
    if lo > d:
        v = "regression"
    elif hi < -d:
        v = "improvement"
    elif lo >= -d and hi <= d:
        v = "equivalent"
    elif lo > 0:
        v = "possible regression"
    elif hi < 0:
        v = "possible improvement"
    else:
        v = "inconclusive"
    out["verdict"] = v
    return out


def case_table(camp, s: Settings) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Returns (per-case statistics, per-trial ratios, screened reps)."""
    reps = screen_noise(camp.reps, s)
    tr = trial_ratios(reps, s)
    rp = rep_pairs(reps, s)
    rows = []
    rep_lr = {cid: g["log_ratio"].to_numpy() for cid, g in rp.groupby("case_id")}
    for cid, g in tr.groupby("case_id"):
        if len(g) >= MIN_TRIALS:
            res = summarize(g["log_ratio"].to_numpy(), s) | {"level": "trial", "low_n": False}
        else:
            res = summarize(rep_lr.get(cid, np.array([])), s) | {"level": "rep", "low_n": True}
        res["trials"] = len(g)
        rows.append({"case_id": cid, **res})
    ct = pd.DataFrame(rows)
    if ct.empty:
        return ct, tr, reps
    meta = camp.cases.set_index("case_id")
    ct = ct.join(meta[["calc", "method", "symmetric", "topology", "n_nodes", "batch", "scenarios", "iterative"]],
                 on="case_id")
    comp = camp.comparable.set_index("case_id")["comparability"] if len(camp.comparable) else pd.Series(dtype=str)
    ct["comparability"] = ct["case_id"].map(comp).fillna("unvalidated")
    noisy = reps.groupby("case_id")["noisy"].mean()
    ct["noisy_frac"] = ct["case_id"].map(noisy)
    medt = reps[reps["use"]].groupby(["case_id", "variant"])["t"].median().unstack()
    ct["main_s"] = ct["case_id"].map(medt.get("main"))
    ct["branch_s"] = ct["case_id"].map(medt.get("branch"))
    for col in ("p_regression", "p_improvement"):
        if col in ct:
            ct["q" + col[1:]] = _bh(ct[col].to_numpy())
    ct["label"] = ct.apply(case_label, axis=1)
    return ct, tr, reps


def case_label(r) -> str:
    sym = "sym" if r["symmetric"] else "asym"
    return f"{r['calc']}.{r['method']} {sym} {r['topology']} n={r['n_nodes']} b={r['batch']}"


def dimension_table(ct: pd.DataFrame, s: Settings, by: list[str] | None = None) -> pd.DataFrame:
    """Aggregate per dimension value with cases as units: geometric mean of the per-case ratios with a
    t-based CI across cases, plus verdict counts. Only comparable cases are used."""
    c = ct[(ct["comparability"] == "comparable") & ct["ratio"].notna()].copy()
    c["log_ratio"] = np.log(c["ratio"])
    c["sym"] = np.where(c["symmetric"], "sym", "asym")
    rows = []
    groups = [["sym"]] + [["sym", d] for d in ("calc", "method", "topology", "n_nodes", "batch")] if by is None \
        else [by]
    for keys in groups:
        for vals, g in c.groupby(keys):
            vals = vals if isinstance(vals, tuple) else (vals,)
            res = summarize(g["log_ratio"].to_numpy(), s)
            counts = g["verdict"].value_counts().to_dict()
            rows.append({"dimension": " x ".join(keys), "value": " / ".join(map(str, vals)), "cases": len(g),
                         **{k: v for k, v in res.items() if k != "n"},
                         **{f"#{v}": counts.get(v, 0) for v in VERDICT_ORDER}})
    return pd.DataFrame(rows)


def effects_model(ct: pd.DataFrame) -> pd.DataFrame:
    """Weighted least squares of the per-case log-ratio on the case dimensions (main effects), fitted separately
    for sym and asym. Shows which dimension drives a difference while holding the others fixed."""
    c = ct[(ct["comparability"] == "comparable") & ct["ratio"].notna() & ct["ci90_lo"].notna()].copy()
    out = []
    for sym, g in c.groupby("symmetric"):
        if len(g) < 8:
            continue
        y = np.log(g["ratio"].to_numpy())
        se = (np.log(g["ci90_hi"]) - np.log(g["ci90_lo"])).to_numpy() / (2 * 1.645)
        w = 1.0 / np.maximum(se, 1e-4) ** 2
        cols = {"intercept": np.ones(len(g)),
                "log10(n_nodes)": np.log10(g["n_nodes"].to_numpy(float)),
                "log10(scenarios+1)": np.log10(g["scenarios"].to_numpy(float) + 1)}
        cm = g["calc"] + "." + g["method"]
        for lvl in sorted(cm.unique())[1:]:
            cols[f"[{lvl}]"] = (cm == lvl).to_numpy(float)
        for lvl in sorted(g["topology"].unique())[1:]:
            cols[f"[{lvl}]"] = (g["topology"] == lvl).to_numpy(float)
        X = np.column_stack(list(cols.values()))
        sw = np.sqrt(w)
        beta, *_ = np.linalg.lstsq(X * sw[:, None], y * sw, rcond=None)
        resid = (y - X @ beta) * sw
        dof = max(len(y) - X.shape[1], 1)
        sigma2 = float(resid @ resid / dof)
        cov = sigma2 * np.linalg.pinv((X * w[:, None]).T @ X)
        bse = np.sqrt(np.clip(np.diag(cov), 0, None))
        for name, b, e in zip(cols, beta, bse):
            out.append({"subset": "sym" if sym else "asym", "term": name, "effect_pct": 100 * (np.exp(b) - 1),
                        "ci95_lo_pct": 100 * (np.exp(b - 1.96 * e) - 1), "ci95_hi_pct": 100 * (np.exp(b + 1.96 * e) - 1),
                        "cases": len(g)})
    return pd.DataFrame(out)
