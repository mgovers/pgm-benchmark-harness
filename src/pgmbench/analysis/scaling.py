"""Scaling model per configuration (calc, method, symmetry, topology) and variant.

Calculation time of batch cases (n nodes, s scenarios) is fitted as

    radial / light:  t = a + b*n + c*n*s
    heavy:           t = a + b*n + c*n*s + b15*n^1.5 + c15*n^1.5*s     (super-linear fill-in of the lattice)

with non-negative least squares on relative errors (each row divided by the measured time), so that the
microsecond-scale and the second-scale cases count alike. Model construction time is fitted as
t_init = a + b*n (+ b15*n^1.5 for heavy) over all reps of all cases of the configuration.

The per-term ratios branch/main isolate where a difference comes from: ``a`` (fixed overhead), ``b`` (per-node
setup per batch), ``c`` (per node per scenario = the hot loop). Predicted ratios at grid sizes outside the
measured (cost-capped) region are extrapolations and are labelled as such.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import nnls

EXTRAPOLATE = [(1_000, 1_000), (10_000, 1_000), (100_000, 1_000), (100_000, 10_000)]


def _basis(n: np.ndarray, s: np.ndarray, heavy: bool) -> tuple[np.ndarray, list[str]]:
    cols = [np.ones_like(n), n, n * s]
    names = ["a", "b", "c"]
    if heavy:
        cols += [n**1.5, n**1.5 * s]
        names += ["b15", "c15"]
    return np.column_stack(cols), names


def _fit(n, s, t, heavy):
    X, names = _basis(n, s, heavy)
    w = 1.0 / t
    coef, _ = nnls(X * w[:, None], t * w)
    pred = X @ coef
    rel = pred / t - 1
    return dict(zip(names, coef)), float(np.sqrt(np.mean(rel**2))), len(t)


def _predict(coef: dict, n: float, s: float) -> float:
    t = coef["a"] + coef["b"] * n + coef["c"] * n * s
    if "b15" in coef:
        t += coef["b15"] * n**1.5 + coef["c15"] * n**1.5 * s
    return t


def fit_all(reps: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Returns (coefficient table, per-case medians used for the fit)."""
    r = reps[reps["use"]].copy()
    r["config"] = r["calc"] + "." + r["method"] + " " + np.where(r["symmetric"], "sym", "asym") + " " + r["topology"]
    pts = (r[r["batch"].str.isdigit()]
           .groupby(["config", "topology", "variant", "n_nodes", "scenarios"])["calc_wall"].median().reset_index())
    rows = []
    for (config, topo), g in pts.groupby(["config", "topology"]):
        heavy = topo == "heavy"
        res = {}
        for v, gv in g.groupby("variant"):
            n, s, t = (gv[k].to_numpy(float) for k in ("n_nodes", "scenarios", "calc_wall"))
            need = 5 if heavy else 3
            if len(t) < need or len(np.unique(n)) < 2:
                continue
            res[v] = _fit(n, s, t, heavy)
        if len(res) < 2:
            continue
        row = {"config": config, "points": res["main"][2], "rms_rel_err_main": res["main"][1],
               "rms_rel_err_branch": res["branch"][1]}
        for k in res["main"][0]:
            m, b = res["main"][0][k], res["branch"][0][k]
            row[f"{k}_main"] = m
            row[f"{k}_branch"] = b
            row[f"{k}_ratio"] = b / m if m > 0 else np.nan
        nmax = g["n_nodes"].max()
        smax = g["scenarios"].max()
        for n, s in EXTRAPOLATE:
            tag = "" if (n <= nmax and s <= smax) else " (extrapolated)"
            row[f"ratio@n={n},s={s}{tag}"] = _predict(res["branch"][0], n, s) / _predict(res["main"][0], n, s)
        rows.append(row)

    # model construction: all reps carry init_wall
    init_rows = []
    r["iconfig"] = r["calc"] + " " + np.where(r["symmetric"], "sym", "asym") + " " + r["topology"]
    ipts = r.groupby(["iconfig", "topology", "variant", "n_nodes"])["init_wall"].median().reset_index()
    for (cfg, topo), g in ipts.groupby(["iconfig", "topology"]):
        res = {}
        for v, gv in g.groupby("variant"):
            n, t = gv["n_nodes"].to_numpy(float), gv["init_wall"].to_numpy(float)
            if len(t) < 2:
                continue
            X = np.column_stack([np.ones_like(n), n] + ([n**1.5] if topo == "heavy" and len(t) >= 3 else []))
            coef, _ = nnls(X / t[:, None], np.ones_like(t))
            res[v] = coef
        if len(res) == 2:
            init_rows.append({"config": "init " + cfg, "a_ratio": _safe(res, 0), "b_ratio": _safe(res, 1),
                              "a_main": res["main"][0], "b_main": res["main"][1]})
    coef = pd.concat([pd.DataFrame(rows), pd.DataFrame(init_rows)], ignore_index=True)
    return coef, pts


def _safe(res, i):
    m, b = res["main"][i], res["branch"][i]
    return b / m if m > 0 else np.nan


def curve(coef_row: pd.Series, variant: str, n: float, s_values: np.ndarray) -> np.ndarray:
    c = {k: coef_row.get(f"{k}_{variant}", 0.0) for k in ("a", "b", "c", "b15", "c15")}
    c = {k: (0.0 if pd.isna(v) else v) for k, v in c.items()}
    return np.array([_predict(c, n, s) for s in s_values])
