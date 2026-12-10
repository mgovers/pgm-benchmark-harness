# SPDX-FileCopyrightText: Martijn Govers <martygovers@hotmail.com>
#
# SPDX-License-Identifier: MPL-2.0

"""Scaling analysis per configuration (calc, method, symmetry, topology, load_scale).

1. Effect-size trend (primary, statistically sound): the per-trial paired log-ratios of the configuration's
   calculation cases are regressed on log10(n_nodes) and log10(scenarios), with standard errors clustered by
   case. The slopes answer "does the branch/main difference grow or shrink with grid size / batch size?" and
   the fitted ratio at the largest measured (n, s) is reported with a CI. Interpolation only.

2. Absolute cost model (indicative): per variant, the median time per measured (n, s) point is fitted with
   non-negative least squares on relative errors:

       radial / lightly meshed:  t = a + b*n + c*n*s
       heavily meshed:           t = a + b*n + c*n*s + b15*n^1.5 + c15*n^1.5*s

   Per-term ratios branch/main are shown only where both coefficients are clearly non-zero; they have no
   uncertainty attached and the heavy-mesh terms can be nearly collinear, so read them as a description, not
   a test. Predicted ratios are labelled ``measured`` only at (n, s) points that were actually measured;
   everything else is ``extrapolated``.

Only comparable cases are used, with the metric selected for the report.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import nnls

from pgmbench.analysis.load import HEAVY

PREDICT_AT = [(1_000, 1_000), (10_000, 1_000), (100_000, 1_000), (100_000, 10_000)]


def config_of(df: pd.DataFrame) -> pd.Series:
    sym = np.where(df["symmetric"], "sym", "asym")
    ls = np.where(df["load_scale"] == 1.0, "", " ls=" + df["load_scale"].map("{:g}".format))
    return df["calc"] + "." + df["method"] + " " + sym + " " + df["topology"] + ls


def trend(tr: pd.DataFrame, ct: pd.DataFrame) -> pd.DataFrame:
    """Cluster-robust regression of trial log-ratios on log10(n) and log10(s) per configuration."""
    ok = ct[(ct["comparability"] == "comparable") & (ct["batch"] != "init")]
    t = tr.merge(
        ok[["case_id", "calc", "method", "symmetric", "topology", "load_scale", "n_nodes", "scenarios"]], on="case_id"
    )
    if t.empty:
        return pd.DataFrame()
    t["config"] = config_of(t)
    rows = []
    for cfg, g in t.groupby("config"):
        x_n = np.log10(g["n_nodes"].to_numpy(float))
        x_s = np.log10(g["scenarios"].clip(lower=1).to_numpy(float))
        cols = [np.ones(len(g))]
        names = ["intercept"]
        for name, x in (("per_decade_n", x_n), ("per_decade_s", x_s)):
            if np.ptp(x) > 0:
                cols.append(x)
                names.append(name)
        X = np.column_stack(cols)
        clusters = g["case_id"].to_numpy()
        n_cl = len(np.unique(clusters))
        if n_cl < X.shape[1] + 2:
            continue
        y = g["log_ratio"].to_numpy()
        xtx_inv = np.linalg.pinv(X.T @ X)
        beta = xtx_inv @ X.T @ y
        e = y - X @ beta
        meat = np.zeros((X.shape[1], X.shape[1]))
        for c in np.unique(clusters):
            m = clusters == c
            u = X[m].T @ e[m]
            meat += np.outer(u, u)
        corr = n_cl / (n_cl - 1) * (len(y) - 1) / max(len(y) - X.shape[1], 1)
        cov = xtx_inv @ meat @ xtx_inv * corr
        se = np.sqrt(np.clip(np.diag(cov), 0, None))
        tcrit = stats.t.ppf(0.975, n_cl - 1)
        row = {"config": cfg, "cases": n_cl, "trials": len(g)}
        for nm, b, s_ in zip(names, beta, se):
            if nm == "intercept":
                continue
            row[f"{nm}_pct"] = 100 * (np.exp(b) - 1)
            row[f"{nm}_ci95"] = (
                f"[{100 * (np.exp(b - tcrit * s_) - 1):+.2f}, {100 * (np.exp(b + tcrit * s_) - 1):+.2f}]"
            )
        # fitted ratio at the largest measured work point
        i = int(np.argmax(g["n_nodes"].to_numpy(float) * g["scenarios"].clip(lower=1).to_numpy(float)))
        x0 = X[i]
        fit, fse = float(x0 @ beta), float(np.sqrt(max(float(x0 @ cov @ x0), 0.0)))  # tiny negative from rounding
        row["largest_point"] = f"n={g['n_nodes'].iloc[i]}, s={g['scenarios'].iloc[i]}"
        row["ratio_at_largest"] = float(np.exp(fit))
        row["ratio_at_largest_ci95"] = f"[{np.exp(fit - tcrit * fse):.4f}, {np.exp(fit + tcrit * fse):.4f}]"
        rows.append(row)
    return pd.DataFrame(rows)


def _basis(n: np.ndarray, s: np.ndarray, heavy: bool) -> tuple[np.ndarray, list[str]]:
    cols, names = [np.ones_like(n), n, n * s], ["a", "b", "c"]
    if heavy:
        cols += [n**1.5, n**1.5 * s]
        names += ["b15", "c15"]
    return np.column_stack(cols), names


def _predict(coef: dict, n: float, s: float) -> float:
    t = coef["a"] + coef["b"] * n + coef["c"] * n * s
    if "b15" in coef:
        t += coef["b15"] * n**1.5 + coef["c15"] * n**1.5 * s
    return t


def fit_all(reps: pd.DataFrame, ct: pd.DataFrame, column: str = "t") -> tuple[pd.DataFrame, pd.DataFrame]:
    """Indicative absolute cost model. Returns (coefficient table, per-point medians used for the fit)."""
    ok = set(ct.loc[ct["comparability"] == "comparable", "case_id"])
    r = reps[reps["use"] & reps["case_id"].isin(ok) & reps["batch"].str.isdigit()].copy()
    if r.empty:
        return pd.DataFrame(), pd.DataFrame()
    r["config"] = config_of(r)
    pts = r.groupby(["config", "topology", "variant", "n_nodes", "scenarios"])[column].median().reset_index()
    pts = pts.rename(columns={column: "value"})
    rows = []
    for (config, topo), g in pts.groupby(["config", "topology"]):
        heavy = topo == HEAVY
        res = {}
        for v, gv in g.groupby("variant"):
            n, s, t = (gv[k].to_numpy(float) for k in ("n_nodes", "scenarios", "value"))
            X, names = _basis(n, s, heavy)
            if len(t) < len(names) + 2 or len(np.unique(n)) < (3 if heavy else 2):
                continue
            w = 1.0 / t
            coef, _ = nnls(X * w[:, None], t * w)
            rel = (X @ coef) / t - 1
            res[v] = (dict(zip(names, coef)), float(np.sqrt(np.mean(rel**2))), len(t))
        if len(res) < 2:
            continue
        measured = {(int(a), int(b)) for a, b in zip(g["n_nodes"], g["scenarios"])}
        row = {
            "config": config,
            "points": res["main"][2],
            "rms_rel_err_main": res["main"][1],
            "rms_rel_err_branch": res["branch"][1],
        }
        for k, m in res["main"][0].items():
            b = res["branch"][0][k]
            row[f"{k}_ratio"] = b / m if min(m, b) > 1e-6 * max(m, b, 1e-300) and min(m, b) > 0 else np.nan
        for n, s in PREDICT_AT:
            tag = "measured" if (n, s) in measured else "extrapolated"
            row[f"ratio@n={n},s={s} ({tag})"] = _predict(res["branch"][0], n, s) / _predict(res["main"][0], n, s)
        for v in ("main", "branch"):
            for k, val in res[v][0].items():
                row[f"{k}_{v}"] = val
        rows.append(row)
    return pd.DataFrame(rows), pts


def curve(coef_row: pd.Series, variant: str, n: float, s_values: np.ndarray) -> np.ndarray:
    c = {k: coef_row.get(f"{k}_{variant}", 0.0) for k in ("a", "b", "c", "b15", "c15")}
    c = {k: (0.0 if pd.isna(v) else v) for k, v in c.items()}
    return np.array([_predict(c, n, s) for s in s_values])
