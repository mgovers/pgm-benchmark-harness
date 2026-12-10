# SPDX-FileCopyrightText: Martijn Govers <martygovers@hotmail.com>
#
# SPDX-License-Identifier: MPL-2.0

from __future__ import annotations

import json
import math

import numpy as np
import pandas as pd
import pytest
from synth import make_campaign

from pgmbench.analysis import load as L
from pgmbench.analysis import scaling as SC


# ------------------------------------------------------------------ load helpers
def test_small_helpers() -> None:
    assert L.batch_scenarios("init") == 0 and L.batch_scenarios("single") == 1 and L.batch_scenarios("25") == 25
    assert L.batch_order(["100", "init", 5, "single", "10"]) == ["init", "single", "5", "10", "100"]
    assert L.topology_key("radial") < L.topology_key("lightly meshed") < L.topology_key(L.HEAVY) < L.topology_key("x")


def test_load_missing_campaign(tree) -> None:
    with pytest.raises(FileNotFoundError):
        L.load("nope")


def test_load_campaign(tree) -> None:
    make_campaign("c", control=True)
    camp = L.load("c")
    assert camp.name == "c" and camp.meta["plan"]["plan"]["name"] == "c"
    assert set(camp.cases["topology"]) == {"radial", L.HEAVY}
    assert camp.cases["symmetric"].dtype == bool
    assert set(camp.reps["variant"]) == {"main", "branch", "control"}
    # t is the init time for init-only cases, the calculation time otherwise
    init = camp.reps[camp.reps["batch"] == "init"]
    assert (init["t"] == init["init_wall"]).all()
    calc = camp.reps[camp.reps["batch"] != "init"]
    assert (calc["t"] == calc["calc_wall"]).all()
    assert "t_wall" in camp.core and (camp.core["t"] < camp.core["t_wall"]).all()
    assert len(camp.pruned) == 2 and len(camp.sessions) == 1
    comp = camp.comparable.set_index("case_id")
    assert (comp.loc[comp["comparability"] == "result_mismatch", "result_max_rel_diff"] > 0.05).all()
    assert set(comp["iter_check"].dropna()) <= {"all", "n/a", "sampled"}


def _val(case_id: str, variant: str, summary: dict | None) -> dict:
    return {"case_id": case_id, "variant": variant, "summary": json.dumps(summary) if summary is not None else None}


def test_comparability_from_results() -> None:
    view = pd.DataFrame(
        {
            "case_id": ["eq", "diff", "nan", "init", "iter"],
            "comparability": ["comparable", "comparable", "comparable", "comparable", "iter_mismatch"],
            "main_max_iter": [3] * 5,
            "branch_max_iter": [3] * 5,
        }
    )
    sampled = {"u_pu_mean": 1.0, "sample_u_pu_mean": [1.0, 0.9], "all_scenarios_checked": False}
    validation = pd.DataFrame(
        [
            _val("eq", "main", {"u_pu_mean": 1.0, "sample_u_pu_mean": [1.0], "all_scenarios_checked": True}),
            _val("eq", "branch", {"u_pu_mean": 1.0 + 1e-9, "sample_u_pu_mean": [1.0]}),
            _val("diff", "main", sampled),
            _val("diff", "branch", {**sampled, "sample_u_pu_mean": [1.0, 0.91]}),
            _val("nan", "main", {"u_pu_mean": None}),
            _val("nan", "branch", {"u_pu_mean": 1.0}),
            _val("init", "main", {}),
            _val("init", "branch", {}),
            _val("iter", "main", {"u_pu_mean": 1.0}),
            _val("iter", "branch", {"u_pu_mean": 2.0}),
        ]
    )
    comp = L._comparability(validation, view)
    assert comp.loc["eq", "comparability"] == "comparable" and comp.loc["eq", "iter_check"] == "all"
    assert comp.loc["diff", "comparability"] == "result_mismatch" and comp.loc["diff", "iter_check"] == "sampled"
    assert comp.loc["diff", "result_max_rel_diff"] == pytest.approx(0.01 / 0.9)
    assert comp.loc["nan", "comparability"] == "result_mismatch"  # a missing result is no evidence of equality
    assert comp.loc["init", "comparability"] == "comparable" and comp.loc["init", "iter_check"] == "n/a"
    assert comp.loc["iter", "comparability"] == "iter_mismatch"  # iteration verdict is kept
    empty = L._comparability(pd.DataFrame(), pd.DataFrame())
    assert empty.empty and "comparability" in empty.columns


# ------------------------------------------------------------------ scaling
def _ct_tr(slope_n: float, slope_s: float, configs: int = 1) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(0)
    ct_rows, tr_rows = [], []
    for k in range(configs):
        for n in (10, 100, 1000, 10000):
            for s in (1, 10, 100):
                cid = f"c{k}.n{n}.s{s}"
                ct_rows.append(
                    {
                        "case_id": cid,
                        "calc": "pf",
                        "method": f"m{k}",
                        "symmetric": True,
                        "topology": "radial",
                        "load_scale": 1.0 if k == 0 else 2.0,
                        "n_nodes": n,
                        "scenarios": s,
                        "batch": str(s),
                        "comparability": "comparable",
                    }
                )
                for p in range(3):
                    lr = slope_n * math.log10(n) + slope_s * math.log10(s) + rng.normal(0, 1e-4)
                    tr_rows.append({"case_id": cid, "pass_idx": p, "log_ratio": lr})
    return pd.DataFrame(ct_rows), pd.DataFrame(tr_rows)


def test_trend_recovers_slopes() -> None:
    ct, tr = _ct_tr(math.log(1.05), math.log(0.98), configs=2)
    out = SC.trend(tr, ct).set_index("config")
    assert list(out.index) == ["pf.m0 sym radial", "pf.m1 sym radial ls=2"]
    row = out.iloc[0]
    assert row["per_decade_n_pct"] == pytest.approx(5.0, abs=0.05)
    assert row["per_decade_s_pct"] == pytest.approx(-2.0, abs=0.05)
    assert row["cases"] == 12 and row["trials"] == 36 and row["largest_point"] == "n=10000, s=100"
    assert row["ratio_at_largest"] == pytest.approx(1.05**4 * 0.98**2, rel=1e-3)
    lo, hi = (float(x) for x in row["ratio_at_largest_ci95"].strip("[]").split(","))
    assert lo < row["ratio_at_largest"] < hi


def test_trend_edge_cases() -> None:
    ct, tr = _ct_tr(0.0, 0.0)
    few = ct[ct["n_nodes"] == 10]  # 3 cases for 2 parameters (+2 needed): skipped
    assert SC.trend(tr, few).empty
    assert SC.trend(tr[tr["case_id"] == "none"], ct).empty
    one_s = ct[ct["scenarios"] == 10]  # constant s: no s-slope column
    out = SC.trend(tr, one_s)
    assert "per_decade_s_pct" not in out.columns and "per_decade_n_pct" in out.columns
    tiny = ct[(ct["scenarios"] == 10) & (ct["n_nodes"] <= 100)]
    assert SC.trend(tr, tiny).empty


def _reps_for_fit(heavy: bool, ratio_c: float) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows, ct_rows = [], []
    topo = L.HEAVY if heavy else "radial"
    for n in (10, 100, 1000, 10000):
        for s in (1, 10, 100):
            cid = f"n{n}.s{s}"
            ct_rows.append({"case_id": cid, "comparability": "comparable"})
            for v, cm in (("main", 1.0), ("branch", ratio_c)):
                t = 1e-3 + 1e-6 * n + cm * 1e-7 * n * s + (1e-9 * n**1.5 if heavy else 0.0)
                for rep in range(3):
                    rows.append(
                        {
                            "case_id": cid,
                            "variant": v,
                            "use": True,
                            "batch": str(s),
                            "calc": "pf",
                            "method": "linear",
                            "symmetric": False,
                            "topology": topo,
                            "load_scale": 1.0,
                            "n_nodes": n,
                            "scenarios": s,
                            "t": t,
                        }
                    )
    rows.append(dict(rows[0], batch="init", case_id="init"))
    return pd.DataFrame(rows), pd.DataFrame(ct_rows)


@pytest.mark.parametrize("heavy", [False, True])
def test_fit_all_and_curve(heavy: bool) -> None:
    reps, ct = _reps_for_fit(heavy, ratio_c=0.5)
    coef, pts = SC.fit_all(reps, ct)
    assert len(coef) == 1 and len(pts) == 2 * 12
    row = coef.iloc[0]
    assert row["c_ratio"] == pytest.approx(0.5, rel=1e-3)
    assert row["b_ratio"] == pytest.approx(1.0, rel=1e-3)
    assert row["rms_rel_err_main"] < 1e-6
    assert "ratio@n=1000,s=1000 (extrapolated)" in coef.columns
    assert SC._predict({"a": 1.0, "b": 0.0, "c": 0.0}, 5, 5) == 1.0
    y = SC.curve(row, "main", 1000, np.array([1.0, 100.0]))
    assert y[0] == pytest.approx(1e-3 + 1e-3 + 1e-4 + (1e-9 * 1000**1.5 if heavy else 0), rel=1e-3)
    assert y[1] > y[0]


def test_fit_all_insufficient_data() -> None:
    reps, ct = _reps_for_fit(False, 1.0)
    assert SC.fit_all(reps, ct.assign(comparability="iter_mismatch"))[0].empty
    one = reps[reps["variant"] == "main"]
    assert SC.fit_all(one, ct)[0].empty  # needs both variants
    few = reps[reps["n_nodes"] == 10]
    assert SC.fit_all(few, ct)[0].empty
    assert SC.curve(pd.Series({"a_main": np.nan}), "main", 10, np.array([1.0]))[0] == 0.0
