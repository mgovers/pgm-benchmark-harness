# SPDX-FileCopyrightText: Martijn Govers <martygovers@hotmail.com>
#
# SPDX-License-Identifier: MPL-2.0

from __future__ import annotations

import dataclasses
import math
from typing import Any

import numpy as np
import pandas as pd
import pytest
from scipy import stats as sps
from synth import make_campaign

from pgmbench.analysis import load as L
from pgmbench.analysis import stats as S


# ------------------------------------------------------------------ building blocks
def test_bh_matches_reference() -> None:
    p = [0.01, 0.04, 0.03, 0.005, np.nan]
    q = S.bh(p)
    # reference: q_(i) = min_{j>=i} p_(j) * m / j over the 4 non-NaN values
    assert q[:4] == pytest.approx([0.02, 0.04, 0.04, 0.02])
    assert np.isnan(q[4])
    assert np.all(np.isnan(S.bh([np.nan, np.nan])))
    assert S.bh([0.9, 0.95]).max() <= 1.0
    assert S.bh([]).size == 0


def test_summarize_against_scipy() -> None:
    s = S.Settings(margin=0.02)
    assert S.summarize([], s) == {"n": 0}
    one = S.summarize([math.log(1.1)], s)
    assert one["n"] == 1 and one["ratio"] == pytest.approx(1.1) and "ci90_lo" not in one
    x = np.array([0.01, 0.03, 0.02, 0.025, np.inf])
    r = S.summarize(x, s)
    xf = x[:4]
    assert r["n"] == 4
    assert r["ratio"] == pytest.approx(math.exp(xf.mean()))
    assert r["median_ratio"] == pytest.approx(math.exp(np.median(xf)))
    se = xf.std(ddof=1) / 2
    t90 = sps.t.ppf(0.95, 3)
    assert r["ci90_lo"] == pytest.approx(math.exp(xf.mean() - t90 * se))
    assert r["ci95_hi"] == pytest.approx(math.exp(xf.mean() + sps.t.ppf(0.975, 3) * se))
    assert r["p_regression"] == pytest.approx(sps.ttest_1samp(xf, 0, alternative="greater").pvalue)
    assert r["p_improvement"] == pytest.approx(sps.ttest_1samp(xf, 0, alternative="less").pvalue)
    d = math.log(1.02)
    tost = max(sps.ttest_1samp(xf, -d, alternative="greater").pvalue, sps.ttest_1samp(xf, d, alternative="less").pvalue)
    assert r["p_equivalence"] == pytest.approx(tost)
    assert r["sd_pct"] == pytest.approx(100 * xf.std(ddof=1))


def _row(lo: float, hi: float, qr: float = 1, qi: float = 1, qe: float = 1) -> dict:
    return {"ci90_lo": lo, "ci90_hi": hi, "q_regression": qr, "q_improvement": qi, "q_equivalence": qe}


@pytest.mark.parametrize(
    ("row", "expected"),
    [
        ({"q_regression": np.nan}, "insufficient trials"),
        (_row(0.995, 1.005, qr=0.01, qe=0.01), "equivalent"),  # tiny significant change: equivalent first
        (_row(1.03, 1.05, qr=0.01), "regression"),
        (_row(1.01, 1.05, qr=0.01), "possible regression"),
        (_row(0.95, 0.97, qi=0.01), "improvement"),
        (_row(0.95, 0.99, qi=0.01), "possible improvement"),
        (_row(0.97, 1.03, qe=0.01), "equivalent"),
        (_row(0.9, 1.1), "inconclusive"),
    ],
)
def test_verdict_rules(row: dict, expected: str) -> None:
    assert S.verdict(row, S.Settings()) == expected


def test_settings() -> None:
    assert S.Settings().column == "t" and S.Settings(metric="cycles").column == "cycles"
    assert S.Settings().plot_min_trials == S.MIN_TRIALS and S.Settings(preliminary=True).plot_min_trials == 1


def _reps(rows: list[dict[str, Any]]) -> pd.DataFrame:
    df = pd.DataFrame(rows)
    df["started"] = pd.Timestamp("2026-12-01")
    for c in ("error", "cycles"):
        if c not in df:
            df[c] = None if c == "error" else np.nan
    return df


def test_screen_noise_pooled_and_per_slot_rate() -> None:
    s = S.Settings()
    rows: list[dict[str, Any]] = []
    for trial in range(4):
        for v, hz in (("main", 3e9), ("branch", 3e9)):
            for rep in range(3):
                frac = 0.5 if (trial, v, rep) == (0, "main", 0) else 1.0
                rows.append(
                    {
                        "trial_id": trial,
                        "case_id": "c",
                        "pass_idx": trial,
                        "variant": v,
                        "rep": rep,
                        "t": 0.1,
                        "cycles": 0.1 * hz * frac,
                    }
                )
    out = S.screen_noise(_reps(rows), s)
    assert out["noisy"].sum() == 1 and not out.loc[out["noisy"], "use"].any()
    assert out["use"].sum() == len(out) - 1
    kept = S.screen_noise(_reps(rows), dataclasses.replace(s, drop_noisy=False))
    assert kept["use"].all() and kept["noisy"].sum() == 1
    # WSL slot counts ns (1e9/s), Windows TSC cycles: a rate per slot, so neither is flagged
    for r in rows:
        if r["variant"] == "branch":
            r["cycles"] = float(r["cycles"]) / 3
    out = S.screen_noise(_reps(rows), s)
    assert out["noisy"].sum() == 1
    # too few long reps: no screening at all
    short = [dict(r, t=0.001) for r in rows]
    assert S.screen_noise(_reps(short), s)["sched_frac"].isna().all()


def test_trial_ratios_and_pairs() -> None:
    s = S.Settings()
    rows = [
        {"trial_id": 1, "case_id": "c", "pass_idx": 0, "variant": v, "rep": r, "t": t}
        for v, ts in (("main", [1.0, 2.0, 3.0]), ("branch", [1.0, 1.0, 1.0]))
        for r, t in enumerate(ts)
    ]
    reps = S.screen_noise(_reps(rows), s)
    tr = S.trial_ratios(reps, s)
    assert tr.loc[0, "main"] == 2.0 and tr.loc[0, "branch"] == 1.0
    assert tr.loc[0, "log_ratio"] == pytest.approx(math.log(0.5))
    assert S.trial_ratios(reps, dataclasses.replace(s, pair=("control", "main"))).empty
    assert S.trial_ratios(reps.assign(use=False), s).empty


def test_case_table_ground_truth(tree) -> None:
    make_campaign("c", control=True)
    camp = L.load("c")
    ct, _, _ = S.case_table(camp, S.Settings())
    v = ct.set_index("case_id")["verdict"]
    comp = ct.set_index("case_id")["comparability"]
    ok = comp == "comparable"
    lin = ct["case_id"].str.startswith("pf.linear.") & ok.to_numpy()
    nr = ct["case_id"].str.startswith("pf.newton_raphson.") & ok.to_numpy()
    noisy = ct["case_id"].str.contains(r"radial\.n10\.bsingle")
    assert (v[lin.to_numpy() & ~noisy.to_numpy()] == "improvement").all()
    assert (v[nr.to_numpy() & ~noisy.to_numpy()] == "regression").all()
    assert (v[ct["case_id"].str.startswith("se.").to_numpy() & ok.to_numpy() & ~noisy.to_numpy()] == "equivalent").all()
    assert set(v[noisy.to_numpy()]) <= {"inconclusive", "equivalent", "possible improvement", "possible regression"}
    assert set(comp) == {"comparable", "iter_mismatch", "result_mismatch", "error"}
    assert (ct["trials"] == 3).all() and not ct["low_n"].any()
    assert ct["q_regression"].notna().all()
    assert ct["label"].str.contains(" n=").all()
    assert ct["main_s"].notna().all() and ct["branch_s"].notna().all()
    assert ct["noisy_frac"].max() > 0
    # A/A pair: no true differences
    aa, _, _ = S.case_table(camp, dataclasses.replace(S.Settings(), pair=("control", "main")))
    assert (aa["verdict"].isin(["equivalent", "inconclusive"])).mean() > 0.95
    # metrics
    cyc, _, _ = S.case_table(camp, S.Settings(metric="cycles"))
    core, _, _ = S.case_table(camp, S.Settings(metric="core"))
    assert len(cyc) == len(core) == len(ct)


def test_preliminary_vs_final(tree) -> None:
    make_campaign("one", trials=1)
    camp = L.load("one")
    final, _, _ = S.case_table(camp, S.Settings())
    prelim, _, _ = S.case_table(camp, S.Settings(preliminary=True))
    assert final["low_n"].all() and not final["in_plots"].any()
    assert (final["verdict"] == "insufficient trials").all()
    assert final["ci90_lo"].isna().all()  # stable schema without spread statistics
    assert S.usable(final).empty and len(S.usable(prelim)) > 0
    assert S.dimension_table(final, S.Settings()).empty
    dims = S.dimension_table(prelim, S.Settings(preliminary=True))
    assert len(dims) and set(dims["part"]) == {"calculation", "init (model construction)"}
    assert S.effects_model(final).empty


def test_case_table_without_data(tree) -> None:
    make_campaign("empty", trials=0, errors=False)
    camp = L.load("empty")
    assert all(df.empty for df in S.case_table(camp, S.Settings()))
    assert S.slots_in(camp) == []
    assert S.usable(pd.DataFrame()).empty


def test_dimension_table_and_effects(tree) -> None:
    make_campaign("d")
    camp = L.load("d")
    s = S.Settings()
    ct, _, _ = S.case_table(camp, s)
    dims = S.dimension_table(ct, s)
    calc = dims[(dims["dimension"] == "sym x method") & (dims["part"] == "calculation")].set_index("value")
    assert calc.loc["sym / linear", "verdict"] == "improvement"
    assert calc.loc["sym / newton_raphson", "verdict"] == "regression"
    assert calc.loc["sym / linear", "ratio"] == pytest.approx(0.94, abs=0.01)
    assert not ((dims["part"] != "calculation") & (dims["dimension"].str.endswith("method"))).any()
    assert dims["q_regression"].between(0, 1).all()
    eff = S.effects_model(ct)
    assert set(eff["subset"]) == {"sym", "asym"}
    sym = eff[eff["subset"] == "sym"].set_index("term")
    # pf.linear is the reference level; pf.newton_raphson is ~ +12.8% relative to it (1.06 / 0.94)
    assert sym.loc["[pf.newton_raphson]", "effect_pct"] == pytest.approx(100 * (1.06 / 0.94 - 1), abs=1.0)
    assert sym.loc["log10(n_nodes)", "ci95_lo_pct"] < 0 < sym.loc["log10(n_nodes)", "ci95_hi_pct"]


def test_aa_bias_statuses() -> None:
    s = S.Settings()

    def ct(ratios: list[float], verdicts: list[str] | None = None, half: float = 0.002) -> pd.DataFrame:
        r = np.array(ratios)
        return pd.DataFrame(
            {
                "ratio": r,
                "low_n": False,
                "ci90_lo": r * math.exp(-half),
                "ci90_hi": r * math.exp(half),
                "verdict": verdicts or ["equivalent"] * len(r),
            }
        )

    assert S.aa_bias(ct([1.0, 1.0]), s)["status"] == "too few cases"
    assert S.aa_bias(pd.DataFrame(), s)["cases"] == 0
    ok = S.aa_bias(ct([0.999, 1.001, 1.0, 1.002, 0.998]), s)
    assert ok["status"] == "ok" and ok["flags"] == [] and ok["median_ci90_halfwidth_pct"] > 0
    shift = S.aa_bias(ct([1.004, 1.005, 1.006, 1.005, 1.004]), s)
    assert shift["status"] == "shift" and "small but significant" in shift["flags"][0]
    big = S.aa_bias(ct([1.03, 1.031, 1.029, 1.03]), s)
    assert big["status"] == "bias suspected" and "systematic A/A shift" in big["flags"][0]
    many = S.aa_bias(
        ct(
            [0.98, 1.02, 0.98, 1.02, 1.0],
            ["regression", "improvement", "possible regression", "regression", "equivalent"],
        ),
        s,
    )
    assert many["status"] == "bias suspected" and any("A/A cases significant" in f for f in many["flags"])


def test_order_effects(tree) -> None:
    make_campaign("o", control=True)
    camp = L.load("o")
    s = S.Settings()
    reps = S.screen_noise(camp.reps, s)
    oe = S.order_effects(reps, s)
    assert set(oe["effect"]) == {"position", "predecessor"}
    assert set(oe["slot"]) == {"main", "branch", "control"}
    assert "start" in set(oe["value"])
    assert S.order_effects(pd.DataFrame(), s).empty
    assert S.order_effects(reps.assign(use=False), s).empty
    single = reps.groupby("variant").head(1).assign(use=True)
    assert S.order_effects(single, s)["se_pct"].isna().all()
    assert S.slots_in(camp) == ["branch", "control", "main"]


def test_planned_trials(tree) -> None:
    make_campaign("p", control=True)
    camp = L.load("p")
    s = S.Settings()
    pt = S.planned_trials(camp, s, [("branch", "main"), ("control", "main")], target_ci=0.02, max_trials=12)
    assert set(pt.columns) >= {"trials_all", "cost", "bucket", "pooled_sd", "planned"}
    assert pt["planned"].between(S.MIN_TRIALS, 12).all()
    assert (pt["planned"] == S.MIN_TRIALS).all()  # SD ~0.3%: 3 trials reach a 2% half-width
    finer = S.planned_trials(camp, s, [("branch", "main")], target_ci=0.003, max_trials=12)
    assert finer["planned"].max() > S.MIN_TRIALS
    assert pt.groupby("bucket")["planned"].nunique().max() == 1  # one allocation per bucket
    tight = S.planned_trials(camp, s, [("branch", "main")], target_ci=1e-6, max_trials=7)
    assert (tight["planned"] == 7).all()


def test_planned_trials_without_reps(tree) -> None:
    make_campaign("e", trials=0)  # only the error trial
    camp = L.load("e")
    pt = S.planned_trials(camp, S.Settings(), [("branch", "main")], 0.02, 9)
    assert (pt["planned"] == 9).all() and pt["pooled_sd"].isna().all()
