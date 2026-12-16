# SPDX-FileCopyrightText: Martijn Govers <martygovers@hotmail.com>
#
# SPDX-License-Identifier: MPL-2.0

"""Read a campaign database (read-only, safe while a run is writing to it) into pandas frames."""

from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from pgmbench import paths

# relative difference of mean u_pu between the variants above which results count as different
RESULT_TOL = 1e-6

# display names of the grid topologies (case ids and stored data keep the short plan names), in display order:
# radial first (the most relevant use), then by meshing. Also the reference level of the effects model.
TOPOLOGY_LABEL = {"radial": "radial", "light": "lightly meshed", "heavy": "heavily meshed"}
TOPOLOGY_ORDER = list(TOPOLOGY_LABEL.values())
HEAVY = TOPOLOGY_LABEL["heavy"]


def topology_key(t: str) -> int:
    return TOPOLOGY_ORDER.index(t) if t in TOPOLOGY_ORDER else len(TOPOLOGY_ORDER)


def batch_scenarios(b: str) -> int:
    """Number of scenarios a case calculates (init: 0, single: 1)."""
    special = {"init": 0, "single": 1}
    return special[str(b)] if str(b) in special else int(b)


def batch_order(values) -> list[str]:
    return sorted({str(v) for v in values}, key=lambda b: (b != "init", b != "single", int(b) if b.isdigit() else 0))


@dataclass
class Campaign:
    name: str
    meta: dict
    cases: pd.DataFrame  # the campaign's frozen case list, with dimensions
    trials: pd.DataFrame
    reps: pd.DataFrame  # plain wall-clock reps of completed trials, with case dims
    core: pd.DataFrame  # benchmark-logger reps (C++ core time) of completed trials
    validation: pd.DataFrame
    comparable: pd.DataFrame  # case_id -> comparability (+ details)
    pruned: pd.DataFrame
    sessions: pd.DataFrame


def _connect(db: Path) -> sqlite3.Connection:
    # read-only; WAL readers never block the writer
    return sqlite3.connect(f"file:{db.as_posix()}?mode=ro", uri=True)


def _case_dims(df: pd.DataFrame, specs: dict) -> pd.DataFrame:
    df["batch"] = df["batch"].astype(str)
    df["symmetric"] = df["symmetric"].astype(bool)
    df["topology"] = df["topology"].map(lambda t: TOPOLOGY_LABEL.get(t, t))
    df["scenarios"] = df["batch"].map(batch_scenarios)
    df["load_scale"] = df["case_id"].map(lambda c: float(specs.get(c, {}).get("load_scale", 1.0)))
    return df


def _comparability(validation: pd.DataFrame, view: pd.DataFrame) -> pd.DataFrame:
    """Iteration counts (SQL view) + result values (summary JSON) -> one row per case."""
    comp = (
        view.set_index("case_id").copy()
        if len(view)
        else pd.DataFrame(columns=["comparability", "main_max_iter", "branch_max_iter"]).rename_axis("case_id")
    )
    if len(validation) == 0:
        return comp
    summ = {(r.case_id, r.variant): json.loads(r.summary) if r.summary else {} for r in validation.itertuples()}
    rel, checked, has_results = {}, {}, {}
    for cid in comp.index:
        a, b = summ.get((cid, "main"), {}), summ.get((cid, "branch"), {})
        va = [a.get("u_pu_mean")] + list(a.get("sample_u_pu_mean") or [])
        vb = [b.get("u_pu_mean")] + list(b.get("sample_u_pu_mean") or [])
        diffs = [abs(x - y) / max(abs(x), 1e-12) for x, y in zip(va, vb) if x is not None and y is not None]
        rel[cid] = max(diffs) if diffs else np.nan
        has_results[cid] = bool(a) or bool(b)  # init-only cases produce no results
        checked[cid] = (
            "all" if a.get("all_scenarios_checked") else ("n/a" if "sample_u_pu_mean" not in a else "sampled")
        )
    comp["result_max_rel_diff"] = pd.Series(rel)
    comp["iter_check"] = pd.Series(checked)
    # NaN (a result missing or not finite in one build) is not evidence of equality; init-only cases have none
    bad = (
        (comp["comparability"] == "comparable")
        & pd.Series(has_results).reindex(comp.index, fill_value=False)
        & ~(comp["result_max_rel_diff"] <= RESULT_TOL)
    )
    comp.loc[bad, "comparability"] = "result_mismatch"
    return comp


def _timed(df: pd.DataFrame, wall: tuple[str, str], cycles: tuple[str, str] | None) -> pd.DataFrame:
    is_init = df["batch"] == "init"
    # float: with only init cases the calc column is all None (object dtype) and so would t be
    df["t"] = np.where(is_init, df[wall[0]], df[wall[1]]).astype(float)
    if cycles:
        df["cycles"] = np.where(is_init, df[cycles[0]], df[cycles[1]]).astype(float)
    df["started"] = pd.to_datetime(df["started_at"])
    return df


def load(campaign: str) -> Campaign:
    db = paths.RESULTS / campaign / "results.sqlite"
    if not db.exists():
        raise FileNotFoundError(db)
    con = _connect(db)
    q = lambda sql: pd.read_sql_query(sql, con)
    tables = {r[0] for r in con.execute("SELECT name FROM sqlite_master")}
    meta = {k: json.loads(v) for k, v in con.execute("SELECT key, value FROM meta")}
    cases = q("SELECT * FROM cases")
    specs = {r.case_id: json.loads(r.spec) for r in cases.itertuples()}
    trials = q("SELECT * FROM trials")
    reps = q("SELECT * FROM v_measurements")
    core = q("SELECT * FROM v_core_measurements") if "v_core_measurements" in tables else pd.DataFrame()
    validation = q("SELECT * FROM validation")
    comparable = _comparability(validation, q("SELECT * FROM v_comparable"))
    pruned = q("SELECT * FROM pruned")
    sessions = q("SELECT * FROM sessions")
    con.close()

    cases = _case_dims(cases, specs)
    if len(reps):
        reps = _timed(_case_dims(reps, specs), ("init_wall", "calc_wall"), ("init_cycles", "calc_cycles"))
    if len(core):
        core = _case_dims(core, specs)
        core = _timed(core, ("init_core", "calc_core"), ("init_cycles", "calc_cycles"))
        core["t_wall"] = np.where(core["batch"] == "init", core["init_wall"], core["calc_wall"])
    return Campaign(campaign, meta, cases, trials, reps, core, validation, comparable.reset_index(), pruned, sessions)
