"""Read a campaign database (read-only, safe while a run is writing to it) into pandas frames."""

from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from pgmbench import paths
from pgmbench.plan import expand, plan_from_raw

BATCH_ORDER = ["init", "single", "1", "10", "100", "1000", "10000", "100000"]


def batch_scenarios(b: str) -> int:
    """Number of scenarios a case calculates (init: 0, single: 1)."""
    special = {"init": 0, "single": 1}
    return special[str(b)] if str(b) in special else int(b)


@dataclass
class Campaign:
    name: str
    meta: dict
    plan_cases: pd.DataFrame  # all cases of the plan (incl. over-budget ones are absent)
    cases: pd.DataFrame
    trials: pd.DataFrame
    reps: pd.DataFrame  # one row per (trial, variant, rep) of completed trials, with case dims
    validation: pd.DataFrame
    comparable: pd.DataFrame
    pruned: pd.DataFrame
    sessions: pd.DataFrame


def _connect(db: Path) -> sqlite3.Connection:
    # read-only + no locks taken that could block the writer (WAL readers never block writers)
    return sqlite3.connect(f"file:{db.as_posix()}?mode=ro", uri=True)


def load(campaign: str) -> Campaign:
    db = paths.RESULTS / campaign / "results.sqlite"
    if not db.exists():
        raise FileNotFoundError(db)
    con = _connect(db)
    q = lambda sql: pd.read_sql_query(sql, con)  # noqa: E731
    meta = {k: json.loads(v) for k, v in con.execute("SELECT key, value FROM meta")}
    cases = q("SELECT * FROM cases")
    trials = q("SELECT * FROM trials")
    reps = q("SELECT * FROM v_measurements")
    validation = q("SELECT * FROM validation")
    comparable = q("SELECT * FROM v_comparable")
    pruned = q("SELECT * FROM pruned")
    sessions = q("SELECT * FROM sessions")
    con.close()

    plan_cases = pd.DataFrame(expand(plan_from_raw(meta["plan"]))) if "plan" in meta else cases
    for df in (cases, reps):
        df["batch"] = df["batch"].astype(str)
        df["symmetric"] = df["symmetric"].astype(bool)
        df["scenarios"] = df["batch"].map(batch_scenarios)
    if "batch" in plan_cases:
        plan_cases["batch"] = plan_cases["batch"].astype(str)
        plan_cases["case_id"] = plan_cases["id"]

    if len(reps):
        # the timed quantity: model construction for init-only cases, the calculation otherwise
        is_init = reps["batch"] == "init"
        reps["t"] = np.where(is_init, reps["init_wall"], reps["calc_wall"])
        reps["cycles"] = np.where(is_init, reps["init_cycles"], reps["calc_cycles"]).astype(float)
        reps["t_total"] = reps["init_wall"] + reps["calc_wall"].fillna(0.0)
        reps["ghz"] = reps["cycles"] / reps["t"] / 1e9  # effective clock while measured
        reps["started"] = pd.to_datetime(reps["started_at"])
    return Campaign(campaign, meta, plan_cases, cases, trials, reps, validation, comparable, pruned, sessions)
