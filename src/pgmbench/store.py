# SPDX-FileCopyrightText: Martijn Govers <martygovers@hotmail.com>
#
# SPDX-License-Identifier: MPL-2.0

"""SQLite result store, one database per campaign (``results/<campaign>/results.sqlite``).

A *trial* = one case in one pass: both variants prepared, validated (once per case), warmed up and
measured ``reps`` times each in interleaved ABBA order (plus optionally ``core_reps`` reps with PGM's benchmark
logger). A trial and all its measurements are written in a single transaction when the trial completes, so a
cancelled/killed trial leaves no partial rows and every measurement belongs to a fully completed trial.

The ``cases`` table is the campaign's frozen case list: resumes run exactly these cases, whatever the current
plan files / cost model say.
"""

from __future__ import annotations

import datetime as dt
import json
import sqlite3
from pathlib import Path

SCHEMA_VERSION = 2

SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS cases (
    case_id TEXT PRIMARY KEY, calc TEXT, method TEXT, symmetric INTEGER, topology TEXT, n_nodes INTEGER,
    batch TEXT, threading INTEGER, iterative INTEGER, est_cost REAL, spec TEXT
);
CREATE TABLE IF NOT EXISTS trials (
    trial_id INTEGER PRIMARY KEY AUTOINCREMENT, case_id TEXT NOT NULL, pass_idx INTEGER NOT NULL,
    session_id INTEGER, status TEXT NOT NULL,           -- complete | error
    started_at TEXT, finished_at TEXT, first_variant TEXT, fingerprint TEXT, note TEXT,
    UNIQUE(case_id, pass_idx)
);
-- plain wall-clock reps (no logger registered): the primary measurement
CREATE TABLE IF NOT EXISTS measurements (
    trial_id INTEGER NOT NULL, variant TEXT NOT NULL, rep INTEGER NOT NULL, seq INTEGER NOT NULL,
    init_wall REAL, init_cpu REAL, calc_wall REAL, calc_cpu REAL,  -- seconds (cpu: legacy, unused)
    init_cycles INTEGER, calc_cycles INTEGER,          -- process CPU time in TSC reference cycles
    sys_cpu_pct REAL,                                  -- CPU utilisation of the OTHER cores during the rep
    error TEXT, started_at TEXT,
    PRIMARY KEY (trial_id, variant, rep)
);
-- reps with PGM's benchmark logger: C++-side totals without the Python wrapper (never mixed with the above)
CREATE TABLE IF NOT EXISTS core_measurements (
    trial_id INTEGER NOT NULL, variant TEXT NOT NULL, rep INTEGER NOT NULL, seq INTEGER NOT NULL,
    init_wall REAL, calc_wall REAL, init_core REAL, calc_core REAL, init_cycles INTEGER, calc_cycles INTEGER,
    error TEXT, started_at TEXT,
    PRIMARY KEY (trial_id, variant, rep)
);
CREATE TABLE IF NOT EXISTS validation (
    case_id TEXT NOT NULL, variant TEXT NOT NULL, max_iter INTEGER, sample_iters TEXT, phases TEXT,
    summary TEXT, error TEXT, raw TEXT, created_at TEXT,
    PRIMARY KEY (case_id, variant)
);
CREATE TABLE IF NOT EXISTS pruned (case_id TEXT PRIMARY KEY, reason TEXT, created_at TEXT);
CREATE TABLE IF NOT EXISTS sessions (
    session_id INTEGER PRIMARY KEY AUTOINCREMENT, started_at TEXT, ended_at TEXT, end_reason TEXT,
    stop_at TEXT, host TEXT, bench_cpu INTEGER
);
CREATE VIEW IF NOT EXISTS v_measurements AS
    SELECT m.*, t.case_id, t.pass_idx, t.session_id, c.calc, c.method, c.symmetric, c.topology, c.n_nodes,
           c.batch, c.threading, c.iterative
    FROM measurements m JOIN trials t USING (trial_id) JOIN cases c USING (case_id)
    WHERE t.status = 'complete';
CREATE VIEW IF NOT EXISTS v_core_measurements AS
    SELECT m.*, t.case_id, t.pass_idx, t.session_id, c.calc, c.method, c.symmetric, c.topology, c.n_nodes,
           c.batch, c.threading, c.iterative
    FROM core_measurements m JOIN trials t USING (trial_id) JOIN cases c USING (case_id)
    WHERE t.status = 'complete';
-- comparability on iteration counts (batch max + per checked scenario). The analysis additionally compares
-- result values (validation.summary) within a tolerance.
DROP VIEW IF EXISTS v_comparable;
CREATE VIEW v_comparable AS
    SELECT a.case_id,
           CASE WHEN a.error IS NOT NULL OR b.error IS NOT NULL THEN 'error'
                WHEN c.iterative AND (a.max_iter IS NULL OR b.max_iter IS NULL) THEN 'iter_unknown'
                WHEN a.max_iter IS NOT b.max_iter THEN 'iter_mismatch'
                WHEN a.sample_iters IS NOT b.sample_iters THEN 'iter_mismatch'
                ELSE 'comparable' END AS comparability,
           a.max_iter AS main_max_iter, b.max_iter AS branch_max_iter
    FROM validation a JOIN validation b ON a.case_id = b.case_id AND a.variant = 'main' AND b.variant = 'branch'
         JOIN cases c ON c.case_id = a.case_id;
"""


def now() -> str:
    return dt.datetime.now().isoformat(timespec="seconds")


class Store:
    """Used by exactly one thread at a time (the runner thread, or the request thread before it starts)."""

    def __init__(self, path: Path, read_only: bool = False):
        self.path = path
        if read_only:  # no schema/WAL pragmas, no write locks: safe next to a running campaign
            self.db = sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True, check_same_thread=False)
            self.db.execute("PRAGMA busy_timeout=5000")
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(path, check_same_thread=False, isolation_level=None)
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("PRAGMA synchronous=NORMAL")
        self.db.executescript(SCHEMA)

    # ---- meta
    def get_meta(self, key: str):
        row = self.db.execute("SELECT value FROM meta WHERE key=?", (key,)).fetchone()
        return json.loads(row[0]) if row else None

    def set_meta(self, key: str, value) -> None:
        self.db.execute("INSERT OR REPLACE INTO meta VALUES (?, ?)", (key, json.dumps(value)))

    # ---- cases (frozen at campaign creation)
    def insert_cases(self, cases: list[dict]) -> None:
        self.db.execute("BEGIN")
        for c in cases:
            self.db.execute(
                "INSERT OR IGNORE INTO cases VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                (
                    c["id"],
                    c["calc"],
                    c["method"],
                    int(c["symmetric"]),
                    c["topology"],
                    c["n_nodes"],
                    str(c["batch"]),
                    c["threading"],
                    int(c["iterative"]),
                    c["cost"],
                    json.dumps(c),
                ),
            )
        self.db.execute("COMMIT")

    def load_cases(self) -> list[dict]:
        return [json.loads(r[0]) for r in self.db.execute("SELECT spec FROM cases")]

    # ---- sessions
    def start_session(self, stop_at: str | None, host: dict, bench_cpu: int | None) -> int:
        cur = self.db.execute(
            "INSERT INTO sessions (started_at, stop_at, host, bench_cpu) VALUES (?,?,?,?)",
            (now(), stop_at, json.dumps(host), bench_cpu),
        )
        assert cur.lastrowid is not None  # always set after an INSERT
        return cur.lastrowid

    def end_session(self, session_id: int, reason: str) -> None:
        self.db.execute("UPDATE sessions SET ended_at=?, end_reason=? WHERE session_id=?", (now(), reason, session_id))

    # ---- progress
    def done_keys(self) -> set[tuple[str, int]]:
        return {(r[0], r[1]) for r in self.db.execute("SELECT case_id, pass_idx FROM trials")}

    def pruned(self) -> dict[str, str]:
        return dict(self.db.execute("SELECT case_id, reason FROM pruned"))

    def prune(self, case_id: str, reason: str) -> None:
        self.db.execute("INSERT OR IGNORE INTO pruned VALUES (?,?,?)", (case_id, reason, now()))

    def validated(self) -> set[str]:
        return {r[0] for r in self.db.execute("SELECT case_id FROM validation GROUP BY case_id HAVING COUNT(*) >= 2")}

    def crash_counts(self) -> dict[str, int]:
        """Worker crashes per case over all sessions (error trials recorded by the runner's crash handler)."""
        return {
            r[0]: r[1]
            for r in self.db.execute(
                "SELECT case_id, COUNT(*) FROM trials WHERE status='error' AND (note LIKE 'WorkerDied:%' OR "
                "note LIKE 'WorkerError:%' OR note LIKE 'OSError:%') GROUP BY case_id"
            )
        }

    def first_fingerprint(self, case_id: str) -> str | None:
        row = self.db.execute(
            "SELECT fingerprint FROM trials WHERE case_id=? AND fingerprint IS NOT NULL ORDER BY trial_id LIMIT 1",
            (case_id,),
        ).fetchone()
        return row[0] if row else None

    def save_validation(self, case_id: str, variant: str, v: dict) -> None:
        summary = v.get("summary") or {}
        if "samples" in v:
            summary = {
                **summary,
                "sample_u_pu_mean": [s.get("u_pu_mean") for s in v["samples"]],
                "sample_scenarios": [s.get("scenario") for s in v["samples"]],
                "all_scenarios_checked": v.get("all_scenarios_checked"),
            }
        self.db.execute(
            "INSERT OR REPLACE INTO validation VALUES (?,?,?,?,?,?,?,?,?)",
            (
                case_id,
                variant,
                v.get("max_iter"),
                json.dumps([s.get("iter") for s in v["samples"]]) if "samples" in v else None,
                json.dumps(v.get("phases")),
                json.dumps(summary),
                v.get("error"),
                v.get("raw_log_head"),
                now(),
            ),
        )

    def save_trial(self, trial: dict, measurements: list[dict], core: list[dict] | None = None) -> None:
        self.db.execute("BEGIN")
        try:
            cur = self.db.execute(
                "INSERT INTO trials (case_id, pass_idx, session_id, status, started_at, finished_at, first_variant,"
                " fingerprint, note) VALUES (?,?,?,?,?,?,?,?,?)",
                (
                    trial["case_id"],
                    trial["pass_idx"],
                    trial["session_id"],
                    trial["status"],
                    trial["started_at"],
                    now(),
                    trial.get("first_variant"),
                    trial.get("fingerprint"),
                    trial.get("note"),
                ),
            )
            tid = cur.lastrowid
            for m in measurements:
                self.db.execute(
                    "INSERT INTO measurements VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    (
                        tid,
                        m["variant"],
                        m["rep"],
                        m["seq"],
                        m.get("init_wall"),
                        None,
                        m.get("calc_wall"),
                        None,
                        m.get("init_cycles"),
                        m.get("calc_cycles"),
                        m.get("sys_cpu_pct"),
                        m.get("error"),
                        m.get("started_at"),
                    ),
                )
            for m in core or []:
                self.db.execute(
                    "INSERT INTO core_measurements VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                    (
                        tid,
                        m["variant"],
                        m["rep"],
                        m["seq"],
                        m.get("init_wall"),
                        m.get("calc_wall"),
                        m.get("init_core"),
                        m.get("calc_core"),
                        m.get("init_cycles"),
                        m.get("calc_cycles"),
                        m.get("error"),
                        m.get("started_at"),
                    ),
                )
            self.db.execute("COMMIT")
        except BaseException:
            self.db.execute("ROLLBACK")
            raise

    def counts(self) -> dict:
        q = self.db.execute
        return {
            "cases": q("SELECT COUNT(*) FROM cases").fetchone()[0],
            "trials_complete": q("SELECT COUNT(*) FROM trials WHERE status='complete'").fetchone()[0],
            "trials_error": q("SELECT COUNT(*) FROM trials WHERE status='error'").fetchone()[0],
            "measurements": q("SELECT COUNT(*) FROM measurements").fetchone()[0],
            "pruned": q("SELECT COUNT(*) FROM pruned").fetchone()[0],
            "max_pass": q("SELECT COALESCE(MAX(pass_idx), -1) FROM trials").fetchone()[0],
            "comparability": dict(q("SELECT comparability, COUNT(*) FROM v_comparable GROUP BY 1").fetchall()),
        }

    def close(self) -> None:
        self.db.close()
