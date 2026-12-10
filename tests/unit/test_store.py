# SPDX-FileCopyrightText: Martijn Govers <martygovers@hotmail.com>
#
# SPDX-License-Identifier: MPL-2.0

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pytest
from synth import SMALL_DIMS, plan_raw

from pgmbench.plan import expand, plan_from_raw
from pgmbench.store import Store, now


@pytest.fixture
def store(tmp_path: Path):
    s = Store(tmp_path / "camp" / "results.sqlite")
    yield s
    s.close()


@pytest.fixture
def cases() -> list[dict]:
    return expand(plan_from_raw(plan_raw("st", SMALL_DIMS)))


def test_meta_roundtrip(store: Store) -> None:
    assert store.get_meta("missing") is None
    store.set_meta("plan", {"a": [1, 2], "b": None})
    store.set_meta("plan", {"a": [3]})  # replace
    assert store.get_meta("plan") == {"a": [3]}


def test_cases_roundtrip(store: Store, cases: list[dict]) -> None:
    store.insert_cases(cases)
    store.insert_cases(cases[:1])  # ignored duplicates
    loaded = sorted(store.load_cases(), key=lambda c: c["id"])
    assert loaded == sorted(cases, key=lambda c: c["id"])
    assert store.counts()["cases"] == len(cases)


def test_sessions(store: Store) -> None:
    sid = store.start_session("2026-12-02T07:30:00", {"host": "x"}, 3)
    store.end_session(sid, "plan complete")
    row = store.db.execute("SELECT stop_at, host, bench_cpu, end_reason, ended_at FROM sessions").fetchone()
    assert row[0] == "2026-12-02T07:30:00" and json.loads(row[1]) == {"host": "x"} and row[2] == 3
    assert row[3] == "plan complete" and row[4]


def _trial(case_id: str, pass_idx: int, status: str = "complete", **kw) -> dict:
    return {"case_id": case_id, "pass_idx": pass_idx, "session_id": 1, "status": status, "started_at": now(), **kw}


def test_trials_and_views(store: Store, cases: list[dict]) -> None:
    store.insert_cases(cases)
    c = cases[0]["id"]
    ms = [
        {"variant": v, "rep": r, "seq": 2 * r + i, "init_wall": 0.1, "calc_wall": 0.2}
        for r in range(3)
        for i, v in enumerate(("main", "branch"))
    ]
    core = [{"variant": "main", "rep": 0, "seq": 6, "init_core": 0.05, "calc_core": 0.1}]
    store.save_trial(_trial(c, 0, fingerprint="fp1", first_variant="main"), ms, core)
    store.save_trial(_trial(c, 1, note="WorkerDied: x", status="error"), [])
    store.save_trial(_trial(c, 2, note="TimeoutError: y", status="error"), [])
    store.save_trial(_trial(cases[1]["id"], 0, note="OSError: z", status="error"), [])
    assert store.done_keys() == {(c, 0), (c, 1), (c, 2), (cases[1]["id"], 0)}
    # TimeoutError is not a crash (it prunes the case immediately instead)
    assert store.crash_counts() == {c: 1, cases[1]["id"]: 1}
    assert store.first_fingerprint(c) == "fp1"
    assert store.first_fingerprint(cases[1]["id"]) is None
    # only complete trials appear in the measurement views
    assert store.db.execute("SELECT COUNT(*) FROM v_measurements").fetchone()[0] == 6
    assert store.db.execute("SELECT COUNT(*) FROM v_core_measurements").fetchone()[0] == 1
    cnt = store.counts()
    assert (cnt["trials_complete"], cnt["trials_error"], cnt["measurements"], cnt["max_pass"]) == (1, 3, 6, 2)


def test_save_trial_is_atomic(store: Store, cases: list[dict]) -> None:
    store.insert_cases(cases)
    c = cases[0]["id"]
    bad = [{"variant": "main", "rep": 0, "seq": 0}, {"variant": "main", "rep": 0, "seq": 1}]  # duplicate key
    with pytest.raises(sqlite3.IntegrityError):
        store.save_trial(_trial(c, 0), bad)
    assert store.done_keys() == set()  # rolled back: no trial without its measurements
    with pytest.raises(KeyError):
        store.save_trial(_trial(c, 0), [{"rep": 0, "seq": 0}])
    assert store.counts()["measurements"] == 0
    store.save_trial(_trial(c, 0), [])
    with pytest.raises(sqlite3.IntegrityError):  # one trial per (case, pass)
        store.save_trial(_trial(c, 0), [])


def test_pruned(store: Store) -> None:
    store.prune("a", "too_slow: x")
    store.prune("a", "crash: ignored, first reason wins")
    assert store.pruned() == {"a": "too_slow: x"}


def test_validation_and_comparability(store: Store, cases: list[dict]) -> None:
    store.insert_cases(cases)
    iterative = [c for c in cases if c["iterative"]]
    a, b, c, d = (x["id"] for x in iterative[:4])
    samples = {"samples": [{"scenario": 0, "iter": 3, "u_pu_mean": 1.0}], "all_scenarios_checked": True}
    for v in ("main", "branch"):
        store.save_validation(a, v, {"max_iter": 3, "summary": {"u_pu_mean": 1.0}, **samples})
        store.save_validation(b, v, {"max_iter": 3 if v == "main" else 4, **samples})
        store.save_validation(c, v, {"max_iter": None})
    store.save_validation(d, "main", {"error": "boom"})
    store.save_validation(d, "branch", {"max_iter": 2})
    assert store.validated() == {a, b, c, d}
    comp = dict(store.db.execute("SELECT case_id, comparability FROM v_comparable").fetchall())
    assert comp == {a: "comparable", b: "iter_mismatch", c: "iter_unknown", d: "error"}
    summary = json.loads(store.db.execute("SELECT summary FROM validation WHERE case_id=?", (a,)).fetchone()[0])
    assert summary["sample_u_pu_mean"] == [1.0] and summary["sample_scenarios"] == [0]
    assert summary["all_scenarios_checked"] is True and summary["u_pu_mean"] == 1.0
    assert store.counts()["comparability"] == {"comparable": 1, "iter_mismatch": 1, "iter_unknown": 1, "error": 1}


def test_read_only_store(tmp_path: Path, cases: list[dict]) -> None:
    path = tmp_path / "ro" / "results.sqlite"
    w = Store(path)
    w.insert_cases(cases)
    w.set_meta("k", 1)
    ro = Store(path, read_only=True)
    try:
        assert ro.get_meta("k") == 1
        assert len(ro.load_cases()) == len(cases)
        with pytest.raises(sqlite3.OperationalError):
            ro.set_meta("k", 2)
    finally:
        ro.close()
        w.close()
