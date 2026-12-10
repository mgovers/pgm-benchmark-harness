# SPDX-FileCopyrightText: Martijn Govers <martygovers@hotmail.com>
#
# SPDX-License-Identifier: MPL-2.0

"""Opt-in end-to-end smoke test (``pytest --run-slow``): a real, tiny campaign with the real worker in the real
variant envs, run in-process (no server, no port). Results go to a temporary directory; the variant envs are
only read. Envs: ``PGMBENCH_SMOKE_ENVS``, default ``envs/`` of the main checkout (also when run from a worktree)."""

from __future__ import annotations

import os
from pathlib import Path

import pytest
from synth import write_plan

from pgmbench import paths, runner
from pgmbench.analysis import report, stats


def _envs_dir() -> Path:
    if os.environ.get("PGMBENCH_SMOKE_ENVS"):
        return Path(os.environ["PGMBENCH_SMOKE_ENVS"])
    root = Path(paths.__file__).resolve().parents[2]
    for cand in (root / "envs", *(p / "envs" for p in root.parents if (p / ".git").is_dir())):
        if (cand / "main" / "build_info.json").exists() and (cand / "branch" / "build_info.json").exists():
            return cand
    return root / "envs"


@pytest.mark.slow
def test_real_smoke_campaign(tree, monkeypatch: pytest.MonkeyPatch) -> None:
    envs = _envs_dir()
    if not (envs / "main" / "build_info.json").exists() or not (envs / "branch" / "build_info.json").exists():
        pytest.skip(f"no built main / branch envs in {envs}")
    monkeypatch.setattr(paths, "ENVS", envs)  # read-only use: build infos and the env interpreters
    monkeypatch.setattr(runner.sysinfo, "place_controller", lambda others: None)  # keep the test process as is
    plan = write_plan(
        tree.root / "configs",
        "e2e",
        {"passes": 1, "core_reps": 3, "max_rep_seconds": 5, "validate_samples": 4},
        {
            "calc": ["pf", "se"],
            "symmetric": [True, False],
            "topology": ["radial"],
            "n_nodes": [10],
            "batch": ["init", "single", 5],
        },
        {"pf": ["newton_raphson", "linear"], "se": ["iterative_linear"]},
    )
    r = runner.Runner()
    r.start("e2e", str(plan), "+10m")
    assert r.thread is not None
    r.thread.join(timeout=600)
    st = r.status()
    assert st["state"] == "finished", st
    assert st["trials_error"] == 0 and st["trials_complete"] == st["cases"]
    assert all(w["ok"] for w in st["workers"].values())
    assert st["comparability"].get("comparable", 0) == st["cases"]
    out = report.build_report("e2e", stats.Settings(preliminary=True))
    assert "pgmbench report: e2e" in out.read_text(encoding="utf-8")
    assert not (envs.parent / "results" / "e2e").exists()
