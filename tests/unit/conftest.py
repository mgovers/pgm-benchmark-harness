# SPDX-FileCopyrightText: Martijn Govers <martygovers@hotmail.com>
#
# SPDX-License-Identifier: MPL-2.0

"""Shared fixtures. Every test runs against a private results/envs/builds tree under tmp_path: nothing ever
touches the checkout's results/ directory (campaign data) or its variant envs."""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from pathlib import Path

import pytest

from pgmbench import build, paths, runner
from pgmbench.analysis import report

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:  # helper modules (synth, fakes) next to the tests
    sys.path.insert(0, str(HERE))


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption("--run-slow", action="store_true", help="also run slow end-to-end tests (real PGM builds)")


def pytest_configure(config: pytest.Config) -> None:
    config.addinivalue_line("markers", "slow: end-to-end test with real variant envs (opt-in: --run-slow)")


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    if config.getoption("--run-slow") or os.environ.get("PGMBENCH_RUN_SLOW") == "1":
        return
    skip = pytest.mark.skip(reason="slow end-to-end test: pass --run-slow (or PGMBENCH_RUN_SLOW=1)")
    for item in items:
        if "slow" in item.keywords:
            item.add_marker(skip)


@dataclass
class Tree:
    root: Path
    results: Path
    envs: Path
    builds: Path


@pytest.fixture(autouse=True)
def _no_outer_git(monkeypatch: pytest.MonkeyPatch) -> None:
    """Tests that use git on a throwaway repo must not see the outer repository: under a pre-commit hook
    (`git commit -a`) GIT_INDEX_FILE etc. point at this repo, and `git -C <tmp> add` would write into it."""
    for k in list(os.environ):
        if k.startswith("GIT_"):
            monkeypatch.delenv(k)


@pytest.fixture(autouse=True)
def tree(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Tree:
    t = Tree(tmp_path, tmp_path / "results", tmp_path / "envs", tmp_path / "builds")
    monkeypatch.setattr(paths, "RESULTS", t.results)
    monkeypatch.setattr(paths, "ENVS", t.envs)
    monkeypatch.setattr(paths, "BUILDS", t.builds)
    monkeypatch.setattr(paths, "CACHE", tmp_path / "cache")
    active = t.results / ".active.json"
    monkeypatch.setattr(build, "ACTIVE_FILE", active)
    monkeypatch.setattr(runner, "ACTIVE_FILE", active)
    monkeypatch.delenv("PGMBENCH_HOST", raising=False)
    build._wslpath.cache_clear()
    report._AA_CACHE.clear()
    return t
