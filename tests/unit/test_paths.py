# SPDX-FileCopyrightText: Martijn Govers <martygovers@hotmail.com>
#
# SPDX-License-Identifier: MPL-2.0

"""Host detection and locations, evaluated for other platforms by executing paths.py into a fresh namespace
(the imported module, which the other tests redirect to temp dirs, is left alone)."""

from __future__ import annotations

import runpy
import sys
from pathlib import Path

import pytest

from pgmbench import paths


def _fresh(monkeypatch: pytest.MonkeyPatch, platform: str) -> dict:
    monkeypatch.setattr(sys, "platform", platform)
    return runpy.run_path(str(Path(paths.__file__)))


@pytest.mark.parametrize(
    ("platform", "host", "venv"),
    [
        ("win32", "windows", ("Scripts", "python.exe")),
        ("darwin", "macos", ("bin", "python")),
        ("linux", "linux", ("bin", "python")),
        ("freebsd14", "linux", ("bin", "python")),
    ],
)
def test_host_and_venv_layout(monkeypatch: pytest.MonkeyPatch, platform: str, host: str, venv: tuple) -> None:
    ns = _fresh(monkeypatch, platform)
    assert ns["HOST"] == host and ns["VENV_PYTHON"] == venv
    assert ns["env_python"]("main") == ns["ENVS"].joinpath("main", *venv)
    assert ns["build_info_path"]("main") == ns["ENVS"] / "main" / "build_info.json"


def test_results_location(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.delenv("PGMBENCH_RESULTS", raising=False)
    ns = _fresh(monkeypatch, sys.platform)
    assert ns["RESULTS"] == (ns["ROOT"] / "results").resolve()
    monkeypatch.setenv("PGMBENCH_RESULTS", str(tmp_path / "scratch"))
    assert _fresh(monkeypatch, sys.platform)["RESULTS"] == (tmp_path / "scratch").resolve()
