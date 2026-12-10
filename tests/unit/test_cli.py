# SPDX-FileCopyrightText: Martijn Govers <martygovers@hotmail.com>
#
# SPDX-License-Identifier: MPL-2.0

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from synth import make_campaign, write_build_info

from pgmbench import build, cli, paths, sysinfo
from pgmbench.analysis import cli as acli
from pgmbench.analysis import report


@pytest.fixture
def calls(monkeypatch: pytest.MonkeyPatch) -> dict[str, list]:
    rec: dict[str, list] = {"build_all": [], "serve": [], "run_report": [], "low_impact": []}
    monkeypatch.setattr(
        build, "build_all", lambda repo, variants, force=False: rec["build_all"].append((repo, variants, force))
    )
    from pgmbench import server

    monkeypatch.setattr(server, "serve", lambda *a, **kw: rec["serve"].append((a, kw)))
    monkeypatch.setattr(acli, "run_report", lambda *a, **kw: rec["run_report"].append((a, kw)))
    monkeypatch.setattr(sysinfo, "low_impact_self", lambda: rec["low_impact"].append(1))
    monkeypatch.setattr(sysinfo, "place_controller", lambda others: None)
    return rec


def test_default_host(tree, monkeypatch: pytest.MonkeyPatch) -> None:
    assert cli._default_host() == "127.0.0.1"
    paths.RESULTS.mkdir(parents=True)
    f = paths.RESULTS / "server.toml"
    f.write_text('host = "0.0.0.0"\n', encoding="utf-8")
    assert cli._default_host() == "0.0.0.0"
    f.write_text("host = [broken", encoding="utf-8")
    assert cli._default_host() == "127.0.0.1"
    monkeypatch.setenv("PGMBENCH_HOST", "10.0.0.1")
    assert cli._default_host() == "10.0.0.1"


def test_serve_args(calls: dict[str, list]) -> None:
    cli.main(["serve"])
    a, kw = calls["serve"][-1]
    assert a == ("127.0.0.1", 8765)
    assert kw == {
        "start": None,
        "plan": None,
        "stop_at": None,
        "aa": None,
        "baseline": None,
        "candidate": None,
        "exit_when_done": False,
        "until_pass": None,
    }
    cli.main(
        [
            "serve",
            "--host",
            "0.0.0.0",
            "--port",
            "9000",
            "--start",
            "c",
            "--plan",
            "smoke",
            "--stop-at",
            "07:30",
            "--aa",
            "--baseline",
            "main-gcc",
            "--candidate",
            "branch-gcc",
            "--exit-when-done",
            "--until-pass",
            "2",
        ]
    )
    a, kw = calls["serve"][-1]
    assert a == ("0.0.0.0", 9000)
    assert kw["aa"] is True and kw["until_pass"] == 2 and kw["exit_when_done"] and kw["baseline"] == "main-gcc"
    with pytest.raises(SystemExit):
        cli.main(["serve", "--until-pass", "x"])


def test_no_command() -> None:
    with pytest.raises(SystemExit) as e:
        cli.main([])
    assert e.value.code == 2


def test_build_args(calls: dict[str, list], capsys: pytest.CaptureFixture[str]) -> None:
    cli.main(["build"])
    repo, variants, force = calls["build_all"][-1]
    assert list(variants) == ["main", "branch"] and not force and repo == paths.DEFAULT_PGM_REPO.resolve()
    cli.main(["build", "main-gcc", "--force", "--define", "old=abc@clang-cl"])
    _, variants, force = calls["build_all"][-1]
    assert list(variants) == ["main-gcc", "old"] and force
    assert variants["old"] == {"ref": "abc", "toolchain": "clang-cl"}
    cli.main(["build", "--define", "x=HEAD@{1}"])
    assert calls["build_all"][-1][1] == {"x": {"ref": "HEAD@{1}", "toolchain": "msvc"}}
    cli.main(["build", "main", "--low-impact"])
    assert calls["low_impact"] == [1]
    with pytest.raises(SystemExit):
        cli.main(["build", "nonexistent"])
    assert "unknown variant" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        cli.main(["build", "main-gcc", "--low-impact"])
    assert "--low-impact cannot keep WSL builds" in capsys.readouterr().err


def test_variants_listing(tree, capsys: pytest.CaptureFixture[str]) -> None:
    write_build_info("main", sha="1234567890abcdef", compiler="MSVC 19")
    cli.main(["variants"])
    out = capsys.readouterr().out
    assert "main" in out and "built 1234567890 MSVC 19" in out and "not built" in out


def test_plan_command(capsys: pytest.CaptureFixture[str]) -> None:
    cli.main(["plan", "tiny"])
    assert "cases after cost budget" in capsys.readouterr().out


def test_report_args(calls: dict[str, list]) -> None:
    cli.main(
        ["report", "a", "b", "--metric", "core", "--margin", "0.05", "--keep-noisy", "--watch", "2", "--preliminary"]
    )
    a, kw = calls["run_report"][-1]
    assert a == (["a", "b"],)
    assert kw == {"metric": "core", "margin": 0.05, "keep_noisy": True, "watch": 2.0, "preliminary": True}
    with pytest.raises(SystemExit):
        cli.main(["report", "a", "--metric", "time"])


def test_overview_command(tree, calls: dict[str, list], capsys: pytest.CaptureFixture[str]) -> None:
    make_campaign("a", trials=1)
    cli.main(["overview", "a", "--name", "mine", "--metric", "cycles", "--margin", "0.03"])
    assert (paths.RESULTS / "_overview" / "mine-cycles.html").exists()
    assert "overview: " in capsys.readouterr().out
    report._AA_CACHE.clear()


@pytest.mark.filterwarnings("ignore:'pgmbench.cli' found in sys.modules:RuntimeWarning")
def test_module_entry(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    import runpy
    import sys

    monkeypatch.setattr(sys, "argv", ["pgmbench", "plan", "tiny"])
    runpy.run_module("pgmbench.cli", run_name="__main__")
    assert "cases after cost budget" in capsys.readouterr().out


def test_headless_commands(monkeypatch: pytest.MonkeyPatch) -> None:
    from pgmbench import headless

    rec: list[tuple] = []

    def recorder(name: str, code: int) -> Any:
        def f(*a: Any, **kw: Any) -> int:
            rec.append((name, a, kw) if kw else (name, a))
            return code

        return f

    monkeypatch.setattr(headless, "run", recorder("run", 0))
    monkeypatch.setattr(headless, "show_status", recorder("status", 1))
    monkeypatch.setattr(headless, "stop_command", recorder("stop", 0))
    with pytest.raises(SystemExit) as e:
        cli.main(["run", "c", "--plan", "smoke", "--stop-at", "+8h", "--until-pass", "1", "--progress-every", "5"])
    assert e.value.code == 0
    assert rec[-1] == (
        "run",
        ("c",),
        {
            "plan": "smoke",
            "stop_at": "+8h",
            "aa": None,
            "baseline": None,
            "candidate": None,
            "until_pass": 1,
            "progress_every": 5.0,
        },
    )
    with pytest.raises(SystemExit) as e:
        cli.main(["status"])
    assert e.value.code == 1 and rec[-1] == ("status", (None, False))
    with pytest.raises(SystemExit):
        cli.main(["status", "c", "--json"])
    assert rec[-1] == ("status", ("c", True))
    with pytest.raises(SystemExit) as e:
        cli.main(["stop", "c", "--immediate"])
    assert e.value.code == 0 and rec[-1] == ("stop", ("c", True))


def test_overview_refresh_from_stored_list(
    tree, calls: dict[str, list], monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from pgmbench.analysis import overview

    built: list[tuple] = []

    def fake_build(camps: list[str], settings: Any, name: str) -> Path:
        built.append((camps, name))
        return paths.RESULTS / "x.html"

    monkeypatch.setattr(overview, "build_overview", fake_build)
    d = paths.RESULTS / "_overview"
    d.mkdir(parents=True)
    with pytest.raises(SystemExit):
        cli.main(["overview", "--name", "full"])
    err = capsys.readouterr().err
    assert "no overview 'full' yet" in err and "existing overviews: none" in err
    (d / "other.json").write_text('{"campaigns": ["z"]}', encoding="utf-8")
    (d / "full.json").write_text('{"no": "campaigns"}', encoding="utf-8")
    with pytest.raises(SystemExit):
        cli.main(["overview", "--name", "full"])
    assert "existing overviews: full, other" in capsys.readouterr().err
    (d / "full.json").write_text('{"campaigns": ["a", "b"]}', encoding="utf-8")
    cli.main(["overview", "--name", "full"])
    assert built == [(["a", "b"], "full")]
