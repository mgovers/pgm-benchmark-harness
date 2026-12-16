# SPDX-FileCopyrightText: Martijn Govers <martygovers@hotmail.com>
#
# SPDX-License-Identifier: MPL-2.0

"""Reproducibility record: capture (git, CPU name, machine, WSL; all external tools mocked), build-log parsing on
small synthetic logs, and the report-side descriptions including the 'unknown' paths of older campaigns."""

from __future__ import annotations

import hashlib
import json
import os
import platform
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pandas as pd
import pytest

from pgmbench import build, paths, repro

REAL_RUN = subprocess.run


def _fields(fields: list[repro.Field]) -> dict[str, tuple[str | None, str]]:
    return {label: (value, note) for label, value, note in fields}


def _raise(exc: BaseException) -> Any:
    def f(*a: Any, **kw: Any) -> Any:
        raise exc

    return f


# ------------------------------------------------------------------ capture
def test_git_state(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    r = tmp_path / "repo"
    r.mkdir()
    for args in (
        ["init", "-q", "-b", "work"],
        ["config", "user.email", "t@example.invalid"],
        ["config", "user.name", "t"],
    ):
        REAL_RUN(["git", "-C", str(r), *args], check=True, capture_output=True)
    (r / "f.txt").write_text("a", encoding="utf-8")
    REAL_RUN(["git", "-C", str(r), "add", "."], check=True, capture_output=True)
    REAL_RUN(["git", "-C", str(r), "commit", "-q", "-m", "c"], check=True, capture_output=True)
    g = repro.git_state(r)
    assert len(g["sha"]) == 40 and g["branch"] == "work" and g["dirty"] is False
    (r / "f.txt").write_text("b", encoding="utf-8")
    assert repro.git_state(r)["dirty"] is True
    monkeypatch.setattr(repro.subprocess, "run", _raise(OSError("no git")))
    assert repro.git_state(r) == {}
    monkeypatch.setattr(repro.subprocess, "run", _raise(subprocess.CalledProcessError(128, "git")))
    assert repro.git_state(r) == {}


def _platform(monkeypatch: pytest.MonkeyPatch, name: str) -> None:
    monkeypatch.setattr(repro, "sys", SimpleNamespace(platform=name, version=sys.version))


@pytest.mark.skipif(sys.platform != "win32", reason="Windows registry")
def test_cpu_model_windows(monkeypatch: pytest.MonkeyPatch) -> None:
    assert repro.cpu_model()  # the real registry value
    import winreg

    monkeypatch.setattr(winreg, "OpenKey", _raise(OSError("no key")))
    monkeypatch.setattr(repro.platform, "processor", lambda: "Intel64 Family 6")
    assert repro.cpu_model() == "Intel64 Family 6"  # fallback


def test_cpu_model_macos(monkeypatch: pytest.MonkeyPatch) -> None:
    _platform(monkeypatch, "darwin")
    calls: list[list[str]] = []

    def sysctl(cmd: list[str], **kw: Any) -> subprocess.CompletedProcess:
        calls.append(cmd)
        return subprocess.CompletedProcess(cmd, 0, "Apple M4 Pro\n", "")

    monkeypatch.setattr(repro.subprocess, "run", sysctl)
    assert repro.cpu_model() == "Apple M4 Pro" and calls == [["sysctl", "-n", "machdep.cpu.brand_string"]]
    monkeypatch.setattr(repro.subprocess, "run", lambda cmd, **kw: subprocess.CompletedProcess(cmd, 1, "", ""))
    assert repro.cpu_model() is None
    monkeypatch.setattr(repro.subprocess, "run", _raise(subprocess.TimeoutExpired("sysctl", 10)))
    monkeypatch.setattr(repro.platform, "processor", lambda: "")
    assert repro.cpu_model() is None


def test_cpu_model_linux(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    _platform(monkeypatch, "linux")
    cpuinfo = tmp_path / "cpuinfo"
    cpuinfo.write_text("processor\t: 0\nmodel name\t: AMD Ryzen 9 9950X 16-Core Processor\n", encoding="utf-8")
    monkeypatch.setattr(repro, "Path", lambda p: cpuinfo if p == "/proc/cpuinfo" else Path(p))
    assert repro.cpu_model() == "AMD Ryzen 9 9950X 16-Core Processor"
    cpuinfo.write_text("processor\t: 0\n", encoding="utf-8")  # e.g. some ARM kernels
    monkeypatch.setattr(repro.platform, "processor", lambda: "aarch64")
    assert repro.cpu_model() == "aarch64"
    cpuinfo.unlink()
    assert repro.cpu_model() == "aarch64"


def test_machine_info(monkeypatch: pytest.MonkeyPatch) -> None:
    m = repro.machine_info()
    assert m["logical_cpus"] >= 1 and m["memory_gb"] > 0 and m["controller_python"] == platform.python_version()
    monkeypatch.setattr(repro.platform, "freedesktop_os_release", lambda: {"PRETTY_NAME": "Ubuntu 24.04 LTS"})
    monkeypatch.setattr(repro.psutil, "cpu_freq", lambda: SimpleNamespace(max=0.0))
    m = repro.machine_info()
    assert m["os_release"] == "Ubuntu 24.04 LTS" and m["cpu_max_mhz"] is None
    monkeypatch.setattr(repro.platform, "freedesktop_os_release", _raise(OSError("no os-release")))
    monkeypatch.setattr(repro.psutil, "cpu_freq", lambda: SimpleNamespace(max=5400.4))
    m = repro.machine_info()
    assert m["os_release"] is None and m["cpu_max_mhz"] == 5400


def test_wsl_info(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PGMBENCH_WSL_DISTRO", "Ubuntu-24.04")
    out: dict[str, Any] = {"rc": 0, "stdout": "6.6.87.2-microsoft-standard-WSL2\nUbuntu 24.04.3 LTS\n"}
    monkeypatch.setattr(
        build, "wsl_run", lambda script, timeout=None: subprocess.CompletedProcess([], out["rc"], out["stdout"], "")
    )
    assert repro.wsl_info() == {
        "distro": "Ubuntu-24.04",
        "kernel": "6.6.87.2-microsoft-standard-WSL2",
        "os_release": "Ubuntu 24.04.3 LTS",
    }
    out["stdout"] = "6.6\n"
    assert repro.wsl_info()["os_release"] is None
    out["rc"] = 1
    assert repro.wsl_info() == {"distro": "Ubuntu-24.04", "kernel": None, "os_release": None}
    out["stdout"] = None  # type: ignore[assignment]
    out["rc"] = 0
    assert repro.wsl_info()["kernel"] is None
    monkeypatch.setattr(build, "wsl_run", _raise(OSError("no wsl.exe")))
    assert repro.wsl_info() == {"distro": "Ubuntu-24.04"}


def test_campaign_record(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(repro, "machine_info", lambda: {"hostname": "h"})
    monkeypatch.setattr(repro, "git_state", lambda repo: {"sha": "s"})
    monkeypatch.setattr(repro, "wsl_info", lambda: {"distro": "Ubuntu"})
    monkeypatch.setattr(repro, "build_details_for", lambda b: {"verified": False, "derived": b["variant"]})
    builds: dict[str, dict[str, Any]] = {
        "main": {"variant": "main", "build_details": {"verified": True, "cmake": "4.1"}},
        "branch": {"variant": "b"},
    }
    rec = repro.campaign_record(builds)
    assert rec == {
        "machine": {"hostname": "h"},
        "harness_git": {"sha": "s"},
        "builds": {"main": {"verified": True, "cmake": "4.1"}, "branch": {"verified": False, "derived": "b"}},
    }
    builds["branch"]["platform"] = "wsl"
    assert repro.campaign_record(builds)["wsl"] == {"distro": "Ubuntu"}


# ------------------------------------------------------------------ build logs
MSVC_CMD = (
    r"C:\VS\bin\cl.exe /nologo /TP -DPGM_X -IC:\b\src\include -external:IC:\eigen /O2 /Ob2 /DNDEBUG -std:c++20 "
    r"/EHsc /FoCMakeFiles\x.obj /FdTARGET_COMPILE_PDB -c C:\b\src\power_grid_model_c\src\handle.cpp"
)
GCC_CMD = (
    "/brew/bin/g++-16 -DPGM_X -I/b/include -isystem /eigen -O3 -DNDEBUG -std=c++20 -fPIC "
    "-MD -MT x.o -MF x.o.d -o x.o -c /b/src/power_grid_model_c/src/handle.cpp"
)
BUILD_LOG = f"""*** scikit-build-core 0.11.6 using CMake 4.1.2 (wheel)
-- CMake version: 4.1.2
Ninja version: 1.13.1
cmake -S . -B build '-G' 'Ninja' -DCMAKE_BUILD_TYPE:STRING=Release
-- The CXX compiler identification is GNU 16.1.0
-- Check for working CXX compiler: /brew/bin/g++-16 - skipped
VCToolsVersion=14.50.35717
Using CPython 3.13.9
 + numpy==2.5.5
@@compile_command="command": {json.dumps(GCC_CMD)}
"""


def test_parse_build_log() -> None:
    d = repro.parse_build_log(BUILD_LOG)
    assert d == {
        "cmake": "4.1.2",
        "scikit_build_core": "0.11.6",
        "ninja": "1.13.1",
        "build_type": "Release",
        "generator": "Ninja",
        "compiler_id": "GNU 16.1.0",
        "compiler_path": "/brew/bin/g++-16",
        "vctools_version": "14.50.35717",
        "python_full": "3.13.9",
        "numpy": "2.5.5",
        "cxx_flags": "-DPGM_X -O3 -DNDEBUG -std=c++20 -fPIC -MD",
    }
    assert repro.parse_build_log("nothing to see\n@@compile_command=not json") == {}
    assert repro.parse_build_log("") == {}


@pytest.mark.parametrize("line", ['"command": ', '"cmd": "x"', '"command": ["a"]x', ""])
def test_command_from_bad_entry_line(line: str) -> None:
    assert repro._command_from_entry_line(line) is None


def test_compile_flags() -> None:
    assert repro.compile_flags(MSVC_CMD) == "/nologo /TP -DPGM_X /O2 /Ob2 /DNDEBUG -std:c++20 /EHsc"
    assert repro.compile_flags(GCC_CMD) == "-DPGM_X -O3 -DNDEBUG -std=c++20 -fPIC -MD"
    clang_cl = r"clang-cl.exe /O2 -imsvcC:\inc @rsp.txt /clang:-march=x86-64-v3 -- C:\b\handle.cpp"
    assert repro.compile_flags(clang_cl) == "/O2 /clang:-march=x86-64-v3"


def test_library_compile_command(tmp_path: Path) -> None:
    f = tmp_path / "compile_commands.json"
    assert repro._library_compile_command(f) is None  # missing
    f.write_text("[", encoding="utf-8")
    assert repro._library_compile_command(f) is None  # broken
    entries = [
        {"file": "C:\\b\\tests\\x.cpp", "command": "tests"},
        {"file": "C:\\b\\power_grid_model_c\\src\\model.cpp", "command": "model"},
        {"file": "/b/power_grid_model_c/src/handle.cpp", "command": "handle"},
        {"command": "no file"},
    ]
    f.write_text(json.dumps(entries), encoding="utf-8")
    assert repro._library_compile_command(f) == "handle"  # first library TU by file name
    f.write_text(json.dumps(entries[:1]), encoding="utf-8")
    assert repro._library_compile_command(f) is None


def _build_dir(name: str = "v", log: str = BUILD_LOG, wheel: bytes | None = b"wheel") -> Path:
    d = paths.BUILDS / name
    (d / "dist").mkdir(parents=True)
    (d / "build.log").write_text(log, encoding="utf-8")
    if wheel is not None:
        (d / "dist" / "w.whl").write_bytes(wheel)
    return d


WHEEL_SHA = hashlib.sha256(b"wheel").hexdigest()


def test_build_details(tree) -> None:
    assert repro.build_details(paths.BUILDS / "none", WHEEL_SHA) == {"verified": False, "note": "no build log"}
    d = _build_dir(log=BUILD_LOG.replace("@@compile_command", "@@other"))
    assert not repro.build_details(d, None)["verified"]  # no wheel hash to verify against
    assert repro.build_details(d, "0" * 64) == {
        "verified": False,
        "note": "build log belongs to another build of this variant",
    }
    out = repro.build_details(d, WHEEL_SHA)  # verified by the wheel file in dist/
    assert out["verified"] and out["cmake"] == "4.1.2" and "cxx_flags" not in out
    cc = d / "src" / "build" / "compile_commands.json"
    cc.parent.mkdir(parents=True)
    cc.write_text(json.dumps([{"file": "/b/power_grid_model_c/src/a.cpp", "command": MSVC_CMD}]), encoding="utf-8")
    assert repro.build_details(d, WHEEL_SHA)["cxx_flags"].startswith("/nologo /TP")  # from compile_commands.json
    # WSL build: the log carries its wheel hash (the wheel itself lives inside WSL)
    w = _build_dir("w", log=BUILD_LOG + "@@wheel_sha256=abc\n", wheel=None)
    assert repro.build_details(w, "abc")["cxx_flags"] == "-DPGM_X -O3 -DNDEBUG -std=c++20 -fPIC -MD"
    assert not repro.build_details(w, "abd")["verified"]


def test_build_details_for(tree, monkeypatch: pytest.MonkeyPatch) -> None:
    assert repro.build_details_for({}) == {"verified": False, "note": "variant unknown"}
    _build_dir("main", log=BUILD_LOG.replace("@@compile_command", "@@x"))
    assert repro.build_details_for({"variant": "main-aa", "copy_of": "main", "wheel_sha256": WHEEL_SHA})["verified"]
    _build_dir("g", log="-- CMake version: 4.1\n@@wheel_sha256=abc\n", wheel=None)
    looked_up: list[str] = []

    def lookup(variant: str) -> str | None:
        looked_up.append(variant)
        return GCC_CMD if variant == "g" else None

    monkeypatch.setattr(repro, "_wsl_library_compile_command", lookup)
    out = repro.build_details_for({"variant": "g", "platform": "wsl", "wheel_sha256": "abc"})
    assert out["cxx_flags"].startswith("-DPGM_X") and looked_up == ["g"]
    _build_dir("g2", log="-- CMake version: 4.1\n@@wheel_sha256=abc\n", wheel=None)
    assert "cxx_flags" not in repro.build_details_for({"variant": "g2", "platform": "wsl", "wheel_sha256": "abc"})


def test_wsl_library_compile_command(monkeypatch: pytest.MonkeyPatch) -> None:
    scripts: list[str] = []
    res: dict[str, Any] = {"rc": 0, "out": f'"command": {json.dumps(GCC_CMD)}\n'}

    def fake(script: str, timeout: float | None = None) -> subprocess.CompletedProcess:
        scripts.append(script)
        return subprocess.CompletedProcess([], res["rc"], res["out"], "")

    monkeypatch.setattr(build, "wsl_run", fake)
    repro._wsl_library_compile_command.cache_clear()
    try:
        assert repro._wsl_library_compile_command("g") == GCC_CMD
        assert "builds/g/src/build/compile_commands.json" in scripts[0]
        res["rc"] = 1
        assert repro._wsl_library_compile_command("h") is None
        monkeypatch.setattr(build, "wsl_run", _raise(subprocess.TimeoutExpired("wsl", 60)))
        assert repro._wsl_library_compile_command("i") is None
    finally:
        repro._wsl_library_compile_command.cache_clear()


def test_env_numpy(tree) -> None:
    b = {"env": "main", "wheel_sha256": "w1"}
    assert repro._env_numpy(b) is None  # no env
    env = paths.ENVS / "main"
    env.mkdir(parents=True)
    (env / "build_info.json").write_text(json.dumps({"wheel_sha256": "w0"}), encoding="utf-8")
    assert repro._env_numpy(b) is None  # rebuilt since: not this campaign's wheel
    (env / "build_info.json").write_text(json.dumps({"wheel_sha256": "w1"}), encoding="utf-8")
    assert repro._env_numpy(b) is None  # no numpy installed
    (env / "lib" / "python3.13" / "site-packages" / "numpy-2.5.5.dist-info").mkdir(parents=True)
    assert repro._env_numpy({"variant": "main", "wheel_sha256": "w1"}) == "2.5.5"


# ------------------------------------------------------------------ report side
@pytest.mark.parametrize(
    ("build_rec", "details", "expected"),
    [
        ({}, {"compiler_id": "MSVC 19.50.35717.0"}, "MSVC 19.50.35717"),
        ({}, {"compiler_id": "Clang 21.1.0 with MSVC-like command-line"}, "clang-cl 21.1.0"),
        ({}, {"compiler_id": "GNU 16.1.0"}, "GNU 16.1.0"),
        ({"msvc": "Microsoft (R) C/C++ Optimizing Compiler Version 19.50.35717 for x64"}, None, "MSVC 19.50.35717"),
        ({"compiler": "g++-16 (Homebrew GCC 16.1.0) 16.1.0"}, {}, "GCC 16.1.0"),
        ({"compiler": "Ubuntu clang version 20.1.2"}, {}, "clang 20.1.2"),
        ({"compiler": "icpx 2025"}, {}, "icpx 2025"),
        ({"toolchain": "wsl-gcc"}, {}, "wsl-gcc"),
        ({}, None, "?"),
    ],
)
def test_compiler_short(build_rec: dict, details: dict | None, expected: str) -> None:
    assert repro.compiler_short(build_rec, details) == expected


def test_slot_details_sources(tree, monkeypatch: pytest.MonkeyPatch) -> None:
    meta = {
        "builds": {"main": {"variant": "main", "build_details": {"verified": True, "cmake": "4"}}, "branch": {}},
        "repro": {"builds": {"main": {"verified": True, "cmake": "5"}}},
    }
    assert repro.slot_details(meta, "main") == {"verified": True, "cmake": "5", "source": "recorded at campaign start"}
    meta["repro"] = None  # type: ignore[assignment]
    assert repro.slot_details(meta, "main")["source"] == "recorded at build time"
    d = repro.slot_details(meta, "branch")
    assert d["verified"] is False and d["source"].startswith("derived")


def test_describe_slot_recorded_windows() -> None:
    meta = {
        "builds": {
            "main": {
                "variant": "main",
                "env": "main",
                "toolchain": "msvc",
                "ref": "main",
                "branch_name": "feature/x",
                "dirty_ignored": True,
                "sha": "a" * 40,
                "msvc": "Compiler Version 19.50",
                "vctools_version": "14.50",
                "wheel": "w.whl",
                "numpy_pin": "2.5.5",
            }
        },
        "repro": {
            "builds": {
                "main": {
                    "verified": True,
                    "compiler_id": "MSVC 19.50",
                    "compiler_path": "C:/cl.exe",
                    "build_type": "Release",
                    "generator": "Ninja",
                    "cxx_flags": "/O2",
                    "cmake": "4.1",
                    "ninja": "1.13",
                    "python_full": "3.13.9",
                }
            }
        },
        "runtime": {"main": {"pgm_version": "1.13.0"}},
    }
    f = _fields(repro.describe_slot(meta, "main"))
    assert f["env [toolchain]"] == ("main [msvc]", "")
    assert f["PGM ref"][0] == "main (branch feature/x)" and "not built" in str(f["source state"][0])
    assert f["compiler (CMake id)"] == ("MSVC 19.50", "")  # recorded: no provenance note
    assert f["compiler path"] == ("C:/cl.exe", "") and f["MSVC toolset"] == ("14.50", "")
    assert f["build type / generator"][0] == "Release / Ninja" and f["CMake / Ninja / scikit-build-core"][0] == (
        "cmake 4.1, ninja 1.13"
    )
    assert f["LDFLAGS"][0] == "(not set by the harness)" and f["PGM version"][0] == "1.13.0"
    assert f["CXXFLAGS"][0] == "(not set by the harness)"
    assert f["Python"] == ("3.13.9", "") and f["numpy"] == ("2.5.5", "pinned at build time")
    assert f["build platform"][0] == "windows"


def test_describe_slot_unknown_and_derived(tree, monkeypatch: pytest.MonkeyPatch) -> None:
    # an older WSL campaign: nothing recorded, the build directory holds another build -> unknown
    b = {"variant": "g", "platform": "wsl", "toolchain": "wsl-gcc", "python": "3.13", "ld_library_path": "/brew/lib"}
    meta: dict[str, Any] = {"builds": {"main": b}}
    f = _fields(repro.describe_slot(meta, "main"))
    assert f["build platform"][0] == "WSL2 ?, kernel ? (at build time)"
    assert f["C++ runtime lib path"] == ("/brew/lib", "") and "MSVC toolset" not in f
    assert f["compiler (CMake id)"] == (None, "") and f["C++ flags (library TU)"] == (None, "")
    assert f["Python"][0] == "3.13.? (patch not recorded)" and f["numpy"] == (None, "")
    # derived from a verified build directory: values with a provenance note
    _build_dir("g", log=BUILD_LOG + "@@wheel_sha256=abc\n", wheel=None)
    b.update(wheel_sha256="abc", wsl_distro="Ubuntu", wsl_kernel="6.6")
    f = _fields(repro.describe_slot(meta, "main"))
    note = "derived from the build directory (wheel hash verified)"
    assert f["compiler (CMake id)"] == ("GNU 16.1.0", note) and f["compiler path"] == ("/brew/bin/g++-16", note)
    assert f["Python"] == ("3.13.9", note) and f["numpy"] == ("2.5.5", note)
    assert f["build platform"][0] == "WSL2 Ubuntu, kernel 6.6 (at build time)"
    # runtime versions from the worker hello win
    meta["runtime"] = {"main": {"python": "3.13.9", "numpy_version": "2.5.4"}}
    f = _fields(repro.describe_slot(meta, "main"))
    assert f["Python"] == ("3.13.9", "") and f["numpy"] == ("2.5.4", "")
    # numpy from a Windows env that still holds the wheel; no Python at all
    w = {"variant": "main", "env": "main", "wheel_sha256": "w1"}
    env = paths.ENVS / "main"
    (env / "Lib" / "site-packages" / "numpy-2.5.3.dist-info").mkdir(parents=True)
    (env / "build_info.json").write_text(json.dumps({"wheel_sha256": "w1"}), encoding="utf-8")
    f = _fields(repro.describe_slot({"builds": {"main": w}}, "main"))
    assert f["numpy"] == ("2.5.3", "derived from the env (still holds this wheel)") and f["Python"] == (None, "")


def _sessions(*hosts: Any, bench_cpu: list[Any] | None = None) -> pd.DataFrame:
    return pd.DataFrame({"host": list(hosts), "bench_cpu": bench_cpu or [2] * len(hosts)})


def test_describe_machine_recorded() -> None:
    meta = {
        "repro": {
            "machine": {
                "hostname": "bench",
                "os": "Windows-11",
                "os_version": "10.0.26100",
                "os_release": None,
                "cpu_model": "Intel Core Ultra 9",
                "cpu_id": "Intel64 Family 6",
                "physical_cores": 16,
                "logical_cpus": 22,
                "cpu_max_mhz": 3200,
                "memory_gb": 64.0,
                "controller_python": "3.14.8",
            },
            "harness_git": {"sha": "f" * 40, "branch": "main", "dirty": True},
            "wsl": {"distro": "Ubuntu", "kernel": "6.6", "os_release": None},
        },
        "harness": {"main.py": "1" * 16},
    }
    sessions = _sessions(json.dumps({"hostname": "bench"}), "not json", None, bench_cpu=[2, 4, None])
    f = _fields(repro.describe_machine(meta, sessions))
    assert f["hostname"][0] == "bench" and f["OS version"][0] == "10.0.26100"
    assert f["WSL"][0] == "Ubuntu (?), kernel 6.6" and f["CPU"] == ("Intel Core Ultra 9", "")
    assert f["cores / threads"][0] == "16 / 22" and f["max clock (OS-reported; base clock on Windows)"][0] == "3200 MHz"
    assert f["RAM"][0] == "64.0 GB" and f["benchmark core (logical processor)"][0] == "2, 4"
    assert f["harness commit"][0] == f"{'f' * 40} (dirty) on main"
    assert f["worker code fingerprint"][0] == f"main.py {'1' * 16}" and f["controller Python"][0] == "3.14.8"
    assert "WARNING" not in f


def test_describe_machine_older_campaign(monkeypatch: pytest.MonkeyPatch) -> None:
    builds = {
        "main": {"wsl_distro": "Ubuntu", "wsl_kernel": "6.6"},
        "branch": {"wsl_distro": "Ubuntu", "wsl_kernel": "6.6"},
    }
    other = {"hostname": "elsewhere", "processor": "x", "logical_cpus": 8, "memory_gb": 16}
    f = _fields(repro.describe_machine({"builds": builds}, _sessions(json.dumps(other))))
    assert f["hostname"][0] == "elsewhere" and f["CPU"] == (None, "") and f["cores / threads"][0] == "? / 8"
    assert f["WSL"][0] == "Ubuntu, kernel 6.6 (at build time; distro release not recorded)"
    assert f["harness commit"] == (None, "the worker code fingerprint identifies the measurement code")
    assert f["worker code fingerprint"][0] is None and f["controller Python"][0] is None
    # the same machine (hostname and CPU id): CPU name and clock derived from this machine
    here = {"hostname": platform.node(), "processor": platform.processor()}
    monkeypatch.setattr(repro, "cpu_model", lambda: "This CPU")
    monkeypatch.setattr(repro.psutil, "cpu_freq", lambda: SimpleNamespace(max=4000.0))
    two = _sessions(json.dumps(here), json.dumps(other))
    f = _fields(repro.describe_machine({}, two))
    note = "derived: this machine (same hostname and CPU id)"
    assert f["CPU"] == ("This CPU", note) and f["max clock (OS-reported; base clock on Windows)"] == ("4000 MHz", note)
    assert f["WARNING"][0] == "2 different host records across sessions (see details)"
    monkeypatch.setattr(repro.psutil, "cpu_freq", lambda: None)
    f = _fields(repro.describe_machine({}, two))
    assert f["max clock (OS-reported; base clock on Windows)"] == (None, "")
    # no sessions at all
    f = _fields(repro.describe_machine({}))
    assert f["hostname"] == (None, "") and f["cores / threads"][0] is None and f["RAM"][0] is None
    assert f["benchmark core (logical processor)"][0] is None
    assert repro._bench_cpus(pd.DataFrame({"host": ["{}"]})) is None
    assert repro._bench_cpus(pd.DataFrame({"bench_cpu": [None]})) is None
    assert repro._hosts(pd.DataFrame({"bench_cpu": [1]})) == []


def _commit(r: Path, files: dict[str, str], date: str) -> str:
    for name, text in files.items():
        f = r / "src" / "pgmbench" / "worker" / name
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_bytes(text.encode())
    env = {"GIT_AUTHOR_DATE": date, "GIT_COMMITTER_DATE": "2030-01-01T00:00:00+00:00"}
    REAL_RUN(["git", "-C", str(r), "add", "."], check=True, capture_output=True)
    REAL_RUN(["git", "-C", str(r), "commit", "-q", "-m", "c"], check=True, capture_output=True, env=os.environ | env)
    return REAL_RUN(
        ["git", "-C", str(r), "rev-parse", "HEAD"], check=True, capture_output=True, text=True
    ).stdout.strip()


def _fp(text: str) -> str:
    return hashlib.sha256(text.replace("\r\n", "\n").encode()).hexdigest()[:16]


def test_inferred_harness_commit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    repro._infer_commit.cache_clear()
    r = tmp_path / "repo"
    r.mkdir()
    for args in (["init", "-q"], ["config", "user.email", "t@example.invalid"], ["config", "user.name", "t"]):
        REAL_RUN(["git", "-C", str(r), *args], check=True, capture_output=True)
    # author dates count (history rewrites move committer dates); naive creation times are local time
    first = _commit(r, {"main.py": "v1\r\n"}, "2026-01-01T10:00:00+00:00")
    _commit(r, {"main.py": "v2"}, "2026-01-03T10:00:00+00:00")
    local = lambda iso: datetime.fromisoformat(iso).astimezone().replace(tzinfo=None).isoformat()
    meta = {"created_at": local("2026-01-02T10:00:00+00:00"), "harness": {"main.py": _fp("v1\r\n")}}
    assert repro.inferred_harness_commit(meta, r) == first
    # the newest commit before creation has other worker code (a dirty tree then): cannot tell
    assert repro.inferred_harness_commit(meta | {"harness": {"main.py": _fp("v0")}}, r) is None
    # created before any commit, no creation time / fingerprint, a bad date, no repository
    assert repro.inferred_harness_commit(meta | {"created_at": local("2025-12-31T10:00:00+00:00")}, r) is None
    assert repro.inferred_harness_commit({"harness": meta["harness"]}, r) is None
    assert repro.inferred_harness_commit({"created_at": meta["created_at"]}, r) is None
    assert repro.inferred_harness_commit(meta | {"created_at": "not a date"}, r) is None
    assert repro.inferred_harness_commit(meta, tmp_path / "nothing") is None
    # shown in the overview line and the machine description
    monkeypatch.setattr(repro, "inferred_harness_commit", lambda m, repo=None: "e" * 40 if m.get("harness") else None)
    assert repro.overview_line({"harness": {"x": "y"}}).endswith(f"harness ≈{'e' * 10}")
    f = _fields(repro.describe_machine({"harness": {"main.py": "1" * 16}}))
    assert f["harness commit"][0] == "e" * 40 and f["harness commit"][1].startswith("inferred")


def test_overview_line(tree) -> None:
    meta = {
        "builds": {
            "main": {"sha": "a" * 40, "python": "3.13"},
            "branch": {"sha": "b" * 40},
            "control": {"sha": "c" * 40},
        },
        "repro": {
            "builds": {"branch": {"verified": True, "compiler_id": "GNU 16.1.0"}},
            "harness_git": {"sha": "d" * 40, "dirty": True},
        },
        "runtime": {"main": {"python": "3.13.9", "numpy_version": "2.5.5"}},
    }
    assert repro.overview_line(meta) == (
        f"main {'a' * 10} → branch {'b' * 10} · GNU 16.1.0 · Python 3.13.9 · numpy 2.5.5 · harness {'d' * 10}+dirty"
    )
    # an older campaign: unknown parts as '?'
    old = {"builds": {"main": {"python": "3.13", "toolchain": "msvc"}, "x": {}}}
    assert repro.overview_line(old) == "main ? → x ? · msvc · Python 3.13.? · numpy ? · harness ?"
    assert repro.overview_line({}) == " · ? · Python ? · numpy ? · harness ?"
