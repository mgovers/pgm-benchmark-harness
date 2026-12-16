# SPDX-FileCopyrightText: Martijn Govers <martygovers@hotmail.com>
#
# SPDX-License-Identifier: MPL-2.0

"""Variant registry and the build / A/A-env pipelines. Git runs for real on a throw-away repository; compilers,
uv, vswhere and wsl.exe are replaced by a scripted ``subprocess.run``."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
from pathlib import Path
from typing import Any

import pytest
from synth import write_build_info

from pgmbench import build as B
from pgmbench import paths

REAL_RUN = subprocess.run


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    r = tmp_path / "pgm"
    r.mkdir()

    def git(*a: str) -> None:
        REAL_RUN(["git", "-C", str(r), *a], check=True, capture_output=True)

    git("init", "-q", "-b", "main")
    git("config", "user.email", "t@example.invalid")
    git("config", "user.name", "t")
    (r / "pyproject.toml").write_text("[project]\nname='x'\n", encoding="utf-8")
    git("add", ".")
    git("commit", "-q", "-m", "first commit")
    return r


@pytest.fixture
def configs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    d = tmp_path / "configs"
    d.mkdir()
    monkeypatch.setattr(paths, "CONFIGS", d)
    return d


class Run:
    """Scripted subprocess.run: git is real, everything else is recorded and answered."""

    def __init__(self) -> None:
        self.calls: list[list[str]] = []
        self.build_log = (
            "VCToolsVersion=14.50\nMicrosoft (R) C/C++ Optimizing Compiler Version 19.50 for x64\n"
            "-- The CXX compiler identification is MSVC 19.50\n"
        )
        self.build_rc = 0
        self.on_build: Any = None
        self.vs = Path()

    def __call__(self, cmd: list[str], **kw: Any) -> subprocess.CompletedProcess:
        cmd = [str(c) for c in cmd]
        if cmd[0] == "git":
            return REAL_RUN(cmd, **kw)
        self.calls.append(cmd)
        out = ""
        rc = 0
        if cmd[:3] == ["cmd", "/d", "/c"]:
            kw["stdout"].write(self.build_log)
            if self.on_build:
                self.on_build()
            rc = self.build_rc
        elif cmd[:2] == ["uv", "venv"]:
            (Path(cmd[-1]) / "Scripts").mkdir(parents=True, exist_ok=True)
            (Path(cmd[-1]) / "Scripts" / "python.exe").write_text("", encoding="utf-8")
        elif cmd[:3] == ["uv", "pip", "install"]:
            py = Path(cmd[cmd.index("--python") + 1])
            pkg = py.parent.parent / "Lib" / "site-packages" / "power_grid_model"
            pkg.mkdir(parents=True, exist_ok=True)
            (pkg / "core.dll").write_bytes(b"dll")
        elif "import numpy; print(numpy.__version__)" in cmd:
            out = "2.5.5\n"
        elif any("print(p.__version__)" in c for c in cmd):
            out = "1.13\n"
        elif cmd[0].endswith("vswhere.exe"):
            out = str(self.vs) + "\n"
        elif cmd[0] == "wsl.exe" and "wslpath" in cmd:
            out = "/mnt/x/" + Path(cmd[-1]).name + "\n"
        if kw.get("check") and rc:
            raise subprocess.CalledProcessError(rc, cmd)
        return subprocess.CompletedProcess(cmd, rc, out if kw.get("text") else out.encode(), "")


@pytest.fixture
def run(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Run:
    r = Run()
    vs = tmp_path / "vs"
    (vs / "VC" / "Auxiliary" / "Build").mkdir(parents=True)
    (vs / "VC" / "Auxiliary" / "Build" / "vcvars64.bat").write_text("", encoding="utf-8")
    r.vs = vs
    monkeypatch.setattr(B.subprocess, "run", r)
    return r


# ------------------------------------------------------------------ registry
def test_load_variants_defaults_and_toml(configs: Path) -> None:
    assert B.load_variants() == {
        "main": {"ref": "main", "toolchain": "msvc"},
        "branch": {"ref": "HEAD", "toolchain": "msvc"},
    }
    (configs / "variants.toml").write_text(
        '[variants]\nx = { ref = "abc", toolchain = "wsl-gcc", cc = "/cc", cxx = "/cxx", runtime_lib = "", cxxflags = "-O3" }\n'
        'y = { ref = "def" }\n',
        encoding="utf-8",
    )
    v = B.load_variants()
    assert v["x"] == {
        "ref": "abc",
        "toolchain": "wsl-gcc",
        "cc": "/cc",
        "cxx": "/cxx",
        "runtime_lib": "",
        "cxxflags": "-O3",
    }
    assert v["y"] == {"ref": "def", "toolchain": "msvc"}
    (configs / "variants.toml").write_text('[variants]\nz = { ref = "a", toolchain = "icc" }\n', encoding="utf-8")
    with pytest.raises(ValueError, match="unknown toolchain"):
        B.load_variants()


def test_shipped_variants_are_valid() -> None:
    assert {"main", "branch", "main-gcc"} <= set(B.load_variants())


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("old=1a2b3c", ("old", {"ref": "1a2b3c", "toolchain": "msvc"})),
        ("old=1a2b3c@wsl-clang", ("old", {"ref": "1a2b3c", "toolchain": "wsl-clang"})),
        ("x=HEAD@{1}", ("x", {"ref": "HEAD@{1}", "toolchain": "msvc"})),
        ("x=HEAD@{1}@clang-cl", ("x", {"ref": "HEAD@{1}", "toolchain": "clang-cl"})),
    ],
)
def test_parse_define(text: str, expected: tuple) -> None:
    assert B.parse_define(text) == expected


@pytest.mark.parametrize("text", ["=abc", "name=", "noequals", "bad name=abc", "x-aa=abc"])
def test_parse_define_errors(text: str) -> None:
    with pytest.raises(ValueError):
        B.parse_define(text)


def test_check_variant_name() -> None:
    B.check_variant_name("main-gcc_2.x")
    B.check_variant_name("main-aa", allow_aa=True)
    B.check_variant_name("main-clangcl")  # '-c' followed by letters is not a copy suffix
    for bad in ("", "-x", "a/b", "a..b", "a b", 3, "main-aa", "main-c1", "branch-gcc-c12"):
        with pytest.raises(ValueError):
            B.check_variant_name(bad)  # type: ignore[arg-type]


def test_copy_names() -> None:
    assert B.copy_env_name("main-gcc", 2) == "main-gcc-c2"
    assert B.copy_base("main-gcc-c2") == "main-gcc" and B.copy_base("main-aa") == "main"
    assert B.copy_base("main-clangcl") == "main-clangcl" and B.copy_base("branch") == "branch"


def test_variants_in_use(tree) -> None:
    assert B.variants_in_use() == set()
    B.ACTIVE_FILE.parent.mkdir(parents=True, exist_ok=True)
    B.ACTIVE_FILE.write_text(json.dumps({"pid": os.getpid(), "envs": ["main", "branch"]}))
    assert B.variants_in_use() == {"main", "branch"}
    B.ACTIVE_FILE.write_text(json.dumps({"pid": 2**31 - 1, "envs": ["main"]}))  # stale: process gone
    assert B.variants_in_use() == set()
    B.ACTIVE_FILE.write_text("{broken")
    assert B.variants_in_use() == set()


def test_load_build_infos_defaults(tree) -> None:
    p = paths.build_info_path("old")
    p.parent.mkdir(parents=True)
    p.write_text(json.dumps({"sha": "x"}))
    assert B.load_build_infos(["old"])["old"] == {"sha": "x", "toolchain": "msvc", "platform": "windows"}
    with pytest.raises(FileNotFoundError, match="not built"):
        B.load_build_infos(["missing"])


# ------------------------------------------------------------------ git
def test_resolve_and_export(repo: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    info = B.resolve(repo, "main")
    assert info["subject"] == "first commit" and len(info["sha"]) == 40 and "branch_name" not in info
    head = B.resolve(repo, "HEAD")
    assert head["branch_name"] == "main" and "dirty_ignored" not in head
    (repo / "pyproject.toml").write_text("changed", encoding="utf-8")
    assert B.resolve(repo, "HEAD")["dirty_ignored"] is True
    assert "uncommitted changes" in capsys.readouterr().out
    dest = tmp_path / "export"
    (dest / "stale").mkdir(parents=True)
    B._export(repo, info["sha"], dest)
    assert (dest / "pyproject.toml").read_text(encoding="utf-8").startswith("[project]")
    assert not (dest / "stale").exists()


def test_sha256(tmp_path: Path) -> None:
    f = tmp_path / "f"
    f.write_bytes(b"abc" * 1000)
    assert B._sha256(f) == hashlib.sha256(b"abc" * 1000).hexdigest()


def test_cmake_used_compiler() -> None:
    log = "-- The CXX compiler identification is GNU 16.1\n-- Check for working CXX compiler: /brew/g++-16 - skipped"
    assert B._cmake_used_compiler(log, ("gnu",))
    assert B._cmake_used_compiler(log, ("gnu",), "/brew/g++-16")
    assert not B._cmake_used_compiler(log, ("gnu",), "/usr/bin/g++")
    assert not B._cmake_used_compiler(log, ("clang",))
    assert not B._cmake_used_compiler("no cmake output", ("gnu",))


# ------------------------------------------------------------------ toolchain discovery
def test_vs_tools(run: Run, tmp_path: Path) -> None:
    vs = run.vs
    assert B._vs_install() == vs
    assert B._vcvars64() == vs / "VC" / "Auxiliary" / "Build" / "vcvars64.bat"
    with pytest.raises(FileNotFoundError, match="Clang tools"):
        B._clang_cl()
    clang = vs / "VC" / "Tools" / "Llvm" / "x64" / "bin" / "clang-cl.exe"
    clang.parent.mkdir(parents=True)
    clang.write_text("")
    assert B._clang_cl() == clang
    (vs / "VC" / "Auxiliary" / "Build" / "vcvars64.bat").unlink()
    with pytest.raises(FileNotFoundError):
        B._vcvars64()


def test_numpy_pin(configs: Path, run: Run, tree) -> None:
    assert B._numpy_pin() is None  # no pin, no envs/main
    write_build_info("main")
    py = paths.env_python("main")
    py.parent.mkdir(parents=True)
    py.write_text("")
    assert B._numpy_pin() == "2.5.5"
    (configs / "variants.toml").write_text('numpy = "2.4.0"\n', encoding="utf-8")
    assert B._numpy_pin() == "2.4.0"


# ------------------------------------------------------------------ WSL helpers
def test_wsl_paths(run: Run, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("PGMBENCH_WSL_DISTRO", "Debian")
    assert B.wsl_distro() == "Debian"
    assert B.to_wsl_path(tmp_path / "a.txt") == "/mnt/x/a.txt"
    assert run.calls[-1][:3] == ["wsl.exe", "-d", "Debian"]
    B._wslpath.cache_clear()

    def failing(cmd: list[str], **kw: Any) -> subprocess.CompletedProcess:
        raise OSError("no wsl")

    monkeypatch.setattr(B.subprocess, "run", failing)
    p = Path("C:/Users/x/file.txt")
    assert B.to_wsl_path(p) == "/mnt/c/Users/x/file.txt"


def test_wsl_run(run: Run, tree, monkeypatch: pytest.MonkeyPatch) -> None:
    r = B.wsl_run("echo hi", timeout=5)
    assert r.returncode == 0
    cmd = run.calls[-1]
    assert cmd[:4] == ["wsl.exe", "-d", "Ubuntu", "--exec"] and cmd[4] == "bash"
    assert not list((paths.BUILDS / "_wsl").glob("*.sh"))  # the script file is removed
    log = tree.root / "log.txt"
    seen: list[str] = []

    def with_log(cmd: list[str], **kw: Any) -> subprocess.CompletedProcess:
        if cmd[0] == "wsl.exe" and "bash" in cmd:
            seen.extend(f.read_text() for f in (paths.BUILDS / "_wsl").glob("*.sh"))
            kw["stdout"].write("built\n")
            return subprocess.CompletedProcess(cmd, 0)
        return run(cmd, **kw)

    monkeypatch.setattr(B.subprocess, "run", with_log)
    B.wsl_run("echo payload", log=log)
    assert log.read_text(encoding="utf-8") == "built\n"
    assert len(seen) == 1 and seen[0].startswith("set -euo pipefail") and seen[0].endswith("echo payload")


def test_wsl_env_ok(monkeypatch: pytest.MonkeyPatch) -> None:
    assert B._wsl_env_ok({"platform": "windows"})
    monkeypatch.setattr(B, "wsl_run", lambda script, log=None, timeout=None: subprocess.CompletedProcess([], 1))
    assert not B._wsl_env_ok({"platform": "wsl", "python_path": "/x/python"})


# ------------------------------------------------------------------ builds
def test_build_windows_msvc(repo: Path, run: Run, configs: Path, tree, capsys: pytest.CaptureFixture[str]) -> None:
    def make_wheel() -> None:
        dist = paths.BUILDS / "v1" / "dist"
        dist.mkdir(parents=True, exist_ok=True)
        (dist / "power_grid_model-1.13-py3-none-win_amd64.whl").write_bytes(b"wheel")

    run.on_build = make_wheel
    info = B.build_variant("v1", "main", repo)
    assert info["platform"] == "windows" and info["toolchain"] == "msvc" and info["pgm_version"] == "1.13"
    assert info["wheel_sha256"] == hashlib.sha256(b"wheel").hexdigest()
    assert info["vctools_version"] == "14.50" and "19.50" in info["msvc"] and info["numpy_pin"] is None
    assert json.loads(paths.build_info_path("v1").read_text())["sha"] == info["sha"]
    bat = (paths.BUILDS / "v1" / "build.bat").read_text()
    assert 'set "CC="' in bat and "uv build --wheel" in bat
    assert "CXXFLAGS" not in bat and "cxxflags" not in info  # no cxxflags: CXXFLAGS untouched, nothing recorded
    assert (paths.BUILDS / "v1" / "src" / "pyproject.toml").exists()
    # up to date: skipped without building
    n = len(run.calls)
    assert B.build_variant("v1", "main", repo)["sha"] == info["sha"]
    assert len(run.calls) == n and "up to date" in capsys.readouterr().out
    # forced rebuild replaces the env and the dist folder
    B.build_all(repo, {"v1": {"ref": "main", "toolchain": "msvc"}}, force=True)
    assert len(run.calls) > n


def test_build_windows_clang_cl(repo: Path, run: Run, configs: Path, tree) -> None:
    clang = run.vs / "VC" / "Tools" / "Llvm" / "x64" / "bin" / "clang-cl.exe"
    clang.parent.mkdir(parents=True)
    clang.write_text("")

    def make_wheel() -> None:
        dist = paths.BUILDS / "cc" / "dist"
        dist.mkdir(parents=True, exist_ok=True)
        (dist / "w.whl").write_bytes(b"w")

    run.on_build = make_wheel
    run.build_log = "clang version 21.1\n-- The CXX compiler identification is Clang 21.1\n"
    info = B.build_variant("cc", "main", repo, toolchain="clang-cl")
    assert info["compiler"] == "clang version 21.1" and info["msvc"] == "unknown"
    assert str(clang) in (paths.BUILDS / "cc" / "build.bat").read_text()
    # cxxflags: set for CMake's configure, recorded, and part of the up-to-date check (rebuilt)
    n = len(run.calls)
    info = B.build_variant("cc", "main", repo, toolchain="clang-cl", cxxflags="/clang:-falign-functions=64")
    assert len(run.calls) > n and info["cxxflags"] == "/clang:-falign-functions=64"
    assert 'set "CXXFLAGS=/clang:-falign-functions=64"' in (paths.BUILDS / "cc" / "build.bat").read_text()


def test_build_windows_failures(repo: Path, run: Run, configs: Path, tree) -> None:
    run.build_rc = 1
    with pytest.raises(RuntimeError, match="build failed"):
        B.build_variant("v1", "main", repo)
    run.build_rc = 0
    run.build_log = "-- The CXX compiler identification is Clang 21\n"
    with pytest.raises(RuntimeError, match="did not use the msvc compiler"):
        B.build_variant("v1", "main", repo)


def test_build_refused_while_in_use(repo: Path, run: Run, configs: Path, tree) -> None:
    B.ACTIVE_FILE.parent.mkdir(parents=True, exist_ok=True)
    B.ACTIVE_FILE.write_text(json.dumps({"pid": os.getpid(), "envs": ["v1-aa"]}))
    with pytest.raises(RuntimeError, match="used by the campaign that is running now"):
        B.build_variant("v1", "main", repo)
    B.ACTIVE_FILE.write_text(json.dumps({"pid": os.getpid(), "envs": ["main", "v1-c3"]}))  # a rotation copy
    with pytest.raises(RuntimeError, match="used by the campaign that is running now"):
        B.build_variant("v1", "main", repo)


WSL_LOG = """@@compiler=g++-16 (Homebrew GCC 16.1) 16.1
-- The CXX compiler identification is GNU 16.1
-- Check for working CXX compiler: /home/linuxbrew/.linuxbrew/bin/g++-16 - skipped
@@wheel=power_grid_model-1.13-cp313-linux_x86_64.whl
@@wheel_sha256=abc123
@@env_root=/home/u/pgmbench/envs/g
@@python_path=/home/u/pgmbench/envs/g/bin/python
@@home=/home/u
build line without newline@@pgm_version=1.13
@@kernel=6.6.87
"""


def test_build_wsl(repo: Path, run: Run, configs: Path, tree, monkeypatch: pytest.MonkeyPatch) -> None:
    scripts: list[str] = []
    state: dict[str, Any] = {"rc": 0, "log": WSL_LOG}

    def fake_wsl_run(script: str, log: Path | None = None, timeout: float | None = None) -> subprocess.CompletedProcess:
        scripts.append(script)
        if log is not None:
            log.write_text(state["log"], encoding="utf-8")
        return subprocess.CompletedProcess([], state["rc"] if log is not None else 0)

    monkeypatch.setattr(B, "wsl_run", fake_wsl_run)
    info = B.build_variant("g", "main", repo, toolchain="wsl-gcc")
    assert info["platform"] == "wsl" and info["pgm_version"] == "1.13" and info["wsl_kernel"] == "6.6.87"
    assert info["cxx"] == B.WSL_COMPILERS["wsl-gcc"][1] and info["ld_library_path"] == B.WSL_RUNTIME_LIB
    assert (
        'export CC="/home/linuxbrew/.linuxbrew/bin/gcc-16"' in scripts[0] and (paths.BUILDS / "g" / "src.tar").exists()
    )
    # up to date (the env still exists inside WSL)
    assert B.build_variant("g", "main", repo, toolchain="wsl-gcc")["sha"] == info["sha"]
    assert len(scripts) == 2 and scripts[1].startswith("test -x")
    # different ldflags: rebuilt
    B.build_variant("g", "main", repo, toolchain="wsl-gcc", ldflags="-static", runtime_lib="")
    assert "-static" in scripts[-1] and "CXXFLAGS" not in scripts[-1]
    # cxxflags: exported for CMake's configure and recorded; a different value rebuilds
    info = B.build_variant("g", "main", repo, toolchain="wsl-gcc", ldflags="-static", cxxflags="-falign-functions=64")
    assert 'export CXXFLAGS="-falign-functions=64"\n' in scripts[-1] and info["cxxflags"] == "-falign-functions=64"
    state["rc"], state["log"] = 3, "MISSING TOOL: uv\n"
    with pytest.raises(RuntimeError, match="MISSING TOOL: uv"):
        B.build_variant("g", "main", repo, toolchain="wsl-gcc", force=True)
    state["log"] = "boom\n"
    with pytest.raises(RuntimeError, match=r"WSL build failed, see"):
        B.build_variant("g", "main", repo, toolchain="wsl-gcc", force=True)
    state["rc"], state["log"] = 0, WSL_LOG
    with pytest.raises(RuntimeError, match="CMake did not use /usr/bin/clang"):
        B.build_variant("g", "main", repo, toolchain="wsl-gcc", cc="/usr/bin/clang", cxx="/usr/bin/clang", force=True)


# ------------------------------------------------------------------ A/A env
def _baseline_env(name: str = "main") -> dict:
    wheel = paths.BUILDS / name / "dist" / "w.whl"
    wheel.parent.mkdir(parents=True)
    wheel.write_bytes(b"wheel")
    info = write_build_info(name, wheel="w.whl", wheel_sha256=hashlib.sha256(b"wheel").hexdigest())
    pkg = paths.ENVS / name / "Lib" / "site-packages" / "power_grid_model"
    (pkg / "__pycache__").mkdir(parents=True)
    (pkg / "core.dll").write_bytes(b"dll")
    (pkg / "__pycache__" / "x.pyc").write_bytes(b"ignored")
    py = paths.env_python(name)
    py.parent.mkdir(parents=True)
    py.write_text("")
    return info


def test_ensure_aa_env(run: Run, tree) -> None:
    _baseline_env()
    info = B.ensure_aa_env("main")
    assert info["variant"] == "main-aa" and info["copy_of"] == "main" and info["link_mode"] == "copy"
    install = next(c for c in run.calls if c[:3] == ["uv", "pip", "install"])
    assert "--link-mode" in install and "numpy==2.5.5" in install
    n = len(run.calls)
    assert B.ensure_aa_env("main")["copy_of"] == "main"  # reused: same wheel, env exists
    assert len(run.calls) == n
    # baseline wheel changed: recreated
    info2 = write_build_info("main", wheel="w.whl", wheel_sha256=hashlib.sha256(b"wheel").hexdigest(), sha="c" * 40)
    assert info2["sha"] == "c" * 40
    p = paths.build_info_path("main-aa")
    p.write_text(json.dumps({**json.loads(p.read_text()), "wheel_sha256": "old"}))
    assert B.ensure_aa_env("main")["sha"] == "c" * 40


def test_ensure_aa_env_wsl(run: Run, tree, monkeypatch: pytest.MonkeyPatch) -> None:
    scripts: list[str] = []
    state = {"rc": 0}

    def fake_wsl_run(script: str, log: Path | None = None, timeout: float | None = None) -> subprocess.CompletedProcess:
        scripts.append(script)
        return subprocess.CompletedProcess([], state["rc"] if log is not None else 0)

    monkeypatch.setattr(B, "wsl_run", fake_wsl_run)
    write_build_info(
        "main-gcc",
        platform="wsl",
        wheel="w.whl",
        wheel_sha256="abc",
        env_root="/home/u/pgmbench/envs/main-gcc",
        python_path="/home/u/pgmbench/envs/main-gcc/bin/python",
        wsl_home="/home/u",
    )
    info = B.ensure_aa_env("main-gcc")
    assert info["variant"] == "main-gcc-aa" and info["copy_of"] == "main-gcc" and info["link_mode"] == "copy"
    assert info["env_root"] == "/home/u/pgmbench/envs/main-gcc-aa"
    assert info["python_path"] == "/home/u/pgmbench/envs/main-gcc-aa/bin/python"
    s = scripts[0]
    assert "--link-mode copy" in s and "/home/u/pgmbench/builds/main-gcc/dist/w.whl" in s and '= "abc"' in s
    # reused: same wheel and the env exists in WSL (only the `test -x` check runs)
    assert B.ensure_aa_env("main-gcc")["copy_of"] == "main-gcc"
    assert len(scripts) == 2 and scripts[1].startswith("test -x")
    # wheel changed, or the copy is not byte-identical: the script fails
    p = paths.build_info_path("main-gcc-aa")
    p.write_text(json.dumps({**json.loads(p.read_text()), "wheel_sha256": "old"}))
    state["rc"] = 1
    with pytest.raises(RuntimeError, match="WSL file copy failed"):
        B.ensure_aa_env("main-gcc")


def test_ensure_copy_env(run: Run, tree) -> None:
    """Rotation copies: the same mechanism as the A/A copy, under any name; build key fields equal the variant's."""
    base = _baseline_env()
    infos = [B.ensure_copy_env("main", B.copy_env_name("main", i)) for i in (1, 2)]
    assert [i["variant"] for i in infos] == ["main-c1", "main-c2"]
    assert all(i["copy_of"] == "main" and i["link_mode"] == "copy" for i in infos)
    assert all((i["sha"], i["wheel_sha256"]) == (base["sha"], base["wheel_sha256"]) for i in infos)
    installs = [c for c in run.calls if c[:3] == ["uv", "pip", "install"]]
    assert len(installs) == 2 and all("copy" in c and "numpy==2.5.5" in c for c in installs)
    assert str(paths.env_python("main-c2")) in installs[1]
    n = len(run.calls)
    assert B.ensure_copy_env("main", "main-c1")["variant"] == "main-c1"  # reused
    assert len(run.calls) == n


def test_ensure_copy_env_wsl(run: Run, tree, monkeypatch: pytest.MonkeyPatch) -> None:
    scripts: list[str] = []

    def fake_wsl_run(script: str, log: Path | None = None, timeout: float | None = None) -> subprocess.CompletedProcess:
        scripts.append(script)
        return subprocess.CompletedProcess([], 0)

    monkeypatch.setattr(B, "wsl_run", fake_wsl_run)
    write_build_info(
        "branch-gcc",
        platform="wsl",
        sha="b" * 40,
        wheel="w.whl",
        wheel_sha256="abc",
        env_root="/home/u/pgmbench/envs/branch-gcc",
        python_path="/home/u/pgmbench/envs/branch-gcc/bin/python",
        wsl_home="/home/u",
    )
    info = B.ensure_copy_env("branch-gcc", "branch-gcc-c3")
    assert info["env_root"] == "/home/u/pgmbench/envs/branch-gcc-c3" and info["copy_of"] == "branch-gcc"
    assert info["python_path"] == "/home/u/pgmbench/envs/branch-gcc-c3/bin/python" and info["sha"] == "b" * 40
    assert "--link-mode copy" in scripts[0] and "/home/u/pgmbench/builds/branch-gcc/dist/w.whl" in scripts[0]
    assert (paths.BUILDS / "branch-gcc-c3").is_dir()  # its log folder
    B.ensure_copy_env("branch-gcc", "branch-gcc-c3")  # reused: only the `test -x` check
    assert len(scripts) == 2 and scripts[1].startswith("test -x")


def test_ensure_aa_env_failures(run: Run, tree) -> None:
    _baseline_env()
    (paths.BUILDS / "main" / "dist" / "w.whl").write_bytes(b"tampered")
    with pytest.raises(RuntimeError, match="does not match"):
        B.ensure_aa_env("main")
    (paths.BUILDS / "main" / "dist" / "w.whl").write_bytes(b"wheel")
    (paths.ENVS / "main" / "Lib" / "site-packages" / "power_grid_model" / "extra.py").write_text("x")
    with pytest.raises(RuntimeError, match="not byte-identical"):
        B.ensure_aa_env("main")


# ------------------------------------------------------------------ native Linux / macOS toolchains
NATIVE_LOG = (
    "-- The CXX compiler identification is GNU 15.2.0\n-- Check for working CXX compiler: /usr/bin/g++ - skipped\n"
)


def test_build_native(
    repo: Path, run: Run, configs: Path, tree, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A gcc variant built directly on a Linux host (simulated: HOST_TOOLCHAINS, PATH lookup, uv and the
    compiler are mocked; the env layout stays the one of the test host)."""
    monkeypatch.setattr(B, "HOST_TOOLCHAINS", B.NATIVE_TOOLCHAINS)
    monkeypatch.setattr(B.shutil, "which", lambda name: f"/usr/bin/{name}" if name in ("gcc", "g++") else None)
    state: dict[str, Any] = {"rc": 0, "log": NATIVE_LOG}
    envs: list[dict] = []

    def native(cmd: list[str], **kw: Any) -> subprocess.CompletedProcess:
        cmd = [str(c) for c in cmd]
        if cmd[1:] == ["--version"]:
            return subprocess.CompletedProcess(cmd, 0, "g++ (GCC) 15.2.0\nCopyright\n", "")
        if cmd[:3] == ["uv", "build", "--wheel"]:
            envs.append(kw["env"])
            kw["stdout"].write(state["log"])
            dist = Path(cmd[cmd.index("--out-dir") + 1])
            dist.mkdir(parents=True, exist_ok=True)
            (dist / "power_grid_model-1.13-cp313-linux_x86_64.whl").write_bytes(b"native")
            return subprocess.CompletedProcess(cmd, state["rc"])
        if any("print(p.__version__)" in c for c in cmd):
            envs.append(kw["env"])
        return run(cmd, **kw)

    monkeypatch.setattr(B.subprocess, "run", native)
    info = B.build_variant("n", "main", repo, toolchain="gcc", ldflags="-static-libstdc++", runtime_lib="/opt/lib")
    assert info["toolchain"] == "gcc" and info["platform"] == paths.HOST and info["compiler"] == "g++ (GCC) 15.2.0"
    assert info["cc"] == "/usr/bin/gcc" and info["cxx"] == "/usr/bin/g++" and info["pgm_version"] == "1.13"
    assert info["ldflags"] == "-static-libstdc++" and info["ld_library_path"] == "/opt/lib"
    assert info["wheel_sha256"] == hashlib.sha256(b"native").hexdigest()
    assert envs[0]["CXX"] == "/usr/bin/g++" and envs[0]["LD_LIBRARY_PATH"] == "/opt/lib"
    assert envs[1]["LD_LIBRARY_PATH"] == "/opt/lib"  # the import check runs with the same runtime
    assert info["build_details"]["compiler_id"] == "GNU 15.2.0"
    # up to date
    assert B.build_variant("n", "main", repo, toolchain="gcc", ldflags="-static-libstdc++")["sha"] == info["sha"]
    assert "up to date" in capsys.readouterr().out
    # no runtime lib: LD_LIBRARY_PATH not set
    envs.clear()
    B.build_variant("n", "main", repo, toolchain="gcc", force=True)
    assert "LD_LIBRARY_PATH" not in envs[0] or envs[0]["LD_LIBRARY_PATH"] == os.environ.get("LD_LIBRARY_PATH")
    assert envs[0].get("CXXFLAGS") == os.environ.get("CXXFLAGS")  # not set by the harness
    envs.clear()
    assert B.build_variant("n", "main", repo, toolchain="gcc", cxxflags="-falign-functions=64")["cxxflags"]
    assert envs[0]["CXXFLAGS"] == "-falign-functions=64"
    state["rc"] = 2
    with pytest.raises(RuntimeError, match=r"\[n\] build failed"):
        B.build_variant("n", "main", repo, toolchain="gcc", force=True)
    state["rc"], state["log"] = 0, "-- The CXX compiler identification is Clang 20.1\n"
    with pytest.raises(RuntimeError, match="CMake did not use /usr/bin/g\\+\\+ as a gcc compiler"):
        B.build_variant("n", "main", repo, toolchain="gcc", force=True)
    with pytest.raises(FileNotFoundError, match="compiler 'clang' for toolchain 'clang' not found on PATH"):
        B.build_variant("n", "main", repo, toolchain="clang")
    with pytest.raises(FileNotFoundError, match="compiler 'gcc-15'"):
        B.build_variant("n", "main", repo, toolchain="gcc", cc="gcc-15", cxx="g++-15")


def test_build_toolchain_not_on_this_host(repo: Path, run: Run, configs: Path, tree) -> None:
    other = next(t for t in B.TOOLCHAINS if t not in B.HOST_TOOLCHAINS)
    with pytest.raises(ValueError, match=f"toolchain {other!r} cannot be built on this"):
        B.build_variant("x", "main", repo, toolchain=other)
