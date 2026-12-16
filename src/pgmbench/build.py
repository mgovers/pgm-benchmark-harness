# SPDX-FileCopyrightText: Martijn Govers <martygovers@hotmail.com>
#
# SPDX-License-Identifier: MPL-2.0

"""Build production-like wheels (scikit-build-core with the repository's pyproject.toml: CMake Release, Ninja)
of named *variants* and install each into its own isolated virtual environment.

A variant is ``name -> (git ref, toolchain)`` (``configs/variants.toml`` or ``--define``):

* ``msvc``      Windows, MSVC (cl.exe) from vcvars64 -- the production configuration
* ``clang-cl``  Windows, clang-cl from the Visual Studio LLVM component, MSVC libraries and linker
* ``wsl-gcc``   Linux in WSL2, gcc/g++ (``CC``/``CXX``)
* ``wsl-clang`` Linux in WSL2, clang/clang++
* ``gcc``       native Linux (also a Linux inside WSL on its own) or macOS host, gcc/g++ from PATH
* ``clang``     native Linux or macOS host, clang/clang++ from PATH (Apple clang + libc++ on macOS)

The first four are built from a Windows host, the native ones on the Linux/macOS host itself; variants
without a toolchain use the host's default (msvc / gcc on Linux / clang on macOS).

The sources are exported with ``git archive`` from the committed state of the PGM repository, so the
user's checkout is never touched (no checkout, no worktree, no build directory inside it). Windows and
native variants live in ``envs/<name>``; WSL variants are built and installed inside the WSL file system
(``~/pgmbench/{builds,envs}/<name>``, because building on /mnt/c is very slow), with their build_info.json
kept on the Windows side in ``envs/<name>/`` like every other variant.
"""

from __future__ import annotations

import datetime as dt
import functools
import hashlib
import io
import json
import os
import platform
import re
import shutil
import subprocess
import tarfile
import tomllib
from pathlib import Path, PurePosixPath

from pgmbench import paths, repro

PYTHON_VERSION = "3.13"
WINDOWS_TOOLCHAINS = ("msvc", "clang-cl", "wsl-gcc", "wsl-clang")  # built from a Windows host
NATIVE_TOOLCHAINS = ("gcc", "clang")  # built on a Linux (also inside WSL) or macOS host itself
TOOLCHAINS = WINDOWS_TOOLCHAINS + NATIVE_TOOLCHAINS
HOST_TOOLCHAINS = WINDOWS_TOOLCHAINS if paths.HOST == "windows" else NATIVE_TOOLCHAINS
# production-like toolchain of this host: variants without an explicit toolchain (e.g. main / branch) use it
DEFAULT_TOOLCHAIN = {"windows": "msvc", "linux": "gcc", "macos": "clang"}[paths.HOST]
# native compilers (looked up on PATH); override per variant with cc/cxx. On macOS gcc/g++ are Apple clang:
# a GCC variant there needs e.g. cc = "gcc-15", cxx = "g++-15" (Homebrew)
NATIVE_COMPILERS = {"gcc": ("gcc", "g++"), "clang": ("clang", "clang++")}
# default WSL compilers: Homebrew (Linuxbrew) gcc 16 and llvm clang; override per variant with cc/cxx
_BREW = "/home/linuxbrew/.linuxbrew"
WSL_COMPILERS = {
    "wsl-gcc": (f"{_BREW}/bin/gcc-16", f"{_BREW}/bin/g++-16"),
    "wsl-clang": (f"{_BREW}/opt/llvm/bin/clang", f"{_BREW}/opt/llvm/bin/clang++"),
}
WSL_LDFLAGS = ""  # dynamic C++ runtime (a static libstdc++/libgcc crashed in PGM's logger callback)
# Homebrew compilers need their own, newer libstdc++ at run time (the system one lacks the GLIBCXX version), and
# numpy loads libstdc++.so.6 first, so an rpath is not enough: the worker runs with LD_LIBRARY_PATH set to this
WSL_RUNTIME_LIB = f"{_BREW}/lib/gcc/current"
# what CMake must report as "The CXX compiler identification is ..." (Apple's clang reports AppleClang)
COMPILER_ID = {
    "msvc": ("msvc",),
    "clang-cl": ("clang",),
    "wsl-gcc": ("gnu",),
    "wsl-clang": ("clang",),
    "gcc": ("gnu",),
    "clang": ("clang", "appleclang"),
}
ACTIVE_FILE = paths.RESULTS / ".active.json"  # written by the runner while a campaign runs

# corporate TLS interception: let uv use the Windows certificate store (inherited by subprocesses)
os.environ.setdefault("UV_SYSTEM_CERTS", "1")


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True, text=True).stdout.strip()


def resolve(repo: Path, ref: str) -> dict:
    sha = _git(repo, "rev-parse", f"{ref}^{{commit}}")
    info: dict[str, object] = {"ref": ref, "sha": sha, "subject": _git(repo, "log", "-1", "--format=%s", sha)}
    if ref == "HEAD":
        info["branch_name"] = _git(repo, "rev-parse", "--abbrev-ref", "HEAD")
        dirty = _git(repo, "status", "--porcelain", "--untracked-files=no")
        if dirty:
            print(f"WARNING: {repo} has uncommitted changes; only the committed state ({sha[:10]}) is benchmarked.")
            info["dirty_ignored"] = True
    return info


# ------------------------------------------------------------------ variant registry
def _variants_toml() -> dict:
    p = paths.CONFIGS / "variants.toml"
    return tomllib.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


def load_variants() -> dict[str, dict]:
    """name -> {"ref", "toolchain"[, "cc", "cxx", "cxxflags", "ldflags", "runtime_lib"]} from
    configs/variants.toml (default toolchain: the host's)."""
    raw = _variants_toml().get("variants", {})
    out = {name: {"ref": ref, "toolchain": DEFAULT_TOOLCHAIN} for name, ref in paths.DEFAULT_VARIANTS.items()}
    for name, v in raw.items():
        out[name] = {
            "ref": v["ref"],
            "toolchain": v.get("toolchain", DEFAULT_TOOLCHAIN),
            **{k: v[k] for k in ("cc", "cxx", "cxxflags", "ldflags", "runtime_lib") if k in v},
        }
    for name, v in out.items():
        _check_variant(name, v["toolchain"])
    return out


def parse_define(text: str) -> tuple[str, dict]:
    """``name=ref@toolchain`` (toolchain optional, default: the host's; refs may contain '@', e.g. HEAD@{1})."""
    name, _, rest = text.partition("=")
    ref, sep, tc = rest.rpartition("@")
    if not sep or tc not in TOOLCHAINS:
        ref, tc = rest, DEFAULT_TOOLCHAIN
    if not name or not ref:
        raise ValueError(f"--define expects name=ref[@toolchain], got {text!r}")
    _check_variant(name, tc)
    return name, {"ref": ref, "toolchain": tc}


COPY_SUFFIX = re.compile(r"-(aa|c[0-9]+)$")  # file copies of an env: <variant>-aa (A/A), <variant>-c<i> (rotation)


def check_variant_name(name: str, allow_aa: bool = False) -> None:
    if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", name) or ".." in name:
        raise ValueError(f"invalid variant name {name!r} (letters, digits, - _ .)")
    if COPY_SUFFIX.search(name) and not allow_aa:
        raise ValueError(f"invalid variant name {name!r} ('-aa' and '-c<n>' are reserved for file copies of an env)")


def copy_base(env: str) -> str:
    """The variant an env belongs to: itself, or the variant it is a file copy of (<variant>-aa, <variant>-c<i>)."""
    return COPY_SUFFIX.sub("", env)


def _check_variant(name: str, toolchain: str) -> None:
    if toolchain not in TOOLCHAINS:
        raise ValueError(f"variant {name!r}: unknown toolchain {toolchain!r} (one of {', '.join(TOOLCHAINS)})")
    check_variant_name(name)


def variants_in_use() -> set[str]:
    """Variant envs used by a campaign that is running right now (any server process on this machine)."""
    try:
        import psutil

        a = json.loads(ACTIVE_FILE.read_text())
        if psutil.pid_exists(a["pid"]):
            return set(a["envs"])
    except OSError, ValueError, KeyError:
        pass
    return set()


# ------------------------------------------------------------------ Windows toolchains
def _vs_install() -> Path:
    vswhere = Path(r"C:\Program Files (x86)\Microsoft Visual Studio\Installer\vswhere.exe")
    install = (
        subprocess.run(
            [
                str(vswhere),
                "-latest",
                "-products",
                "*",
                "-requires",
                "Microsoft.VisualStudio.Component.VC.Tools.x86.x64",
                "-property",
                "installationPath",
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        .stdout.strip()
        .splitlines()[0]
    )
    return Path(install)


def _vcvars64() -> Path:
    path = _vs_install() / "VC" / "Auxiliary" / "Build" / "vcvars64.bat"
    if not path.exists():
        raise FileNotFoundError(path)
    return path


def _clang_cl() -> Path:
    path = _vs_install() / "VC" / "Tools" / "Llvm" / "x64" / "bin" / "clang-cl.exe"
    if not path.exists():
        raise FileNotFoundError(f"{path} (install the 'C++ Clang tools for Windows' Visual Studio component)")
    return path


def _export(repo: Path, sha: str, dest: Path) -> None:
    if dest.exists():
        shutil.rmtree(dest)
    dest.mkdir(parents=True)
    archive = subprocess.run(
        ["git", "-C", str(repo), "archive", "--format=tar", sha], check=True, capture_output=True
    ).stdout
    with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
        tar.extractall(dest, filter="data")


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _numpy_pin() -> str | None:
    """numpy release for every variant env: ``numpy = "x.y.z"`` in configs/variants.toml, else the version
    in envs/main (so that all envs match and the worker spawn check 'numpy differs' never fires)."""
    pinned = _variants_toml().get("numpy")
    if pinned:
        return str(pinned)
    py = paths.env_python("main")
    if not py.exists():
        return None
    return subprocess.run(
        [str(py), "-I", "-c", "import numpy; print(numpy.__version__)"], check=True, capture_output=True, text=True
    ).stdout.strip()


def _build_windows(name: str, toolchain: str, src_info: dict, repo: Path, cxxflags: str = "") -> dict:
    work = paths.BUILDS / name
    src = work / "src"
    dist = work / "dist"
    print(f"[{name}] exporting {src_info['ref']} = {src_info['sha'][:10]} -> {src}")
    _export(repo, src_info["sha"], src)
    if dist.exists():
        shutil.rmtree(dist)

    vcvars = _vcvars64()
    log_path = work / "build.log"
    # Same as production: scikit-build-core with the default pyproject.toml config (Release, Ninja).
    # clang-cl: same MSVC environment (headers, libraries, linker), only the compiler is swapped via CC/CXX.
    compiler_lines = 'set "CC="\r\nset "CXX="\r\n'  # msvc: a user-level CC/CXX must not swap the compiler
    if toolchain == "clang-cl":
        cc = _clang_cl()
        compiler_lines = f'set "CC={cc}"\r\nset "CXX={cc}"\r\n"{cc}" --version\r\n'
    if cxxflags:  # picked up by CMake's (always fresh) configure as the initial CMAKE_CXX_FLAGS
        compiler_lines += f'set "CXXFLAGS={cxxflags}"\r\n'
    bat = work / "build.bat"
    bat.write_text(
        "@echo off\r\n"
        f'call "{vcvars}" >nul || exit /b 1\r\n'
        "echo VCToolsVersion=%VCToolsVersion%\r\n"
        'cl 2>&1 | findstr /C:"Version"\r\n'
        + compiler_lines
        + f'uv build --wheel --python {PYTHON_VERSION} --out-dir "{dist}" "{src}" || exit /b 1\r\n'
    )
    print(f"[{name}] building wheel with {toolchain} (log: {log_path}) ...")
    t0 = dt.datetime.now()
    with log_path.open("w", encoding="utf-8", errors="replace") as log:
        proc = subprocess.run(["cmd", "/d", "/c", str(bat)], stdout=log, stderr=subprocess.STDOUT, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"[{name}] build failed, see {log_path}")
    log_text = log_path.read_text(encoding="utf-8", errors="replace")
    msvc = next((line.strip() for line in log_text.splitlines() if "Compiler Version" in line), "unknown")
    vctools = next(
        (line.split("=", 1)[1].strip() for line in log_text.splitlines() if line.startswith("VCToolsVersion=")),
        "unknown",
    )
    compiler = msvc
    if toolchain == "clang-cl":
        compiler = next((line.strip() for line in log_text.splitlines() if "clang version" in line), "clang-cl ?")
    if not _cmake_used_compiler(log_text, COMPILER_ID[toolchain]):
        raise RuntimeError(f"[{name}] CMake did not use the {toolchain} compiler; see {log_path}")
    wheel = next(dist.glob("*.whl"))
    return {
        "wheel": wheel.name,
        "wheel_sha256": _sha256(wheel),
        "msvc": msvc,
        "vctools_version": vctools,
        "compiler": compiler,
        "pgm_version": _install_env(name, wheel),
        "platform": "windows",
        "build_seconds": round((dt.datetime.now() - t0).total_seconds()),
    }


def _install_env(name: str, wheel: Path, run_env: dict[str, str] | None = None) -> str:
    """(Re)create envs/<name> with the wheel and the pinned numpy; returns the installed PGM version.
    run_env: environment for the import check (e.g. LD_LIBRARY_PATH for a non-system compiler runtime)."""
    env = paths.ENVS / name
    if env.exists():
        shutil.rmtree(env)
    subprocess.run(["uv", "venv", "--python", PYTHON_VERSION, str(env)], check=True)
    py = paths.env_python(name)
    pin = _numpy_pin()
    subprocess.run(
        ["uv", "pip", "install", "--python", str(py), str(wheel)] + ([f"numpy=={pin}"] if pin else []), check=True
    )
    return subprocess.run(
        [str(py), "-c", "import power_grid_model as p; print(p.__version__)"],
        check=True,
        capture_output=True,
        text=True,
        env=run_env,
    ).stdout.strip()


# ------------------------------------------------------------------ native Linux / macOS toolchains
def _native_compilers(toolchain: str, cc: str | None, cxx: str | None) -> tuple[str, str]:
    """Absolute compiler paths (PATH lookup of the per-variant override or the toolchain default)."""
    out = []
    for given, default in zip((cc, cxx), NATIVE_COMPILERS[toolchain], strict=True):
        found = shutil.which(given or default)
        if not found:
            raise FileNotFoundError(f"compiler {given or default!r} for toolchain {toolchain!r} not found on PATH")
        out.append(found)
    return out[0], out[1]


def _build_native(
    name: str,
    toolchain: str,
    src_info: dict,
    repo: Path,
    cc: str,
    cxx: str,
    ldflags: str,
    runtime_lib: str,
    cxxflags: str = "",
) -> dict:
    """Same steps as the WSL build, run directly on this Linux/macOS host (sources and env as on Windows)."""
    work = paths.BUILDS / name
    src = work / "src"
    dist = work / "dist"
    print(f"[{name}] exporting {src_info['ref']} = {src_info['sha'][:10]} -> {src}")
    _export(repo, src_info["sha"], src)
    if dist.exists():
        shutil.rmtree(dist)
    run_env = {**os.environ, "CC": cc, "CXX": cxx, "LDFLAGS": ldflags}
    if cxxflags:
        run_env["CXXFLAGS"] = cxxflags
    if runtime_lib:  # non-system compiler runtime (cf. WSL_RUNTIME_LIB); the worker gets the same
        run_env["LD_LIBRARY_PATH"] = runtime_lib
    compiler = subprocess.run([cxx, "--version"], check=True, capture_output=True, text=True).stdout.splitlines()[0]
    log_path = work / "build.log"
    print(f"[{name}] building wheel with {toolchain} ({cxx}; log: {log_path}) ...")
    t0 = dt.datetime.now()
    with log_path.open("w", encoding="utf-8", errors="replace") as log:
        proc = subprocess.run(
            ["uv", "build", "--wheel", "--python", PYTHON_VERSION, "--out-dir", str(dist), str(src)],
            check=False,
            stdout=log,
            stderr=subprocess.STDOUT,
            env=run_env,
        )
    if proc.returncode != 0:
        raise RuntimeError(f"[{name}] build failed, see {log_path}")
    if not _cmake_used_compiler(log_path.read_text(encoding="utf-8", errors="replace"), COMPILER_ID[toolchain], cxx):
        raise RuntimeError(
            f"[{name}] CMake did not use {cxx} as a {toolchain} compiler ({compiler.strip()}); see {log_path}"
        )
    wheel = next(dist.glob("*.whl"))
    return {
        "wheel": wheel.name,
        "wheel_sha256": _sha256(wheel),
        "compiler": compiler.strip(),
        "pgm_version": _install_env(name, wheel, run_env),
        "platform": paths.HOST,
        "os_release": platform.release(),
        "machine": platform.machine(),
        "cc": cc,
        "cxx": cxx,
        "ldflags": ldflags,
        "ld_library_path": runtime_lib,
        "build_seconds": round((dt.datetime.now() - t0).total_seconds()),
    }


def _cmake_used_compiler(log_text: str, compiler_ids: tuple[str, ...], path: str | None = None) -> bool:
    """CMake's own report in the build log: 'The CXX compiler identification is <ID> ...' (one of
    compiler_ids; and, if given, the compiler path in 'Check for working CXX compiler: <path>')."""
    ids = re.findall(r"the cxx compiler identification is (\w+)", log_text.lower())
    if not ids or any(i not in compiler_ids for i in ids):
        return False
    return path is None or path in log_text


# ------------------------------------------------------------------ WSL toolchains
def wsl_distro() -> str:
    return os.environ.get("PGMBENCH_WSL_DISTRO", "Ubuntu")


@functools.lru_cache(maxsize=64)
def _wslpath(p: str) -> str | None:
    try:
        r = subprocess.run(
            ["wsl.exe", "-d", wsl_distro(), "--exec", "wslpath", "-u", p],
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
        out = r.stdout.strip()
        return out if r.returncode == 0 and out.startswith("/") else None
    except OSError, subprocess.TimeoutExpired:
        return None


def to_wsl_path(p: Path) -> str:
    """Windows path -> WSL path (``wslpath -u``, honours a custom automount root); fallback /mnt/<drive>/..."""
    p = Path(p).resolve()
    out = _wslpath(str(p))
    if out:
        return out
    drive = p.drive.rstrip(":").lower()
    return str(PurePosixPath("/mnt", drive, *p.parts[1:]))


def wsl_run(script: str, log: Path | None = None, timeout: float | None = None) -> subprocess.CompletedProcess:
    """Run a bash script inside WSL (from a file, so no quoting issues), cwd = $HOME."""
    f = paths.BUILDS / "_wsl" / f"script-{os.getpid()}-{abs(hash(script)) % 10**8}.sh"
    f.parent.mkdir(parents=True, exist_ok=True)
    # exec 2>&1: wsl.exe relays stdout and stderr separately and they would overwrite each other in one log file
    f.write_bytes(
        (
            'set -euo pipefail\nexec 2>&1\ncd "$HOME"\nexport PATH="$HOME/.local/bin:/usr/local/bin:/usr/bin:/bin"\n'
            + script
        ).encode()
    )
    cmd = ["wsl.exe", "-d", wsl_distro(), "--exec", "bash", to_wsl_path(f)]
    try:
        if log:
            with log.open("w", encoding="utf-8", errors="replace") as fh:
                return subprocess.run(cmd, stdout=fh, stderr=subprocess.STDOUT, timeout=timeout, check=False)
        return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, check=False)
    finally:
        f.unlink(missing_ok=True)


def _build_wsl(
    name: str,
    toolchain: str,
    src_info: dict,
    repo: Path,
    cc: str,
    cxx: str,
    ldflags: str = WSL_LDFLAGS,
    runtime_lib: str = WSL_RUNTIME_LIB,
    cxxflags: str = "",
) -> dict:
    work = paths.BUILDS / name
    work.mkdir(parents=True, exist_ok=True)
    tar = work / "src.tar"
    print(f"[{name}] exporting {src_info['ref']} = {src_info['sha'][:10]} -> {tar}")
    subprocess.run(["git", "-C", str(repo), "archive", "--format=tar", "-o", str(tar), src_info["sha"]], check=True)
    pin = _numpy_pin()
    log_path = work / "build.log"
    cxxflags_line = f'export CXXFLAGS="{cxxflags}"\n' if cxxflags else ""  # unset unless given (as before)
    script = f"""
for t in "{cc}" "{cxx}" uv; do command -v "$t" >/dev/null || {{ echo "MISSING TOOL: $t"; exit 3; }}; done
B="$HOME/pgmbench/builds/{name}"; E="$HOME/pgmbench/envs/{name}"
rm -rf "$B" "$E"; mkdir -p "$B/src"
tar -xf "{to_wsl_path(tar)}" -C "$B/src"
export CC="{cc}" CXX="{cxx}"
export LDFLAGS="{ldflags}"
{cxxflags_line}export LD_LIBRARY_PATH="{runtime_lib}"  # also for the import check below (same as the worker)
echo "@@compiler=$("{cxx}" --version | head -1)"
uv build --wheel --python {PYTHON_VERSION} --out-dir "$B/dist" "$B/src"
echo "@@compile_command=$({repro.WSL_COMPILE_COMMAND.format(name=name)})"
W=$(ls "$B"/dist/*.whl | head -1)
uv venv --python {PYTHON_VERSION} "$E"
uv pip install --python "$E/bin/python" "$W" {f"numpy=={pin}" if pin else ""}
"$E/bin/python" -c 'import numpy, power_grid_model'  # fails the build if the library cannot be loaded
echo "@@wheel=$(basename "$W")"
echo "@@wheel_sha256=$(sha256sum "$W" | cut -d' ' -f1)"
echo "@@env_root=$E"
echo "@@python_path=$E/bin/python"
echo "@@home=$HOME"
echo "@@pgm_version=$("$E/bin/python" -c 'import power_grid_model as p; print(p.__version__)')"
echo "@@kernel=$(uname -r)"
"""
    print(f"[{name}] building wheel with {toolchain} in WSL ({wsl_distro()}; log: {log_path}) ...")
    t0 = dt.datetime.now()
    proc = wsl_run(script, log=log_path)
    text = log_path.read_text(encoding="utf-8", errors="replace")
    if proc.returncode != 0:
        missing = [line for line in text.splitlines() if line.startswith("MISSING TOOL")]
        hint = f" ({missing[0]}; install it in WSL, e.g. `brew install gcc llvm`)" if missing else ""
        raise RuntimeError(f"[{name}] WSL build failed{hint}, see {log_path}")
    # markers may follow a build-log line without a trailing newline: match them anywhere in a line
    kv = dict(re.findall(r"@@(\w+)=(.*)$", text, flags=re.MULTILINE))
    if not _cmake_used_compiler(text, COMPILER_ID[toolchain], cxx):
        raise RuntimeError(f"[{name}] CMake did not use {cxx}; see {log_path}")
    return {
        "wheel": kv["wheel"],
        "wheel_sha256": kv["wheel_sha256"],
        "compiler": kv["compiler"],
        "pgm_version": kv["pgm_version"],
        "platform": "wsl",
        "wsl_distro": wsl_distro(),
        "wsl_kernel": kv["kernel"],
        "env_root": kv["env_root"],
        "python_path": kv["python_path"],
        "wsl_home": kv["home"],
        "cc": cc,
        "cxx": cxx,
        "ldflags": ldflags,
        "ld_library_path": runtime_lib,
        "build_seconds": round((dt.datetime.now() - t0).total_seconds()),
    }


def _wsl_env_ok(info: dict) -> bool:
    if info.get("platform") != "wsl":
        return True
    r = wsl_run(f'test -x "{info["python_path"]}"', timeout=60)
    return r.returncode == 0


# ------------------------------------------------------------------ entry points
def build_variant(
    name: str,
    ref: str,
    repo: Path,
    force: bool = False,
    toolchain: str = "msvc",
    cc: str | None = None,
    cxx: str | None = None,
    ldflags: str | None = None,
    runtime_lib: str | None = None,
    cxxflags: str | None = None,
) -> dict:
    """cxxflags: extra C++ compiler flags (CXXFLAGS for CMake's configure), e.g. -falign-functions=64; empty or
    None sets no CXXFLAGS at all, i.e. exactly the build of before (and the key is recorded only when set)."""
    _check_variant(name, toolchain)
    cxxflags = cxxflags or ""
    if toolchain not in HOST_TOOLCHAINS:
        raise ValueError(
            f"[{name}] toolchain {toolchain!r} cannot be built on this {paths.HOST} host "
            f"(available here: {', '.join(HOST_TOOLCHAINS)})"
        )
    if toolchain.startswith("wsl-"):
        cc, cxx = cc or WSL_COMPILERS[toolchain][0], cxx or WSL_COMPILERS[toolchain][1]
    elif toolchain in NATIVE_TOOLCHAINS:
        cc, cxx = _native_compilers(toolchain, cc, cxx)
    src_info = resolve(repo, ref)
    info_path = paths.build_info_path(name)
    if info_path.exists() and not force:
        existing = json.loads(info_path.read_text())
        if (
            existing.get("sha") == src_info["sha"]
            and existing.get("toolchain", "msvc") == toolchain
            and existing.get("cxx") == cxx
            and existing.get("ldflags", WSL_LDFLAGS) == (WSL_LDFLAGS if ldflags is None else ldflags)
            and existing.get("cxxflags", "") == cxxflags
            and _wsl_env_ok(existing)
        ):
            print(f"[{name}] up to date ({src_info['sha'][:10]}, {toolchain}), skipping (use --force to rebuild)")
            return existing
    if name in {copy_base(e) for e in variants_in_use()}:  # the variant itself or one of its file copies
        raise RuntimeError(
            f"[{name}] is used by the campaign that is running now; rebuilding would replace its "
            "env under the running workers. Stop the campaign first."
        )
    t0 = dt.datetime.now()
    if toolchain.startswith("wsl-"):
        assert cc is not None and cxx is not None  # defaulted above for wsl-* toolchains
        built = _build_wsl(
            name,
            toolchain,
            src_info,
            repo,
            cc,
            cxx,
            WSL_LDFLAGS if ldflags is None else ldflags,
            WSL_RUNTIME_LIB if runtime_lib is None else runtime_lib,
            cxxflags,
        )
    elif toolchain in NATIVE_TOOLCHAINS:
        assert cc is not None and cxx is not None
        built = _build_native(name, toolchain, src_info, repo, cc, cxx, ldflags or "", runtime_lib or "", cxxflags)
    else:
        built = _build_windows(name, toolchain, src_info, repo, cxxflags)
    info = {
        "variant": name,
        **src_info,
        "repo": str(repo),
        "toolchain": toolchain,
        "python": PYTHON_VERSION,
        "numpy_pin": _numpy_pin(),
        "built_at": t0.isoformat(timespec="seconds"),
        **built,
        **({"cxxflags": cxxflags} if cxxflags else {}),
    }
    # for reports only (never part of the build key): build tools, build type, compiler id, C++ flags
    info["build_details"] = repro.build_details(paths.BUILDS / name, info["wheel_sha256"])
    info_path.parent.mkdir(parents=True, exist_ok=True)
    info_path.write_text(json.dumps(info, indent=2))
    print(f"[{name}] done: {info['wheel']} with {toolchain} ({info['build_seconds']} s)")
    return info


def build_all(repo: Path, variants: dict[str, dict], force: bool = False) -> dict[str, dict]:
    # sequential on purpose: each build already saturates all cores
    return {
        name: build_variant(
            name,
            v["ref"],
            repo,
            force,
            v["toolchain"],
            v.get("cc"),
            v.get("cxx"),
            v.get("ldflags"),
            v.get("runtime_lib"),
            v.get("cxxflags"),
        )
        for name, v in variants.items()
    }


def load_build_infos(variants: list[str]) -> dict[str, dict]:
    infos = {}
    for v in variants:
        p = paths.build_info_path(v)
        if not p.exists():
            raise FileNotFoundError(f"variant {v!r} is not built; run `uv run pgmbench build {v}` first")
        info = json.loads(p.read_text())
        info.setdefault("toolchain", "msvc")  # build infos from before toolchains existed
        info.setdefault("platform", "windows")
        infos[v] = info
    return infos


# ------------------------------------------------------------------ A/A control env and file copies
def aa_env_name(baseline: str) -> str:
    return f"{baseline}-aa"


def copy_env_name(variant: str, i: int) -> str:
    """The i-th (1-based) file copy of a variant's env, for copy rotation (plan key ``copies``)."""
    return f"{variant}-c{i}"


def _pgm_binaries(env: Path) -> dict[str, str]:
    """sha256 of every file of the installed power_grid_model package (relative path -> hash)."""
    # <env>/Lib/site-packages (Windows) or <env>/lib/pythonX.Y/site-packages (Linux, macOS)
    pkg = next(
        p for pattern in ("*/site-packages", "*/*/site-packages") for p in env.glob(f"{pattern}/power_grid_model")
    )
    return {
        str(p.relative_to(pkg)): _sha256(p)
        for p in sorted(pkg.rglob("*"))
        if p.is_file() and "__pycache__" not in p.parts
    }


def ensure_aa_env(baseline: str = "main") -> dict:
    """envs/<baseline>-aa: the *same* baseline wheel installed as separate file copies (``--link-mode copy``).
    Two processes loading one DLL file share its physical code pages, which A/B never can (different builds);
    separate copies make the A/A control see the same memory situation as A/B. See ensure_copy_env."""
    return ensure_copy_env(baseline, aa_env_name(baseline))


def ensure_copy_env(variant: str, name: str) -> dict:
    """envs/<name>: the variant's wheel installed again as separate file copies (``--link-mode copy``), verified
    byte-identical with envs/<variant>; reused while its info records the variant's wheel hash and the env exists,
    else recreated. Its build info is the variant's (same sha and wheel hash, hence the same build key) plus
    ``copy_of`` / ``link_mode``. For a WSL variant the copy lives in the VM next to the variant's env (see
    _ensure_copy_env_wsl)."""
    base = load_build_infos([variant])[variant]
    if base["platform"] == "wsl":
        return _ensure_copy_env_wsl(variant, name, base)
    info_path = paths.build_info_path(name)
    if info_path.exists():
        info = json.loads(info_path.read_text())
        if info.get("wheel_sha256") == base["wheel_sha256"] and paths.env_python(name).exists():
            return info
    wheel = paths.BUILDS / variant / "dist" / base["wheel"]
    if _sha256(wheel) != base["wheel_sha256"]:
        raise RuntimeError(f"{wheel} does not match envs/{variant}'s wheel hash; rebuild {variant} first")
    numpy_version = subprocess.run(
        [str(paths.env_python(variant)), "-I", "-c", "import numpy; print(numpy.__version__)"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    env = paths.ENVS / name
    if env.exists():
        shutil.rmtree(env)
    print(f"[{name}] creating a file copy of envs/{variant} (separate file copies of the same wheel)")
    subprocess.run(["uv", "venv", "--python", PYTHON_VERSION, str(env)], check=True, capture_output=True)
    subprocess.run(
        [
            "uv",
            "pip",
            "install",
            "--link-mode",
            "copy",
            "--python",
            str(paths.env_python(name)),
            str(wheel),
            f"numpy=={numpy_version}",
        ],
        check=True,
        capture_output=True,
    )
    if _pgm_binaries(env) != _pgm_binaries(paths.ENVS / variant):
        raise RuntimeError(f"envs/{name} is not byte-identical to envs/{variant}")
    info = {
        **base,
        "variant": name,
        "copy_of": variant,
        "link_mode": "copy",
        "built_at": dt.datetime.now().isoformat(timespec="seconds"),
    }
    info_path.write_text(json.dumps(info, indent=2))
    return info


def _ensure_copy_env_wsl(variant: str, name: str, base: dict) -> dict:
    """WSL counterpart of ensure_copy_env: $HOME/pgmbench/envs/<name>, the variant's wheel installed with
    ``--link-mode copy`` (uv's default hardlinks its cache, so even two envs of one wheel would share inodes and
    page-cache pages). The A/A copy <baseline>-aa is not the default control of WSL campaigns (that stays the
    baseline env, so that existing campaigns resume unchanged): opt in with ``control_env = "copy"`` in the plan."""
    info_path = paths.build_info_path(name)
    if info_path.exists():
        info = json.loads(info_path.read_text())
        if info.get("wheel_sha256") == base["wheel_sha256"] and _wsl_env_ok(info):
            return info
    base_env = base["env_root"].rstrip("/")
    env = f"{base_env.rsplit('/', 1)[0]}/{name}"
    wheel = f"{base['wsl_home']}/pgmbench/builds/{variant}/dist/{base['wheel']}"
    # the package files of both envs, as "<sha256>  <relative path>" lines, must be identical
    sums = (
        'd=$(ls -d "$1"/lib/python*/site-packages/power_grid_model) && cd "$d" && '
        "find . -type f -not -path '*__pycache__*' | LC_ALL=C sort | xargs sha256sum"
    )
    script = f"""
set -e
test "$(sha256sum "{wheel}" | cut -d' ' -f1)" = "{base["wheel_sha256"]}"
numpy_version=$("{base_env}/bin/python" -I -c 'import numpy; print(numpy.__version__)')
rm -rf "{env}"
uv venv --python {PYTHON_VERSION} "{env}"
uv pip install --link-mode copy --python "{env}/bin/python" "{wheel}" "numpy==$numpy_version"
sums() {{ {sums}; }}
test "$(sums "{base_env}")" = "$(sums "{env}")"
"""
    print(f"[{name}] creating a file copy of {base_env} in WSL (separate file copies of the same wheel)")
    log = paths.BUILDS / name / "build.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    if wsl_run(script, log=log).returncode != 0:
        raise RuntimeError(
            f"[{name}] creating the WSL file copy failed (wheel changed, or not byte-identical); see {log}"
        )
    info = {
        **base,
        "variant": name,
        "copy_of": variant,
        "link_mode": "copy",
        "env_root": env,
        "python_path": f"{env}/bin/python",
        "built_at": dt.datetime.now().isoformat(timespec="seconds"),
    }
    info_path.parent.mkdir(parents=True, exist_ok=True)
    info_path.write_text(json.dumps(info, indent=2))
    return info
