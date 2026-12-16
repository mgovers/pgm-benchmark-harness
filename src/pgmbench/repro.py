# SPDX-FileCopyrightText: Martijn Govers <martygovers@hotmail.com>
#
# SPDX-License-Identifier: MPL-2.0

"""Reproducibility record: exactly which PGM builds were measured, how they were built, and on what machine.

Capture (new builds and campaigns; purely additive, never part of a build key or the harness fingerprint):

* :func:`build_details` at build time (``build_info.json["build_details"]``) and again at campaign creation:
  CMake / Ninja / scikit-build-core versions, build type, generator, CMake's compiler identification and the
  C++ flags of a library translation unit. Parsed from the build log and CMake's ``compile_commands.json``
  (both written by CMake / scikit-build-core itself, so the same on every platform);
* :func:`campaign_record` at campaign creation (meta ``repro``): machine, harness git state, WSL details;
* the worker ``hello`` versions (exact Python, numpy, PGM) at the first session (meta ``runtime``).

Report side, :func:`describe` turns a campaign's meta into labelled fields. For campaigns recorded before
this existed it derives what can be *verified* (a build log only counts if the wheel hash in or next to it
matches the campaign's wheel) and returns ``None`` for everything else, so the report shows it as unknown.
"""

from __future__ import annotations

import functools
import hashlib
import json
import platform
import re
import shlex
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import psutil

from pgmbench import paths

UNKNOWN = None  # an unknown field value; rendered as "unknown" by the reports

# (label, value or None, provenance note: "" = recorded at the time, else how it was derived)
Field = tuple[str, str | None, str]


# ------------------------------------------------------------------ capture
def git_state(repo: Path) -> dict:
    """Commit, branch and dirty flag of a git checkout ({} if it is not one or git is unavailable)."""

    def git(*args: str) -> str:
        return subprocess.run(
            ["git", "-C", str(repo), *args], check=True, capture_output=True, text=True, timeout=30
        ).stdout.strip()

    try:
        return {
            "sha": git("rev-parse", "HEAD"),
            "branch": git("rev-parse", "--abbrev-ref", "HEAD"),
            "dirty": bool(git("status", "--porcelain", "--untracked-files=no")),
        }
    except OSError, subprocess.SubprocessError:
        return {}


def inferred_harness_commit(meta: dict, repo: Path | None = None) -> str | None:
    """Harness commit of a campaign created before its git state was recorded (meta ``repro``): the newest commit,
    by author date, not after the campaign's creation, provided its worker files have the recorded worker code
    fingerprint (otherwise the tree was dirty then: None). Uncommitted changes outside the worker cannot be seen,
    hence "inferred". None if it cannot be told (no creation time / fingerprint, no git)."""
    created, fp = meta.get("created_at"), meta.get("harness")
    if not created or not fp:
        return None
    return _infer_commit(str(repo or paths.ROOT), str(created), tuple(sorted(fp.items())))


@functools.lru_cache(maxsize=64)
def _infer_commit(repo: str, created: str, fingerprint: tuple[tuple[str, str], ...]) -> str | None:
    def git(*args: str) -> bytes:
        return subprocess.run(["git", "-C", repo, *args], check=True, capture_output=True, timeout=30).stdout

    worker = paths.WORKER_MAIN.parent.relative_to(paths.ROOT).as_posix()
    try:
        when = datetime.fromisoformat(created).astimezone()  # recorded as naive local time
        for line in git("log", "--format=%H %aI", "HEAD").decode().splitlines():
            sha, date = line.split(" ", 1)
            if datetime.fromisoformat(date) > when:
                continue
            for name, digest in fingerprint:
                data = git("show", f"{sha}:{worker}/{name}").replace(b"\r\n", b"\n")
                if hashlib.sha256(data).hexdigest()[:16] != digest:
                    return None
            return sha
    except OSError, subprocess.SubprocessError, ValueError:
        pass
    return None


def cpu_model() -> str | None:
    """Marketing name of the CPU. There is no portable API (``platform.processor()`` is only a family/model id
    on Windows and often empty on Linux), hence one small lookup per OS."""
    try:
        if sys.platform == "win32":
            import winreg

            key = r"HARDWARE\DESCRIPTION\System\CentralProcessor\0"
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, key) as k:
                return str(winreg.QueryValueEx(k, "ProcessorNameString")[0]).strip() or None
        if sys.platform == "darwin":
            out = subprocess.run(
                ["sysctl", "-n", "machdep.cpu.brand_string"], check=False, capture_output=True, text=True, timeout=10
            )
            return out.stdout.strip() or None
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError, subprocess.SubprocessError:
        pass
    return platform.processor() or None


def machine_info() -> dict:
    freq = psutil.cpu_freq()
    try:
        os_release = platform.freedesktop_os_release().get("PRETTY_NAME")
    except OSError:
        os_release = None
    return {
        "hostname": platform.node(),
        "os": platform.platform(),
        "os_version": platform.version(),
        "os_release": os_release,
        "cpu_model": cpu_model(),
        "cpu_id": platform.processor() or None,
        "physical_cores": psutil.cpu_count(logical=False),
        "logical_cpus": psutil.cpu_count(),
        # max frequency as reported by the OS: the base clock on Windows, the max (turbo) clock on Linux
        "cpu_max_mhz": round(freq.max) if freq and freq.max else None,
        "memory_gb": round(psutil.virtual_memory().total / 2**30, 1),
        "controller_python": sys.version.split()[0],
    }


def wsl_info() -> dict:
    """Distro, kernel and OS release of the WSL instance the WSL variants run in."""
    from pgmbench.build import wsl_distro, wsl_run  # lazy: build imports this module

    try:
        r = wsl_run('uname -r; . /etc/os-release && echo "$PRETTY_NAME"', timeout=60)
    except OSError, subprocess.SubprocessError:
        return {"distro": wsl_distro()}
    lines = (r.stdout or "").splitlines() if r.returncode == 0 else []
    return {
        "distro": wsl_distro(),
        "kernel": lines[0].strip() if lines else None,
        "os_release": lines[1].strip() if len(lines) > 1 else None,
    }


def campaign_record(builds: dict[str, dict]) -> dict:
    """Meta ``repro`` of a new campaign: machine, harness git state, WSL details, per-slot build details."""
    rec: dict = {"machine": machine_info(), "harness_git": git_state(paths.ROOT)}
    if any(b.get("platform") == "wsl" for b in builds.values()):
        rec["wsl"] = wsl_info()
    rec["builds"] = {slot: b.get("build_details") or build_details_for(b) for slot, b in builds.items()}
    return rec


# ------------------------------------------------------------------ build logs (CMake / scikit-build-core output)
_LOG_PATTERNS = {
    "cmake": r"CMake version: (\S+)",
    "scikit_build_core": r"\*\*\* scikit-build-core (\S+)",
    "ninja": r"Ninja version: (\S+)",
    "build_type": r"-DCMAKE_BUILD_TYPE(?::\w+)?=(\w+)",
    "generator": r"\s'?-G'?\s*'?([^'\s]+)",
    "compiler_id": r"The CXX compiler identification is (.+?)\s*$",
    "compiler_path": r"Check for working CXX compiler: (.+?)(?: - skipped| - works)?\s*$",
    "vctools_version": r"^VCToolsVersion=(\S+)",
    "python_full": r"^Using CPython (\S+)",  # WSL builds: the env's interpreter
    "numpy": r"^ \+ numpy==(\S+)",  # WSL builds: installed into the env
}
# arguments that only name inputs/outputs/include dirs, not code generation (dropped from the flags)
_ARG_WITH_VALUE = {"-o", "-c", "/c", "-MT", "-MF", "-MQ", "-isystem", "-include", "-I"}
_ARG_PREFIXES = (
    "-I",
    "/I",
    "-external:I",
    "/external:I",
    "-isystem",
    "-imsvc",
    "/imsvc",
    "/Fo",
    "/Fd",
    "-Fo",
    "-Fd",
    "-fmodule-mapper=",
    "@",
)
# shell snippet (WSL builds): the compile_commands.json entry of the first C API library translation unit, as
# '"command": "..."'. CMake writes one key per line, so grep suffices; {name} = variant.
WSL_COMPILE_COMMAND = (
    """grep -m1 -E '"command": .*/power_grid_model_c/src/[^/ ]*\\.cpp"' """
    """"$HOME/pgmbench/builds/{name}/src/build/compile_commands.json" | sed -E 's/,[[:space:]]*$//' || true"""
)


def parse_build_log(text: str) -> dict:
    out = {}
    for key, pat in _LOG_PATTERNS.items():
        m = re.search(pat, text, flags=re.MULTILINE)
        if m:
            out[key] = m.group(1).strip()
    m = re.search(r"@@compile_command=(.*)$", text, flags=re.MULTILINE)  # WSL builds: see build._build_wsl
    cmd = _command_from_entry_line(m.group(1)) if m else None
    if cmd:
        out["cxx_flags"] = compile_flags(cmd)
    return out


def _command_from_entry_line(line: str) -> str | None:
    """'"command": "..."' (one line of compile_commands.json, see WSL_COMPILE_COMMAND) -> the command."""
    try:
        return str(json.loads("{" + line.strip() + "}")["command"])
    except ValueError, KeyError, TypeError:
        return None


def compile_flags(command: str) -> str:
    """The code-generation flags of a compile command: without the compiler, file names and include dirs."""
    tokens = shlex.split(command, posix=False)[1:]
    out, skip = [], False
    for t in tokens:
        if t == "--":  # clang-cl: only file names follow
            break
        if skip:
            skip = False
        elif t in _ARG_WITH_VALUE:
            skip = True
        elif not t.startswith(_ARG_PREFIXES):
            out.append(t)
    return " ".join(out)


def _library_compile_command(compile_commands: Path) -> str | None:
    """Command of the first translation unit of the PGM C API library (power_grid_model_c/src/*.cpp)."""
    try:
        entries = json.loads(compile_commands.read_text(encoding="utf-8"))
    except OSError, ValueError:
        return None
    lib = sorted(
        (e for e in entries if re.search(r"/power_grid_model_c/src/[^/]+\.cpp$", e.get("file", "").replace("\\", "/"))),
        key=lambda e: e["file"],
    )
    return lib[0].get("command") if lib else None


@functools.lru_cache(maxsize=64)
def _file_sha256(path: str, _mtime_ns: int, _size: int) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _wheel_matches(build_dir: Path, log_text: str, wheel_sha256: str | None) -> bool:
    """Whether the build directory still holds the build with this wheel (it is overwritten on rebuild)."""
    if not wheel_sha256:
        return False
    m = re.search(r"@@wheel_sha256=(\w+)", log_text)  # WSL builds log their wheel hash
    if m:
        return m.group(1) == wheel_sha256
    for w in (build_dir / "dist").glob("*.whl"):
        st = w.stat()
        if _file_sha256(str(w), st.st_mtime_ns, st.st_size) == wheel_sha256:
            return True
    return False


def build_details(build_dir: Path, wheel_sha256: str | None) -> dict:
    """Build tool versions, build type and flags of the build in ``build_dir`` (``builds/<variant>``), or
    ``{"verified": False}`` if that directory now holds a different build than the wheel ``wheel_sha256``."""
    try:
        log = (build_dir / "build.log").read_text(encoding="utf-8", errors="replace")
    except OSError:
        return {"verified": False, "note": "no build log"}
    if not _wheel_matches(build_dir, log, wheel_sha256):
        return {"verified": False, "note": "build log belongs to another build of this variant"}
    out = {"verified": True, **parse_build_log(log)}
    if "cxx_flags" not in out:
        cmd = _library_compile_command(build_dir / "src" / "build" / "compile_commands.json")
        if cmd:
            out["cxx_flags"] = compile_flags(cmd)
    return out


def build_details_for(build: dict) -> dict:
    """:func:`build_details` of a campaign's build record (an A/A copy env uses its baseline's build)."""
    variant = build.get("copy_of") or build.get("variant") or ""
    if not variant:
        return {"verified": False, "note": "variant unknown"}
    out = build_details(paths.BUILDS / variant, build.get("wheel_sha256"))
    if out["verified"] and "cxx_flags" not in out and build.get("platform") == "wsl":
        # built before the build log carried the compile command: read it from the build tree in WSL, which
        # is replaced together with the log (and the log matched the wheel above)
        cmd = _wsl_library_compile_command(variant)
        if cmd:
            out["cxx_flags"] = compile_flags(cmd)
    return out


@functools.lru_cache(maxsize=32)
def _wsl_library_compile_command(variant: str) -> str | None:
    from pgmbench.build import wsl_run  # lazy: build imports this module

    try:
        r = wsl_run(WSL_COMPILE_COMMAND.format(name=variant), timeout=60)
    except OSError, subprocess.SubprocessError:
        return None
    return _command_from_entry_line(r.stdout or "") if r.returncode == 0 else None


def _env_numpy(build: dict) -> str | None:
    """numpy version installed in a Windows-side variant env, if that env still holds the campaign's wheel."""
    env = paths.ENVS / str(build.get("env") or build.get("variant") or "")
    try:
        current = json.loads((env / "build_info.json").read_text())
    except OSError, ValueError:
        return None
    if current.get("wheel_sha256") != build.get("wheel_sha256"):
        return None
    for pattern in ("Lib/site-packages/numpy-*.dist-info", "lib/python*/site-packages/numpy-*.dist-info"):
        for d in env.glob(pattern):
            return d.name[len("numpy-") : -len(".dist-info")]
    return None


# ------------------------------------------------------------------ report side
def compiler_short(build: dict, details: dict | None = None) -> str:
    """'MSVC 19.52.37029', 'GNU 16.2.0', 'clang-cl 22.1.3', ...: CMake's identification when known, else the
    version banner."""
    cid = (details or {}).get("compiler_id") or ""
    m = re.match(r"(\w+) ([\d.]+)( with MSVC-like command-line)?", cid)
    if m:
        name = "clang-cl" if m.group(3) else m.group(1)
        ver = m.group(2).removesuffix(".0") if name == "MSVC" else m.group(2)
        return f"{name} {ver}"
    banner = build.get("compiler") or build.get("msvc") or ""
    m = re.search(r"Compiler Version ([\d.]+)", banner)
    if m:
        return f"MSVC {m.group(1)}"
    m = re.search(r"(clang|GCC|gcc)[^\d]*([\d.]+)", banner)
    if m:
        return f"{m.group(1)} {m.group(2)}"
    return banner or build.get("toolchain", "?")


def slot_details(meta: dict, slot: str) -> dict:
    """Build details of a slot: recorded at campaign creation, else at build time, else derived now."""
    b = meta.get("builds", {}).get(slot, {})
    rec = (meta.get("repro") or {}).get("builds", {}).get(slot)
    if rec:
        return {**rec, "source": "recorded at campaign start"}
    if b.get("build_details"):
        return {**b["build_details"], "source": "recorded at build time"}
    return {**build_details_for(b), "source": "derived from the build directory (wheel hash verified)"}


def describe_slot(meta: dict, slot: str) -> list[Field]:
    b = meta.get("builds", {}).get(slot, {})
    d = slot_details(meta, slot)
    ok = bool(d.get("verified"))
    dsrc = d["source"] if ok and not d["source"].startswith("recorded") else ""

    def get(key: str) -> str | None:
        return d.get(key) if ok else None

    runtime = (meta.get("runtime") or {}).get(slot, {})

    ref = b.get("ref")
    if b.get("branch_name"):
        ref = f"{ref} (branch {b['branch_name']})"
    tree = "committed tree (git archive)"
    if b.get("dirty_ignored"):
        tree += "; the checkout had uncommitted changes, which were not built"
    platform_txt = b.get("platform", "windows")
    if platform_txt == "wsl":
        platform_txt = f"WSL2 {b.get('wsl_distro', '?')}, kernel {b.get('wsl_kernel', '?')} (at build time)"

    if runtime.get("python"):
        py: Field = ("Python", runtime["python"], "")
    elif get("python_full"):
        py = ("Python", get("python_full"), dsrc)
    else:
        py = ("Python", f"{b['python']}.? (patch not recorded)" if b.get("python") else None, "")
    if runtime.get("numpy_version"):
        npy: Field = ("numpy", runtime["numpy_version"], "")
    elif b.get("numpy_pin"):
        npy = ("numpy", b["numpy_pin"], "pinned at build time")
    elif get("numpy"):
        npy = ("numpy", get("numpy"), dsrc)
    else:
        env_np = _env_numpy(b)
        npy = ("numpy", env_np, "derived from the env (still holds this wheel)" if env_np else "")

    tools = [f"{k} {get(k)}" for k in ("cmake", "ninja", "scikit_build_core") if get(k)]
    is_windows = b.get("platform", "windows") == "windows"
    return [
        ("env [toolchain]", f"{b.get('env', b.get('variant', slot))} [{b.get('toolchain', 'msvc')}]", ""),
        ("PGM ref", ref, ""),
        ("PGM commit", b.get("sha"), ""),
        ("commit subject", b.get("subject"), ""),
        ("source state", tree, ""),
        ("compiler", b.get("compiler") or b.get("msvc"), ""),
        ("compiler (CMake id)", get("compiler_id"), dsrc),
        ("compiler path", get("compiler_path") or b.get("cxx"), dsrc if get("compiler_path") else ""),
        ("MSVC toolset", b.get("vctools_version") or get("vctools_version"), "")
        if is_windows
        else ("C++ runtime lib path", b.get("ld_library_path"), ""),
        ("build type / generator", " / ".join(x for x in (get("build_type"), get("generator")) if x) or None, dsrc),
        ("C++ flags (library TU)", get("cxx_flags"), dsrc),
        ("CXXFLAGS", b.get("cxxflags") or "(not set by the harness)", ""),
        ("LDFLAGS", "(not set by the harness)" if is_windows else b.get("ldflags"), ""),
        ("CMake / Ninja / scikit-build-core", ", ".join(tools) or None, dsrc),
        ("wheel", b.get("wheel"), ""),
        ("wheel sha256", b.get("wheel_sha256"), ""),
        ("PGM version", runtime.get("pgm_version") or b.get("pgm_version"), ""),
        py,
        npy,
        ("built at", b.get("built_at"), ""),
        ("build platform", platform_txt, ""),
    ]


def _hosts(sessions) -> list[dict]:
    """Distinct host records of the sessions (sessions.host JSON), in order of first use."""
    out: list[dict] = []
    if sessions is None or len(sessions) == 0 or "host" not in sessions:
        return out
    for h in sessions["host"]:
        try:
            d = json.loads(h) if isinstance(h, str) else None
        except ValueError:
            d = None
        if d and d not in out:
            out.append(d)
    return out


def describe_machine(meta: dict, sessions=None) -> list[Field]:
    rec = meta.get("repro") or {}
    m = rec.get("machine") or {}
    hosts = _hosts(sessions)
    h = hosts[0] if hosts else {}
    fields: list[Field] = []
    if m:
        fields += [
            ("hostname", m.get("hostname"), ""),
            ("OS", m.get("os"), ""),
            ("OS version", "; ".join(x for x in (m.get("os_version"), m.get("os_release")) if x) or None, ""),
        ]
    else:
        fields += [("hostname", h.get("hostname"), ""), ("OS", h.get("platform"), "")]
    if rec.get("wsl"):
        w = rec["wsl"]
        fields.append(("WSL", f"{w.get('distro')} ({w.get('os_release') or '?'}), kernel {w.get('kernel') or '?'}", ""))
    else:
        wsl = sorted(
            {(b.get("wsl_distro"), b.get("wsl_kernel")) for b in meta.get("builds", {}).values() if b.get("wsl_distro")}
        )
        if wsl:
            fields.append(
                ("WSL", "; ".join(f"{d}, kernel {k} (at build time; distro release not recorded)" for d, k in wsl), "")
            )

    cpu_name, cpu_src = m.get("cpu_model"), ""
    max_mhz, mhz_src = m.get("cpu_max_mhz"), ""
    if not m:  # older campaign: the CPU name / clock of this machine, if it is evidently the same machine
        same = h and h.get("hostname") == platform.node() and h.get("processor") == platform.processor()
        if same:
            cpu_name, cpu_src = cpu_model(), "derived: this machine (same hostname and CPU id)"
            mhz = psutil.cpu_freq()
            max_mhz = round(mhz.max) if mhz and mhz.max else None
            mhz_src = cpu_src if max_mhz else ""
    fields += [
        ("CPU", cpu_name, cpu_src),
        ("CPU id", m.get("cpu_id") or h.get("processor"), ""),
        (
            "cores / threads",
            _cores(m.get("physical_cores") or h.get("physical_cpus"), m.get("logical_cpus") or h.get("logical_cpus")),
            "",
        ),
        ("max clock (OS-reported; base clock on Windows)", f"{max_mhz} MHz" if max_mhz else None, mhz_src),
        (
            "RAM",
            f"{m.get('memory_gb') or h.get('memory_gb')} GB" if (m.get("memory_gb") or h.get("memory_gb")) else None,
            "",
        ),
        ("benchmark core (logical processor)", _bench_cpus(sessions), ""),
    ]
    g = rec.get("harness_git") or {}
    if g.get("sha"):
        fields.append(
            ("harness commit", f"{g['sha']}{' (dirty)' if g.get('dirty') else ' (clean)'} on {g.get('branch')}", "")
        )
    elif sha := inferred_harness_commit(meta):
        note = "inferred: not recorded then; the newest commit before the campaign's creation, with its worker code"
        fields.append(("harness commit", sha, note))
    else:
        fields.append(("harness commit", None, "the worker code fingerprint identifies the measurement code"))
    hf = meta.get("harness")
    fields.append(("worker code fingerprint", ", ".join(f"{k} {v}" for k, v in hf.items()) if hf else None, ""))
    fields.append(("controller Python", m.get("controller_python"), ""))
    if len(hosts) > 1:
        fields.append(("WARNING", f"{len(hosts)} different host records across sessions (see details)", ""))
    return fields


def _cores(physical, logical) -> str | None:
    if not physical and not logical:
        return None
    return f"{physical or '?'} / {logical or '?'}"


def _bench_cpus(sessions) -> str | None:
    if sessions is None or len(sessions) == 0 or "bench_cpu" not in sessions:
        return None
    vals = sorted({int(v) for v in sessions["bench_cpu"].dropna()})
    return ", ".join(map(str, vals)) or None


def overview_line(meta: dict) -> str:
    """One line: PGM commits, compiler, Python / numpy, harness commit (unknown parts as '?')."""
    builds = meta.get("builds", {})
    shas = " → ".join(f"{slot} {b.get('sha', '?')[:10]}" for slot, b in builds.items() if slot != "control")
    any_slot = next(iter(builds), None)
    comp = compiler_short(
        builds.get("branch") or builds.get(any_slot, {}),
        slot_details(meta, "branch" if "branch" in builds else any_slot or ""),
    )
    rt = (meta.get("runtime") or {}).get("main", {})
    b0 = builds.get("main", {})
    py = (
        rt.get("python")
        or slot_details(meta, "main").get("python_full")
        or (f"{b0['python']}.?" if b0.get("python") else "?")
    )
    npy = rt.get("numpy_version") or b0.get("numpy_pin") or _env_numpy(b0) or "?"
    g = (meta.get("repro") or {}).get("harness_git") or {}
    if g.get("sha"):
        harness = f"{g['sha'][:10]}{'+dirty' if g.get('dirty') else ''}"
    else:
        sha = inferred_harness_commit(meta)
        harness = f"≈{sha[:10]}" if sha else "?"
    return f"{shas} · {comp} · Python {py} · numpy {npy} · harness {harness}"
