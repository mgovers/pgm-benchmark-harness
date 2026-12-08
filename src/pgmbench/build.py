"""Build production-like (scikit-build-core, Release, MSVC) wheels of each variant and install them
into one isolated virtual environment per variant.

The sources are exported with ``git archive`` from the committed state of the PGM repository, so the
user's checkout is never touched (no checkout, no worktree, no build directory inside it).
"""

from __future__ import annotations

import datetime as dt
import hashlib
import io
import json
import os
import shutil
import subprocess
import tarfile
from pathlib import Path

from pgmbench import paths

PYTHON_VERSION = "3.13"

# corporate TLS interception: let uv use the Windows certificate store (inherited by subprocesses)
os.environ.setdefault("UV_SYSTEM_CERTS", "1")


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True, text=True).stdout.strip()


def resolve(repo: Path, ref: str) -> dict:
    sha = _git(repo, "rev-parse", f"{ref}^{{commit}}")
    info = {"ref": ref, "sha": sha, "subject": _git(repo, "log", "-1", "--format=%s", sha)}
    if ref == "HEAD":
        info["branch_name"] = _git(repo, "rev-parse", "--abbrev-ref", "HEAD")
        dirty = _git(repo, "status", "--porcelain", "--untracked-files=no")
        if dirty:
            print(f"WARNING: {repo} has uncommitted changes; only the committed state ({sha[:10]}) is benchmarked.")
            info["dirty_ignored"] = True
    return info


def _vcvars64() -> Path:
    vswhere = Path(r"C:\Program Files (x86)\Microsoft Visual Studio\Installer\vswhere.exe")
    install = subprocess.run(
        [str(vswhere), "-latest", "-products", "*", "-requires", "Microsoft.VisualStudio.Component.VC.Tools.x86.x64",
         "-property", "installationPath"],
        check=True, capture_output=True, text=True,
    ).stdout.strip().splitlines()[0]
    path = Path(install) / "VC" / "Auxiliary" / "Build" / "vcvars64.bat"
    if not path.exists():
        raise FileNotFoundError(path)
    return path


def _export(repo: Path, sha: str, dest: Path) -> None:
    if dest.exists():
        shutil.rmtree(dest)
    dest.mkdir(parents=True)
    archive = subprocess.run(["git", "-C", str(repo), "archive", "--format=tar", sha], check=True,
                             capture_output=True).stdout
    with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
        tar.extractall(dest, filter="data")


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build_variant(variant: str, ref: str, repo: Path, force: bool = False) -> dict:
    src_info = resolve(repo, ref)
    info_path = paths.build_info_path(variant)
    if info_path.exists() and not force:
        existing = json.loads(info_path.read_text())
        if existing.get("sha") == src_info["sha"]:
            print(f"[{variant}] up to date ({src_info['sha'][:10]}), skipping (use --force to rebuild)")
            return existing

    work = paths.BUILDS / variant
    src = work / "src"
    dist = work / "dist"
    print(f"[{variant}] exporting {ref} = {src_info['sha'][:10]} -> {src}")
    _export(repo, src_info["sha"], src)
    if dist.exists():
        shutil.rmtree(dist)

    vcvars = _vcvars64()
    log_path = work / "build.log"
    # Same as production: scikit-build-core with the default pyproject.toml config (Release, Ninja), MSVC.
    bat = work / "build.bat"
    bat.write_text(
        "@echo off\r\n"
        f'call "{vcvars}" >nul || exit /b 1\r\n'
        "echo VCToolsVersion=%VCToolsVersion%\r\n"
        "cl 2>&1 | findstr /C:\"Version\"\r\n"
        f'uv build --wheel --python {PYTHON_VERSION} --out-dir "{dist}" "{src}" || exit /b 1\r\n'
    )
    print(f"[{variant}] building wheel (log: {log_path}) ...")
    t0 = dt.datetime.now()
    with log_path.open("w", encoding="utf-8", errors="replace") as log:
        proc = subprocess.run(["cmd", "/d", "/c", str(bat)], stdout=log, stderr=subprocess.STDOUT)
    if proc.returncode != 0:
        raise RuntimeError(f"[{variant}] build failed, see {log_path}")
    log_text = log_path.read_text(encoding="utf-8", errors="replace")
    msvc = next((line.strip() for line in log_text.splitlines() if "Compiler Version" in line), "unknown")
    vctools = next((line.split("=", 1)[1].strip() for line in log_text.splitlines()
                    if line.startswith("VCToolsVersion=")), "unknown")
    wheel = next(dist.glob("*.whl"))

    env = paths.ENVS / variant
    if env.exists():
        shutil.rmtree(env)
    subprocess.run(["uv", "venv", "--python", PYTHON_VERSION, str(env)], check=True)
    py = paths.env_python(variant)
    subprocess.run(["uv", "pip", "install", "--python", str(py), str(wheel)], check=True)
    pgm_version = subprocess.run([str(py), "-c", "import power_grid_model as p; print(p.__version__)"],
                                 check=True, capture_output=True, text=True).stdout.strip()

    info = {
        "variant": variant,
        **src_info,
        "repo": str(repo),
        "wheel": wheel.name,
        "wheel_sha256": _sha256(wheel),
        "msvc": msvc,
        "vctools_version": vctools,
        "python": PYTHON_VERSION,
        "pgm_version": pgm_version,
        "built_at": t0.isoformat(timespec="seconds"),
        "build_seconds": round((dt.datetime.now() - t0).total_seconds()),
    }
    info_path.write_text(json.dumps(info, indent=2))
    print(f"[{variant}] done: {wheel.name} ({info['build_seconds']} s)")
    return info


def build_all(repo: Path, variants: dict[str, str], force: bool = False) -> dict[str, dict]:
    # sequential on purpose: each MSVC build already saturates all cores
    return {name: build_variant(name, ref, repo, force) for name, ref in variants.items()}


def load_build_infos(variants: list[str]) -> dict[str, dict]:
    infos = {}
    for v in variants:
        p = paths.build_info_path(v)
        if not p.exists():
            raise FileNotFoundError(f"variant {v!r} is not built; run `uv run pgmbench build` first")
        infos[v] = json.loads(p.read_text())
    return infos


# ------------------------------------------------------------------ A/A control env
AA_ENV = "main-aa"


def _pgm_binaries(env: Path) -> dict[str, str]:
    """sha256 of every file of the installed power_grid_model package (relative path -> hash)."""
    pkg = next((env / "Lib" / "site-packages").glob("power_grid_model"))
    return {str(p.relative_to(pkg)): _sha256(p) for p in sorted(pkg.rglob("*")) if p.is_file()
            and "__pycache__" not in p.parts}


def ensure_aa_env() -> dict:
    """envs/main-aa: the *same* main wheel installed as separate file copies (``--link-mode copy``). Two
    processes loading one DLL file share its physical code pages, which A/B never can (different builds);
    separate copies make the A/A control see the same memory situation as A/B. Byte-identity with
    envs/main is verified. Recreated whenever main's wheel changes."""
    main = load_build_infos(["main"])["main"]
    info_path = paths.build_info_path(AA_ENV)
    if info_path.exists():
        info = json.loads(info_path.read_text())
        if info.get("wheel_sha256") == main["wheel_sha256"] and paths.env_python(AA_ENV).exists():
            return info
    wheel = paths.BUILDS / "main" / "dist" / main["wheel"]
    if _sha256(wheel) != main["wheel_sha256"]:
        raise RuntimeError(f"{wheel} does not match envs/main's wheel hash; rebuild main first")
    numpy_version = subprocess.run([str(paths.env_python("main")), "-I", "-c", "import numpy; print(numpy.__version__)"],
                                   check=True, capture_output=True, text=True).stdout.strip()
    env = paths.ENVS / AA_ENV
    if env.exists():
        shutil.rmtree(env)
    print(f"[{AA_ENV}] creating A/A copy of envs/main (separate file copies of the same wheel)")
    subprocess.run(["uv", "venv", "--python", PYTHON_VERSION, str(env)], check=True, capture_output=True)
    subprocess.run(["uv", "pip", "install", "--link-mode", "copy", "--python", str(paths.env_python(AA_ENV)),
                    str(wheel), f"numpy=={numpy_version}"], check=True, capture_output=True)
    if _pgm_binaries(env) != _pgm_binaries(paths.ENVS / "main"):
        raise RuntimeError(f"envs/{AA_ENV} is not byte-identical to envs/main")
    info = {**main, "variant": AA_ENV, "copy_of": "main", "link_mode": "copy",
            "built_at": dt.datetime.now().isoformat(timespec="seconds")}
    info_path.write_text(json.dumps(info, indent=2))
    return info
