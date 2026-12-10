# SPDX-FileCopyrightText: Martijn Govers <martygovers@hotmail.com>
#
# SPDX-License-Identifier: MPL-2.0

"""Well-known locations of the harness."""

import os
import sys
from pathlib import Path

# The one place that tells operating systems apart: "windows", "macos" or "linux" (also a Linux inside WSL).
HOST = {"win32": "windows", "darwin": "macos"}.get(sys.platform, "linux")

ROOT = Path(__file__).resolve().parents[2]
BUILDS = ROOT / "builds"
ENVS = ROOT / "envs"
CACHE = ROOT / "cache"
# campaign data; env PGMBENCH_RESULTS points it elsewhere (e.g. a scratch directory for a test run)
RESULTS = Path(os.environ.get("PGMBENCH_RESULTS") or ROOT / "results").resolve()
CONFIGS = ROOT / "configs"
WORKER_MAIN = Path(__file__).resolve().parent / "worker" / "main.py"

DEFAULT_PGM_REPO = (ROOT.parent / "mgovers-power-grid-model").resolve()

# variant name -> git ref in the PGM repo. "branch" is whatever is checked out at build time.
DEFAULT_VARIANTS = {"main": "main", "branch": "HEAD"}


# interpreter inside a virtual environment (venv layout differs between Windows and POSIX)
VENV_PYTHON = ("Scripts", "python.exe") if HOST == "windows" else ("bin", "python")


def env_python(variant: str) -> Path:
    return ENVS.joinpath(variant, *VENV_PYTHON)


def build_info_path(variant: str) -> Path:
    return ENVS / variant / "build_info.json"
