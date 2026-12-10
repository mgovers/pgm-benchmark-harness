# SPDX-FileCopyrightText: Martijn Govers <martygovers@hotmail.com>
#
# SPDX-License-Identifier: MPL-2.0

"""Well-known locations of the harness."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BUILDS = ROOT / "builds"
ENVS = ROOT / "envs"
CACHE = ROOT / "cache"
RESULTS = ROOT / "results"
CONFIGS = ROOT / "configs"
WORKER_MAIN = Path(__file__).resolve().parent / "worker" / "main.py"

DEFAULT_PGM_REPO = (ROOT.parent / "mgovers-power-grid-model").resolve()

# variant name -> git ref in the PGM repo. "branch" is whatever is checked out at build time.
DEFAULT_VARIANTS = {"main": "main", "branch": "HEAD"}


def env_python(variant: str) -> Path:
    return ENVS / variant / "Scripts" / "python.exe"


def build_info_path(variant: str) -> Path:
    return ENVS / variant / "build_info.json"
