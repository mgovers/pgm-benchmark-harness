#!/usr/bin/env bash
# SPDX-FileCopyrightText: Martijn Govers <martygovers@hotmail.com>
#
# SPDX-License-Identifier: MPL-2.0

# Breadth-first chain of campaigns without a server (no port opened): pass 1 for every pair, then pass 2, ...,
# then the adaptive phase. Re-run to resume. Edit CAMPAIGNS to your setup (PLAN / PASSES also from the environment,
# e.g. PLAN=tiny PASSES=1 for a dry run); on Windows run it with Git Bash.
#
# The chain only moves on when a run *finished* (its last session ended with "plan complete", "nothing left to
# run" or "pass limit reached"). Ctrl+C, `uv run pgmbench stop <campaign>`, an error or the file results/STOP
# ends the whole chain, so stopping the running campaign never starts the next one.
cd "$(dirname "$0")/.." || exit 1
RESULTS="${PGMBENCH_RESULTS:-results}"
rm -f "$RESULTS/STOP"
PLAN="${PLAN:-full}"
PASSES="${PASSES:-3}"  # = passes in the plan (configs/full.toml)
CAMPAIGNS=(  # campaign baseline candidate
  "ctl-msvc-1 main branch"
  "ctl-gcc-1 main-gcc branch-gcc"
)

finished() {  # campaign -> exit 0 if its last session finished what it was asked to do
  uv run python - "$RESULTS/$1/results.sqlite" </dev/null <<'PY'
import sqlite3, sys
db = sqlite3.connect(f"file:{sys.argv[1]}?mode=ro", uri=True)
row = db.execute("SELECT end_reason FROM sessions ORDER BY session_id DESC LIMIT 1").fetchone()
reason = (row[0] if row else None) or ""
print(f"  last session: {reason or '(none)'}")
sys.exit(0 if reason.startswith(("plan complete", "nothing left to run", "pass limit reached")) else 1)
PY
}

run() {  # campaign baseline candidate [until_pass]
  if [ -e "$RESULTS/STOP" ]; then echo "[$(date +%H:%M)] $RESULTS/STOP present: chain ends before $1"; exit 0; fi
  echo "[$(date +%H:%M)] start $1 ($2 vs $3)${4:+, until pass $4}"
  # stdin stays the terminal: Ctrl+C reaches `pgmbench run` (graceful stop; twice = immediate)
  uv run pgmbench run "$1" --plan "$PLAN" --baseline "$2" --candidate "$3" ${4:+--until-pass "$4"}
  echo "[$(date +%H:%M)] end $1"
  uv run pgmbench report "$1" </dev/null | tail -1
  if ! finished "$1"; then
    echo "[$(date +%H:%M)] $1 did not finish (stopped / error): chain ends here; re-run this script to resume"
    exit 0
  fi
}

round() {  # [until_pass]; empty = to the end (adaptive phase)
  for c in "${CAMPAIGNS[@]}"; do
    # shellcheck disable=SC2086  # word splitting intended: "campaign baseline candidate"
    run $c "$1"
  done
}

for n in $(seq 1 $PASSES); do round "$n"; done
round ""
echo "[$(date +%H:%M)] all done"
