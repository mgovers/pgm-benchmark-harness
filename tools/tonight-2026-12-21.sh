#!/bin/bash
# SPDX-FileCopyrightText: Martijn Govers <martygovers@hotmail.com>
#
# SPDX-License-Identifier: MPL-2.0
#
# 21 December, evening and night chain (hand-over tasks B.4 and B.5), unattended and resumable.
#   bash tools/tonight-2026-12-21.sh [start-step]     (Git Bash, from anywhere; default step 1)
# Steps (one timing job at a time; each campaign resumes if it already exists):
#   1  broad symmetric run, PR #4 head (p4h) vs PR #2 head (p2h), plan symr, pass 1, 4 compilers (no stop time)
#   2  night: remaining passes of the n-* asym campaigns, breadth-first: pass 2 everywhere, then pass 3; stops at
#      07:00. Every campaign start is skipped once it is between 07:00 and 18:00, because `--stop-at 07:00` started
#      after 07:00 means 07:00 tomorrow.
# Log: results/tonight-2026-12-21.log. Does not start a campaign on battery.
set -u
cd "$(dirname "$0")/.."
LOG=results/tonight-2026-12-21.log
STOP=07:00
log() { echo "[$(date +%H:%M)] $*" | tee -a "$LOG"; }
mains() { uv run python -c "import psutil,sys; b=psutil.sensors_battery(); sys.exit(0 if b is None or b.power_plugged else 1)" 2>/dev/null; }
wait_mains() { until mains; do log "on battery: waiting"; sleep 300; done; }
morning() { local h; h=$((10#$(date +%H))); [ "$h" -ge 7 ] && [ "$h" -lt 18 ]; }
run() {  # name plan baseline candidate [extra serve args]
  local n=$1 p=$2 b=$3 c=$4; shift 4
  wait_mains; log "start $n ($b vs $c, $p) $*"
  uv run pgmbench serve --port 8765 --start "$n" --plan "$p" --baseline "$b" --candidate "$c" "$@" --exit-when-done </dev/null >>"results/serve-$n.log" 2>&1
  log "end $n rc=$?"
}
night() {  # like run, with the stop time, skipped in the morning
  if morning; then log "skip $1: past $STOP"; return; fi
  run "$@" --stop-at "$STOP"
}
declare -A SUF=([msvc]="" [gcc]="-gcc" [clang]="-clang" [clangcl]="-clangcl")
K="msvc gcc clang clangcl"
step=${1:-1}

if [ "$step" -le 1 ]; then
  for k in $K; do s=${SUF[$k]}; run "s-p4h-sym-$k" symr "p2h$s" "p4h$s" --until-pass 1; done
fi
if [ "$step" -le 2 ]; then
  for pass in 2 3; do
    for k in msvc gcc clang clangcl; do s=${SUF[$k]}; night "n-p4h-asym-$k" asymr "p2h$s" "p4h$s" --until-pass "$pass"; done
    for k in msvc gcc clang clangcl; do s=${SUF[$k]}; night "n-p2h-asym-$k" asymr "nmain$s" "p2h$s" --until-pass "$pass"; done
  done
fi
log "tonight done"
