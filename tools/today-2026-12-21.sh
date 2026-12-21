#!/bin/bash
# SPDX-FileCopyrightText: Martijn Govers <martygovers@hotmail.com>
#
# SPDX-License-Identifier: MPL-2.0
#
# 21 December, daytime chain (hand-over tasks B.1 and B.2), unattended and resumable.
#   bash tools/today-2026-12-21.sh [start-step]     (Git Bash, from anywhere; default step 1)
# Steps (one timing job at a time; each campaign resumes if it already exists):
#   1  build p4f (final PR #4 / #1772 -wip head a8a168299) for 4 compilers
#   2  time p4f vs p4h (PR #4 head before the CI fixes), pmaddr plan, 4 compilers: expect no difference
#   3  second pass of n-p4h-asym-clang and n-p4h-asym-clangcl (--until-pass 2)
# Log: results/today-2026-12-21.log. Does not start a campaign on battery.
set -u
cd "$(dirname "$0")/.."
LOG=results/today-2026-12-21.log
log() { echo "[$(date +%H:%M)] $*" | tee -a "$LOG"; }
mains() { uv run python -c "import psutil,sys; b=psutil.sensors_battery(); sys.exit(0 if b is None or b.power_plugged else 1)" 2>/dev/null; }
wait_mains() { until mains; do log "on battery: waiting"; sleep 300; done; }
run() {  # name plan baseline candidate [extra serve args]
  local n=$1 p=$2 b=$3 c=$4; shift 4
  wait_mains; log "start $n ($b vs $c, $p) $*"
  uv run pgmbench serve --port 8765 --start "$n" --plan "$p" --baseline "$b" --candidate "$c" "$@" --exit-when-done </dev/null >>"results/serve-$n.log" 2>&1
  log "end $n rc=$?"
}
declare -A SUF=([msvc]="" [gcc]="-gcc" [clang]="-clang" [clangcl]="-clangcl")
K="msvc gcc clang clangcl"
step=${1:-1}

if [ "$step" -le 1 ]; then
  for k in $K; do v="p4f${SUF[$k]}"; log "build $v"; uv run pgmbench build "$v" >"results/build-$v.log" 2>&1 || log "FAILED build $v"; done
fi
if [ "$step" -le 2 ]; then
  for k in $K; do s=${SUF[$k]}; run "q-p4f-$k" pmaddr "p4h$s" "p4f$s"; done
fi
if [ "$step" -le 3 ]; then
  for k in clang clangcl; do s=${SUF[$k]}; run "n-p4h-asym-$k" asymr "p2h$s" "p4h$s" --until-pass 2; done
fi
log "today done"
