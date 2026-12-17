#!/bin/bash
# SPDX-FileCopyrightText: Martijn Govers <martygovers@hotmail.com>
#
# SPDX-License-Identifier: MPL-2.0
#
# Tonight, 17 December: everything after the current-heads timing run, unattended and resumable.
#   bash tools/tonight-2026-12-17.sh [start-step]     (Git Bash, from anywhere; default step 0)
# Steps (one timing job at a time; each campaign resumes if it already exists):
#   0  wait until the current-heads run (heads-time.sh) has finished
#   1  build p4p (PR #4 + cheaper overflow check 0e9bc36) for 4 compilers
#   2  time p4p vs p4h (PR #4 head), 59-case plan, 9 passes, 4 compilers
#   3  pick the no-Eigen variant for the night: p4p if its asym change vs p4h is <= +0.5% on MSVC and GCC, else p4h
#   4  memory-bandwidth benchmark (tools/membw), PR #2 head vs the chosen no-Eigen variant
#   5  broad asym runs (staged plan, pass 1): PR #2 head vs new main, then no-Eigen vs PR #2 head, until 06:30
# Log: results/tonight-2026-12-17.log. Does not start on battery; serve stops at 06:30.
set -u
cd "$(dirname "$0")/.."
LOG=results/tonight-2026-12-17.log
log() { echo "[$(date +%H:%M)] $*" | tee -a "$LOG"; }
mains() { uv run python -c "import psutil,sys; b=psutil.sensors_battery(); sys.exit(0 if b is None or b.power_plugged else 1)" 2>/dev/null; }
wait_mains() { until mains; do log "on battery: waiting"; sleep 300; done; }
run() {  # name plan baseline candidate [extra serve args]
  local n=$1 p=$2 b=$3 c=$4; shift 4
  wait_mains; log "start $n ($b vs $c, $p)"
  uv run pgmbench serve --port 8765 --start "$n" --plan "$p" --baseline "$b" --candidate "$c" "$@" --exit-when-done </dev/null >"results/serve-$n.log" 2>&1
  log "end $n rc=$?"
}
declare -A SUF=([msvc]="" [gcc]="-gcc" [clang]="-clang" [clangcl]="-clangcl")
K="msvc gcc clang clangcl"
step=${1:-0}

if [ "$step" -le 0 ]; then
  log "step 0: waiting for the current-heads run (last campaign l-noeigl-gcc)"
  until [ -f results/serve-l-noeigl-gcc.log ] && ! curl -s -m 2 http://127.0.0.1:8765/status >/dev/null 2>&1 \
        && sleep 60 && ! curl -s -m 2 http://127.0.0.1:8765/status >/dev/null 2>&1; do sleep 120; done
  log "step 0: done"
fi
if [ "$step" -le 1 ]; then
  for k in $K; do v="p4p${SUF[$k]}"; log "build $v"; uv run pgmbench build "$v" >"results/build-$v.log" 2>&1 || log "FAILED build $v"; done
fi
if [ "$step" -le 2 ]; then
  for k in $K; do s=${SUF[$k]}; run "q-p4p-$k" pmaddr "p4h$s" "p4p$s"; done
fi
NOEIG=p4h
if [ "$step" -le 3 ]; then
  NOEIG=$(uv run python - <<'EOF' 2>/dev/null
import math
from pgmbench.analysis import gate as G
from pgmbench.analysis.load import load
ok = True
for k in ("msvc", "gcc"):
    c = G.case_values([load(f"q-p4p-{k}")]); a = c[c["sym"] == "asym"]["d"]
    ok &= 100 * math.expm1(a.mean()) <= 0.5
print("p4p" if ok else "p4h")
EOF
)
  NOEIG=${NOEIG:-p4h}; echo "$NOEIG" > results/tonight-noeig.txt; log "step 3: no-Eigen variant for the night: $NOEIG"
fi
[ -f results/tonight-noeig.txt ] && NOEIG=$(cat results/tonight-noeig.txt)
if [ "$step" -le 4 ]; then
  wait_mains; log "step 4: memory bandwidth (p2h vs $NOEIG)"
  uv run python tools/membw/run.py --variants p2h "$NOEIG" >>"$LOG" 2>&1; log "step 4: rc=$?"
fi
if [ "$step" -le 5 ]; then
  for k in $K; do s=${SUF[$k]}; run "n-p2h-asym-$k" asymr "nmain$s" "p2h$s" --until-pass 1 --stop-at 06:30; done
  for k in msvc gcc clangcl clang; do s=${SUF[$k]}; run "n-$NOEIG-asym-$k" asymr "p2h$s" "$NOEIG$s" --until-pass 1 --stop-at 06:30; done
fi
log "tonight done"
