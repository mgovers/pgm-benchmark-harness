<!-- SPDX-FileCopyrightText: Martijn Govers <martygovers@hotmail.com>

SPDX-License-Identifier: MPL-2.0 -->

# pgmbench: A/B runtime benchmark of power-grid-model branches

Compares the runtime of the branch checked out in `../mgovers-power-grid-model` against its `main`,
using production-like builds (scikit-build-core from `pyproject.toml`, CMake Release, MSVC, Ninja).

Context: the branch replaces the fixed-size Eigen arrays behind `three_phase_tensor.hpp` (asymmetric
calculations) by a custom implementation; the sparse LU solver still uses Eigen. Symmetric calculations
should be unaffected (apart from the `asym_load` / `asym_gen` / `asym_*_sensor` input interfaces).

**Disclaimer:** This project is mostly vibecoded. In its current form, it is a hobby project at best.
No guarantees on quality, accuracy, security or portability are made; see [SECURITY.md](SECURITY.md)
before enabling network access.

## Quick start

```powershell
# 1. build both variants (once, ~3-4 min each; re-run after new commits: it skips up-to-date variants)
uv run pgmbench build

# 2a. overnight run: starts immediately, stops at 07:30, then the server exits
uv run pgmbench serve --start overnight-1 --plan overnight --stop-at 07:30 --exit-when-done

# 2b. or just start the server and control everything from the browser
uv run pgmbench serve
```

The server prints:

```
  progress page : http://127.0.0.1:8765/          <- minimal progress, refreshes every 30 s
  API (Swagger) : http://127.0.0.1:8765/docs      <- pre-filled requests: "Try it out" -> edit -> "Execute"
  status JSON   : http://127.0.0.1:8765/status
```

| action | request |
|---|---|
| start new campaign | `POST /start {"campaign": "overnight-1", "plan": "overnight"}` (stops at the plan's `stop_at = "07:30"`; override with `"stop_at"`, `"never"` disables) |
| run only up to pass N | `POST /start {"campaign": "...", "until_pass": 1}` or `--until-pass 1`: ends after base pass N without changing the frozen plan (resume later to continue; `until_pass` = the plan's `passes` stops before the adaptive phase). Advances several campaigns breadth-first, e.g. pass 1 for every compiler before pass 2 (`results/run-full-all.sh` does this) |
| combined overview | `uv run pgmbench overview --name full ctl-msvc-1 ctl-gcc-1 ctl-clang-1 ctl-clangcl-1`: progress and the at-a-glance changes of several campaigns side by side, linking to their reports (`results/_overview/full.html`, served at `/overview/full`). Via the API: `POST /overview/full/refresh` (reuses the stored campaign list; a new overview takes `?campaigns=a&campaigns=b`), `GET /overview?html=false` lists them. Every later `pgmbench report <campaign>` refreshes the overviews that include it, and viewing an overview through the server starts a background refresh once its campaigns have newer data (at most every 5 min; reload to see it) |
| view from another device | put `host = "0.0.0.0"` in `results/server.toml` (local, not in git; or `--host 0.0.0.0`, env `PGMBENCH_HOST`): the server is then reachable on the network, e.g. `http://192.168.x.y:8765/`. Other devices are **read-only** (every non-GET request from a non-loopback address gets 403), except two one-click refreshes (buttons on the overview and progress pages): an existing overview (`POST /overview/{name}/refresh`, its stored campaign list) and the running campaign's preliminary report (`POST /report/{running}/refresh?preliminary=true`), both limited to one job at a time and once per 5 min. The Firewall must allow inbound TCP 8765 on private networks |
| resume (next evening) | `POST /start {"campaign": "overnight-1", "stop_at": "07:30"}`, or `uv run pgmbench serve --start overnight-1 --stop-at 07:30 --exit-when-done` (no `--plan` needed: the campaign keeps its own plan and frozen case list) |
| stop after current trial | `POST /stop {"mode": "graceful"}` |
| stop now (current trial discarded) | `POST /stop {"mode": "immediate"}` |
| progress | `GET /status`, `GET /` |
| campaigns overview | `GET /campaigns` |
| intermediate report | `POST /report/{campaign}/refresh?metric=wall` (or the *refresh report* button on the progress page), poll `GET /report-job`, open `GET /report/{campaign}` |
| dry-run a plan | `GET /plans/overnight` or `uv run pgmbench plan overnight` |
| exit server | `POST /shutdown` (or Ctrl+C: the current trial is discarded, finished ones are kept) |

`stop_at` accepts `07:30` or `07:30:00` (next occurrence), `+8h`, `+90m`, an ISO datetime, or `never`. At
the stop time the running trial is cancelled and discarded; every completed trial stays valid. Resuming
continues in the same pass where it left off, over the case list frozen when the campaign was created
(editing the plan file later does not change an existing campaign).

### Without a server (no port opened)

Where nothing may listen on a port (policy, firewall, locked-down CI), run the campaign in the foreground instead.
`pgmbench run` takes the same options as `serve --start` (`--plan`, `--stop-at`, `--aa`, `--baseline`,
`--candidate`, `--until-pass`), writes the same database rows and session end reasons, and exits like
`serve --start ... --exit-when-done` (2 if it cannot start, else 0; the end reason is in the `sessions` table):

```powershell
uv run pgmbench run full-gcc-1 --plan full --baseline main-gcc --candidate branch-gcc --until-pass 1
uv run pgmbench status                  # all campaigns (= GET /campaigns); `status <campaign>`: passes, sessions, live state
uv run pgmbench stop full-gcc-1         # graceful (= POST /stop); --immediate discards the current trial
uv run pgmbench report full-gcc-1       # report / overview are CLI commands anyway; the HTML files open locally
uv run pgmbench overview --name full    # refresh an existing overview with its stored campaign list
```

It prints a progress line on every state or pass change and every `--progress-every` seconds (default 60).
Ctrl+C stops after the current trial, a second Ctrl+C stops now (trial discarded), a third exits without
waiting. The workers run in their own process group / session, so Ctrl+C reaches only the controller. Both
`run` and `serve` write `results/<campaign>/status.json` (the `/status` dict, atomically, every 10 s and at the end)
and watch `results/<campaign>/STOP` (what `pgmbench stop` writes; content `graceful` or `immediate`, removed once
handled). `results/STOP` keeps its meaning for chain scripts: do not start the next campaign. Workers talk to the
controller over stdin/stdout pipes, reports are static HTML files: no socket anywhere. `examples/run-chain-offline.sh`
is the breadth-first chain with `run` instead of `serve`. `PGMBENCH_RESULTS=<dir>` puts campaign data elsewhere
(e.g. for a test run).

Integrity checks on resume: a campaign refuses to continue if either wheel changed (sha256 of the wheel,
not just the commit) or if the worker code (`worker/main.py`, `worker/gridgen.py`) changed, since either
would break apples-to-apples. Use a new campaign name in that case. Rebuilding the *same* commit can
produce a different wheel hash and is then refused too (conservative).

Plans (`configs/*.toml`):

* `tiny`: dev sanity check
* `smoke`: all methods/topologies/symmetries on 10- and 100-node grids, two load levels, 3 passes
* `probe`: a few larger cases to calibrate the cost model
* `overnight`: the full scaling study (10 to 100k nodes, init-only to 10k scenarios, cost-capped, about 2 h per
  pass), `passes = 0` = keep re-measuring until stopped
* `full` / `short`: the A/B analysis with internal A/A control (below); `short` = its cheap half
* `sym-1`, `sym-2`, `sym-3`, `asym`: `full` in stages for staged, fail-fast runs (below)

Plan keys: `reps` / `core_reps` (timed reps per variant per trial, without and with PGM's benchmark logger;
odd numbers, see below),
`warmup`, `passes`, `cooldown_s` (pause between trials), `max_rep_seconds`, `rep_timeout_factor`,
`validate_samples`, `cost_budget` (µs per rep), `cost_min` / `sentinels` / `sentinel_max_cost` (cost tiers, see
below), `stop_at`, `control` / `control_env`, `order`, `adaptive` / `max_trials` / `target_ci` /
`adaptive_max_cost` (see below); dimensions under `[dims]`. `extends = "full"` in `[plan]` starts from
`configs/full.toml`: the plan's own `[plan]`, `[dims]` and `[methods]` keys replace the base's, table by table.
A campaign freezes the merged plan, so later edits of the base never change it.

### A/A control

Run the same plan with the **main build in both slots** to check the statistics before trusting an A/B
result:

```powershell
uv run pgmbench serve --start smoke-aa-1 --plan smoke --aa --exit-when-done
```

(or `"aa": true` in `POST /start`, or `aa = true` in the plan). The flag is frozen into the campaign and cannot
change on resume. The second slot runs `envs/main-aa`: the same main wheel installed as separate file copies
(created automatically, verified byte-identical). Two processes loading the *same* DLL file would share its
physical code pages, which an A/B run never does, so a same-venv A/A would understate the A/B noise.
Everything else (ABAB order, pinning, validation) is identical to an A/B run. The report then shows a banner
and an *A/A false discoveries and resolution* table: the share of cases with a significant verdict (BH controls
each one-sided family at 5%, so expect at most about 10%, typically far less) and the median 90% CI half-width,
i.e. the effect size this design can resolve per case with the number of trials collected.

### Internal A/A control, random order and adaptive trials (`configs/full.toml`)

A separate A/A campaign measures the setup's bias at another time than the A/B run. Three plan keys build the
check into the A/B campaign itself:

* `control = true`: every trial measures a third slot, **control**, which runs the baseline build again in its
  own process: on Windows `envs/<baseline>-aa` (separate file copies), in WSL the baseline env itself (or any
  variant named by `control_env`, e.g. the independent build `main-clang-b`). control vs main is an A/A comparison
  under the exact conditions of the A/B comparison. After every pass (and adaptive round) the runner checks it
  for bias: a cross-case mean A/A ratio whose 90% CI lies beyond ±half the margin, or more significant A/A cases
  than the FDR allows. The result is in `GET /status` (`aa_check`) and in the campaign (`meta.aa_checks`). The
  report has a separate *Internal A/A control* section above the A/B results, plus `aa_cases.csv` and
  `aa_summary.csv`. Not combinable with `aa`.
* `order = "random"`: within a trial, each round of reps (warmup, timed, core) runs the slots in a seeded random
  permutation instead of the fixed AB BA AB pattern, so no fixed sequence can favour one slot (branch
  predictors, caches, frequency governors). With three slots a round never starts with the slot that ended the
  previous round: a rep directly after a rep of the same process runs measurably faster (warm caches, about 5%
  on 10-node cases). With two slots every permutation is allowed, since that rule would force strict
  alternation. The details page shows the **order effects** per slot: the mean deviation by position in the
  round and by predecessor slot. `reps` need not be odd here.
* `adaptive = true`: after `passes` full passes (≥ 3), every case gets the number of trials its **cost bucket**
  needs for a 90% CI half-width of `target_ci`, between 3 and `max_trials`. Buckets are decades of the estimated
  cost per rep, merged with cheaper ones until they hold ≥ 8 measured cases. The per-trial SD is pooled over the
  bucket's cases and over A/B and A/A. Extra trials run one per case per round, cheapest first. Error trials count
  too, so a failing case cannot loop. Cases with an iteration or result mismatch get none (they are not tested),
  and neither do cases above `adaptive_max_cost` µs per rep (slow, and usually precise already). Small, cheap grids
  are noisier and fast to repeat, so they get most of the extra trials. On the MSVC overnight data: 10 trials up to
  1 ms per rep, about 4–5 for the slowest cases.

  **Blind rule**: neither the sign or size of an effect nor the comparison (A/B or A/A) enters, and a case's own
  results barely move its allocation. This matters: "repeat until significant" inflates false positives, and so,
  less obviously, does "repeat until *this case's* CI is narrow enough", because it stops more often when the
  case's sample SD happens to be under-estimated (simulated: one-sided 5% tests at 6.5–8%). Pooling the SD over a
  bucket removes that selection. The internal A/A false-discovery rate measures whatever remains.

Labels stay readable: `main` is always the baseline, `branch` the candidate and `control` the baseline again.
The report header lists the slots with their roles, the order mode and the adaptive settings.

```powershell
uv run pgmbench serve --start full-gcc-1 --plan full --baseline main-gcc --candidate branch-gcc --exit-when-done
```

### Copy rotation (`copies = k`; `configs/sym-1r.toml` etc.)

Each separate file copy of a build carries its own persistent timing offset on cheap cases, up to about ±2%
(layout / physical page placement of the shared library): MSVC's `main-aa` control ran ~2.4% slower than `main`
in almost every group of one campaign, clang-cl's main copy ~1% in another. With one env per slot that offset is a
fixed slot bias that neither branch/main nor the A/A-corrected value can tell from an effect. With `copies = k`
(default 1: one env per slot, exactly as before) every slot's trials cycle over k byte-identical file copies of
its build's env, `<variant>-c1` .. `<variant>-c<k>` (the variant's own env is not used, so every slot env is a
separate `--link-mode copy` install, like `-aa`). They are created (or reused while valid) when a campaign is
created or resumed, on Windows and in WSL, and verified byte-identical; their build info is the variant's, so the
campaign's `builds` / `build_key` still describe the variants. One persistent worker runs per copy (2k
processes, idle ones just wait), and each trial uses one copy per slot:

* trial (case, pass p) puts a slot on copy (p + shift) mod k, the shift seeded per case and build; main and the
  control share the baseline's copies with distinct shifts, so they are never on the same copy in a trial. Over k
  consecutive passes every slot visits each copy exactly once, and the shifts differ between cases;
* nothing new is stored: the analysis recomputes the copy of every trial from the frozen plan
  (`Plan.copy_schedule`, which therefore must not change for existing campaigns);
* the report's *File copies* section shows per slot the mean log time offset of each copy relative to the slot
  mean (trial and case effects removed, pooled over cases, ± SE) and the copy-to-copy SD (`copy_offsets.csv`);
* uncertainty: per case, trials on different copies differ by the copy offsets, so the per-case SE already
  includes the copy variation. The mean offset of a slot's k copies remains, common to all cases (variance
  SD² / k per slot): it is added to the SE of the cross-case aggregates (report dimension rows and A/A bias
  check, gate rows: raw and corrected). In the A/A ratio it cancels, as main and control average over the same
  copies. Per-case verdicts do not include it.

`sym-1r`, `sym-2r`, `sym-3r` and `asymr` are the stage plans with `copies = 3`: the 3 base passes then visit
every copy once per case. Cost: 2 x 3 copy envs per pairing (about 50 MB each on Windows, created in seconds
from the uv cache) and 6 worker processes instead of 3.

### Staged, fail-fast runs (`configs/sym-*.toml`, `configs/asym.toml`)

A full overview takes days for all compilers; an issue (a regression, a setup bias) should show after minutes.
The stage plans split `full.toml` into disjoint cost tiers, symmetric first (asym is known to improve a lot,
so the question there is mainly whether sym regresses), each a campaign of its own:

| plan | cases | cost per rep (µs) | settings |
|---|---|---|---|
| `sym-1` | sym | ≤ 2e4, + 2 *sentinels* per (calc, method) up to 3e6 | as `short` (10 reps, 0.05 s cooldown) |
| `sym-2` | sym | 2e4 – 3e5 | 5 reps, 0.25 s cooldown |
| `sym-3` | sym | 3e5 – 3e6 | as `full` |
| `asym` | asym | ≤ 3e6 | as `full` |

`cost_min` drops the cases at or below it, so tiers `(cost_min, cost_budget]` do not overlap. `sentinels = k`
adds k cases per (calc, method, symmetric) from `(cost_budget, sentinel_max_cost]`, a seeded pick from each of k
equal slices of the group's cost range: an early look at how a result extends to large cases (marked
`"sentinel": true` in the stored case spec; case ids are unchanged). `pgmbench plan <plan>` prints the counts.

`results/run-staged.sh` (from PowerShell: `results/run-staged.ps1`) runs, per stage and for all compilers:
pass 1, then passes 2 and 3, then the adaptive phase, each followed by `pgmbench gate` on the stage's four
campaigns. A hint first gets a *confirm* round (below); the chain stops unless the confirm data shows every
hint small. After each step
`results/_overview/staged.html` shows the current stage.

```powershell
uv run pgmbench gate stg-sym-1-msvc-1 stg-sym-1-gcc-1 [--threshold 0.01] [--z 3] [--min-cases 5]
```

The gate takes per case the raw change ln(A/B ratio) and, with an internal control, the A/A change ln(A/A ratio)
(control vs main of the same trials) and the corrected change raw − A/A (without a control corrected = raw), from
one trial per case on. Per (sym/asym, calc) group, with model construction as its own group `init`, and per value
of method, topology, n_nodes, batch and load_scale (≥ `min-cases` cases), it shows the three mean changes ± SE and
their z = mean / SE. A **regression hint** is the raw *or* the corrected change above `threshold` at z ≥ `z`
(exit code 1; the flag says which side: `raw`, `corrected` or `raw+corrected`): on cheap cases each file copy of
a build carries its own offset of up to ~2% (the A/A control copy of one campaign ran ~2.4% slow, of another
~0.9% fast), so requiring both would let a copy's offset mask a real regression (raw +2%, corrected −0.4%). The
false hints this raises are sorted out by the confirm round. An A/A change of that size is an **A/A drift** warning (environment suspect, not failing). The output
also goes to `results/<campaign>/gate.txt`, the hint rows (group, subset, values, case ids) and the union of
their cases to `results/<campaign>/gate.json`. It is a hint to investigate, not a verdict: within one pass the
per-case SE misses run-wide offsets (about 2% between two identical runs), so z is optimistic.

**Confirm round.** `pgmbench confirm-plan <campaign> --out <file-or-folder> [--passes 5]` writes a plan from the
campaign's gate.json: the campaign's frozen plan (same cases, seed and measurement settings), restricted with
`case_ids` to the cases of the hint rows, 5 fixed passes and no adaptive phase, with the rows to re-check
(`confirm_of`, `confirm_rows`). `case_ids` is a plan key of its own (applied last, after cost tiers and
sentinels; default: all cases). `pgmbench gate` on such a confirm campaign re-evaluates exactly those rows on
exactly their cases and reports per row the original, the confirm and the pooled value (the original's and the
confirm's trials concatenated per case, only if both used the same builds, worker code and measurement
settings), with the burden of proof reversed: a row **disappeared with more data** only if the confirm data
shows it small, i.e. the upper 90% bound (`ub90` = mean + 1.645 SE, SE = SD across the row's cases / √n) of its
raw change and, with a control, of its corrected change are both below `--margin` (default 0.02, the report's
equivalence margin); otherwise it **persists**; too few usable cases counts as unresolved. The output shows
both bounds. By default the confirm trials alone decide (independent of the data that raised the hint, so no
selection bias); `--pooled` lets the pooled data decide. Exit code 1 if a row persists or is unresolved.

In the chain, on a gate hint the stage's flagged campaigns each get a confirm campaign
`stg-<stage>-<compiler>-1-confirm-<step>` (same baseline / candidate), run to completion and gated; the chain
stops if a hint persists there (or is unresolved), else it logs "hints disappeared with more data" and continues.

**Accepted rows.** A hint row that was investigated and found harmless (say, a code-layout effect) goes into
`results/gate-ok/accept.toml` (or `pgmbench gate --accept FILE`), one entry per row:

```toml
[[accept]]
campaign = "stg-sym-2r-clangcl-*"            # glob; a confirm campaign matches by its original's name
row = "sym sc topology=heavily meshed"       # "<sym> <group> <subset>", as the gate prints it
max_change = 0.03                            # only while raw and corrected change stay at or below 3% (default)
reason = "code layout: sym sc path instruction-identical, +0.1% with 64-byte alignment"
```

Such a row is still shown ("accepted regression hint", reason listed below the table), but it does not count as
a hint and gets no confirm round, so a known artefact no longer stops every later step; a row that gets worse
than `max_change`, and every other row, still does. To skip a whole step's gate instead:
`touch results/gate-ok/<stage>-<step>`. A bare `extends` name is looked up next to the plan file, then in
`configs/`.

### Other toolchains and commits (variants)

A **variant** is `name -> (git ref, toolchain)`, defined in `configs/variants.toml` (or ad hoc with
`--define name=ref@toolchain`). A campaign compares a **baseline** variant (slot `main`) with a **candidate**
(slot `branch`); the defaults are the builds `main` and `branch` with the host's default toolchain (MSVC on
Windows), so existing campaigns are unchanged.

| toolchain | where | compiler | pinning / priority | `cycles` metric |
|---|---|---|---|---|
| `msvc` | Windows | cl.exe (vcvars64): production | benchmark LP, HIGH | TSC reference cycles |
| `clang-cl` | Windows | VS LLVM clang-cl, MSVC headers/libs/linker | benchmark LP, HIGH | TSC reference cycles |
| `wsl-gcc` | WSL2 (Ubuntu) | Homebrew gcc-16 / g++-16 | `taskset` to the same *virtual* CPU, normal priority | process CPU ns |
| `wsl-clang` | WSL2 (Ubuntu) | Homebrew llvm clang / clang++ | as wsl-gcc | process CPU ns |
| `gcc` | native Linux / macOS host | `gcc` / `g++` from PATH | Linux: benchmark CPU; macOS: not pinned. nice -10 if permitted | process CPU ns |
| `clang` | native Linux / macOS host | `clang` / `clang++` from PATH (macOS: Apple clang, libc++) | as gcc | process CPU ns |

The first four are built from a Windows host, `gcc` / `clang` on a Linux or macOS host itself (see
[Platforms](#platforms)). Per variant, `cc = "..."` / `cxx = "..."` (absolute WSL paths, or names/paths on PATH for
the native toolchains) override the compiler. The build checks CMake's
own *CXX compiler identification* (and, in WSL, the compiler path) in the log, for every toolchain. All envs get
the numpy release pinned as `numpy = "..."` in `variants.toml`.

```powershell
uv run pgmbench variants                                   # configured variants and their build state
uv run pgmbench build main-gcc branch-gcc                  # WSL builds live in ~/pgmbench inside WSL
uv run pgmbench build main-clangcl branch-clangcl --low-impact   # Windows builds at idle priority, off the benchmark core
uv run pgmbench build --define old=1a2b3c4@msvc            # any commit / branch / tag
uv run pgmbench serve --start gcc-1 --plan smoke --baseline main-gcc --candidate branch-gcc --exit-when-done
uv run pgmbench serve --start msvc-vs-old --plan smoke --baseline old --candidate main --exit-when-done
```

(`"baseline"` / `"candidate"` in `POST /start`, or in the plan's `[plan]` table.) The pairing is frozen into the
campaign. Every variant env uses the numpy version of `envs/main`. Remarks:

* WSL workers run as `wsl.exe --exec taskset -c <cpu> ~/pgmbench/envs/<variant>/bin/python ...`. Hyper-V may
  move that virtual CPU between host cores and the VM has its own scheduler, so WSL campaigns are noisier;
  WSL-vs-WSL pairs are still interleaved and paired exactly like Windows pairs. Build WSL variants while no
  campaign runs (`--low-impact` refuses them: the VM cannot be kept off the benchmark core).
* The noise screen does not work in WSL: guest CPU time keeps counting while Hyper-V deschedules the vCPU.
* Cross-platform pairs (e.g. `main` vs `main-gcc`) are allowed, but their verdicts are **biased by placement**
  (Windows: chosen P-core at HIGH priority; WSL: a vCPU on any host core at normal priority) and OS/runtime
  differences; the report says so, and the `cycles` metric is not comparable there.
* `build` refuses to replace a variant env that a running campaign uses (`results/.active.json`).
* Worker-code changes that provably do not change the measurement can be whitelisted in
  `runner.EQUIVALENT_HARNESS` so older campaigns stay resumable (used once: the WSL additions).
* A/A control (`--aa`) is supported for Windows and native Linux/macOS baselines (`<baseline>-aa` env), not for WSL.

### Platforms

The orchestrator runs on Windows (the reference setup, including WSL workers launched via `wsl.exe`), on Linux,
inside WSL on its own (it is then simply Linux: no `wsl.exe`, PowerShell or MSVC), and on macOS. The host is
detected in one place (`paths.HOST`); variants of another host's toolchains are listed by `pgmbench variants` but
refused by `build`. `main` / `branch` use the host's default toolchain: `msvc` on Windows, `gcc` on Linux, `clang`
on macOS; `main-native-gcc` / `main-native-clang` (and `branch-...`) pick one explicitly.

```bash
# Linux / WSL on its own / macOS: needs git, uv and a C++ compiler (scikit-build-core fetches CMake / Ninja and
# pgm-build-deps the C++ libraries, as in the WSL builds)
uv run pgmbench build --repo ../power-grid-model                 # main + branch with the host default
uv run pgmbench build main-native-clang branch-native-clang --repo ../power-grid-model
uv run pgmbench serve --start linux-1 --plan smoke --exit-when-done
```

* **Linux** (also WSL on its own): workers are pinned with `sched_setaffinity` to one logical CPU (not CPU 0, the
  middle of the range; SMT siblings and E-cores are not detected). Raising worker priority (nice -10) needs root or
  `CAP_SYS_NICE`; otherwise a warning is printed and workers run at the inherited nice value (recorded as
  `priority` in the placement). The controller is not niced (workers would inherit it). Inside WSL the
  Hyper-V caveats above apply. A Homebrew compiler with its own libstdc++ needs `runtime_lib = "<lib dir>"` per
  variant (passed as `LD_LIBRARY_PATH` to the build check and the workers).
* **macOS** (Apple clang + libc++, arm64 or x86_64): there is no CPU affinity API, so workers are **not pinned**
  (`bench_cpu` is empty, the session's host info says `cpu_pinning: false`, and a warning is printed); priority as
  on Linux. On Apple silicon the scheduler may move a worker between performance and efficiency cores, so expect
  more noise; the paired, interleaved design still keeps it noise rather than bias. `gcc` / `g++` on macOS are
  Apple clang: a GCC variant needs e.g. `cc = "gcc-15", cxx = "g++-15"` (Homebrew), otherwise the build stops
  because CMake reports `AppleClang`.
* The `cycles` metric is process CPU time in ns on Linux and macOS (TSC reference cycles only on Windows); the noise
  screen works natively (CPU time stops while the process is descheduled), unlike in WSL launched from Windows.
* Untested so far: macOS (to be benchmarked on a real device), and the `clang` toolchain on Linux.

## What is measured

Search space per case: `calc` (pf / se / sc) x `method` (pf: newton_raphson, iterative_current, linear,
linear_current; se: iterative_linear, newton_raphson; sc: iec60909) x `symmetric` (sym / asym; for short
circuit: three-phase vs single-phase-to-ground fault) x `topology` x `n_nodes` x `batch` x `threading` x
`load_scale`.

* **topology**: `radial` (feeders of 20 nodes off one stiff source), `light` (radial plus ~3% extra lines that
  close small local loops within a feeder: node s to s+3), `heavy` (square lattice: transmission-like, many
  cycles, significant LU fill-in). Reports call them **radial**, **lightly meshed** and **heavily meshed** (in that
  order; radial is the reference level of the effects model); plans and case ids keep the short names.
* **load_scale**: multiplies all loads (1 = lightly loaded; 20 gives u_min of about 0.86-0.98 p.u. depending on
  the topology), so iterative methods need more iterations. Init-only cases use load_scale 1 only, and pf
  init-only cases only `symmetric = true` (pf inputs do not depend on it, so the asym case would be a duplicate).
* **batch**: `init` (model construction only), `single` (no update dataset), or `k` scenarios (batch update of
  all loads for PF, all power sensors for SE, fault location and impedance for SC).
* Every non-source node has a `sym_load`, and every 10th node also an `asym_load`, so the changed `asym_*`
  input interfaces are always exercised. SE uses voltage sensors with angle plus power sensors on all loads and
  on the source.
* Output is restricted to `node` (configurable) to bound memory for big batches.

A case is dropped at plan time if its estimated time per rep exceeds `cost_budget` (µs; a rough model in
`plan.py`, calibrated on the probe runs: a planning heuristic, not a measurement). At run time, a case whose
median rep is slower than `max_rep_seconds` is still measured, but every case that dominates it (same
everything, with n_nodes, batch and load_scale at least as large) is skipped. A case that times out is
pruned together with its dominating cases; a case whose worker crashes twice (counted over all sessions) is
pruned on its own (a crash says nothing about larger cases). After a crash or timeout both workers are
restarted and the run continues. The remaining cases span the (n_nodes x batch) plane per (calc, method, symmetry, topology), which
is what a scaling fit `t ~ a + b*n + c*n*s (+ mesh terms)` needs, without the full factorial.

### One trial (= one case in one pass)

1. Both workers (one process per variant, in their own venv with their own wheel) generate the case data
   deterministically from the seed. The orchestrator checks that both input fingerprints are identical.
2. **Validation** (first time a case is seen, untimed): the max iteration count of the batch, and the
   iteration count and mean u_pu of every scenario when the batch has at most `validate_samples` (32)
   scenarios, otherwise of a seeded sample of that size (always including scenario 0), each run on its own;
   plus a small numeric summary of the results.
3. Warmup: `warmup` reps per variant (discarded).
4. `reps` (odd, ≥ 3) timed repetitions per variant, **interleaved in alternating pairs** (AB BA AB ...). The
   first variant alternates between the passes of a case (start seeded by the case), so a first-mover effect
   cancels over pairs of trials; odd `reps` give both variants equally many reps that directly follow a rep of
   the same variant (a warm-cache effect of about 1% was measured in A/A). Each rep
   times `PowerGridModel(input)` (init) and `calculate_*` (calc) separately: wall time (`perf_counter`) and
   process CPU time in TSC reference cycles (`QueryProcessCycleTime`: stops while the process is descheduled,
   but counts at the constant TSC rate, not the actual core clock), plus the average utilisation of the other
   cores during the rep.
5. `core_reps` (odd) more alternating reps with PGM's benchmark logger registered, recording PGM's own C++ timings:
   model construction (event 1000) and calculation (1200 for a batch; 2000 + 3000 + 4000 for a single
   calculation). This is the `core` metric; it excludes the Python wrapper and dataset conversion.
6. The trial and all its measurements are committed in one transaction. Cancelled trials leave nothing behind.
   The input fingerprint is checked between the variants and against earlier trials of the same case.

### Noise control (instead of waiting for a quiet machine)

* Both workers are pinned to the **same performance core** (not core 0; E-cores are detected via
  `GetSystemCpuSetInformation`) at HIGH priority. The venv `python.exe` is a launcher with a child interpreter,
  so placement is applied to both and verified on the interpreter pid the worker reports. The controller/REST
  server runs on the other cores at below-normal priority and serves status from memory.
* Limitation: the SMT sibling of the benchmark core cannot be reserved; other processes may run there and
  share the core's execution resources. The paired design turns this into noise, not bias.
* Workers run with `python -I` and a sanitised environment; each worker proves that it imports
  `power_grid_model` from its own venv.
* Paired, interleaved design: background bursts and thermal/frequency drift hit both variants alike, so
  per-trial ratios `branch/main` are far more stable than absolute times.
* Breadth-first passes spread the trials of a case over the whole night, so one noisy period hits at most
  one trial per case. The scheduled fraction (see the analysis) flags contaminated reps; `sys_cpu_pct` is
  recorded for manual inspection but not used by the analysis.
* `threading = -1` (sequential) by default, so a single core is enough and timings are not affected by
  scheduling of the batch thread pool.

### Apples-to-apples: iteration counts

Results are not bitwise identical between builds (Eigen may or may not vectorise; the branch uses a custom
implementation), so for edge cases iterative methods may stop after a different number of iterations. The
`v_comparable` view classifies every case:

* `comparable`: same batch max iteration count and same iteration count for every checked scenario
  (non-iterative methods are always comparable),
* `iter_mismatch`: analyse separately (or aggregate only over many scenarios),
* `iter_unknown`: an iterative method without an iteration count in one build (never silently comparable),
* `error`: a calculation error in at least one variant.

The analysis adds `result_mismatch`: equal iterations, but the mean u_pu of a checked scenario differs by more
than 1e-6 (relative) between the builds, or is missing / not finite in one of them. For batches larger than
`validate_samples` the scenario check is a sample: the `iter_check` column says `all` or `sampled`.

## Data layout

`results/<campaign>/results.sqlite` (WAL mode, safe to read while running):

* `meta`: plan snapshot, frozen case list, build info (commit SHAs, wheel hashes, MSVC version), worker code
  fingerprint, schema version, created_at
* `cases`: one row per case with all dimensions and estimated cost
* `trials`: (case, pass) with status, session, first variant, input fingerprint
* `measurements`: one row per (trial, variant, rep): `init_wall`, `calc_wall`, `*_cycles`, `sys_cpu_pct`, `seq`
  (the `*_cpu` columns are kept for schema compatibility but are no longer filled)
* `core_measurements`: the logger reps: `init_core`, `calc_core` plus their wall time and cycles
* `validation`: iteration counts, per-phase timings (PGM benchmark logger event codes), result summary
* `pruned`, `sessions` (one per start/resume, with host info, stop reason and benchmark core)
* views `v_measurements`, `v_core_measurements` (completed trials joined with case dimensions) and
  `v_comparable`

Example:

```sql
SELECT case_id, variant, COUNT(*), AVG(calc_wall) FROM v_measurements GROUP BY 1, 2;
```

## Layout of this repository

```
src/pgmbench/
  build.py        git archive -> uv build --wheel (vcvars64) -> envs/<variant>/ venv + build_info.json
  plan.py         TOML plan -> cases, cost model, pass order, dominance pruning
  runner.py       orchestrator thread: workers, trials, validation, stop/resume
  store.py        SQLite schema
  server.py       FastAPI REST control + progress page
  headless.py     `pgmbench run / status / stop`: port-free control (status.json, STOP file, Ctrl+C)
  sysinfo.py      P-core detection, pinning/priority, stop-time parsing
  worker/main.py  runs inside a variant venv (numpy + power_grid_model only)
  worker/gridgen.py  deterministic grid / update generator
  analysis/       report: load.py (read-only DB access), stats.py, scaling.py, report.py (plotly HTML)
                  gate.py (`pgmbench gate`: fail-fast check between stages)
configs/          plans
```

## Analysis report

```powershell
# one-off
uv run pgmbench report overnight-1
# alongside a running benchmark: regenerate every 30 minutes (low priority, off the benchmark core, read-only)
uv run pgmbench report overnight-1 --watch 30
```

Or on demand from the running server: `POST /report/{campaign}/refresh?metric=wall|cycles|core` (also the
*refresh report* button on the progress page). It runs the same CLI as a separate process at below-normal
priority, off the benchmark core, reading the database read-only; never inside the server process, where it
would compete with the runner thread. One job at a time (409), at most once per 5 minutes per campaign and
metric (429). `GET /report-job` shows the job state, `results/<campaign>/report-job-<metric>.log` its output;
`GET /report/{campaign}` returns the report with an `X-Report-Generated` header. Impact on a running benchmark:
a few seconds to a minute of work on other cores; the shared L3 cache / memory bandwidth add a little noise to
the reps running at that moment, equally for both variants (paired design), so noise, not bias.

Writes `results/<campaign>/report.html` (also served at `http://127.0.0.1:8765/report/<campaign>` and linked
from the progress page) and CSVs in `results/<campaign>/analysis/` (`cases`, `dimensions`, `effects`,
`scaling_trend`, `scaling_fit`, `trials`). Options: `--metric wall|cycles|core` (default wall; the others
are written to `report-<metric>.html` / `analysis-<metric>/` and served at
`/report/<campaign>?metric=<metric>`), `--margin 0.01` (equivalence margin δ), `--keep-noisy`. A/A campaigns also get `aa_summary.csv`.

Before 3 passes are done, `uv run pgmbench report <campaign> --preliminary` (or `?preliminary=true` on the
report endpoints) writes `report[-<metric>]-prelim.html`: every comparable case with at least 1 trial enters the
aggregates, per-dimension tests (cases as units), effects model, scaling trend and plots, marked PRELIMINARY.
Per-case verdicts still need 3 trials. Pass 1 runs cheapest first, so large grids are underrepresented until it
completes.

The report opens with a **significance summary** (in intermediate and final reports alike):

* readiness: how many cases are tested (comparable, ≥ 3 trials) and how many trials the measured cases have;
  before pass 3 it says that no hypothesis can be tested yet
* headline table per symmetry x calculation type (and model construction): change in % with 90% CI, the
  BH q-values for H_reg / H_imp / H_equiv (bold = significant), the verdict, and the per-case verdict counts
* significant findings: counts per verdict and every (possible) regression

Further down: the decision rule as a table, the same significance table for every dimension row, and a per-case
significance table (regressions first). CSV: `significance_cases.csv` (p- and q-values per case) and
`significance_dimensions.csv`.

Statistics (`analysis/stats.py`):

* unit = trial: paired log-ratio ln(median branch / median main) of the interleaved reps of one trial.
* per case with at least 3 trials: geometric-mean ratio with 90% t-CI, and one-sided t-tests for
  H_reg (branch slower), H_imp (branch faster) and H_equiv (|change| < δ, TOST). The p-values are
  Benjamini-Hochberg adjusted (FDR 5%) across all cases of the same comparability class.
  * **equivalent**: TOST q < 0.05 and the 90% CI inside ±δ; this is checked first, so a precise but tiny
    significant difference counts as equivalent, not as a possible regression
  * **regression** / **improvement**: q < 0.05 and the 90% CI entirely beyond ±δ
  * **possible regression / improvement**: q < 0.05, but the CI reaches inside ±δ
  * **equivalent**: otherwise, if TOST q < 0.05
  * **inconclusive**: otherwise
  * **insufficient trials**: fewer than 3 trials; excluded from aggregates, models and plots
* only *comparable* cases (identical iteration counts and results) are compared; mismatches get their own
  section.
* per dimension (sym/asym x calc, method, topology, n_nodes, batch, load_scale; init separate from
  calculation): the same H_reg / H_imp / H_equiv tests and verdict with cases as units (BH across the rows),
  geometric mean over cases with a CI across cases, plus per-case verdict counts. An OLS effects model
  with HC1-robust errors per symmetry shows which dimension drives a difference while holding the others fixed.
* scaling: per configuration, a cluster-robust regression of trial log-ratios on log10(n) and log10(scenarios)
  (does the difference grow with size?), plus an indicative NNLS cost model
  (`t = a + b·n + c·n·s`, with `n^1.5` terms for heavy meshes) without uncertainty.
* noise: for trials whose median rep (both variants pooled) takes at least 20 ms, the scheduled fraction = cycles / (wall x TSC rate) estimates how much of
  the rep the process actually ran; reps below 0.9 are dropped (`--keep-noisy` keeps them). Shorter reps are
  not screened: the per-trial median and the paired design have to absorb their noise. This screen does not
  catch contention from the SMT sibling or frequency changes.

Visualisations:

* pass progress, and a coverage map of the whole search space (trials per case; skipped, slow, mismatch
  and error marks)
* verdict counts
* box plots with every case as a hoverable point, per method / topology / n_nodes / batch / load_scale,
  split by sym and asym
* ratio vs problem size (n x scenarios)
* forest plots (every case with its 90% CI)
* scaling: trend table and the fitted cost model per configuration (dropdown), with measured vs
  extrapolated predictions labelled
* noise diagnostics over time
