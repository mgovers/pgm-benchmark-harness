# pgmbench: A/B runtime benchmark of power-grid-model branches

Compares the runtime of the branch checked out in `../mgovers-power-grid-model` against its `main`,
using production-like builds (scikit-build-core from `pyproject.toml`, CMake Release, MSVC, Ninja).

Context: the branch replaces the fixed-size Eigen arrays behind `three_phase_tensor.hpp` (asymmetric
calculations) by a custom implementation; the sparse LU solver still uses Eigen. Symmetric calculations
should be unaffected (apart from the `asym_load` / `asym_gen` / `asym_*_sensor` input interfaces).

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
| resume (next evening) | `POST /start {"campaign": "overnight-1", "stop_at": "07:30"}` |
| stop after current trial | `POST /stop {"mode": "graceful"}` |
| stop now (current trial discarded) | `POST /stop {"mode": "immediate"}` |
| progress | `GET /status`, `GET /` |
| campaigns overview | `GET /campaigns` |
| dry-run a plan | `GET /plans/overnight` or `uv run pgmbench plan overnight` |
| exit server | `POST /shutdown` (or Ctrl+C: the current trial is discarded, finished ones are kept) |

`stop_at` accepts `07:30` (next occurrence), `+8h`, `+90m` or an ISO datetime. At the stop time the
running trial is cancelled and discarded; every completed trial stays valid. Resuming continues in the
same pass where it left off. A campaign refuses to resume if the wheels were rebuilt from different
commits, because that would no longer be apples-to-apples. Use a new campaign name in that case.

Plans (`configs/*.toml`):

* `tiny`: dev sanity check (52 cases, ~5 s)
* `smoke`: all methods/topologies/symmetries on 10- and 100-node grids (288 cases, a few minutes)
* `overnight`: the full scaling study (10 to 100k nodes, init-only to 10k scenarios, cost-capped),
  `passes = 0` = keep re-measuring until stopped

## What is measured

Search space per case: `calc` (pf / se / sc) x `method` (pf: newton_raphson, iterative_current, linear,
linear_current; se: iterative_linear, newton_raphson; sc: iec60909) x `symmetric` (sym / asym; for short
circuit: three-phase vs single-phase-to-ground fault) x `topology` x `n_nodes` x `batch` x `threading`.

* **topology**: `radial` (feeders of 20 nodes off one stiff source), `light` (radial plus ~3% short tie lines
  between neighbouring feeders: many small cycles), `heavy` (square lattice: transmission-like, large cycles,
  significant LU fill-in).
* **batch**: `init` (model construction only), `single` (no update dataset), or `k` scenarios (batch update of
  all loads for PF, all power sensors for SE, fault location and impedance for SC).
* Every grid has `sym_load` on all nodes plus `asym_load` on every 10th node, so the changed `asym_*` input
  interfaces are always exercised.
* Output is restricted to `node` (configurable) to bound memory for big batches.

A case is dropped at plan time if its estimated cost exceeds `cost_budget`. One cost unit is about 1 µs
(see `plan.py:est_cost`). At run time, a case slower than `max_rep_seconds` per repetition is still
measured, but every case that dominates it (same everything, with n_nodes and batch at least as large) is
skipped. The remaining cases span the (n_nodes x batch) plane per (calc, method, symmetry, topology), which
is what a scaling fit `t ~ a + b*n + c*n*s (+ mesh terms)` needs, without the full factorial.

### One trial (= one case in one pass)

1. Both workers (one process per variant, in their own venv with their own wheel) generate the case data
   deterministically from the seed. The orchestrator checks that both input fingerprints are identical.
2. **Validation** (first time a case is seen, untimed): a run with PGM's benchmark logger records the
   max iteration count of the batch, the iteration count of up to 8 sampled scenarios (each run on its own),
   PGM's per-phase core timings and a small numeric summary of the results.
3. Warmup: 1 rep per variant (discarded).
4. `reps` (≥ 3) timed repetitions per variant, **interleaved ABBA** with a seeded random first variant. Each rep
   times `PowerGridModel(input)` (init) and `calculate_*` (calc) separately: wall time (`perf_counter`), process
   CPU time and exact process **CPU cycles** (`QueryProcessCycleTime`, which doesn't advance while the
   process is descheduled), plus system-wide CPU utilisation during the rep.
5. The trial and all its measurements are committed in one transaction. Cancelled trials leave nothing behind.

### Noise control (instead of waiting for a quiet machine)

* Both workers are pinned to the **same performance core** (not core 0; E-cores are detected via
  `GetSystemCpuSetInformation`) at HIGH priority. The controller/REST server runs on the other cores at
  below-normal priority and serves status from memory.
* Paired, interleaved design: background bursts and thermal/frequency drift hit both variants alike, so
  per-trial ratios `branch/main` are far more stable than absolute times.
* Breadth-first passes spread the repetitions of a case over the whole night: robust estimators
  (median of per-trial ratios, trimmed means) filter out the noisy periods. `sys_cpu_pct`, wall vs cycles
  and `calc_cycles` make it possible to discard or down-weight contaminated reps.
* `threading = -1` (sequential) by default, so a single core is enough and timings are not affected by
  scheduling of the batch thread pool.

### Apples-to-apples: iteration counts

Results are not bitwise identical between builds (Eigen may or may not vectorise; the branch uses a custom
implementation), so for edge cases iterative methods may stop after a different number of iterations. The
`v_comparable` view classifies every case:

* `comparable`: same batch max iteration count and same iteration count for every sampled scenario
  (non-iterative methods are always comparable),
* `iter_mismatch`: analyse separately (or aggregate only over many scenarios),
* `error`: a calculation error in at least one variant.

## Data layout

`results/<campaign>/results.sqlite` (WAL mode, safe to read while running):

* `meta`: plan snapshot, build info (commit SHAs, wheel hashes, MSVC version), created_at
* `cases`: one row per case with all dimensions and estimated cost
* `trials`: (case, pass) with status, session, first variant, input fingerprint
* `measurements`: one row per (trial, variant, rep): `init_wall`, `calc_wall`, `*_cpu`, `*_cycles`, `sys_cpu_pct`, `seq`
* `validation`: iteration counts, per-phase timings (PGM benchmark logger event codes), result summary
* `pruned`, `sessions` (one per start/resume, with host info, stop reason and benchmark core)
* views `v_measurements` (completed trials joined with case dimensions) and `v_comparable`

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
  sysinfo.py      P-core detection, pinning/priority, stop-time parsing
  worker/main.py  runs inside a variant venv (numpy + power_grid_model only)
  worker/gridgen.py  deterministic grid / update generator
  analysis/       report: load.py (read-only DB access), stats.py, scaling.py, report.py (plotly HTML)
configs/          plans
```

## Analysis report

```powershell
# one-off
uv run pgmbench report overnight-1
# alongside a running benchmark: regenerate every 30 minutes (low priority, off the benchmark core, read-only)
uv run pgmbench report overnight-1 --watch 30
```

Writes `results/<campaign>/report.html` (also served at `http://127.0.0.1:8765/report/<campaign>` and linked
from the progress page) and CSVs in `results/<campaign>/analysis/` (`cases`, `dimensions`, `effects`,
`scaling`, `trials`). Options: `--metric cycles` (exact CPU cycles instead of wall time, written to
`report-cycles.html` / `analysis-cycles/`), `--margin 0.01` (equivalence margin), `--keep-noisy`.

Statistics (`analysis/stats.py`):

* unit = trial: paired log-ratio ln(median branch / median main) of the interleaved reps. Cases with fewer
  than 3 trials fall back to rep-level pairs and are flagged `low_n` (optimistic CIs).
* per case: geometric-mean ratio with 90% t-CI, used as one-sided tests at α = 0.05:
  * **regression**: CI > 1+δ
  * **improvement**: CI < 1−δ
  * **equivalent**: CI within ±δ (TOST)
  * **possible regression / improvement**: significant, but the CI crosses the margin
  * **inconclusive**: otherwise

  One-sided p-values are BH-adjusted across cases.
* only *comparable* cases (identical iteration counts) are compared; iteration mismatches get their own
  section, including a pooled estimate.
* per dimension (sym/asym x calc, method, topology, n_nodes, batch): geometric mean over cases with a CI
  across cases, plus verdict counts. A weighted least-squares effects model per symmetry shows which
  dimension drives a difference while holding the others fixed.
* noise: reps whose effective clock (cycles / wall time) is below 0.85 x the case median are dropped.

Visualisations:

* pass progress, and a coverage map of the whole search space (trials per case; skipped, slow, mismatch
  and error marks)
* verdict counts
* box plots with every case as a hoverable point, per method / topology / n_nodes / batch, split by
  sym and asym
* ratio vs problem size (n x scenarios)
* forest plots (every case with its 90% CI)
* scaling model per configuration (`t = a + b·n + c·n·s`, plus `n^1.5` terms for heavy meshes): per-term
  ratios, including the hot-loop term `c`, and predicted ratios outside the measured region
  (labelled as extrapolated)
* noise diagnostics over time
