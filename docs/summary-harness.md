<!-- SPDX-FileCopyrightText: Martijn Govers <martygovers@hotmail.com>

SPDX-License-Identifier: MPL-2.0 -->

# pgmbench: changes, design choices, gaps

Status: draft, 2026-12-13. `main` at `09de608` (pushed to `github.com/mgovers/pgm-benchmark-harness`). Built
2026-12-08 … 12-13 (52 commits) to decide whether PGM's custom three-phase tensor branch is faster than `main` on
every leading compiler, and to explain any regression. Details: `README.md`, `docs/scaling-ansatz.md`.

## What it does

A paired A/B runtime benchmark of two PGM builds (each its own wheel and venv), driven by a local server with a
progress page and REST API, writing one SQLite file per campaign, plus an HTML analysis report.

- **Search space** (`configs/full.toml`): pf / se / sc × methods × sym / asym × radial / lightly / heavily meshed ×
  10 … 100 000 nodes × init / single / 1 … 10 000 scenarios × load scale 1 / 20; 1794 cases after the cost budget
  and dominance pruning. Generated grids are deterministic from a seed; both builds get byte-identical input.
- **Variants** (`configs/variants.toml`): any commit × toolchain: MSVC, clang-cl (Windows), GCC 16 and clang 23 via
  Homebrew in WSL; Linux / macOS hosts too.
- **Metrics**: wall time and process cycles of `PowerGridModel(input)` and `calculate_*`, plus PGM's own C++
  benchmark logger (`core`: construction, prepare, math, output).

## Design choices

| Choice | Why |
|---|---|
| Both workers pinned to the same performance core, HIGH priority, sanitised env, `python -I` | Removes most scheduling and frequency noise without needing a quiet machine. |
| Paired, interleaved reps; per-trial ratio branch/main | Background bursts and drift hit both builds alike; ratios are far more stable than absolute times. |
| **Internal A/A control slot** (main built twice, own process) in every trial | Measures bias and false-positive rate under exactly the A/B conditions; the report puts A/A next to every A/B number. |
| Random rep order per round (never the same slot twice in a row) | No fixed ABBA pattern that a periodic effect or a warm cache could line up with (~1% warm-cache effect measured). |
| Breadth-first passes (all cases, then again), then **blind adaptive trials** | One noisy period hits at most one trial per case. Extra trials go to cases whose CI (A/B *or* A/A) is wider than 2%, cheapest first, up to 10; the rule never looks at the direction of the effect. |
| Validation per case: iteration counts and mean u_pu per scenario | Builds are not bit-identical; a case with different iteration counts is not compared as if it were (`comparable`, `iter_mismatch`, `result_mismatch`). |
| Statistics: per-case geometric-mean ratio, 90% CI, H_reg / H_imp / H_equiv (TOST) with Benjamini-Hochberg FDR 5% | Explicit "equivalent" vs "inconclusive" instead of "no significant difference"; FDR control over ~1800 cases. |
| Aggregates per dimension with cases as units, OLS effects model, scaling fits from an analytical ansatz | Shows *where* a change comes from (sym / asym, calc, topology, size) and whether it scales with work. |
| Summary changes as "−8.1% (±4.2)" (SD across cases) | The spread across cases matters as much as the mean. |
| Campaigns resumable; stop only via `pgmbench stop` / STOP file; chain script breadth-first over compilers | Overnight runs survive reboots and can be stopped without losing data or starting the next campaign. |
| Read-only network access; report refresh in a low-priority subprocess off the benchmark core | Watch progress from another device without disturbing the measurement. |
| **A/A control as a byte-identical file copy** of the baseline env (`control_env = "copy"`), also in WSL | A control that shares the baseline's `.so` / `.pyd` measures nothing about file placement; in WSL the shared library cost the *candidate* ~1.5% on cheap sym cases (swap test: real = (N−S)/2, artefact = (N+S)/2). |
| **Staged, fail-fast plans** (`extends`, `cost_min`, `sentinels`): `sym-1` (≤2e4 µs/rep, 0.1 h/pass) → `sym-2r` → `sym-3r` → `asymr`; per stage pass 1, passes 2–3, adaptive | Asym is known to improve; sym is where a regression could hide. Find it in minutes, not after an overnight run. |
| **Gate** (`pgmbench gate`) after every step: a hint if the raw *or* the A/A-corrected change is > 1% at z ≥ 3 | Per-file-copy offsets reach ±2% on cheap cases, so neither raw nor corrected alone is trustworthy; flagging on either side errs towards investigating. |
| **Confirm round** (`pgmbench confirm-plan`, 5 passes on the hinted cases only), reversed burden of proof: a hint clears only if the 90% upper bound of the change is < 2% (raw and corrected) | The adaptive phase spends trials on wide CIs, not on sign, but a hint must still *prove* it is small rather than merely fail to be significant. |
| **Copy rotation** (`copies = k`): each slot cycles over k byte-identical env copies; main and control never on the same copy; schedule derived from the frozen plan | Turns the per-file-copy offset into measured variance (σ_c²/k added to the SE) instead of a fixed bias. No schema change; old campaigns resume unchanged. |
| **Copy-offset SE per cost tier** (<1 ms, <10 ms, <100 ms, ≥100 ms of main), overall σ_c for tiers with < 5 cases | The common offset grows with cost (memory-heavy cases: 2–3.5% vs 0.1–0.2% overall); one σ_c over all cases made heavy rows look significant. |
| **Aligned build variants** (`-al`: `-falign-functions=64` on GCC / clang, `/clang:-falign-functions=64` on clang-cl; `cxxflags` per variant) | Removes the function-offset-mod-64 lottery to tell layout from code changes in confirm rounds. MSVC has no such switch under LTCG (`[[msvc::align_function]]` is ignored there). Headline numbers stay on normal builds. |
| Reproducibility: harness commit and worker fingerprint per campaign; inferred (`≈sha`) for campaigns from before it was recorded | Any number in a report can be traced to the exact harness code. |
| Detail graphs: axis from point estimates and 2–98% CI quantiles; cut bars counted, full CI in hover | One very noisy case used to stretch the axis to ±500% (`ed71698`). |

## Findings it produced (PGM)

- Clang slower than main on asym → `std::complex` Annex G multiply blocks inlining (fixed in PGM).
- GCC SLP vectorisation of the Schur update blocked by temporaries (fixed).
- GCC sym short circuit +3.9% → store-to-load forwarding stalls in the SC output (fixed). See
  `docs/summary-pgm-3ph-tensor.md`.
- MSVC sym sc +1.3% in generation 2 → `transform()` built via a lambda stopped MSVC inlining `cabs` and
  `get_sc_output` (fixed, `abdcfcf56`).
- Several hints of 1.5–3% turned out to be **code layout**: instruction-identical hot functions, effect appears or
  disappears when unchanged code moves by 32 bytes or is aligned to 64 bytes (MSVC asym se n1000, MSVC sym pf
  n100000, clang-cl sym sc). See `docs/summary-pgm-3ph-tensor.md`.
- clang sym pf +2–5% at batch ≥ 10 in one campaign but not in another with identical wheels: environmental
  (in-process check: calc +0.2% (SD 1.1)).
- **Why layout hints only show up now**: they were there in generations 1–2 (e.g. MSVC sym pf n100000 +0.5…+0.9%
  every generation, clang-cl sym sc +1.2% in gen 2) but the per-case report needs ~2% per case; the gate (13 Dec)
  tests means over many cases (SE 0.1–0.5%) against 1%, 5–10× more sensitive to a shift common to many cases.
- MSVC sym pf n10000 b100 +2…+9% in confirm rounds: **page faults**. Calculation time follows the page-fault count
  (r ≈ 0.85, ~0.9 µs per fault, 53k–95k per calculation, same for main and branch); per-copy offsets of 2–3.5% are
  per worker process (memory state), not per file copy, and differ between campaigns.
- Consistent small sym "+" changes on GCC turned out to be mostly A/A offset: net of A/A they are ≤ +0.8% except
  sym sc. The remaining GCC sym se +0.8% was a temporary in the Eigen block assignment (fixed).

## Microbenchmarks and profiling (outside the harness)

The harness finds *where*; the *why* came from separate tools, not yet part of the repo:

- kernel microbenchmarks of the asym LU / division / element-wise ops (`kern.cpp`, `div_variants.cpp`,
  `opbench.cpp`, `scbench.cpp`), built against the PGM headers of each commit;
- callgrind and `objdump` on unstripped `-g` Release wheels in WSL (no `perf`: no passwordless sudo);
- PGM's benchmark logger per phase, interleaved runs.

## Remaining gaps

- **Layout effects below ~2%** are not caught by copy rotation: file copies share the in-DLL layout, and a new build
  of a changed branch re-rolls it. Hints of that size need an in-process check with layout perturbation (NOP
  padding, or a diagnostic build with 64-byte function/block alignment on GCC / clang); not automated.
- **Generation-3 full run** (`a4aaa165e`) was stopped after clang pass 1 in favour of the staged plans; the staged
  chain is the current source of evidence. The chain does not build variants: run `pgmbench build` for a new commit
  first.
- **Gate acceptance** is a manual file (`results/gate-ok/<stage>-<step>`) with the reasoning; a hint accepted in one
  step reappears in the next step of the same stage.
- **Stale-build guard**: `serve --start` silently uses whatever is built for a `HEAD` variant. It should warn when
  the built sha differs from the current `HEAD`.
- **Profiling tools** (microbenchmarks, callgrind scripts, the in-process A/B driver with copy groups,
  normalised disassembly diff) live in scratch folders; worth a `tools/` folder.
- **Python tests on Windows** need a compiler environment for the PGM wheel; ran in WSL instead.
- **WSL**: timings share the Hyper-V scheduler with Windows; the SMT sibling of the benchmark core cannot be
  reserved (noise, not bias, by the paired design).
- **macOS / ARM** never run (supported in the variants, untested).
- **Threading** fixed to sequential (`threading = -1`); the batch thread pool is not benchmarked.
- **Output** restricted to `node`; other components' output paths (where the SC regression lived) are only
  covered through node output.
