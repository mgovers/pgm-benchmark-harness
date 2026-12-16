<!-- SPDX-FileCopyrightText: Martijn Govers <martygovers@hotmail.com>

SPDX-License-Identifier: MPL-2.0 -->

# PGM `pgm/feature/custom-3ph-tensor`: changes, design choices, results

Status: draft, 2026-12-13. Branch at `a4aaa165e` (pushed to `github.com/mgovers/power-grid-model`), compared with
`main` at `74c21acd2`. Full benchmarks: generation 1 (`8375a71f9`) and generation 2 (`76850994b`, with the
store-forwarding, latent and Eigen-assign fixes). `a4aaa165e` (generation 3, MSVC sym sc fix) is being measured with
the staged sym-first plans; sym cases up to 2e4 µs/rep are done and pass.

## What the branch does

The asymmetric (three-phase) values and tensors (`RealValue<asym>`, `ComplexTensor<asym>`, the 4x4 neutral tensor)
no longer use Eigen. They are small owning types on `std::array` (`fixed_array.hpp`, `three_phase_tensor.hpp`):

- column-major storage; diagonal tensors store only their diagonal;
- coefficient-wise arithmetic, `dot` for matrix products, writable strided views for solver blocks
  (`block_matrix.hpp`);
- `constexpr` where the standard library allows it;
- Eigen is still used for the larger blocks and the dense LU factorisation; `eigen_adapters.hpp` maps the custom
  storage into Eigen at that boundary only (`three_phase_tensor.hpp` itself does not include Eigen).

Diff vs main: 10 files, +1002 / −225 (mostly `fixed_array.hpp`, new, 457 lines, and tests).

## Commits and design choices

| Commit | Change | Why |
|---|---|---|
| `682a3e236` | Migrate to custom 3-phase tensors | Main change; documented in `docs/advanced_documentation/core-design.md`. |
| `4bd6a3518`, `60141bfe0` | `multiply()`: textbook complex product instead of `std::complex operator*` | With GCC/Clang, `operator*` is a C99 Annex G product: NaN check + `__muldc3` call. Clang expands that before inlining, so `dot(3x3, 3x1)` cost ~1095 against an inline threshold of 250, and every tensor kernel in the sparse LU became an out-of-line call. Eigen's vectorised kernels and MSVC's `std::complex` already use the textbook formula. |
| `b5c3b5341` | In-place compound assignment for scalars and owning arrays | `+=` etc. built two temporaries (only needed for overlapping views); that blocked GCC's SLP vectorisation of the Schur update `A -= dot(L, U)`. |
| `ecbcffab7` | Inline scaled complex quotient for element-wise `/` | `std::complex operator/` is an out-of-line `__divdc3` call with GCC/Clang. Same scaling as Eigen (by `max(|c|, |d|)`), but with two reciprocals instead of six divisions. |
| `3beaf88b2` | Test: complex `constexpr` cases at runtime only | Clang + libstdc++ cannot constant-evaluate `std::complex` compound assignment (GNU `__complex__`). Restore when `std::complex` is fully constexpr (P1383, C++26). |
| `cb095dbef`, `382b62187` | `transform()` and the phasor constructor build their result in one initialisation | Fixes the GCC sym sc regression (store-to-load forwarding stalls, see below). Tagged constructor (`transform_tag`), so `Tensor{{x, y, z}}` can never select it (it is the diagonal constructor). Renamed `a, b` → `x, y` in `multiply`/`divide` (MSVC C4459 under `/W4 /WX`: shadows the phasor constant `a`). |
| `7b60c4d54` | Scalar operand of compound assignment copied first; assignment between different shapes rejected | Latent traps found in review, not hit by current code: `v /= v(0)` divided later coefficients by the updated `v(0)`; `tensor = vector` compiled and silently built `diag(vector)` (Eigen rejects it). |
| `36b0c254a` | Document the range of the scaled quotient | Kept the reciprocal formula (see "divide" below). |
| `a7966fe5e` | `assign_eigen`: plain Eigen targets assigned directly | Fixes GCC sym se +0.8%: the adapter forced a temporary (`.eval()`) also for the 2x2 Eigen gain blocks of the symmetric iterative linear SE, where main assigned directly (see below). |
| `abdcfcf56` (merged in `a4aaa165e`) | `transform()` results computed in the `Array` member initialiser | Fixes MSVC sym sc +1.3% (4–6% in-process on some cases): building the result via a lambda over an `index_sequence` into a `std::array` temporary made MSVC stop inlining `cabs()` (26 out-of-line call sites) and `Node::get_sc_output`. Same operations in the same order, bit-identical results. |

No platform-specific code was added. Results differ from main at the ulp level (as Eigen's vectorised path also
differs from `std::complex`).

## Investigations and microbenchmarks

### Clang regression (multiply inlining)

Before `4bd6a3518`, clang was slower than main on asym. The fix vs the original branch (campaign
`fix-vs-branch-clang-1`, 270 cases): asym pf **−13.9% (±9.2)**, asym sc −10.5% (±12.0), asym se −2.2% (±3.1). The
cause also applies to libc++, so Apple clang is affected in the same way.

### Complex division (`divide`)

Kernel `x = conj(s / u)` on 3-vectors (the iterative current PF / SE hot path), ns per op, 3 rounds pinned to one
core (WSL, GCC 16 / clang 23):

| | main (Eigen) | branch: 2 reciprocals (kept) | divide by scale (r4) | guarded hybrid (r5) |
|---|---|---|---|---|
| kernel, GCC | 8.0–8.9 | **4.2–4.5** | 6.6–7.4 | 7.1–7.4 |
| kernel, clang | 8.0–8.3 | **5.7–6.0** | 8.0–8.3 | 7.2–7.6 |

Range: the reciprocal of the scale overflows for divisors below ~5.6e-308 (NaN where `std::complex` is finite).
Correct-everywhere variants (r4, r5) give the speed-up back; the review's proposed `1 / (s·|y/s|²)` overflows at both
ends (tiny and huge divisors), so it was rejected. Kept the fast formula and documented the range: far outside
physical values, and main's vectorised Eigen kernel already underflowed below ~1e-154.

### GCC sym short circuit regression (store-to-load forwarding)

Generation 1: GCC sym sc **+3.9% (±5.2)**, 7 cases significant; other compilers neutral. Analysis:

- A three-phase fault uses the symmetric solver, but SC output is always three-phase: `Node::get_sc_output` rotates
  the symmetric value into a phasor and applies `cabs` / `arg`. The internal symmetry depends on the fault type.
- PGM's benchmark logger: the output phase was +20…+26% vs main (math unchanged); asym output −37…−42%.
- Callgrind + disassembly of unstripped wheels: not `sqrt`/errno (an earlier wrong guess: the branch vectorises
  `sqrt`), but two store-forwarding stalls per node (~25–30 cycles): the phasor was written as two 8-byte stores
  and read back with a 16-byte load, and `transform()` filled a stack array in a rolled `atan2` loop and copied it.
- Fix `cb095dbef`: output phase −2…−10% vs main. Results bit-identical to the branch before the fix (121 arrays).

Element-wise op microbenchmarks (branch vs main): mostly equal or faster; GCC `sqrt(Vector<double>)` ×1.7 slower
(errno handling) and `arg` ×1.14 slower; clang no regressions.

### Other sym cases

Net of the A/A control, sym changes in generation 1 are small: MSVC pf/se/sc +0.1 / 0.0 / +0.4%, GCC +0.3 /
**+0.8 (±0.4)** / +4.1%, clang −1.0 / −0.4%, clang-cl −0.3 / −0.4%. GCC sym se +0.8% is a separate GCC-only effect
(see next section).

### GCC sym state estimation (+0.8%)

An earlier guess (more `__divdc3` calls) was wrong: callgrind shows identical `__divdc3` counts and callers in main
and the branch. Most of the per-function difference is GCC inlining in different places, but one part is new work:
the symmetric iterative linear SE factorises 2x2 **Eigen** blocks (`ILSEGainBlock`), and the branch routes their block
permutations through `assign_eigen`, which forces `.eval()` (a temporary plus a copy). Main assigned the Eigen
expression directly; Eigen handles that aliasing itself, in place for permutation products. Fix `a7966fe5e`: plain
Eigen targets are assigned directly again; custom tensors keep the evaluated path. Calculation instructions, GCC,
sym SE iterative linear, n=1000, 10 scenarios (callgrind):

| | main | branch | branch + fix |
|---|---|---|---|
| radial | 281.7M | 283.1M (+0.48%) | 281.4M (−0.12%) |
| heavily meshed | 1715.7M | 1749.8M (+2.0%) | 1714.5M (−0.07%) |

Results bit-identical to the branch (187 arrays) and, for sym SE, to main.

### Code-layout effects (not regressions)

Three hints of 1.5–3% had instruction-identical hot code in main and the branch (normalised disassembly, addresses
masked); only the placement differed:

- **MSVC asym se heavy n1000** (generation 2, +2.6%): all extra time in `prepare_matrix` / `prefactorize`; the 527
  instructions of `prefactorize` and its 14 callees identical. Gone in `a4aaa165e` (−0.5 to −1.1%), and not visible
  with the process pinned to one P-core.
- **MSVC sym pf n100000, lightly meshed** (+1.5%): every sym pf hot function identical to main. Main's *unchanged*
  code moved by 32 bytes (NOP padding at the top of a source file) is +1.1% (SE 0.2) slower; moved by 64 bytes
  +0.2%. Branch vs that shifted main: +0.45% (SE 0.13). Radial cases show nothing.
- **clang-cl sym sc** (heavy / n10 / b10000, +1.3…+2.6%): only 24 of 7284 functions differ between `76850994b` and
  `a4aaa165e`, none on the sym sc path. Branch vs `76850994b`: +2.2% (SE 0.7) in standard builds, −0.2% (SD 0.3)
  with 64-byte function and block alignment; branch vs main then +0.1%.

No source change was made for these: it would only re-roll the layout, and alignment would need compiler-specific
flags.

## Results so far (generation 1, `8375a71f9` vs main, 1773 cases, ≥3 trials + adaptive)

Mean % change per case (± SD across cases); negative = faster.

| | asym pf | asym sc | asym se | sym pf | sym sc | sym se |
|---|---|---|---|---|---|---|
| MSVC | −8.8% (±9.3) | −7.8% (±12.5) | −15.1% (±11.2) | +0.2% (±1.6) | +0.5% (±1.7) | +0.4% (±1.4) |
| GCC | −5.2% (±5.4) | −3.1% (±4.0) | −5.1% (±5.0) | +0.2% (±3.0) | **+3.3% (±4.9)** | +0.8% (±3.0) |
| clang | −1.0% (±4.5) | −2.2% (±6.7) | +1.3% (±2.6) | −0.9% (±3.8) | +0.2% (±3.0) | −0.3% (±2.8) |
| clang-cl | −2.7% (±3.5) | −3.5% (±4.5) | +0.6% (±3.0) | +0.0% (±2.4) | −0.6% (±2.2) | +0.2% (±2.3) |

Significant verdicts: MSVC 575 improvements, 0 regressions; GCC 269 / 7 (all sym sc, fixed since); clang 3 / 0;
clang-cl 33 / 0. GCC's adaptive phase was stopped early (round 6) for the profiling.

## Generation 2 (`76850994b` vs main, 1773 cases)

Mean % change per case (± SD across cases); calculation time; negative = faster.

| | asym pf | asym sc | asym se | sym pf | sym sc | sym se |
|---|---|---|---|---|---|---|
| MSVC | −9.2% (±9.1) | −8.3% (±12.8) | −15.2% (±11.2) | −0.7% (±1.5) | **+1.3% (±1.9)** | +0.2% (±1.2) |
| GCC | −5.0% (±5.0) | −2.7% (±3.2) | −7.3% (±6.7) | +0.6% (±1.9) | +0.5% (±2.2) | +0.6% (±1.8) |
| clang | −1.2% (±3.7) | −2.2% (±5.1) | +0.7% (±1.8) | +0.4% (±2.1) | +0.7% (±2.0) | +0.4% (±1.8) |
| clang-cl | −2.4% (±3.3) | −3.1% (±4.9) | +0.1% (±2.0) | +0.2% (±1.4) | +0.8% (±1.6) | −0.4% (±1.5) |

The GCC sym sc fix holds (+3.3% → +0.5%). MSVC sym sc +1.3% (2 significant regressions) led to `abdcfcf56`. The
small "+" on GCC / clang sym are within the per-file-copy offset of the A/A control (up to ±2% on cheap cases); in
WSL the gen-2 control shared the baseline's `.so`, which cost the candidate ~1.5% on cheap sym cases (fixed in the
harness since).

## Generation 3 (`a4aaa165e`), staged sym-first runs

- `sym-1` (sym cases ≤ 2e4 µs/rep plus sentinels up to 3e6, 537 cases, 3 passes + adaptive, A/A-corrected):
  MSVC ≈ −2%, GCC +0.3…+0.7%, clang −0.5…−1.0%, clang-cl −1.1…−1.5%. Every gate hint cleared in a confirm round
  (90% upper bound < 2%).
- `sym-2r` (2e4–3e5 µs/rep, 3 rotating file copies per slot) and `sym-3r` (longer cases): done. Hints that persisted
  in confirm rounds were layout (clang-cl sym sc, MSVC sym pf n100000, clang pf: instruction-identical hot code) or
  memory placement (MSVC sym pf n10000 b100, below). `asymr`: pass 1 done, passes 2–3 running.

Mean % change per case (± SD across cases), A/A-corrected, all staged campaigns so far (892 sym cases per compiler;
asym from `asymr` pass 1); negative = faster:

| | asym pf | asym sc | asym se | sym pf | sym sc | sym se |
|---|---|---|---|---|---|---|
| MSVC | −8.3% (±7.8) | −7.8% (±10.2) | −15.1% (±9.4) | −1.3% (±2.2) | −1.1% (±2.1) | −1.2% (±1.9) |
| GCC | −4.9% (±8.2) | −3.4% (±6.8) | −8.3% (±6.8) | −0.4% (±1.7) | −0.9% (±2.4) | −0.0% (±1.3) |
| clang | −0.2% (±8.2) | −2.9% (±10.1) | +0.4% (±4.5) | −0.6% (±1.8) | −0.3% (±1.7) | −0.3% (±1.5) |
| clang-cl | −1.4% (±6.0) | −2.5% (±5.2) | +0.4% (±3.2) | −0.5% (±1.7) | −0.3% (±2.0) | −0.5% (±1.9) |

Sym is not slower than main on any compiler or calculation type.

**MSVC sym pf n10000 batch 100 (+2…+9% in confirm rounds) is memory, not code.** The same wheel measured −0.3% in
an earlier campaign; per case it jumps between +0.3% and +9% across campaigns, also in PGM's own core timer. In
fresh processes, the time of one calculation follows its page-fault count (r = 0.81–0.88, ~0.9 µs per fault;
53k–95k faults per calculation, the same distribution for main and branch): the ~70 MB of batch input and output
are first touched inside the calculation. Same-binary processes differ by ±5%. The update path is
instruction-identical to main.

## Tests

C++ 276/276 on GCC 16, clang 23 (WSL), MSVC and clang-cl (release presets); Python unit tests 1980 passed,
4 skipped, 77 xfailed (coverage 95.95%), on `2a3efabca` and on the Eigen-assign fix (`a7966fe5e`). `clang-format`
clean.

## Remaining gaps

- **Generation-3 evidence**: `asymr` passes 2–3 and adaptive still running.
- **clang / clang-cl asym se Newton-Raphson** is ~+1.5% (asymr pass 1 confirm; already in gen 1), where MSVC and GCC
  gain 8–15%. Unexplained; the code differs (not a layout effect).
- **Out of scope, separate branch: MSVC `Eigen::internal::pmadd<Packet1cd>`** (out of line, ~33% of samples in asym
  SE) in `SparseLUSolver` block products. Fixed from `main` on `pgm/fix/msvc-eigen-pmadd` (`13b63dccb`, one file,
  no platform-specific code): Eigen's lazy product for small fixed blocks uses the generic `pmadd`, which MSVC keeps
  out of line under LTCG; the block products now accumulate per column with force-inlined packet ops. Microbenchmark
  (MSVC, n1000, alternating fresh processes): asym / sym iterative linear SE −13% / −11%, asym NR SE −9%, asym
  linear PF −9%, asym SC −10%, NR PF ±1%; sym NR SE and sym SC ±0.5% (12 rounds). Harness campaign `pmadd-msvc-1`
  (59 cases n1000–10000, single and batch 10, 3 passes, A/A-corrected): asym −1…−11% per method, sym pf −2.5…−5%
  (raw −0.2…−1.1%), sym se iterative linear −6.7%; nothing significantly slower.
- **Review** (`docs/review-pgm-3ph-tensor.md`): no correctness issue; four likely clang-tidy errors (CI runs it with
  warnings as errors), several simplifications, and comments to shorten.
- **GCC `sqrt` / `arg` on vectors** are slower than main in microbenchmarks (errno handling); not visible end-to-end
  so far. `-fno-math-errno` would be a build-flag change, not a code change.
- **macOS / Apple clang + libc++** not measured; the multiply fix is expected to apply (same Annex G shape in libc++).
- **ARM / FMA contraction** (`ac − bd` may become an FMA): < 1 ulp, not tested on arm64.
- **CI** (upstream presets, sanitizers, clang-tidy) has not run on the branch; only local builds.
- **`constexpr` `std::complex`** static_asserts dropped for clang + libstdc++ until C++26.
- **`divide` range**: NaN for divisors below ~5.6e-308 (documented, deliberate).
