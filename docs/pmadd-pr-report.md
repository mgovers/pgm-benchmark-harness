<!-- SPDX-FileCopyrightText: Martijn Govers <martygovers@hotmail.com>

SPDX-License-Identifier: MPL-2.0 -->

# Sparse LU solver: block products without Eigen's generic `pmadd`

> **Status (2026-12-16): ready for PR** (`pgm/fix/msvc-eigen-pmadd` at `7ae0d19`: final form, `IdxRange` loops,
> machine code byte-identical to the measured version on GCC 16 / clang 23; MSVC re-measured). Faster on MSVC (asym −4%, sym −1.4%; block-heavy cases −5 to −11%), faster
> on all four compilers for asym SE Newton-Raphson (−7 to −11%), and otherwise neutral on GCC, clang and clang-cl
> within the noise of short campaigns. One small confirmed cost: GCC sym SE iterative linear +1.5%.

## Problem

Eigen evaluates small fixed-size block products (rows + cols + depth < 20: the 6×6 / 2×2 ILSE blocks, 3×3 tensors)
with its coefficient-based ("lazy") product, which accumulates through `Eigen::internal::pmadd`. For
`std::complex<double>` without FMA (the x86-64 baseline) that is Eigen's generic `pmadd`, declared plain `inline`.
MSVC (`/O2 /Ob2` + LTCG) keeps it out of line: a 14-instruction function called once per complex multiply-add.

On main, the MSVC `power_grid_model_c.dll` has 134 calls to `pmadd<Packet1cd>`, 54 of them in `SparseLUSolver`
(30 `ILSEGainBlock`, 24 tensor). In asym state estimation `pmadd` is ~33% of the samples.

## Change

`sparse_lu_solver.hpp` only: `subtract_dot(result, lhs, rhs)` computes `result -= dot(lhs, rhs)` and is used in the
Schur-complement update, forward / backward substitution and the residual. No platform-specific code; Eigen is not
patched.

- **Real blocks:** summed per column with Eigen's (force-inlined) packet operations, same order as the lazy product.
- **Complex blocks:** each coefficient summed in plain `double` real and imaginary parts.

The complex blocks need their own form because of GCC. The column form (first version) was 12–23% *slower* on GCC:
each `rhs(k, col)` is copied into Eigen's scalar wrapper, which GCC stores as two 8-byte halves and Eigen reloads as
one 16-byte load. Store-to-load forwarding fails, so every multiply-add waits on memory. Plain `double` sums avoid
the round trip on every compiler.

MSVC disassembly of the first version (PDB, `dumpbin /disasm`): `pmadd` calls 134 → 80, none left in
`SparseLUSolver`; `solve_once<ILSEGainBlock>` (asym) 443 → 132 instructions, `prefactorize` 489 → 210. The complex
form uses no Eigen packet code at all.

Tests (GCC 14, Release): math-solver unit tests 2511/2511, other unit and validation tests pass. Results differ from
main at ulp level (different summation for complex blocks).

## Results

Negative = faster. Release wheels, sequential (`threading = -1`), Python API, node output.

### Microbenchmark (MSVC)

n1000, lightly meshed, single calculation; 6 alternating fresh processes per build, 40 calculations each, median
per process; pinned core, high priority.

| case | main (ms) | fix (ms) | change | per process pair |
|---|---|---|---|---|
| asym SE iterative linear | 3.95 | 3.52 | −10.8% | −7.5 … −13.3 |
| sym SE iterative linear | 0.98 | 0.92 | −6.2% | +0.1 … −8.4 |
| asym SE Newton-Raphson | 19.71 | 18.48 | −6.2% | −1.4 … −11.6 |
| asym PF linear | 0.78 | 0.73 | −6.1% | +3.0 … −8.7 |
| asym SC | 0.65 | 0.59 | −9.4% | −2.2 … −14.8 |
| asym PF Newton-Raphson | 4.55 | 4.49 | −1.2% | +5.5 … −3.0 |
| sym PF Newton-Raphson | 0.72 | 0.70 | −2.2% | +0.9 … −6.5 |

The first (column-form) version gained 2–4 points more on MSVC complex blocks (e.g. asym SE iterative linear
−13.4%); the plain-`double` form gives up that part to be neutral on GCC.

### Harness campaigns (all compilers)

59 cases: pf / se / sc, sym and asym, radial and lightly meshed, n1000 and n10000, single and batch 10; 3 passes
(paired, interleaved reps, random order), internal A/A control (byte-identical copy of the main build). Mean change
per case (± SD across cases), A/A-corrected; GCC against a same-day rebuild of main. These short campaigns have a
noise level of ±2–5% per method (see sym PF / SC, whose code is unchanged: they use scalar LU entries).

| | MSVC | GCC | clang | clang-cl |
|---|---|---|---|---|
| asym | −3.8% (±4.8) | +1.8% (±4.4) | −1.2% (±6.5) | −3.0% (±3.9) |
| sym | −1.4% (±3.0) | +0.8% (±5.0) | −1.6% (±5.1) | −0.0% (±4.9) |
| *first version, asym* | *−5.7% (±3.5)* | ***+15…+20%*** | *−0.4% (±6.1)* | *−1.5% (±3.8)* |

Per method:

| sym | calc | method | MSVC | GCC | clang | clang-cl |
|---|---|---|---|---|---|---|
| asym | pf | iterative current | +5.6% (±5.1) | +1.9% (±3.6) | −3.5% (±6.6) | −0.9% (±0.0) |
| asym | pf | linear | −3.9% (±1.8) | +0.3% (±2.4) | −0.9% (±4.0) | −3.3% (±3.8) |
| asym | pf | linear current | −5.5% (±4.1) | +2.9% (±2.9) | +1.1% (±8.6) | −4.6% (±2.4) |
| asym | pf | Newton-Raphson | +0.4% (±0.2) | +5.1% (±4.8) | +1.2% (±0.8) | −1.0% (±3.5) |
| asym | sc | IEC 60909 | −4.4% (±4.3) | +3.8% (±2.8) | +0.8% (±4.2) | −1.9% (±3.0) |
| asym | se | iterative linear | −5.9% (±4.9) | +3.5% (±3.7) | −8.4% (±15.1) | +1.8% (±0.8) |
| asym | se | Newton-Raphson | −8.8% (±4.3) | −8.7% (±1.5) | −6.7% (±3.5) | −10.6% (±2.0) |
| sym | pf | iterative current | −1.1% (±3.9) | −1.2% (±2.6) | −0.9% (±6.2) | −5.2% (±4.6) |
| sym | pf | linear | −2.4% (±1.3) | +2.8% (±7.8) | −4.9% (±3.0) | +0.4% (±2.5) |
| sym | pf | linear current | −0.8% (±3.0) | +1.7% (±5.3) | −4.0% (±4.7) | −2.5% (±3.3) |
| sym | pf | Newton-Raphson | −2.1% (±1.9) | +0.8% (±3.2) | +1.1% (±3.6) | +2.0% (±3.5) |
| sym | sc | IEC 60909 | +0.5% (±2.4) | +0.5% (±6.2) | −0.3% (±7.1) | +3.3% (±4.5) |
| sym | se | iterative linear | −4.8% (±2.6) | +3.4% (±1.1) | +2.1% (±0.7) | −0.2% (±2.8) |
| sym | se | Newton-Raphson | −0.3% (±6.7) | −5.0% (±1.3) | −3.5% (±4.3) | +6.6% (±8.9) |

Asym PF Newton-Raphson and SE Newton-Raphson use real-valued blocks, whose code is the same as in the first version
(first version, GCC: −2.3% and −9.0%).

GCC 14 / clang 18 (cloud VM, real solver, 1500-node meshed grid, ±3%): GCC sym SE iterative linear −6.5%, asym PF
linear +0.4%, asym SE iterative linear +0.6%; clang within ±3% except asym SE Newton-Raphson −14%.

## 2×2 alternative tried (rejected)

Eigen `Array2d` (packed doubles, no `pmadd`) for the 2×2 complex blocks, `pgm/experiment/pmadd-2x2-array2d`
(`5b47993`): vectorised and stack-free on GCC 16 / clang 23, but sym SE iterative linear (same confirm plan) is
MSVC −3.2%, GCC **+2.3%**, clang +0.8%, clang-cl −0.4% — worse than the final form on MSVC and GCC.

Final form on MSVC (`7ae0d19`, microbenchmark as above): asym SE iterative linear −9.9%, sym −5.9%, asym SE
Newton-Raphson −8.8%, asym PF linear −7.0%, asym SC −9.4%, Newton-Raphson PF −1.6 / +0.9%.

## On top of the tensor branch

Combined branch (`pgm/experiment/tensor-plus-pmadd`, `02565a2`: tensor branch + this fix + custom-tensor dispatch)
vs the tensor branch, same 59-case plan:

| | MSVC | GCC | clang | clang-cl |
|---|---|---|---|---|
| asym | −1.7% (±3.4) | −0.5% (±3.9) | −1.5% (±4.3) | −3.1% (±3.9) |
| sym | −1.8% (±3.1) | +1.6% (±4.2) | +0.2% (±4.9) | −2.2% (±4.0) |
| asym SE Newton-Raphson | −7.3% (±2.6) | −8.4% (±1.9) | −6.7% (±1.6) | −9.1% (±2.2) |
| asym SE iterative linear | −7.4% (±2.3) | −0.6% (±4.0) | −0.8% (±1.8) | −1.7% (±6.7) |
| sym SE iterative linear | −3.9% (±3.6) | +1.7% (±1.0) | −3.2% (±3.3) | −3.6% (±3.9) |
| sym SE Newton-Raphson | −3.8% (±1.6) | −0.2% (±2.5) | −1.9% (±4.0) | +0.9% (±7.9) |

Asym PF / SC are about unchanged: the tensor branch already made the 3×3 path custom. The GCC sym row above used
an older baseline build (drift). Rerun against a fresh build of the exact base (`c2961ed36`), 56 sym cases × 6
passes: **GCC sym +0.0% (±2.6, SE 0.3)**; SE iterative linear +0.4% (±1.0), SE Newton-Raphson −1.6% (±1.3), PF / SC
within ±1.4%.

On the current PR #2 head (`20f848100`, review fixes + main merged), PR #3 cherry-picked (`e7ba5c9bc`) vs that head,
59-case plan, 9 passes with copy rotation (3 file copies per build):

| | MSVC | GCC | clang | clang-cl |
|---|---|---|---|---|
| asym rows | −0.5% (±3.0) | −1.0% (±2.6) | −0.6% (±3.0) | −0.3% (±2.8) |
| sym rows | +1.3% (±2.2) | −0.7% (±1.5) | +1.1% (±2.1) | +0.9% (±2.3) |
| asym SE Newton-Raphson | −6.4% | −6.6% | −8.5% | −6.6% |
| asym SE iterative linear | −5.8% | −1.0% | −0.5% | +1.2% |
| asym PF Newton-Raphson | −1.9% | −2.6% | −1.0% | −2.5% |

The Newton-Raphson SE gain holds on all compilers; the asym totals above (without copy rotation) were partly a
file-copy offset. Details: `docs/overnight-2026-12-17.md`.

## Open

- **GCC sym SE iterative linear +1.5%** (2×2 complex blocks). Confirm run (12 cases: radial / lightly meshed,
  n1000 / 10000, single / batch 10 / 100; 10 passes): GCC +1.5% (SD 0.9 across cases, SE 0.3; −0.3 … +2.7%),
  clang +0.4% (SE 0.4, noise). On GCC 14 the cloud run showed −6.5%. Codegen of the 2×2 path on GCC 16 being
  checked.
- Python tests and the C++ tests of the other compilers not run with this version.
- Interaction with `pgm/feature/custom-3ph-tensor`: there the 3×3 tensors are custom arrays (no `.col()`), so
  `subtract_dot` needs a one-line dispatch to the branch's own `dot` for them; only the ILSE blocks remain affected.

Measured with [pgmbench](https://github.com/mgovers/pgm-benchmark-harness) (campaigns `pmadd3-msvc-1`,
`pmadd3-gcc-1`, `pmadd3-clang-1`, `pmadd3-clangcl-1`, confirm `pmadd3-ilse-gcc-1`, `pmadd3-ilse-clang-1`; first version `pmadd-*`); MSVC 19.52, GCC 16.2, clang 23.1,
clang-cl 22.
