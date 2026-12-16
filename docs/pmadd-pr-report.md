<!-- SPDX-FileCopyrightText: Martijn Govers <martygovers@hotmail.com>

SPDX-License-Identifier: MPL-2.0 -->

# Sparse LU solver: block products without Eigen's generic `pmadd`

> **Status (2026-12-16): not ready.** Clearly faster on MSVC, neutral on clang / clang-cl, but **12–23% slower on
> GCC** for complex block solves (two variants tried). Needs a form that GCC optimises as well as Eigen's own product.

## Problem

Eigen evaluates small fixed-size block products (rows + cols + depth < 20: the 6×6 / 2×2 ILSE blocks, 3×3 tensors)
with its coefficient-based ("lazy") product, which accumulates through `Eigen::internal::pmadd`. For
`std::complex<double>` without FMA (the x86-64 baseline) that is Eigen's generic `pmadd`, declared plain `inline`.
MSVC (`/O2 /Ob2` + LTCG) keeps it out of line: a 14-instruction function called once per complex multiply-add.

On main, the MSVC `power_grid_model_c.dll` has 134 calls to `pmadd<Packet1cd>`, 54 of them in `SparseLUSolver`
(30 `ILSEGainBlock`, 24 tensor). In asym state estimation `pmadd` is ~33% of the samples.

## Change

`sparse_lu_solver.hpp` only (+21/−4): `subtract_dot(result, lhs, rhs)` computes `result -= dot(lhs, rhs)`; for
blocks it sums per column with Eigen's force-inlined packet multiply and add, in the same order as the lazy
product. Used in the Schur-complement update, forward / backward substitution and the residual. No
platform-specific code; Eigen is not patched.

MSVC disassembly (PDB, `dumpbin /disasm`): `pmadd` calls 134 → 80, none left in `SparseLUSolver`.
`solve_once<ILSEGainBlock>` (asym) 443 → 132 instructions, `prefactorize` 489 → 210.

MSVC math-solver unit tests: 52/52 test cases, 2511 assertions pass. Results are expected bit-identical for complex
blocks (same operation order); real-valued blocks may differ at ulp level.

## Results

Negative = faster. Release wheels, sequential (`threading = -1`), Python API, node output.

### Microbenchmark (MSVC)

n1000, lightly meshed, single calculation; 6 alternating fresh processes per build, 40 calculations each, median
per process; pinned core, high priority.

| case | main (ms) | fix (ms) | change | per process pair |
|---|---|---|---|---|
| asym SE iterative linear | 3.86 | 3.34 | −13.4% | −6.6 … −17.4 |
| sym SE iterative linear | 0.96 | 0.86 | −10.5% | −3.7 … −16.6 |
| asym SE Newton-Raphson | 19.68 | 18.01 | −8.5% | −4.3 … −11.3 |
| asym PF linear | 0.77 | 0.70 | −9.2% | −2.2 … −11.8 |
| asym SC | 0.64 | 0.57 | −10.1% | −7.4 … −11.8 |
| asym PF Newton-Raphson | 4.40 | 4.44 | +0.9% | −6.5 … +4.9 |
| sym PF Newton-Raphson | 0.69 | 0.70 | +1.1% | −1.0 … +4.7 |

Sym SE Newton-Raphson and sym SC, 12 process pairs: −0.3% and +0.6%.

### Harness campaigns (all compilers)

59 cases: pf / se / sc, sym and asym, radial and lightly meshed, n1000 and n10000, single and batch 10; 3 passes
(paired, interleaved reps, random order), internal A/A control (byte-identical copy of the main build). Mean change
per case (± SD across cases), A/A-corrected; GCC against a same-day rebuild of main.

| | MSVC | GCC | clang | clang-cl |
|---|---|---|---|---|
| asym | −5.7% (±3.5) | **+15…+20%** | −0.4% (±6.1) | −1.5% (±3.8) |
| sym | −2.8% (±3.3) | +2…+5% | −0.8% (±5.0) | −0.7% (±2.5) |

Per method:

| sym | calc | method | MSVC | GCC | clang | clang-cl |
|---|---|---|---|---|---|---|
| asym | pf | iterative current | −4.9% (±2.7) | +20.8% (±0.8) | +0.5% (±7.4) | −2.2% (±3.5) |
| asym | pf | linear | −5.1% (±2.9) | +18.0% (±7.2) | −0.4% (±5.1) | −0.3% (±2.5) |
| asym | pf | linear current | −6.3% (±2.6) | +12.4% (±3.6) | −1.9% (±5.7) | −0.0% (±3.6) |
| asym | pf | Newton-Raphson | −0.8% (±2.4) | −2.3% (±3.9) | −2.4% (±3.3) | −0.5% (±0.5) |
| asym | sc | IEC 60909 | −5.3% (±3.9) | +20.4% (±9.8) | +3.7% (±7.2) | −0.9% (±3.7) |
| asym | se | iterative linear | −11.1% (±1.7) | +21.6% (±4.3) | −1.4% (±9.7) | −2.7% (±0.9) |
| asym | se | Newton-Raphson | −6.9% (±3.0) | −9.0% (±4.0) | −6.5% (±0.9) | −9.7% (±2.6) |
| sym | pf | iterative current | −5.0% (±3.9) | −0.5% (±2.4) | −3.1% (±2.2) | −1.4% (±2.3) |
| sym | pf | linear | −2.5% (±2.7) | +1.6% (±4.9) | −2.9% (±4.0) | −0.8% (±2.8) |
| sym | pf | linear current | −2.8% (±3.0) | −1.7% (±3.8) | −3.6% (±6.2) | −1.2% (±3.3) |
| sym | pf | Newton-Raphson | −2.8% (±1.5) | −2.3% (±2.8) | +2.5% (±3.3) | +0.2% (±1.9) |
| sym | sc | IEC 60909 | −1.0% (±2.9) | +2.5% (±4.1) | +3.0% (±4.5) | −0.5% (±1.9) |
| sym | se | iterative linear | −6.7% (±1.9) | **+18.4% (±1.3)** | −1.8% (±4.8) | −1.6% (±3.8) |
| sym | se | Newton-Raphson | +2.3% (±0.7) | −0.1% (±3.4) | +2.0% (±7.9) | +1.0% (±0.4) |

Sym PF / SC use scalar (not block) LU entries, so their code is unchanged: their spread (±2–5%) is the noise level
of these short campaigns.

### GCC: second variant

Subtracting each term directly (`result.col(c) -= lhs.col(k) * rhs(k, c)`, no per-column temporary) changes
nothing on GCC (asym +14…+23%, sym SE iterative linear +19.2%), and on MSVC loses the Newton-Raphson gains (asym NR
SE −0.8%, asym NR PF +2.9%). Not pursued.

## Open

- **GCC**: find why the column-wise form is 12–23% slower than Eigen's lazy product (codegen of the 6×6 / 2×2
  complex blocks; earlier on this project GCC lost SLP vectorisation and hit store-to-load forwarding stalls in
  similar code), and a form that is good on GCC and MSVC alike, without compiler-specific code.
- Python tests and the other compilers' C++ tests not run.

Measured with [pgmbench](https://github.com/mgovers/pgm-benchmark-harness) (campaigns `pmadd-msvc-1`,
`pmadd-gcc-vs-b2-pmadd-gcc`, `pmadd-clang-1`, `pmadd-clangcl-1`); MSVC 19.52, GCC 16.2, clang 23.1, clang-cl 22.
