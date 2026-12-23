<!--
SPDX-FileCopyrightText: Martijn Govers <martygovers@hotmail.com>

SPDX-License-Identifier: MPL-2.0
-->

# PR descriptions, 22 December 2026

Copyable descriptions for the upstream PRs (#1770 = "PR #2", #1772 = "PR #4" in the harness docs), refreshed with the
3-pass asymmetric runs and the broad symmetric run of 21–22 December and the CI fixes. Supersedes
`pr-descriptions-2026-12-18.md`.

All numbers: release wheels, [pgmbench](https://github.com/mgovers/pgm-benchmark-harness) (paired, interleaved, pinned
to one core, A/A control, 3 byte-identical build copies rotated); A/A-corrected geometric mean per case, ± = SD across
cases; negative = faster. Each change is measured directly against its base. Model construction is reported separately.

---

## PR #2 (#1770): Custom fixed-size three-phase tensors instead of Eigen

````markdown
## Custom fixed-size three-phase tensors instead of Eigen

Replaces Eigen for the 3-phase vectors and 3×3 tensors (`RealValue`/`ComplexValue`/`RealTensor`/`ComplexTensor`
for `asymmetric_t`) with a small fixed-size array type, `common/fixed_array.hpp` + `common/three_phase_tensor.hpp`.
The sparse LU solver and the remaining solver blocks still use Eigen through `eigen_adapters.hpp`.

### Change

- `Array<T, Rows, Cols>` / `ArrayView`: column-major (Eigen-compatible layout), C++23 (deducing `this`, concepts,
  `IdxRange`), element-wise operators, `dot`, `transform`; shape-changing assignment rejected at compile time.
- Complex product: textbook formula (`multiply`) instead of `std::complex` `operator*` (Annex G NaN handling and an
  out-of-line call that blocks inlining).
- Complex quotient (`divide` / array `operator/`): both operands scaled by 1 / max(|re|, |im|) of the divisor, no
  intermediate overflow up to ~1e308; branch-free fast path with one finite check per array (`[[likely]]`), and
  per coefficient fallback to `std::complex` division only where the fast result is not finite (divisors below
  ~5.6e-308, inf/NaN inputs). MSVC's `std::complex` division gives NaN at 1e308, so the fallback is not used there.
- No platform- or compiler-specific code. Results differ from main at ulp level.

### CI fixes

- `test_shunt.cpp`: removed an unused `ComplexValue<asymmetric_t>` variable (clang warns now that the type is trivially
  constructible).
- Validation `state_estimation/unbalanced-power-measurements-newton-raphson`: residual `atol` 1e-7 → 1e-6. The case is
  exactly determined, so the residuals are pure rounding noise (1e-7 VA = 1e-13 p.u., a few ulp of the node voltages times
  the line admittance). The CI GCC 16 package targets x86-64-v3, where GCC contracts `a*b+c` into FMA; the new tensor code
  changes inlining and so where it fuses, and one `q_residual` lands at −1.0067e-7. Reproduced bit for bit locally with
  `-march=x86-64-v3` (all digits of the CI value); with `-ffp-contract=off` main and this PR are identical, and so are
  the symmetric results of the default build. 1e-7 was set empirically in 2024 without margin.

### Performance vs main

**Broad asymmetric run** (the code this PR changes): 849 generated cases — power flow, state estimation, short
circuit and model construction; radial, lightly and heavily meshed grids of 10 to 100,000 nodes; single calculations and
batches of up to several thousand scenarios. 3 passes per case.

| | cases | MSVC | GCC 16 | clang 23 | clang-cl |
|---|---|---|---|---|---|
| **asym, all (excl. construction)** | 819 | −9.9% (±8.4) | −5.6% (±5.6) | −0.6% (±4.7) | −0.9% (±3.7) |
| Power flow | 484 | −8.0% (±7.0) | −5.1% (±5.1) | −0.5% (±4.4) | −1.1% (±3.6) |
| Short circuit | 130 | −7.8% (±9.3) | −3.4% (±4.4) | −3.0% (±7.1) | −3.2% (±4.5) |
| State estimation | 205 | −15.5% (±8.4) | −8.0% (±6.6) | +0.8% (±2.5) | +0.8% (±2.1) |
| Model construction | 30 | +0.5% (±3.1) | −1.1% (±5.3) | −0.6% (±6.4) | +0.7% (±3.1) |

The ± is the spread across cases (method, grid size, batch size), not measurement noise. On clang and clang-cl,
`std::complex` arithmetic already inlines, so the gain is there only on MSVC and GCC; no clang row is outside its
spread. A 59-case plan with 9 passes per case gives the same picture (asym all: MSVC −4.8%, GCC −5.3%, clang +0.7%,
clang-cl +0.4%).

**Symmetric** (code unchanged): dedicated 56-case plan, 9 passes: MSVC −0.3% (±1.6), GCC −0.7% (±1.9),
clang +0.2% (±1.6), clang-cl −0.2% (±1.7). Noise.

### Build time

One release wheel build per compiler (configure, compile, LTO link); single builds, differences under ~10% are noise:
MSVC 124 → 101 s (−19%), GCC 57 → 52 s, clang 84 → 79 s, clang-cl 97 → 84 s (−13%). Library size within 1%.

### Tests

MSVC: C++ unit, validation, API and CLI tests 287/287 (ctest `msvc-release`). With the CI fixes: GCC 16 (ASan/UBSan, LTO,
also with `-march=x86-64-v3`) and clang 23 (ASan/UBSan), all targets: 276/276. Full GCC / clang / macOS: CI.
````

---

## PR #4 (#1772, no-Eigen, on top of PR #2)

````markdown
## Remove Eigen: fixed-size dense LU and solver blocks on the custom arrays

Depends on #1770: builds on it and removes Eigen from power-grid-model entirely: no Eigen include and no Eigen
dependency in the build.

### Change

1. Generalise the fixed-size `Array` (#1770) from 3-phase tensors to all solver blocks.
2. Dense full-pivoting LU on fixed-size arrays (`math_solver/dense_lu_factor.hpp`), following Eigen's `FullPivLU`
   (MPL-2.0, attributed in the file); pivot ties broken on the first maximum in column-major order, as Eigen.
3. Sparse LU solver and solver blocks ported; Eigen and `eigen_adapters.hpp` removed.
4. Dense LU and block kernels written so they vectorise at -O2 (column-wise rank-1 updates, unrolled fixed sizes).
5. Right-upper triangular solve multiplies by the reciprocal of the diagonal. Precondition, stated in an
   `assert(is_normal(...))`: `factorize_block_in_place` already throws `SparseMatrixError` unless every U diagonal entry
   is normal, so the reciprocal (`divide_unchecked`, new one-line `double` overload) is finite.
6. Scalar sparse LU solve: the backward substitution multiplies by the reciprocal of the U diagonal (`divide`, with the
   `std::complex` fallback) instead of dividing. A complex quotient (`__divdc3`) is stored as two 8-byte halves; clang
   vectorises the textbook product in `subtract_dot` and reads that value back as one 16-byte load, which cannot be
   forwarded from the two stores. The product is stored as one value, and the out-of-line division call is gone.

C++23, concepts / ranges, `IdxRange`; no platform- or compiler-specific code. Results differ from main at ulp level.

### CI fixes

The #1770 fixes (unused variable in `test_shunt.cpp`, residual `atol` 1e-6) are included. Specific to this PR:
`voltage_sensor.hpp` used `abs(arg(..))`; `arg` of a `std::complex` is found by ADL and returns `double`, but without
`<Eigen/Core>` the unqualified `abs(double)` binds to the integer `::abs` (`-Wabsolute-value`, and a difference below
1 rad truncates to 0, so the assert would fire on valid input in debug builds). Now `std::abs`. All other unqualified
`abs(`/`sqrt(` in the headers take custom arrays (ADL) or are comments; a clang 23 debug build of every target compiles
with `-Werror`. The dense LU unit test compared a solve on a column view with a solve on the full matrix with `==`;
with GCC and `-march=x86-64-v3` (as the CI GCC build) the two are contracted to FMA differently and differ in the last
bit, so it now compares with a relative tolerance of 1e-12.

### Performance

**Broad asymmetric run**, same 849 cases as #1770 (819 calculation cases and 30 model-construction cases); 3 passes.

vs #1770:

| | cases | MSVC | GCC 16 | clang 23 | clang-cl |
|---|---|---|---|---|---|
| **asym, all (excl. construction)** | 819 | −12.1% (±11.0) | −19.7% (±15.2) | −8.5% (±10.1) | −2.6% (±5.8) |
| Power flow | 484 | −12.8% (±11.7) | −16.7% (±13.5) | −6.6% (±8.8) | −2.4% (±3.9) |
| Short circuit | 130 | −10.9% (±7.8) | −25.1% (±15.0) | −3.6% (±4.8) | −1.8% (±2.7) |
| State estimation | 205 | −11.2% (±10.8) | −23.1% (±17.5) | −15.5% (±12.1) | −3.5% (±9.6) |
| Model construction | 30 | +0.4% (±2.8) | +2.0% (±5.3) | +0.5% (±5.8) | +0.7% (±2.4) |

vs main (#1770 + this, composed per case):

| | cases | MSVC | GCC 16 | clang 23 | clang-cl |
|---|---|---|---|---|---|
| **asym, all (excl. construction)** | 819 | −20.8% (±13.0) | −24.2% (±14.8) | −9.0% (±11.0) | −3.5% (±7.1) |
| Power flow | 484 | −19.8% (±14.1) | −21.0% (±13.7) | −7.1% (±10.0) | −3.4% (±5.3) |
| Short circuit | 130 | −17.9% (±12.4) | −27.7% (±16.8) | −6.4% (±9.7) | −4.9% (±5.6) |
| State estimation | 205 | −24.9% (±8.7) | −29.2% (±14.3) | −14.8% (±12.3) | −2.7% (±10.7) |
| Model construction | 30 | +0.9% (±5.3) | +0.8% (±8.7) | −0.1% (±7.5) | +1.4% (±4.8) |

**Broad symmetric run** (new): 937 planned cases, 924 completed (879 calculation cases and 45 model-construction cases),
1 pass, vs #1770:

| | cases | MSVC | GCC 16 | clang 23 | clang-cl |
|---|---|---|---|---|---|
| **sym, all (excl. construction)** | 879 | −5.9% (±9.8) | −5.9% (±9.7) | −3.2% (±9.2) | −1.7% (±4.9) |
| Power flow | 525 | −3.5% (±8.7) | −4.2% (±6.8) | −2.1% (±9.7) | −1.5% (±5.0) |
| Short circuit | 133 | +0.3% (±3.2) | −1.5% (±8.1) | −0.3% (±6.4) | +0.1% (±4.2) |
| State estimation | 221 | −14.7% (±9.3) | −12.4% (±13.3) | −7.4% (±7.7) | −3.2% (±4.5) |
| Model construction | 45 | +2.9% (±6.7) | +1.4% (±9.5) | +2.0% (±12.4) | +1.3% (±5.1) |

The tables above were measured before change 6. **Change 6** (sparse LU solve, timed on the 311 symmetric cases of
the confirm rounds, 2 passes, vs the head without it):

| | cases | MSVC | GCC 16 | clang 23 | clang-cl |
|---|---|---|---|---|---|
| **sym, all** | 311 | −3.3% (±5.2) | −1.8% (±4.3) | −3.8% (±5.9) | −0.5% (±2.4) |
| PF iterative current | 131 | −4.8% (±6.9) | −2.2% (±4.3) | −5.3% (±6.0) | −0.6% (±2.9) |
| PF linear current | 132 | −1.9% (±3.0) | −1.7% (±4.7) | −3.0% (±5.1) | −0.4% (±1.7) |
| Short circuit | 48 | −3.2% (±3.3) | −1.3% (±3.0) | −1.9% (±6.7) | −0.4% (±2.4) |

The gain is largest on radial and lightly meshed grids at batch 100 to 10,000 (clang and MSVC −10 to −14%, GCC −3 to
−7%); heavily meshed grids change little.

Change 6 on the broad runs, vs the head without it (symmetric 3 passes, asymmetric 1 pass):

| | cases | MSVC | GCC 16 | clang 23 | clang-cl |
|---|---|---|---|---|---|
| **sym, all (excl. construction)** | 879 | −1.5% (±3.7) | −0.3% (±3.3) | −1.2% (±3.9) | −0.2% (±2.1) |
| Power flow | 525 | −2.1% (±4.2) | −0.5% (±3.3) | −1.5% (±4.2) | −0.3% (±2.1) |
| Short circuit | 133 | −2.2% (±2.8) | −0.1% (±4.4) | −1.9% (±4.0) | +0.2% (±2.7) |
| State estimation | 221 | +0.4% (±1.9) | +0.1% (±2.5) | +0.1% (±2.6) | −0.0% (±1.8) |
| **asym, all (excl. construction)** | 819 | +0.5% (±2.9) | +0.9% (±7.9) | +0.6% (±8.0) | +0.7% (±3.7) |

State estimation and all asymmetric calculations use block matrices, where change 6 is not compiled in; differences
there are code layout. The asymmetric single-pass hints (MSVC iterative current +1.3%, clang-cl lightly meshed +1.1%,
clang single scenario) disappeared in 2-pass confirm rounds. Also tried: one reciprocal per pivot in the scalar
factorization (instead of one division per L entry); slightly slower on every compiler (clang +1.5% ±4.6, others +0.4
to +0.5%), not included.

**Resolved items** from the confirm rounds:

- clang, symmetric power flow, iterative current, +2.9% (±0.7) vs #1770: caused by the store-forwarding stall above
  (it grew with batch size, on radial and lightly meshed grids only). Reverting only the scalar product to
  `std::complex` removed it (−2.6% ±4.2) but cost GCC +1.4% (±3.5); change 6 removes it on every compiler.
- GCC, asymmetric Newton-Raphson power flow, 10,000 nodes, radial, single scenario (+12% in single-pass runs): with 3
  passes −1.1% (single scenario) / −0.0% (batch 1). The earlier rounds were unpaired and inconsistent.
- clang-cl, symmetric short circuit, 100,000 nodes, +2.2% (±0.6) (lightly meshed grids +3 to +5%): code layout. The
  scalar code on this path is the same as in #1770 apart from the `subtract_dot` product, and reverting that product
  did not change it. With both heads built with `-falign-functions=64` (same 21 cases, 2 rounds of 2 passes each):
  short circuit −0.0% (±1.3), lightly meshed 0.0%; without, in the same session, +1.5% (±2.2), lightly meshed +2.7%.

**Open items** (small, not explained by a code change):

- Model construction at 10,000 nodes on the Windows builds (MSVC, clang-cl) is +5 to +15% slower in single-pass runs, but not
  with more passes or confirm rounds (clang-cl: +0.9%). The construction code is unchanged by this PR (only `#include
  <Eigen/Core>` lines removed; sparse/dense LU and block products are created lazily at the first calculation), so this
  is most likely code layout or allocation behaviour at a size threshold, not computation. The same pattern appears
  between #1770 and main, and again for change 6 alone, which does not touch construction at all (asymmetric, confirm
  round: MSVC +8.0% ±1.0, clang-cl +5.1% ±1.7; GCC −1.1%). A dedicated clang-cl run of these 6 cases (#1770 head vs
  this head, 2 rounds of 4 passes) shows no effect: +0.3% (±0.9), and +0.9% (±0.7) with 64-byte function alignment.
  So it depends on the run, not on the code.

Other single-pass hints (MSVC: all four; clang-cl model construction) disappeared in the confirm rounds.

**Final head.** The branch head with the CI fixes (`a8a168299`) was timed against the benchmarked head (59-case plan, 3
passes): within noise on GCC (sym −0.3% ±1.8, asym −1.1% ±2.1), clang (+0.6% / −0.7%) and clang-cl (−0.9% / −0.7%); MSVC
sym +1.8% (±1.8), asym −0.2% (±1.1). One MSVC row persists in the confirm round: symmetric power flow, 10,000 nodes,
+2.6% (±1.1). The diff in this path is only the `divide_unchecked` reciprocal and `std::abs` in asserts, and linear power
flow is affected too, so this is likely MSVC code layout (MSVC has no function-alignment switch).

**Multi-threaded** (PGM's own batch threading, 1 thread up to all cores; MSVC on 20 logical processors, GCC 16 on 16
vCPUs, pinned and unpinned): never slower than main beyond noise. At full load vs main, MSVC: Newton-Raphson PF asym
−47% (100 nodes) / −17% (10,000 nodes), sym −26% / −6%; SE Newton-Raphson −13%. GCC: −15% / −0.3% (asym, the most
memory-bound case: all versions run at memory speed there), sym −20% / −5%, SE Newton-Raphson −6%.

### Build time

vs #1770: MSVC 101 → 75 s (−26%), GCC 52 → 50 s, clang 79 → 75 s, clang-cl 84 → 78 s; vs main: MSVC −40%,
clang-cl −20%. Single builds, differences under ~10% are noise. Library size within 1%.

### Tests

MSVC Release and Debug (asserts on): C++ unit, validation, API and CLI tests 287/287 (ctest). With the CI fixes: GCC 16
(ASan/UBSan, LTO) and clang 23 (ASan/UBSan), all targets: 284/284. Branch head (change 6 and the dense LU test fix):
GCC 16 (ASan/UBSan, LTO, `-march=x86-64-v3`) and clang 23 (ASan/UBSan), all targets: 284/284. Full GCC / clang / macOS:
CI.
````
