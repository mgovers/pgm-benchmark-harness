<!--
SPDX-FileCopyrightText: Martijn Govers <martygovers@hotmail.com>

SPDX-License-Identifier: MPL-2.0
-->

# PR descriptions, 17 December 2026

Three copyable descriptions. All numbers: release wheels, [pgmbench](https://github.com/mgovers/pgm-benchmark-harness)
(paired, interleaved, pinned to one core, A/A control, 3 byte-identical build copies rotated), 9 passes; A/A-corrected
geometric mean per case, ± = SD across cases; negative = faster. Each change is measured directly against its base.

---

## PR #2: Custom fixed-size three-phase tensors instead of Eigen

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

### Performance vs main

**Asymmetric (the code this PR changes)** — 59-case plan (pf / se / sc, radial and lightly meshed, n1000 / n10000,
single and batch 10), 24 asym cases:

| | cases | MSVC | GCC 16 | clang 23 | clang-cl |
|---|---|---|---|---|---|
| **asym, all** | 24 | −4.8% (±6.9) | −5.3% (±4.9) | +0.7% (±3.0) | +0.4% (±2.0) |
| PF linear | 5 | −3.2% (±1.3) | −6.9% (±1.6) | +0.4% (±1.7) | +0.3% (±1.8) |
| PF linear current | 5 | −1.0% (±2.0) | −3.8% (±4.3) | +2.7% (±3.3) | +1.5% (±1.4) |
| PF iterative current | 2 | +1.1% (±0.7) | +0.2% (±0.6) | +6.1% (±0.3)¹ | +1.6% (±1.5) |
| PF Newton-Raphson | 2 | −10.1% (±2.1) | −9.8% (±2.6) | +1.3% (±0.1) | −2.5% (±0.4) |
| SC IEC 60909 | 6 | −2.2% (±1.6) | −3.0% (±3.7) | −2.3% (±1.5) | −0.6% (±2.4) |
| SE iterative linear | 2 | −7.0% (±1.8) | −2.5% (±2.9) | −1.0% (±0.0) | +0.9% (±0.8) |
| SE Newton-Raphson | 2 | −24.7% (±2.0) | −15.4% (±1.2) | +0.6% (±1.4) | +1.8% (±0.2) |

¹ 2 small cases; a staged run over 116 asym PF iterative-current cases on clang gave −1.1%.

**Broad asym run, MSVC** (819 cases, 1 pass, model construction excluded): **−7.7% (±9.6)**; PF Newton-Raphson
−9.4%, SC −7.4%, SE iterative linear −6.5%, SE Newton-Raphson −20.9%.

**Symmetric** (code unchanged): dedicated 56-case plan, 9 passes: MSVC −0.3% (±1.6), GCC −0.7% (±1.9),
clang +0.2% (±1.6), clang-cl −0.2% (±1.7). Noise.

The fast-complex-division commits on top of the measured head were measured separately against it: asym −0.4 /
−0.6 / −1.4 / +0.1% (MSVC / GCC / clang / clang-cl), sym within noise. The 1e308 fix and the single-test finite
check add 2 multiplies per division and remove one compare on clang; not timed separately (codegen compared on
GCC 16 / clang 23).

### Build time

One release wheel build per compiler (configure, compile, LTO link); single builds, differences under ~10% are noise:
MSVC 124 → 101 s (−19%), GCC 57 → 52 s, clang 84 → 79 s, clang-cl 97 → 84 s (−13%). Library size within 1%.

### Tests

MSVC: C++ unit, validation, API and CLI tests 287/287 (ctest `msvc-release`), run on the no-Eigen branch, which
contains this PR's head unchanged. Three-phase tensor tests on GCC 16 and clang 23 pass (233/233, before the 1e308
fix). Full GCC / clang: CI.
````

---

## PR #3: Sparse LU solver: block products without Eigen's generic `pmadd`

````markdown
## Sparse LU solver: block products without Eigen's generic `pmadd`

Eigen computes small fixed-size block products (the 6×6 / 2×2 iterative-linear-SE gain blocks and the
Newton-Raphson blocks) with its coefficient-based product, which accumulates through `Eigen::internal::pmadd`. For
`std::complex<double>` without FMA that is Eigen's generic `pmadd`, which MSVC keeps out of line: a function call per
complex multiply-add (134 calls in the DLL, 54 in `SparseLUSolver`; ~33% of asym SE time).

### Change

`math_solver/sparse_lu_solver.hpp` only: `subtract_dot(result, lhs, rhs)` computes `result -= dot(lhs, rhs)` for the
Schur-complement update, forward / backward substitution and the residual.

- Real blocks: summed per column with Eigen's (inlined) packet operations.
- Complex blocks: each coefficient summed in plain `double` real and imaginary parts (a per-column Eigen form is
  12–23% slower on GCC: store-to-load forwarding fails on the two 8-byte halves).
- Custom three-phase tensors (PR #2) keep their own inlined `dot`.

No platform-specific code; Eigen is not patched. Results differ from main at ulp level.

### Performance vs PR #2

59-case plan, 9 passes:

| | cases | MSVC | GCC 16 | clang 23 | clang-cl |
|---|---|---|---|---|---|
| **asym, all** | 24 | −0.5% (±3.0) | −1.0% (±2.6) | −0.6% (±3.0) | −0.3% (±2.8) |
| asym SE Newton-Raphson | 2 | −6.4% (±1.9) | −6.6% (±3.0) | −8.5% (±2.1) | −6.6% (±1.2) |
| asym SE iterative linear | 2 | −5.8% (±0.8) | −1.0% (±2.2) | −0.5% (±0.7) | +1.2% (±0.2) |
| asym PF Newton-Raphson | 2 | −1.9% (±0.3) | −2.6% (±2.1) | −1.0% (±1.1) | −2.5% (±0.4) |
| **sym, all** | 35 | +1.3% (±2.2) | −0.7% (±1.5) | +1.1% (±2.1) | +0.9% (±2.3) |
| sym SE iterative linear | 3 | −2.4% (±2.2) | +0.4% (±0.2) | +0.7% (±1.0) | −2.0% (±1.5) |

Other rows within ±2% (noise). Together with PR #2, asym SE Newton-Raphson vs main: MSVC −29.5%, GCC −21.0%,
clang −8.0%, clang-cl −5.0% (the only change that is faster on all four compilers there). Sym PF and SC use scalar
LU entries, so their code is unchanged; the sym "all" row is within noise.

Earlier 3-pass runs without build-copy rotation showed −2.5 / −3.4% totals; copy rotation removed a file-copy offset,
the numbers above are the corrected ones.

### Build time

MSVC 101 → 98 s, GCC 52 → 51 s, clang 79 → 76 s, clang-cl 84 → 88 s (single builds: noise).

### Tests

C++ unit, validation and API tests pass on GCC 16 and clang 23; MSVC math-solver tests pass. Not yet rebuilt after
the rebase onto the current PR #2 head.
````

---

## no-Eigen (new PR, on top of PR #2)

````markdown
## Remove Eigen: fixed-size dense LU and solver blocks on the custom arrays

Builds on PR #2 and removes Eigen from power-grid-model entirely: no Eigen include and no Eigen dependency in the
build. It rewrites the code PR #3 changes, so it replaces PR #3 rather than building on it.

### Change

1. Stage 1: generalise the fixed-size `Array` (PR #2) from 3-phase tensors to all solver blocks.
2. Stage 2: dense full-pivoting LU on fixed-size arrays (`math_solver/dense_lu_factor.hpp`), pivot ties broken on the
   first maximum in column-major order, as Eigen.
3. Stage 3: sparse LU solver and solver blocks ported; Eigen and `eigen_adapters.hpp` removed.
4. Dense LU and block kernels written so they vectorise at -O2 (column-wise rank-1 updates, unrolled fixed sizes).

C++23, concepts / ranges, `IdxRange`; no platform- or compiler-specific code. Results differ from main at ulp level.

### Performance vs PR #2

**59-case plan**, 9 passes:

| | cases | MSVC | GCC 16 | clang 23 | clang-cl |
|---|---|---|---|---|---|
| **asym, all** | 24 | −9.7% (±8.7) | −19.7% (±10.8) | −6.5% (±6.9) | −1.4% (±3.3) |
| asym PF linear | 5 | −8.2% (±5.5) | −21.9% (±7.0) | −3.1% (±2.4) | −3.3% (±3.0) |
| asym PF Newton-Raphson | 2 | −32.6% (±3.8) | +0.5% (±0.8) | −17.5% (±0.8) | −2.4% (±2.6) |
| asym SC IEC 60909 | 6 | −9.3% (±6.4) | −23.4% (±10.6) | −4.4% (±2.4) | −2.1% (±4.0) |
| asym SE iterative linear | 2 | −14.0% (±1.0) | −34.7% (±0.9) | −3.8% (±1.9) | −1.7% (±0.4) |
| asym SE Newton-Raphson | 2 | +0.6% (±0.6) | −5.7% (±2.8) | −24.0% (±1.6) | +2.3% (±4.2) |

**Symmetric plan** (56 cases, 9 passes):

| | cases | MSVC | GCC 16 | clang 23 | clang-cl |
|---|---|---|---|---|---|
| **sym, all** | 56 | −5.9% (±9.3) | −5.2% (±10.3) | −3.3% (±7.6) | −1.9% (±2.7) |
| sym PF Newton-Raphson | 8 | −14.1% (±6.5) | −8.5% (±4.0) | −13.9% (±5.6) | −4.6% (±2.5) |
| sym SE iterative linear | 8 | −15.5% (±5.0) | −27.8% (±6.7) | −4.0% (±1.6) | −5.4% (±1.4) |
| sym SE Newton-Raphson | 8 | −17.5% (±2.6) | +0.5% (±1.3) | −13.4% (±2.1) | −2.0% (±1.9) |
| sym PF linear / linear current / iterative current, SC | 32 | −0.6 … +1.9% | −0.5 … +0.5% | +1.0 … +3.1% | −0.6 … +0.2% |

**Broad asym run** (staged plan, 1 pass, model construction excluded; 794–849 cases):
MSVC −11.3% (±11.6), GCC −17.6% (±16.0), clang −7.7% (±12.0), clang-cl −2.5% (±7.2).
Weakest spot: asym SE Newton-Raphson on MSVC (−1.5%) and clang-cl (−1.7%), where PR #3 alone gives about −6.5%;
GCC and clang gain −9.6% / −24.7% there.

**Combined vs main** (PR #2 + this, composed per case): asym MSVC −14.1%, GCC −24.1%, clang −5.9%, clang-cl −1.0%;
sym MSVC −6.2%, GCC −5.9%; broad asym MSVC −17.2%.

### Build time

vs PR #2: MSVC 101 → 75 s (−26%), GCC 52 → 50 s, clang 79 → 75 s, clang-cl 84 → 78 s; vs main: MSVC −40%,
clang-cl −20%. Single builds, differences under ~10% are noise. Library size within 1%.

### Tests

MSVC: C++ unit, validation, API and CLI tests 287/287 (ctest `msvc-release`). GCC / clang: CI.

The measured version is the branch before the rebase onto the current PR #2 head; the code changes since are the
division fixes of PR #2 only.
````
