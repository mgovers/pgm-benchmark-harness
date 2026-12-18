<!--
SPDX-FileCopyrightText: Martijn Govers <martygovers@hotmail.com>

SPDX-License-Identifier: MPL-2.0
-->

# PR descriptions, 18 December 2026

Copyable descriptions for the upstream PRs, refreshed with the broad night runs of 17–18 December. Supersedes the #2 and
no-Eigen parts of `pr-descriptions-2026-12-17.md`; PR #3 is superseded by no-Eigen and kept as a draft fallback.

All numbers: release wheels, [pgmbench](https://github.com/mgovers/pgm-benchmark-harness) (paired, interleaved, pinned
to one core, A/A control, 3 byte-identical build copies rotated); A/A-corrected geometric mean per case, ± = SD across
cases; negative = faster; model construction excluded. Each change is measured directly against its base.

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

**Broad asymmetric run** (the code this PR changes): 849 generated cases — power flow, state estimation and short
circuit; radial, lightly and heavily meshed grids of 10 to 100,000 nodes; single calculations and batches of up to several
thousand scenarios. 1 pass per case.

| | cases | MSVC | GCC 16 | clang 23 | clang-cl |
|---|---|---|---|---|---|
| **asym, all** | 849 | −9.5% (±10.4) | −5.4% (±8.0) | −0.5% (±8.6) | −0.3% (±5.1) |
| PF linear | 129 | −7.9% (±10.9) | −5.9% (±7.4) | −2.5% (±9.4) | −1.5% (±5.1) |
| PF linear current | 129 | −8.1% (±8.4) | −4.4% (±8.6) | +1.3% (±8.8) | +0.8% (±4.5) |
| PF iterative current | 116 | −6.3% (±8.9) | −2.1% (±6.7) | −0.3% (±8.5) | +0.2% (±5.6) |
| PF Newton-Raphson | 110 | −9.6% (±5.4) | −8.8% (±7.6) | −0.5% (±5.1) | −1.7% (±4.1) |
| SC IEC 60909 | 130 | −8.0% (±11.4) | −3.5% (±6.1) | −2.9% (±10.5) | −2.6% (±5.8) |
| SE iterative linear | 103 | −9.1% (±5.0) | −2.9% (±4.3) | +0.3% (±4.7) | −0.3% (±2.8) |
| SE Newton-Raphson | 102 | −21.0% (±9.3) | −12.4% (±6.8) | +1.4% (±3.4) | +2.9% (±2.9) |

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

MSVC: C++ unit, validation, API and CLI tests 287/287 (ctest `msvc-release`). Three-phase tensor tests on GCC 16 and
clang 23 pass. Full GCC / clang: CI.
````

---

## PR #4 (no-Eigen, on top of PR #2)

````markdown
## Remove Eigen: fixed-size dense LU and solver blocks on the custom arrays

Depends on #<PR 2>: builds on it and removes Eigen from power-grid-model entirely: no Eigen include and no Eigen
dependency in the build.

### Change

1. Generalise the fixed-size `Array` (#<PR 2>) from 3-phase tensors to all solver blocks.
2. Dense full-pivoting LU on fixed-size arrays (`math_solver/dense_lu_factor.hpp`), following Eigen's `FullPivLU`
   (MPL-2.0, attributed in the file); pivot ties broken on the first maximum in column-major order, as Eigen.
3. Sparse LU solver and solver blocks ported; Eigen and `eigen_adapters.hpp` removed.
4. Dense LU and block kernels written so they vectorise at -O2 (column-wise rank-1 updates, unrolled fixed sizes).
5. Right-upper triangular solve multiplies by the reciprocal of the diagonal. Precondition, stated in an
   `assert(is_normal(...))`: `factorize_block_in_place` already throws `SparseMatrixError` unless every U diagonal entry
   is normal, so the reciprocal (`divide_unchecked`, new one-line `double` overload) is finite.

C++23, concepts / ranges, `IdxRange`; no platform- or compiler-specific code. Results differ from main at ulp level.

### Performance

**Broad asymmetric run**, same 849 cases as #<PR 2>; 1 pass (MSVC 208 and GCC 782 cases with a second pass).

vs #<PR 2>:

| | cases | MSVC | GCC 16 | clang 23 | clang-cl |
|---|---|---|---|---|---|
| **asym, all** | 849 | −11.4% (±14.0) | −19.0% (±20.7) | −8.2% (±14.0) | −2.0% (±7.1) |
| PF linear | 129 | −8.8% (±7.2) | −20.9% (±15.4) | −3.0% (±10.9) | −0.6% (±2.9) |
| PF linear current | 129 | −4.2% (±3.8) | −14.4% (±11.1) | −1.0% (±7.2) | −0.2% (±2.7) |
| PF iterative current | 116 | −8.0% (±7.5) | −26.3% (±21.5) | −3.6% (±9.1) | −1.7% (±4.6) |
| PF Newton-Raphson | 110 | −28.9% (±17.3) | −2.5% (±5.1) | −19.3% (±11.5) | −5.3% (±7.9) |
| SC IEC 60909 | 130 | −10.9% (±8.9) | −25.1% (±21.2) | −4.2% (±9.4) | −1.1% (±3.2) |
| SE iterative linear | 103 | −18.5% (±13.8) | −33.9% (±21.8) | −5.5% (±5.6) | −3.0% (±5.2) |
| SE Newton-Raphson | 102 | −2.6% (±4.8) | −10.6% (±14.3) | −25.1% (±13.7) | −3.6% (±15.4) |

vs main (#<PR 2> + this, composed per case):

| | cases | MSVC | GCC 16 | clang 23 | clang-cl |
|---|---|---|---|---|---|
| **asym, all** | 849 | −19.8% (±18.3) | −23.4% (±22.2) | −8.7% (±16.7) | −2.2% (±9.5) |
| PF linear | 129 | −16.0% (±15.0) | −25.6% (±20.2) | −5.5% (±16.1) | −2.1% (±5.9) |
| PF linear current | 129 | −11.9% (±10.6) | −18.1% (±16.9) | +0.4% (±13.1) | +0.6% (±5.5) |
| PF iterative current | 116 | −13.8% (±13.0) | −27.9% (±24.1) | −3.8% (±13.3) | −1.5% (±8.5) |
| PF Newton-Raphson | 110 | −35.7% (±22.3) | −11.1% (±9.6) | −19.7% (±12.5) | −6.9% (±9.6) |
| SC IEC 60909 | 130 | −18.0% (±15.8) | −27.7% (±24.3) | −7.0% (±15.9) | −3.7% (±7.1) |
| SE iterative linear | 103 | −25.9% (±15.2) | −35.8% (±23.8) | −5.2% (±7.0) | −3.3% (±5.9) |
| SE Newton-Raphson | 102 | −23.0% (±7.2) | −21.7% (±11.5) | −24.1% (±14.6) | −0.8% (±16.9) |

No method is slower than #<PR 2> on average; vs main the largest is +0.6% (clang-cl PF linear current, noise). Per case, with a second trial (MSVC, GCC), two cases are confirmed
slower than #<PR 2>, both Newton-Raphson power flow on a large grid with a single scenario, on GCC: +7.5% (100,000
nodes) and +11.8% (10,000 nodes). On clang and clang-cl only one trial per case was run.

**Symmetric** (56-case plan, 9 passes) vs #<PR 2>: MSVC −5.9% (±9.3), GCC −5.2% (±10.3), clang −3.3% (±7.6),
clang-cl −1.9% (±2.7); Newton-Raphson PF −4.6 … −14.1%, SE iterative linear −4.0 … −27.8%; the other sym methods
within −0.6 … +3.1%.

**Multi-threaded** (PGM's own batch threading, 1 thread up to all cores; MSVC on 20 logical processors, GCC 16 on 16
vCPUs, pinned and unpinned): never slower than main beyond noise. At full load vs main, MSVC: Newton-Raphson PF asym
−47% (100 nodes) / −17% (10,000 nodes), sym −26% / −6%; SE Newton-Raphson −13%. GCC: −15% / −0.3% (asym, the most
memory-bound case: all versions run at memory speed there), sym −20% / −5%, SE Newton-Raphson −6%.

### Build time

vs #<PR 2>: MSVC 101 → 75 s (−26%), GCC 52 → 50 s, clang 79 → 75 s, clang-cl 84 → 78 s; vs main: MSVC −40%,
clang-cl −20%. Single builds, differences under ~10% are noise. Library size within 1%.

### Tests

MSVC Release and Debug (asserts on): C++ unit, validation, API and CLI tests 287/287 (ctest). Dense LU and tensor tests
on GCC 16 and clang 23 with asserts on. Full GCC / clang: CI.

The measured version is the branch before the review follow-up (item 5: the assert and `divide_unchecked` for the
one reciprocal per column); an explicit overflow check there measured within noise (±1%).
````
