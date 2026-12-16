<!-- SPDX-FileCopyrightText: Martijn Govers <martygovers@hotmail.com>

SPDX-License-Identifier: MPL-2.0 -->

# Adversarial review: `pgm/feature/custom-3ph-tensor` (a4aaa165e vs main 74c21acd2)

Read-only review (no build, no tests), 2026-12-16. Focus: `fixed_array.hpp`, `three_phase_tensor.hpp`,
`eigen_adapters.hpp`, `block_matrix` / `sparse_lu_solver` changes, new tests. Paths relative to
`power_grid_model_c/power_grid_model/include/power_grid_model/`.

No platform/compiler-specific code found (no `#if`, `_MSC_VER`, pragmas, intrinsics, attributes); compilers are
only named in comments.

## Blockers: clang-tidy (`WarningsAsErrors: '*'`, not yet run on the branch)

Expected from the enabled check families; confirm with one clang-tidy run.

1. `three_phase_tensor.hpp:301-307` `add_diag(A&& x, ...)`: forwarding reference never forwarded
   (`cppcoreguidelines-missing-std-forward`; main had a NOLINT on the Eigen rvalue overload). Fix: NOLINTNEXTLINE,
   or two overloads (`A&` and `A&&` for views).
2. `fixed_array.hpp:357-359` `ArrayView`: raw pointer + user copy-assign without self-check
   (`bugprone-unhandled-self-assignment` / `cert-oop54-cpp`; actually safe since `assign` copies first); copy
   ctor/assign without move/dtor (`cppcoreguidelines-special-member-functions`). Fix: NOLINT with short reason +
   `ArrayView(ArrayView&&) = default; ~ArrayView() = default;`.
3. `fixed_array.hpp:244-261` `CommaInitializer`: reference member (`cppcoreguidelines-avoid-const-or-ref-data-members`),
   user dtor without copy/move. Fix: `ArrayOperations* target_`, `= delete` copy and move.
4. `fixed_array.hpp:123` CRTP `ArrayOperations`: implicit public ctor (`bugprone-crtp-constructor-accessibility`,
   clang-tidy >= 18). Fix: `private: constexpr ArrayOperations() = default; friend Derived;`.

## Should-fix

5. `fixed_array.hpp:323-331`: implicit `Array(A const&)` from any same-shape `array_like`, Eigen expressions
   included: `tensor = (P * M).array()` re-evaluates the product per coefficient. Fix:
   `explicit(!custom_array<A>)`, and `static_assert` in `operator=(A)` pointing to `assign_eigen`. Tests
   (`test_transformer.cpp:139,142`, `test_math_solver_common.hpp:179`) switch to direct-init.
6. `fixed_array.hpp:158-177` `update()`: scalar and owning-array branches are the same loop; merge via
   `coefficient()`:
   ```cpp
   template <class A, class F> constexpr Derived& update(A const& value, F f) {
       if constexpr (array_like<A> && !is_owning_array_v<A>) {
           return assign(transform(derived(), value, f)); // views may overlap
       } else {
           std::conditional_t<array_like<A>, A const&, A const> operand = value; // copy scalars: v /= v(0)
           for (int c = 0; c != Cols; ++c)
               for (int r = 0; r != Rows; ++r) (*this)(r, c) = f((*this)(r, c), coefficient(operand, r, c));
           return derived();
       }
   }
   ```
   Add `DiagonalTensor` to `is_owning_array_v` (or flip to `is_view_v`).
7. `fixed_array.hpp:145-154` `assign()`: always copies into a temporary, also from owning arrays that cannot
   overlap (`view = dot(...)` in NR Jacobian / LU blocks). Use the same owning/view split as `update`.
8. `fixed_array.hpp:279-292` `explicit Array(T const&)`: diagonal branch writes `(i, i)` for `i < Rows`, out of
   bounds when `Rows > Cols`. Add `requires(Cols == 1 || Rows == Cols)`.
9. `fixed_array.hpp:221` `mean()`: `sum() / T{double(size())}` is complex/complex division (`__divdc3` on
   GCC/clang). Use `sum() / static_cast<double>(size())` (ulp-level difference only).
10. `eigen_adapters.hpp`: likely dead overloads now that asym blocks go through custom views: Eigen-typed
    `is_normal` (l.47, hard-codes 3), `hermitian_transpose` (l.50), `add_diag` (l.53), `sum_val`, `mean_val`,
    `is_nan`, and possibly `using Eigen::arg/conj/imag/real` (l.16-19). Delete and compile; keep what fails. Real
    Eigen-path users: ILSE `SparseLUSolver` blocks (`dot`, `cabs`, `sum_row`, `max_val`).
11. `sparse_lu_solver.hpp:240` `eigen_array` now also accepts custom arrays: rename (`block_array`) or use
    `custom_array<T> || eigen_array<T>` at the use site.
12. Binary `transform` (`fixed_array.hpp:106-121`), `dot`, `diag_mult`, `vector_outer_product`,
    `hermitian_transpose`, `sum_row` use default-init + loop; unary `transform` uses member-init (MSVC inlining,
    `abdcfcf56`). Perf-sensitive: don't change blindly; state in the PR that it was left deliberately.

## Comments (short, no history/narrative)

13. `fixed_array.hpp:32-40` (multiply): `// Textbook complex product: std::complex operator* (GCC/Clang) adds an
    Annex G NaN check and __muldc3 call that blocks inlining.`
14. `fixed_array.hpp:49-59` (divide): `// Complex quotient scaled by s = max(|re|, |im|) of the divisor. NaN for a
    zero divisor or s < ~5.6e-308 (1/s overflows).`
15. `fixed_array.hpp:84-87` (transform): `// Result built in the member initialiser: keeps coefficients in
    registers and lets MSVC inline the kernel.`
16. `fixed_array.hpp:155-157`: `// Scalars (copied) and owning arrays cannot partially overlap *this: update in
    place. Views take the safe path.`
17. `eigen_adapters.hpp:72`, `:75-76`: one line each (`// evaluate once`, `// Eigen handles aliasing (also
    in-place permutations)`).
18. `test_three_phase_tensor.cpp:120-123`: `// Runtime only: clang cannot constant-evaluate libstdc++
    std::complex compound assignment (until P1383, C++26).`
19. `docs/advanced_documentation/core-design.md`: drop the last line about `assign_eigen` (implementation detail).

## Nits

20. `fixed_array.hpp:349`: `int(i % Rows)` -> `static_cast<Idx>`.
21. `three_phase_tensor.hpp:276, 281`: `pos_seq` / `inv` use `std::complex` `*` `/` directly; use
    `three_phase_tensor::multiply` / `divide` for consistency (cold code).
22. `fixed_array.hpp:396-420`: `operator==` returns `Array<bool>`, no `!=` (C++20 rewrite fails confusingly). Add
    `!=` or drop unused `< > <= >=`.
23. `eigen_adapters.hpp:57-68` `eigen_matrix`: hard-to-read `requires`; split into two overloads.
24. `block_matrix.hpp:11-12`: redundant include of `three_phase_tensor.hpp`.
25. `test_sparse_lu_solver.cpp` "Custom tensor solver boundary": split into subcases.
26. `check_constexpr_if_supported`: silently skips where unsupported; accept or document in one line.
27. `docs/summary-pgm-3ph-tensor.md` (`cb095dbef` row) says "Tagged `column_major` constructor"; code uses
    `transform_tag`.

## Numerics: no issues found

`inv()` cofactors/adjugate correct (Eigen's 3x3 scheme); `divide()` correct with documented range; `update()`
aliasing for `v /= v(0)` fixed; strided `ArrayView` offsets in `Block::get_val` correct for ColMajor storage.

## Verdict

Sound design, correct numerics; no correctness blocker. Main risk: clang-tidy warnings-as-errors (1-4), minutes
each. Then: explicit Eigen -> `Array` conversion (5), merge `update`/`assign` paths (6-7), delete dead Eigen
adapters (10). LLM-style comments (13-18) are the most visible style issue.
