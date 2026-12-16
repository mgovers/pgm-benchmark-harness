<!-- SPDX-FileCopyrightText: Martijn Govers <martygovers@hotmail.com>

SPDX-License-Identifier: MPL-2.0 -->

# Custom three-phase tensors: performance report

Branch `pgm/feature/custom-3ph-tensor` (`c2961ed36`; measured at `a4aaa165e`, the two later commits are clang-tidy
and comment fixes with identical test results), compared with `main` (`74c21acd2`). Status 2026-12-16; the long
asymmetric cases are still being measured.

## In short

- **Asymmetric calculations are faster** on every compiler, most on MSVC (−8 to −15%) and GCC (−3 to −8%).
- **Symmetric calculations are not slower** on any compiler or calculation type (−1.3 to 0.0% on average).
- Every regression signal of 1–3% we found and investigated was either fixed in the branch or shown not to come from
  the code (code layout or memory placement, below).
- No platform- or compiler-specific code. Results equal main to within rounding (ulp level).

## What changed

The three-phase values and tensors (`RealValue<asym>`, `ComplexTensor<asym>`, the 4x4 neutral tensor) no longer use
Eigen: they are small fixed-size types on `std::array` (`common/fixed_array.hpp`, `common/three_phase_tensor.hpp`)
with coefficient-wise arithmetic, `dot` for products and writable strided views for solver blocks. Eigen is still
used for the larger blocks and the dense LU factorisation, through a thin adapter (`common/eigen_adapters.hpp`).

Fixes found by benchmarking along the way (all compiler-neutral code):

| Problem | Compiler | Fix |
|---|---|---|
| `std::complex` `*` and `/` are C99 Annex G (NaN checks, `__muldc3` / `__divdc3` calls), blocking inlining | GCC, clang | textbook `multiply` and scaled `divide` |
| temporaries blocked vectorisation of the Schur update | GCC | in-place compound assignment |
| store-to-load forwarding stalls in the short-circuit output | GCC | build results in one initialisation |
| a lambda-built result stopped inlining of `cabs` | MSVC | construct in the member initialiser |

## Results

Mean % change per case (± SD across cases), branch vs main, corrected with an internal A/A control; negative =
faster. All staged campaigns: 892 symmetric cases per compiler (pf, se, sc; radial / meshed; 10 to 100,000 nodes;
single and batch up to 10,000 scenarios); asymmetric from the first pass over 819 asymmetric cases.

| | sym pf | sym sc | sym se | asym pf | asym sc | asym se |
|---|---|---|---|---|---|---|
| MSVC | −1.3% (±2.2) | −1.1% (±2.1) | −1.2% (±1.9) | −8.3% (±7.8) | −7.8% (±10.2) | −15.1% (±9.4) |
| GCC | −0.4% (±1.7) | −0.9% (±2.4) | −0.0% (±1.3) | −4.9% (±8.2) | −3.4% (±6.8) | −8.3% (±6.8) |
| clang | −0.6% (±1.8) | −0.3% (±1.7) | −0.3% (±1.5) | −0.2% (±8.2) | −2.9% (±10.1) | +0.4% (±4.5) |
| clang-cl | −0.5% (±1.7) | −0.3% (±2.0) | −0.5% (±1.9) | −1.4% (±6.0) | −2.5% (±5.2) | +0.4% (±3.2) |

## How it was measured

`pgmbench` (harness repo): release wheels of both commits in isolated environments; both builds (plus an A/A copy
of main) in separate worker processes pinned to one performance core at high priority; paired, interleaved
repetitions in random order; several breadth-first passes plus adaptive extra trials; each build rotated over three
byte-identical file copies. After every step a gate looks for any group of cases (per calculation type, size,
batch, topology, method) more than 1% slower at z ≥ 3; every hint gets a confirm round with five more passes, and
clears only if the 90% upper bound of the slowdown is below 2%.

## What looked like regressions but was not the code

- **Code layout** (clang-cl sym sc, MSVC sym pf n100000, clang sym pf; +1 to +3%): the hot functions are
  instruction-identical to main (normalised disassembly); only their position in the binary moved. Moving main's
  unchanged code by 32 bytes makes main 1.1% slower; with 64-byte function alignment the clang-cl difference
  disappears (+0.1%). Every rebuild re-rolls this; it is not caused by the branch.
- **Memory placement** (MSVC sym pf, 10,000 nodes, batch 100; +2 to +9% in some rounds, −0.3% in others): the
  calculation's time follows its page-fault count (correlation 0.85, ~0.9 µs per fault, 53k–95k faults per
  calculation, the same distribution for main and branch); separate processes running the *same* binary differ by
  ±5%. The update path is instruction-identical to main.
- These effects existed in earlier measurements too; they became visible because the gate tests averages over many
  cases against 1%, which is 5–10× more sensitive than per-case verdicts.

## Open

- **clang / clang-cl asymmetric SE Newton-Raphson: ~+1.5%**, also in earlier versions of the branch, while MSVC and
  GCC gain 8–15% there. Being investigated.
- Long asymmetric cases (passes 2–3, adaptive) still running.
- Not yet run: the full CI (clang-tidy 22, sanitizers, Python tests on all platforms, macOS / Apple clang).
- Separate follow-up, not part of this branch: MSVC keeps Eigen's generic complex multiply-add out of line in the
  sparse LU solver's Eigen blocks (~1/3 of asymmetric SE time); a fix from main is in progress.
