<!--
SPDX-FileCopyrightText: Martijn Govers <martygovers@hotmail.com>

SPDX-License-Identifier: MPL-2.0
-->

# Overnight run 2026-12-16/17: PR #2, PR #3, `-wip`, no-Eigen

Change = time change of the candidate vs the baseline, A/A-corrected, mean over cases (± SD across cases);
negative = faster. All builds are fresh builds of the commits below, on the dedicated machine, one timing job at a time.

| name | commit | what |
|---|---|---|
| new main | `4dd439657` | upstream main, 2026-12-15 |
| PR #2 head | `20f848100` | custom 3-phase tensors (review fixes + main merged) |
| `-wip` | `10d6748` | PR #2 + `divide` fix + review fixes on that |
| PR #3 on PR #2 | `e7ba5c9bc` | PR #3 (`451e88d70`, `8c399d8`) cherry-picked onto `20f848100` (`pgm/experiment/pr3-on-final`) |
| no-Eigen v1 | `dbd5a74` | `pgm/experiment/no-eigen`, first version |
| no-Eigen v2 | `052b10041` | `85665679c` (-O2 vectorising LU/kernels) + MSVC capture fix; same code as `793980463` |

Plans: `pmaddr` = 59 medium cases, sym and asym (n 1000/10000, radial/light, batch single/10), `pmadd-symr` = 56 sym cases; both
9 passes with copy rotation (3 file copies per build). `asymr` = the staged asym plan (849 usable cases), pass 1 only.

## PR #2 head vs new main

| | MSVC | GCC | clang | clang-cl |
|---|---|---|---|---|
| asym rows (pmaddr) | -4.8% (±6.9) | -5.3% (±4.9) | +0.7% (±3.0) | +0.4% (±2.0) |
| asym SE newton_raphson | -24.7% | -15.4% | +0.6% | +1.8% |
| asym PF newton_raphson | -10.1% | -9.8% | +1.3% | -2.5% |
| sym plan (pmadd-symr) | -0.3% (±1.6) | -0.7% (±1.9) | +0.2% (±1.6) | -0.2% (±1.7) |
| broad asym (849 cases, 1 pass) | -7.3% (±9.8) | | | |

- Broad MSVC by calc: PF -5.6%, SC -7.9%, SE -14.2%.
- A gate hint on model construction (asym SC/SE init, n=10000, +14% in the single broad pass) did not confirm:
  5 passes on those 6 cases give +0.9% (±0.8) on MSVC, +2.1% (±3.0) on GCC (raw -0.4%).
- clang asym PF iterative_current +6.1% (±0.3) is 2 small cases (n=1000, single); the staged run over 116 such
  cases gave -1.1%.

## PR #3 on top of PR #2 head (vs PR #2 head)

| | MSVC | GCC | clang | clang-cl |
|---|---|---|---|---|
| asym rows (pmaddr) | -0.5% (±3.0) | -1.0% (±2.6) | -0.6% (±3.0) | -0.3% (±2.8) |
| asym SE newton_raphson | -6.4% | -6.6% | -8.5% | -6.6% |
| asym SE iterative_linear | -5.8% | -1.0% | -0.5% | +1.2% |
| asym PF newton_raphson | -1.9% | -2.6% | -1.0% | -2.5% |
| sym rows (pmaddr) | +1.3% (±2.2) | -0.7% (±1.5) | +1.1% (±2.1) | +0.9% (±2.3) |

The NRSE gain of PR #3 holds on the new base on all four compilers. The asym totals of the first 3-pass run without copy
rotation (-2.5 / -1.1 / -0.5 / -3.4%) were partly a file-copy offset; with rotation they are about -0.5%.

## `-wip` vs PR #2 head

| | MSVC | GCC | clang | clang-cl |
|---|---|---|---|---|
| asym rows (pmaddr) | -0.4% (±2.7) | -0.6% (±1.3) | -1.4% (±1.5) | +0.1% (±1.7) |
| sym rows (pmaddr) | +1.4% (±1.8) | -0.6% (±1.8) | +0.2% (±2.2) | +1.0% (±1.6) |

No regression in the totals from the `divide` changes; model construction unchanged (+0.0% (±1.6) on MSVC).
Small rows to keep an eye on: MSVC asym PF NR +3.5% and asym SE NR +1.8% (2 cases each), against -3.3% on asym PF
iterative_current.

## No-Eigen vs PR #2 head

v1 (`dbd5a74`) was faster on linear/iterative solvers but slower on Newton-Raphson (same iteration counts):
asym SE NR MSVC +17%, GCC +31%, clang-cl +15%; asym PF NR GCC +25%. Cause (cloud session): at -O2 GCC/MSVC ran
the dense LU on 6x6/12x12 blocks element by element. v2 unrolls at compile time and works on whole columns.

v2 (`052b10041`):

| | MSVC | GCC | clang | clang-cl |
|---|---|---|---|---|
| asym rows (pmaddr) | -9.7% (±8.7) | -19.7% (±10.8) | -6.5% (±6.9) | -1.4% (±3.3) |
| sym plan (pmadd-symr) | -5.9% (±9.3) | -5.2% (±10.3) | -3.3% (±7.6) | -1.9% (±2.7) |
| asym SE iterative_linear | -14.0% | -34.7% | -3.8% | -1.7% |
| asym SE newton_raphson | +0.6% | -5.7% | -24.0% | +2.3% |
| asym PF newton_raphson | -32.6% | +0.5% | -17.5% | -2.4% |
| sym SE iterative_linear | -15.5% | -27.8% | -4.0% | -5.4% |
| sym SE newton_raphson | -17.5% | +0.5% | -13.4% | -2.0% |
| broad asym (up to 849 cases, 1 pass) | -10.8% (±11.7) | -17.0% (±16.3) | -7.3% (±12.1), 809 cases | -2.3% (±7.2), 824 cases |

- Broad by calc: MSVC PF -12.6%, SC -11.8%, SE -11.3%; GCC PF -14.8%, SC -20.7%, SE -19.4%. No gate hints on GCC.
- Broad clang: PF -5.9%, SC -3.9%, SE -12.7%; NRPF -19.5%, NRSE -24.7%; no gate hints.
- Broad clang-cl: PF -2.3%, SC -2.7%, SE -2.0%; NRPF -5.0%, NRSE -1.7%.
- Broad asym SE NR: MSVC -1.5%, GCC -9.6%; asym PF NR: MSVC -26.8%, GCC -2.1%.
- Remaining gap: asym SE NR on MSVC/clang-cl gains nothing, where PR #3 gives -8%. Sent to the cloud session.
- Small: sym PF linear/iterative_current +1..3% on MSVC/clang (scalar path, likely layout).
- Model construction (same 6 init cases as above, 5 passes): MSVC +1.0% (±2.3), GCC -0.6% (±2.1): no change; the
  +10% gate hint of the single broad MSVC pass did not confirm. The same 6 init cases are flagged (+10..+14%) in
  every broad pass-1 run (PR #2 MSVC, no-Eigen MSVC and clang-cl) and never confirm with 5 passes: likely a pass-1
  artefact of the harness for model-construction cases (to look into).

## Open

- PR #3: rebase onto `20f848100` (the cherry-pick applies cleanly; `8c399d8` carries the dispatch).
- `-wip`: apply and sign onto PR #2.
- No-Eigen: MSVC unit tests (CI / by hand), NRSE gap on MSVC/clang-cl, `pgm-build-deps` still ships Eigen.
