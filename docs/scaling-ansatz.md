<!-- SPDX-FileCopyrightText: Martijn Govers <martygovers@hotmail.com>

SPDX-License-Identifier: MPL-2.0 -->

# Analytical scaling ansatz for PGM runtimes

Purpose: a cost model for the calculations timed by this harness, derived from how power-grid-model (PGM)
works, to (a) choose the fit basis in `src/pgmbench/analysis/scaling.py`, (b) interpret fitted coefficients,
and (c) state predictions (exponents, asym/sym ratios, branch/main ratios) that the benchmark data can confirm or
refute. It is an ansatz, not a derivation of exact constants. Code references are to the PGM C++ core
(`power_grid_model_c/power_grid_model/include/power_grid_model/`).

---

## 1. Notation

| symbol | meaning |
|---|---|
| $n$ | number of nodes (= math buses; one connected component, node 0 is the source hub) |
| $m$ | number of lines (edges); $k = m-(n-1)$ extra (mesh) edges, i.e. independent cycles |
| $n_c, m_c$ | nodes/edges of the *cyclic part* (nodes on a cycle or between the source and a cycle), the only part that is re-ordered |
| $F$ | number of fill-in edges (symmetric pairs) produced by the elimination ordering |
| $d_k$ | number of off-diagonal non-zeros in row $k$ of $U$ = degree of pivot $k$ in the elimination graph |
| $\mathrm{nnz}_Y = n + 2m$, $\;\mathrm{nnz}_{LU} = n + 2(m+F)$ | block non-zeros of $Y$ and of $L+U$ (PGM stores fill-ins in the structure) |
| $W = \sum_k d_k^2$ | factorization work in block operations |
| $Z = \mathrm{nnz}_{LU}$ | forward/backward substitution work in block operations |
| $\Omega$ | cost of the minimum-degree ordering itself |
| $s \in \{1,3\}$ | phase block size (sym / asym) |
| $\delta = c_m s$ | scalar rows per matrix block; $c_m$ = 1 (linear, iterative_current, sc: complex), 2 (newton_raphson pf: real; iterative_linear se: complex), 4 (newton_raphson se: real) |
| $\kappa$ | cost of one scalar multiply-add: 1 real, $\approx 4$ complex |
| $\gamma_3 = \kappa\delta^3$, $\gamma_2 = \kappa\delta^2$ | cost of a block-block update / block-vector update |
| $b$ | batch size (scenarios); `single` = one calculation without update data |
| $I$ | iterations per scenario; $I_f, I_s$ = factorizations / solves per scenario |
| $u$ | number of updated components per scenario ($\approx n$ for pf loads and se sensors, $1$ for sc faults) |

Block sizes in PGM (from the solver headers): linear / iterative_current / sc use `ComplexTensor<sym>`
($1\times1$ / $3\times3$ complex); newton_raphson pf `Block<double,sym,true,2>` ($2\times2$ / $6\times6$ real);
iterative_linear se `Block<DoubleComplex,sym,true,2>` ($2\times2$ / $6\times6$ complex); newton_raphson se
`Block<double,sym,true,4>` ($4\times4$ / $12\times12$ real). In every method asym triples $\delta$, so
$\gamma_3^{a}/\gamma_3^{s} = 27$ and $\gamma_2^{a}/\gamma_2^{s} = 9$ in flops.

---

## 2. Per-phase cost model

What the harness times (see `worker/main.py`):

* `init` = `PowerGridModel(input)`: component construction only.
* `single`: first calculation = topology + ordering + Y-bus + solver construction + one solve.
* batch, wall time: `cache_calculate` (topology, ordering, Y-bus, solver, **one** iteration with
  `max_iter=1`), then `b` scenarios on a copied model. Core metric 1200 (`total_batch_calculation_in_thread`)
  covers only the per-thread part (copy model + scenarios), **not** the cache step. `threading=-1`: one thread.

### 2.1 Phases

| phase | when | cost |
|---|---|---|
| P0 input / component construction | `init` | $C_0 = i_0 + i_1(n + m + n_{\text{appl}} + n_{\text{sens}})$ (hash map `ID → Idx2D`: $O(1)$ expected per insert; vector growth is amortized $O(1)$, so no $\log$) |
| P1 math topology: DFS + cyclic-part extraction | first calc (cached) | $O(n+m)$ |
| P1' minimum-degree ordering of the cyclic part | first calc (cached) | $\Omega$, see 2.2 |
| P2 Y-bus structure (counting sort) + parameters | first calc; parameters again only if they change | $y_0 + y_1(n+m+F) + y_2\, m\,\tau$, $\tau$ = cost of branch-parameter tensor arithmetic ($\propto s^2$..$s^3$) |
| P3 solver construction (buffers of size $\mathrm{nnz}_{LU}\delta^2$) | first calc | $O(\mathrm{nnz}_{LU}\,\delta^2)$ |
| P4 update + restore | per scenario | $O(u)$ |
| P5 prepare input (injections, measured values) | per scenario | $O(n)$, SE also $O(n_{\text{sens}})$ and the observability check $O(n+m)$ |
| P6 math | per scenario | method-specific, 2.3 |
| P7 output (node only) | per scenario | $O(n\,s)$ |
| copy model | once per thread (batch) | $O(n+m+\mathrm{nnz}_{LU}\delta^2)$ |

### 2.2 The ordering $\Omega$ (as implemented)

`topology.hpp::reorder_node` keeps the DFS order for the non-cyclic part (leaves first: a tree needs no
ordering and produces no fill) and runs `minimum_degree_ordering` (`sparse_ordering.hpp`) only on the cyclic
part, and only if $n_c\ge4$. That implementation is a textbook-naive MD without a quotient graph:

* explicit fill edges in `std::map<Idx, IdxVector>`; degrees in `std::map<deg, std::set<Idx>>` ($\log n_c$ per update);
* per pivot $u$ with $d_u$ neighbours: copy and sort every neighbour's adjacency (indistinguishable-node test),
  $\sum_{v\in N(u)} |N(v)|\log|N(v)|$; build the neighbour clique and test each of the $d_u^2$ pairs with a
  linear `find` in an adjacency list, $\sim d_u^2\,\bar d$; `std::erase` in each neighbour's list, $\sum_v |N(v)|$.

Hence

$$\Omega \;\approx\; \sum_k \Big[\, d_k^2\,\bar d_k + \sum_{v\in N(k)} |N(v)|\,(1+\log|N(v)|) \Big] + n_c\log n_c ,$$

which has two consequences: (i) $\Omega$ grows like $\sum d^3$, i.e. faster than the numeric factorization $W$;
(ii) a **single high-degree vertex** $h$ that is a neighbour of many pivots costs
$\Omega \gtrsim (\#\text{pivots adjacent to } h)\cdot \deg h \log \deg h$, which is quadratic in $n$ if both
factors are $\propto n$. Section 3 shows that this is exactly the `light` situation.

### 2.3 Math phase per method

Per factorization $C_f = f_0 + \gamma_3 W + \text{(index overhead)}\propto W$; per solve $C_s = \gamma_2 Z$;
per assembly $C_a \propto \mathrm{nnz}_Y\,\gamma_2$ (Jacobian/gain from $Y$ and measurements).
The Schur update (`sparse_lu_solver.hpp`) visits exactly the structural $(l,u)$ pairs of each pivot and finds
the target entry by a monotone search in the target row, so its cost is $\Theta(W)$ block ops plus a comparable
index-walking term.

| method | factorizations $I_f$ per scenario | solves $I_s$ | per-scenario math cost |
|---|---|---|---|
| pf linear | 1 | 1 | $C_a + C_f + C_s$ |
| pf iterative_current | **0** (factorized once in `cache_calculate`/first calc, reused: loads do not change $Y$) | $I$ | $I\,(r_1 n\,s^2 + C_s)$ |
| pf newton_raphson | $I$ | $I$ | $I\,(C_a + C_f + C_s)$ |
| se iterative_linear | 1 (gain matrix is $u$-independent) | $I$ | $C_a + C_f + I\,(r_1 n_{\text{sens}} + C_s)$ |
| se newton_raphson | $I$ | $I$ | $I\,(C_a + C_f + C_s)$ |
| sc | 1 (fault location changes the matrix) | 1 | $C_a + C_f + C_s$ |

$I$ is $\approx 2$–$5$ and nearly size-independent for Newton–Raphson; for the fixed-point methods
$I \approx \log(\varepsilon)/\log\rho$ with contraction factor $\rho$ growing with loading. In `gridgen` the
total load is capped at 5 MW for $n \gtrsim 250$, so per-feeder loading *decreases* with $n$ in radial/light
(fixed feeder length 20) and grows only weakly ($\sim\log n$ spreading resistance) in the lattice. Use the
measured iteration counts (`max_iter`, event 3252/3253) as a covariate rather than absorbing $I(n)$ into
exponents.

### 2.4 Assembled time

$$
T_{\text{init}}(n) = C_0(n), \qquad
T_{\text{single}}(n) = S_{\text{topo}}(n) + P_1(n),
$$
$$
T_{\text{batch}}^{\text{wall}}(n,b) = \underbrace{S_{\text{topo}}(n) + P_{1\text{-iter}}(n)}_{\texttt{cache\_calculate}} + C_{\text{copy}}(n) + b\,P(n),
\qquad
T_{\text{batch}}^{\text{core}}(n,b) = C_{\text{copy}}(n) + b\,P(n),
$$

with $S_{\text{topo}} = \mathrm{P1}+\Omega+\mathrm{P2}+\mathrm{P3}$ and the per-scenario cost

$$
P(n) = p_0 + p_1\,u + p_2\,n\,s^{\alpha} + I_f\,\gamma_3\,W(n) + I_s\,\gamma_2\,Z(n) + I\,C_a(n).
$$

$p_0$ is a genuine per-scenario constant (dataset indexing, update bookkeeping, exception slots), not
negligible at $n\le 100$.

---

## 3. Fill-in for the generated topologies

The numbers below come from a structural replica of PGM's cyclic-part selection and
`minimum_degree_ordering` applied to the exact `gridgen._topology` graphs (Python, scratch script, not part of
the repo; no PGM timings). Vertex ids equal node indices, as in PGM, so MD tie-breaking (smallest degree, then
smallest id) is reproduced; DFS neighbour order and the supervariable accounting of $W$ are approximations.

### 3.1 `radial` (trees)

Feeders of 20 nodes on the hub; $m=n-1$, $k=0$. No back edges ⇒ $n_c=0$, no MD call, DFS leaves-first order
⇒ every pivot has $d_k=1$:

$$F=0,\quad W=n-1,\quad Z=3n-2,\quad \Omega=0 .$$

All phases are linear. Expected: $T = a + b\,n$ in every phase; no superlinear term may be fitted.

### 3.2 `light` (local 4-cycles on feeders)

$k=\mathrm{round}(0.03n)$ ties $s\to s+3$ inside a feeder (start depth $\le 16$). A feeder has $\ge1$ tie with
probability $1-(1-0.035)^{17}\approx0.46$, so the hub has degree $\approx 0.46\cdot n/20 \approx 0.023\,n$ in
the cyclic graph; the cyclic part is hub + the paths hub→deepest tie of those feeders.

| $n$ | $k$ | $n_c$ | $F$ | $W$ | max $d$ | $\Omega$ (elem. ops) | $\Omega/n^2$ |
|---|---|---|---|---|---|---|---|
| $10^3$ | 30 | 263 | 176 | $2.0\cdot10^3$ | 2 | $1.5\cdot10^4$ | 0.015 |
| $10^4$ | 300 | 2969 | 2193 | $2.3\cdot10^4$ | 2 | $2.3\cdot10^6$ | 0.023 |
| $3\cdot10^4$ | 900 | 8844 | 6524 | $6.9\cdot10^4$ | 2 | $2.4\cdot10^7$ | 0.027 |
| $10^5$ | 3000 | 29525 | 21888 | $2.3\cdot10^5$ | 3 | $3.0\cdot10^8$ | 0.030 |

So $n_c\approx0.30n$, $F\approx0.22n$, $W\approx2.3n$: **factorization and solves stay linear** (the cycles are
local, series-parallel, eliminated with $d\le3$). But the MD eliminates the degree-2 chain nodes top-down by
id, each one adjacent to the hub, and each such pivot copies/sorts/searches the hub's $\sim0.023n$-long
adjacency list ⇒

$$\Omega_{\text{light}} \approx c_\Omega\, n_c\cdot \deg h\cdot\log\deg h \;\sim\; 0.03\,n^2 \text{ elementary ops (effective exponent} \approx 2.1).$$

At a few ns per op this is $\sim$ms at $n=10^4$ and $\sim$1 s at $n=10^5$, i.e. it can dominate
`single` and the wall-time batch setup at $n=10^5$, while it is absent from per-scenario costs and from the
core batch metric. This is an implementation artifact (not inherent to MD; a quotient-graph MD/AMD would be
$\approx O(m_c)$), so a measured quadratic setup term in `light` would point at `sparse_ordering.hpp`, not at
the factorization.

### 3.3 `heavy` (square lattice, side $L=\lceil\sqrt{n-1}\rceil$)

$m\approx 2n-2\sqrt n$, $k\approx n$, every node is cyclic ($n_c=n$), hub has degree 2.
Theory for a $\sqrt n\times\sqrt n$ grid: nested dissection is optimal with $F=\Theta(n\log n)$,
$W=\Theta(n^{3/2})$, separator/front $\Theta(\sqrt n)$; summing $d^p$ over the separator hierarchy gives
$\sum d = \Theta(n\log n)$, $\sum d^2=\Theta(n^{3/2})$, $\sum d^3=\Theta(n^2)$. Minimum degree has no such
guarantee and is known to be somewhat worse on regular grids. Replica results:

| $n$ | $F$ | $F/(n\log_2 n)$ | $W$ | max $d$ | $\Omega$ |
|---|---|---|---|---|---|
| 2025 | $2.2\cdot10^4$ | 0.97 | $5.3\cdot10^5$ | 67 | $5.1\cdot10^6$ |
| 9025 | $1.7\cdot10^5$ | 1.43 | $8.5\cdot10^6$ | 178 | $7.5\cdot10^7$ |
| 22500 | $5.4\cdot10^5$ | 1.65 | $4.1\cdot10^7$ | 257 | $3.4\cdot10^8$ |

Effective exponents over $2\cdot10^3$–$2.25\cdot10^4$: $F\sim n^{1.33}$, $Z\sim n^{1.3}$,
$W\sim n^{1.8}$, $\Omega\sim n^{1.75}$, max $d\sim n^{0.56}$. So for PGM's MD on this lattice:

$$F \approx n\log n \text{ to } n^{4/3},\qquad W \approx n^{p},\; p\in[1.5,\,1.9],\ \text{prior } p\approx1.75\pm0.15 .$$

Extrapolating to $n=10^5$: $F\approx4\cdot10^6$ (40 fill per node), $W\approx6\cdot10^8$ block updates
(asym: $\times27$ flops). Treat the replica exponents as priors with $\pm0.15$ uncertainty: they span one decade
and the lattice side rounding makes them noisy.

---

## 4. Fit ansatz

### 4.1 General form

Separate the batch dimension first (it is exactly linear by construction):

$$T(n,b) = S(n) + b\,P(n),$$

$$P(n) = p_0 + p_1 n + p_L\, n\ln n + p_W\, n^{p},\qquad S(n) = s_0 + s_1 n + s_\Omega\, n^{r},$$

with terms switched on only where section 2–3 predict them:

| topology | calc / method | $P(n)$ terms | $S(n)$ terms (wall batch, single) |
|---|---|---|---|
| radial | all | $p_0,\,p_1 n$ | $s_0,\,s_1 n$ |
| light | all | $p_0,\,p_1 n$ | $s_0,\,s_1 n,\,s_\Omega n^{r}$, $r\approx2$ |
| heavy | pf iterative_current | $p_0,\,p_1 n,\,p_L\,n\ln n$ (solves only, $Z$) | $s_0,\,s_1 n,\,s_\Omega n^{r}$, $r\approx1.75$ (ordering + the single factorization: collinear, one term) |
| heavy | pf linear, sc, se iterative_linear | $p_0,\,p_1 n,\,p_W n^{p}$ (1 factorization) | as above |
| heavy | pf / se newton_raphson | $p_0,\,p_1 n,\,I\cdot p_W n^{p}$ | as above |
| any | `init` | — | $i_0 + i_1 n$ (no ordering in `init`) |
| any | core batch metric | as above | $s_0 + s_1 n$ only (cache step excluded) |

In heavy, $Z\sim n^{1.3}$ inside $P$ is dominated by $W$ for every method that factorizes per scenario, so
$p_L$ is only needed for iterative_current. For NR use $I$ as a regressor ($P = p_0 + p_1 n + I\,(q_1 n + p_W n^p)$)
if the per-case iteration count varies (load_scale 20 vs 1).

Priors (log-space, per variant): $p\sim\mathcal N(1.75, 0.15^2)$ truncated to $[1.4,2.1]$,
$r_{\text{light}}\sim\mathcal N(2.05,0.1^2)$, $r_{\text{heavy}}\sim\mathcal N(1.75,0.15^2)$; all coefficients
$\ge0$.

### 4.2 Identifiability over the benchmark grid

`full.toml`: $n\in\{10,10^2,10^3,10^4,10^5\}$ (5 levels), $b\in\{1,\dots,10^4\}$, pruned by `cost_budget`.

* $b$-direction: 5 numeric levels at small $n$, fewer at large $n$ ⇒ $S(n)$ and $P(n)$ are separable per $n$
  wherever $\ge2$ batch sizes survive; at the largest $n$ often only $b\in\{1,10\}$ ⇒ $S$ is the weak part there.
* $n$-direction: 5 levels for at most 3–4 parameters. Superlinear terms are only constrained by the points
  where they contribute $\gtrsim$ the noise (2–5 %): in heavy that is $n\ge10^3$, i.e. 3 levels.
* Collinearity (columns weighted by $1/T$, $T=n^{1.5}+50n$): $\cos(n,\,n\ln n)=0.987$ over $10^3$–$10^5$
  (0.895 over $10$–$10^5$); $\cos(n\ln n,\,n^{1.5}) = 0.80$ (0.71). So **$n$ vs $n\ln n$ is the
  unidentifiable pair**, not $n\ln n$ vs $n^{1.5}$; with a free exponent $p$, $n\ln n$ is additionally
  near-equivalent to $n^{1.1\ldots1.2}$.
* Cache-size transitions (working set $\mathrm{nnz}_{LU}\delta^2\cdot16$ B crossing L2/L3 around
  $n\sim10^4$ for asym) produce a step in the per-node constant that a free fit will read as $n\ln n$ or as an
  inflated $p$. This is the main confounder for any logarithmic term.

Consequences: never fit both $n\ln n$ and $n^{p}$ in the same $P$; never fit $n\ln n$ for radial/light
(nothing predicts it, and it would only absorb cache effects); fit at most one superlinear term per function
($P$ or $S$).

### 4.3 Robust fitting procedure

1. **Stage 1 (per config, variant, $n$):** regress the per-rep times on $b$: $T = S_n + b\,P_n$ (WLS with
   weights $1/\widehat{\mathrm{Var}}$, or Theil–Sen on the 3–5 batch levels). Gives $P_n, S_n$ with SEs
   from the reps; `single` gives an extra $S_n + P_n$ observation, `init` its own series.
2. **Stage 2:** fit $P_n$ and $S_n$ separately in log space,
   $\min \sum_n w_n\,[\ln \hat P_n - \ln P(n;\theta)]^2$, $w_n = 1/\mathrm{Var}(\ln\hat P_n)$, coefficients
   $\ge0$ (NNLS inside, exponent outside).
3. **Free exponent by profiling:** for $p$ on a grid $[1.4,2.1]$ solve the NNLS, record the weighted SSE; report
   $\hat p$ with a profile CI ($\Delta\chi^2=1$, inflated by $\hat\sigma^2$). Add the prior as a penalty when
   fewer than 3 $n$-levels exceed the crossover.
4. **Model selection:** nested candidate bases from the table (e.g. $\{1,n\}$ ⊂ $\{1,n,n^p\}$,
   $\{1,n,n\ln n\}$) compared by AICc (small samples: 4–5 points). Keep the theory default unless
   $\Delta\mathrm{AICc}>4$.
5. **Diagnostics:** local slopes $\beta_j = \Delta\ln P/\Delta\ln n$ between consecutive levels; expected
   $\beta\to1$ (radial, light, heavy-icpf $\approx1.1$–$1.3$) and $\beta\uparrow p$ (heavy factorizing
   methods). A slope above 1 for radial is a cache effect or a bug, not fill-in.
6. **Uncertainty:** cluster bootstrap over cases/trials (as in `trend`) to get CIs for coefficients, $p$
   and derived ratios.
7. **Main vs branch:** fit jointly with *shared* exponents and basis, separate coefficients (section 5 says the
   branch changes constants, not exponents). Testing $p_{\text{branch}}=p_{\text{main}}$ is a check of the
   ansatz itself.

---

## 5. Predictions: asym/sym and branch/main

Write any time as $T^x(n)=\sum_j c^x_j f_j(n)$ with weights $w^x_j(n)=c^x_jf_j(n)/T^x(n)$. A ratio between two
variants with shared $f_j$ is a weight-averaged mixture of per-term ratios,

$$R(n)=\frac{T^{a}(n)}{T^{s}(n)}=\sum_j w^{s}_j(n)\,\rho_j,\qquad \rho_j = c^{a}_j/c^{s}_j ,$$

so $R$ moves between plateaus as the dominant term changes with $n$; it is a sigmoid in $\ln n$, not a line.

### 5.1 asym / sym

Per-term ratios (flop counts; measured ones will be smaller because small blocks are overhead- and
memory-bound):

| term | $\rho$ (flops) | expected measured |
|---|---|---|
| constants $p_0, s_0$, `init`, topology, ordering $\Omega$ (same graph) | 1 | 1–1.3 |
| per-node bookkeeping, output ($n\,s$) | 1–3 | 2–3 |
| assembly, solves ($\gamma_2$) | 9 | 4–9 |
| factorization ($\gamma_3 W$) | 27 | 8–27 |

Predictions:

1. $R(n)\approx1$ at $n=10$ for every config, rising with $n$.
2. radial and light: $R$ reaches a plateau by $n\approx10^3$ (all terms linear) at a value between the
   bookkeeping and the solve/assembly ratio; per scenario, roughly $4$–$10$. Light ≈ radial (same plateau).
   In `single`/wall batch for light at $n\ge10^4$, $R$ is pulled back toward 1 by the $n^2$ ordering term,
   which is phase-independent.
3. heavy, methods that factorize per scenario (linear, NR pf, sc, ILSE, NRSE): $R$ keeps increasing over
   $10^3$–$10^5$ toward $\rho_W$ (8–27), and is the largest of all configs at $n=10^5$.
4. heavy iterative_current batch: the factorization is amortized, so per-scenario $R\to\rho_{\gamma_2}\lesssim9$:
   **lower than heavy linear/NR at the same $n$**, similar to radial.
5. Crossover shift: the $n$ where $W$ overtakes the linear term,
   $n^*=(c_1/c_W)^{1/(p-1)}$, moves down in asym by $(\rho_1/\rho_W)^{1/(p-1)}$; with $\rho_W/\rho_1\approx5$
   and $p\approx1.75$ that is a factor $\approx 8$ (about one decade earlier). The local slope of asym heavy
   should therefore approach $p$ at smaller $n$ than sym heavy.
6. `init`: $R\approx1$ except for SE (different sensor component types and the 3-value fields).

### 5.2 branch / main

The branch replaces Eigen in `three_phase_tensor` (`ComplexTensor<asymmetric_t>`, `RealTensor<asymmetric_t>`,
vectors) by custom fixed arrays; the sparse LU kernel uses them through `dot`/`eigen_matrix` adapters when the
block type *is* a three-phase tensor. Block types of NR pf, ILSE and NRSE remain `Eigen::Array`-based
`Block<...>`. Ordering, topology, Y-bus structure, hashing and all sym scalars are untouched.

Hence per-term ratios $\beta_j=c^{\text{branch}}_j/c^{\text{main}}_j$:

| term | sym | asym linear / iterative_current / sc | asym NR pf / ILSE / NRSE |
|---|---|---|---|
| constants, `init`, topology, $\Omega$, output bookkeeping | 1 | 1 | 1 |
| Y-bus parameters, assembly (tensor arithmetic) | 1 | $\beta_T$ | $\beta_T$ |
| block LU factorization $W$ and solves $Z$ | 1 | $\beta_{LU}$ (custom `dot` on $3\times3$ complex) | $\approx1$ (Eigen blocks) |

Predictions (exponents unchanged in all cases; a fitted $p_{\text{branch}}\ne p_{\text{main}}$ refutes the ansatz
or indicates an unintended algorithmic change):

1. **sym: $B(n)\equiv1$** for every calc, topology and $n$ — an additional A/A-like control. `init`: $B\equiv1$
   for sym and asym.
2. asym, radial/light: $B(n)$ goes from $\approx1$ at $n=10$ to a constant plateau for $n\gtrsim10^3$
   (mixture of $\beta_T$, $\beta_{LU}$ and unaffected bookkeeping). The plateau is flat in $n$ and in $b$ at large
   $b$; with small $b$ in wall time it is diluted by the setup (ratio 1 for the ordering part in light).
3. asym heavy linear / sc: $B(n)\to\beta_{LU}$ as $W$ dominates; the effect *grows* in magnitude with $n$
   (or saturates at $\beta_{LU}$).
4. asym heavy NR pf / ILSE / NRSE: the dominating factorization is unaffected, so
   $B(n)\to1$ as $n\to10^5$; the effect *shrinks* with $n$ (diluted by $W$).
5. asym heavy iterative_current batch: per scenario only solves and rhs ($\beta_{LU}$-type and $\beta_T$),
   $B$ roughly constant in $n$, like radial.
6. The `trend()` slope (log-ratio per decade of $n$) should be $\approx0$ for sym, $\approx0$ above $10^3$ for
   radial/light asym, of the sign of $\ln\beta_{LU}$ for heavy linear/sc, and of the sign of $-\ln\beta_T$ for
   heavy NR/SE asym. Opposite-sign slopes between heavy linear and heavy NR asym are the sharpest test.

---

## 6. Recommended changes to `src/pgmbench/analysis/scaling.py` (not implemented)

1. **Add a per-scenario constant.** The current basis $a + b\,n + c\,n s$ has no $d\cdot s$ term, so at
   $n\le100$ the per-scenario overhead is forced into $a$ or $c$ and biases $c$ (and its branch/main ratio).
   Use $T = S(n) + s\,P(n)$ with $P \ni p_0$.
2. **Two-stage fit** (section 4.3): estimate $S_n, P_n$ per $n$ from the batch direction first, then fit
   1-D models in $n$. This removes the $S$/$P$ cross-collinearity and makes the per-term ratios interpretable
   as "setup" vs "per scenario".
3. **Basis per (topology, calc, method, metric)** from the table in 4.1 instead of the current
   `heavy`/not-heavy switch:
   * heavy: replace the fixed $n^{1.5}$ by a profiled exponent $p\in[1.4,2.1]$ (prior 1.75); the replica
     suggests 1.5 underestimates PGM's MD factor work, so a fixed 1.5 leaves structured residuals at $10^5$ and
     lets $c$ absorb the rest.
   * heavy iterative_current: per-scenario term $n\ln n$ (solves), not $n^{p}$; the factorization belongs to $S$.
   * light: add a setup-only $n^{r}$, $r\approx2$ (ordering) for wall/single metrics; nothing superlinear per
     scenario.
   * core batch metric (1200): no ordering/factorization in $S$ (cache step is outside), only $s_0+s_1n$.
4. **Fit in log space with variance weights** (currently NNLS with $w=1/t$ ≈ relative error, which is close but
   ignores the rep dispersion); keep NNLS for non-negativity.
5. **Iteration counts as covariates** for NR and fixed-point methods (the worker already records `max_iter`):
   regress on $I\cdot f_j(n)$ so load_scale and $I(n)$ do not distort exponents.
6. **Joint main/branch fit with shared exponents**, then report per-term ratios $\beta_j$ with bootstrap CIs
   (cluster by case), and only for terms whose weight at the measured points is $\ge10\,\%$. Report the
   exponent difference $p_{\text{branch}}-p_{\text{main}}$ as an ansatz check.
7. **Model selection and diagnostics:** AICc over the nested candidate bases, local-slope table per config,
   and a flag when the selected basis differs from the theory default.
8. **`trend()`:** the log-ratio is a sigmoid in $\log n$ under the ansatz. Keep the linear slope as a summary
   but add either a quadratic term in $\log_{10}n$ or report the mixture-model ratio
   $\sum_j w^{\text{main}}_j(n)\beta_j$ next to it, plus per-$n$ ratios; restrict the slope to $n\ge10^3$ to
   avoid the overhead-dominated plateau at small $n$.
9. **Fit `init` and `single`** too (they are excluded today): `init` with $\{1,n\}$ (and $B\equiv1$ as a check),
   `single` as $S_n+P_n$ in stage 1.
10. In summary tables, show fitted ratios/changes in the existing "$-8.1\%\ (\pm4.2)$" style with the spread
    across cases.
