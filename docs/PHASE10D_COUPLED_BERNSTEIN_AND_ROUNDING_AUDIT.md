# Phase 10D — Coupled Bernstein Residuals, Multitype Tail Controls and Directed-Gain Auditing

**Research release v0.16.0 | 15 November 2026**  
**Numerical HJB Methods for Hawkes-Driven Market Making: Stability, Policy Accuracy and Model Risk**

## Executive assessment

The Phase 10C analytic residual verification connected a time-linear/intensity-bilinear numerical HJB interpolant to an *exact continuous stopped* Hawkes-control problem, then to the *unbounded continuous* model via the Phase 10B first-exit inequality. But its interval implementation treated the pre-event value, post-event value, continuation-value differences and derivatives as largely independent, creating catastrophic dependency overestimation.

**Phase 10D replaces the residual's enclosure engine, not the stochastic model or the HJB solver.** It splits the finite state domain at *every shifted interpolation knot*, majorises/minorises the convex execution-gain function using a secant/supporting tangent, and applies a tensor Bernstein bound to the remaining **coupled polynomial residual**. Under exact real arithmetic, this bounds the residual throughout every spacetime prism. Its outputs can be fed into the *same* conservative exogenous Hawkes event-count weighting and first-exit comparison as Phase 10C.

**Main quantitative finding:** for the strong adverse-selection baseline with cap 8.5, 7x7 intensity nodes and 50 Bellman steps, the *history-weighted continuous stopped-HJB residual width* decreases from **1.813891** to **0.067803** (factor **26.75**). Adding the unchanged **0.080117** first-exit allowance gives an **unbounded-continuous-control value enclosure of approximately [0.215816, 0.363736]**, width **0.147920**, around the numerical approximation 0.239035. The previous combined width was 1.894008. This is an analytically justified **real-arithmetic** enclosure but not yet a formally outward-rounded **machine-checkable** interval.

The improved bound remains much wider than Phase 10A's finite-grid policy-regret estimates; it therefore **does not** prove near-optimality of the continuous Hawkes quoting policy.

## 1. Mathematical object, assumptions, and scope

We retain exactly the Phase 4–10C synthetic model, including the Hawkes intensities, compensated event-associated price jumps, finite inventory, exogenous order arrivals and conditional controlled fills:

\[
 d\lambda_t=-\beta(\lambda_t-\mu)\,dt+A\,dN_t,
 \quad A\ge0,\quad \rho(A/\beta)<1,\quad \lambda_0=\mu.
\]

A mark-0 (sell market order) may fill our bid (inventory change +1); mark-1 (buy market order) may fill our ask (inventory change -1). Irrespective of fill, **all arrivals update the intensity**. When executable, a quote offset \(\delta_r\ge0\) fills with probability \(p_r(\delta_r)=\exp(-k_r\delta_r)\). The objective is additive expected marked-to-market wealth less quadratic running/terminal inventory costs, not CARA utility. With price-jump coefficients \(j_0\le0\), \(j_1\ge0\), the expected-wealth HJB's local gain is

\[
 G_k(d):=\max_{\delta\ge0}e^{-k\delta}(\delta+d)
 =\begin{cases}e^{kd-1}/k,&d\le k^{-1},\\ d,&d\ge k^{-1},\end{cases}
 \quad G'_k(d)=\min\{1,e^{kd-1}\}.
\]

Let \(D=[\mu_0,b_0]\times[\mu_1,b_1]\). As in Phase 10C, the *continuous stopped model* quotes up to and including the event causing the **first** intensity exit, then never fills another order. Its **exact** outside continuation is \(B(\tau,q)=-(\ell+c\tau)q^2\). The continuous residual's proof and event-count weighting require the precise Phase 10C hypotheses, including an initially empty Hawkes history, \(\lambda_0=\mu\), a positive-domain Hawkes flow, and \(\chi=\max_j\sum_i A_{ij}/\beta<1\) for the scalar branching certificate. The latter is *stronger* than spectral-radius subcriticality.

**Numerical boundary qualification.** Degenerate jump-cap coincidences at the baseline, \(b_i-A_{ir}=\mu_i\), are currently rejected because an isolated boundary face can have a different inside continuation while the adjacent open region uses the outside continuation. Ordinary shifted internal knot crossings are handled by explicit partitioning. A production theorem must either retain this restriction or add a complete boundary-face argument.

## 2. The coupled interval-to-polynomial construction

Write the numerical candidate \(\widetilde U(\tau,q,z)\) as *linear in time* and *bilinear in each intensity grid rectangle*, with the exact no-fill continuation beyond a first-exit jump. The continuous residual is

\[
\begin{aligned}
 R=&\,\partial_\tau\widetilde U+\beta(z-\mu)\cdot\nabla_z\widetilde U+cq^2\\
 &-\sum_{r=0}^1z_r\Big[\widetilde U(\tau,q,z+A_{\cdot r})-\widetilde U(\tau,q,z)
 +\mathbf1_{|q+\Delta q_r|\le Q}G_{k_r}(d_r)\Big],\\
 d_r=&\,\widetilde U(\tau,q+\Delta q_r,z+A_{\cdot r})
 -\widetilde U(\tau,q,z+A_{\cdot r})+\Delta q_rj_r.
\end{aligned}
\]

**Key improvement: preserve algebraic dependence.** The old enclosure used separate scalar ranges for each appearance of the pre- and post-event continuation. Instead, the new code evaluates the *whole coupled expression* at the same \((\tau,z)\), then encloses it as a polynomial.

For each source grid rectangle, partition at every shifted target knot
\(z_i=x_m-A_{ir}\), including shifted upper caps, for **both** marks. On each open resulting prism, \(\widetilde U(\tau,q,z)\), the shifted post-event values and \(d_r\) are *multiaffine* in normalized coordinates \((t,x,y)\in[0,1]^3\). The post-exit continuation is also affine in time and constant in spatial coordinates on regions where exit is certain. Consequently \(d_r\)'s minimum and maximum on that prism occur at its eight corners.

### Convex tangent and secant

Given \(d_r\in[a_r,b_r]\), convexity of \(G_{k_r}\) gives the supporting-tangent minorant and endpoint-secant majorant,

\[
G_{k_r}(d_r)\ge G_{k_r}(m_r)+G'_{k_r}(m_r)(d_r-m_r),\qquad
G_{k_r}(d_r)\le (1-\theta)G_{k_r}(a_r)+\theta G_{k_r}(b_r),
\]

where \(m_r=(a_r+b_r)/2\) and \(\theta=(d_r-a_r)/(b_r-a_r)\). For a zero-width interval, both expressions agree with the constant gain. Notice the bounds are *affine in the shared continuation difference*, rather than bounds on the gain evaluated independently of the continuation.

Replacing the gains by these affines yields a lower and an upper polynomial enclosure of the residual. Its degree is at most 1 in time and at most 2 in each intensity variable: the extra spatial degree arises from multiplying event intensity \(z_r\) by bilinear continuation values. The source drift-gradient terms are also polynomial on the source grid cell.

### Tensor Bernstein convex-hull enclosure

Each polynomial \(P(t,x,y)\) of multidegree at most \((1,2,2)\) can be written in the tensor Bernstein basis on the unit box:

\[
 P(t,x,y)=\sum_{a=0}^1\sum_{b=0}^2\sum_{c=0}^2
 p_{abc} B_a^{(1)}(t)B_b^{(2)}(x)B_c^{(2)}(y).
\]

As every Bernstein basis function is nonnegative and they sum to one,
\(\min_{abc}p_{abc}\le P(t,x,y)\le\max_{abc}p_{abc}\) *throughout* the prism. Coefficients are recovered from the \(2\times3\times3\) exact polynomial samples at \(t=0,1\), \(x,y=0,1/2,1\); for a quadratic slice, the middle Bernstein coefficient is \(2P(1/2)-[P(0)+P(1)]/2\). This is a polynomial bound, not mere residual sampling.

The method therefore combines **mathematically correct convexity and polynomial enclosure principles**. IEEE operations and the exponential calculations are still rounded in the actual production evaluator; its \(2\times10^{-12}\) scale cushion is a *heuristic floating guard*, not a proof of directed numerical rounding.

## 3. Why residual bounds imply value bounds (unchanged Phase 10C theorem)

The Phase 10C stopped-model Dynkin/verification inequality is not being replaced. If the one-sided continuous residuals on every prism are \(r_+,r_-\), then at the specified initial state

\[
 \widetilde U(T,0,\mu)-E_+\le V_D^*(T,0,\mu)
 \le \widetilde U(T,0,\mu)+E_-,
\]

where \(E_\pm\) are expectations of time-integrated positive/negative residual envelopes under the **exogenous** Hawkes intensity process. The scalar event-count domination from Phase 10C provides conservative computable \(E_\pm\). The Phase 10B continuous first-exit inequality then yields

\[
 \widetilde U(T,0,\mu)-E_+\le V_\infty^*(T,0,\mu)
 \le\widetilde U(T,0,\mu)+E_-+B_{\rm exit}.
\]

The continuously evaluated *greedy stopped policy* also has the regret allowance
\(E_++E_-+B_{\rm exit}\) against unbounded continuous optimal control. This is not the same policy as Phase 10A's discrete quote-surface evaluator. These claims remain conditional on the original verification assumptions and an independently checked proof of the piecewise smooth stopped-system change-of-variables identity.

**Crucial logic:** the new prism bounds are not themselves a new convergence theorem. They are improved input to the preexisting exact-model verification argument. No continuum-grid convergence rate is claimed.

## 4. Quantitative Phase 10D experiment

All results use the same normalized **synthetic** strong adverse-selection model from Phase 4 onward:
\(\mu=(1.05,0.90)\), \(A=\bigl(\begin{smallmatrix}0.48&0.13\\0.10&0.42\end{smallmatrix}\bigr)\), \(\beta=1.30\), \(T=1.4\), \(Q=2\), \(k=(2.1,2.2)\), \(\ell=0.09\), \(c=0.038\), \(j=(-0.34,+0.30)\). The initial intensity is \(\lambda_0=\mu\) with empty prehistory. The underlying semi-Lagrangian HJB history is **identical** under both residual evaluators.

| Experiment | Phase 10C weighted residual width | Phase 10D weighted width | Ratio | Exit allowance | Combined 10D width |
|---|---:|---:|---:|---:|---:|
| Cap 8.5; 5x5; 30 steps; 1 subdivision | 3.096351 | 0.138147 | 22.41x | 0.080117 | 0.218264 |
| Cap 8.5; 5x5; 30 steps; 2 subdivisions | 3.096351 | 0.128929 | 24.02x | 0.080117 | 0.209046 |
| Cap 8.5; 5x5; 30 steps; optional multitype weighting | 3.096351 | 0.238910 | 12.96x | 0.080117 | 0.319027 |
| Cap 6.5; 5x5; 30 steps; 1 subdivision | 2.233330 | 0.157260 | 14.20x | 0.205608 | 0.362868 |
| **Cap 8.5; 7x7; 50 steps; 1 subdivision** | **1.813891** | **0.067803** | **26.75x** | **0.080117** | **0.147920** |

At the final reference, \(\widetilde U=0.239034783\), and the Phase 10D computed unbounded-model interval is **[0.215815540, 0.363735672]**, before any independent elementary bound intersection. The old Phase 10C weighted-plus-exit width was **1.894008**. This is a major reduction in *enclosure conservatism*; it is not evidence that the true value or the dealer's expected realized P&L changed.

An additional numerical finding is that **brute subdivision is expensive for modest incremental gains**. On the 5x5, 30-step case, residual auditing approximately doubled in work from 21,600 to 38,400 prisms and lowered the residual width by only ~0.0092 (0.13815 to 0.12893). On the 7x7, 50-step reference, the single-subdivision shifted-knot-aligned method examines 81,000 prisms and took approximately 26 seconds in the audited runtime. Hardware timing is not reproducible bitwise.

### Where we remain limited

Even the improved continuous-model width 0.147920 is huge compared with Phase 10A's finite-grid quoting regret (~1e-9 at one baseline state). Much of the remaining allowance is the unchanged Phase 10B exit treatment (0.080117), and the residual envelope still contains worst-case inventory and rare intensity-state combinations. No near-optimal **continuous** policy is certified.

## 5. Independent multitype Hawkes Chernoff comparison

As a separate extension, we implemented a *type-specific* upper tail bound for the number of events \(N_r(t)\). For the matrix \(K=A/\beta\), define \(M_j(s;w)\) as the mgf of the full descendant family initiated by one type-\(j\) immigrant, weighted by \(w\). The branching recursion is

\[
 M_j(s;w)=\exp\!\left(s w_j+\sum_i K_{ij}(M_i(s;w)-1)\right).
\]

**Numerical subtlety:** naive fixed-point iteration from below produces a *lower bound* for \(M\), not a valid upper Chernoff mgf. Our implementation searches for a **finite componentwise supersolution** \(v\ge\exp(s w+K^\top(v-1))\); the monotone generation expansion then proves \(M\le v\) in exact arithmetic. With Poisson immigrants of intensity \(\mu\) over \([0,t]\), this gives

\[
 \mathbb P(N_r(t)\ge n)\le
 \exp\left[t\sum_j\mu_j(v_j-1)-sn\right].
\]

We combine the type-0 and type-1 bounds by a union bound for count rectangles, optionally intersecting with the existing total-event generalized-Poisson tail. This is an alternative to the scalar count layering and **answers a different tail event**; the two must not be substituted directly.

**Negative result:** for the main cap-8.5 coarse experiment, the multitype rectangular count layering gives weighted residual width 0.238910, *worse* than 0.138147 for the existing scalar total-event layering. We therefore retain the scalar weighting as the default. Better multitype bounds may require a fully coupled bivariate probability calculation or an improved choice of count rectangles. The finite supersolution checks use ordinary floating-point operations and are independently retested at high precision; they are not outward-arithmetic certificates.

This is established branching-process mathematics, not a new type-specific Hawkes tail theorem. In particular, see the recent specialized study of multitype Poissonian Galton-Watson tails by Théo Leblanc (2025), arXiv:2507.08462, and classical Hawkes cluster representations.

## 6. Directed rounding: what was actually implemented

`phase10d_rounding.py` implements a **separate, high-precision scalar audit for the nonlinear gain**. It interprets Python input floats as exact binary rationals, uses Python `Decimal` with **directed floor/ceiling** for arithmetic, encloses the correctly-rounded decimal exponential by one additional decimal ULP on each side, and constructs binary-float tangent/intercept and chord/intercept pairs whose intercepts are rounded conservatively. A supporting tangent is kept below \(G_k\) across the complete continuation-value interval, even after rounding the tangent slope; an affine majorant is kept above the exact secant at both endpoints. Independent 95-decimal-digit `mpmath` tests cover representative random intervals and extreme gain regimes.

This is a **genuine scalar directed-rounding component**, but the full 81,000-prism production calculation still uses `numpy` and `scipy` without directed interval propagation for every polynomial coefficient, grid partition, branching tail and matrix exponential. Therefore **the final Phase 10D decimal value interval is not a machine-verified numerical certificate**. Do not describe the full enclosure as completely outward-rounded. A future optional extension would propagate verified interval coefficients through all Bernstein transformations and the Hawkes tail calculation.

## 7. Software audit, reproducibility and acceptance tests

New modules:
- `src/hawkes_mm/phase10d_bernstein.py`: continuous coupled residual, shifted-knot partition, tensor Bernstein coefficients and existing scalar-count or optional multitype history weighting;
- `src/hawkes_mm/phase10d_multitype.py`: conservative two-type Hawkes branching mgf supersolutions and type-count Chernoff tails;
- `src/hawkes_mm/phase10d_rounding.py`: directed-rounded scalar convex gain envelopes;
- `tests/test_phase10d_bernstein.py`: random polynomial, gain, shifted-knot, direct-generator, artificial candidate, no-trading, exact degeneracy, subdivision and rejected-boundary tests;
- `tests/test_phase10d_rounding_multitype.py`: 95-digit scalar gain checks, supersolution checks, exact Poisson tail comparisons, cached table consistency and multitype comparison tests;
- `experiments/10d_coupled_bernstein_enclosures.py`: reproducible parameter-fixed cases and CSV/PNG outputs.

Run from the repository root:

```powershell
py -m pip install -e ".[dev]"
$env:OPENBLAS_NUM_THREADS = "1"
py -m pytest -q
py experiments/10d_coupled_bernstein_enclosures.py
py scripts/verify_sha256.py
```

The complete default experiment requires many thousands of coupled prism checks and can take several minutes on a desktop. For reproducible staged execution, use `--case wide_coarse`, `--case wide_coarse_sub2`, `--case wide_coarse_typed`, `--case moderate_cap`, `--case phase10c_reference`, then `--collate`. All source and numerical outcomes of previous phases are preserved. No vendor trading data are required for this research.

The new Phase 10D tests directly sample hundreds of continuous interior states against an **independent** implementation of the generator, as well as adversarial shifted-grid interfaces and randomly perturbed numerical histories. These tests establish strong software coherence but are not a substitute for the full continuous-state proof or formal arithmetic verification.

## 8. Research conclusion and next phase

**Positive finding:** algebraic dependency preservation plus polynomial convex-hull bounds can reduce the dominant Hawkes residual error allowance by more than an order of magnitude on unchanged numerical HJB data. The new method yields the tightest currently available model-level interval at our benchmark state.

**Negative findings:** further naive subdivision is costly; simple type-specific count Chernoff bounds do not automatically improve the state-occupation estimate; and outward rounding of the complete continuous-residual/exit calculation remains unfinished. The residual and exit uncertainty still dwarfs measured finite-grid policy regret.

**Recommended Phase 10E:** stress test longer horizons/stronger excitation/upper-cap starts, check full piecewise verification and exit hypotheses independently, and attempt end-to-end outward-rounded arithmetic only for small reference problems. Then freeze the algorithmic contributions, consolidate the manuscript, and maintain independent-day Nasdaq validation as a separate, data-dependent track.

## Prior art and attribution

- E. Bacry, I. Mastromatteo and J.-F. Muzy (2015), *Hawkes Processes in Finance*, arXiv:1502.04592. Standard self- and mutually-exciting process background.
- D. J. Daley and D. Vere-Jones, *An Introduction to the Theory of Point Processes*. General point-process clustering, compensators and stochastic integration.
- M. H. A. Davis (1993), *Markov Models and Optimization*. PDMP theory and verification framework.
- T. Leblanc (2025), *Sharp and Exact Tail Estimates for Multitype Poissonian Galton Watson Processes and Inhomogeneous Cluster Processes*, https://arxiv.org/abs/2507.08462. Related multitype tail mathematics, not replicated theorem-by-theorem here.
- Bernstein basis convex-hull property, e.g. *Polytope Based Computation of Polynomial Ranges* (2012), https://cfuenfzig.lima-city.de/Publications/PolytopeBasedComputationOfPolynomialRanges_CAGD2012.pdf.

The model, Hawkes branching theory, Bernstein range-enclosure principle, and stochastic-control verification mechanism are established mathematics. The Phase 10D work is a project-specific, independently tested computational construction and comparison, not a claim to have invented those foundations or established publication-level novelty.
