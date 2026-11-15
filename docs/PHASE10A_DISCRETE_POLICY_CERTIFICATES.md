# Phase 10A: Certified finite-grid policy regret and independent numerical accuracy tests

**Research version 0.13.0 · 14 November 2026 · synthetic computational-finance model**

## Abstract and exact scope

This stage builds an **independent linear fixed-policy Bellman evaluator** and derives a **rigorously checkable finite-grid action-gap bound** for a policy obtained from a coarser state discretisation. We evaluate such policies under the *same* finer-grid, finite-step stochastic-control problem, and compare these policy losses against value-function differences, domain and temporal refinement, and an independently integrated Poisson control ODE. We retain the previous Hawkes-arrival and compensated-price-jump model, financial objective, terminal inventory penalties and numerical boundary rules. **No convergence theorem, truncation-error enclosure, policy bound for the unbounded continuous-state HJB, empirical calibration or trading-profitability claim is made.**

## 1. Model, nonlocal operator, and assumptions

Two exogenous market-order marks, `r=0` market sell (possible bid fill, `Δq=+1`) and `r=1` market buy (possible ask fill, `Δq=-1`), arrive at rates `λ`:

\[
 d\lambda_t=-\beta(\lambda_t-\mu)\,dt+A\,dN_t,
 \qquad \rho(A/\beta)<1,\qquad \lambda_0=\mu.
\]

Conditional on an eligible exogenous event of mark `r`, execution is Bernoulli with probability `exp(-k_r δ_r)` for preposted quotes `δ_r>=0`. The reference price has compensated event-associated jumps `j_sell<=0`, `j_buy>=0` plus a conditionally mean-zero Brownian martingale, and the objective maximises expected marked-to-market wealth minus running/terminal quadratic inventory penalties.

Let `q` be inventory, `J_r λ = λ+A[:,r]`, `b(λ)=-β(λ-μ)` and `d_r= v(q+Δq_r,J_r λ)-v(q,J_r λ)`. The time-to-maturity HJB is

\[
\partial_\tau v=b(\lambda)\cdot\nabla_\lambda v-cq^2+
\sum_r\lambda_r\left[v(q,J_r\lambda)-v(q,\lambda)
+\mathbf1_{|q+\Delta q_r|\le Q}\max_{\delta\ge0}e^{-k_r\delta}
(\delta+d_r+\Delta q_rj_r)\right]
\]

with terminal condition at `τ=0`, `v(0,q,λ)=-ell*q²`. Its exact local optimiser is `δ_r*=max(0,1/k_r-d_r-Δq_r*j_r)`. Orders update `λ` on *non-fills* as well as fills. This model is not the native exponential-utility CARA HJB of Avellaneda–Stoikov or Guéant–Lehalle–Fernandez-Tapia.

## 2. Finite-grid update and an independently coded fixed-policy operator

For grid nodes `(q,λ)` and positive bilinear interpolation `I`, let `D_h λ=μ+(λ-μ)e^{-βh}` and write `V_j` for a remaining-time `τ_j=j h` value tensor. The original nonlinear operator `T` uses

\[
(TV)(q,\lambda)= -hcq^2+(1-h\sum_r\lambda_r)I V(q,D_h\lambda)
 +h\sum_r\lambda_r\left[IV(q,D_h\lambda+A_{:,r})
 +\max_{\delta_r\ge0}e^{-k_r\delta_r}(\delta_r+\Delta_rV+\Delta q_rj_r)\right],
\]

where the controlled term vanishes at forbidden inventory edges, but the exogenous event continuation remains.

We independently implement `T^π`, which **does not optimise any quote**; instead it replaces the supremum with a specified, finite, nonnegative, time-indexed quote `π_j(q,λ,r)` and then evaluates the fixed inventory transition. This uses a distinct linear-policy code path (`src/hawkes_mm/discrete_policy_audit.py`) rather than an independent stochastic simulator. Both operators use the original semi-Lagrangian state grid and matching continuation prescriptions on intensity overflow, which are prescribed *numerical closures*, not certified upper/lower bounds for the continuous HJB.

Whenever `h(cap_sell+cap_buy)<=1`, the coefficients `1-hΣλ_r` and `h λ_r` are nonnegative. For fixed controls, an event’s inventory transition is a convex mixture with weights `1-p_r,p_r` (`0<=p_r<=1`). Bilinear interpolation is nonnegative. Exiting the grid replaces a continuation by a fixed prescribed value, so the linear dependence on in-grid values is **substochastic**: a nonnegative matrix `P^π_j` with each row sum <=1.

## 3. Discrete regret identity and certificate

Let `V*_0` be the terminal tensor and `V*_{j+1}=T V*_j` the **optimal reference value for this finite grid**. For a frozen policy sequence `π_0,...,π_{N-1}`, let `V^π_0=V*_0` and `V^π_{j+1}=T^{π_j}V^π_j`.

The **action gap computed on the optimal fine-grid continuation** is

\[
 g_j(q,\lambda)= (TV_j^*)(q,\lambda)-(T^{\pi_j}V_j^*)(q,\lambda)\ge0.
\]

The inequality holds because the nonlinear step maximises over all allowed quote offsets, including `π_j`. With `D_j=V^*_j-V^π_j`, affine cancellation gives the **exact discrete recursion**

\[
 D_{j+1}=g_j+P_j^{\pi_j}D_j,\qquad D_0=0.
\]

Since the matrix is nonnegative and substochastic, induction yields the **finite-grid certificate**

\[
 \boxed{\ 0\le D_N(q,\lambda)\le\sum_{j=0}^{N-1}\|g_j\|_\infty\qquad
 \text{for every reference grid node.}\ }
\]

No assumption about a continuous HJB comparison principle is needed **for this discrete result**. The upper bound may be very loose because it uses the worst action gap anywhere on the state grid at every time; the fixed-policy value `V^π_N` itself provides the much sharper, directly computable regret *against that same reference grid*. Since no bound on `||V^* - v_continuous||` is established, neither quantity certifies continuous-control regret.

### Coarse-to-fine policy transfer

At fine time `τ_j`, interpolate the coarse HJB continuation linearly between its stored time slices, evaluate that coarse continuation bilinearly at each fine grid's **hypothetical drifted-and-jumped intensity** `D_h λ+A[:,r]`, and apply the exact local quote optimiser. No fine-grid continuation values enter the coarse policy. If a queried point lies beyond the coarse intensity rectangle, use the source configuration's specified overflow continuation; such points remain a modelling limitation, and we do not call this a continuous-state approximation certificate. Precomputed prices are preposted per possible mark and do not inspect the realised next event mark.

## 4. Main numerical experiment

The deliberately synthetic strong-adverse-selection scenario is

- `μ=(1.05,0.90)`, `A=[[0.48,0.13],[0.10,0.42]]`, `β=1.30`;
- `T=1.4`, `q=-2,-1,0,1,2`, `k=(2.1,2.2)`;
- `ell=0.09`, running inventory coefficient `c=0.038`;
- compensated price jumps `j=(-0.34,+0.30)`;
- reference grid `41×41`, caps `(8.5,8.5)`, `280` time steps, same `'lower'` overflow prescription across the direct policy comparisons.

The reference initial-state value is **0.239975054317**. It is a *numerical comparator*, not the exact continuous HJB solution.

| Coarse grid (same 280 time steps) | `V_coarse(0)-V_fine(0)` | Direct fine-grid regret of the transferred policy | Rigorous *sup-action-gap* upper bound |
|---:|---:|---:|---:|
| 11×11 | −4.96679 × 10⁻⁴ | 8.48415 × 10⁻⁹ | 3.99501 × 10⁻³ |
| 17×17 | −1.63157 × 10⁻⁴ | 1.49098 × 10⁻⁹ | 6.11679 × 10⁻⁴ |
| 25×25 | −9.15604 × 10⁻⁵ | 2.88361 × 10⁻¹⁰ | 1.84632 × 10⁻³ |
| 33×33 | −2.40846 × 10⁻⁵ | 3.48925 × 10⁻¹¹ | 2.98802 × 10⁻⁴ |

The fact that the *global upper bounds* are substantially larger than the measured initial-state regret is **not** a contradiction: the bounds allow worst-case occupancy of remote states. Both the directly computed regret and the upper bound are finite-step, finite-domain statements.

On the same fine-grid reference, a fixed-offset inventory-ignorant benchmark `δ_r=1/k_r` produces value `0.048360565726` and regret **0.191614488591**. The fine-grid greedy policy reproduces the optimal reference to floating precision. All action-gap, statewise nonnegativity and recursion-identity checks pass numerically (violations at or below floating-point tolerance).

**Scientific interpretation:** for this model and initial condition, quote extraction is far less sensitive to intensity-grid resolution than the value function. Small continuous policy regret is **not established**. Stronger scenarios and multiple initial intensity states are needed to test generality.

## 5. Separate time, grid and truncation diagnostics

**Spatial:** hold caps 8.5 and 280 steps fixed while refining nodes 11, 17, 25, 33, 41. Initial values are `0.239478375054`, `0.239811897216`, `0.239883493876`, `0.239950969694`, `0.239975054317`.

**Temporal:** hold 25×25 and cap 8.5 fixed. The 140-, 280-, 560-step values are `0.239906398724`, `0.239883493876`, `0.239871438684`. They do not establish a clean observed rate for the full Hawkes problem, since fixed spatial interpolation and truncation effects remain.

**Domain:** increase the cap while keeping approximate intensity-grid spacing fixed: 6.5 at 31×31 gives `0.239977042629`; 8.5 at 41×41 gives `0.239975054317`; 10.5 at 51×51 gives `0.239973724442`; 12.5 at 61×61 gives `0.239972895882`. These differences are a few parts in 10⁻⁶; this is not a rigorous domain-truncation enclosure.

**Overflow conventions:** at 25×25, cap 8.5 and 280 steps, initial values are `0.239883493876` (lower) versus `0.239883570462` (upper), a difference of about `7.66×10⁻⁸`. The naming 'lower/upper' follows the inherited numerical prescriptions; they have not been proved to bound the true unbounded-intensity HJB.

**Computational cost:** each method records implementation-dependent wall-clock time in the CSV. These are single-run diagnostic timings, not hardware-independent scaling results or controlled benchmark statistics.

## 6. Independent Poisson ODE temporal test

Set excitation `A=0` and start at `λ_0=μ`. The stochastic-control problem reduces to an autonomous inventory-only nonlinear ODE, which is solved by the independently coded high-accuracy `DOP853` `poisson_adverse_history`. For the otherwise matching synthetic parameters and jumps, the independent reference at q=0 is **0.186398737287**.

| HJB steps | Time step | Absolute initial-value error vs independent ODE |
|---:|---:|---:|
| 40 | 0.0350000 | 1.51281 × 10⁻⁴ |
| 80 | 0.0175000 | 7.54238 × 10⁻⁵ |
| 160 | 0.0087500 | 3.76578 × 10⁻⁵ |
| 320 | 0.0043750 | 1.88154 × 10⁻⁵ |
| 640 | 0.0021875 | 9.40434 × 10⁻⁶ |

Halving `h` approximately halves the error. This is direct empirical evidence for **first-order temporal accuracy in the Poisson degeneration**, not a theorem for arbitrary Hawkes intensities and unbounded continuation states.

## 7. Reproducibility and validation

New components: `src/hawkes_mm/discrete_policy_audit.py`, `tests/test_discrete_policy_audit.py`, `experiments/10_discrete_policy_certificates.py`, and `experiments/10_plot_policy_audit.py`. The original HJB, event-driven simulator, independent conditional Monte Carlo evaluator, empirical research and Nasdaq extractor are untouched.

Run from project root:

```bash
python -m pip install -e '.[dev]'
OPENBLAS_NUM_THREADS=1 python -m pytest -q
OPENBLAS_NUM_THREADS=1 python experiments/10_discrete_policy_certificates.py
python experiments/10_plot_policy_audit.py
python scripts/verify_sha256.py
```

Phase 10A outputs: `results/phase10/hjb_parameter_sensitivity.csv`, `finite_grid_policy_regret.csv`, `poisson_limit_refinement.csv`, `numerical_summary.json`, and two PNG plots. The full historical regression suite now passes **188/188 tests**, with **14 new tests** in this Phase 10A incremental release. All source and computed data remain synthetic. Original Phases 0–9C are retained and are not retroactively changed.

## 8. Next Phase 10B tasks

1. Seek a comparison principle, uniform weighted stability and a Lyapunov/tail estimate for the unbounded nonlocal HJB; state hypotheses precisely and examine whether our overflow prescription satisfies them.
2. Improve policy certificates: state-dependent occupation-weighted action-gap estimates or a posteriori certified truncation bounds; investigate a more demanding inventory/Hawkes regime where coarse quote surfaces change materially.
3. Perform a separate high-accuracy joint space/time/domain refinement and ensure verified numerical-policy bound remains meaningful across those changes.
4. Continue independent-day empirical Phase 9B when the authorised Nasdaq ITCH extraction finishes; audit reconstruction and provenance before any fitted cross-day Hawkes conclusion.

**Do not conflate:** exact finite Bellman regret, the difference between discrete initial values, Monte Carlo sampling error, empirical parameter error, and continuum unbounded-state HJB approximation error. They answer different mathematical questions.
