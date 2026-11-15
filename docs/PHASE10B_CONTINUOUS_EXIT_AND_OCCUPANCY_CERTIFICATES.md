# Phase 10B - Hawkes intensity-exit envelope and occupation-weighted finite-grid regret

**Research v0.14.0 | 14 November 2026 | synthetic, expected-wealth market-making control**

## Executive result and scope

We add two mathematically distinct verification methods:

1. **Continuous-process result:** an analytically computable upper bound on the probability that the *unbounded* Hawkes intensity leaves a finite rectangle before a fixed horizon, and a bound on the value sacrificed by a hypothetical **exact continuous controller that ceases quoting only after that first exit**. This is a genuine model-level stopping/exit inequality, subject to the explicitly stronger subcriticality condition `max column sum(A/beta)<1`, an empty prehistory (`lambda_0=mu`), nonnegative Hawkes excitation, bounded inventory, an adverse-direction compensated price process and the given expected-wealth objective. It does **not** bound the difference between the actual numerical HJB output and the continuous HJB solution.
2. **Finite-grid result:** forward occupation probabilities exactly reproduce the initial-state regret between a policy and the optimal policy of a **common finite-grid, finite-time** Bellman model. This replaces an often overly conservative sum of worst-case action gaps with a state-reachable weighted sum, to floating-point tolerance. It does **not** control the difference between the finite-grid problem and the true unbounded-control problem.

The 41x41/280-step numerical reference and all synthetic parameters coincide with Phase 10A. No new observational NASDAQ data are used and no profitability claim is made.

## 1. The market model

Two exogenous events: mark `r=0` sells against our bid (`Delta q_0=+1`) and mark `r=1` buys against our ask (`Delta q_1=-1`). Their nonnegative Hawkes intensities satisfy

\[
 d\lambda_t=-\beta(\lambda_t-\mu)dt+A\,dN_t,\quad
 A_{ij}\ge0,\quad\rho(A/\beta)<1,\quad\lambda_0=\mu.
\]

Here **column `r` of A** is the intensity jump following event type `r`. Every event excites the Hawkes state, even when the maker does not fill. At eligible inventory levels `q` with `|q|<=Q`, a preposted quote `delta_r>=0` fills with probability `exp(-k_r delta_r)`.

The price jump `j_r` has `j_0<=0`, `j_1>=0` and is compensated by `-sum_r lambda_r j_r dt`; a separate independent Brownian component is mean-zero. In *expected* marked-to-market reward the pre-existing inventory's compensated price contribution cancels. On an execution, net incremental conditional reward is

\[
 e^{-k_r\delta_r}(\delta_r+\Delta q_r j_r),
\qquad \Delta q_r j_r\le0.
\]

The running cost is `risk*q^2`, and terminal cost `ell*q_T^2`. None of these coefficients or the fill law have been calibrated to actual exchange execution economics.

## 2. A continuous-process first-exit probability bound

Fix intensity caps `b=(b_0,b_1)` with `b_i>mu_i` and define the **actual continuous stopping time**

\[
 \tau_b=\inf\{t\ge0:\lambda_t^0>b_0\ \text{or}\ \lambda_t^1>b_1\}.
\]

Because `lambda_0=mu`, between events each coordinate decays toward its baseline. Therefore any first upper-cap exit is made by an event. On a history containing `n` events,

\[
 \lambda_i(t)\le\mu_i+a_i n,\quad a_i=\max_r A_{ir}.
\]

An exit requires at least

\[
 K(b)=\min_{i:a_i>0}\left(\left\lfloor\frac{b_i-\mu_i}{a_i}\right\rfloor+1\right)
\]

events in `[0,T]`. If `A=0`, exit is impossible for these caps.

### A pathwise dominating cluster population

The linear Hawkes process with empty history has the immigration-birth representation. Immigration events arrive at rate `mu_0+mu_1`. A type-`r` event has total number of children, integrated over all *future* time, distributed as a Poisson with mean `sum_i A[i,r]/beta`. Under the extra assumption

\[
 c=\max_r\frac{\sum_i A_{ir}}\beta<1,
\]

we may couple each event's descendants to a **single-type** Poisson(`c`) Galton-Watson tree. We include all descendants in infinite future of immigrants arriving in `[0,T]`; this can only *overcount* actual events before `T`.

Let `a=T*(mu_0+mu_1)`. The total dominating population `Z` is a Poisson(`a`) number of Poisson(`c`) family trees. Its generalized Poisson/Lagrangian Poisson probability mass is

\[
 P(Z=0)=e^{-a},\qquad
 P(Z=n)=\frac{a(a+cn)^{n-1}}{n!}e^{-a-cn},\quad n\ge1.
\]

Therefore a mathematically justified **distributional upper bound** is

\[
 \boxed{P(\tau_b\le T)\le P(N_{\rm total}(T)\ge K(b))\le P(Z\ge K(b)).}
\]

This is an inequality of model probabilities; the code evaluates the final tail with floating-point log-sum-exp, which has not been formally interval-rounded. We should describe the *inequality* as rigorous under the assumptions and the *reported decimal* as numerically evaluated, not a verified exact-rational bound.

The requirement `c<1` is stronger than the usual `rho(A/beta)<1`. In particular a spectrally stable excitation matrix can have column sum at least one. The implementation **rejects** such inputs, rather than producing an invalid certificate.

## 3. From exit probability to a continuous stopping-policy loss bound

Define `V*(0,mu,q)` as the optimal full *continuous-model* expected objective. Consider a hypothetical feasible controller `pi_stop` that agrees with an epsilon-optimal full controller until the first exit, then never obtains another fill. Stopping fills after the exit can be implemented by taking quote distances increasingly large; because `delta*exp(-k*delta)->0`, its value approaches the no-fill policy. At the triggering event, both coupled controllers use the same preposted quote; they are altered only **after** the event.

At the exit, since the pre-event state was inside the rectangle, for each coordinate

\[
 \lambda_i(\tau_b)\le b_i+\max_r A_{ir}=:\lambda_i^+.
\]

The conditional expected future Hawkes event counts from intensity `z` and remaining horizon `s` are explicitly

\[
 M=A-\beta I,\quad\bar\lambda=(I-A/\beta)^{-1}\mu,
\]

\[
 C(s;z)=s\bar\lambda+M^{-1}(e^{Ms}-I)(z-\bar\lambda).
\]

The matrix exponential of the Metzler matrix `M` is nonnegative, so expected event counts are increasing componentwise in `z`. For any quotes `delta>=0`, adverse-direction `Delta q_r j_r<=0` yields

\[
 e^{-k_r\delta}(\delta+\Delta q_r j_r)
 \le e^{-k_r\delta}\delta \le 1/(e k_r).
\]

A controller may gain at most the expected arrival count times `1/(e*k_r)`, ignoring the nonpositive inventory costs. With `|q|<=Q`, never filling has future value at least `-Q^2*(ell+risk*T)`. Hence a deterministic upper envelope on the *advantage* of optimized future quoting over stopping is

\[
 B_T(b)=\sum_r\frac{C_r(T;\lambda^+)}{e k_r}
           + Q^2(\ell+\mathrm{risk}\,T).
\]

Condition on the actual exit, apply the strong Markov property and then the branching probability bound:

\[
 \boxed{0\le V^*(0,\mu,q)-V^{\mathrm{stop}}(0,\mu,q)
 \le B_T(b)\,P(Z\ge K(b)),\qquad |q|\le Q.}
\]

This result has **not** established a bound on the difference `V* - HawkesHJB.solve()`: our semi-Lagrangian solver uses a discretized drift/event update and its overflow continuation is not the exact continuous stopped-controller solution. Nor has it established the continuous HJB comparison principle or global viscosity convergence.

### Numerical results - strong synthetic scenario

The parameters are `mu=(1.05,.90)`, `A=[[.48,.13],[.10,.42]]`, `beta=1.30`, `T=1.4`, `Q=2`, `k=(2.1,2.2)`, `ell=.09`, `risk=.038`, `j=(-.34,+.30)`. The offspring domination parameter is `c=.58/1.30=0.446153846...`, and Poisson immigrant mean is `a=2.73`.

| Cap per side | Necessary total arrivals K | Analytic exit probability upper | Analytic continuous stopping-loss upper |
|---:|---:|---:|---:|
| 4.5 | 8 | 0.207622 | 0.491476 |
| 6.5 | 12 | 0.069314 | 0.205608 |
| 8.5 | 16 | 0.022470 | 0.080117 |
| 10.5 | 20 | 0.007238 | 0.030146 |
| 12.5 | 24 | 0.002336 | 0.011128 |
| 16.5 | 33 | 0.000187 | 0.001114 |
| 20.5 | 41 | 0.000020 | 0.000145 |

These are conservative upper bounds, not observed event frequencies. An independent 25,000-path Ogata simulation using seeds 20,000–44,999 observed 11 paths exiting cap 4.5, and **zero** exiting caps 6.5, 8.5 and 12.5. Zero observed exits do not imply zero exit probability or certify the analytical bounds. At cap 8.5, the analytic stopping-value envelope `0.080117` is extremely loose compared with the numerical cap-to-cap differences from Phase 10A (~`1e-6`), and those different objects must not be equated.

## 4. Adjoint occupation: exact initial-state regret on the finite grid

Consider the already verified **finite-grid** optimal Bellman operator `T_j`, affine frozen policy operator `T_j^pi` and corresponding reference time-to-maturity value histories `V*_j`, with

\[
 g_j=T_jV_j^*-T_j^{\pi_j}V_j^*\ge0,\quad
 D_{j+1}=g_j+P_j^{\pi_j}D_j,\qquad D_0=0.
\]

Phase 10A used the valid but often uninformative uniform bound `D_N <= sum_j ||g_j||_infty`.

Define an initial probability mass at the chosen `(q,lambda)` and propagate it **backwards in the time-to-maturity index**, which corresponds to forward physical dynamics:

\[
 w_{N-1}=\delta_{(q_0,\lambda_0)},\qquad
 w_{j-1}=w_jP_j^{\pi_j}.
\]

`P_j^pi` is the nonnegative substochastic matrix underlying the finite-step Bellman operator. The weights account for the no-order branch, each mark-specific arrival, Bernoulli fills, inventory transitions and the *exact same bilinear interpolation* as the HJB. On an intensity overflow, the finite operator sends mass to an implicit cemetery state with prescribed fixed continuation; the subprobability mass on the in-grid states decreases accordingly.

By applying the adjoint relation and telescoping the regret recursion, we get an **exact finite-computation identity**

\[
 \boxed{D_N(q_0,\lambda_0)=\sum_{j=0}^{N-1}\langle w_j,g_j\rangle.}
\]

The original backward fixed-policy evaluator and the new independent forward occupancy code agree to roughly `1e-16` in these experiments. This is a much sharper, *state-dependent* numerical policy certificate but **not** a continuum policy regret bound. The formula depends on the same finite discretisation, prescribed outside-state continuation and fixed controls.

### Policy results on common 41x41, 280-step grid

Reference value at `q=0`, `lambda=mu` is `0.239975054317`.

| Source policy | Initial-state regret (direct) | Occupation weighted | Global worst-gap bound |
|---|---:|---:|---:|
| 11x11 | 8.484148e-9 | 8.484148e-9 | 3.995013e-3 |
| 17x17 | 1.490981e-9 | 1.490981e-9 | 6.116794e-4 |
| 25x25 | 2.883613e-10 | 2.883615e-10 | 1.846320e-3 |
| 33x33 | 3.489245e-11 | 3.489254e-11 | 2.988017e-4 |
| Fixed quote `delta_r=1/k_r` | 0.1916145 | 0.1916145 | 1.585529 |

The initial-state expected in-grid mass loss to the prescribed overflow sink is approximately `1.188e-8`, equal across these experiments because the Hawkes arrival dynamics do not depend on the quote. **This is a finite-grid occupancy probability**, not an upper bound for the continuous Hawkes first-exit probability.

### Why we should not extrapolate the extremely small initial-state regret

The 11x11 policy's regret is highly dependent on the *starting intensity and inventory*. All entries below use the **same** fine-grid model and fixed transfer policy:

| Initial inventory | `lambda=(mu_sell,mu_buy)` | `lambda=(5,5)` | `lambda=(8,8)` |
|---:|---:|---:|---:|
| -2 | 8.11e-8 | 1.90e-6 | 2.26e-4 |
| 0 | 8.48e-9 | 4.50e-7 | 4.62e-5 |
| +2 | 1.16e-7 | 1.13e-6 | 2.77e-4 |

Therefore Phase 10A's tiny `q=0,lambda=mu` loss is genuine but **not** a uniform guarantee over the finite state space. The state-dependent study is the required additional check.

## 5. Verification and provenance

New Python modules:

- `src/hawkes_mm/hawkes_tail_certificate.py` computes exact matrix-exponential conditional mean counts and the scalar branching-tail bound. A matrix-quadrature test independently verifies the expectation formula; known low-count generalized Poisson probabilities and the Poisson degeneration are checked independently.
- `src/hawkes_mm/occupancy_regret.py` implements a forward probability distribution via the adjoint nonnegative bilinear-stencil interpolation, independent of the existing backward fixed-policy evaluator.
- `experiments/10b_exit_and_occupation.py` regenerates all Phase 10B CSV/JSON results, including a clearly labelled Monte Carlo diagnostic and state-dependent scenarios.
- `experiments/10b_plot_certificates.py` regenerates three diagnostic figures from saved CSVs.
- `tests/test_phase10b_certificates.py` includes 15 deterministic tests (including a stable matrix with a column-sum condition failure).

To reproduce:

```bash
python -m pip install -e '.[dev]'
OPENBLAS_NUM_THREADS=1 python -m pytest -q
OPENBLAS_NUM_THREADS=1 python experiments/10b_exit_and_occupation.py
python experiments/10b_plot_certificates.py
python scripts/verify_sha256.py
```

Numerical output tables under `results/phase10b/`: `continuous_exit_envelope.csv`, `occupation_policy_regret.csv`, `time_resolved_action_gaps.csv`, `state_dependent_regret.csv`, `simulation_exit_frequencies.csv` and `phase10b_summary.json`, together with three PNG visualisations.

## 6. Unresolved mathematical challenges and Phase 10C priorities

1. **Continuous-HJB theorem:** prove an applicable comparison principle for the nonlocal HJB, weighted stability under linear Hawkes growth, consistency of a monotone time-space approximation and a quantitative time/grid error bound on a controlled compact domain. Do not apply Barles-Souganidis automatically to this unbounded jump-control problem.
2. **Tighter domain certificates:** the first-exit branching bound is mathematically valid but often too conservative to certify `1e-3` or smaller HJB error at affordable intensity caps. Investigate tailored multitype branching bounds, tilted Lyapunov supermartingales, deterministic certified bound propagation or finite-horizon count recursion.
3. **Reachable state robustness:** test larger `Q`, longer horizons, stronger self-/cross-excitation and multiple initial intensities rather than only `q=0,lambda=mu`.
4. **Separate all errors:** algebraic/roundoff, time grid, intensity interpolation, boundary exit, finite-state policy loss, Monte Carlo error and model calibration uncertainty must remain distinct.
5. **Empirical research:** wait for the user's authorised NASDAQ ITCH extraction and independently audit it before applying any market-data calibration to the HJB.

## Selected mathematical sources and attribution

- Hawkes branching/Poisson-cluster interpretation: Bacry, Mastromatteo and Muzy (2015), *Hawkes Processes in Finance*, https://arxiv.org/abs/1502.04592; recent readable discussion of multivariate Poisson-cluster representation: https://onlinelibrary.wiley.com/doi/full/10.1111/sjos.70030.
- Poisson Galton-Watson total progeny (Borel law), e.g. S. Roch, *Modern Discrete Probability*, Chapter 6: https://web.math.wisc.edu/~roch/mdp/roch-mdp-full.pdf.
- Generalized Poisson/Lagrangian Poisson distribution (the explicit mass formula, established earlier by Consul and Jain): https://pmc.ncbi.nlm.nih.gov/articles/PMC12945936/.
- The conventional global monotone-scheme framework: Barles and Souganidis (1991), applicable here only after separately verifying the assumptions of the actual nonlocal operator.

**No new published theory, continuous-HJB convergence, empirical validation, trading edge or formal machine-checked/interval-certified decimal enclosure is claimed.**
