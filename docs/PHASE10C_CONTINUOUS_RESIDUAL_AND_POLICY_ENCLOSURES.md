# Phase 10C: Continuous-model HJB residual envelopes and Hawkes-history-weighted verification

**Research release v0.15.0 | 15 November 2026 | synthetic stochastic-control setting**

## Executive finding

Phase 10A quantified optimality loss in a *common finite Bellman model*. Phase 10B established a separate *continuous Hawkes first-exit/stopping-policy* value-loss inequality. Neither established a controlled error from the numerical Bellman approximation to the continuous Hawkes-control problem. **Phase 10C now implements that missing logical bridge via an a posteriori continuous HJB residual inequality**, and combines it with Phase 10B's continuous first-exit envelope.

There are two genuinely different results:

1. In the Poisson degeneration, **continuous-time optimal value enclosures** are numerically evaluated using a fully covered temporal residual argument, without any intensity-grid truncation. The known high-tolerance ODE value falls inside each enclosure. The width nearly halves under each time-step doubling.
2. For bivariate Hawkes intensities, an interval extension bounds the nonlinear HJB residual over **every time–intensity prism** of a piecewise-linear-in-time and bilinear-in-intensity reconstruction. A second, *history-count-weighted* residual inequality exploits **exogenous** Hawkes arrivals and Phase 10B's branching domination. Combined with the continuous first-exit envelope, this provides an analytical enclosure for the **unbounded continuous model's initial optimal value** and a continuous greedy-policy regret allowance, **subject to the listed model assumptions**.

**Scientific negative finding:** At currently affordable grids these enclosures remain too loose to certify the extraordinarily small finite-grid policy regrets reported in Phase 10A. In fact, the independent risk-free-spread expectation bound is tighter than the computed Phase 10C envelope at the tested baseline state. This stage establishes a sound methodology and clear numerical obstacle, *not* an accurate certified continuum value or an original published theorem.

All decimals below use standard IEEE floating-point operations, without outward-rounded interval arithmetic or a machine-checked proof. The *underlying inequalities* are analytical; the displayed decimal endpoints are **not formal numerical certificates**.

## 1. Market model and nonlocal HJB

The two exogenous marked market-order intensities obey

\[
 d\lambda_t=-\beta(\lambda_t-\mu)\,dt+A\,dN_t, \qquad A\ge0,
 \quad \rho(A/\beta)<1, \quad \lambda_0=\mu.
\]

Mark 0 is a market sell and possible bid fill (\(\Delta q_0=+1\)); mark 1 is a market buy and possible ask fill (\(\Delta q_1=-1\)). The maker posts \(\delta_r\ge0\), with conditional fill probability \(e^{-k_r\delta_r}\), while **all** arrivals update the Hawkes intensity, including nonfills. The compensated mid-price jumps satisfy \(j_0\le0\), \(j_1\ge0\), and their predictable pre-existing-inventory gains cancel in the expected-wealth objective. We retain inventory \(|q|\le Q\) and running/terminal costs \(c q^2\) and \(\ell q_T^2\).

Let \(U(\tau,q,z)\) represent a candidate value with time to maturity \(\tau\). The exact **continuous** operator is

\[
\begin{aligned}
 F[U](\tau,q,z) ={}& -\beta(z-\mu)\cdot\nabla_z U(\tau,q,z)-c q^2\\
 &+\sum_{r=0}^1 z_r\Big[U(\tau,q,z+A_{\cdot r})-U(\tau,q,z)\\
 &\hspace{23mm}+\mathbf1_{|q+\Delta q_r|\le Q}
  G_{k_r}\big(U(\tau,q+\Delta q_r,z+A_{\cdot r})
           -U(\tau,q,z+A_{\cdot r})+\Delta q_r j_r\big)\Big],
\end{aligned}
\]

where \(G_k(d)=\max_{\delta\ge0}e^{-k\delta}(\delta+d)\) and the maximizer is \(\delta^*=\max(0,k^{-1}-d)\). Terminal data are \(U(0,q,z)=-\ell q^2\).

### A well-defined continuous stopped problem

Fix the rectangle \(D=[\mu_0,b_0]\times[\mu_1,b_1]\) and \(\tau_b=\inf\{t:\lambda_t\notin D\}\). Quotes may execute at the **event causing exit**, because they were posted before it. **After** exit the maker never fills another order. Because the compensated reference-price increments have zero conditional expected wealth effect, the exact continuation of this no-fill rule is

\[
  B(\tau,q)=-(\ell+c\tau)q^2.
\]

Outside-state entries in the *continuous* HJB operator are assigned this exact continuation. This is a theoretical stopped control problem; it must not be silently equated with any finite-grid computation.

## 2. Residual verification theorem and proof sketch

Let \(\widetilde U\) be an interpolation of numerical Bellman snapshots, **linear in** \(\tau\) and **bilinear in** \(z\). It is bounded, continuous and piecewise differentiable on the closed intensity domain. We extend it outside by the exact no-fill continuation \(B\), and require exact terminal data. Define the continuous HJB residual

\[
 R(\tau,q,z)=\partial_\tau\widetilde U(\tau,q,z)-F[\widetilde U](\tau,q,z).
\]

Suppose we can bound its positive and negative parts *throughout* the domain, not merely at selected nodes. Write \(r_+(\tau,z)=\sup_q\max(0,R(\tau,q,z))\) and \(r_-(\tau,z)=\sup_q\max(0,-R(\tau,q,z))\). For the true **stopped** continuous value \(V_b^*\), started at \((q_0,\mu)\), the verification/compensator identity yields

\[
 \boxed{\widetilde U(T,q_0,\mu)-\mathbb E\!\int_0^{T\wedge\tau_b}r_+(T-t,\lambda_t)\,dt
 \ \le\ V_b^*(T,q_0,\mu)\ \le\
 \widetilde U(T,q_0,\mu)+\mathbb E\!\int_0^{T\wedge\tau_b}r_-(T-t,\lambda_t)\,dt.}
\]

**Why:** For any admissible preposted-quote policy \(\pi\), its frozen controlled generator satisfies \(F^\pi[\widetilde U]\le F[\widetilde U]\). Apply the piecewise-deterministic change-of-variables/Dynkin formula up to the first exit (bounded intensities ensure integrability); terminal and post-exit continuation terms match exactly. This upper-bounds \(J^\pi-\widetilde U\) by the negative-residual integral. A measurable policy that *greedily maximises the exact continuous generator of* \(\widetilde U\) attains equality in \(F^\pi[\widetilde U]=F[\widetilde U]\) before exit, yielding the lower inequality. Piecewise nonsmooth grid interfaces are handled via the absolutely continuous deterministic intensity paths and one-sided directional derivatives almost everywhere; this still warrants external proof review for publication.

The derivation does **not** assume the computed value is already an accurate HJB solution, does **not** require simulated sample means, and does not assert a generic Barles–Souganidis convergence theorem for our unbounded nonlocal operator.

### Continuous greedy-policy regret

The above construction also implies, for the **continuous feedback quotes** greedily extracted from \(\widetilde U\) and stopped after exit,

\[
 0\le V_b^*-J_b(\pi_{\widetilde U})
 \le \mathbb E\!\int_0^{T\wedge\tau_b}(r_++r_-)(T-t,\lambda_t)\,dt.
\]

This is not a regret estimate for Phase 10A's *discrete-time* policy surface. Those policies differ, notably in the treatment of deterministic intensity drift within each numerical time step.

## 3. Global residual coverage over every spacetime prism

For every adjacent pair of times, every 2D intensity cell and each allowed inventory level, the code encloses the residual by straightforward interval arithmetic:

- \(\partial_\tau\widetilde U\): extrema of the bilinear time-difference at the four spatial corners;
- \(\partial_{z_i}\widetilde U\): extrema of slopes over the cell's opposite-coordinate endpoints and the two time snapshots;
- Hawkes drift and event intensity factors: interval multiplication retaining signs;
- post-event \(\widetilde U(z+A_{\cdot r})\): exact extreme bounds for the bilinear interpolant on intersections of the shifted rectangle with ALL crossed interpolation-grid lines, plus the no-fill continuation if any part leaves the domain;
- the nonlinear execution gain \(G_k\): monotonicity applied to an interval enclosure of the post-arrival continuation-value difference.

By partitioning the finite domain and inspecting **all** cells, the real-arithmetic bound applies to every interior point even where \(\widetilde U\) has piecewise nonsmooth derivatives. Extra spatial subcell subdivisions tighten these deterministic ranges but increase cost.

## 4. A sharper exogenous-history-weighted residual bound

A uniform supremum residual is unnecessarily harsh. The Hawkes process is exogenous to our quotes; hence a probability bound for the intensity state is valid for **all** dealer policies. With \(a_i=\max_r A_{ir}\) and \(N_\Sigma(t)=\sum_rN_r(t)\), its pathwise intensity obeys

\[
 \lambda_i(t)\le\mu_i+a_i N_\Sigma(t).
\]

On each time slab indexed by \(j\), define a nondecreasing sequence \(s_{j,n}^{\pm}\) that bounds the corresponding one-sided residual **over all inventory values** and over \(z_i\le\min(b_i,\mu_i+a_i n)\). Use the exact state \(z=\mu\) when \(n=0\), and the global residual envelope after the necessary exit-event threshold \(K\). Set

\[
 a(t)=t\sum_r\mu_r,\qquad \chi=\max_r\sum_i A_{ir}/\beta<1.
\]

The generalized Poisson population \(Z_t\) of the dominating immigration–branching process has \(\mathbb P(N_\Sigma(t)\ge n)\le\mathbb P(Z_t\ge n)\), where

\[
 P(Z_t=0)=e^{-a(t)},\qquad
 P(Z_t=n)=\frac{a(t)[a(t)+\chi n]^{n-1}}{n!}e^{-a(t)-\chi n}.
\]

For each physical-time slab, take the **later** physical time \(t_j^+\), which conservatively bounds all arrival-count tails within it. Then

\[
 \mathbb E[r_\pm(T-t,\lambda_t)]
 \le s_{j,0}^{\pm}
 +\sum_{n=1}^{K}(s_{j,n}^{\pm}-s_{j,n-1}^{\pm})
 \mathbb P(Z_{t_j^+}\ge n).
\]

Summing the slab width times the right-hand side gives two explicit quantities \(E_+,E_-\). Consequently,

\[
 \boxed{\widetilde U(T,q_0,\mu)-E_+\le V_b^*(T,q_0,\mu)
 \le\widetilde U(T,q_0,\mu)+E_- .}
\]

This weighting requires \(\lambda_0=\mu\), **empty Hawkes prehistory**, \(A\ge0\), and the stronger maximum column-sum bound \(\chi<1\). The code rejects a nonbaseline initial intensity for this option. The deterministic residual calculation itself does not require \(\chi<1\).

## 5. Completing the unbounded-model inequality

The Phase 10B coupling bounds the continuous optimal value forgone by ceasing to quote after first exit:

\[
 0\le V_\infty^*-V_b^*\le B_{\rm exit}(b).
\]

Combining independent inequalities, with the **same** generator, horizon, inventory model and cap,

\[
 \boxed{\widetilde U(T,q_0,\mu)-E_+
 \le V_\infty^*(T,q_0,\mu)
 \le\widetilde U(T,q_0,\mu)+E_-+B_{\rm exit}(b).}
\]

Furthermore, for the concrete feasible policy that quotes greedily against \(\widetilde U\) until first exit and then stops filling,

\[
 \boxed{V_\infty^*-J_\infty(\pi_{\widetilde U},{\rm stop})
 \le E_++E_-+B_{\rm exit}(b).}
\]

We also intersect with two independent analytical facts: never filling gives \(J\ge-(\ell+cT)q_0^2\); and the adverse-direction jump-cost and nonnegative-inventory-penalty model has \(V_\infty^*\le\sum_r\mathbb E N_r(T)/(e k_r)\), using the analytic conditional integrated Hawkes mean. These checks prevent reporting an unnecessarily bad interval when an elementary bound is tighter.

**Limitations:** These are mathematically based inequalities but NOT outward-rounded numerical enclosures, and the piecewise-derivative verification argument has not been independently peer reviewed. The numerical result pertains to **continuously preposted quotes extracted from the interpolated value**, not the discrete policy evaluated in Phase 10A. The controls are idealised, fill probabilities are synthetic, and no measured market price impact or execution queue is included.

## 6. Independently verified Poisson special case

Use \(Q=2\), \(T=1.4\), arrival rates \((1.05,0.90)\), \(k=(2.1,2.2)\), \(\ell=0.09\), \(c=0.038\), zero excitation and zero adverse-selection jumps. An independent high-tolerance DOP853 ODE obtains \(V^*(T,0)=0.3761031358001284\).

For the piecewise-linear interpolation of explicit Euler inventory HJB values, \(G_k\) is 1-Lipschitz in its continuation difference, which yields a directly calculable **time-wise residual Lipschitz modulus**. A refined midpoint quadrature plus an analytic remainder upper-bounds the *entire* continuous residual integral, not just sampled residuals.

| Steps | Residual lower | Euler value | Residual upper | Total interval width |
|---:|---:|---:|---:|---:|
| 40 | 0.375909706 | 0.376290505 | 0.377767403 | 0.001857697 |
| 80 | 0.376006899 | 0.376196324 | 0.376932295 | 0.000925396 |
| 160 | 0.376055131 | 0.376149607 | 0.376516977 | 0.000461846 |
| 320 | 0.376079162 | 0.376126341 | 0.376309873 | 0.000230711 |

The exact ODE value lies inside every interval. Separate tests establish this across all five initial inventory states and against an independently integrated Poisson adverse-selection ODE.

## 7. Bivariate Hawkes experiment: quantitative evidence and negative finding

The synthetic Phase 4–10 parameters are \(\mu=(1.05,0.90)\), \(A=((0.48,0.13),(0.10,0.42))\), \(\beta=1.30\), \(T=1.4\), \(Q=2\), \(k=(2.1,2.2)\), \(\ell=0.09\), \(c=0.038\), \(j=(-0.34,+0.30)\), and \(q_0=0,\lambda_0=\mu\). Grids have 7 intensity nodes per axis and 50 time steps. A second run subdivides each spatial cell into four residual-checking boxes without changing the solved HJB grid.

| Intensity cap | Residual subboxes per base cell | Global stopped residual interval width | Hawkes-history-weighted stopped width | Phase 10B exit-loss allowance | Combined weighted unbounded width |
|---:|---:|---:|---:|---:|---:|
| 4.5 | 1 | 7.304712 | 1.205224 | 0.491476 | 1.696699 |
| 6.5 | 1 | 15.552971 | 1.468981 | 0.205608 | 1.674590 |
| 8.5 | 1 | 27.469500 | 1.813891 | 0.080117 | 1.894008 |
| 8.5 | 4 | 17.150704 | 0.943625 | 0.080117 | 1.023742 |

At the last, refined-subbox setting, \(\widetilde U(T,0,\mu)=0.239034783\); the **history-weighted unbounded raw enclosure** is approximately **[-0.189163, 0.834579]**, width **1.023742**. A separate exact mean-intensity reward upper bound is **0.603899**, while never filling from \(q_0=0\) yields value **0**. Intersecting sound bounds therefore gives **[0, 0.603899]**, which is **not tight** around the computed HJB value \(\approx0.239\).

The continuous greedy-stopped-policy regret allowance is the same \(1.023742\) (its component sum), much larger than Phase 10A's measured finite-grid regret \(\sim 10^{-9}\). This is **not a contradiction**: Phase 10A and Phase 10C address different mathematical objects. Large interval dependency over post-jump interpolation and high-intensity corners dominates the Phase 10C conservative envelopes. Increasing the domain while holding the grid extremely coarse can actually WIDEN the residual interval, despite improving the exit probability bound. Thus domain expansion, grid refinement and residual subdivision must be varied independently.

No Phase 10C numerical experiment has *certified the exact continuous policy to be near optimal*. Any such claim would be premature.

## 8. Verification, source modules and reproduction

New code:

- `src/hawkes_mm/phase10c_residual.py`: Poisson continuous residual enclosures, exhaustive Hawkes spacetime-prism checks, Hawkes-history weighting, Phase 10B exit combination, analytical bounds and continuous greedy-stopped-policy regret allowance;
- `tests/test_phase10c_residual.py`: independent Poisson ODE comparisons, adverse-jump checks, every initial inventory, random interior Hawkes residual spot checks, interval arithmetic sanity checks, subdivision monotonicity, no-trading exact case, initial-intensity guards, analytic bound intersection, and policy-regret formula;
- `experiments/10c_continuous_residual_enclosure.py`: fixed synthetic protocol, deterministic CSVs and illustrations;
- `results/phase10c/`: parameter-labelled outputs and plots.

Reproduction from the repository root:

```powershell
py -m pip install -e ".[dev]"
$env:OPENBLAS_NUM_THREADS = "1"
py -m pytest -q
py experiments/10c_continuous_residual_enclosure.py
py scripts/verify_sha256.py
```

The script does not require original vendor CSVs or Nasdaq ITCH. Existing Phases 0–10B are retained. No claims are made about measured financial profitability, empirically identified price jumps, full continuous viscosity-solution convergence or proof-assistant-certified decimal endpoints.

## 9. Next research directions

1. **Interval Taylor/Lipschitz dependency control** for the nonlocal jump and bilinear interpolation terms, especially in rarely reached high-intensity corners. The present interval method is correct but much too conservative for certification near \(10^{-3}\), let alone \(10^{-9}\).
2. **More precise exogenous Hawkes occupation envelopes**, preferably using multitype branching or a nonnegative semigroup/verified forward intensity solver, rather than a single-type total-event overcount.
3. **State-dependent residual penalties**, not a single global inventory maximum. Any policy-weighted argument must be uniformly valid over the controlling strategy, or explicitly evaluate a fixed policy.
4. **Outward-rounded interval evaluation** of all numeric extrema and branching tails, with tests adversarial to grid boundaries and machine precision.
5. **Longer horizons, stronger excitation, near-boundary initial states.** The baseline-start branching certificate must NOT be applied to high initial intensities without a separate initial-history extension.
6. Continue independent-day NASDAQ empirical analysis only when properly reconstructed and provenance-verified new trading dates arrive. Those data are not used in this numerical release.

## References and precedent

The basic Hawkes-cluster representation and matrix-exponential dynamics are standard (e.g. Bacry, Mastromatteo and Muzy, *Hawkes Processes in Finance*, 2015). The continuous-process compensated generator and verification idea belong to established Markov jump/PDMP stochastic-control theory, while the specific interval implementation and exogenous-count weighting here are **project-specific verification constructions**, not claims of a new mathematical theorem. See also Davis, *Markov Models and Optimization* (1993) for PDMP methods and the established Barles–Souganidis monotonicity/stability/consistency framework, which is not automatically a theorem for our unbounded nonlocal scheme. The Phase 0–10B source archive retains the full prior-art audit.
