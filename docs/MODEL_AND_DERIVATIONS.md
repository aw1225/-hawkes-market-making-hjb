# Model and independent mathematical derivations

## 1. Information and event conventions

There are two EXOGENOUS order-arrival processes, $N^0$ for incoming market sells (eligible to execute our bid), and $N^1$ for incoming market buys (eligible to execute our ask). $N^r$ includes all eligible incoming market orders, not just our own fills. Conditional intensities are predictable *before* each jump.

The memory dynamics are $d\lambda=-\beta(\lambda-\mu)dt+A\,dN$. The entry $A_{ij}$ is the increase in the conditional intensity of event type $i$ when an event of type $j$ occurs; **events add columns of $A$**, not rows. Assume $\mu\ge0$, $A\ge0$, $\beta>0$ and $\rho(A/\beta)<1$. All Phase-1 path simulations begin at $\lambda_0=\mu$ (a **nonstationary start**).

Between jumps the exact deterministic flow is

$$\lambda(t+u)=\mu+e^{-\beta u}(\lambda(t^+)-\mu).$$

The intensity jumps whenever an exogenous market-order event occurs, regardless of whether it would fill our quote.

## 2. Two independent event simulators

**Ogata thinning:** On an inter-event interval and with $\lambda(t^+)\ge\mu$ componentwise, $\sum_r\lambda_r(t^+)$ bounds the total future intensity until the next accepted event. Draw candidate waits from this dominating exponential clock, decay the intensities exactly, accept with probability $\sum_r\lambda_r(t^-)/\sum_r\lambda_r(t_\mathrm{last}^+)$ and select mark $r$ with conditional probability $\lambda_r(t^-)/\sum_s\lambda_s(t^-)$. Rejected candidates still advance time and decay the intensity. This is the Lewis/Ogata conditional-intensity construction.

**Branching process:** Independently, simulate type-$j$ baseline immigrants from a Poisson process with rate $\mu_j$. An event of type $j$ at time $t$ produces children of type $i$ from an inhomogeneous Poisson process of rate $A_{ij}e^{-\beta(u-t)}$ for $u>t$. Up to $T$, the number of such children is Poisson with mean

$$\frac{A_{ij}}{\beta}[1-e^{-\beta(T-t)}],$$

and child delays are sampled from a suitably truncated exponential distribution. Recursively generate all descendants. This second implementation does **not** use the Ogata accept/reject procedure.

Simulation equivalence is tested only in a distributional sense (moments and uncertainties), not as pathwise equality.

## 3. Exact intensity-compensator likelihood

For event times $t_n$ and marks $r_n$, define $H_{n,j}=\sum_{m<n:r_m=j}e^{-\beta(t_n-t_m)}$. Then the PRE-event component intensity is

$$\lambda_{r_n}(t_n^-)=\mu_{r_n}+\sum_j A_{r_n j}H_{n,j}.$$

Starting at $\lambda_0=\mu$, the exact log likelihood on $[0,T]$ is

$$
\ell(\mu,A\mid N,\beta)
= \sum_n\log\left[\mu_{r_n}+\sum_j A_{r_nj}H_{n,j}\right]
- T\sum_i\mu_i
-\sum_{i,j}A_{ij}G_j,
$$

where

$$G_j=\sum_{n:r_n=j}\frac{1-e^{-\beta(T-t_n)}}{\beta}.$$

There is **no numerical integration** in this formula. For a nonbaseline initial intensity, include $(\lambda_0-\mu)_i[1-e^{-\beta T}]/\beta$ in the integral, as the code does.

For fixed $\beta$, the negative log likelihood is convex in the nonnegative parameter vector $(\mu,A)$, over the positive-intensity domain, because its nonlinear part is a sum of $-\log$ of positive affine functions. The analytical derivatives are

$$\frac{\partial[-\ell]}{\partial\mu_i}=T-\sum_{n:r_n=i}\frac1{\lambda_i(t_n^-)},$$

$$\frac{\partial[-\ell]}{\partial A_{ij}}=G_j-\sum_{n:r_n=i}\frac{H_{n,j}}{\lambda_i(t_n^-)}.$$

Our initial calibration restricts $\sum_j A_{ij}\le0.97\beta$ for each row. Since $A\ge0$, this is a convenient **sufficient** spectral-stability condition, not a necessary condition; it can exclude otherwise valid parameters. We fix $\beta$ to its generating value. The fit is not yet a complete joint-decay calibration or an empirical model-selection study.

The time-rescaling increments are the integrated total intensity between successive events, $u_n=\int_{t_{n-1}}^{t_n}\sum_r\lambda_r(s)ds$. Their model-implied distribution is $\operatorname{Exp}(1)$ (terminal censored interval omitted). The code evaluates each such integral analytically and conducts a KS diagnostic. A non-rejection is not confirmation of the true model.

## 4. Exact conditional mean-intensity benchmark

Taking expectations in the Hawkes SDE gives

$$m'(t)=(A-\beta I)m(t)+\beta\mu,\qquad m(0)=\lambda_0.$$

Put $B=A-\beta I$. Since $\rho(A/\beta)<1$, $B$ is invertible and $\bar\lambda=(I-A/\beta)^{-1}\mu$. Then

$$m(t)=\bar\lambda+e^{Bt}(\lambda_0-\bar\lambda),$$

and the exact expected count vector over $[0,T]$ is

$$\boxed{\mathbb E N_T=T\bar\lambda+B^{-1}(e^{BT}-I)(\lambda_0-\bar\lambda).}$$

In particular, the nonstationary initial state $\lambda_0=\mu$ is **not** interchangeable with $\lambda_0=\bar\lambda$. This analytic count benchmark is independent of both simulators.

## 5. Independent trading-reward benchmark

Suppose market-order events arrive exogenously as above; conditional on arrival of type $r$, our quote at offset $\delta_r\ge0$ fills with probability $p_r(\delta_r)=e^{-k_r\delta_r}$. Ignore price impact, adverse selection, inventory limits, terminal liquidation and running penalties, and assume reference midprice is a martingale. Then per-arrival expected spread revenue is

$$g_r(\delta)=e^{-k_r\delta}\delta.$$

Differentiation gives $g'_r=e^{-k_r\delta}(1-k_r\delta)$, hence $\delta_r^*=1/k_r$ and $g_r(\delta_r^*)=1/(e k_r)$. The exact expected optimal reward is

$$\boxed{J^*=\sum_r\frac{1}{e k_r}\int_0^T m_r(t)dt.}$$

This formula and the simulator use different mathematical routes: the former uses a matrix exponential and the latter generates both exogenous events and independent Bernoulli fills. This is **not a practical profitability estimate**.

For future HJB continuation difference $d$, the instantaneous control problem is $\sup_{\delta\ge0}e^{-k\delta}(\delta+d)$. The exact maximizer is

$$\boxed{\delta^*(d)=\max\{0,k^{-1}-d\}.}$$

The code checks it against an independent bounded scalar optimiser.

## 6. Two exact control problems and one independent numerical ODE

**No-event case:** with zero intensities, inventory $q$ never changes and $v(t,q)=-(\ell+r(T-t))q^2$ where $r=\gamma\sigma^2/2$.

**Constant Poisson inventory problem:** let $A=0$, $\lambda_0=\mu$, $q\in\{-Q,\ldots,Q\}$ and use the **expected-wealth/quadratic-risk objective**. In forward time-to-maturity $\tau=T-t$, the continuation values solve

$$\frac{dV_q}{d\tau}=-rq^2+\mathbf1_{q<Q}\mu_b G_{k_b}(V_{q+1}-V_q)+\mathbf1_{q>-Q}\mu_aG_{k_a}(V_{q-1}-V_q),$$

with $V_q(0)=-\ell q^2$ and $G_k(d)=\sup_{\delta\ge0}e^{-k\delta}(\delta+d)$.

Solve this finite-dimensional ODE with high-tolerance DOP853, then independently with explicit Euler and measure $\max_q|V_q^\mathrm{Euler}-V_q^\mathrm{DOP853}|$ under $\Delta\tau$ refinement. This is a Phase-1 code benchmark; it is **not** identical to the exponentially risk-averse Avellaneda--Stoikov or Guéant--Lehalle--Fernandez-Tapia models.

## 7. What these checks cannot prove

- Path-moment agreement and a favourable KS p-value do not certify all point-process features or empirical market fit.
- A fixed-decay fit to one synthetic sample does not establish identifiable, unbiased parameter recovery across regimes.
- A risk-neutral no-impact spread-profit benchmark cannot measure real trading profitability.
- Poisson ODE refinement does not imply convergence of the planned nonlocal Hawkes HJB solver.
- Published theorems about Hawkes-HJB viscosity solutions do not automatically apply to a truncated discretised implementation; this must be audited separately.
