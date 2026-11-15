# Stage 02 mathematical proof appendix

This appendix concerns the exact stochastic model behind the v0.17 code. It proves conditional real-arithmetic comparisons. It does not certify the floating-point endpoints or prove a grid-convergence rate. Source crosswalk: src/hawkes_mm/hawkes_hjb.py, phase10c_residual.py, phase10d_bernstein.py, and hawkes_tail_certificate.py.

## A. Model, compensation, and reduced generator

Let $N^r$, $r=0,1$, be exogenous simple marked point processes with predictable pre-event intensities $\lambda_r(t-)$ and
\[
 d\lambda_t=-\beta(\lambda_t-\mu)\,dt+A\,dN_t.
\]
The entry $A_{ir}\ge0$ is the increase in intensity $i$ caused by mark $r$. Assume $\lambda_0=\mu$ and empty prehistory. The unbounded-process comparison below requires $\chi=\max_r\sum_i A_{ir}/\beta<1$, which ensures finite dominating cluster sizes and nonexplosion. The stopped comparison needs only bounded pre-exit rates. Quotes $\delta_r(t)\ge0$ are predictable and finite. At a mark-$r$ event, an allowed inventory transition fills with conditional probability $e^{-k_r\delta_r}$, independently of future information. Write $d_0=+1$ for a bid fill after a market sell and $d_1=-1$ for an ask fill after a market buy. Adverse midprice jumps satisfy $j_0\le0$ and $j_1\ge0$.

Take
\[
 dS_t=\sigma\,dW_t+\sum_r j_r\{dN^r_t-\lambda_r(t-)\,dt\}
\]
and maximize expected $X_T+q_TS_T-\ell q_T^2-\int_0^T c q_t^2dt$, with $|q|\le Q$ and $\ell,c\ge0$. On a mark-$r$ event, a fill changes cash by $-d_r S_{t-}+\delta_r$, inventory by $d_r$, and price by $j_r$. The marked-to-market wealth jump is $q_{t-}j_r+I_{\rm fill}(\delta_r+d_rj_r)$. The predictable price-compensator drift is $-q_{t-}\sum_r\lambda_rj_rdt$, cancelling the old-inventory jump contribution in expectation. Bounded predictable inventory also makes its Brownian gain mean zero.

For a continuation $U(\tau,q,z)$ in time to maturity $\tau$, the reduced controlled operator is
\[
\begin{aligned}
F^\pi[U]={}&-\beta(z-\mu)\cdot\nabla_zU-cq^2\\
&+\sum_r z_r\Big[U(\tau,q,z+A_{\cdot r})-U(\tau,q,z)\\
&\quad+\mathbf1_{\{|q+d_r|\le Q\}}e^{-k_r\delta_r}
\{\delta_r+d_rj_r+U(\tau,q+d_r,z+A_{\cdot r})
                  -U(\tau,q,z+A_{\cdot r})\}\Big].
\end{aligned}
\]
All exogenous arrivals update intensity, including nonfills. The gain $G_k(d)=\sup_{\delta\ge0}e^{-k\delta}(\delta+d)$ has optimizer $\delta^*=(k^{-1}-d)_+$ and equals $e^{kd-1}/k$ for $d\le k^{-1}$, or $d$ otherwise. Both adverse shifts $d_rj_r$ are nonpositive. Terminal data are $U(0,q,z)=-\ell q^2$. These signs match hawkes_hjb.py:149–159 and adverse_selection.py:171–200. The finite solver uses start-of-step event weights $\Delta t z_r$, exact deterministic decay over that step, and then an event jump; it is a first-order time approximation.

## B. Stopped-process residual proposition and proof

Let $D=[\mu_0,b_0]\times[\mu_1,b_1]$ with $b_i>\mu_i$, and let $\tau_D$ be the first exit time of $\lambda$ from $D$. The quote already posted may fill at the event that causes exit. Afterwards, no further fills occur. Fixed inventory and the compensated price imply the exact post-exit continuation
\[
 B(\tau,q)=-(\ell+c\tau)q^2.
\]

Let $u(\tau,q,z)$ be bounded and continuous on $[0,T]\times D$, piecewise $C^1$ in time and piecewise bilinear in $z$, with bounded one-sided derivatives and exact terminal data $u(0,q,z)=-\ell q^2$. For a post-event state inside $D$, use $u$; for one outside, use $B$. At an event landing exactly on the cap, use the inside branch. Put $F[u]=\sup_\pi F^\pi[u]$ and $R=u_\tau-F[u]$ where the directional derivative exists. Suppose measurable $r_+,r_-\ge0$ dominate $R_+$ and $(-R)_+$ for every inventory and for almost every physical time on each pre-exit path, with finite expected integrals.

**Proposition.** At initial state $(q_0,\mu)$,
\[
u(T,q_0,\mu)-E\int_0^{T\wedge\tau_D}r_+(T-t,\lambda_t)\,dt
\le V_D^*(T,q_0,\mu)
\le u(T,q_0,\mu)+E\int_0^{T\wedge\tau_D}r_-(T-t,\lambda_t)\,dt.
\]
The continuous policy greedily maximizing $F^\pi[u]$ before exit and stopping fills afterwards has regret at most the sum of the two residual integrals.

**Proof.** Between jumps, $z(t)=\mu+e^{-\beta(t-s)}(z(s)-\mu)$. The composition $t\mapsto u(T-t,q,z(t))$ is absolutely continuous because $u$ is continuous and piecewise Lipschitz. A flow crosses each finite time or spatial grid interface at isolated times unless it remains on an interface; along a persistent interface, the restriction of the continuous interpolant has a well-defined tangential derivative. Hence the directional chain rule holds almost everywhere. At a jump, evaluate the pre-event quote and the specified inside or outside post-event continuation. Localize at $T\wedge\tau_D$. Bounded pre-exit rates and inventory make the compensated Dynkin identity integrable; the endpoint is exact by the terminal condition and $B$. For any admissible policy $\pi$,
\[
J_D(\pi)=u(T,q_0,\mu)
-E\int_0^{T\wedge\tau_D}\{u_\tau-F^\pi[u]\}(T-t,q_t,\lambda_t)\,dt.
\]
Since $F^\pi[u]\le F[u]$, the integrand is at least $R\ge-r_-$, giving the upper bound after taking the supremum. The feedback quote $\delta_r=(k_r^{-1}-d_r[u])_+$ attains the scalar maximum. It is Borel and bounded on compact $D$, so the pre-event feedback is predictable. For it, the integrand equals $R\le r_+$, giving the lower bound. Subtracting yields the regret inequality. The Hawkes intensity is exogenous to quotes, so the same intensity-occupation envelope applies to all policies. □

**Interfaces and cap faces.** An internal interpolation interface contributes no local-time term: the intensity has finite-variation paths between jumps and $u$ is continuous there. An upper cap cannot be crossed by deterministic drift because $z_i\ge\mu_i$ and $\dot z_i=-\beta(z_i-\mu_i)\le0$. The outside extension need not equal the inside value at the cap because exit is by a jump, handled explicitly. At a shifted cap surface $z_i=b_i-A_{ir}$, the nonlocal continuation can switch discontinuously between $u$ and $B$. A deterministic path spends zero Lebesgue time there unless this surface coincides with its fixed baseline face, $b_i-A_{ir}=\mu_i$. The current Bernstein evaluator rejects this coincidence at phase10d_bernstein.py:188–194. Thus its midpoint branch choice supplies the required almost-everywhere path coverage under that exclusion; it does not prove pointwise coverage of every exceptional boundary face.

## C. Prism, occupation, and unbounded comparisons

Split each source cell at all original and shifted knots, including shifted caps. On an open subprism, pre- and post-jump continuation values are multiaffine in normalized time and spatial coordinates. A continuation difference $d_r$ has its extrema at prism vertices. Convexity of $G_k$ makes a tangent a lower affine support and the endpoint secant an upper affine support. Substituting these into $R=u_\tau-F[u]$ yields bounding polynomials of multidegree at most $(1,2,2)$. Every polynomial lies between its minimum and maximum tensor Bernstein coefficients. This proves a full-prism residual enclosure in exact real arithmetic. The upper gain gives the lower residual, and conversely, as implemented at phase10d_bernstein.py:157–161.

For occupation weighting, $\lambda_i(t)\le\mu_i+a_iN_\Sigma(t)$ pathwise with $a_i=\max_rA_{ir}$. Under $\chi=\max_r\sum_iA_{ir}/\beta<1$, each event's total offspring is dominated by Poisson$(\chi)$, and immigrants over $[0,t]$ have Poisson mean $t\sum_r\mu_r$. Complete dominating clusters bound the actual finite-horizon count. If $s_{j,n}^{\pm}$ is a nondecreasing residual envelope after at most $n$ events, the tail-sum identity
\[
E\,s_{j,N}^{\pm}=s_{j,0}^{\pm}
 +\sum_{n\ge1}(s_{j,n}^{\pm}-s_{j,n-1}^{\pm})P(N\ge n)
\]
and the dominating count tails produce allowances $E_+,E_-$. The later physical endpoint of each time slab bounds its tails. Empty prehistory and $\lambda_0=\mu$ are required.

At the first exit, post-jump intensity is bounded componentwise by $b+\max_r A_{\cdot r}$. Couple any unbounded policy to a stopped copy using identical events and fills through the exit-causing event, then suppress later fills. Future spread reward per event is at most $1/(ek_r)$; adverse fill jumps cannot increase it, and the largest possible inventory-penalty saving is $Q^2(\ell+cT)$. Conditional mean event counts from the bounded post-exit intensity give a uniform conditional loss. Multiplying by the branching exit-probability bound gives $0\le V_\infty^*-V_D^*\le B_{\rm exit}$. Therefore the unbounded value is between $u-E_+$ and $u+E_-+B_{\rm exit}$. The *continuous greedy stopped policy* has regret at most $E_++E_-+B_{\rm exit}$; this is distinct from finite-grid policy regret.

## D. Independently solved continuous benchmark and arithmetic status

Set $A=0$, $\mu=(\mu_0,0)$, $Q=1$, $\ell=c=j_0=j_1=0$, and start at $q=0$. Only a bid can fill, after which $q=1$ is absorbing. Thus $V_1(\tau)=0$ and
\[
V_0'(\tau)=\mu_0G_k(-V_0)=\frac{\mu_0}{ek}e^{-kV_0},
\qquad
V_0(\tau)=k^{-1}\log(1+\mu_0\tau/e).
\]
For $\mu_0=0.7$, $k=2$, $T=1.2$, the exact value is **0.13463889795204192**. The independent high-accuracy Poisson ODE returns 0.13463889795204123. Its continuous residual interval, evaluated in floats, is **[0.13428534562558075, 0.13499238977904413]**. A new regression test verifies containment. A second new test checks the independently derived no-fill candidate residual $R=-\sum_r z_rG_{k_r}(-[\ell+c\tau]+d_rj_r)$ at $q=0$ against the Hawkes shifted-prism evaluator, including cap-crossing jumps. Tests support software coherence; they do not prove the general proposition.

The stored Phase 10D/10E endpoints use ordinary IEEE NumPy/SciPy operations. The $2\times10^{-12}$ cushion at phase10d_bernstein.py:162–165 is heuristic. The scalar directed-rounding gain module does not outward-round every grid partition, Bernstein coefficient, branching tail, matrix exponential, and final sum. The real-arithmetic propositions above therefore do **not** turn stored decimal intervals into machine-certified numerical bounds. No general unbounded-grid convergence theorem follows.
