# Final independent proof audit

Review scope: paper/PROJECT2_FULL_MANUSCRIPT.tex, canonical source modules, Stage 02 proof appendix and the claims ledger. No manuscript, source, result, test or archive was changed. All line numbers below refer to the currently reviewed files. “VERIFIED” means the mathematical statement was independently derived and its stated assumptions checked at the indicated scope; it does not mean formal proof-assistant verification or outward-rounded numerical certification.

## Verdict from the mathematical review

**READY AFTER CORRECTIONS.** The compensated generator, scalar gain, finite Bellman algebra, occupation identity, conditional stopped verification and exact count factorization are sound at their stated model levels. The finite-offset admissibility conflict requires an explicit mathematical correction before freezing: the manuscript currently asserts an exact stopped-policy emulation that is unavailable in its stated control class. A short no-quote extension or limiting-policy lemma repairs the value bounds. The branching/exit section also needs explicit formulas and an actual derivation of its advertised computable allowance. These are bounded proof and exposition corrections; no contradictory central numerical result was established.

## Theorem-by-theorem assessment

| Classification | Statement | Independent verification and evidence |
|---|---|---|
| VERIFIED | Compensated wealth identity, equations cash/wealthjump/operator, paper lines 105–153 and 709–723 | Product-jump expansion gives old-inventory term $q_-j_r$ and new-inventory fill term $I(\delta_r+\Delta q_rj_r)$. Conditional expected old-inventory jumps cancel the predictable price drift. Mark 0 increases inventory and has shift $j_0\le0$; mark 1 decreases inventory and has shift $-j_1\le0$. All events shift intensity by columns, including nonfills. Source: src/hawkes_mm/adverse_selection.py:171–200; hawkes_hjb.py:149–159. |
| VERIFIED | Proposition Scalar execution gain, paper lines 155–168 | Differentiating gives $e^{-k\delta}[1-k(\delta+d)]$; the finite optimizer is $(k^{-1}-d)_+$. Substitution, junction derivative matching, and nonnegative second derivative establish the piecewise formula and convexity. Source: src/hawkes_mm/benchmarks.py:32–44. |
| VERIFIED | Proposition Finite Bellman monotonicity, paper lines 193–203 | A fixed quote yields a Bernoulli convex combination of post-event inventory values plus an affine reward. Interpolation coefficients and event weights are nonnegative under the exact CFL condition. Taking a supremum preserves order. External continuation must be fixed/ordered as stated. Source: hawkes_hjb.py:76–101, 104–164; discrete_policy_audit.py:39–75. |
| VERIFIED | Proposition Action-gap recursion and global finite bound, paper lines 240–254 | Subtract the two affine recursions to obtain $D_j=g_j+P_j^\pi D_{j-1}$; nonnegative substochastic matrices give the sup-norm inequality by induction. Same terminal values and boundary constants are essential. Source: discrete_policy_audit.py:159–206. |
| VERIFIED | Occupation identity and finite-model corollary, paper lines 258–271 and 725–735 | Expanding the backward difference and defining $\nu_{j-1}=\nu_jP_j^\pi$ gives $\nu_ND_N=\sum_j\nu_jg_j$. The source adjoint kills external mass and uses precisely the same prescribed boundary continuation. Source: occupancy_regret.py:22–83,95–135. It is an exact finite-model identity evaluated in floats. |
| VERIFIED, conditional on explicit coverage | Proposition Conditional stopped value and policy comparison, paper lines 305–339 | Correct residual signs follow from the stopped Dynkin identity: $J_D^\pi=u-E\int(u_\tau-F_D^\pi[u])$. For any policy $F^\pi\le F$, so the integrand is at least $-r_-$. A greedy finite quote attains the scalar supremum and makes the integrand $R\le r_+$. Interfaces and exit branches are justified below. This is a conditional analytical comparison, not proof that the stored float residual envelopes are exact. |
| MAJOR | Unbounded/stopped inequality and stopped-policy regret, paper lines 349–360 | The upper coupling estimate has the correct direction and reward/penalty structure. The lower comparison and claim that the stopped policy is itself an admissible unbounded policy conflict with the finite-offset control definition at line 103. See the exact repair below. Source hawkes_tail_certificate.py:89–127 expresses stopping but does not supply the missing finite-offset approximation argument. |
| VERIFIED, with missing manuscript detail | Cluster domination and tail-sum construction, paper lines 342–367 | The column-sum condition, row-maximum pathwise intensity bound, domination direction and nondecreasing tail-sum weights are correct. The manuscript does not give the actual $K$, cluster population law, mean-count formula or $B_{\rm exit}$ expression, so the computable comparison is not fully reproducible from its proof section. Formulas and derivation are supplied below. Source hawkes_tail_certificate.py:14–24,36–72,103–119; phase10d_bernstein.py:233–263. |
| VERIFIED in exact arithmetic, conditional on interface coverage | Proposition Real-arithmetic coupled residual enclosure, paper lines 375–412 | On a fixed source/shifted-target patch, $u$ and continuation differences are affine separately in time and spatial coordinates. Vertex extrema give the gain argument interval; convex tangent/chord inequalities and the minus sign of gain in $R$ give the stated directions. The resulting polynomial degrees are bounded by $(1,2,2)$. Bernstein coefficients give a global polynomial enclosure. Source phase10d_bernstein.py:36–92,95–165. |
| VERIFIED | Proposition Causal factorization, paper lines 527–548 | Each conditional product-Poisson pmf normalizes; repeated summation over the finite chronological test bins normalizes the joint law and logs give the stated score. Fitted morning parameters are already measurable in the history at every held-out bin; they must be regarded as fixed by the time the test begins. No latent Hawkes marginal is invoked. Source binned_count_forecast.py:97–137; experiment 12_binned_count_aapl.py. |
| VERIFIED, with standing-assumption exception | Exact continuous one-sided Poisson benchmark, paper lines 479–489 | With $V_1=0$, $V_0'=\mu_0 e^{-kV_0-1}/k$, integration gives $k^{-1}\log(1+\mu_0\tau/e)$. Direct read-only rerun produced exactly 0.13463889795204192; existing ODE 0.13463889795204123; float residual endpoints [0.13428534562558075,0.13499238977904413]. Paper line 85 assumes both baseline components strictly positive, whereas this benchmark uses $\mu_1=0$. State it as the nonnegative-baseline degeneration or relax that standing assumption. |
| VERIFIED | Transient mean equations, paper lines 669–679 | Expectation of the Hawkes SDE gives $m'=(A-\beta I)m+\beta\mu$. The stable matrix solution and stationary mean formula follow directly; nonstationary initialization is handled correctly. |

## P01 — MAJOR: finite offsets do not provide an exact no-fill control

Paper line 103 restricts admissible quote offsets to finite values. At any enabled side, $\exp(-k_r\delta_r)>0$ for every finite offset. Lines 299 and 353 assert no later fills and exact emulation by an unrestricted policy. This is mathematically inconsistent as written. It also affects line 360: the specified greedy stopped policy is not literally a member of the finite-offset unbounded control class.

**Preferred remedy:** explicitly admit the no-quote action, say $\delta_r=\infty$ with fill probability and execution reward defined as their limits, $p_r(\infty)=0$ and $\lim_{\delta\to\infty}\delta e^{-k_r\delta}=0$. Require quotes to be finite when active. This extension does not change the optimized local gain, because $G_k(d)>0$ for all finite $d$ and its maximizer is already finite. The computational Bellman maximizer and all reported numerical values therefore remain the same. It does make stopped policies admissible in the unbounded comparator.

**Alternative remedy retaining finite offsets:** prove a limiting-policy lemma rather than claiming exact emulation. After exit replace the zero-fill rule by a finite common offset $M$ on allowed sides, keeping the policy identical before and through exit. Let $C_r=E[N_r(T)]<\infty$. The expected number of extra fills is at most $\sum_r e^{-k_rM}C_r$; hence the probability of any extra fill is at most the same sum. Using bounded inventory and the reduced expected-wealth reward, the absolute payoff difference is at most
\[
\sum_r(M+|j_r|)e^{-k_rM}C_r
 +Q^2(\ell+cT)\sum_r e^{-k_rM}C_r \longrightarrow0.
\]
The spread/adverse term uses the compensator and predictable fill intensity; inventory-cost differences vanish unless an extra fill occurs, and their maximum range is $Q^2(\ell+cT)$. This estimate is uniform over the shared pre-exit policy because arrivals are exogenous. It proves $V_\infty^*\ge V_D^*$ at the level of suprema. The upper coupling inequality is already obtained by suppressing fills in the stopped problem and does not require exact emulation in the opposite direction. Under this alternative, the regret claim must refer to the limiting stopped comparator or to finite-offset approximations with an added $\varepsilon_M$ term.

**Effect on the unbounded bounds:** the stated decimal comparison need not change after either proof repair. At present its lower justification is incomplete; the issue is a control-class mismatch, not evidence that a reported endpoint is numerically false. The prior Stage 02 proof appendix repeats the finite-offset/stopping mismatch and should not be treated as an independent resolution.

## P02 — MAJOR: supply the actual branching/exit bound and proof

The source formulas are mathematically reconstructable, but paper lines 343–367 currently supply only a narrative. To make the paper's “explicit exit comparator” self-contained, define $a_i=\max_r A_{ir}$, $\alpha=T\sum_r\mu_r$, $\chi=\max_r\sum_iA_{ir}/\beta$, and
\[
K=\min_{i:a_i>0}\left(\left\lfloor\frac{b_i-\mu_i}{a_i}\right\rfloor+1\right).
\]
If $A=0$, no exit is possible and its allowance is zero. Otherwise $\{\tau_D\le T\}\subseteq\{N_\Sigma(T)\ge K\}$, since $\lambda_i(t)\le\mu_i+a_iN_\Sigma(t)$ and leaving the closed rectangle requires a strict cap exceedance.

For one dominating Poisson($\chi$) family, the total-size pgf $f(s)$ satisfies $f=s\exp(\chi(f-1))$. Compounding a Poisson($\alpha$) number of immigrant families gives population pgf $\exp(\alpha(f-1))$. Lagrange inversion yields
\[
P(Z=0)=e^{-\alpha},\qquad
P(Z=n)=\frac{\alpha(\alpha+\chi n)^{n-1}e^{-\alpha-\chi n}}{n!},\quad n\ge1.
\]
Thus $p_{\rm exit}\le P(Z\ge K)$. This uses complete descendant families for immigrants arriving before $T$, which dominate events actually occurring by $T$; it is not a stationary-prehistory bound.

Put $M=A-\beta I$, $\bar\lambda=(I-A/\beta)^{-1}\mu$, and define the expected future-count vector from initial intensity $z$ over horizon $t$,
\[
C(t;z)=t\bar\lambda+M^{-1}(e^{Mt}-I)(z-\bar\lambda).
\]
At the exit event the post-jump state is at most $b+a$ coordinatewise. The Hawkes process is strongly Markov; $C(t;z)$ is nondecreasing in initial intensity and in horizon, since it integrates a nonnegative intensity and its initial-state coefficient is $\int_0^t e^{Ms}ds$ with nonnegative entries. Therefore a usable bound is
\[
B_{\rm exit}=P(Z\ge K)\left[
  \sum_r\frac{C_r(T;b+a)}{ek_r}+Q^2(\ell+cT)\right].
\]
The coupled copy has identical cash/inventory through the crossing event. Thereafter any unbounded policy gains expected spread at most the count allowance, adverse fill jumps are nonpositive, old-inventory compensated price gains have mean zero, and the possible inventory-penalty saving is bounded by the displayed amount. Apply this inequality first to arbitrary or $\varepsilon$-optimal policies, then take suprema; no unproved exact optimizer existence is required.

The reported source implementation at hawkes_tail_certificate.py:103–119 evaluates these formulas, including the strict floor-plus-one threshold. Add this mathematics to the manuscript and cite the cluster representation/total-progeny source precisely. Tests cannot replace the missing proof text.

## P03 — conditional stopped verification, persistent faces, and envelopes

The Dynkin comparison has the right sign and does not need smoothness of the unknown exact value. Its candidate composition is absolutely continuous because each event-free intensity path is exponential and the candidate is continuous piecewise Lipschitz. Each coordinate crosses a fixed nonbaseline grid level at most once on an event-free interval. On a persistent source face, the normal flow coefficient is zero and the tangential restriction of the continuous interpolant determines the derivative. Hence neither internal spatial knots nor time-slab knots generate an extra finite-variation correction or local-time term.

At an exit-causing jump, the endpoint uses the exact no-fill continuation $B(\tau,q)$ **after** the controlled inventory transition; this includes the possibility of a fill at that event and is consistent with the gain. No deterministic flow can leave an upper cap because its drift points toward $\mu$. A cap landing stays inside the closed rectangle.

The shifted cap surface $z_i=b_i-A_{ir}$ is more delicate because the post-jump continuation can be discontinuous across it. A flow has positive occupation time there only if it coincides with the persistent baseline face. The source rejects $b_i-A_{ir}=\mu_i$ (within its numerical tolerance), phase10d_bernstein.py:188–194. Ordinary shifted internal knots are continuous and are explicitly partitioned. The mathematical exclusion is sufficient for the stated a.e. flow argument; it must remain visible in the theorem and parameter setup.

**Required precision:** Assumption Pathwise residual coverage, paper lines 312–317, should explicitly say that $r_\pm(\tau,z)$ dominate the residual **uniformly for every admissible inventory $q$**, and almost everywhere along pre-exit trajectories. The source does take maxima over every $q$ in phase10d_bernstein.py:223–240; the manuscript should match it. A statement covering only visited intensity coordinates without uniform inventory would not justify the policy-independent expectation in the proposition.

## P04 — Bernstein and arithmetic boundary

The exact construction checks out. The time derivative has time degree zero, while drift-gradient and jump continuation terms have time degree at most one. Multiplication by the spatial intensity can raise one spatial coordinate's degree to two; the common tensor degree bound $(1,2,2)$ is conservative and valid. The 2-by-3-by-3 coefficient recovery is valid for the already polynomial gain-envelope residuals, not for generic nonlinear residual samples. Tangent is a lower support, secant an upper support, and the gain's minus sign correctly reverses their role in $R$.

The production evaluator is not outward rounded. It uses midpoint branch tests with numerical tolerances, ordinary floating-point interpolation/exponentials, coefficient conversion, count tails and a final scale cushion. The check of terminal data uses allclose at phase10d_bernstein.py:185–187 rather than an exact-equality proof. These are not algorithm defects for the stated float experiment, but they prevent treating its output as a rigorous machine interval. The manuscript's arithmetic caveat at lines 414–415 is appropriate. Theorem coverage must remain a statement about exact-real construction and its hypotheses.

## P05 — MAJOR clarification: conditional fill evaluator has a narrower policy class

Paper lines 278–291 say “for a fixed causal policy” and integrate out the Brownian reward conditional on the complete order history. That assertion needs the actual implementation's restrictions: policies are functions of time, inventory and observed order history (not Brownian-path-dependent extra state), Bernoulli fill uniforms are independent conditional on that history, and Brownian noise is independent of the order/fill mechanism for this conditional integration. Source conditional_evaluation.py:1–12,24–39 documents independent Brownian increments and its recursion at lines 99–122 evaluates deterministic history/inventory quotes. The broad predictable admissibility definition in paper line 129 alone does not establish those conditional-independence claims.

The unconditional identity $E\int q_-\,dW=0$ follows from bounded predictable inventory without independence, but it does not by itself prove a zero **conditional** mean given the entire future order history. Restrict the evaluator statement to the implemented history/inventory policy class and explicitly state the independence used in that experiment. Also reserve $J^\pi$ for its defined deterministic expected objective; use a different symbol for the random payoff in the conditional-expectation/variance formula. This affects exposition/general scope of the variance-reduction method, not the compensated HJB.

## Checks performed and limits

- Independently differentiated the scalar execution objective and rederived wealth jump, reduced generator and backward-time sign.
- Unrolled the finite Bellman and adjoint occupation recursions algebraically and traced both implementations.
- Inspected the complete scalar cluster-tail/conditional-count/exit code and the Bernstein prism/occupation code after local access was restored.
- Reran the independent closed-form one-sided Poisson comparison using the existing environment with OPENBLAS_NUM_THREADS=1 and PYTHONDONTWRITEBYTECODE=1. The exact/ODE/interval values match the paragraph above.
- This report does not claim to authenticate raw Nasdaq data, verify novelty against all literature, rerun all production experiments or machine-certify floating arithmetic. The root review coordinates the full regression and table checks.
