# Required corrections before freezing the manuscript

Decision: **READY AFTER CORRECTIONS**. These are proposed remedies only. This review has not edited the manuscript, bibliography, code, tests, results, figures, or archives. Locations below refer to D:\Projects\P2\paper\PROJECT2_FULL_MANUSCRIPT.tex, currently 833 lines.

Classification meanings: BLOCKER requires substantive new support or invalidates a central result; MAJOR must be corrected before freeze; MINOR is an editorial or limited numerical transcription issue; VERIFIED identifies a checked result whose scope should be preserved. No demonstrated BLOCKER requiring a new research project was found. The following MAJOR findings prevent freezing the current text as written.

## R1 — MAJOR: make stopping admissible or prove a limiting policy

**Locations:** manuscript:103, :299, :349–360; equations exitvalue/unbounded (33)/(34). Source: src/hawkes_mm/hawkes_tail_certificate.py:89–127.

Finite offsets give strictly positive fill probability at every enabled side, so the line-353 claim of exact emulation of zero further fills is false in the stated control set.

**Preferred mathematical remedy:** admit an explicit no-quote action, equivalently $\delta_r=\infty$ with $p_r(\infty)=0$ and $\lim_{\delta\to\infty}\delta e^{-k_r\delta}=0$. Active quotes remain finite. State this in the model, stopping problem, admissibility definition and policy comparison. The optimized gain and reported numerical results are unchanged: the finite maximizer of $G_k(d)$ already gives positive gain for every finite $d$, which dominates zero.

**Alternative preserving finite offsets:** add the approximation lemma in 03_FINAL_PROOF_AUDIT.md P01. A post-exit offset $M$ has extra expected fills at most $\sum_r e^{-k_rM}E N_r(T)$ and payoff error bounded by
\[
\varepsilon_M=\sum_r(M+|j_r|)e^{-k_rM}E N_r(T)
 +Q^2(\ell+cT)\sum_r e^{-k_rM}E N_r(T)\longrightarrow0.
\]
This justifies value ordering at the level of suprema. Under this option the stopped-policy regret claim must refer to the limiting comparator, or include $\varepsilon_M$ for an admissible finite-offset approximation. Do not leave exact emulation asserted.

## R2 — MAJOR: complete the explicit exit and occupation derivation

**Locations:** manuscript:342–367, equations lambdabound/exitvalue/tailsum. Source: hawkes_tail_certificate.py:14–24, :36–72, :103–119; phase10d_bernstein.py:233–263.

The text names $B_{\rm exit}$ but never defines the actual computable quantity used in the tables. Add the floor-plus-one event threshold, compound Poisson/Galton–Watson population formula, explicit tail, exact conditional count vector and final reward/penalty allowance. Show the pgf/Lagrange-inversion step or provide a precise primary theorem with matching hypotheses. Establish monotonicity in remaining horizon and initial intensity for the conditional count upper bound at exit, and take suprema via arbitrary or epsilon-optimal policies.

The complete proposed formulas and derivation are in 03_FINAL_PROOF_AUDIT.md P02. Include the $A=0$ exception and the stronger maximum **column** sum condition, empty prehistory, and baseline initial intensity. Add the finite nondecreasing residual-envelope layer construction and later-physical-time slab bound, rather than merely naming the tail-sum identity.

## R3 — MAJOR: restrict the conditional-fill evaluator statement

**Locations:** manuscript:278–291, :737–750. Source: src/hawkes_mm/conditional_evaluation.py:1–12, :24–39, :99–122.

The phrase “fixed causal policy” is broader than the evaluator's state recursion. State that the evaluated policies depend on time, inventory and observed order history, with the independent fill/Brownian randomness used by the experiment. Unconditional mean-zero stochastic integration does not imply a zero conditional mean given an arbitrary complete future event history. Use a new symbol for the random payoff in the variance identity: $J^\pi$ was already defined as an expected objective at manuscript:126.

Make residual envelopes explicitly uniform over every allowed inventory $q$ at manuscript:312–317. The production evaluator already takes maxima over all inventories.

## R4 — MAJOR: describe the actual empirical tuning and adaptive forecasts

**Locations:** manuscript:521, :569, :588. Source: src/hawkes_mm/binned_count_forecast.py:230–242 and :250–266; experiments/12_binned_count_aapl.py:124–138.

Replace the current descriptions with:

- For each beta, choose the best optimizer result by fit-period log score; validation selects beta. The full-morning refit again compares three starts by full-morning fit score.
- The corrected adaptive count forecast updates **every scored bin** (500 ms or 1 s), using prior bins and a frozen morning prior with 300-second pseudo-exposure. The 60-second cadence belongs to the earlier point-process comparison.

These corrections describe the already computed results; do not alter or recompute the historical experiments to match the erroneous prose.

## R5 — MAJOR: disclose exploratory development after test diagnostics

**Locations:** manuscript:521, :588, :593–600, :653, :778 and any “predeclared/frozen” implication. Evidence: research_automation/output/02_RESEARCH_LOG.md:13–19.

The cap sensitivity followed the first corrected run, and the NB overlay followed inspection of afternoon dispersion and zero-bin diagnostics. Morning-only estimation and selection were preserved, and every individual forecast uses earlier bins. Nevertheless, the sensitivity methods were developed with knowledge of test diagnostics. State that these are exploratory one-session robustness analyses on a reused holdout, not an untouched confirmatory evaluation. “Predeclared” may describe a grid fixed before its own run, but must not imply it was registered before all afternoon inspection.

No new date is needed to report this descriptive experiment honestly; an untouched new date would be needed for a stronger confirmatory claim.

## R6 — MAJOR: correct the proper-score comparison rule

**Locations:** manuscript:650 and Figure 4 caption:628.

Poisson and NB predictions at the same bin width assign normalized probabilities to the same observed count vectors, including all normalization terms. Their absolute held-out log scores can be compared even though the model classes differ. Replace the prohibition with the precise distinction: direct Poisson-versus-NB predictive-score comparison is valid at fixed observation width; relative gains in the two panels have different reference baselines; absolute scores across 500 ms and 1 s are scores of different observations and cannot be compared directly.

Add the proper-scoring reference identified in 03_CLAIM_AND_REFERENCE_AUDIT.md. This correction leaves the within-family rankings intact.

## R7 — MAJOR: supply synthetic parameter and convention tables

**Locations:** manuscript:418–421, Table 2:214–223, Table 3:424–432, Table 4:443–450, Table 5:460–469. Sources: experiments/10_discrete_policy_certificates.py:23–29; experiments/10d_coupled_bernstein_enclosures.py:25–42; experiments/10e_final_stress_audit.py:22–35.

The manuscript omits the complete synthetic parameter vector. Add the actual common baseline
\[
\mu=(1.05,0.90),\quad A=\begin{pmatrix}.48&.13\\.10&.42\end{pmatrix},
\quad\beta=1.30,\ T=1.4,\ Q=2,\ k=(2.1,2.2),\
\ell=.09,\ c=.038,\ j=(-.34,.30).
\]
Document the lower continuation convention and cap $(8.5,8.5)$ where used. Give all stress changes: higher excitation $A=((.89,.18),(.18,.84))$; longer $T=2$; larger $Q=3$; stronger adverse jumps $(-.75,.70)$; 50 time steps except 65 for longer horizon. Retain that only two cases have computed continuous residual widths. State the Poisson-degeneration setup for Table 2 from its actual experiment. Explicitly permit the nonnegative-baseline degeneration $\mu_1=0$ in the exact benchmark, which is outside the strictly positive standing assumption at manuscript:85.

## R8 — MAJOR scholarly correction: add primary method attribution

**Locations:** manuscript:329–367 (PDMP and clusters), :380–411 (Bernstein), :543–567 (proper scores and count autoregression); embedded bibliography:821–831.

Add precise primary references for the established mathematical methods and keep project-specific claims as implementation/application contributions. Verified candidates and access limits are listed in 03_CLAIM_AND_REFERENCE_AUDIT.md. The Martin–Tse 2026 reference is genuine at the primary-record/abstract level; this review has not independently verified its complete theorem proof. Identify the actual revision of the mutable Nasdaq specification URL rather than assigning the feed year as its document year. Synchronize the embedded bibliography and references.bib.

## R9 — MINOR numerical transcription

**Locations:** Table 3, manuscript:429–430. Canonical source: results/phase10/hjb_parameter_sensitivity.csv, group spatial_fixed_time_cap.

| Source grid | Canonical source-minus-fine value | Displayed now | Correct three-significant-digit display |
|---|---:|---:|---:|
| 25 by 25 | -9.15604403719239e-5 | -9.20e-5 | **-9.16e-5** |
| 33 by 33 | -2.4084622803399736e-5 | -2.40e-5 | **-2.41e-5** |

Policy regrets, global finite bounds, the main continuous residual widths and empirical score tables agree with canonical evidence within their rounding precision. Replace the Table 3 footnote about merely “reported” value differences with the exact canonical source crosswalk.

One additional prose rounding at manuscript:624 needs correction: the 500 ms memory-minus-adaptive gain is 43.7505111731322 nats per 1,000 bins, which rounds to **43.751** at the three-decimal precision shown, rather than 43.750. The abstract's two-decimal 43.75 is correct.

## R10 — MINOR rendered references, plot labels and terminology

**Locations:** theorem declarations:18–23, references:321, :339, :408, :411, :415; Figure 4:626–628; paper/make_figures.py:29–38; manuscript:506.

The reviewed 29-page PDF actually renders “theorem 6.1” for Assumption 6.1 and “Theorem 6.2” for Proposition 6.2 (PDF page 10; page 13 repeats the aliases). Configure theorem aliases so cleveref distinguishes assumptions/propositions despite their shared numbering counter, or use explicit typed references; merely adding names without fixing the stored label type may be insufficient. Rebuild until the rendered references have the correct types.

Figure 4's long tilted category labels are small and crowded at manuscript scale. The inspected PDF page 20 shows readable but dense labels, not a demonstrated overlap. Wrap/shorten categories or use horizontal bars and inspect the result. Change “censorship” to “censoring” at manuscript:506. Static checks found no undefined references, undefined citations or duplicate labels; this does not fix the wrong reference types.

## What should be retained

The compensated HJB signs, finite Bellman identities, correct conditional count probabilities, limited one-session claim, separation of historical first-event and corrected count scores, conditional-real versus floating arithmetic distinction, and only-two-case residual coverage are VERIFIED at the scopes stated in the companion reports. They should remain explicit during correction. Full outward rounding, new market dates and maker-fill calibration are not necessary to repair the present manuscript's restricted claims.
