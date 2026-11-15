# Updated scientific audit after targeted Stage 02 work

## Severity-ranked findings

1. **Critical empirical interpretation corrected.** The historical first-in-(500 ms bin, mark) series suppresses 23,531 of 40,120 distinct signed execution timestamps (58.65%). A standard continuous Hawkes compensator over the full day is not the exact observation likelihood of that selected process, because the selected mark's hazard is zero after its first event in each bin. The new experiment avoids a latent-event approximation: it models the fully observed distinct-timestamp **bin counts** directly, with a stated conditional count distribution and exact candidate log score. Its exponential-memory kernel is a descriptive count autoregression, not a recovered continuous Hawkes kernel or parent-order law.
2. **High numerical limitation remains.** The Phase 10D/10E residual and exit endpoints are float evaluations of real-arithmetic bounds. The Bernstein cushion is not a full rounding proof. Only baseline and higher-excitation stress cases have computed continuous residual widths. Finite-grid action-gap identities cannot be used as unbounded-continuum policy guarantees.
3. **High model proof now stated with conditions.** The new proof appendix derives the compensated HJB, stopped Dynkin identity, a.e. piecewise interpolation chain rule, jump-exit continuation, and exogenous Hawkes count/exit weighting. It explicitly retains the shifted cap-baseline coincidence exclusion and the requirement that computed residual envelopes cover occupation-relevant states. The independent exact one-sided Poisson value and a cap-crossing Hawkes residual test support the code; tests cannot establish the theorem.
4. **Medium empirical forecasting conclusion survives with narrower meaning.** The constant-baseline exponential **count-memory** model wins the tested 500 ms and 1 s within-day held-out count scores under both conditional Poisson and two-step negative-binomial overlay scoring. The latter shrinks the margin versus the 300 s adaptive model from 787.51 to 194.56 nats at 500 ms. The Poisson distribution is poorly calibrated in zero frequency and dispersion, so even this one-session ranking should not be generalized.
5. **Medium parameter uncertainty remains.** Internal morning validation selects beta 0.01 s^-1 for constant memory at both widths, after expanding the grid to 0.001–80. The reproduction-column sum nearly binds its 0.95 cap. A 0.80/0.95/0.99 cap check selects 0.95 by validation, but near-cap behavior means the fitted beta is not a robust physical timescale. Quadratic seasonality changes beta to 0.05 and worsens afternoon score.

## Evidence levels to preserve in the manuscript

- Exact algebra: reduced HJB gain signs; finite Bellman action-gap and occupation identities; conditional Poisson/NB **candidate** count probabilities.
- Conditional real-process inequalities: stopped residual verification and Hawkes exit coupling under the proof appendix assumptions.
- Numeric evaluations: ordinary floating-point intervals, not outward-rounded machine certificates.
- Data: one Nasdaq AAPL 2019-12-30 session; 2012 LOBSTER samples on one other shared date are not independent-day replication.
- Unsupported: identified parent orders, structural Hawkes decay, population significance, realistic maker profitability, full feed authentication, all-five-case continuous residual coverage.

## Remaining decisions for the full paper

The core paper can now be written directly with these restricted claims. During manuscript preparation, verify literature references against primary publications, obtain a human mathematical review of the stopped-process proof, and ensure every table is traced to the new or archived result file. A multi-date empirical study, maker fill calibration, and full directed rounding are separate prerequisites only for stronger claims; they are not required to present the present computational study honestly.

Companion detail: 02_RESEARCH_RESULTS.md, 02_MATH_PROOF_APPENDIX.md, 02_UPDATED_CLAIMS_LEDGER.md, and 02_RESEARCH_STATUS.json. No historical science output or v0.17 manuscript was edited.
