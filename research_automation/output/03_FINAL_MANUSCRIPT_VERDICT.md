# Final independent scientific manuscript verdict

**Decision: READY AFTER CORRECTIONS.**

The current 29-page draft should not be frozen as written. Its core model algebra, finite-control identities and principal saved numerical results withstand the checks performed here. Specific admissibility/proof, protocol, scoring, attribution and presentation corrections are required. They can be made within the present research scope, without a new market-data study or another broad research phase.

## Scope and baseline

Reviewed D:\Projects\P2\paper\PROJECT2_FULL_MANUSCRIPT.tex (833 lines), its 29-page PDF, references.bib, MANUSCRIPT_EVIDENCE_AUDIT.md, all four requested Stage 02 records, relevant canonical source/experiment files, Phase 10A–10E outputs and corrected count outputs. Initial filesystem access failures were resolved after the user restored workspace access. They do not remain a blocker.

The scientific files were reviewed read-only. This review created only reports, checking scripts, checking JSON, pytest scratch/logs and PDF-render PNGs under research_automation/output/. No manuscript, mathematical/empirical source, regression test, historical numeric result, dataset, figure, archive or environment was edited or installed.

The existing .venv ran the complete regression suite with OPENBLAS_NUM_THREADS=1 and bytecode/cache writes disabled: **258 passed in 15.13 s**. Reproduction command, after setting OPENBLAS_NUM_THREADS=1 and PYTHONDONTWRITEBYTECODE=1:

    & .\.venv\Scripts\python.exe -m pytest -q -p no:cacheprovider --basetemp research_automation/output/pytest_final_independent_review_logged

The log is 03_PYTEST_REVIEW_LOG.txt. Tests support software consistency; they do not prove the theorems, authentic exchange decoding, statistical identification or profitability.

## MAJOR findings that must be corrected

1. **Finite offsets versus exact stopping** — manuscript:103 versus :299 and :349–360. A finite exponential-fill quote cannot exactly suppress fills. Admit an explicit no-quote action, or insert the supplied uniform finite-offset approximation lemma and adjust the policy regret wording. Either repair preserves the value-comparison argument without requiring new numerical results. The draft's present exact-emulation justification is incomplete.
2. **Exit comparison needs its actual formula and proof** — manuscript:342–367. Supply the event threshold, dominating cluster law/tail, exact conditional count vector, post-exit monotonicity argument and explicit reward/penalty allowance used by the code. These have been reconstructed and checked in the proof audit; the manuscript currently leaves them largely verbal.
3. **Conditional evaluator scope and residual hypotheses** — manuscript:278–291 and :312–317. State the implemented history/time/inventory policy restriction and independence used to integrate out Brownian/fill noise, and make residual envelopes explicitly uniform over inventory.
4. **Empirical procedure description** — manuscript:521, :569 and :588. Fit likelihood chooses the optimizer start, validation chooses beta, and the corrected adaptive forecasts update every bin. The text currently gives a different selection rule and a 60-second update cadence from the earlier experiment.
5. **Exploratory development disclosure** — manuscript:588, :593–600 and :653. The research log shows the cap and NB checks were added after initial afternoon diagnostics. Their fitted parameters use morning data and the forecasts remain causal, but the reused afternoon is not an untouched confirmatory evaluation. Describe these checks as exploratory.
6. **Proper-score comparison** — manuscript:650 and caption:628. Same-width Poisson and NB predictive log scores can be compared on the same observed count outcomes. Different model classes do not invalidate that comparison. Relative gains use different baselines; different bin widths concern different observations.
7. **Reproduction and scholarly completeness** — add the full synthetic parameter/convention table and precise local primary-method citations. Treat the exact $\mu_1=0$ Poisson example as a permitted degeneration of the strictly-positive-baseline standing model.

The full prioritized remedies, equations and file/line references are in 03_REQUIRED_CORRECTIONS.md. No demonstrated BLOCKER requiring substantive new research or overturning a principal reported numeric result was found. “No BLOCKER” does not waive the MAJOR corrections.

## VERIFIED numerical findings

- All nine manuscript tables and four figures were traced to canonical evidence or explicit qualitative statements. Two source-minus-fine cells in Table 3 fail their displayed rounding: manuscript:429 must use **-9.16e-5**, and :430 **-2.41e-5**. A prose normalization at manuscript:624 should round 43.7505111731322 to **43.751** at three decimals; the abstract's 43.75 is correct. The displayed regrets, global bounds, empirical score-table cells and principal residual/exit budgets agree within rounding.
- An independent bin construction directly from the processed AAPL CSV, independent per-bin memory/adaptive recurrences, and morning-only NB shape refits reproduce all fourteen forecast rows at the two widths. Maximum total Poisson score discrepancy is **7.275957614183426e-12**; NB score discrepancy is **0**; maximum refitted-shape discrepancy is **2.9588553829285047e-12**. The score normalization, test counts, zero/dispersion diagnostics, beta choices and cap-selection arithmetic check out. See 03_NUMERICAL_CROSSCHECK.json.
- The 7-by-7 Phase 10D reference remains the floating-point interval **[0.2158155402069057, 0.3637356722928869]**, width **0.14792013208598123**, consisting of residual width **0.0678029183518279** plus exit allowance **0.08011721373415333**. None of this is a full outward-rounded machine certificate.
- Independent 80-digit calculation of the exact one-sided continuous Poisson value gives **0.13463889795204191544857…**. Existing ODE value **0.13463889795204123** and residual interval **[0.13428534562558075, 0.13499238977904413]** agree with the manuscript.
- Only the baseline and higher-excitation stress cases have computed continuous residual widths. The paper correctly preserves that restriction.

## MINOR presentation findings

The existing PDF visibly calls Assumption 6.1 “theorem 6.1” and Proposition 6.2 “Theorem 6.2” on page 10, with related aliases on page 13. Fix the cleveref theorem-type configuration and inspect a rebuilt PDF. Figure 4 on page 20 has small/crowded tilted labels; the review did not observe actual overlap. Static source checks found no undefined citations, undefined references or duplicate labels.

The installed tools had no pdflatex, so this review did not recompile LaTeX. The Windows PDF API was used to verify the existing PDF's page count and inspect selected rendered pages, saving review images only under output/. A clean rebuild remains a correction-stage check.

## Limits that should remain in the final paper

The single-session AAPL count comparison is predictive evidence for specified observed-count candidate models, not structural parent-order Hawkes identification or trading-profitability evidence. It has no independent-day uncertainty estimate. The original first-event-selected likelihood comparison remains a historical descriptive score. The continuous proof is conditional on exact residual coverage and stated interface/stopping hypotheses; the decimal implementation remains floating point. These limits are appropriate for the portfolio paper and do not need to be eliminated by adding unrelated research.

The important named prior-art references were checked against primary records; no fabricated principal reference was established. Exact external theorem hypotheses were not fully reviewed where full text was unavailable. Add missing method attribution and synchronize the embedded bibliography and .bib metadata as specified in 03_CLAIM_AND_REFERENCE_AUDIT.md.

## Required audit deliverables

- 03_FINAL_PROOF_AUDIT.md — independent derivations, theorem-by-theorem findings and mathematical remedies.
- 03_TABLE_AND_FIGURE_AUDIT.md — every table/figure crosswalk, tolerances, numeric and visual findings.
- 03_CLAIM_AND_REFERENCE_AUDIT.md — source-backed procedural corrections, prior art and primary-reference links.
- 03_REQUIRED_CORRECTIONS.md — ranked changes with exact manuscript locations.
- 03_FINAL_MANUSCRIPT_VERDICT.md — this decision.

Freeze only after the bounded corrections are applied and rechecked. The present review authorizes no silent change to the paper and has made none.
