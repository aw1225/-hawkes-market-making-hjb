# Final source-to-table reproducibility audit — v1.1

Canonical manuscript: paper/PROJECT2_FULL_MANUSCRIPT.tex. Canonical scientific files and historical outputs were preserved. Verification script: research_automation/output/04_final_numeric_check.py, which reuses the independent reconstruction logic of 03_independent_numeric_check.py but writes a new 04_FINAL_NUMERICAL_CROSSCHECK.json. No scientific experiment driver was run to overwrite a result.

## Completed table checks

All nine original table labels remain present. Every numeric cell was checked with a tolerance of half the last displayed unit (decimal or scientific mantissa); exact integers were checked exactly. **106 numeric cells passed; none failed.**

| Table label | Canonical evidence | Final result |
|---|---|---|
| tab:evidence | Finite algebra, conditional continuous inequalities, floating endpoint and one-session claim taxonomy | Qualitative scope retained; no invented numeric rows. |
| tab:time | results/phase10/poisson_limit_refinement.csv and numerical_summary.json | All five refinement rows agree. The text now records A=0, original adverse jumps/penalties, Q=2, caps(5,5), 7-by-7 grid and step counts40/80/160/320/640. |
| tab:finite | results/phase10/hjb_parameter_sensitivity.csv; finite_grid_policy_regret.csv | Values, regrets and global bounds pass. Corrected source/fine differences are -9.16e-5 and -2.41e-5. |
| tab:coupled | results/phase10d/phase10c_reference.json and coupled_residual_comparison.csv | Residual/exit/combined widths agree, including 0.0678029183518279 + 0.08011721373415333 = 0.14792013208598123. |
| tab:stress | results/phase10e/phase10e_stress.json and CSV | All five finite-regret/exit rows agree; residuals exist only in first two cases. Text now gives full baseline and stress changes from experiment source. |
| tab:data | Actual processed AAPL CSV/QC, phase9c audit and historical phase11 JSON | 60,060 print rows;40,120 distinct timestamps;7,017 unsigned rows;16,589 old proxies;23,531 discarded groups reconcile. |
| tab:countresults | results/publication_study/aapl_2019_count_comparison.csv | All displayed count log scores and per-1,000-bin gains agree. |
| tab:nb | results/publication_study/aapl_2019_nb_robustness.csv | All displayed NB overlay scores and gains agree. |
| tab:sourcecross | Canonical source/result paths and prior audited derivations | Paths retained; final proof/claims updates supersede incomplete historical finite-offset wording. |

The prose gain is now 43.751 at three decimals for the underlying 43.7505111731322 nats/1,000 bins. The abstract's 43.75 at two decimals is correct.

## Independent empirical reconstruction

The checker groups the original integer timestamps directly, retaining every distinct signed timestamp; builds count bins independently; reconstructs exponential memory with a scalar recurrence; reconstructs trailing-count predictions independently; evaluates normalized Poisson/NB probabilities; and refits NB shapes from morning data only.

- Both widths have 12,527 afternoon timestamp groups, with mark counts6,100 and6,427.
- 500 ms:18,000 test bins. 1 s:9,000 test bins.
- Fourteen forecast rows: maximum Poisson score difference7.275957614183426e-12; NB score difference0.
- Maximum morning NB-shape refit discrepancy2.9588553829285047e-12.
- Count totals, predicted zeros, Pearson dispersion, selected beta and cap arithmetic match canonical evidence.

This confirms numerical reproduction of the reported descriptive comparison, not identification, feed authenticity or independent-day generalization. The corrected text accurately distinguishes fit-selected optimizer starts from validation-selected beta, per-bin adaptive updates from the historical60-second cadence, and exploratory cap/NB development from untouched testing.

## Figures and references

Figures1–3 retain their verified historical data/assets and source transformations. Figure4 is now paper/figures/count_score_gains_v1_1.pdf, generated directly from canonical CSVs by paper/make_count_figure_v1_1.py. Its source/value manifest is 04_FIGURE4_MANIFEST.json. Horizontal grouped bars preserve all five original model subsets and exact score normalization. The PNG preview was visually inspected: labels and legends are clear. The historical figure remains unchanged.

Static checks find no duplicate labels, undefined equation/section references or undefined citations. Explicit typed references replace the defective cleveref aliases for Assumption6.1 and Propositions6.2/7.1. The rendered bibliography input and .bib metadata contain matching sixteen-key sets. Actual rendered theorem types and new page breaks remain pending a LaTeX build; no compiler was installed.

## Mathematical correction recheck

The corrected no-quote action defines the whole inactive execution return as zero, so the gain proof's finite optimizer is unchanged. Exact stopping includes a possible fill at the crossing event, then uses predictable inactive quotes. The new exit derivation contains the column-sum restriction, strict K, total-progeny PGF and coefficients, tail, conditional counts, monotonicity, explicit allowance and epsilon-optimal passage. The zero-excitation exit case is explicit; its weighting uses a conservative global envelope as in code. Residuals are uniform in inventory and retain interface restrictions. The conditional evaluator's independence and policy scope are explicit, with random payoff distinguished from J.

These mathematical checks are analytical/source checks, not machine certification of the production floating arithmetic. No changed algorithm or new speculative experiment was needed.
