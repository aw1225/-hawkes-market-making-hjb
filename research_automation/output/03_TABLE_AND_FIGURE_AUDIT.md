# Final table, figure, and numerical-source audit

Review target: D:\Projects\P2\paper\PROJECT2_FULL_MANUSCRIPT.tex (unmodified).
Canonical source/results/data access was restored during this review. Final checks used canonical local files, rather than previous conversation content or the paper's transcribed score tables. Source, tests, empirical outputs, manuscript and figures were not changed.

## Method and tolerances

A decimal displayed to d places has rounding tolerance 0.5 times 10^(-d). A scientific value a times 10^e has tolerance equal to half its final displayed mantissa unit times 10^e. Exact integers and file paths are checked without rounding tolerance. This is a transcription and arithmetic audit; agreement of stored numbers does not prove a continuous theorem.

The reproducible read-only check is research_automation/output/03_independent_numeric_check.py; its output is research_automation/output/03_NUMERICAL_CROSSCHECK.json. Run with the canonical .venv Python and OPENBLAS_NUM_THREADS=1. It independently counts exact integer timestamps from the extracted AAPL CSV, reconstructs final forecasts with an explicit scalar memory recurrence instead of production lfilter, implements Poisson/NB scores, and refits NB shapes using morning data only. It does not execute the scientific experiment driver or write scientific results.

The rebuilt data contain 60,060 displayed rows, 40,120 distinct timestamps, zero mixed-sign groups, 27,593 morning groups and 12,527 afternoon groups. Both widths have afternoon mark counts [6,100,6,427]; 500 ms has 18,000 test bins and 1 s has 9,000. Across fourteen model/width combinations, maximum Poisson-score discrepancy from canonical output is **7.28e-12 nats**, NB-score discrepancy is **0**, and independently refitted morning NB shapes agree within **2.96e-12**. Predicted totals, zero fractions and Pearson dispersion agree at floating-point noise.

## Complete table crosswalk

There are nine ordinary tables and one algorithm. Stable LaTeX labels are used below.

| Status | Table / manuscript lines | Canonical source and result |
|---|---|---|
| VERIFIED | tab:evidence, 70–81 | Qualitative taxonomy, no numeric cells. It separates finite identities, conditional continuous inequalities, float endpoints and one-session scores. The separate proof report determines whether each theorem's hypotheses are complete. |
| VERIFIED | tab:time, 214–224 | results/phase10/poisson_limit_refinement.csv and full-precision numerical_summary.json. All five rows' step counts, six-decimal step sizes, nine-decimal discrete/reference values and five-significant-digit errors match at displayed precision. Successive error ratios are 2.0057516, 2.0028715, 2.0014346, 2.0007170. |
| **MINOR: two inaccurate roundings** | tab:finite, 424–433 | All regrets and global bounds match results/phase10/finite_grid_policy_regret.csv. Source/fine differences are in numerical_summary.json sensitivity or hjb_parameter_sensitivity.csv. The 11- and 17-node differences round correctly; the 25- and 33-node entries need correction below. |
| VERIFIED | tab:coupled, 443–451 | results/phase10d/phase10c_reference.json and matching coupled_residual_comparison.csv row. All six widths/allowances match at six decimals. Earlier combined width recomputes to 1.8940078744004507; coupled combined width is 0.14792013208598123. |
| VERIFIED | tab:stress, 460–470 | results/phase10e/phase10e_stress.json and CSV. All five rows' baseline-state regrets, near-cap regrets and exit allowances match at displayed precision. Residual widths exist only for baseline 0.09580335491610611 and higher excitation 0.9064176974962843; the other three fields are null, correctly qualified. |
| VERIFIED | tab:data, 499–509 | results/phase9c_real/aapl_2019_audit_summary.json, actual displayed CSV/QC pair, and historical Phase11 JSON. Counts 60,060 / 40,120 / 7,017 / 16,589 match. Discarded groups are 23,531, or 58.65154536%, correctly shown as 58.65%. This verifies extracted-file counts, not official raw-feed authenticity. |
| VERIFIED | tab:countresults, 604–622 | results/publication_study/aapl_2019_count_comparison.csv, independently rebuilt counts and stored-parameter forecasts. All 28 score/gain cells match at three decimals. |
| VERIFIED | tab:nb, 637–648 | results/publication_study/aapl_2019_nb_robustness.csv, independently rebuilt score and morning-only shape fits. All twenty displayed score/gain cells match at three decimals. Extra 1800/3600 s rows exist in canonical output; 300 s is strongest among the three evaluated adaptive overlays. |
| VERIFIED; editorial path note | tab:sourcecross, 784–797 | All named primary paths now exist in the restored canonical tree. The bare second filenames in some cells inherit directories from preceding names; fully spelling those paths would help external reproduction. |

### Source-value rounding corrections

| Manuscript line | Displayed difference | Canonical exact difference | Correct three-significant-digit display |
|---|---:|---:|---:|
| 429, 25-by-25 | −9.20e−5 | −9.15604403719239e−5 | **−9.16e−5** |
| 430, 33-by-33 | −2.40e−5 | −2.4084622803399736e−5 | **−2.41e−5** |

These do not change the finite-policy conclusion. The caption's dagger explains transcription from an old report, but exact values are available in canonical output; misleading trailing digits should be corrected.

## Enclosure arithmetic and numerical prose

**VERIFIED — lines 453–455.** Phase10D baseline canonical values:

- Candidate: 0.23903478334180944.
- Positive-residual lower padding: 0.023219243134903762.
- Negative-residual upper padding: 0.04458367521692414.
- Exit allowance: 0.08011721373415333.
- Lower endpoint candidate minus positive padding: 0.2158155402069057.
- Upper endpoint candidate plus negative padding plus exit: 0.3637356722928869.
- Width: 0.14792013208598123.
- Original/coupled residual-width ratio: 26.75239804950662, correctly summarized as 26.75.

The copied paper/tables/coupled_residual_comparison.csv rows exactly equal canonical results/phase10d/coupled_residual_comparison.csv rows. For all five cases, endpoint differences and residual-plus-exit sums match the stored widths up to summation noise.

**VERIFIED — lines 476–489.** Maximum recorded occupation/backward gap across the Phase10E cases is 1.1017948482766292e−16, so the approximate 1.3e−16 wording is conservative. Higher excitation column ratio 0.8230769230769232, exit allowance 2.2441151572833626 and residual width 0.9064176974962843 match. Direct evaluation of the exact one-sided Poisson formula gives 0.13463889795204192. The parent proof review separately checks the existing ODE/residual code, without interpreting the interval as machine certified.

**VERIFIED arithmetic; MINOR prose rounding at line624.** Raw canonical differences and normalizations:

| Contrast | 500 ms total nats | 500 ms per 1,000 bins | 1 s total nats |
|---|---:|---:|---:|
| Poisson memory − constant | 2404.591868094227 | 133.58843711634594 | 2384.863463348356 |
| Poisson memory − adaptive300 | 787.5092011163797 | 43.7505111731322 | 771.4220575018335 |
| NB memory − adaptive300 | 194.56343226672834 | 10.8090795703738 | 173.15134582482278 |

The denominator is the number of bins, not execution rows, bin-first events or mark-count totals. Manuscript line624 displays the Poisson memory-minus-adaptive gain as 43.750 per 1,000 bins. The exact value 43.7505111731322 rounds to **43.751** at three decimal places; the error exceeds half a final displayed unit. Correct this prose figure. The abstract's 43.75 is correctly rounded to two decimals, and the other displayed differences and normalizations agree at their stated precision.

**VERIFIED — line 632.** Independently reconstructed 500 ms afternoon means [0.3388888889,0.3570555556], raw variances approximately [1.5593765432,1.5701224414] and zero fractions [0.8523888889,0.8408888889] support the prose. Final memory parameters yield predicted total 12601.5332068, Pearson dispersions [4.1463022221,3.9700144240] and zero fractions [0.7210497948,0.7028290085]. Displayed calibration figures round correctly.

**VERIFIED — lines 580–590,653.** Split constants in experiments/12_binned_count_aapl.py:25–28 specify 09:30–12:30 fit, 12:30–13:30 validation, full-morning refit and 13:30–16:00 test. All nine beta candidates 0.001/0.01/0.05/0.2/1/5/20/40/80 exist. Recomputing validation maxima selects constant beta0.01 and seasonal beta0.05 at both widths. There are 36 candidate fits and 108 starts; 106 converged and two reached the 150-iteration budget (500 ms seasonal beta0.01 self, and 1 s seasonal beta0.01 weak). Winning and final selected fits have converged starts. Cap CSV selects0.95 on validation; the final column sums and all stated scores match. The cap0.99 test outcome was not used for selection.

**VERIFIED — line 667.** Canonical results/phase6_transient_comparator.json pooled transient contrast has 7000 paths, mean 5.417214151424575e−6 and SE3.9972267310034265e−5, agreeing with the approximate 5.4e−6 /4.0e−5 prose.

## All four figure sources and transformations

The figure-generation script was inspected but not executed because it overwrites existing figure PDFs. Numeric source and transform checks below do not claim a new experiment.

| Status | Figure / manuscript lines | Source and transformation |
|---|---|---|
| VERIFIED | Figure1 fig:gridregret, 273–276 | paper/make_figures.py:56–63 reads canonical finite_grid_policy_regret.csv, filters grid_ policies, plots [11,17,25,33] against [8.4841478e−9,1.4909811e−9,2.8836131e−10,3.4892450e−11] on a log ordinate. Matches table and caption. |
| VERIFIED | Figure2 fig:coupled, 438–441 | Script45–54 reads canonical Phase10D CSV, plotting wide_coarse and phase10c_reference widths [3.0963508455,1.8138906607] versus [0.1381465485,0.0678029184] on a log ordinate. Current CSV order matches its two hardcoded labels. |
| VERIFIED | Figure3 fig:stress, 472–475 | Script65–71 reads canonical Phase10E JSON and plots near-cap finite regrets [2.6645800886e−4,1.1236004629e−4,7.0082702742e−4,2.1416853309e−3,5.8874150231e−5]. Current case order matches hardcoded labels. |
| VERIFIED values; MINOR layout issue | Figure4 fig:counts, 626–629 | Script30–43 reads transcribed paper/tables/stage02_poisson_score_gain_per_1000.csv and stage02_nb_score_gain_per_1000.csv. Every copied value agrees with canonical gain rounded to .001. The panels show five-model subsets; 1800/3600 s rows are omitted. Category labels rotate35 degrees at font8 and the 11-inch figure is reduced to .96 manuscript width. This gives small, crowded labels. Remedy: horizontal bars or wrapped labels with more panel space, preserving values. |

The parent review rendered the existing PDF with Windows.Data.Pdf into audit-only PNGs. The page20 render confirms small/crowded Figure4 labels, with **no visible actual overlap** at the inspected resolution. Evidence: research_automation/output/03_pdf_page_20.png. The parent page10 and page13 renders also show the Section6 theorem/assumption cross-reference defects, described in the correction report. No LaTeX build was run because pdflatex is unavailable; no dependency was installed. The table figure-data checks above remain independent of that presentation limitation.

For reproducibility, figure4 could read canonical analysis CSVs directly rather than maintain hand-transcribed subsets. This is a minor maintenance suggestion; the current copied values have been verified.

## Scientific description discrepancies affecting reproducibility

**MAJOR wording discrepancy — manuscript line569.** The corrected adaptive forecast is described as updating every sixty seconds. Actual src/hawkes_mm/binned_count_forecast.py:250–268 recomputes its mean **every bin**, and experiments/12_binned_count_aapl.py:151–154 has no sixty-second cadence argument. The sixty-second rule belongs to the historical continuous-time baseline. Describe the corrected count forecast as updating each bin. Its numeric scores above have been reproduced using that rule.

**MINOR selection wording — manuscript line588.** Validation is said to select decay “and a fitted start.” Actual binned_count_forecast.py:238–242 selects optimizer starts by the fit-window objective; experiments/12_binned_count_aapl.py:125–137 validates that fit winner to select beta. State: fit likelihood selects the start, validation selects beta, and full-morning refit again compares starts.

**MAJOR scoring interpretation — manuscript line650.** The last sentence disallows Poisson/NB total log-score comparisons because their fitted model classes differ. Both assign normalized predictive probabilities to the **same count vectors on the same support** at a fixed width, with estimation preceding the test. Proper held-out log score allows predictive comparison across model classes. Such a comparison does not identify a structural model or justify choosing the final family after viewing test performance. Replace the sentence with that distinction; retain the correct prohibition on comparing totals across different widths or with the historical selected-event process.

## Numerical-freeze assessment

**READY AFTER CORRECTIONS for numeric tables/figure data:** canonical evidence and independent score reconstruction support the displayed empirical results and error budgets. Correct the two source-value roundings and the line624 gain rounding, actual adaptive-update cadence, optimizer selection description, cross-family log-score interpretation and Figure4 readability before freezing. The separate mathematical and bibliography reviews determine the whole-paper verdict. These corrections require no broad new research phase.
