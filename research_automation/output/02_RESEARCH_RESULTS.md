# Stage 02 corrected empirical and mathematical results

All new numeric outputs are in results/publication_study/. The v0.17 Phase 11 JSON and plots are preserved. This is one Nasdaq AAPL session, 2019-12-30, with no independent-day inference.

## Observed unit and exact candidate score

The old 500 ms process retains the first timestamp for each mark in each bin. Its standard Hawkes full-interval compensator does not include the zero at-risk intensity after a mark's first retained event. Integrating out the discarded prints would require a latent-history filter. Rather than assert such a marginal likelihood, the new protocol counts **all 40,120 distinct signed displayed execution timestamps** in fixed clock bins, by mark. It does not identify parent market orders. The 60,060 E/C print rows, 0 mixed-sign timestamps, CSV SHA-256 f2745cc9ee30fedc14bfebf5da72a6a70786f1f358243d1adabcfa76472901e1, and the legacy 16,589 bin-first events reconcile with the archived audit. The historical +0.119447 nats per selected event is retained only as a separate descriptive comparison; its magnitude is not comparable to the new count scores.

For observed two-mark bin count $Y_b$, every candidate specifies a conditional product-Poisson distribution given only previous observed bins. Its **exact candidate** log probability is
\[
\ell_{a:c}=\sum_{b=a}^{c-1}\sum_{r=0}^1
\{Y_{b,r}\log m_{b,r}-m_{b,r}-\log(Y_{b,r}!)\}.
\]
The memory candidate sets $H_{b+1}=e^{-\beta\Delta}H_b+Y_b$, $H_0=0$, and
\[
m_{b,r}=\exp(\theta_r^\top\phi_b)
 +(1-e^{-\beta\Delta})\sum_j W_{rj}H_{b,j},
\qquad W\ge0,\quad \max_j\sum_r W_{rj}<\kappa<1.
\]
The clock features $\phi_b$ are either constant or a whole-session quadratic. This is an explicitly defined causal **discrete count autoregression inspired by Hawkes decay**. It is not the exact count marginal of a latent continuous Hawkes process, and no Bernoulli occupancy formula is applied to latent intensity. The model assumes conditional Poisson counts and conditional independence of marks; the held-out score is proper for that candidate distribution even though those assumptions may be false. Code: src/hawkes_mm/binned_count_forecast.py:22–270; experiment: experiments/12_binned_count_aapl.py:39–230.

The geometric kernel sums to one, $(1-e^{-\beta\Delta})\sum_{h\ge0}e^{-\beta\Delta h}=1$, so $W$ is the model's discrete expected-offspring matrix. The column cap is a stability restriction for this count autoregression; it does not identify physical Hawkes branching from the exchange prints.

Beta candidates, fixed before evaluation, are $(0.001,0.01,0.05,0.2,1,5,20,40,80)$ s$^{-1}$, extending both ends of the v0.17 grid. For each candidate, 09:30–12:30 fits use three deterministic starts (weak, self, cross); 12:30–13:30 validation selects beta. The chosen beta is refit on 09:30–13:30, and the frozen 13:30–16:00 counts are scored once. Two of 108 exploratory optimizer starts hit the 150-iteration limit, but each selected candidate had a converged best start and all final selected-memory starts converged. The test interval contains 12,527 timestamp groups in both aggregations: 18,000 bins at 500 ms and 9,000 bins at 1 s. All forecasts, including trailing-count comparators, use only earlier observed bins at each held-out step.

## Main held-out conditional Poisson comparison

Scores below are **total joint count log probabilities** in nats, including factorial terms. Larger is better within one width; scores across widths refer to different count observations. Gain is per 1,000 held-out bins versus the same-width constant Poisson.

| Model | 500 ms score | 500 ms gain | 1 s score | 1 s gain |
|---|---:|---:|---:|---:|
| Constant Poisson | -35,246.509 | 0.000 | -27,936.832 | 0.000 |
| Quadratic-clock Poisson | -34,997.422 | 13.838 | -27,687.889 | 27.660 |
| **Constant-baseline exponential memory** | **-32,841.917** | **133.588** | **-25,551.968** | **264.985** |
| Quadratic-clock exponential memory | -33,406.992 | 102.195 | -26,265.348 | 185.720 |
| Causal trailing count, 300 s | -33,629.426 | 89.838 | -26,323.390 | 179.271 |
| Causal trailing count, 1800 s | -33,795.053 | 80.636 | -26,487.052 | 161.087 |
| Causal trailing count, 3600 s | -34,230.028 | 56.471 | -26,921.587 | 112.805 |

At 500 ms, constant-baseline memory beats constant Poisson by 2,404.592 total nats and the strongest tested adaptive comparator by 787.509. At 1 s, those differences are 2,384.863 and 771.422. This is an observed-count forecast result on one afternoon, not evidence of market-making returns or population superiority. Full table: results/publication_study/aapl_2019_count_comparison.csv.

## Dispersion robustness and calibration warning

The Poisson observation law is strongly misspecified in its variance and zeros. At 500 ms, afternoon mark-count means are 0.339 and 0.357, raw variances are 1.559 and 1.570, and observed zero fractions are 0.852 and 0.841. The best memory forecast has Pearson dispersion 4.146 and 3.970; it predicts zero fractions only 0.721 and 0.703. Its predicted total is 12,601.5 versus 12,527 observed. Good aggregate count calibration does not imply a well-calibrated count distribution.

As a **two-step robustness overlay**, mark-specific negative-binomial shapes were profiled on 09:30–13:30 counts while retaining each previously fitted causal mean. The exact negative-binomial score uses mean $m$, shape $r$, variance $m+m^2/r$. This is a valid held-out predictive distribution, but the mean parameters were optimized under Poisson loss rather than jointly refit for negative-binomial loss.

| Model | 500 ms NB score | Gain per 1,000 bins | 1 s NB score | Gain per 1,000 bins |
|---|---:|---:|---:|---:|
| Constant-baseline NB | -24,040.172 | 0.000 | -18,854.647 | 0.000 |
| Seasonal-baseline NB | -24,016.730 | 1.302 | -18,839.452 | 1.688 |
| **Constant-memory NB overlay** | **-23,482.152** | **31.001** | **-18,357.759** | **55.210** |
| Seasonal-memory NB overlay | -23,626.819 | 22.964 | -18,515.831 | 37.646 |
| Adaptive 300 s NB overlay | -23,676.716 | 20.192 | -18,530.910 | 35.971 |

The 500 ms memory overlay remains ahead of adaptive 300 s by 194.563 total nats, or 10.809 per 1,000 bins; at 1 s it is ahead by 173.151 total nats. The margin is substantially smaller than under Poisson scoring. Full table: results/publication_study/aapl_2019_nb_robustness.csv.

## Beta, starts, seasonality, aggregation, and cap

Morning validation chose $\beta=0.01$ s$^{-1}$ for the constant-baseline memory model at both widths, and $\beta=0.05$ s$^{-1}$ for the quadratic-clock memory model at both widths. At 500 ms the constant-memory validation scores at beta 0.001, 0.01 and 0.05 are -11,866.38, **-11,350.77**, and -11,404.43; at 20, 40 and 80 they are all about -12,224. The newly selected 0.01 value is inside the broadened grid, but it is a *count-memory parameter*, not an identified physical Hawkes decay. At 500 ms the final constant-memory maximum offspring-column sum is 0.949902 against the 0.95 constraint. A predeclared cap check at 0.80, 0.95 and 0.99 selected **0.95 on morning validation** (-11,360.126, -11,350.772, -11,351.241). Their afternoon scores are -32,895.670, -32,841.917 and -32,840.794, respectively. The tiny test improvement at 0.99 was not used for selection. This near-binding reproduction constraint limits parameter interpretation. Full validation and cap tables are in aapl_2019_beta_validation.csv and aapl_2019_cap_sensitivity.csv under results/publication_study/.

The constant baseline outperforms the quadratic-clock memory candidate on this afternoon at both widths. Quadratic seasonality is therefore a meaningful sensitivity, but one intraday path cannot separate persistent intensity from a stable cross-day clock pattern. The count-memory ranking persists at 500 ms and 1 s; raw scores across widths must not be compared.

## Continuous-control verification

The proof appendix in research_automation/output/02_MATH_PROOF_APPENDIX.md gives the reduced compensated generator, a stopped-process residual proposition, treatment of piecewise interpolation and jump-exit faces, and the Hawkes occupation/exit combination. It retains the shifted cap-baseline coincidence exclusion and requires residual bounds almost everywhere along pre-exit paths. The analytical argument is conditional on exact real-arithmetic residual coverage. The Phase 10D floating-point interval remains **not** an outward-rounded machine certificate.

An independently solved continuous one-sided Poisson market-making case has exact $V_0(1.2)=0.13463889795204192$. The pre-existing high-accuracy ODE gives 0.13463889795204123, and its float residual enclosure is [0.13428534562558075, 0.13499238977904413]. A second test checks a closed-form no-fill Hawkes residual on shifted prisms with cap-crossing jumps. These are meaningful focused checks, not theorem verification by testing.

## Executed checks and reproducibility

- Existing environment only: D:\Projects\P2\.venv\Scripts\python.exe with OPENBLAS_NUM_THREADS=1.
- New deterministic experiment executed: python experiments/12_binned_count_aapl.py --maxiter 150. Output: results/publication_study/aapl_2019_binned_count_results.json and four CSV tables.
- Full suite after final source edit: **258 passed in 13.83 s**, using python -m pytest -q -p no:cacheprovider --basetemp research_automation/output/pytest_stage02_final. The 250 historical tests remain passing; eight new tests cover count multiplicity, exact Poisson/NB scores, causal memory/adaptive forecasts, multistart fitting, an exact continuous Poisson value, and Hawkes cap-crossing residuals.
- No raw Nasdaq feed extraction, dependency change, historical output overwrite, or network action was performed.
