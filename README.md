# Numerical HJB Methods for Hawkes-Driven Market Making

**Stability, Policy Accuracy and Model Risk**

A computational mathematics research portfolio by **Absar Wani**. This project studies inventory-constrained market making under exogenous self-exciting order flow, numerical policy error, and the observation model used to score real execution data.

**Research status:** corrected manuscript v1.1; scientific source baseline v0.17 plus the corrected observed-count experiment. The regression suite contains **258 tests**. The evidence combines synthetic control experiments with a descriptive one-session market-data study.

## Paper

- [Read the corrected v1.1 paper (PDF, 33 pages)](paper/PROJECT2_FULL_MANUSCRIPT_v1_1.pdf)
- [Corrected v1.1 LaTeX manuscript](paper/PROJECT2_FULL_MANUSCRIPT.tex)
- [Bibliography](paper/references.bib) and [rendered bibliography source](paper/references_v1_1_items.tex)
- [Compilation inputs and instructions](paper/README_V1_1.md)
- [Final scientific claims ledger](research_automation/output/04_FINAL_CLAIMS_LEDGER.md)

The corrected v1.1 PDF was compiled externally and supplied by the author. Its page count and selected proof, table, figure and reference pages were checked locally. The preserved historical v1 PDF is excluded from the repository. Earlier audit records describe the source freeze before the final PDF was supplied; see the [current paper verification](docs/PAPER_RELEASE_VERIFICATION.md).

## Mathematical methods

The continuous model uses a two-mark exponential Hawkes intensity,

$$
d\lambda_t=-\beta(\lambda_t-\mu)\,dt+A\,dN_t.
$$

Every exogenous event excites future order flow, including events that do not fill the dealer. The controls are quote offsets, with conditional exponential fill probabilities, bounded inventory, quadratic penalties and compensated adverse midprice jumps. An explicit inactive quote makes stopped policies admissible.

The implementation and manuscript develop:

- A drift-exact, event-explicit finite Bellman scheme with nonnegative interpolation weights and a stated CFL condition.
- Independent fixed-policy evaluation, action-gap recursion and occupation weighting for regret on one common finite reference.
- Conditional stopped-process residual comparison and Hawkes branching bounds for intensity-domain exits.
- Coupled tangent/secant and tensor Bernstein residual enclosures that preserve shared continuation values.
- Independent Poisson benchmarks and checks of signs, compensation, stopping and policy identities.
- Causal conditional count forecasting specified directly for observed signed execution timestamp counts.

See the manuscript and [model derivations](docs/MODEL_AND_DERIVATIONS.md) for assumptions and proofs.

## Selected results

| Study | Recorded finding | Scope |
|---|---|---|
| Finite policy comparison | An 11-by-11 policy has initial-state regret about 8.48e-9 on a common 41-by-41, 280-step reference. | Finite-model identity evaluated in floating point. |
| Coupled residual calculation | Weighted residual width decreases from 1.813891 to 0.067803 on an unchanged 7-by-7, 50-step candidate. | Conditional real-arithmetic construction evaluated in ordinary floats. |
| Residual plus exit budget | Reported interval [0.2158155402, 0.3637356723], width 0.1479201321. | Includes exit allowance 0.0801172137; no full outward rounding. |
| Five synthetic stress cases | Small baseline-state regret can coexist with greater near-cap sensitivity. | Only two cases have computed continuous residual widths. |
| Corrected 500 ms count forecast | Memory gains 133.588 nats per 1,000 bins over constant Poisson and 43.751 over the strongest tested adaptive forecast. | One AAPL afternoon; proper candidate scores for observed counts. |
| Negative-binomial overlay | The memory advantage over adaptive 300 s narrows to 10.809 nats per 1,000 bins. | Exploratory two-step dispersion sensitivity. |

![Observed-count predictive score gains](results/publication_study/count_score_gains_v1_1.png)

The [source-to-table audit](research_automation/output/04_FINAL_TABLE_REPRODUCIBILITY_AUDIT.md) checked **106 numerical cells in nine tables**. Independent reconstruction from the separately held processed CSV reproduced all fourteen forecast rows, with maximum Poisson score discrepancy approximately 7.3e-12.

## Corrected conditional count experiment

The real-data pilot covers Nasdaq AAPL on **2019-12-30**: 60,060 signed displayed execution rows and 40,120 distinct signed timestamp groups. The corrected experiment counts every distinct timestamp group by sign within fixed 500 ms or 1 s bins, retaining multiplicity.

It specifies a conditional Poisson count autoregression directly, with a negative-binomial scoring overlay for dispersion sensitivity. It is not asserted to be the filtered marginal of a latent continuous Hawkes process. The historical first-event-per-bin Hawkes score remains a labeled descriptive result.

Fitting uses 09:30–12:30 ET, validation 12:30–13:30, full-morning refitting 09:30–13:30 and afternoon scoring 13:30–16:00. Fit likelihood selects starts; morning validation selects decay. Adaptive forecasts update every scored bin. Cap and NB sensitivity methods were developed after initial afternoon diagnostics and remain exploratory.

See [data availability](docs/DATA_AVAILABILITY.md) for aggregate outputs and required rerun inputs.

## Reproduce

In the existing Windows workspace, reuse its environment:

    $env:OPENBLAS_NUM_THREADS = '1'
    $env:PYTHONDONTWRITEBYTECODE = '1'
    & .\.venv\Scripts\python.exe -m pytest -q -p no:cacheprovider --basetemp research_automation/output/pytest_portfolio

Tests use synthetic fixtures and do not require vendor datasets. The [reproducibility guide](docs/PORTFOLIO_REPRODUCIBILITY.md) gives actual experiment commands, deterministic budgets, output precautions and separate-reader setup instructions.

The historical RUN_PROJECT2_FINAL.ps1 reruns the old bin-first study and writes historical results. Use the corrected experiment commands in the guide for the final paper.

## Repository map

| Path | Contents |
|---|---|
| src/hawkes_mm/ | Process, calibration, control, evaluation and count forecasting |
| tests/ | Regression tests and synthetic fixtures |
| experiments/ | Historical and corrected experiment drivers |
| paper/ | Corrected source, references, required figures and build instructions |
| results/ | Aggregate CSV/JSON and the featured score plot |
| docs/ | Mathematical notes, data availability, reproducibility and release instructions |
| research_automation/output/ | Explicitly selected final research/proof records |
| PORTFOLIO_FILES.txt | Exact reviewed publication inclusion list |
| CITATION.cff | Citation metadata |

The inclusion list and default-deny .gitignore keep local archives, environments, vendor rows and scratch outside the publication set.

## Research limitations

- Fill curves and adverse jumps in the HJB are synthetic assumptions.
- Finite-grid regret does not establish continuous-policy near-optimality.
- Continuous endpoints are floating-point evaluations, not full outward-rounded machine certificates.
- One venue and one historical session do not provide independent-day significance.
- Execution timestamps are not parent orders; fitted count memory is not a physical Hawkes timescale.
- Calibrated maker fills, queue position, costs and realized strategy profitability are not established.
- Processed-file checks do not replace official raw-feed authentication or a second decoder.

Passing tests establish consistency in tested implementations; they do not prove mathematical theorems, market-data authenticity or statistical identification.

## Citation and licensing

Use [CITATION.cff](CITATION.cff) and cite corrected manuscript **v1.1**. No DOI is assigned.

The author's original research source code is licensed under [MIT](LICENSE-CODE). **© 2026 Absar Wani. All rights reserved** for the research manuscript and original research presentation materials. Restricted datasets and third-party materials are excluded from the software grant; see [licensing scope](LICENSING.md). The [publishing guide](docs/PORTFOLIO_RELEASE.md) records the remaining steps.
