# Reproducibility

The repository accompanies **Numerical HJB Methods for Hawkes-Driven Market Making: Stability, Policy Accuracy and Model Risk**. Manuscript v1.1 is the corrected research source; the numerical code retains its v0.17 package version plus the corrected observed-count implementation. All commands below run from the repository root.

The existing local research workspace is D:\Projects\P2. Its environment is .venv/Scripts/python.exe. Reuse it; no environment recreation or dependency installation is needed for that workspace. The instructions for a separate reader's clone describe setup only and were not executed during portfolio preparation.

## What can be reproduced without market data?

The full regression suite uses synthetic fixtures and requires no Nasdaq or LOBSTER dataset. Its baseline is **258 tests**. The synthetic control modules and the saved aggregate CSV/JSON tables are also available without vendor inputs.

| Research object | Implementation | Saved evidence |
|---|---|---|
| Finite Bellman control and fixed-policy regret | src/hawkes_mm/hawkes_hjb.py; discrete_policy_audit.py; occupancy_regret.py | results/phase10/ and results/phase10e/ |
| Continuous exit comparison | src/hawkes_mm/hawkes_tail_certificate.py | results/phase10b/ and results/phase10e/ |
| Stopped residual and coupled Bernstein construction | src/hawkes_mm/phase10c_residual.py; phase10d_bernstein.py | results/phase10c/ and results/phase10d/ |
| Corrected causal count forecasting | src/hawkes_mm/binned_count_forecast.py | results/publication_study/aapl_2019_binned_count_results.json and companion CSVs |

Agreement with regression tests verifies the tested implementations. It does not prove every mathematical hypothesis, authenticate a market feed or establish statistical identification.

## Existing Windows research environment

Use a new scratch path under the existing root for each test run:

    $env:OPENBLAS_NUM_THREADS = '1'
    $env:PYTHONDONTWRITEBYTECODE = '1'
    & .\.venv\Scripts\python.exe -m pytest -q -p no:cacheprovider --basetemp research_automation/output/pytest_portfolio_reproduction

If that scratch path contains material you want to preserve, choose another unused path before running pytest. The explicit scratch location avoids dependency on Windows user-profile temporary-directory permissions.

For a separate clone, Python 3.10 or newer is required. The dependencies are declared in pyproject.toml: NumPy, SciPy, Matplotlib and pandas, with pytest and mpmath in the dev extra. Install the package into the reader's chosen environment:

    python -m pip install -e ".[dev]"
    python -m pytest -q -p no:cacheprovider --basetemp research_automation/output/pytest_reproduction

Set OPENBLAS_NUM_THREADS=1 before tests and experiments. Exact floating-point values and runtime can vary with Python, numerical-library versions and hardware; compare numerical results with the documented precision and tolerances.

## Bounded synthetic reproduction

The five-case stress driver accepts an explicit output directory and requires no market data:

    $env:OPENBLAS_NUM_THREADS = '1'
    $env:PYTHONDONTWRITEBYTECODE = '1'
    & .\.venv\Scripts\python.exe experiments/10e_final_stress_audit.py --outdir research_automation/output/reproduction/phase10e

Choose an unused output directory to preserve earlier reruns. The driver writes finite-grid, exit and selected residual results there. Only baseline and higher excitation receive full residual calculations; the other three cases retain null residual-width fields.

Some older experiment drivers write directly to their historical results directories. In particular, 10_discrete_policy_certificates.py and 10d_coupled_bernstein_enclosures.py use fixed output locations. Read the driver before executing it; do not overwrite the frozen results simply to inspect them. The aggregate outputs can be inspected directly, and the regression suite exercises their underlying methods.

## Corrected AAPL count experiment

The empirical comparison uses Nasdaq AAPL **2019-12-30 only**. It counts every distinct signed displayed execution timestamp by mark in fixed 500 ms and 1 s bins. It is a directly specified conditional count model, not the exact binned marginal of a latent Hawkes process.

Re-estimation requires the separately held displayed execution CSV and its matching extraction QC JSON. The adapter validates the pairing and selected QC conditions. See [Data availability](DATA_AVAILABILITY.md) for the observation units and exclusions.

With those files already in the local canonical workspace, run:

    $env:OPENBLAS_NUM_THREADS = '1'
    $env:PYTHONDONTWRITEBYTECODE = '1'
    & .\.venv\Scripts\python.exe experiments/12_binned_count_aapl.py --csv data/processed/AAPL_2019/AAPL_2019-12-30_displayed_signed.csv --outdir research_automation/output/reproduction/aapl_count --maxiter 150

Choose an unused output directory. The paired file must be named AAPL_2019-12-30_qc.json beside the displayed CSV. No raw-feed extraction or download is part of this command. Historical results/publication_study outputs remain available for comparison.

The fit period is 09:30–12:30 Eastern time, internal validation is 12:30–13:30, the final fit uses the full morning, and scoring uses the fixed 13:30–16:00 afternoon. Fit likelihood chooses optimizer starts; validation chooses beta. Adaptive count forecasts update every scored bin. Cap and negative-binomial checks were developed after inspecting initial afternoon diagnostics and are exploratory sensitivity analyses on a reused holdout.

## Building the paper

The canonical corrected source is [paper/PROJECT2_FULL_MANUSCRIPT.tex](../paper/PROJECT2_FULL_MANUSCRIPT.tex). Compilation inputs and commands are listed in [paper/README_V1_1.md](../paper/README_V1_1.md). An existing pdflatex installation can build it using paper/BUILD_PAPER_v1_1.ps1.

The author supplied the externally compiled [v1.1 PDF (33 pages)](../paper/PROJECT2_FULL_MANUSCRIPT_v1_1.pdf). Local checks and the build-verification limits are recorded in [paper verification](PAPER_RELEASE_VERIFICATION.md). The preserved older PROJECT2_FULL_MANUSCRIPT.pdf is a v1 draft and is excluded from the repository.

## Interpreting the evidence

Finite Bellman identities concern the specified finite reference model. Continuous residual/exit comparisons require their stated process, control, stopping and interface assumptions. Production interval endpoints use ordinary floating-point arithmetic and are not full outward-rounded certificates. The count scores are one-session predictive diagnostics, with no independent-day significance, identified parent orders or demonstrated maker profitability.
