# Data availability and observation definitions

This repository contains research code, synthetic tests, aggregate results and manuscript assets. It does not redistribute raw Nasdaq or LOBSTER records, extracted execution-level CSVs, provider archives or proprietary datasets.

## Included evidence

The numerical studies use explicitly specified synthetic Hawkes-driven control problems. Their aggregate outputs under results/phase10/ through results/phase10e/ are sufficient to inspect the manuscript's reported finite regrets, exit allowances and residual widths. The regression tests generate their own small fixtures.

The corrected AAPL experiment's public evidence consists of aggregate score, parameter, validation and calibration tables under results/publication_study/. These support checking the reported arithmetic and model comparisons without publishing execution rows. Re-estimating the empirical models requires separately obtained source records and the validated extraction pair described below.

## Nasdaq AAPL single-session input

The main empirical sample is Nasdaq AAPL on **30 December 2019**:

- 60,060 regular-session signed displayed E/C execution rows.
- 40,120 distinct signed displayed execution timestamps, with no mixed-sign timestamp groups in this sample.
- 7,017 hidden unsigned P-trade rows, excluded from the signed analysis.
- 27,593 distinct timestamp groups in the morning and 12,527 in the afternoon.

Signed displayed executions use tracked resting-order sides from the ITCH order lifecycle. Hidden P-message side fields are not used as aggressor labels. These are execution observations from one venue, not identified parent market orders or fills of the hypothetical market maker.

The corrected count experiment retains all distinct signed timestamps in fixed 500 ms and 1 s clock bins. The afternoon contains 18,000 half-second bins or 9,000 one-second bins. Competing forecasts at one width score the same two-mark count vectors.

The historical first-event-per-(bin, mark) protocol retained 16,589 events at 500 ms. It suppressed later same-mark events within a bin. Its earlier continuous Hawkes candidate score is preserved as a descriptive historical comparison; it is not the exact likelihood of that selection mechanism and is separate from the corrected count scores.

## Local extracted pair needed for empirical reproduction

The corrected driver expects:

    data/processed/AAPL_2019/AAPL_2019-12-30_displayed_signed.csv
    data/processed/AAPL_2019/AAPL_2019-12-30_qc.json

The QC file contains the displayed-CSV hash and extraction quality counters. The adapter verifies their agreement and rejects certain unresolved-reference, timestamp and trading-status conditions. The finalization audit matched the local displayed CSV and QC pair. That establishes internal consistency of the supplied extract; it does not authenticate the raw feed against an independent official checksum or reproduce the parser with a second full-feed decoder.

The source parser and extraction driver remain available for readers who separately hold suitable inputs and have permission to use them. Portfolio reproduction does not require a new raw-feed download or extraction. See [Reproducibility](PORTFOLIO_REPRODUCIBILITY.md) for the corrected driver's actual arguments and an output directory that preserves the frozen tables.

## LOBSTER inputs and scope

Earlier AAPL, MSFT and AMZN LOBSTER samples all share **21 June 2012**. They are not distinct independent trading days, and they differ in venue coverage and observation definition from the Nasdaq 2019 sample. Their original ZIPs, message rows and order-book rows are excluded from the repository.

No provider access rights are conferred by this repository. Obtain market inputs separately under the applicable provider terms. Data and credentials should remain outside Git tracking, including extracted/processed records and their local provenance files.

## Limits on empirical interpretation

The empirical study has one Nasdaq session. Morning-only parameter fitting and causal per-bin forecasts do not provide independent-day generalization or population confidence intervals. The cap and negative-binomial robustness analyses are exploratory because they were developed after initial afternoon diagnostics.

The observed-count autoregression does not identify a parent-order Hawkes kernel or a physical decay timescale. The market-making fill curve, compensated adverse jumps and inventory objective belong to the synthetic control model; they are not calibrated from actual maker fills. No real trading profitability is claimed.
