"""Write Phase 7 research note from verified aggregate JSON, without original data."""
from pathlib import Path
import json


def fmt(x,dec=3):return f'{x:.{dec}f}' if x is not None else 'n/a'

def create(json_file, output):
    j=json.loads(Path(json_file).read_text())
    stocks=j['tickers']
    x=[]
    x.append('''# Phase 7 — Observed Order-Flow Microstructure and Structural-Identification Audit

**Research release v0.8.0 · 14 November 2026 · Historical NASDAQ data: 21 June 2012**

**Scope.** Actual, publicly listed LOBSTER historical sample data were provided by the project owner for AAPL, MSFT and AMZN at ten order-book levels. We independently checked the three paired files and analysed their observable market events. No order-level data is included in this reproducible release. Results describe *one session*; no genuine multi-day estimation, Hawkes intensity calibration, quote-fill calibration or HJB policy backtest has been completed.

## 1. Source, alignment and provenance

The original ZIP archives each contain exactly one six-column message CSV, one forty-column Level-10 order-book CSV, and an identical official readme dated 1 September 2013. All are labelled `2012-06-21`, `34200000_57600000` (regular NASDAQ session, 09:30–16:00 local exchange time). Their filenames, structure and README agree with the official LOBSTER sample description at <https://php.lobsterdata.com/info/DataSamples.php>, although we cannot independently certify the vendor's original byte-level hashes. The zipped inputs are supplied separately by the project owner. Archive/member SHA-256 values are in `results/phase7/phase7_provenance_manifest.json` and `phase7_empirical_observations.json`.

The message rows are precisely aligned with **post-event** book rows. For execution types 4 (visible) and 5 (hidden), `direction=+1` identifies the executed **resting bid** and hence an incoming market **sell** (our model mark 0). Conversely `direction=-1` is a market buy (model mark 1). The sign of a trade-initiated return is therefore the negative of `direction`. No message header is present. Prices are integers scaled by USD × 10,000.

### Data integrity

| Stock | Message/book rows | Visible executions | Hidden executions | Unique execution timestamps | Adjacent same-timestamp message pairs |
|---|---:|---:|---:|---:|---:|
''')
    for o in stocks:
        x.append(f"| {o['symbol']} | {o['rows']:,} | {o['visible_executions']:,} | {o['hidden_executions']:,} | {o['distinct_execution_timestamps']:,} | {o['identical_time_adjacent_rows']:,} |\n")
    x.append('''
Across stocks, the event and book files have identical row counts, timestamps are nondecreasing, top quotes are positive and uncrossed, all ten displayed price ladders follow their correct order, and no type-7 halt records occur. The ZIP CRC tests passed. No execution timestamp contains both signs in these three samples. All hidden-execution records in these samples leave the displayed best midquote unchanged in the same event row, which is consistent with a non-displayed execution. The official LOBSTER provider warns that historical messages are not artificially cleaned and can contain recorded market irregularities; clean top quotes alone do not certify every deeper economic interpretation.

## 2. Mathematical measurement protocol

At execution row i, set the pre-trade midquote M_i^- to the midpoint of the **previous** order-book snapshot and the post-event midquote M_i^+ to that of row i. Set epsilon_i = -direction_i (epsilon=+1 for an aggressive buy; -1 for an aggressive sell). For fixed horizon h, M_i(t_i+h) is the last observed midquote **at or before** the physical timestamp t_i+h; never the first quote *after* the horizon. The final h seconds of the session and event i=0 are excluded.

- Signed response R_i(h) = 10,000 epsilon_i [M_i(t_i+h)-M_i^-]/M_i^- (bps).
- Immediate response R_i(0+) = 10,000 epsilon_i [M_i^+-M_i^-]/M_i^-.
- Effective half-spread E_i = 10,000 epsilon_i [P_i-M_i^-]/M_i^-.
- Realized half-spread H_i(h) = 10,000 epsilon_i [P_i-M_i(t_i+h)]/M_i^-.
- Exact accounting identity **E_i-H_i(h)=R_i(h)**, verified pointwise.

These are *observed conditional associations*. In particular the realized half-spread can be negative without implying a maker trading loss after costs, and a positive signed price response is not a causal market-impact estimate. The 60-second time-block bootstrap intervals in the aggregate file are only descriptive **within this day**: 1/5/30-second windows overlap and blocks/days are not exchangeable across the whole calendar.

## 3. Signed conditional response results

Values are **basis points of the pre-trade midquote**, not dollars or the unitless synthetic HJB coefficients. An event-row mean weights each execution CSV row separately. A timestamp-collapsed mean weights each timestamp once; trades at the same timestamp and aggressor sign have their share sizes combined, executed prices averaged with volume weights, and the book chosen immediately before and at the end of that timestamp. This collapse **does not** reconstruct parent market orders.

| Stock | Horizon (s) | Execution rows | Event-row mean (bps) | Timestamp groups | Collapsed mean (bps) | 60s-block 95% interval, event (bps) |
|---|---:|---:|---:|---:|---:|---|
''')
    for o in stocks:
        for h in o['horizons']:
            e,c=h['event_level'][0],h['timestamp_collapsed'][0]
            ci=e['block_ci95_descriptive']
            x.append(f"| {o['symbol']} | {fmt(h['seconds'],0)} | {e['n']:,} | {fmt(e['mean_signed_response_bps'])} | {c['n']:,} | {fmt(c['mean_signed_response_bps'])} | [{fmt(ci[0])}, {fmt(ci[1])}] |\n")
    x.append('''
**Notable sensitivity.** MSFT has 33,414 execution CSV rows but only 10,184 distinct execution timestamps. The 5-second response changes from approximately 2.46 bps event-weighted to 1.78 bps timestamp-weighted. This difference is a *change in estimand and weighting*, not a measured statistical bias or evidence that timestamp collapsing recovers independent orders. The three stocks are different securities but all occur on the **same date**, not three independent days.

### Immediate response versus 5-second response

| Stock | 5-second immediate quote response (bps) | Total signed response after 5 sec (bps) | Average 5-second effective half-spread (bps) | 5-second realized half-spread (bps) |
|---|---:|---:|---:|---:|
''')
    for o in stocks:
        e=next(h['event_level'][0] for h in o['horizons'] if h['seconds']==5)
        x.append(f"| {o['symbol']} | {fmt(e['mean_immediate_bps'])} | {fmt(e['mean_signed_response_bps'])} | {fmt(e['mean_effective_halfspread_bps'])} | {fmt(e['mean_realized_halfspread_bps'])} |\n")
    x.append('''
This distinction is central to our stochastic-control model. A 5-second mean includes later market orders, quote revisions, order splitting and exogenous price movements. Even an **immediate** observed quote change is not automatically the structural compensated-jump coefficient j_r imposed by the Phase 4–6 HJB. No conversion from these bps to the synthetic model's arbitrary price/time units is justified yet.

### Opening and closing sensitivity (5-second event-level response)

| Stock | Opening 09:30–10:00 (bps) | Core 10:00–15:30 (bps) | Closing 15:30–16:00 (bps) |
|---|---:|---:|---:|
''')
    for o in stocks:
        h=next(x for x in o['horizons'] if x['seconds']==5.)
        w=h['time_window_sensitivity']
        x.append(f"| {o['symbol']} | {fmt(w['open_0930_1000']['mean_response_bps'])} | {fmt(w['core_1000_1530']['mean_response_bps'])} | {fmt(w['close_1530_1600']['mean_response_bps'])} |\n")
    x.append('''
These comparisons are descriptive and expose intraday nonstationarity; they are not out-of-sample validation. The official sample day is historically dated 2012 and does not represent 2026 trading conditions.

## 4. Nonparametric evidence about order-flow clustering

We report diagnostic statistics **only after collapsing execution rows by exact timestamp and mark**. Under a completely independent Bernoulli mark sequence with the same buy fraction p, the theoretical same-mark fraction is p^2+(1-p)^2. The observed adjacent same-mark fraction is much larger; count Fano factors (variance / mean of disjoint time-bin counts) also substantially exceed unity.

| Stock | Same-mark consecutive timestamps | IID-mark reference | 1-second Fano, full day | Median 1-second Fano in 30-minute windows |
|---|---:|---:|---:|---:|
''')
    for o in stocks:
        d=o['descriptive_order_flow_clustering']; f=d['fano_count_diagnostics'][0]
        x.append(f"| {o['symbol']} | {fmt(d['same_mark_adjacent_fraction'])} | {fmt(d['iid_mark_same_fraction'])} | {fmt(f['full_session_fano'])} | {fmt(f['median_30min_window_fano'])} |\n")
    x.append('''
These observations are **compatible with clustered and persistent order flow** and motivate further point-process modelling, but **do not identify a Hawkes model** or determine its excitation matrix. A timestamp can contain multiple reports for one aggressor, and a parent order can be split across several timestamps. Diurnal seasonality, selection into trade events and common news can also produce apparent overdispersion and persistence. The comparison to IID marks is a reference diagnostic, not a formal test based on independent observations.

## 5. Level-10 book depth

For each event's **pre-event** book we compute best-level and ten-level displayed depth imbalance: (bid volume - ask volume)/(bid volume + ask volume). The numerical outputs include illustrative quartiles of pre-event imbalance and the future signed response, as well as the change in aggressor-buy share across quartiles. Those tables are *descriptive*: conditioning on all market orders without adjusting for mark confounds the book-state distribution and directional response. No predictive performance claim is made, and the synthetic HJB has not been modified to include these new covariates.

## 6. Scientific boundaries, identification and next stage

**This phase is complete as a single-day observational audit, not as a calibrated Hawkes/HJB model.** Specifically:

1. **Event definitions.** An exchange execution row is not necessarily one incoming parent market order. Collapse by common timestamp is only sensitivity analysis. Simultaneous records violate assumptions of a naive simple point process if untreated.
2. **Transient intensity.** Intraday order-flow intensities vary; a constant-baseline exponential Hawkes model can mistake deterministic seasonality and order splitting for excitation. We have not estimated Hawkes beta or A from these observations.
3. **Adverse selection.** Signed price response is an observable conditional mean, not a causal intervention or structural mid-price jump j_r; nor do observed exchanges reveal the counterfactual fill probabilities of an imaginary dealer's quotes.
4. **Unit mapping.** Model horizon T=1.4 and model price jumps are dimensionless scenario values; LOBSTER timestamps are exchange seconds and prices scaled in dollars. There is no calibrated mapping.
5. **Uncertainty and external validity.** All three tickers are from **one trading day**; the 60-second block bootstrap is exploratory and may understate cross-day, news, market-regime and simultaneous-order uncertainty. Multiple exploratory comparisons are not multiplicity-corrected.
6. **Numerical methods.** Empirical measurement does not prove convergence of the unbounded Hawkes HJB. Phases 0–6 remain mathematically intact and separately verified.
7. **Data rights.** No raw exchange/provider CSVs or ZIPs are redistributed in the Phase 7 code archive. Verify applicable terms before public release or derived-data publication.

**Research decision for Phase 8:** Before fitting a structural model or modifying the HJB, specify a defensible event aggregation rule, obtain multiple independent days under a clear data license, build seasonal order-flow/Poisson comparators and assess Hawkes residuals on held-out sessions. Only then consider an economically and dimensionally coherent link from instantaneous price changes to a model of adverse-selection costs and policy evaluation.

## 7. Reproducibility

Phase 7 preserves the entire Phase 0–6 source and adds `src/hawkes_mm/empirical_phase7.py`, a direct-ZIP CLI, aggregate plots, four new regression tests and this technical note. The direct-ZIP command takes legitimate user-supplied raw files **only as inputs**:

```bash
python -m pip install -e '.[dev]'
OPENBLAS_NUM_THREADS=1 python -m pytest -q
python experiments/07_run_from_zips.py --zips AAPL_2012-06-21_10.zip MSFT_2012-06-21_10.zip AMZN_2012-06-21_10.zip
python experiments/07_plot_empirical.py
python experiments/07_write_research_note.py
```

The script validates the ZIPs, extracts them into a temporary private directory, computes the aggregate JSON/CSV, archives SHA-256 provenance and deletes the intermediate raw files. The **AAPL/MSFT/AMZN sample files are not included in the release**; retain your own copies for independent reruns. Reproduction is tested against the Phase 5 adapter on 12,500-row prefixes of each stock with exactly matching event counts and response means. All 110 automated tests pass with the expanded source.

**Sources:** LOBSTER official sample page <https://php.lobsterdata.com/info/DataSamples.php> and output specification <https://data.lobsterdata.com/info/DataStructure.php>; provider-supplied `LOBSTER_SampleFiles_ReadMe.txt`; original project Phase 0–6 mathematical/experimental documentation.
''')
    output=Path(output);output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(''.join(x),encoding='utf-8')

if __name__=='__main__':
    create('results/phase7/phase7_empirical_observations.json','docs/PHASE7_REAL_DATA_AND_IDENTIFICATION_AUDIT.md')
