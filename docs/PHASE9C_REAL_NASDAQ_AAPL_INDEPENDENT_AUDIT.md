# Phase 9C — AAPL 2019-12-30 real Nasdaq ITCH export audit

**Audit status:** Reduced-output integrity checks PASS; independent raw binary decoder and official MD5 authentication PENDING. This audit does **not** establish the economic validity of a Hawkes-driven market-making strategy or cross-day empirical reliability.

**Data supplied:** `AAPL_2019_ITCH_Audit(1).zip` (signed E/C prints, unsigned P prints, and extraction QC JSON). The raw `12302019.NASDAQ_ITCH50.gz` remains on the user's computer. The extractor is Phase 9C v0.12.0. This audit checks the output directly, reviews the extractor logic, and independently recomputes observation-unit statistics; it does **not** independently decode the original 3.52GB binary.

## Provenance and cryptographic checks

- Date: **2019-12-30**, symbol: **AAPL**, stock locate: **13**.
- Compressed source size reported in QC: **3,524,013,057 bytes**, consistent with the Nasdaq directory listing.
- Source SHA-256 **as reported by the extractor and previously shown in user's Windows shell**: `ef03df46a27e6bda4dead017f84c2e3979df7211f02c7868b51d53fceb99c689`.
- Displayed CSV SHA-256 independently re-computed and matched QC: `f2745cc9ee30fedc14bfebf5da72a6a70786f1f358243d1adabcfa76472901e1`.
- Hidden CSV SHA-256 independently re-computed and matched QC: `f1a901cb982402a871364be43ba82141e1ff7d4c7951c89db560b79d7e49f78f`.
- ZIP CRC passes. Both CSV headers match expected schema. Date, symbol, mark, inverse resting/aggressor side, row counts, session timestamps, positive prices/volumes, time conversion, unique match IDs and monotonic output timestamps pass checks.
- **Independent source authentication is not complete.** Nasdaq's directory lists a companion MD5 but the individual file URL returned HTTP 404 when consulted. No independent official MD5 match or second raw-ITCH decoding has been performed.

## Extractor QC report — what it does and does not say

| QC item | Value | Interpretation |
|---|---:|---|
| Entire daily market feed messages processed (self-reported) | 268,744,780 | Whole-market decoding pass completed |
| AAPL located messages | 1,519,864 | All target message-type subtotals sum exactly |
| Missing execution/cancel/delete order references | 0 reported | The extractor did not report an unresolved order reference; not independently checked against raw ITCH |
| Missing replace references | 0 reported | Same qualification |
| Nonmonotone feed timestamps | 0 reported | Separate CSV checks also find sorted times |
| Broken match IDs | 0 reported | No broken-trade removals needed according to extractor |
| Active order references at end | 0 reported | Self-reported; not a separate reconstructed-book audit |
| AAPL trading-action `H` messages | 1 | **State T = Trading on Nasdaq**, time 03:09:14.654, not a regular-session halt |
| Crossing Q records | 2 | Deliberately excluded from standard E/C series |
| Nonprintable C records | 34 | Deliberately excluded |

**Important software gate correction:** The original `itch_phase9b_adapter.from_extracted_csv()` rejected *all* `H` messages as “halt records,” even a preopening `T` trading-status spin. ITCH uses the `H` **message type** for all trading-status announcements, not only halts. According to Nasdaq's ITCH v5 specification, `T` means Trading on Nasdaq and the preopening spin normally includes these records. This exact AAPL day has only one such message, at approximately 03:09:14.654.

A narrowly scoped hotfix now permits pre-09:30 `T` status records; it still **rejects actual H/P/Q halts/pauses/quotation-only statuses, unknown states, and all intraday trading-action changes** pending independent review. Existing QC JSON is intentionally left unchanged; its broad warning remains historical and should be interpreted using the status code.

## Session trade prints

| Metric | Result |
|---|---:|
| Signed displayed E/C prints | **60,060** |
| E messages | 59,754 |
| Printable C messages | 306 |
| Buy-aggressor E/C prints (`mark=1`) | 31,270 (52.06%) |
| Sell-aggressor E/C prints (`mark=0`) | 28,790 (47.94%) |
| Displayed E/C shares | 5,026,882 |
| Buy-aggressor E/C shares | 2,619,296 |
| Sell-aggressor E/C shares | 2,407,586 |
| Unsigned P prints | **7,017** |
| Hidden P shares | 651,294 |
| P fraction of E/C + P prints | **10.46%** |
| P fraction of E/C + P shares | **11.47%** |
| Distinct exact E/C timestamps | **40,120** |
| Timestamps containing 2+ E/C prints | 11,314 |
| Rows belonging to such repeated timestamps | 31,254 (52.04% of E/C rows) |
| Opposite-mark records at the *same* nanosecond | **0** |
| Most E/C prints at one exact timestamp | 187 |
| Exact timestamp collapse: same-side next observation | 77.65% |
| 500ms collapsed: same-side next observation | 52.69% |

All 60,060 signed prints are within 09:30:00–16:00:00 exchange time. The two output streams have no shared match IDs. `P` prints have unknown side by the Nasdaq ITCH 5.0 protocol, so they must not be converted to `mark=0` or `mark=1`. The input is Nasdaq-venue executions only, not consolidated tape trades or parent order IDs.

### Accounting reconciliation

The extractors' raw AAPL counters contain 60,203 `E` messages and 340 `C` messages. Removing 34 nonprintable `C` records and **449 pre/post-regular-session signed prints** leaves 60,060 regular-session signed prints. The `P` count is 7,178; excluding **161 outside regular hours** leaves 7,017. No broken match IDs are reported. These are arithmetic reconciliation results based on the original QC report, **not** an independent raw binary count.

## Event definition sensitivity

| Event construction | Marked event count | Share of raw E/C prints |
|---|---:|---:|
| Raw displayed E/C prints | 60,060 | 100% |
| Exact nanosecond collapse | 40,120 | 66.80% |
| First event per (1ms bin, sign) | 28,736 | 47.85% |
| First event per (10ms bin, sign) | 23,670 | 39.41% |
| First event per (50ms bin, sign) | 20,884 | 34.77% |
| **First event per (500ms bin, sign)** | **16,589** | **27.62%** |
| First event per (1s bin, sign) | 14,291 | 23.79% |

Phase 9B's **frozen primary** 500ms specification produces **16,589** observations, with 8,777 buy marks and 7,812 sell marks. This was independently recomputed using **integer-nanosecond bucketing** and then reproduced with the Phase 9C adapter after the trading-action gate hotfix. This is an important independent check of the core event definition.

Same-sign persistence falls from **77.65%** among exact-timestamp-collapsed prints to **52.69%** among 500ms-coarsened events. Consequently, microsecond clustering must not be used uncritically to claim self-exciting market-order arrivals: repeated executions, splitting, short-term directional order flow and intraday seasonality all affect observations. The persistence values are *descriptive*; no inferential claim or Hawkes likelihood comparison is made here.

Half-hour signed-print activity shows a clear intraday structure (9,685 records in 09:30–10:00, versus 2,841 in 13:00–13:30 and 7,027 in 15:30–16:00), which reinforces the need for time-of-day controlled point-process baselines.

## Software change and reproducibility

- Changed `src/hawkes_mm/itch_phase9b_adapter.py` to allow only nonnegative pre-session `H:T` trading-state records and reject all potentially problematic status changes.
- Added `tests/test_phase9c_real_action_gate.py` with 10 independent test cases.
- **Phase 9C project:** 184/184 tests pass (previously 174).
- **Latest Phase 10D v0.16 project:** 247/247 tests pass (previously 237).
- Running `from_extracted_csv()` on this actual AAPL CSV after the hotfix passes the existing QC gates and produces 16,589 marked 500ms events; before the fix it raised `ValueError: Halt records require manual exclusion/review`.
- Included `independent_itch_csv_audit.py` to reproduce output-schema, integrity, timestamp and aggregation statistics from the supplied ZIP, independent of the Phase9C Python adapter.

## Scientific readiness assessment

**PASS — reduced-output pilot**: This is sufficient to declare that the Phase 9C extraction completed on one genuine 2019 Nasdaq sample, its exported CSV hashes and counts are internally consistent, and an observational 500ms event series can be constructed while respecting unknown hidden-side labels.

**PENDING — independent source verification:** Obtain the published source-file MD5 (or another trusted official fingerprint) and verify against the original local `.gz`, or establish trusted exchange-level provenance by other means. Independently decode a stratified sample of raw ITCH messages using a second implementation and reconcile `A/F/E/C/X/D/U/P/B` event counts, match IDs, prices and quantities. A zero missing-reference count from the original parser alone is not an independent proof.

**PENDING — genuine multi-day predictive comparison:** Freeze **multiple distinct, comparable Nasdaq trading dates** with train/validation/test separation; the existing 2012 LOBSTER sample cannot serve as equivalent Nasdaq training data. Then compare seasonal Poisson, adaptive-rate and marked Hawkes baselines on held-out dates and report sensitivity to event aggregation and choice of time unit.

**PENDING — structural economic calibration:** Execution clustering is not evidence that the market-making fill model or adverse-selection parameters are empirically identified. Those would require aligned quotes, order-book states and observed price responses under a consistent venue observation scheme.

## Relevant official sources

- Nasdaq ITCH 5.0, *Stock Trading Action* specification, page 10: `https://assets.ctfassets.net/mx0rke14e5yt/5Uz6MGJxbo4wRPou8KveFs/c511c075a3632b277dbfc47341551634/2-13_TVITCH_5.0.pdf`
- Nasdaq ITCH 5.0, *Non-cross P Trade Message*, pages 18–19: the P buy/sell indicator is always `B` after 14 July 2014 and cannot identify the resting-side trade direction.
- Official Nasdaq ITCH sample directory: `https://emi.nasdaq.com/ITCH/Nasdaq%20ITCH/` (source compressed file size listed as 3,524,013,057 bytes).

**Final status:** Pilot data consistency achieved; not yet a fully exchange-validated decoder or an independent-day Hawkes study.
