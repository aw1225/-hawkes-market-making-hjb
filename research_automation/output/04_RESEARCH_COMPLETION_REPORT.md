# Project 2 research completion — manuscript v1.1

**Verdict: READY TO FREEZE — corrected research source. PDF recompilation is pending.**

All required Stage03 correction groups are implemented. No unresolved MAJOR scientific correction was identified in the completed source checks. No new research phase, dataset acquisition, algorithm change, historical experiment rewrite or dependency installation was needed.

## Final paper and preservation

- Canonical v1.1 source: paper/PROJECT2_FULL_MANUSCRIPT.tex.
- Synchronized references: paper/references.bib and paper/references_v1_1_items.tex.
- Revised Figure4: paper/figures/count_score_gains_v1_1.pdf; horizontal grouped bars preserve canonical values. Its preview was visually inspected.
- Original v1 paper package: releases/PROJECT2_MANUSCRIPT_v1_DRAFT_BACKUP.zip, created before edits.
- Source-only release: releases/PROJECT2_RESEARCH_PAPER_v1_1_SOURCE.zip. Its SHA-256/file manifest is research_automation/output/04_RELEASE_MANIFEST.json.

## Corrections implemented and checked

1. Explicit predictable inactive quotes have zero fills and execution reward. Finite active offsets and the strictly positive finite scalar optimum preserve all historical numerical gains. Exact stopped policies are now admissible in the unbounded comparator.
2. The exit proof now includes the maximum-column-sum hypothesis, empty history, strict floor-plus-one threshold, dominating total-progeny distribution with PGF derivation, exit tail, exact conditional future counts, state/horizon monotonicity, explicit exit allowance and arbitrary/epsilon-optimal coupling. Zero excitation gives zero exit.
3. Conditional evaluation states its history/time/inventory policy class and Brownian/fill independence; random payoff and expected objective are distinct. Residual coverage is inventory-uniform, retaining interpolation and shifted-cap restrictions.
4. Empirical descriptions match fit-selected starts, morning-validation-selected decay, full-morning refit and every-bin adaptive updates. Cap/NB method development after initial afternoon diagnostics is disclosed as exploratory. Same-width Poisson/NB score comparison is stated correctly.
5. The common synthetic parameter vector, all stress changes, caps, terminal/inventory conventions and step counts are explicit. Primary method attribution is added without importing unverified theorem applicability.
6. Both source/fine value differences and the three-decimal43.751 gain are corrected. Typed assumption/proposition references replace defective shared-counter aliases.

## Verification actually executed

- Existing .venv, OPENBLAS_NUM_THREADS=1: **258 tests passed in12.21s**. Log: research_automation/logs/04_V1_1_PYTEST_LOG.txt.
- Independent numeric checker: all **106 numeric cells in nine tables** pass their displayed tolerances. No undefined references/citations or duplicate labels.
- All fourteen observed-count forecast rows reconstruct from integer timestamp groups and stored parameters: maximum Poisson score discrepancy7.275957614183426e-12; NB discrepancy0; shape-refit discrepancy2.9588553829285047e-12.
- Structural checks: balanced environments/braces/display delimiters, all four figure assets present, sixteen matching bibliography keys, all required correction predicates present.
- Hash preservation: all **213 preexisting scientific/source/test/result/processed-data files** in the preservation baseline remain byte-identical. The historical v1 PDF is also unchanged. New audit/figure files do not replace prior scientific outputs.
- Source release uses a whitelist, excludes all data/ and .venv/, old archives, scratch and compiled manuscript PDFs, and verifies archive CRC plus every included file's SHA-256.

## Compilation limitation and final rendered check

No usable pdflatex/lualatex/xelatex/tectonic command was available. A preexisting TeX directory was also checked but contained no usable pdflatex executable. Running paper/BUILD_PAPER_v1_1.ps1 reported compilation pending; nothing was installed.

The existing paper/PROJECT2_FULL_MANUSCRIPT.pdf is the historical v1 draft, **not v1.1**. No corrected PDF page count or visual page-break claim is made. paper/README_V1_1.md lists every exact external compilation input and the three-pass command; paper/BUILD_PAPER_v1_1.ps1 accepts an existing compiler path and produces a separately named v1.1 PDF. After compilation, inspect equations, tables, page breaks and typed references to Assumption6.1/Propositions6.2 and7.1 before freezing the rendered PDF.

The research and corrected source are ready to freeze under the explicitly limited claims in 04_FINAL_CLAIMS_LEDGER.md. Full outward rounding, independent Nasdaq dates, parent-order identification and empirical maker fills remain outside those claims.
