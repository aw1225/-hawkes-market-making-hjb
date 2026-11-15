# Project 2 research manuscript v1.1

Canonical corrected source: PROJECT2_FULL_MANUSCRIPT.tex. Scientific source remains v0.17 plus the preserved Stage 02 count implementation; this is a manuscript correction release. The original v1 paper package is preserved in releases/PROJECT2_MANUSCRIPT_v1_DRAFT_BACKUP.zip.

The v1.1 source adopts an explicit inactive quote, supplies the branching/exit proof and exact allowance, states the conditional evaluator's policy/independence scope, corrects empirical selection/update descriptions and exploratory disclosures, and includes verified method citations and exact rounding corrections. Figure 4 is the new horizontal-bar count_score_gains_v1_1.pdf; older figure assets are preserved.

## PDF status and compilation inputs

The author supplied the externally compiled **33-page corrected v1.1 PDF**, [PROJECT2_FULL_MANUSCRIPT_v1_1.pdf](PROJECT2_FULL_MANUSCRIPT_v1_1.pdf). Its page count and selected pages were checked locally; see [current verification](../docs/PAPER_RELEASE_VERIFICATION.md). No local LaTeX rebuild was performed during portfolio preparation. The preserved PROJECT2_FULL_MANUSCRIPT.pdf is the **v1 draft** and is excluded from the repository.

These exact files suffice for external compilation, retaining the relative layout:

- paper/PROJECT2_FULL_MANUSCRIPT.tex
- paper/references_v1_1_items.tex (rendered bibliography; BibTeX is not required)
- paper/references.bib (synchronized reference metadata)
- paper/figures/finite_policy_regret.pdf
- paper/figures/coupled_residual_benchmark.pdf
- paper/figures/stress_near_cap.pdf
- paper/figures/count_score_gains_v1_1.pdf

With an existing pdflatex installation, run three passes from the paper directory:

    pdflatex -interaction=nonstopmode -halt-on-error -jobname=PROJECT2_FULL_MANUSCRIPT_v1_1 PROJECT2_FULL_MANUSCRIPT.tex

Alternatively, from the project root:

    powershell -NoProfile -File paper/BUILD_PAPER_v1_1.ps1 -CompilerPath "path/to/existing/pdflatex.exe"

The script keeps build intermediates under research_automation/output/latex_v1_1 and produces paper/PROJECT2_FULL_MANUSCRIPT_v1_1.pdf. Required packages are listed in the source preamble: geometry, fontenc/inputenc, lmodern, microtype, AMS/mathtools/bm, booktabs/array/threeparttable/longtable, graphicx/float/subcaption, enumitem, natbib, fancyhdr, xcolor, hyperref, cleveref and algorithm2e. No dependency is installed by the script.

Inspect the rebuilt PDF's long proof equations, tables and page breaks, Figure 4 labels, and typed references to Assumption 6.1, Proposition 6.2 and Proposition 7.1. Source uses explicit typed references to avoid the original shared-counter cleveref defect.

## Reproduction without changing frozen results

Run tests with the existing environment and local scratch:

    .venv/Scripts/python.exe -m pytest -q -p no:cacheprovider --basetemp research_automation/output/pytest_v1_1_reproduction

Set OPENBLAS_NUM_THREADS=1. The finalization run passed 258 tests. The independent source-to-table audit is research_automation/output/04_FINAL_TABLE_REPRODUCIBILITY_AUDIT.md, with a checking script that writes only new audit JSON. Original scientific experiment drivers may write their historical result paths; use a designated new output path for any future rerun.

The historical source-only ZIP excludes data/, the virtual environment, old ZIP archives, compiled manuscript PDFs and pytest scratch. It remains unchanged. The portfolio repository additionally includes the corrected v1.1 PDF. Both include source, tests, experiment drivers, aggregate result CSV/JSON and manuscript figure assets. Running the empirical experiment from scratch still requires the separately held validated displayed CSV and paired QC; exchange event rows are not redistributed.

Final claims and completion status are in research_automation/output/04_FINAL_CLAIMS_LEDGER.md and 04_RESEARCH_COMPLETION_REPORT.md.
