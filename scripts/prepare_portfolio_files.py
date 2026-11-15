"""Build an explicit portfolio inclusion list without moving the workspace."""
from pathlib import Path
import json

ROOT=Path(__file__).resolve().parents[1]
files=set()
def add(name):
    p=ROOT/name
    if not p.is_file():
        raise FileNotFoundError(name)
    files.add(p.relative_to(ROOT).as_posix())
for name in ("README.md",".gitignore",".gitattributes","CITATION.cff","pyproject.toml",
             "PORTFOLIO_FILES.txt","scripts/prepare_portfolio_files.py",
             "scripts/audit_portfolio.py",".github/workflows/tests.yml"):
    if name not in (".gitignore","PORTFOLIO_FILES.txt"):
        add(name)
files.update((".gitignore","PORTFOLIO_FILES.txt"))
for folder in ("src","tests","experiments"):
    for p in (ROOT/folder).rglob("*.py"):
        if "__pycache__" not in p.parts:
            add(p.relative_to(ROOT).as_posix())
for name in ("scripts/verify_sha256.py","scripts/audit_itch_export.py"):
    add(name)
for name in ("MODEL_AND_DERIVATIONS.md","PHASE10A_DISCRETE_POLICY_CERTIFICATES.md",
             "PHASE10B_CONTINUOUS_EXIT_AND_OCCUPANCY_CERTIFICATES.md",
             "PHASE10C_CONTINUOUS_RESIDUAL_AND_POLICY_ENCLOSURES.md",
             "PHASE10D_COUPLED_BERNSTEIN_AND_ROUNDING_AUDIT.md",
             "PHASE9C_REAL_NASDAQ_AAPL_INDEPENDENT_AUDIT.md",
             "PORTFOLIO_REPRODUCIBILITY.md","DATA_AVAILABILITY.md","PORTFOLIO_RELEASE.md",
             "PAPER_RELEASE_VERIFICATION.md"):
    add("docs/"+name)
for pattern in ("*.csv","*.json"):
    for p in (ROOT/"results").rglob(pattern):
        add(p.relative_to(ROOT).as_posix())
add("results/publication_study/count_score_gains_v1_1.png")
for name in ("PROJECT2_FULL_MANUSCRIPT.tex","references.bib","references_v1_1_items.tex",
             "README_V1_1.md","BUILD_PAPER_v1_1.ps1","MANUSCRIPT_EVIDENCE_AUDIT.md",
             "make_count_figure_v1_1.py","make_figures.py"):
    add("paper/"+name)
for name in ("finite_policy_regret.pdf","coupled_residual_benchmark.pdf",
             "stress_near_cap.pdf","count_score_gains_v1_1.pdf"):
    add("paper/figures/"+name)
for p in (ROOT/"paper/tables").glob("*.csv"):
    add(p.relative_to(ROOT).as_posix())
for name in ("02_MATH_PROOF_APPENDIX.md","02_UPDATED_CLAIMS_LEDGER.md",
             "02_RESEARCH_RESULTS.md","02_SCIENTIFIC_AUDIT.md",
             "03_FINAL_PROOF_AUDIT.md","03_TABLE_AND_FIGURE_AUDIT.md",
             "03_CLAIM_AND_REFERENCE_AUDIT.md","03_REQUIRED_CORRECTIONS.md",
             "03_FINAL_MANUSCRIPT_VERDICT.md","03_independent_numeric_check.py",
             "04_FINAL_CLAIMS_LEDGER.md","04_FINAL_TABLE_REPRODUCIBILITY_AUDIT.md",
             "04_BIBLIOGRAPHY_VERIFICATION.md","04_RESEARCH_COMPLETION_REPORT.md",
             "04_final_numeric_check.py"):
    add("research_automation/output/"+name)
# A later approved PDF/license addition must be explicitly reviewed here.
for optional in ("paper/PROJECT2_FULL_MANUSCRIPT_v1_1.pdf","LICENSE","LICENSE-CODE",
                 "LICENSE-PAPER","LICENSING.md"):
    if (ROOT/optional).is_file():
        add(optional)
listing=sorted(files)
(ROOT/"PORTFOLIO_FILES.txt").write_text("\n".join(listing)+"\n",encoding="utf-8")
rules=[
    "# Portfolio publication allowlist. Regenerate with scripts/prepare_portfolio_files.py.",
    "# All other local research files remain on disk but are ignored.",
    "*","!*/",
]+["!/"+n for n in listing]+[
    "",
    "# Always exclude sensitive/large local trees, even when walking directories.",
    "/data/","/.venv/","/venv/","/.cache/","/.pytest_cache/","/.tmp/",
    "/.codex/","/.agents/","/.aws/",
    "/releases/","/Files/","/portfolio/","/Project2_Phase9C_v0_12_REDOWNLOAD/",
    "/research_automation/output/pytest*/","/research_automation/logs/",
    "**/__pycache__/","**/*.py[cod]","**/*.egg-info/",
    "*.zip","*.gz","*.7z","*.rar","*.tar","*.tgz",
    ".env",".env.*","*.pem","*.key","*.p12","*.pfx",
    "credentials*","id_rsa*","id_ed25519*",
    "*.aux","*.log","*.out","*.toc","*.fls","*.fdb_latexmk",
]
(ROOT/".gitignore").write_text("\n".join(rules)+"\n",encoding="utf-8")
summary={"files":listing,"file_count":len(listing),
         "source_release_baseline":"releases/PROJECT2_RESEARCH_PAPER_v1_1_SOURCE.zip",
         "pdf_v1_1_present":(ROOT/"paper/PROJECT2_FULL_MANUSCRIPT_v1_1.pdf").exists()}
(ROOT/"research_automation/output/05_PORTFOLIO_INCLUSION.json").write_text(
    json.dumps(summary,indent=2)+"\n",encoding="utf-8")
print("Publication inclusion list:",len(listing),"files")
