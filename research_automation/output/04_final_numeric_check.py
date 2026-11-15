"""Independent final table/score check; writes new Stage04 audit outputs only."""
from pathlib import Path
import csv
import json
import re
import hashlib

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT/"research_automation/output/04_FINAL_NUMERICAL_CROSSCHECK.json"
prior = ROOT/"research_automation/output/03_independent_numeric_check.py"
namespace = {"__file__": __file__, "__name__": "__audit_reconstruction__"}
source = prior.read_text(encoding="utf-8")
assert source.count("03_NUMERICAL_CROSSCHECK.json") == 1
exec(compile(source.replace("03_NUMERICAL_CROSSCHECK.json",
                            "04_FINAL_NUMERICAL_CROSSCHECK.json"),
             str(prior), "exec"), namespace)
audit = namespace["audit"]
audit["reconstruction_source_sha256"] = hashlib.sha256(prior.read_bytes()).hexdigest()
texpath = ROOT/"paper/PROJECT2_FULL_MANUSCRIPT.tex"
tex = texpath.read_text(encoding="utf-8")
blocks = re.findall(r"\\begin\{table\}.*?\\end\{table\}", tex, flags=re.S)
tables = {}
for block in blocks:
    labels = re.findall(r"\\label\{(tab:[^}]+)\}", block)
    if labels:
        tables[labels[-1]] = block

def rows(path):
    with (ROOT/path).open(newline="",encoding="utf-8") as f:
        return list(csv.DictReader(f))

def row_cells(label, row_prefix):
    lines = [line for line in tables[label].splitlines()
             if line.lstrip().startswith(row_prefix) and "&" in line]
    if len(lines) != 1:
        raise ValueError(f"{label}, {row_prefix}: expected one row, found {len(lines)}")
    return lines[0].split("&")[1:]

def display_value(cell):
    s = cell.split(r"\\")[0].strip()
    s = s.replace(r"\mathbf", "").replace("$", "").replace("{", "").replace("}", "")
    s = s.replace(r"\!", "").replace(r"\,", "").replace(",", "").strip()
    s = s.replace(r"\times10", "e").replace("^", "")
    match = re.fullmatch(r"(-?\d+(?:\.\d+)?)(?:e(-?\d+))?", s)
    if not match:
        raise ValueError("Unrecognized numeric display "+repr(s))
    mantissa = match.group(1)
    exponent = int(match.group(2) or 0)
    places = len(mantissa.split(".")[1]) if "." in mantissa else 0
    value = float(mantissa)*10.**exponent
    tolerance = .5*10.**(exponent-places) if "." in mantissa else 0.
    return value,tolerance

cell_checks=[]
def check(label, prefix, expected):
    cells = row_cells(label,prefix)
    if len(cells)!=len(expected):
        raise ValueError((label,prefix,len(cells),len(expected)))
    for index,(cell,want) in enumerate(zip(cells,expected),1):
        value,tolerance=display_value(cell)
        difference=abs(value-float(want))
        ok=difference<=tolerance*(1+1e-8)+1e-14*max(1.,abs(float(want)))
        cell_checks.append({"table":label,"row":prefix,"column":index,
                            "display_value":value,"canonical_value":float(want),
                            "tolerance":tolerance,"difference":difference,"passed":ok})

for r in rows("results/phase10/poisson_limit_refinement.csv"):
    check("tab:time",r["steps"]+" &", [r[k] for k in
          ["dt","discrete_value","ode_reference","absolute_error"]])
sensitivity={int(r["nx"]):r for r in rows("results/phase10/hjb_parameter_sensitivity.csv")
             if r["group"]=="spatial_fixed_time_cap"}
for r in rows("results/phase10/finite_grid_policy_regret.csv"):
    if r["policy"].startswith("grid_"):
        n=int(r["source_n"])
        check("tab:finite","$"+str(n)+r"\times"+str(n)+"$",
              [sensitivity[n]["delta_from_reference"],r["initial_regret"],r["cumulative_sup_gap"]])
d=json.loads((ROOT/"results/phase10d/phase10c_reference.json").read_text())
check("tab:coupled","History-weighted residual width",
      [d["original_weighted_width"],d["coupled_weighted_width"]])
check("tab:coupled","Unchanged continuous exit allowance",
      [d["continuous_exit_loss"],d["continuous_exit_loss"]])
check("tab:coupled","Combined width for unbounded value",
      [d["original_weighted_width"]+d["continuous_exit_loss"],d["unbounded_width"]])
stress=json.loads((ROOT/"results/phase10e/phase10e_stress.json").read_text())
prefixes=["Baseline","Higher excitation","Longer horizon","Larger inventory","Stronger adverse jumps"]
for r,prefix in zip(stress,prefixes):
    check("tab:stress",prefix,[r[k] for k in
          ["finite_baseline_regret","finite_near_cap_regret","continuous_exit_value_allowance"]])
data_values={"Displayed signed execution rows":60060,
             "Distinct signed execution timestamps":40120,
             "Hidden unsigned P trades":7017,
             "Old 500-ms retained proxy events":16589,
             "Distinct timestamps discarded by old protocol":40120-16589}
for prefix,want in data_values.items():
    cell=row_cells("tab:data",prefix)[0]
    value,tolerance=display_value(cell)
    cell_checks.append({"table":"tab:data","row":prefix,"column":1,"display_value":value,
                        "canonical_value":want,"tolerance":tolerance,"difference":abs(value-want),
                        "passed":value==want})
order=["constant_poisson","seasonal_poisson","constant_memory","seasonal_memory",
       "adaptive_300s","adaptive_1800s","adaptive_3600s"]
poiprefix=["Constant Poisson","Quadratic-clock Poisson",r"\textbf{Constant exponential memory}",
           "Quadratic-clock memory","Adaptive trailing count, 300 s",
           "Adaptive trailing count, 1800 s","Adaptive trailing count, 3600 s"]
nbprefix=["Constant baseline","Quadratic-clock baseline",r"\textbf{Constant exponential memory}",
          "Quadratic-clock memory","Adaptive trailing count, 300 s"]
for label,path,prefix in [
    ("tab:countresults","results/publication_study/aapl_2019_count_comparison.csv",poiprefix),
    ("tab:nb","results/publication_study/aapl_2019_nb_robustness.csv",nbprefix)]:
    allrows=rows(path)
    for name,p in zip(order,prefix):
        wanted=[]
        for delta in (.5,1.):
            r=next(r for r in allrows if float(r["width_s"])==delta and r["model"]==name)
            wanted.extend([r["test_log_score"],r["gain_per_1000_bins"]])
        check(label,p,wanted)
all_labels=re.findall(r"\\label\{([^}]+)\}",tex)
refkeys=[key for group in re.findall(r"\\(?:[cC]ref|ref|eqref)\{([^}]+)\}",tex)
         for key in group.split(",")]
combined_bib=tex
for included in re.findall(r"\\input\{([^}]+)\}",tex):
    p=ROOT/"paper"/included
    if not p.suffix:
        p=p.with_suffix(".tex")
    if p.exists():
        combined_bib+="\n"+p.read_text(encoding="utf-8")
cites=[key for group in re.findall(r"\\cite[pt]?\{([^}]+)\}",tex)
       for key in group.split(",")]
bibkeys=re.findall(r"\\bibitem(?:\[[^\]]+\])?\{([^}]+)\}",combined_bib)
audit["final_manuscript_sha256"]=hashlib.sha256(texpath.read_bytes()).hexdigest()
audit["table_labels"]=list(tables)
audit["table_cell_checks"]=cell_checks
audit["table_cells_passed"]=sum(x["passed"] for x in cell_checks)
audit["table_cells_failed"]=[x for x in cell_checks if not x["passed"]]
audit["qualitative_tables_present"]={k:k in tables for k in ["tab:evidence","tab:sourcecross"]}
audit["undefined_references"]=sorted(set(refkeys)-set(all_labels))
audit["duplicate_labels"]=sorted({key for key in all_labels if all_labels.count(key)>1})
audit["undefined_citations"]=sorted(set(cites)-set(bibkeys))
audit["corrected_prose_gain_43_751"]=bool(re.search(r"43\.751",tex))
audit["old_source_value_displays_absent"]=not (r"-9.20\times10^{-5}" in tex or r"-2.40\times10^{-5}" in tex)
audit["new_theorem_types_use_explicit_refs"]=all(
    not re.search(r"\\[cC]ref\{"+re.escape(key)+r"\}",tex)
    for key in ["ass:residual","prop:stopped","prop:bernstein"])
OUT.write_text(json.dumps(audit,indent=2,allow_nan=False)+"\n",encoding="utf-8")
print(json.dumps({k:audit[k] for k in
                 ["table_labels","table_cells_passed","table_cells_failed",
                  "undefined_references","undefined_citations","duplicate_labels",
                  "corrected_prose_gain_43_751","old_source_value_displays_absent"]},indent=2))
