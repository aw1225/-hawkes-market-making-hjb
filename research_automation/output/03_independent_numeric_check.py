"""Read-only scientific evidence cross-check; writes only an audit JSON."""
import csv
import json
import math
from collections import defaultdict
from pathlib import Path
import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import gammaln

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "research_automation/output/03_NUMERICAL_CROSSCHECK.json"

def rows(path):
    with (ROOT/path).open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))

def jread(path):
    return json.loads((ROOT/path).read_text(encoding="utf-8"))

by = defaultdict(set)
source_rows = 0
for row in rows(Path("data/processed/AAPL_2019/AAPL_2019-12-30_displayed_signed.csv")):
    by[int(row["timestamp_ns"])].add(int(row["mark"]))
    source_rows += 1
summary = jread("results/publication_study/aapl_2019_binned_count_results.json")
poisson_rows = rows(Path("results/publication_study/aapl_2019_count_comparison.csv"))
nb_rows = rows(Path("results/publication_study/aapl_2019_nb_robustness.csv"))

def nb_score(y, m, shape):
    return float(np.sum(gammaln(y+shape)-gammaln(shape)-gammaln(y+1)
                        +y*np.log(m/shape)-(y+shape)*np.log1p(m/shape)))

audit = {"observed_rows": source_rows, "distinct_timestamps": len(by),
         "mixed_sign_timestamp_groups": sum(len(s)>1 for s in by.values()),
         "count_recomputations": [], "fit_budget": {}}
for width in summary["widths"]:
    delta = width["width_s"]
    ns = int(round(delta*1e9))
    n = 23400_000_000_000//ns
    split = 14400_000_000_000//ns
    y = np.zeros((n,2), np.int64)
    for t, marks in by.items():
        if len(marks)==1 and 34200_000_000_000 <= t < 57600_000_000_000:
            y[(t-34200_000_000_000)//ns,next(iter(marks))] += 1
    counts = y[split:].astype(float)
    x = 2*(np.arange(n)+.5)/n-1
    for name, model in width["models"].items():
        if "theta_log_count_baseline" in model:
            features = np.ones((n,1)) if model["degree"]==0 else np.column_stack((np.ones(n),x,x*x))
            m = np.exp(features @ np.asarray(model["theta_log_count_baseline"]).T)
            beta = model["beta_per_second"]
            if beta is not None:
                weights = np.asarray(model["offspring_weights"])
                decay = math.exp(-beta*delta)
                h = np.zeros(2)
                # Deliberately independent scalar recursion, not source lfilter.
                for b in range(n):
                    m[b] += (1-decay)*(weights @ h)
                    h = decay*h+y[b]
        else:
            window = float(name.split("_")[1][:-1])
            lookback = round(window/delta)
            prior_n = 300/delta
            prior = y[:split].mean(axis=0)
            sums = np.vstack((np.zeros(2),np.cumsum(y,axis=0)))
            m = np.empty((n,2))
            for b in range(n):
                begin = max(0,b-lookback)
                m[b] = (sums[b]-sums[begin]+prior_n*prior)/(b-begin+prior_n)
        predicted = m[split:]
        ll = float(np.sum(counts*np.log(predicted)-predicted-gammaln(counts+1)))
        record = next(r for r in poisson_rows if r["model"]==name and float(r["width_s"])==delta)
        nb_record = next(r for r in nb_rows if r["model"]==name and float(r["width_s"])==delta)
        shapes = np.array([float(nb_record[f"shape_mark{j}"]) for j in (0,1)])
        fresh_shapes = []
        for mark in (0,1):
            def nll(log_shape):
                shape=math.exp(log_shape)
                yy=y[:split,mark]
                mm=m[:split,mark]
                return -float(np.sum(gammaln(yy+shape)-gammaln(shape)-gammaln(yy+1)
                                     +yy*(np.log(mm)-log_shape)
                                     -(yy+shape)*np.log1p(mm/shape)))
            ans=minimize_scalar(nll,bounds=(math.log(.03),math.log(1e5)),method="bounded",
                                options={"xatol":1e-5,"maxiter":80})
            fresh_shapes.append(math.exp(ans.x))
        nb_ll=nb_score(counts,predicted,shapes)
        result={"width_s":delta,"model":name,
                "test_bins":len(counts),"test_counts_by_mark":counts.sum(axis=0).tolist(),
                "test_poisson_score":ll,"poisson_score_delta":ll-float(record["test_log_score"]),
                "test_nb_score":nb_ll,"nb_score_delta":nb_ll-float(nb_record["test_log_score"]),
                "nb_shapes_refit":fresh_shapes,
                "nb_shapes_refit_max_abs_delta":float(np.max(np.abs(np.array(fresh_shapes)-shapes))),
                "predicted_total":float(predicted.sum()),
                "predicted_total_delta":float(predicted.sum())-float(record["predicted_test_counts"]),
                "observed_zero_fractions":(counts==0).mean(axis=0).tolist(),
                "predicted_zero_fractions":np.exp(-predicted).mean(axis=0).tolist(),
                "pearson_dispersion":np.mean((counts-predicted)**2/predicted,axis=0).tolist(),
                "raw_mean":counts.mean(axis=0).tolist(),
                "raw_variance":counts.var(axis=0).tolist()}
        for key,col in [("observed_zero_fractions","observed_zero_fraction_by_mark"),
                        ("predicted_zero_fractions","predicted_zero_fraction_by_mark"),
                        ("pearson_dispersion","pearson_dispersion_by_mark")]:
            result[key+"_max_abs_delta"]=float(np.max(np.abs(np.array(result[key])-json.loads(record[col]))))
        audit["count_recomputations"].append(result)

validation=rows(Path("results/publication_study/aapl_2019_beta_validation.csv"))
starts=[s for r in validation for s in json.loads(r["starts"])]
audit["fit_budget"]={"candidates":len(validation),"starts":len(starts),
                     "converged":sum(s["converged"] for s in starts),
                     "not_converged":[{**{k:r[k] for k in ["width_s","baseline","beta_per_second"]},**s}
                                      for r in validation for s in json.loads(r["starts"]) if not s["converged"]]}
audit["selected_beta_from_validation"]=[
    {"width_s":delta,"baseline":baseline,
     "beta":float(max((r for r in validation if float(r["width_s"])==delta and r["baseline"]==baseline),
                      key=lambda r:float(r["validation_log_score"]))["beta_per_second"])}
    for delta in (.5,1.) for baseline in ("constant","seasonal")]
audit["max_poisson_score_abs_delta"]=max(abs(r["poisson_score_delta"]) for r in audit["count_recomputations"])
audit["max_nb_score_abs_delta"]=max(abs(r["nb_score_delta"]) for r in audit["count_recomputations"])
audit["max_refitted_shape_abs_delta"]=max(r["nb_shapes_refit_max_abs_delta"] for r in audit["count_recomputations"])
copied=rows(Path("paper/tables/coupled_residual_comparison.csv"))
canonical=rows(Path("results/phase10d/coupled_residual_comparison.csv"))
audit["copied_coupled_table_exact_rows_equal"]=copied==canonical
audit["coupled_error_budgets"]=[
    {"case":r["case"],
     "residual_plus_exit_minus_width":float(r["coupled_weighted_width"])+float(r["continuous_exit_loss"])-float(r["unbounded_width"]),
     "endpoint_difference_minus_width":float(r["unbounded_upper"])-float(r["unbounded_lower"])-float(r["unbounded_width"])}
    for r in canonical]
OUT.write_text(json.dumps(audit,indent=2,allow_nan=False)+"\n",encoding="utf-8")
print(json.dumps({k:audit[k] for k in ["observed_rows","distinct_timestamps","max_poisson_score_abs_delta",
                                     "max_nb_score_abs_delta","max_refitted_shape_abs_delta",
                                     "copied_coupled_table_exact_rows_equal"]},indent=2))
