"""One-session AAPL count forecast on observed distinct signed timestamps.

Historical Phase 11 first-per-bin point-process scores are never overwritten.
All outputs from this experiment go to results/publication_study/.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from hawkes_mm.binned_count_forecast import (
    CountModel, SESSION_START_NS, adaptive_count_means, count_log_score,
    count_timestamp_groups, fit_count_model, fit_nb_shapes, forecast_means,
    negative_binomial_log_score, offspring_weights,
)
from hawkes_mm.itch_phase9b_adapter import from_extracted_csv


DEFAULT_BETAS = (0.001, 0.01, 0.05, 0.2, 1., 5., 20., 40., 80.)
FIT_END_S = 45_000       # 12:30, internal selection fit ends here
TRAIN_END_S = 48_600     # 13:30, frozen afternoon starts here
END_S = 57_600           # 16:00


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def load_distinct_signed_timestamps(path: Path):
    """Use all exact timestamp groups; reject ambiguous simultaneous marks."""
    by_time = defaultdict(set)
    rows = 0
    with path.open(newline="") as f:
        for row in csv.DictReader(f):
            by_time[int(row["timestamp_ns"])].add(int(row["mark"]))
            rows += 1
    kept = [(t, next(iter(m))) for t, m in sorted(by_time.items()) if len(m) == 1]
    return (np.asarray([x[0] for x in kept], np.int64),
            np.asarray([x[1] for x in kept], np.int64),
            {"signed_rows": rows, "distinct_timestamps": len(by_time),
             "mixed_sign_timestamps_excluded": len(by_time)-len(kept)})


def bin_index(second: int, width_ns: int) -> int:
    numerator = second*1_000_000_000 - SESSION_START_NS
    if numerator % width_ns:
        raise ValueError("split must coincide with bin boundary")
    return numerator // width_ns


def serialize(model: CountModel) -> dict:
    return {"degree": model.degree, "beta_per_second": model.beta,
            "offspring_cap": model.cap,
            "theta_log_count_baseline": model.theta.tolist(),
            "offspring_weights": None if model.beta is None else offspring_weights(model.logits, model.cap).tolist(),
            "max_column_sum": None if model.beta is None else
                float(np.max(np.sum(offspring_weights(model.logits, model.cap), axis=0)))}


def run(csv_path: Path, outdir: Path, *, widths_s=(.5, 1.),
        betas=DEFAULT_BETAS, maxiter=150):
    csv_path = Path(csv_path)
    outdir = Path(outdir)
    if csv_path.name != "AAPL_2019-12-30_displayed_signed.csv":
        raise ValueError("this frozen experiment requires the audited 2019 AAPL CSV")
    if not betas or any(b <= 0 for b in betas):
        raise ValueError("positive beta grid required")
    historical_path = Path("results/phase11/AAPL_2019_single_day_results.json")
    historical = json.loads(historical_path.read_text())
    session, qc = from_extracted_csv(csv_path)   # validates paired QC and source hash
    t_ns, marks, source_counts = load_distinct_signed_timestamps(csv_path)
    if len(t_ns) != historical["scales"][0]["counts"]["total"] or len(session.times) != 16_589:
        raise AssertionError("observed timestamp/legacy proxy counts changed")
    if source_counts["signed_rows"] != qc["raw_signed_execution_rows"]:
        raise AssertionError("signed row count disagrees with QC")
    if source_counts["mixed_sign_timestamps_excluded"] != qc["mixed_sign_timestamps_excluded"]:
        raise AssertionError("ambiguous timestamp count disagrees with QC")
    result = {"experiment": "observed_timestamp_bin_counts_AAPL_2019-12-30",
              "source_csv_sha256": sha256(csv_path), "historical_phase11_sha256": sha256(historical_path),
              "historical_primary_gain_nats_per_selected_event":
                  historical["scales"][2]["hawkes_minus_constant_poisson_per_event"],
              "observation": "count all distinct signed displayed execution timestamps in each fixed clock bin by mark; no first-in-bin censoring",
              "model": "conditional independent Poisson counts with baseline and optional exponentially weighted past observed counts; not a latent continuous Hawkes marginal",
              "selection": "09:30-12:30 fit, 12:30-13:30 validation for beta; refit 09:30-13:30; frozen 13:30-16:00 test",
              "beta_grid_s_inverse": list(betas), "optimizer_starts": ["weak", "self", "cross"],
              "optimizer_maxiter": maxiter, "source_counts": source_counts,
              "cap_sensitivity_grid": [.8, .95, .99], "widths": []}
    trial_rows = []
    comparison_rows = []
    cap_rows = []
    nb_rows = []
    outdir.mkdir(parents=True, exist_ok=True)

    for width_s in widths_s:
        width_ns = int(round(width_s*1e9))
        if width_ns != width_s*1e9:
            raise ValueError("width not exact in nanoseconds")
        counts = count_timestamp_groups(t_ns, marks, width_ns)
        fit_end = bin_index(FIT_END_S, width_ns)
        train_end = bin_index(TRAIN_END_S, width_ns)
        end = bin_index(END_S, width_ns)
        if len(counts) != end or counts.sum() != len(t_ns):
            raise AssertionError("count bins do not reconcile with observed timestamp groups")
        data = {"width_s": width_s, "total_bins": len(counts),
                "fit_bins": fit_end, "validation_bins": train_end-fit_end,
                "test_bins": end-train_end,
                "train_timestamp_groups": int(counts[:train_end].sum()),
                "test_timestamp_groups": int(counts[train_end:].sum()),
                "test_mark_counts": counts[train_end:].sum(axis=0).astype(int).tolist(),
                "selected_beta": {}, "models": {}}
        selected = {}
        for degree, label in ((0, "constant"), (2, "seasonal")):
            candidates = []
            for beta in betas:
                model, starts = fit_count_model(counts, width_s, degree, fit_end,
                                                beta=beta, maxiter=maxiter)
                means = forecast_means(model, counts, width_s)
                val = count_log_score(counts, means, fit_end, train_end)
                fit = count_log_score(counts, means, 0, fit_end)
                candidates.append((val, beta, model))
                trial_rows.append({"width_s": width_s, "baseline": label, "beta_per_second": beta,
                                   "fit_log_score": fit, "validation_log_score": val,
                                   "best_start": max(starts, key=lambda x: x["fit_log_score"])["start"],
                                   "starts": json.dumps(starts, separators=(",", ":")),
                                   "max_column_sum": serialize(model)["max_column_sum"]})
            _, best_beta, _ = max(candidates, key=lambda x: x[0])
            model, final_starts = fit_count_model(counts, width_s, degree, train_end,
                                                  beta=best_beta, maxiter=maxiter)
            selected[label+"_memory"] = model
            data["selected_beta"][label] = best_beta
            data["models"][f"{label}_memory"] = {**serialize(model),
                "selection_validation_log_score": max(candidates, key=lambda x: x[0])[0],
                "final_starts": final_starts}
            print(f"{width_s:g}s {label}: beta={best_beta:g}, validation={max(candidates, key=lambda x: x[0])[0]:.3f}", flush=True)

        for degree, label in ((0, "constant"), (2, "seasonal")):
            model, starts = fit_count_model(counts, width_s, degree, train_end, maxiter=maxiter)
            selected[label+"_poisson"] = model
            data["models"][f"{label}_poisson"] = {**serialize(model), "final_starts": starts}

        forecasts = {name: forecast_means(model, counts, width_s) for name, model in selected.items()}
        for window in (300., 1800., 3600.):
            forecasts[f"adaptive_{int(window)}s"] = adaptive_count_means(
                counts, width_s, train_end, window)
        base_score = count_log_score(counts, forecasts["constant_poisson"], train_end, end)
        for name, means in forecasts.items():
            test_score = count_log_score(counts, means, train_end, end)
            observed = counts[train_end:end]
            predicted = means[train_end:end]
            row = {"width_s": width_s, "model": name,
                   "selected_beta_per_second": selected[name].beta if name in selected else None,
                   "test_log_score": test_score,
                   "gain_vs_constant_poisson": test_score-base_score,
                   "gain_per_1000_bins": 1000*(test_score-base_score)/(end-train_end),
                   "observed_test_counts": int(observed.sum()),
                   "predicted_test_counts": float(predicted.sum()),
                   "pearson_dispersion_by_mark": json.dumps(
                       np.mean((observed-predicted)**2/predicted, axis=0).tolist()),
                   "observed_zero_fraction_by_mark": json.dumps(
                       np.mean(observed == 0, axis=0).tolist()),
                   "predicted_zero_fraction_by_mark": json.dumps(
                       np.mean(np.exp(-predicted), axis=0).tolist()),
                   "test_bins": end-train_end}
            comparison_rows.append(row)
            data["models"].setdefault(name, {})["heldout"] = row
        nb_shapes = {name: fit_nb_shapes(counts, means, train_end)
                     for name, means in forecasts.items()}
        nb_base = negative_binomial_log_score(
            counts, forecasts["constant_poisson"], nb_shapes["constant_poisson"], train_end, end)
        for name, means in forecasts.items():
            score = negative_binomial_log_score(counts, means, nb_shapes[name], train_end, end)
            row = {"width_s": width_s, "model": name,
                   "shape_mark0": float(nb_shapes[name][0]),
                   "shape_mark1": float(nb_shapes[name][1]),
                   "test_log_score": score,
                   "gain_vs_nb_constant_poisson": score-nb_base,
                   "gain_per_1000_bins": 1000*(score-nb_base)/(end-train_end)}
            nb_rows.append(row)
            data["models"][name]["negative_binomial_overlay"] = row
        if width_s == .5:
            beta = data["selected_beta"]["constant"]
            for cap in (.8, .95, .99):
                val_model, val_starts = fit_count_model(
                    counts, width_s, 0, fit_end, beta=beta, maxiter=maxiter, cap=cap)
                val_means = forecast_means(val_model, counts, width_s)
                val_score = count_log_score(counts, val_means, fit_end, train_end)
                full_model, full_starts = fit_count_model(
                    counts, width_s, 0, train_end, beta=beta, maxiter=maxiter, cap=cap)
                test_means = forecast_means(full_model, counts, width_s)
                test_score = count_log_score(counts, test_means, train_end, end)
                cap_rows.append({"width_s": width_s, "beta_per_second": beta, "cap": cap,
                                 "validation_log_score": val_score,
                                 "test_log_score": test_score,
                                 "test_gain_vs_constant_poisson": test_score-base_score,
                                 "fitted_max_column_sum": serialize(full_model)["max_column_sum"],
                                 "all_final_starts_converged": all(x["converged"] for x in full_starts),
                                 "all_validation_starts_converged": all(x["converged"] for x in val_starts)})
            data["validation_selected_cap"] = max(cap_rows, key=lambda x: x["validation_log_score"])["cap"]
        data["max_heldout_gain_model"] = max(
            (name for name in forecasts if name != "constant_poisson"),
            key=lambda name: data["models"][name]["heldout"]["test_log_score"])
        result["widths"].append(data)

    (outdir/"aapl_2019_binned_count_results.json").write_text(
        json.dumps(result, indent=2, allow_nan=False)+"\n")
    for name, rows in (("aapl_2019_beta_validation.csv", trial_rows),
                       ("aapl_2019_count_comparison.csv", comparison_rows),
                       ("aapl_2019_cap_sensitivity.csv", cap_rows),
                       ("aapl_2019_nb_robustness.csv", nb_rows)):
        with (outdir/name).open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", default="data/processed/AAPL_2019/AAPL_2019-12-30_displayed_signed.csv")
    parser.add_argument("--outdir", default="results/publication_study")
    parser.add_argument("--maxiter", type=int, default=150)
    args = parser.parse_args()
    run(Path(args.csv), Path(args.outdir), maxiter=args.maxiter)
