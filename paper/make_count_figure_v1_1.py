"""Regenerate v1.1 Figure 4 from the canonical count-score CSVs.

Run from D:/Projects/P2 using the existing .venv/Scripts/python.exe.
Only new v1.1 figure files and an audit manifest are written. The v1 figure,
its generating script, and the canonical scientific CSVs are preserved.
"""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "results" / "publication_study"
PDF = ROOT / "paper" / "figures" / "count_score_gains_v1_1.pdf"
PNG = SOURCE / "count_score_gains_v1_1.png"
MANIFEST = ROOT / "research_automation" / "output" / "04_FIGURE4_MANIFEST.json"
MODELS = (
    ("constant_poisson", "Constant"),
    ("seasonal_poisson", "Quadratic clock"),
    ("constant_memory", "Memory"),
    ("seasonal_memory", "Clock + memory"),
    ("adaptive_300s", "Adaptive (300 s)"),
)
WIDTHS = ((0.5, "500 ms", "#2476a8"), (1.0, "1 s", "#d47a19"))


def load(path: Path) -> tuple[dict, str]:
    raw = path.read_bytes()
    with path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    return {(float(row["width_s"]), row["model"]): row for row in rows}, hashlib.sha256(raw).hexdigest()


def main() -> None:
    specs = (
        ("aapl_2019_count_comparison.csv", "Conditional Poisson", "gain_vs_constant_poisson"),
        ("aapl_2019_nb_robustness.csv", "Negative-binomial overlay", "gain_vs_nb_constant_poisson"),
    )
    manifest = {
        "figure": "Figure 4, v1.1",
        "observation": "fixed-width observed signed timestamp counts",
        "normalization": "1000 * (test model score - same-width same-family constant score) / test bins",
        "models": [name for name, _ in MODELS],
        "old_figure_preserved": "paper/figures/count_score_gains.pdf",
        "panels": [],
    }
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 4.7), sharey=True)
    y = np.arange(len(MODELS), dtype=float)
    offset = 0.17
    bar_height = 0.30
    for ax, (filename, title, difference_key) in zip(axes, specs):
        rows, digest = load(SOURCE / filename)
        panel = {"title": title, "source": f"results/publication_study/{filename}",
                 "source_sha256": digest, "plotted_values": []}
        for width, label, color in WIDTHS:
            values = []
            bins = int(round(9000 / width))
            baseline_score = float(rows[(width, "constant_poisson")]["test_log_score"])
            for name, _ in MODELS:
                row = rows[(width, name)]
                value = float(row["gain_per_1000_bins"])
                # Verify both stored difference and direct score subtraction,
                # rather than trusting copied or rounded plotting tables.
                direct = 1000 * (float(row["test_log_score"]) - baseline_score) / bins
                stored_difference = 1000 * float(row[difference_key]) / bins
                if not np.isclose(value, direct, atol=1e-10, rtol=0):
                    raise ArithmeticError(f"score normalization disagreement: {filename} {width} {name}")
                if not np.isclose(value, stored_difference, atol=1e-10, rtol=0):
                    raise ArithmeticError(f"stored difference disagreement: {filename} {width} {name}")
                values.append(value)
                panel["plotted_values"].append({
                    "width_s": width, "model": name,
                    "test_bins": bins, "gain_per_1000_bins": value,
                })
            ax.barh(y + (-offset if width == .5 else offset), values,
                    height=bar_height, color=color, label=label)
        ax.set_title(title, fontsize=12.5, pad=11)
        ax.set_yticks(y)
        ax.set_yticklabels([label for _, label in MODELS], fontsize=12)
        ax.tick_params(axis="x", labelsize=10.5)
        ax.tick_params(axis="y", length=0)
        ax.grid(axis="x", color="#d0d5da", linewidth=.6, alpha=.7)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_xlabel("Gain per 1,000 held-out bins", fontsize=11.5, labelpad=8)
        ax.set_xlim(left=0)
        manifest["panels"].append(panel)
    axes[0].invert_yaxis()
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, ncol=2, loc="upper center", bbox_to_anchor=(.59, .91),
               frameon=False, fontsize=11.5)
    fig.suptitle("AAPL 2019-12-30: afternoon observed-count scores", fontsize=13, y=.99)
    fig.subplots_adjust(left=.20, right=.985, bottom=.16, top=.76, wspace=.27)
    PDF.parent.mkdir(exist_ok=True)
    fig.savefig(PDF, bbox_inches="tight", metadata={"Title": "Project 2 v1.1 Figure 4"})
    fig.savefig(PNG, dpi=180, bbox_inches="tight")
    plt.close(fig)
    manifest["outputs"] = {
        str(path.relative_to(ROOT)).replace("\\", "/"): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in (PDF, PNG)
    }
    MANIFEST.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(PDF)
    print(PNG)
    print(MANIFEST)


if __name__ == "__main__":
    main()
