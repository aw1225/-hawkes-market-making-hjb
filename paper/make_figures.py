"""Regenerate the four paper figures using the canonical D:\\Projects\\P2 tree.

Usage from project root:
    .\\.venv\\Scripts\\python.exe paper\\make_figures.py

No new scientific simulation or market-data extraction. Stage 02 forecast-score
figure uses the transcribed frozen source tables located in paper/tables/;
all other figures use the v0.17 recorded CSV/JSON. Do not use these
transcriptions to substitute for the canonical analysis outputs.
"""
from __future__ import annotations
import csv
import json
import os
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

PAPER=Path(__file__).resolve().parent
ROOT=Path(os.environ.get("P2_REPO_ROOT", str(PAPER.parent)))
FIG=PAPER/'figures'
FIG.mkdir(exist_ok=True)

def read_rows(path):
    with Path(path).open(newline='', encoding='utf-8') as f:
        return list(csv.DictReader(f))

# Scores on observed bins - published frozen tables from Stage 02 audit.
a=read_rows(PAPER/'tables/stage02_poisson_score_gain_per_1000.csv')
b=read_rows(PAPER/'tables/stage02_nb_score_gain_per_1000.csv')
fig, axes = plt.subplots(1, 2, figsize=(11,4.4))
for ax, rows, title in zip(axes,[a,b],['Conditional Poisson','Negative-binomial overlay']):
    labels=[r['model'] for r in rows]
    x=np.arange(len(labels));w=.34
    ax.bar(x-w/2,[float(r['500ms']) for r in rows],w,label='500 ms')
    ax.bar(x+w/2,[float(r['1s']) for r in rows],w,label='1 s')
    ax.set_xticks(x);ax.set_xticklabels(labels,rotation=35,ha='right',fontsize=8)
    ax.set_ylabel('Gain versus constant model\n(nats per 1,000 held-out bins)')
    ax.set_title(title);ax.grid(axis='y',alpha=.2);ax.legend(fontsize=9)
fig.suptitle('AAPL 2019-12-30: within-day held-out count scores', fontsize=12)
fig.tight_layout();fig.savefig(FIG/'count_score_gains.pdf',bbox_inches='tight');plt.close(fig)

r=read_rows(ROOT/'results/phase10d/coupled_residual_comparison.csv')
z=[x for x in r if x['case'] in ('wide_coarse','phase10c_reference')]
fig,ax=plt.subplots(figsize=(7.4,3.4));x=np.arange(len(z));w=.33
ax.bar(x-w/2,[float(t['original_weighted_width']) for t in z],w,label='Uncoupled interval')
ax.bar(x+w/2,[float(t['coupled_weighted_width']) for t in z],w,label='Coupled Bernstein')
ax.set_yscale('log');ax.set_xticks(x);ax.set_xticklabels(['5x5, 30 steps','7x7, 50 steps'])
ax.set_ylabel('History-weighted residual width (log scale)')
ax.set_title('Identical numerical HJB interpolants, different enclosures')
ax.legend();ax.grid(axis='y',alpha=.2)
fig.tight_layout();fig.savefig(FIG/'coupled_residual_benchmark.pdf',bbox_inches='tight');plt.close(fig)

z=[r for r in read_rows(ROOT/'results/phase10/finite_grid_policy_regret.csv') if r['policy'].startswith('grid_')]
fig,ax=plt.subplots(figsize=(6.6,3.5))
x=[int(t['source_n']) for t in z];y=[float(t['initial_regret']) for t in z]
ax.semilogy(x,y,'o-');ax.set_xticks(x)
ax.set_xlabel('Coarse grid nodes per intensity axis')
ax.set_ylabel('Initial-state finite-grid regret')
ax.set_title('Decision loss versus intensity-grid refinement');ax.grid(alpha=.2)
fig.tight_layout();fig.savefig(FIG/'finite_policy_regret.pdf',bbox_inches='tight');plt.close(fig)

z=json.loads((ROOT/'results/phase10e/phase10e_stress.json').read_text())
fig,ax=plt.subplots(figsize=(7.4,3.2))
labels=['Baseline','Higher excitation','Longer horizon','Larger inventory','Adverse jumps']
ax.bar(np.arange(len(z)),[float(t['finite_near_cap_regret']) for t in z])
ax.set_xticks(np.arange(len(z)));ax.set_xticklabels(labels,rotation=23,ha='right')
ax.set_ylabel('Finite-grid regret at near-cap state');ax.grid(axis='y',alpha=.2)
fig.tight_layout();fig.savefig(FIG/'stress_near_cap.pdf',bbox_inches='tight');plt.close(fig)
print('Four paper figure PDFs regenerated under', FIG)
