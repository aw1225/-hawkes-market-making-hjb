"""Regenerate Phase 6 diagnostic charts from numeric JSON."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1]
with (ROOT/'results/phase6_conditional_reliability.json').open() as f:
    data=json.load(f)
rows=data['paired_contrasts']
fig,ax=plt.subplots(figsize=(8.2,4.5))
for i,r in enumerate(rows):
    ax.errorbar(i-.1,r['conditional_mean'],yerr=1.96*r['conditional_se'],fmt='o',capsize=4,
                label='Conditional fill-integrated' if i==0 else None)
    ax.errorbar(i+.1,r['crude_mean'],yerr=1.96*r['crude_se'],fmt='s',capsize=4,
                label='One fill-uniform draw' if i==0 else None)
ax.axhline(0,color='black',linewidth=.8)
ax.set_xticks(range(len(rows)),['Hawkes - Poisson','Fine - baseline Hawkes','Expanded cap - baseline'])
ax.set_ylabel('Paired synthetic reward difference')
ax.set_title('Phase 6: same exogenous paths, distinct fill estimators')
ax.legend(frameon=False)
fig.tight_layout();fig.savefig(ROOT/'results/phase6_conditional_vs_crude.png',dpi=170);plt.close(fig)

fig,ax=plt.subplots(figsize=(7.3,4.4))
for kind,xfield,xlab in [('space','nodes','nodes'),('time','steps','steps'),('domain','cap','cap')]:
    group=[r for r in data['numerical_refinement'] if r['type']==kind]
    xs=[r[xfield] for r in group];ys=[r['initial_value'] for r in group]
    ax.plot(xs,ys,marker='o',label=f'{kind} ({xlab}; not a common x-axis)') if False else None
# Use three separate charts because node count, step count, and domain cap
# are not comparable quantities on a shared x-axis.
plt.close(fig)
for kind,xfield,xlabel in [('space','nodes','Nodes per intensity axis'),('time','steps','Time steps'),('domain','cap','Intensity domain cap')]:
    group=[r for r in data['numerical_refinement'] if r['type']==kind]
    fig,ax=plt.subplots(figsize=(6.5,3.6))
    ax.plot([r[xfield] for r in group],[r['initial_value'] for r in group],marker='o')
    ax.set_xlabel(xlabel);ax.set_ylabel('Initial-state HJB value')
    ax.ticklabel_format(axis='y',useOffset=False,style='plain')
    ax.set_title('Phase 6: '+kind+' sensitivity')
    fig.tight_layout();fig.savefig(ROOT/f'results/phase6_{kind}_sensitivity.png',dpi=170);plt.close(fig)
