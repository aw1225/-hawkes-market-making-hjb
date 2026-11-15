"""Reproduce Phase 3 audit figures from verified CSV and JSON results."""
from pathlib import Path
import sys,csv,json
ROOT=Path(__file__).resolve().parents[1]
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
OUT=ROOT/'results'
audit=json.loads((OUT/'phase3_numerical_audit.json').read_text())
with (OUT/'phase3_domain_sensitivity.csv').open() as f:domain=list(csv.DictReader(f))
fig,axes=plt.subplots(1,2,figsize=(11,4.4))
for reg in ['mild','self_exciting','cross_exciting']:
 x=[z for z in domain if z['regime']==reg and z['boundary']=='lower']
 axes[0].plot([float(z['cap']) for z in x],[float(z['value']) for z in x],'o-',label=reg.replace('_',' '))
 for z in x:pass
axes[0].set(xlabel='Maximum intensity per axis',ylabel='HJB value at initial state',title='Domain truncation sensitivity')
axes[0].legend(fontsize=8);axes[0].grid(alpha=.2)
rows=audit['time_refinement'];axes[1].plot([z['dt'] for z in rows],[z['value'] for z in rows],'o-')
axes[1].set(xlabel='Time step',ylabel='HJB value at initial state',title='Strong self-excitation: time refinement');axes[1].grid(alpha=.2)
fig.tight_layout();fig.savefig(OUT/'phase3_numerical_sensitivity.png',dpi=170);plt.close(fig)
print('Wrote phase3_numerical_sensitivity.png')
