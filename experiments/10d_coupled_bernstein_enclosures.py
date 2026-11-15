"""Phase 10D deterministic comparison of continuous residual enclosures.

No Nasdaq or proprietary files required. Shows dependency reduction, runtime,
nonlinear gain rounding checks, and limits of scalar versus multitype count
weighting. This is an analytical, not an outward-machine-certified study.
"""
from __future__ import annotations
import csv
import json
import sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from hawkes_mm.process import HawkesParameters
from hawkes_mm.hawkes_hjb import HJBConfig,HawkesHJB
from hawkes_mm.phase10c_residual import certify_stopped_hawkes
from hawkes_mm.phase10d_bernstein import certify_stopped_bernstein
from hawkes_mm.hawkes_tail_certificate import certify_continuous_exit
from hawkes_mm.benchmarks import risk_neutral_reference

ROOT=Path(__file__).resolve().parents[1]
DEST=ROOT/'results'/'phase10d';DEST.mkdir(parents=True,exist_ok=True)
P=HawkesParameters(np.array([1.05,.90]),np.array([[.48,.13],[.10,.42]]),1.30)


def study(selected=None):
    cases=[
        ('wide_coarse',8.5,5,30,1,'total'),
        ('wide_coarse_sub2',8.5,5,30,2,'total'),
        ('wide_coarse_typed',8.5,5,30,1,'multitype'),
        ('moderate_cap',6.5,5,30,1,'total'),
        ('phase10c_reference',8.5,7,50,1,'total'),
    ]
    if selected is not None:
        cases=[case for case in cases if case[0] in set(selected)]
        if not cases:raise ValueError('unknown selected case')
    rows=[]
    for name,cap,n,steps,subdiv,mode in cases:
        cfg=HJBConfig(process=P,T=1.4,Q=2,k=(2.1,2.2),ell=.09,risk=.038,
            nx=n,ny=n,caps=(cap,cap),steps=steps,boundary='lower',
            price_jumps=(-.34,.30))
        h=HawkesHJB(cfg);_,hist=h.solve(record=True)
        # The original Phase 10C implementation is held fixed for all cases.
        old=certify_stopped_hawkes(h,hist,subdiv=1,exogenous_weighting=True)
        o=certify_stopped_bernstein(h,hist,subdiv=subdiv,weight_mode=mode)
        new=o.result
        ex=certify_continuous_exit(cfg)
        analytic_upper=risk_neutral_reference(cfg.process,cfg.T,k=cfg.k,initial=cfg.process.mu)
        oldwidth=old.exogenous_lower_padding+old.exogenous_upper_padding
        newwidth=new.exogenous_lower_padding+new.exogenous_upper_padding
        low=new.initial_approximation-new.exogenous_lower_padding
        high=new.initial_approximation+new.exogenous_upper_padding+ex.truncation_regret_upper
        row=dict(case=name,cap=cap,nodes=n,steps=steps,subdiv=subdiv,occupation=mode,
            candidate_value=new.initial_approximation,
            original_global_width=old.lower_padding+old.upper_padding,
            original_weighted_width=oldwidth,
            coupled_global_width=new.lower_padding+new.upper_padding,
            coupled_weighted_width=newwidth,
            residual_width_reduction=oldwidth/newwidth if newwidth>0 else np.inf,
            coupled_residual_minus=new.exogenous_upper_padding,
            coupled_residual_plus=new.exogenous_lower_padding,
            continuous_exit_loss=ex.truncation_regret_upper,
            unbounded_lower=low,unbounded_upper=high,
            unbounded_width=newwidth+ex.truncation_regret_upper,
            feasible_zero_inventory_lower=0.,
            analytic_riskfree_upper=analytic_upper,
            intersected_lower=max(0.,low),
            intersected_upper=min(analytic_upper,high),
            continuous_stopped_greedy_regret_allowance=newwidth,
            continuous_unbounded_greedy_regret_allowance=newwidth+ex.truncation_regret_upper,
            new_prisms=o.examined_prisms,
            new_runtime_sec=round(o.elapsed_seconds,5),
            numeric_status='real-arithmetic theorem; IEEE evaluated endpoints, not outward-certified')
        if low>high or row['intersected_lower']>row['intersected_upper']+1e-8:
            raise ArithmeticError('inconsistent numerical intervals')
        rows.append(row)
        with (DEST/(name+'.json')).open('w',encoding='utf8') as f:
            json.dump(row,f,indent=2,allow_nan=False)
        print(f"{name:22s} old weighted={oldwidth:.6f} new weighted={newwidth:.6f} "
              f"combined={row['unbounded_width']:.6f} time={o.elapsed_seconds:.1f}s",flush=True)
    if selected is not None:
        return rows
    with (DEST/'coupled_residual_comparison.csv').open('w',newline='',encoding='utf8') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    use=[x for x in rows if x['occupation']=='total']
    labels=[x['case'].replace('_','\n') for x in use]
    pos=np.arange(len(use));width=.25
    fig,ax=plt.subplots(figsize=(9,5.0))
    ax.bar(pos-width,[x['original_weighted_width'] for x in use],width,label='Phase 10C: independent interval terms')
    ax.bar(pos,[x['coupled_weighted_width'] for x in use],width,label='Phase 10D: coupled Bernstein terms')
    ax.bar(pos+width,[x['continuous_exit_loss'] for x in use],width,label='Continuous exit allowance (unchanged)')
    ax.set_yscale('log');ax.set_xticks(pos,labels);ax.set_ylabel('Expected-reward error allowance (log scale)')
    ax.set_title('Phase 10D | Isolating residual dependency overestimation')
    ax.legend(fontsize=9);ax.grid(axis='y',alpha=.2);fig.tight_layout()
    fig.savefig(DEST/'residual_bound_improvement.png',dpi=180);plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,4.7))
    for x in use:
        ax.scatter(x['new_runtime_sec'],x['coupled_weighted_width'],s=55)
        ax.annotate(x['case'],(x['new_runtime_sec'],x['coupled_weighted_width']),
                    xytext=(4,5),textcoords='offset points',fontsize=8)
    ax.set_xlabel('Residual audit walltime (s, platform-dependent)')
    ax.set_ylabel('History-weighted residual width')
    ax.set_title('Precision versus verification cost')
    ax.grid(alpha=.25);fig.tight_layout()
    fig.savefig(DEST/'cost_vs_enclosure.png',dpi=180);plt.close(fig)
    return rows

def collate():
    names=['wide_coarse','wide_coarse_sub2','wide_coarse_typed','moderate_cap','phase10c_reference']
    rows=[json.loads((DEST/(name+'.json')).read_text(encoding='utf8')) for name in names]
    with (DEST/'coupled_residual_comparison.csv').open('w',newline='',encoding='utf8') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    use=[x for x in rows if x['occupation']=='total']
    labels=[x['case'].replace('_','\n') for x in use]
    pos=np.arange(len(use));width=.25
    fig,ax=plt.subplots(figsize=(9,5.0))
    ax.bar(pos-width,[x['original_weighted_width'] for x in use],width,label='Phase 10C: independent interval terms')
    ax.bar(pos,[x['coupled_weighted_width'] for x in use],width,label='Phase 10D: coupled Bernstein terms')
    ax.bar(pos+width,[x['continuous_exit_loss'] for x in use],width,label='Continuous exit allowance (unchanged)')
    ax.set_yscale('log');ax.set_xticks(pos,labels);ax.set_ylabel('Expected-reward error allowance (log scale)')
    ax.set_title('Phase 10D | Isolating residual dependency overestimation')
    ax.legend(fontsize=9);ax.grid(axis='y',alpha=.2);fig.tight_layout()
    fig.savefig(DEST/'residual_bound_improvement.png',dpi=180);plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,4.7))
    for x in use:
        ax.scatter(x['new_runtime_sec'],x['coupled_weighted_width'],s=55)
        ax.annotate(x['case'],(x['new_runtime_sec'],x['coupled_weighted_width']),
                    xytext=(4,5),textcoords='offset points',fontsize=8)
    ax.set_xlabel('Residual audit walltime (s, platform-dependent)')
    ax.set_ylabel('History-weighted residual width')
    ax.set_title('Precision versus verification cost')
    ax.grid(alpha=.25);fig.tight_layout()
    fig.savefig(DEST/'cost_vs_enclosure.png',dpi=180);plt.close(fig)
    return rows

if __name__=='__main__':
    if len(sys.argv)>1 and sys.argv[1]=='--collate':
        collate()
    elif len(sys.argv)>2 and sys.argv[1]=='--case':
        study([sys.argv[2]])
    else:
        study()
