"""Phase 10C: continuous residual envelopes + analytic exit loss.

Usage: OPENBLAS_NUM_THREADS=1 python experiments/10c_continuous_residual_enclosure.py
All source parameters are synthetic and fixed. No empirical calibration claim.
"""
from __future__ import annotations
import csv
from pathlib import Path
import time
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
from hawkes_mm.process import HawkesParameters
from hawkes_mm.hawkes_hjb import HJBConfig,HawkesHJB
from hawkes_mm.hawkes_tail_certificate import certify_continuous_exit
from hawkes_mm.phase10c_residual import (certify_stopped_hawkes,certify_poisson_ode,
                                          combine_with_exit_bound)
from hawkes_mm.benchmarks import poisson_inventory_rhs,poisson_hjb_reference,optimal_gain

ROOT=Path(__file__).resolve().parents[1]
DEST=ROOT/'results'/'phase10c';DEST.mkdir(parents=True,exist_ok=True)


def write_csv(name,rows):
    with (DEST/name).open('w',newline='',encoding='utf8') as f:
        wr=csv.DictWriter(f,fieldnames=list(rows[0]));wr.writeheader();wr.writerows(rows)


def poisson_study():
    params=dict(Q=2,T=1.4,mu=(1.05,.90),k=(2.1,2.2),ell=.09,risk=.038)
    Q=params['Q'];qs=np.arange(-Q,Q+1)
    exact=float(poisson_hjb_reference(Q,params['T'],params['mu'],params['k'],params['ell'],params['risk'])[1][Q])
    rows=[]
    for N in (40,80,160,320):
        dt=params['T']/N
        values=[-params['ell']*qs.astype(float)**2]
        for _ in range(N):
            values.append(values[-1]+dt*poisson_inventory_rhs(values[-1],params['mu'],params['k'],params['risk']))
        c=certify_poisson_ode(**params,history=np.asarray(values),quadrature_subdiv=10)
        rows.append(dict(steps=N,reference=exact,approx=c.initial_approximation,
                         lower=c.continuous_stopped_lower,upper=c.continuous_stopped_upper,
                         enclosure_width=c.continuous_stopped_upper-c.continuous_stopped_lower,
                         numerical_absolute_error=abs(c.initial_approximation-exact),
                         covered=bool(c.continuous_stopped_lower<=exact<=c.continuous_stopped_upper)))
    write_csv('poisson_continuous_enclosures.csv',rows)
    fig,ax=plt.subplots(figsize=(7,4.3))
    ax.loglog([x['steps'] for x in rows],[x['enclosure_width'] for x in rows],marker='o',label='Full residual enclosure width')
    ax.loglog([x['steps'] for x in rows],[x['numerical_absolute_error'] for x in rows],marker='s',label='Actual absolute error (independent ODE)')
    ax.set_xlabel('Number of time steps');ax.set_ylabel('Absolute error / enclosure width')
    ax.set_title('Continuous Poisson HJB: posterior bounds vs actual error')
    ax.grid(alpha=.25);ax.legend();fig.tight_layout();fig.savefig(DEST/'poisson_continuous_bounds.png',dpi=180);plt.close(fig)
    return rows


def hawkes_study():
    p=HawkesParameters(np.array([1.05,.9]),np.array([[.48,.13],[.10,.42]]),1.3)
    cases=[(4.5,7,50,1),(6.5,7,50,1),(8.5,7,50,1),(8.5,7,50,2)]
    rows=[]
    for cap,n,steps,sub in cases:
        cfg=HJBConfig(process=p,T=1.4,Q=2,k=(2.1,2.2),ell=.09,risk=.038,
                      nx=n,ny=n,caps=(cap,cap),steps=steps,
                      boundary='lower',price_jumps=(-.34,+.30))
        hjb=HawkesHJB(cfg);_,hist=hjb.solve(record=True)
        start=time.monotonic()
        stopped=certify_stopped_hawkes(hjb,hist,subdiv=sub,exogenous_weighting=True)
        runtime=time.monotonic()-start
        exitbound=certify_continuous_exit(cfg)
        combined=combine_with_exit_bound(stopped,exitbound)
        row=dict(cap=cap,nodes_per_axis=n,steps=steps,spatial_subdiv=sub,
                 initial_hjb=stopped.initial_approximation,
                 continuous_stopped_lower=stopped.continuous_stopped_lower,
                 continuous_stopped_upper=stopped.continuous_stopped_upper,
                 stopped_enclosure_width=stopped.continuous_stopped_upper-stopped.continuous_stopped_lower,
                 exogenous_weighted_stopped_lower=stopped.initial_approximation-stopped.exogenous_lower_padding,
                 exogenous_weighted_stopped_upper=stopped.initial_approximation+stopped.exogenous_upper_padding,
                 exogenous_weighted_width=stopped.exogenous_lower_padding+stopped.exogenous_upper_padding,
                 phase10b_exit_probability_upper=exitbound.exit_probability_upper,
                 phase10b_exit_value_upper=exitbound.truncation_regret_upper,
                 continuous_unbounded_lower=combined.unbounded_lower,
                 continuous_unbounded_upper=combined.unbounded_upper,
                 unbounded_enclosure_width=combined.unbounded_upper-combined.unbounded_lower,
                 exogenous_weighted_unbounded_lower=stopped.initial_approximation-stopped.exogenous_lower_padding,
                 exogenous_weighted_unbounded_upper=stopped.initial_approximation+stopped.exogenous_upper_padding+exitbound.truncation_regret_upper,
                 exogenous_weighted_unbounded_width=stopped.exogenous_lower_padding+stopped.exogenous_upper_padding+exitbound.truncation_regret_upper,
                 max_interval_residual=stopped.max_residual_enclosure,
                 audit_runtime_seconds=runtime)
        rows.append(row)
        print('Hawkes case',cap,n,steps,sub,'elapsed',round(runtime,1),
              'stop interval',round(stopped.continuous_stopped_lower,5),
              round(stopped.continuous_stopped_upper,5),
              'exit addition',round(exitbound.truncation_regret_upper,5),flush=True)
    write_csv('hawkes_continuous_enclosures.csv',rows)
    fig,ax=plt.subplots(figsize=(7.4,4.5))
    labels=[f"{r['cap']:g} | {r['nodes_per_axis']}² / {r['steps']} | {r['spatial_subdiv']}×" for r in rows]
    x=np.arange(len(rows))
    ax.bar(x,[r['exogenous_weighted_width'] for r in rows],label='History-weighted residual width')
    ax.bar(x,[r['phase10b_exit_value_upper'] for r in rows],bottom=[r['exogenous_weighted_width'] for r in rows],label='Extra unbounded-process exit allowance')
    ax.set_xticks(x,labels,rotation=23,ha='right');ax.set_ylabel('Width in synthetic expected-reward units')
    ax.set_title('Phase 10C: rigorous-style global residual + exit envelopes')
    ax.legend(fontsize=8);fig.tight_layout();fig.savefig(DEST/'hawkes_residual_exit_decomposition.png',dpi=180);plt.close(fig)
    fig,ax=plt.subplots(figsize=(7,4.3))
    ax.plot(x,[r['stopped_enclosure_width'] for r in rows],marker='o',label='Global sup-residual width')
    ax.plot(x,[r['exogenous_weighted_width'] for r in rows],marker='s',label='History-count-weighted residual width')
    ax.set_xticks(x,labels,rotation=23,ha='right');ax.set_ylabel('Residual enclosure width')
    ax.set_title('Phase 10C: exploiting exogenous Hawkes history')
    ax.grid(alpha=.2);ax.legend(fontsize=8);fig.tight_layout();fig.savefig(DEST/'exogenous_weighting_improvement.png',dpi=180);plt.close(fig)
    return rows


if __name__=='__main__':
    print('Poisson study',poisson_study(),flush=True)
    hawkes_study()
