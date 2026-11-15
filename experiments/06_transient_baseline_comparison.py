"""Phase 6: correct transient-rate confounding with time-varying Poisson HJB.

We use the already frozen Hawkes model and two disjoint exogenous cohorts.
This comparator is a post-audit exploratory addition: report both cohorts,
the pooled descriptive interval, and no retrospective pre-registration claim.
"""
from __future__ import annotations
import json,os
from pathlib import Path
import numpy as np
from scipy.stats import norm
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
from hawkes_mm.process import HawkesParameters
from hawkes_mm.simulation import simulate_ogata
from hawkes_mm.hawkes_hjb import HawkesHJB,HJBConfig
from hawkes_mm.adverse_selection import hawkes_adverse_policy,poisson_adverse_policy
from hawkes_mm.transient_poisson import make_transient_poisson_policy,expected_hawkes_intensity
from hawkes_mm.conditional_evaluation import conditional_policy_evaluation
ROOT=Path(__file__).resolve().parents[1]
P=HawkesParameters([1.05,.90],[[.48,.13],[.10,.42]],1.30)
T=1.4;Q=2;K=(2.1,2.2);ELL=.09;RISK=.038;J=(-.34,.30)
N=3500;COHORTS=(62003,72003)
assert COHORTS[0]+N<=COHORTS[1]

def stats(x):
    x=np.asarray(x,float)
    n=len(x);m=float(np.mean(x));se=float(np.std(x,ddof=1)/np.sqrt(n))
    return {'n':n,'mean':m,'se':se,'ci95':[m-1.96*se,m+1.96*se],
            'nominal_two_sided_p':2*float(norm.sf(abs(m/se))) if se else None}


def run():
    c=HJBConfig(P,T,Q,K,ELL,RISK,25,25,(8.5,8.5),170,'lower',J)
    h=HawkesHJB(c)
    policies=[hawkes_adverse_policy('hawkes',h),
              poisson_adverse_policy('poisson_stationary',h,P.stationary_mean,J),
              make_transient_poisson_policy('poisson_transient',h)]
    data={'status':'exploratory after discovery of transient-baseline mismatch',
          'cohorts':[],'rates':{'initial':P.mu.tolist(),
                              'midpoint':expected_hawkes_intensity(P,T/2).tolist(),
                              'terminal':expected_hawkes_intensity(P,T).tolist(),
                              'stationary':P.stationary_mean.tolist()},
          'model':'frozen Phase 5 strong-compensated-jump model',
          'comparisons':['Hawkes - stationary Poisson','Hawkes - transient-mean Poisson'],
          'conditional_method':'integrates Bernoulli fills and independent Brownian randomness exactly'}
    raw_comparison={'stationary':[],'transient':[]}
    for seed in COHORTS:
        paths=[simulate_ogata(P,T,seed=seed+i) for i in range(N)]
        vals=conditional_policy_evaluation(P,policies,paths,T=T,Q=Q,k=K,ell=ELL,
                                           risk=RISK,true_jumps=J)
        dstat=vals['hawkes']['reward']-vals['poisson_stationary']['reward']
        dtrans=vals['hawkes']['reward']-vals['poisson_transient']['reward']
        raw_comparison['stationary'].append(dstat)
        raw_comparison['transient'].append(dtrans)
        data['cohorts'].append({'seed_first':seed,'n':N,
                               'hawkes_minus_stationary':stats(dstat),
                               'hawkes_minus_transient':stats(dtrans),
                               'hawkes_reward':stats(vals['hawkes']['reward']),
                               'stationary_reward':stats(vals['poisson_stationary']['reward']),
                               'transient_reward':stats(vals['poisson_transient']['reward'])})
        print('cohort',seed,'H-S',stats(dstat),'H-trans',stats(dtrans),flush=True)
    data['pooled']={key:stats(np.concatenate(value)) for key,value in raw_comparison.items()}
    print('pooled:',data['pooled'],flush=True)
    # Explicitly exploratory Holm adjustment over the TWO POISSON BASELINE contrasts.
    pv=np.array([data['pooled'][key]['nominal_two_sided_p'] for key in ('stationary','transient')]);order=np.argsort(pv)
    adj=np.empty(2);last=0.
    for k,i in enumerate(order):
        last=max(last,min(1.,pv[i]*(2-k)));adj[i]=last
    data['pooled']['stationary']['holm_two_exploratory']=float(adj[0])
    data['pooled']['transient']['holm_two_exploratory']=float(adj[1])
    out=ROOT/'results/phase6_transient_comparator.json'
    out.write_text(json.dumps(data,indent=2)+'\n')
    return data

if __name__=='__main__':run()
