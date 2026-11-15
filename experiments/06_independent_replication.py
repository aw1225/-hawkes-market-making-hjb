"""Prespecified independent cohort to assess the Phase-6 Hawkes-Poisson contrast.

Runs the same two frozen policies with a disjoint family of random seeds;
no refitting, retuning, or model changes are performed after seeing cohort 1.
"""
from __future__ import annotations
import json, os
from pathlib import Path
import numpy as np
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
from hawkes_mm.process import HawkesParameters
from hawkes_mm.simulation import simulate_ogata
from hawkes_mm.hawkes_hjb import HJBConfig,HawkesHJB
from hawkes_mm.adverse_selection import hawkes_adverse_policy, poisson_adverse_policy
from hawkes_mm.conditional_evaluation import conditional_policy_evaluation
ROOT=Path(__file__).resolve().parents[1]
P=HawkesParameters([1.05,.90],[[.48,.13],[.10,.42]],1.30)
T=1.4;Q=2;K=(2.1,2.2);ELL=.09;RISK=.038;J=(-.34,.30)
N=3500;SEED=72003

def run():
    c=HJBConfig(P,T,Q,K,ELL,RISK,25,25,(8.5,8.5),170,'lower',J)
    h=HawkesHJB(c)
    pols=[hawkes_adverse_policy('hawkes_baseline',h),
          poisson_adverse_policy('poisson_stationary',h,P.stationary_mean,J)]
    paths=[simulate_ogata(P,T,seed=SEED+i) for i in range(N)]
    raw=conditional_policy_evaluation(P,pols,paths,T=T,Q=Q,k=K,
                                       ell=ELL,risk=RISK,true_jumps=J)
    d=raw['hawkes_baseline']['reward']-raw['poisson_stationary']['reward']
    rng=np.random.default_rng(72109)
    B=3000
    means=np.array([d[rng.integers(0,N,N)].mean() for _ in range(B)])
    result={'cohort':'independent validation','n':N,'seed_first':SEED,
            'same_frozen_policies_as_phase6_main':True,
            'mean_diff':float(np.mean(d)),'se_diff':float(np.std(d,ddof=1)/np.sqrt(N)),
            'ci95_normal':[float(d.mean()-1.96*d.std(ddof=1)/np.sqrt(N)),
                           float(d.mean()+1.96*d.std(ddof=1)/np.sqrt(N))],
            'bootstrap_resamples':B,'bootstrap_seed':72109,
            'ci95_bootstrap_percentile':np.quantile(means,[.025,.975]).tolist(),
            'positive_fraction_of_paths':float(np.mean(d>0)),
            'nonzero_fraction_of_paths':float(np.mean(d!=0))}
    (ROOT/'results/phase6_independent_replication.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))
    return result

if __name__=='__main__':run()
