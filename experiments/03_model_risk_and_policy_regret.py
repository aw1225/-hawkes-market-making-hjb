"""Predeclared, synthetic Phase 3 model-risk study. Deterministic seeds; no market-data claims."""
from pathlib import Path
import sys,time,csv,json
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from hawkes_mm.process import HawkesParameters
from hawkes_mm.simulation import simulate_ogata
from hawkes_mm.hawkes_hjb import HJBConfig,HawkesHJB
from hawkes_mm.model_risk import (make_hawkes_policy,make_poisson_policy,make_fixed_policy,
                                  paired_policy_evaluation,paired_summary)

OUT=ROOT/'results';OUT.mkdir(exist_ok=True)
MU=np.array([.64,.51])
# Prespecified regimes: no tuned selection on simulated returns.
REGIMES={
 'poisson':(np.zeros((2,2)),1.35),
 'mild':(np.array([[.31,.09],[.07,.26]]),1.35),
 'self_exciting':(np.array([[.86,.03],[.04,.70]]),1.35),
 'cross_exciting':(np.array([[.10,.67],[.58,.12]]),1.35),
 'fast_decay':(np.array([[.86,.03],[.04,.70]]),2.80),
}
T=2.0; Q=2; K=(2.0,2.1); ELL=.24; RISK=.10
CAPS=(7.7,7.7); NODES=29; STEPS=120
PATHS_PER_REGIME=8000

def grid_for(p,nodes=NODES,steps=STEPS,caps=CAPS):
    return HawkesHJB(HJBConfig(process=p,T=T,Q=Q,k=K,ell=ELL,risk=RISK,
                   nx=nodes,ny=nodes,caps=caps,steps=steps,boundary='lower'))

def scenario(name,p,paths_n=PATHS_PER_REGIME,extra_refinement=False):
    g=grid_for(p); start=time.perf_counter()
    oracle=make_hawkes_policy('oracle',g)
    # Stationary-mean Poisson baseline deliberately has the TRUE long-run mean,
    # even though true paths initialise at mu, making it a strong memoryless baseline.
    steady=make_poisson_policy('poisson_stationary',g,p.stationary_mean)
    # Historical Phase-2 baseline for transparent comparison.
    mu_pois=make_poisson_policy('poisson_baseline',g,p.mu)
    attenuated=HawkesParameters(p.mu,.55*p.A,p.beta)
    half=make_hawkes_policy('A_underestimated_45pct',grid_for(attenuated))
    decay=HawkesParameters(p.mu,p.A,p.beta*1.5)
    fast=make_hawkes_policy('beta_overestimated_50pct',grid_for(decay))
    fixed=make_fixed_policy('fixed_1_over_k',(1/K[0],1/K[1]))
    policies=[oracle,steady,mu_pois,half,fast,fixed]
    if extra_refinement:
        policies.append(make_hawkes_policy('oracle_refined_41',grid_for(p,nodes=41,steps=240,caps=CAPS)))
    paths=[simulate_ogata(p,T,seed=710000+sum(map(ord,name))*10000+i) for i in range(paths_n)]
    raw=paired_policy_evaluation(p,policies,paths,T=T,Q=Q,k=K,ell=ELL,risk=RISK,
                                 seed=770000+sum(map(ord,name)))
    summary=paired_summary(raw,reference='oracle')
    elapsed=time.perf_counter()-start
    r={'name':name,'spectral_radius':p.spectral_radius,'stationary_mean':p.stationary_mean.tolist(),
       'A':p.A.tolist(),'beta':p.beta,'n':paths_n,
       'mean_event_count':float(np.mean([len(x.times) for x in paths])),
       'elapsed_s':elapsed,'oracle_hjb_value':float(g.value_at_initial(oracle.history[-1])),
       'oracle_mc_minus_hjb':summary['oracle']['mean_reward']-float(g.value_at_initial(oracle.history[-1])),
       'policy_results':summary}
    return r,raw

def run():
    all_results=[];raws={}
    t0=time.perf_counter()
    for name,(A,beta) in REGIMES.items():
        p=HawkesParameters(MU,A,beta)
        r,raw=scenario(name,p,extra_refinement=name in ('mild','cross_exciting'))
        all_results.append(r);raws[name]=raw
        print(name,'n=',r['n'],'events=',r['mean_event_count'],'mean=',r['policy_results']['oracle']['mean_reward'],
              'value=',r['oracle_hjb_value'],'elapsed=',r['elapsed_s'],flush=True)
    with (OUT/'phase3_model_risk_summary.json').open('w') as f:
        json.dump({'description':'Paired synthetic exogenous-Hawkes policy evaluation, all regimes prespecified',
                   'model':{'mu':MU.tolist(),'T':T,'Q':Q,'k':list(K),'ell':ELL,'risk':RISK,'caps':list(CAPS),
                            'nodes':NODES,'steps':STEPS,'horizon_initial_state':'lambda(0)=mu',
                            'paths_per_regime':PATHS_PER_REGIME},'regimes':all_results},f,indent=2,allow_nan=False)
    rows=[]
    for r in all_results:
        for name,v in r['policy_results'].items():
            rows.append({'regime':r['name'],'spectral_radius':r['spectral_radius'],'n':r['n'],
                         'policy':name,'mean_reward':v['mean_reward'],'se_reward':v['se_reward'],
                         'paired_diff_vs_oracle':v['paired_difference_vs_oracle'],
                         'paired_se':v['paired_se'],'ci_low':v['paired_95_ci'][0],
                         'ci_high':v['paired_95_ci'][1],
                         'mean_fills':v['mean_fills'],'mean_abs_terminal_inventory':v['mean_abs_terminal_inventory'],
                         'mean_overflow_events':v['mean_overflow_events'],
                         'mean_quoted_offset':v['mean_quoted_offset']})
    with (OUT/'phase3_policy_comparisons.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    fig,ax=plt.subplots(figsize=(9.5,5.3))
    rnames=[r['name'] for r in all_results];data=[]
    for r in all_results:
        p=r['policy_results']['poisson_stationary'];data.append((-p['paired_difference_vs_oracle'],1.96*p['paired_se']))
    x=np.arange(len(rnames))
    ax.errorbar(x,[d[0] for d in data],yerr=[d[1] for d in data],fmt='o',capsize=4,label='Oracle Hawkes - stationary Poisson')
    ax.axhline(0,color='gray',ls='--',lw=1)
    ax.set(xticks=x,xticklabels=[s.replace('_','\n') for s in rnames],ylabel='Paired expected-reward difference',title='Does Hawkes memory improve quoting? (95% descriptive intervals)')
    ax.grid(alpha=.18);fig.tight_layout();fig.savefig(OUT/'phase3_hawkes_vs_poisson.png',dpi=180);plt.close(fig)
    fig,ax=plt.subplots(figsize=(9.5,5.3))
    for name,marker in [('A_underestimated_45pct','o'),('beta_overestimated_50pct','s')]:
        y=[-r['policy_results'][name]['paired_difference_vs_oracle'] for r in all_results]
        err=[1.96*r['policy_results'][name]['paired_se'] for r in all_results]
        ax.errorbar(x,y,yerr=err,fmt=marker+'-',capsize=3,label=name.replace('_',' '))
    ax.axhline(0,color='gray',ls='--',lw=1)
    ax.set(xticks=x,xticklabels=[s.replace('_','\n') for s in rnames],ylabel='Oracle - misspecified reward',title='Estimated model-risk regret (paired intervals)')
    ax.grid(alpha=.18);ax.legend();fig.tight_layout();fig.savefig(OUT/'phase3_misspecification.png',dpi=180);plt.close(fig)
    fig,ax=plt.subplots(figsize=(9.4,4.9))
    for r in all_results:
        v=r['policy_results']['oracle']; q=r['policy_results']['oracle_refined_41'] if 'oracle_refined_41' in r['policy_results'] else None
        if q:
            ax.bar(r['name'],q['paired_difference_vs_oracle'],yerr=1.96*q['paired_se'],capsize=5)
    ax.axhline(0,color='gray',ls='--',lw=1)
    ax.set(ylabel='Refined policy - baseline-grid reward',title='Discretisation sensitivity: paired objective change')
    ax.grid(alpha=.18);fig.tight_layout();fig.savefig(OUT/'phase3_policy_refinement.png',dpi=180);plt.close(fig)
    print('total elapsed',time.perf_counter()-t0,flush=True)
    return all_results

if __name__=='__main__':run()
