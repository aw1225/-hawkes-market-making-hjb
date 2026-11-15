"""Phase 6: independent conditional policy evaluation and numerical sensitivity.

Synthetic *holdout* histories with fixed, disclosed seeds. No real-market
calibration. The fill-uniform and Brownian noises are analytically integrated
out, but randomness of the exogenous Hawkes event history remains.

Run: OPENBLAS_NUM_THREADS=1 python experiments/06_conditional_policy_reliability.py
"""
from __future__ import annotations
import csv, json, os, sys
from pathlib import Path
import numpy as np
from scipy.stats import norm
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
from hawkes_mm.process import HawkesParameters
from hawkes_mm.simulation import simulate_ogata
from hawkes_mm.hawkes_hjb import HawkesHJB, HJBConfig
from hawkes_mm.adverse_selection import (hawkes_adverse_policy, poisson_adverse_policy,
    fixed_adverse_policy, fixed_poisson_adverse_reference, paired_adverse_evaluation)
from hawkes_mm.conditional_evaluation import conditional_policy_evaluation, paired_conditional_summary

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results'
OUT.mkdir(exist_ok=True)
P = HawkesParameters([1.05, .90], [[.48,.13],[.10,.42]], 1.30)
T=1.4;Q=2;K=(2.1,2.2);ELL=.09;RISK=.038;J=(-.34,.30)
N=3500;SEED=62003;N_POISSON=20000;POISSON_SEED=62109


def grid(n=25, steps=170, cap=8.5):
    return HawkesHJB(HJBConfig(P,T,Q,K,ELL,RISK,n,n,(cap,cap),steps,'lower',J))


def sample_stats(arr):
    arr=np.asarray(arr,float)
    return {'mean':float(arr.mean()),'se':float(arr.std(ddof=1)/np.sqrt(len(arr))),
            'ci95':[float(arr.mean()-1.96*arr.std(ddof=1)/np.sqrt(len(arr))),
                    float(arr.mean()+1.96*arr.std(ddof=1)/np.sqrt(len(arr)))]}


def numerical_table():
    # isolate one dimension at a time; equal physical spacing only approximate
    # for cap expansion because integer grid counts are required.
    specs = [('space',15,170,8.5),('space',25,170,8.5),('space',33,170,8.5),
             ('space',49,170,8.5),('time',25,100,8.5),('time',25,170,8.5),
             ('time',25,340,8.5),('domain',25,170,8.5),('domain',31,170,10.5),
             ('domain',38,170,12.5)]
    rows=[]
    for kind,n,steps,cap in specs:
        h=grid(n,steps,cap)
        v=h.value_at_initial(h.solve(),P.mu)
        rows.append({'type':kind,'nodes':n,'steps':steps,'cap':cap,
                     'dt':T/steps,'dx_sell':(cap-P.mu[0])/(n-1),
                     'dy_buy':(cap-P.mu[1])/(n-1),'initial_value':float(v)})
        print('numerical',kind,n,steps,cap,round(v,9),flush=True)
    return rows


def run():
    info={'phase':'6 numerical reliability','version':'0.7.0','status':'synthetic_only',
          'method':'Rao-Blackwellised conditional finite-inventory dynamic programme',
          'model':{'mu':P.mu.tolist(),'A':P.A.tolist(),'beta':P.beta,'true_jumps':J,
                   'T':T,'Q':Q,'k':K,'ell':ELL,'risk':RISK},
          'holdout':{'n':N,'seed_first':SEED,'seed_rule':'seed_first+i'},
          'limitations':['conditioned on simulated exogenous Hawkes order histories',
                         'fill and independent Brownian randomness analytically integrated out',
                         'no real data, no continuous HJB convergence certificate',
                         'finite-grid policies and domain-tail continuation conventions remain approximate']}
    info['numerical_refinement']=numerical_table()

    base=grid(25,170,8.5)
    fine=grid(33,220,8.5)
    expanded=grid(31,170,10.5)
    policies=[hawkes_adverse_policy('hawkes_baseline',base),
              hawkes_adverse_policy('hawkes_finer',fine),
              hawkes_adverse_policy('hawkes_expanded_cap',expanded),
              poisson_adverse_policy('poisson_stationary',base,P.stationary_mean,J),
              fixed_adverse_policy('fixed',(1/K[0],1/K[1]))]
    paths=[simulate_ogata(P,T,seed=SEED+i) for i in range(N)]
    print('evaluate conditional',N,'holdout histories',flush=True)
    conditional=conditional_policy_evaluation(P,policies,paths,T=T,Q=Q,k=K,ell=ELL,
                                               risk=RISK,true_jumps=J)
    print('evaluate Phase 5 fill Monte Carlo on same holdout histories',flush=True)
    crude=paired_adverse_evaluation(P,policies,paths,T=T,Q=Q,k=K,ell=ELL,risk=RISK,
                                    true_jumps=J,seed=SEED+511,brownian_sigma=0.0)
    info['mean_rewards']={p.name:{'conditional':sample_stats(conditional[p.name]['reward']),
                                  'single_fill_draw':sample_stats(crude[p.name]['reward']),
                                  'mean_fills_conditional':float(np.mean(conditional[p.name]['mean_fills']))}
                          for p in policies}
    info['hjb_values']={p.name:float(p.grid.value_at_initial(p.history[-1],P.mu))
                        for p in policies if p.kind=='hawkes'}
    rows=[]
    contrasts=[('Hawkes minus stationary Poisson','hawkes_baseline','poisson_stationary'),
               ('Fine Hawkes minus baseline Hawkes','hawkes_finer','hawkes_baseline'),
               ('Expanded cap Hawkes minus baseline Hawkes','hawkes_expanded_cap','hawkes_baseline')]
    for label,a,b in contrasts:
        paired_rb=conditional[a]['reward']-conditional[b]['reward']
        paired_crude=crude[a]['reward']-crude[b]['reward']
        srb=sample_stats(paired_rb); sraw=sample_stats(paired_crude)
        pval=2*float(norm.sf(abs(srb['mean']/srb['se']))) if srb['se']>0 else 1.
        r={'label':label,'n':N,
           'conditional_mean':srb['mean'],'conditional_se':srb['se'],
           'conditional_ci95':srb['ci95'],
           'crude_mean':sraw['mean'],'crude_se':sraw['se'],'crude_ci95':sraw['ci95'],
           'paired_variance_ratio_crude_over_conditional':
                float((sraw['se']/srb['se'])**2) if srb['se']>0 else None,
           'p_unadjusted_conditional':pval,
           'crude_paths_with_different_fill_count':int(np.count_nonzero(crude[a]['fills'] != crude[b]['fills'])),
           'crude_paths_with_different_terminal_inventory':int(np.count_nonzero(crude[a]['end_q'] != crude[b]['end_q']))}
        rows.append(r)
        print(label, 'RB',round(srb['mean'],8),'SE',round(srb['se'],8),
              'naive MC SE',round(sraw['se'],8),flush=True)
    # Holm-correct exactly the three planned numerical/primary comparisons.
    pvals=np.array([r['p_unadjusted_conditional'] for r in rows]); order=np.argsort(pvals)
    adjusted=np.zeros(len(rows));running=0.0
    for rank,idx in enumerate(order):
        running=max(running,min(1.,float(pvals[idx])*(len(rows)-rank)))
        adjusted[idx]=running
    for i,row in enumerate(rows):row['p_holm_three']=float(adjusted[i])
    info['paired_contrasts']=rows

    print('independent Poisson fixed-quote exact matrix exponential validation',flush=True)
    rates=P.stationary_mean.copy()
    poisson_model=HawkesParameters(rates,[[0,0],[0,0]],P.beta)
    poisson_paths=[simulate_ogata(poisson_model,T,seed=POISSON_SEED+i)
                   for i in range(N_POISSON)]
    fix=fixed_adverse_policy('fixed',(1/K[0],1/K[1]))
    v=conditional_policy_evaluation(poisson_model,[fix],poisson_paths,T=T,Q=Q,k=K,
                                     ell=ELL,risk=RISK,true_jumps=J)['fixed']['reward']
    exact=fixed_poisson_adverse_reference(T,Q,K,ELL,RISK,J,rates,fix.quotes)
    stat=sample_stats(v)
    info['independent_poisson_reference']={
        'n':N_POISSON,'seed_first':POISSON_SEED,'stationary_rate':rates.tolist(),
        'exact_matrix_exponential':exact,'conditional_mc':stat,
        'difference_in_standard_errors':float((stat['mean']-exact)/stat['se'])}
    print('Poisson fixed exact',round(exact,8),'conditional MC',round(stat['mean'],8),
          'z',round(info['independent_poisson_reference']['difference_in_standard_errors'],3),flush=True)

    (OUT/'phase6_conditional_reliability.json').write_text(json.dumps(info,indent=2)+'\n')
    with (OUT/'phase6_numerical_refinement.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(info['numerical_refinement'][0]));w.writeheader();w.writerows(info['numerical_refinement'])
    with (OUT/'phase6_conditional_contrasts.csv').open('w',newline='') as f:
        fieldnames=['label','n','conditional_mean','conditional_se','conditional_ci95',
                    'crude_mean','crude_se','crude_ci95','paired_variance_ratio_crude_over_conditional',
                    'p_unadjusted_conditional','p_holm_three',
                    'crude_paths_with_different_fill_count','crude_paths_with_different_terminal_inventory']
        w=csv.DictWriter(f,fieldnames=fieldnames);w.writeheader()
        for row in rows:w.writerow(row)
    return info


if __name__=='__main__':run()
