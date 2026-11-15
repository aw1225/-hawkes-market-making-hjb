"""Phase 5 reproducible synthetic model-risk and pathwise Brownian audit.

No market-calibrated inputs. The 'matched' Hawkes policy is a numerically
approximate HJB reference, not a certified continuous optimum. Common market
histories, fill uniforms, and Brownian normals preserve matched comparisons.
"""
from __future__ import annotations
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
import csv,json,sys
from pathlib import Path
import numpy as np
from scipy.stats import norm
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from hawkes_mm.process import HawkesParameters
from hawkes_mm.simulation import simulate_ogata
from hawkes_mm.hawkes_hjb import HJBConfig,HawkesHJB
from hawkes_mm.adverse_selection import (hawkes_adverse_policy,poisson_adverse_policy,
    fixed_adverse_policy,paired_adverse_evaluation)

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results';OUT.mkdir(exist_ok=True)
SEED=51107;N=2500; T=1.4;Q=2;K=(2.1,2.2);ELL=.09;RISK=.038
SIGMA=.50;CAP=(8.5,8.5);NX=NY=25;STEPS=170
p=HawkesParameters([1.05,.90],[[.48,.13],[.10,.42]],1.30)
paths=[simulate_ogata(p,T,seed=SEED+i) for i in range(N)]


def make_grid(j, nx=NX, steps=STEPS,caps=CAP):
    return HawkesHJB(HJBConfig(p,T,Q,K,ELL,RISK,nx,nx,caps,steps,'lower',tuple(j)))


def mean_and_ci(arr):
    arr=np.asarray(arr,float);m=float(np.mean(arr));se=float(np.std(arr,ddof=1)/np.sqrt(len(arr)))
    return {'mean':m,'se':se,'ci95':[m-1.96*se,m+1.96*se]}


def holm(pvals):
    pvals=np.asarray(pvals,float);order=np.argsort(pvals);out=np.zeros(len(pvals));last=0.
    for i,idx in enumerate(order):
        last=max(last,min(1.,float(pvals[idx])*(len(pvals)-i)))
        out[idx]=last
    return out.tolist()

rows=[];report={'status':'synthetic_only','protocol':{
    'n_paths_per_scenario':N,'seed':SEED,'sigma':SIGMA,'T':T,'Q':Q,'k':K,'ell':ELL,'risk':RISK,
    'HJB_grid':[NX,NY],'HJB_steps':STEPS,'intensity_caps':CAP,
    'contrast_family':'2 true jump scenarios x 4 matched-policy contrasts',
    'price_jump_specification':'compensated deterministic mark-specific price jumps',
    'control_value':'expected reward; Brownian price component has zero conditional mean',
    'brownian_audit':'independent Gaussian increments shared across all policy evaluations',
},'model':{'mu':p.mu.tolist(),'A':p.A.tolist(),'beta':p.beta,
          'stationary_mean':p.stationary_mean.tolist()},'scenarios':[]}
for case, j in [('moderate',(-.14,.12)),('strong',(-.34,.30))]:
    print('Solving HJBs for',case,flush=True)
    policies=[hawkes_adverse_policy('matched_hawkes',make_grid(j)),
              hawkes_adverse_policy('blind_jump',make_grid((0.,0.))),
              hawkes_adverse_policy('underestimated_jump',make_grid((j[0]*.5,j[1]*.5))),
              hawkes_adverse_policy('overestimated_jump',make_grid((j[0]*1.5,j[1]*1.5)))]
    gh=policies[0].grid
    policies.extend([poisson_adverse_policy('matched_poisson',gh,p.stationary_mean,j),
                     fixed_adverse_policy('fixed',(1/K[0],1/K[1]))])
    print('Evaluating',N,'matched paths',flush=True)
    vals=paired_adverse_evaluation(p,policies,paths,T=T,Q=Q,k=K,ell=ELL,risk=RISK,
        true_jumps=j,seed=51119,brownian_sigma=SIGMA)
    base=vals['matched_hawkes'];rbase=base['reward']-base['brownian_pnl']
    case_report={'case':case,'true_jumps':j,
                 'HJB_value':float(gh.value_at_initial(gh.solve(),p.mu)),
                 'policies':{},'contrasts':{}}
    for name,v in vals.items():
        rewards=v['reward'];conditional=rewards-v['brownian_pnl']
        case_report['policies'][name]={
            'reward_with_brownian':mean_and_ci(rewards),
            'reward_brownian_integrated_out':mean_and_ci(conditional),
            'reward_p05':float(np.quantile(rewards,.05)),
            'reward_tail_mean_05':float(np.mean(rewards[rewards<=np.quantile(rewards,.05)])),
            'mean_brownian_pnl':float(np.mean(v['brownian_pnl'])),
            'mean_inventory_time_integral':float(np.mean(v['inventory_time_integral'])),
            'brownian_mc_variance':float(np.var(v['brownian_pnl'],ddof=1)),
            'ito_variance_prediction':SIGMA**2*float(np.mean(v['inventory_time_integral'])),
            'mean_fills':float(np.mean(v['fills']))}
    for cmp in ['blind_jump','underestimated_jump','overestimated_jump','matched_poisson']:
        raw=vals[cmp]
        d=base['reward']-raw['reward']
        d0=rbase-(raw['reward']-raw['brownian_pnl'])
        se=float(d.std(ddof=1)/np.sqrt(N))
        p_unadj=2*float(norm.sf(abs(np.mean(d)/se))) if se else (0. if np.mean(d) else 1.)
        case_report['contrasts'][cmp]={
            'paired_with_brownian':mean_and_ci(d),
            'paired_integrated_out_brownian':mean_and_ci(d0),
            'unadjusted_p_with_brownian':p_unadj,
            'brownian_additional_se_factor':float(se/(d0.std(ddof=1)/np.sqrt(N))) if np.std(d0) else None}
        row={'scenario':case,'comparison':'matched_hawkes minus '+cmp,'n':N,
             'mean_diff':float(np.mean(d)),'se_diff':se,'ci_low':float(np.mean(d)-1.96*se),
             'ci_high':float(np.mean(d)+1.96*se),'p_unadjusted':p_unadj,
             'difference_integrated_out_brownian':float(np.mean(d0)),
             'se_integrated_out_brownian':float(d0.std(ddof=1)/np.sqrt(N))}
        rows.append(row)
    case_report['hjb_minus_mc_integrated_out_brownian']=(
        case_report['HJB_value']-case_report['policies']['matched_hawkes']['reward_brownian_integrated_out']['mean'])
    report['scenarios'].append(case_report)

padj=holm([r['p_unadjusted'] for r in rows]);
for row,pv in zip(rows,padj):row['p_holm_eight']=pv
for entry in report['scenarios']:
    for row in rows:
        if row['scenario']==entry['case']:
            key=row['comparison'].replace('matched_hawkes minus ','')
            entry['contrasts'][key]['p_holm_eight']=row['p_holm_eight']

# Numerical reference sensitivity under one severe scenario (independent of MC).
reference=[]
for nodes,steps,caps in [(15,110,(8.5,8.5)),(25,170,(8.5,8.5)),
                          (33,220,(8.5,8.5)),(25,170,(10.5,10.5)),
                          (33,220,(10.5,10.5))]:
    h=make_grid((-.34,.30),nx=nodes,steps=steps,caps=caps)
    reference.append({'intensity_nodes':nodes,'time_steps':steps,'caps':caps,
                      'HJB_value':float(h.value_at_initial(h.solve(),p.mu))})
report['numerical_sensitivity']=reference
(OUT/'phase5_policy_uncertainty.json').write_text(json.dumps(report,indent=2))
with (OUT/'phase5_policy_regret.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
with (OUT/'phase5_hjb_sensitivity.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(reference[0]));w.writeheader();w.writerows(reference)

fig,ax=plt.subplots(figsize=(8.2,4.4));labs=[];xx=[];means=[];errors=[]
for i,r in enumerate(rows):
    labs.append(r['scenario']+' / '+r['comparison'].split('minus ')[1].replace('_',' '))
    xx.append(i);means.append(r['mean_diff']);errors.append(1.96*r['se_diff'])
ax.errorbar(xx,means,yerr=errors,fmt='o',capsize=4)
ax.axhline(0,linewidth=.8,color='black');ax.set_xticks(xx,labs,rotation=30,ha='right',fontsize=8)
ax.set_ylabel('Paired reward difference (with Brownian)');ax.set_title('Parameter-misspecification and baseline comparisons')
fig.tight_layout();fig.savefig(OUT/'phase5_model_risk_contrasts.png',dpi=180);plt.close(fig)
fig,ax=plt.subplots(figsize=(7.4,4.1));names=list(report['scenarios'][1]['policies']);
for name in names:
    row=report['scenarios'][1]['policies'][name]
    a=row['brownian_mc_variance'];b=row['ito_variance_prediction']
    ax.plot([a],[b],'o',label=name.replace('_',' '))
ax.plot([0,max(ax.get_xlim()[1],ax.get_ylim()[1])],[0,max(ax.get_xlim()[1],ax.get_ylim()[1])],color='black',linewidth=.8)
ax.set_xlabel('Empirical Brownian P&L variance');ax.set_ylabel('Predicted variance by Itô isometry')
ax.set_title('Brownian variance audit under strong adverse selection');ax.legend(fontsize=7)
fig.tight_layout();fig.savefig(OUT/'phase5_brownian_variance_audit.png',dpi=180);plt.close(fig)
print('PHASE5 SUMMARY')
for c in report['scenarios']:
    print(c['case'],'HJB',round(c['HJB_value'],6),'MC',round(c['policies']['matched_hawkes']['reward_brownian_integrated_out']['mean'],6))
for r in rows:
    print(r['scenario'],r['comparison'],'mean',round(r['mean_diff'],6),'CI',tuple(round(x,6) for x in [r['ci_low'],r['ci_high']]),'holm',round(r['p_holm_eight'],6))
print('Saved',OUT,flush=True)
