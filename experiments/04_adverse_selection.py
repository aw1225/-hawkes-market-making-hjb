"""Phase 4 reproducible model-risk and adverse-selection experiments.

Run: OPENBLAS_NUM_THREADS=1 PYTHONPATH=src python experiments/04_adverse_selection.py
The stochastic benchmark is synthetic, not observed executable profitability.
"""
from pathlib import Path
import os,sys,json,csv
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
import numpy as np
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
from hawkes_mm.process import HawkesParameters
from hawkes_mm.simulation import simulate_ogata
from hawkes_mm.hawkes_hjb import HJBConfig,HawkesHJB
from hawkes_mm.adverse_selection import (
 hawkes_adverse_policy,poisson_adverse_policy,fixed_adverse_policy,
 paired_adverse_evaluation,pair_difference,
 fixed_poisson_adverse_reference)
from hawkes_mm.benchmarks import expected_integrated_intensity

OUT=Path(__file__).resolve().parents[1]/'results'
OUT.mkdir(exist_ok=True)
SEED=4100
N=4500
T=1.4
Q=2
K=(2.1,2.2)
ELL=.09
RISK=.038
CAP=(8.0,8.0)
STEPS=150
NX=NY=25
p=HawkesParameters([1.05,.90],[[.48,.13],[.10,.42]],1.30)
print('Simulating',N,'independent Hawkes paths...',flush=True)
paths=[simulate_ogata(p,T,seed=SEED+ix) for ix in range(N)]
rows=[]
summary={'model':{'mu':p.mu.tolist(),'A':p.A.tolist(),'beta':p.beta,'rho':p.spectral_radius,
                  'stationary_mean':p.stationary_mean.tolist()},
         'design':{'n_paths':N,'T':T,'Q':Q,'k':K,'ell':ELL,'risk':RISK,
                   'caps':CAP,'grid':[NX,NY],'steps':STEPS,'seed':SEED}}

for label,jumps in [('no_adverse',(0.,0.)),('moderate',(-.14,.12)),('strong',(-.34,.30))]:
    print('Running',label,jumps,flush=True)
    def grid(j):
        return HawkesHJB(HJBConfig(p,T,Q,K,ELL,RISK,NX,NY,CAP,STEPS,'lower',j))
    gh=grid(jumps);gb=grid((0.,0.))
    policies=[hawkes_adverse_policy('hawkes_aware',gh),
              hawkes_adverse_policy('hawkes_price_blind',gb),
              poisson_adverse_policy('poisson_adverse_aware',gh,p.stationary_mean,jumps),
              fixed_adverse_policy('fixed_unadjusted',(1/K[0],1/K[1]))]
    vals=paired_adverse_evaluation(p,policies,paths,T=T,Q=Q,k=K,ell=ELL,risk=RISK,
                                   true_jumps=jumps,seed=88442)
    row={'scenario':label,'sell_jump':jumps[0],'buy_jump':jumps[1],
         'hjb_value_initial':float(gh.value_at_initial(gh.solve(),p.mu))}
    for pp in policies:
        v=vals[pp.name];re=v['reward']
        row[pp.name+'_mean']=float(re.mean());row[pp.name+'_se']=float(re.std(ddof=1)/np.sqrt(N))
        row[pp.name+'_mean_fills']=float(v['fills'].mean())
        row[pp.name+'_fill_adverse']=float(v['fill_adverse'].mean())
        row[pp.name+'_overflow']=float(v['overflow'].mean())
    for comparator in ['hawkes_price_blind','poisson_adverse_aware','fixed_unadjusted']:
        dd=pair_difference(vals,'hawkes_aware',comparator)
        row['diff_'+comparator]=dd['mean'];row['diff_se_'+comparator]=dd['se']
        row['diff_ci_low_'+comparator]=dd['ci95'][0]
        row['diff_ci_high_'+comparator]=dd['ci95'][1]
    row['hjb_mc_difference']=row['hawkes_aware_mean']-row['hjb_value_initial']
    row['hjb_mc_z']=row['hjb_mc_difference']/row['hawkes_aware_se']
    rows.append(row)
summary['comparisons']=rows

# Independent fixed-quote Poisson + compensated-price exact finite-state matrix reference.
pp=HawkesParameters([1.1,.85],[[0.,0.],[0.,0.]],1.3)
J=(-.25,.20);fixed=(.5,.48)
exact=fixed_poisson_adverse_reference(T,1,K,ELL,RISK,J,pp.mu,fixed)
pathsp=[simulate_ogata(pp,T,seed=50_000+i) for i in range(18000)]
vp=paired_adverse_evaluation(pp,[fixed_adverse_policy('fixed',fixed)],pathsp,
                 T=T,Q=1,k=K,ell=ELL,risk=RISK,true_jumps=J,seed=42)['fixed']['reward']
ref={'exact_matrix_exp':exact,'mc_mean':float(vp.mean()),'mc_se':float(vp.std(ddof=1)/np.sqrt(len(vp))),
     'z':float((vp.mean()-exact)/(vp.std(ddof=1)/np.sqrt(len(vp)))),'paths':len(vp)}
summary['poisson_fixed_reference']=ref
print('Fixed Poisson matrix-exponential benchmark:',ref,flush=True)

# A grid-resolution check at the most severe price-jump parameters.
refine=[]
for n in [9,15,25,37]:
    c=HJBConfig(p,T,Q,K,ELL,RISK,n,n,CAP,STEPS,'lower',(-.34,.30))
    h=HawkesHJB(c)
    refine.append({'n':n,'hjb_initial_value':float(h.value_at_initial(h.solve(),p.mu)),
                   'overflows_in_static_stencil':h.overflow_count})
summary['grid_refinement']=refine

with (OUT/'phase4_adverse_selection_results.json').open('w') as f:
    json.dump(summary,f,indent=2)
with (OUT/'phase4_policy_comparison.csv').open('w',newline='') as f:
    writer=csv.DictWriter(f,fieldnames=rows[0].keys());writer.writeheader();writer.writerows(rows)
with (OUT/'phase4_grid_refinement.csv').open('w',newline='') as f:
    writer=csv.DictWriter(f,fieldnames=refine[0].keys());writer.writeheader();writer.writerows(refine)

xs=np.arange(len(rows));labels=['No adverse\nselection','Moderate\nadverse selection','Strong adverse\nselection']
fig,ax=plt.subplots(figsize=(8,4.5))
for diff,key,color in [(.0,'hawkes_price_blind','C0'),(.14,'poisson_adverse_aware','C1'),(-.14,'fixed_unadjusted','C2')]:
    m=[r['diff_'+key] for r in rows];se=[r['diff_se_'+key] for r in rows]
    ax.errorbar(xs+diff,m,yerr=np.array(se)*1.96,fmt='o-',capsize=4,label='Hawkes aware minus '+key.replace('_',' '),color=color)
ax.axhline(0,color='k',lw=.9);ax.set_xticks(xs,labels);ax.set_ylabel('Paired expected-objective difference');ax.set_title('Matched-path policy comparisons, 95% unadjusted CIs');ax.legend(fontsize=7);fig.tight_layout()
fig.savefig(OUT/'phase4_policy_adverse_selection.png',dpi=180);plt.close(fig)

fig,ax=plt.subplots(figsize=(7,4))
for key in ['hawkes_aware','hawkes_price_blind','poisson_adverse_aware','fixed_unadjusted']:
    ax.plot(xs,[r[key+'_mean'] for r in rows],'.-',label=key.replace('_',' '))
ax.set_xticks(xs,labels);ax.set_ylabel('Mean simulated objective');ax.set_title('Price-aware and price-blind quoting under compensated jumps');ax.legend(fontsize=8);fig.tight_layout()
fig.savefig(OUT/'phase4_policy_absolute_reward.png',dpi=180);plt.close(fig)
fig,ax=plt.subplots(figsize=(6.3,4.2))
ax.plot([r['n'] for r in refine],[r['hjb_initial_value'] for r in refine],'.-')
ax.set_xlabel('Intensity nodes per dimension');ax.set_ylabel('Initial-state HJB value');ax.set_title('Grid sensitivity under strong adverse selection');fig.tight_layout()
fig.savefig(OUT/'phase4_hjb_refinement.png',dpi=180);plt.close(fig)

print('Finished Phase 4:')
for r in rows:
    print(r['scenario'],'aware',round(r['hawkes_aware_mean'],6),
          'vs blind',round(r['diff_hawkes_price_blind'],6),
          'CI',tuple(round(r['diff_ci_'+x+'_hawkes_price_blind'],6) for x in ['low','high']),
          'HJB-MC z',round(r['hjb_mc_z'],2),flush=True)
print('Grid refinement',refine,flush=True)
