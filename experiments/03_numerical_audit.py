"""Independent Phase 3 numerical-audit experiment and prespecified comparisons."""
from pathlib import Path
import sys,csv,json,math
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from scipy.stats import t as student_t
import numpy as np
from hawkes_mm.process import HawkesParameters
from hawkes_mm.hawkes_hjb import HJBConfig,HawkesHJB
from hawkes_mm.benchmarks import poisson_hjb_reference
from hawkes_mm.model_risk import (fixed_poisson_reference,make_hawkes_policy,
                                  make_poisson_policy,make_fixed_policy,paired_policy_evaluation,paired_summary)
from hawkes_mm.simulation import simulate_ogata
from importlib.machinery import SourceFileLoader


def run():
    d=json.loads((ROOT/'results/phase3_model_risk_summary.json').read_text())
    m=d['model'];mu=np.array(m['mu']);T=m['T'];Q=m['Q'];K=tuple(m['k']);ell=m['ell'];risk=m['risk']
    # Control for constant-quote policy using a completely independent finite-state
    # Markov reward matrix exponential (not HJB, not event-driven Monte Carlo).
    ref=fixed_poisson_reference(T,Q,K,mu,(1/K[0],1/K[1]),ell,risk)
    p0=d['regimes'][0]['policy_results']['fixed_1_over_k']
    fixed_test={'exact_poisson_fixed_quote_reward':ref,'poisson_simulated_fixed_quote_reward':p0['mean_reward'],
                'mc_se':p0['se_reward'],'z_score':(p0['mean_reward']-ref)/p0['se_reward']}
    # The Poisson HJB reference is an independent ODE solver, not this nonlocal HJB.
    _,v=poisson_hjb_reference(Q,T,tuple(mu),K,ell,risk)
    exact_ode_val=float(v[Q]);p0_oracle=d['regimes'][0]['policy_results']['oracle']
    # Independent fresh-sample validation of the 2.8-SE discrepancy in the
    # main 8000-path cohort; do not silently erase the original result.
    poisson=HawkesParameters(mu,np.zeros((2,2)),1.35)
    grid=HawkesHJB(HJBConfig(poisson,T,Q,K,ell,risk,m['nodes'],m['nodes'],tuple(m['caps']),m['steps']))
    ps=[make_hawkes_policy('oracle',grid),make_poisson_policy('poisson',grid,mu)]
    extra_paths=[simulate_ogata(poisson,T,seed=9000000+i) for i in range(12000)]
    extra=paired_summary(paired_policy_evaluation(poisson,ps,extra_paths,T=T,Q=Q,k=K,ell=ell,risk=risk,seed=314159),reference='oracle')
    numerical_check={'exact_poisson_inventory_ode':exact_ode_val,
             'nonlocal_hjb_value':d['regimes'][0]['oracle_hjb_value'],
             'main_8000_mc_reward':p0_oracle['mean_reward'],
             'main_8000_mc_se':p0_oracle['se_reward'],
             'independent_12000_mc_reward':extra['oracle']['mean_reward'],
             'independent_12000_mc_se':extra['oracle']['se_reward'],
             'independent_12000_z_to_ode':(extra['oracle']['mean_reward']-exact_ode_val)/extra['oracle']['se_reward']}
    # Sensitivity with nearly matched dx ~0.25; domain size varies. This is
    # empirical, NOT certified upper/lower error bounds.
    domain=[]
    for regime in ('mild','self_exciting','cross_exciting'):
        record=next(x for x in d['regimes'] if x['name']==regime)
        p=HawkesParameters(mu,np.array(record['A']),record['beta'])
        for cap,n in [(5.7,21),(7.7,29),(9.7,37)]:
            for boundary in ('lower','upper'):
                g=HawkesHJB(HJBConfig(p,T,Q,K,ell,risk,n,n,(cap,cap),m['steps'],boundary=boundary))
                domain.append({'regime':regime,'cap':cap,'nodes':n,'boundary':boundary,
                               'value':g.value_at_initial(g.solve()),'overflow_nodes':g.overflow_count})
    with (ROOT/'results/phase3_domain_sensitivity.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(domain[0]));w.writeheader();w.writerows(domain)
    time_rows=[]
    p=HawkesParameters(mu,np.array(next(x['A'] for x in d['regimes'] if x['name']=='self_exciting')),1.35)
    for steps in [80,120,240,480]:
        g=HawkesHJB(HJBConfig(p,T,Q,K,ell,risk,m['nodes'],m['nodes'],tuple(m['caps']),steps))
        time_rows.append({'steps':steps,'dt':T/steps,'value':g.value_at_initial(g.solve())})
    with (ROOT/'results/phase3_time_refinement.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(time_rows[0]));w.writeheader();w.writerows(time_rows)
    # Four specified nonzero-excitation comparisons; familywise Holm stepdown.
    tests=[]
    for record in d['regimes']:
        if record['name']=='poisson':continue
        b=record['policy_results']['poisson_stationary'];se=b['paired_se'];gain=-b['paired_difference_vs_oracle']
        pvalue=float(2*student_t.sf(abs(gain/se),df=record['n']-1)) if se else float(gain!=0)
        tests.append({'regime':record['name'],'oracle_minus_stationary_poisson':gain,
                      'paired_se':se,'unadjusted_two_sided_p':pvalue})
    order=sorted(range(len(tests)),key=lambda i:tests[i]['unadjusted_two_sided_p'])
    adj=0.0
    for rank,i in enumerate(order):
        adj=max(adj,(len(tests)-rank)*tests[i]['unadjusted_two_sided_p'])
        tests[i]['holm_adjusted_p']=min(1.,adj)
        tests[i]['passes_holm_5pct']=tests[i]['holm_adjusted_p']<.05
    audit={'fixed_quote_exact_reference':fixed_test,'poisson_ode_and_independent_mc':numerical_check,
           'four_regime_holm_comparison':tests,'time_refinement':time_rows,
           'statistical_warning':'Independent paths, paired normal/t approximations; four regime p-values adjusted by Holm. No correction for broader exploratory policy/parameter comparisons.',
           'numerical_warning':'Finite-domain lower/upper overflow conventions are heuristic continuation treatments, not proved continuous-control bounds.'}
    (ROOT/'results/phase3_numerical_audit.json').write_text(json.dumps(audit,indent=2,allow_nan=False)+'\n')
    print(json.dumps(audit,indent=2))
    return audit

if __name__=='__main__':run()
