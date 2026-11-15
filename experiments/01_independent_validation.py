"""Phase 1 reproducible validation. Run `python experiments/01_independent_validation.py`."""
from __future__ import annotations
import json
from pathlib import Path
import time
import numpy as np
from scipy.stats import kstest
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from hawkes_mm.process import HawkesParameters
from hawkes_mm.simulation import simulate_ogata, simulate_branching
from hawkes_mm.likelihood import log_likelihood, time_rescaled_intervals
from hawkes_mm.benchmarks import (expected_integrated_intensity, risk_neutral_reference,
    simulate_optimal_unlimited_reward, poisson_hjb_reference,poisson_euler,optimal_quote)
from hawkes_mm.calibration import fit_fixed_beta

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"results"
OUT.mkdir(exist_ok=True)


def estimate_mc(xs):
    xs=np.asarray(xs,dtype=float)
    return {"mean":float(xs.mean()),"standard_error":float(xs.std(ddof=1)/np.sqrt(len(xs))),
            "n":int(len(xs)),"std":float(xs.std(ddof=1))}


def run():
    p=HawkesParameters(mu=[.64,.51],A=[[.31,.09],[.07,.26]],beta=1.35)
    T=18.0
    k=(2.0,2.4)
    sample_count=1400
    truth=expected_integrated_intensity(p,T)
    truth_reward=risk_neutral_reference(p,T,k)
    results={"model":{"mu":p.mu.tolist(),"A":p.A.tolist(),"beta":p.beta,
                      "spectral_radius":p.spectral_radius,
                      "stationary_mean":p.stationary_mean.tolist()},
             "horizon":T,"sample_count":sample_count,
             "expected_counts":truth.tolist(),"exact_expected_unlimited_reward":truth_reward,
             "interpretation":"nonstationary-start synthetic model; lambda(0)=mu; no execution impact or adverse selection"}
    count_ogata=np.empty((sample_count,2)); count_cluster=np.empty_like(count_ogata)
    rewards=[]
    start=time.perf_counter()
    for i in range(sample_count):
        path=simulate_ogata(p,T,seed=11_000+i)
        count_ogata[i]=path.counts
        rewards.append(simulate_optimal_unlimited_reward(path.times,path.marks,k,seed=91_000+i))
        count_cluster[i]=simulate_branching(p,T,seed=211_000+i).counts
    results["simulated_seconds"]=round(time.perf_counter()-start,4)
    for name,counts in (("ogata",count_ogata),("branching",count_cluster)):
        results[name]={}
        for r in range(2):
            d=estimate_mc(counts[:,r])
            d["analytic_expectation"]=float(truth[r]);d["standard_error_units"]=float((d['mean']-truth[r])/d['standard_error'])
            results[name][f"count_{r}"]=d
    results["unlimited_spread_reward"]=estimate_mc(rewards)
    results["unlimited_spread_reward"]["analytic_expectation"]=float(truth_reward)
    results["unlimited_spread_reward"]["standard_error_units"]=(results['unlimited_spread_reward']['mean']-truth_reward)/results['unlimited_spread_reward']['standard_error']

    long_T=1450
    path=simulate_ogata(p,long_T,seed=731)
    increments=time_rescaled_intervals(path,p)
    KS=kstest(increments,'expon')
    results["time_rescaling"]={"number_events":len(path.times),"mean_transformed_interval":float(increments.mean()),
        "ks_statistic":float(KS.statistic),"ks_pvalue":float(KS.pvalue),
        "caveat":"diagnostic only; a single realised KS p-value is random, not a guarantee of correct specification"}
    fitted=fit_fixed_beta(path,p.beta)
    results["calibration"]={"beta_known":p.beta,"estimated_mu":fitted.params.mu.tolist(),
        "estimated_A":fitted.params.A.tolist(),"success":fitted.success,"nll":fitted.nll,
        "iterations":fitted.iterations,"gradient_inf_unconstrained":fitted.grad_inf,
        "true_log_likelihood":log_likelihood(path,p),
        "fit_log_likelihood":log_likelihood(path,fitted.params),
        "caveat":"one synthetic panel with beta fixed and sufficient row-sum stability restriction; estimates carry sampling error"}

    Q=3
    q,ref=poisson_hjb_reference(Q=Q,T=1.2,mu=(.8,.7),k=(2.0,2.3),terminal_penalty=.15,risk=.08)
    errors=[]
    for n in (16,32,64,128,256):
        _,v=poisson_euler(Q,1.2,n,mu=(.8,.7),k=(2.0,2.3),terminal_penalty=.15,risk=.08)
        errors.append({"steps":n,"dt":1.2/n,"max_abs_error":float(np.max(np.abs(v-ref)))})
    results["poisson_inventory_hjb"]={"inventory":q.tolist(),"reference_value":ref.tolist(),
       "euler_refinement":errors,"caveat":"quadratic marked-to-market objective, not the Guéant CARA/exponential-utility problem"}
    idx=Q+1
    results["poisson_inventory_hjb"]["example_quotes_at_q_plus_1"]={
       "bid":float(optimal_quote(ref[idx+1]-ref[idx],2.0)),
       "ask":float(optimal_quote(ref[idx-1]-ref[idx],2.3))}

    # Figure 1: controlled synthetic first-path event clustering; no stock price/strategy claims.
    events=simulate_ogata(p,50,seed=33)
    grid=np.linspace(0,50,500)
    intensity=np.zeros((len(grid),2))
    for i,t in enumerate(grid):
        sel=events.times<t
        if sel.any():
            increment=p.A[:,events.marks[sel]]@np.exp(-p.beta*(t-events.times[sel]))
            intensity[i]=p.mu+increment
        else:
            intensity[i]=p.mu
    fig,ax=plt.subplots(figsize=(9,3.7))
    ax.plot(grid,intensity[:,0],label='Sell-order intensity (bid side)')
    ax.plot(grid,intensity[:,1],label='Buy-order intensity (ask side)')
    ax.set(xlabel='Synthetic time',ylabel='Events per unit time',title='History-dependent Hawkes arrival intensities')
    ax.legend(loc='upper right');fig.tight_layout()
    fig.savefig(OUT/'phase1_intensity_path.png',dpi=175);plt.close(fig)

    # Figure 2: confidence intervals from independent simulation algorithms.
    means=[np.mean(count_ogata,axis=0),np.mean(count_cluster,axis=0)]
    ses=[np.std(count_ogata,axis=0,ddof=1)/np.sqrt(sample_count),np.std(count_cluster,axis=0,ddof=1)/np.sqrt(sample_count)]
    fig,ax=plt.subplots(figsize=(7.2,3.8))
    for idx,(label,m,se) in enumerate(zip(('Ogata thinning','Branching clusters'),means,ses)):
        for j in range(2):
            x=j + (idx-.5)*.18
            ax.errorbar([x],[m[j]],yerr=[1.96*se[j]],fmt='o',capsize=4,label=label if j==0 else None)
    for j in range(2):ax.hlines(truth[j],j-.35,j+.35,linestyles='dashed')
    ax.set_xticks([0,1],['Market sells','Market buys'])
    ax.set(ylabel=f'Mean count over horizon T={T:g}',title='Independent simulators against exact expected counts')
    ax.legend();fig.tight_layout();fig.savefig(OUT/'phase1_count_validation.png',dpi=175);plt.close(fig)

    # Figure 3: method-of-lines time-discretisation error.
    fig,ax=plt.subplots(figsize=(6.5,4.0))
    ax.loglog([d['dt'] for d in errors],[d['max_abs_error'] for d in errors],'-o',label='Forward Euler error')
    dt0=errors[0]['dt'];err0=errors[0]['max_abs_error']
    ax.loglog([d['dt'] for d in errors],[err0*d['dt']/dt0 for d in errors],'--',label='First-order reference slope')
    ax.set(xlabel='Time step',ylabel='Max error vs DOP853',title='Independent Poisson HJB benchmark')
    ax.legend();fig.tight_layout();fig.savefig(OUT/'phase1_poisson_ode_convergence.png',dpi=175);plt.close(fig)

    (OUT/'phase1_validation.json').write_text(json.dumps(results,indent=2),encoding='utf-8')
    print(json.dumps({"spectral_radius":p.spectral_radius,
     "expected_counts":truth.tolist(),
     "ogata_count_means":count_ogata.mean(axis=0).tolist(),
     "branching_count_means":count_cluster.mean(axis=0).tolist(),
     "expected_reward":truth_reward,
     "observed_reward":results['unlimited_spread_reward']['mean'],
     "reward_z_score":results['unlimited_spread_reward']['standard_error_units'],
     "KS_pvalue":results['time_rescaling']['ks_pvalue'],
     "fit_success":fitted.success,
     "fit_mu":fitted.params.mu.tolist(),"fit_A":fitted.params.A.tolist(),
     "poisson_refinement_errors":[d['max_abs_error'] for d in errors]},indent=2))
    return results

if __name__=='__main__':run()
