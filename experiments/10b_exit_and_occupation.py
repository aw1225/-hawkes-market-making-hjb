"""Phase 10B: independently verified analytic Hawkes exit envelope and
occupation-weighted finite-grid regret. All results synthetic.

Run at the repository root:
  OPENBLAS_NUM_THREADS=1 python experiments/10b_exit_and_occupation.py

This stage does NOT certify full continuous-HJB discretisation convergence.
"""
from __future__ import annotations
from dataclasses import replace, asdict
from pathlib import Path
from time import perf_counter
import json
import numpy as np
import pandas as pd
from hawkes_mm.process import HawkesParameters
from hawkes_mm.simulation import simulate_ogata
from hawkes_mm.hawkes_hjb import HawkesHJB,HJBConfig
from hawkes_mm.hawkes_tail_certificate import certify_continuous_exit
from hawkes_mm.discrete_policy_audit import (
    discrete_optimal_policy,project_policy,certify_discrete_policy)
from hawkes_mm.occupancy_regret import certify_occupation_regret

OUT=Path('results/phase10b')

def configuration():
    return HJBConfig(
        process=HawkesParameters(np.array([1.05,.90]),
                        np.array([[.48,.13],[.10,.42]]),1.30),
        T=1.4,Q=2,k=(2.1,2.2),ell=.09,risk=.038,
        nx=41,ny=41,caps=(8.5,8.5),steps=280,boundary='lower',
        price_jumps=(-.34,.30))

def run():
    OUT.mkdir(exist_ok=True,parents=True)
    cfg=configuration()
    tail=[]
    for cap in (4.5,5.5,6.5,8.5,10.5,12.5,16.5,20.5):
        # Tail theorem uses cfg's process, horizon, and financial objective,
        # independently of any numerical HJB mesh.
        bound=certify_continuous_exit(replace(cfg,caps=(cap,cap)))
        tail.append(dict(cap=cap,**{k:v for k,v in asdict(bound).items()
                  if k not in ('caps','scope','conditional_future_event_bounds')},
                  future_events_sell=bound.conditional_future_event_bounds[0],
                  future_events_buy=bound.conditional_future_event_bounds[1]))
    pd.DataFrame(tail).to_csv(OUT/'continuous_exit_envelope.csv',index=False,float_format='%.12g')
    # Independent event-level simulation as a sanity check only. A sample
    # frequency is NOT an upper probability bound and never replaces the
    # analytical branching certificate.
    npaths=25_000
    thresholds=(4.5,6.5,8.5,12.5)
    count={x:0 for x in thresholds}
    for seed in range(20_000,20_000+npaths):
        path=simulate_ogata(cfg.process,cfg.T,seed)
        if len(path.times):
            after=path.pre_intensities+cfg.process.A[:,path.marks].T
            high=np.max(after,axis=0)
            for x in thresholds:
                if np.any(high>x):
                    count[x]+=1
    empirical=[dict(cap=x,paths=npaths,exits=count[x],exit_frequency=count[x]/npaths,
                    seed_start=20_000,seed_stop_exclusive=20_000+npaths,
                    interpretation='Monte Carlo diagnostic; not an upper probability bound')
               for x in thresholds]
    pd.DataFrame(empirical).to_csv(OUT/'simulation_exit_frequencies.csv',index=False)

    tic=perf_counter();fine=HawkesHJB(cfg)
    vf,hf=fine.solve(record=True)
    rootvalue=fine.value_at_initial(vf)
    print(f'41x41, 280-step fine-grid reference: {rootvalue:.12g} (solve {perf_counter()-tic:.2f}s)',flush=True)
    results=[]
    contributions=[]
    state_sensitivity=[]
    for n in (11,17,25,33):
        t0=perf_counter()
        coarse=HawkesHJB(replace(cfg,nx=n,ny=n))
        _,hc=coarse.solve(record=True)
        quotes=project_policy(coarse,hc,fine)
        result=certify_discrete_policy(fine,hf,quotes)
        occup=certify_occupation_regret(fine,hf,quotes)
        initerr=abs(occup.occupancy_weighted_regret-result.initial_regret)
        if initerr>2e-10:
            raise AssertionError(f'adjoint action-gap identity failed at n={n}: {initerr}')
        for inventory in (-2,0,2):
            for init in ([1.05,.90],[3.,3.],[5.,5.],[7.,7.],[8.,8.]):
                val=fine.value_at_initial(result.statewise_regret,
                                          initial=np.asarray(init),inventory=inventory)
                state_sensitivity.append(dict(policy=f'grid_{n}',source_nodes=n,
                 initial_sell=init[0],initial_buy=init[1],initial_inventory=inventory,
                 fine_grid_regret=val))
        if n==11:
            # Adjoint certificate also holds away from our mu, q=0 starting state.
            intense=certify_occupation_regret(fine,hf,quotes,
                             initial=np.array([8.,8.]),inventory=2)
            remote=fine.value_at_initial(result.statewise_regret,
                             initial=np.array([8.,8.]),inventory=2)
            if abs(intense.occupancy_weighted_regret-remote)>2e-10:
                raise AssertionError('high-intensity adjoint identity mismatch')
        results.append(dict(policy=f'grid_{n}',source_nodes=n,
                fine_optimal=rootvalue,fine_policy=result.initial_policy_value,
                direct_fine_regret=result.initial_regret,
                occupation_gap=occup.occupancy_weighted_regret,
                occupation_identity_abs_error=initerr,
                global_sup_gap=result.cumulative_sup_gap,
                global_to_direct_ratio=result.cumulative_sup_gap/max(result.initial_regret,1e-15),
                survival_probability=occup.final_surviving_mass,
                absorbed_probability=1.-occup.final_surviving_mass,
                minimum_action_gap=occup.min_gap,
                elapsed_seconds=round(perf_counter()-t0,4)))
        for j,(val,surv,lost) in enumerate(zip(occup.action_gap_contributions,
                             occup.occupancy_survival[1:],occup.overflow_losses)):
            contributions.append(dict(policy=f'grid_{n}',step=j,
               time_remaining=j*cfg.T/cfg.steps,weighted_action_gap=val,
               occupation_mass=surv,one_step_overflow_mass=lost))
        print(f'grid {n:2d}: regret {result.initial_regret:.9g}, occupation {occup.occupancy_weighted_regret:.9g}, '
              f'global {result.cumulative_sup_gap:.8g}, overflow mass {1-occup.final_surviving_mass:.6g} '
              f'({perf_counter()-t0:.1f}s)',flush=True)
    quotes=discrete_optimal_policy(fine,hf)
    quotes[:,0,:-1]=1/cfg.k[0]
    quotes[:,1,1:]=1/cfg.k[1]
    result=certify_discrete_policy(fine,hf,quotes)
    occup=certify_occupation_regret(fine,hf,quotes)
    if abs(occup.occupancy_weighted_regret-result.initial_regret)>2e-10:
        raise AssertionError('fixed-offset adjoint identity failure')
    results.append(dict(policy='fixed_quote',source_nodes=0,
            fine_optimal=rootvalue,fine_policy=result.initial_policy_value,
            direct_fine_regret=result.initial_regret,
            occupation_gap=occup.occupancy_weighted_regret,
            occupation_identity_abs_error=abs(occup.occupancy_weighted_regret-result.initial_regret),
            global_sup_gap=result.cumulative_sup_gap,
            global_to_direct_ratio=result.cumulative_sup_gap/max(result.initial_regret,1e-15),
            survival_probability=occup.final_surviving_mass,
            absorbed_probability=1-occup.final_surviving_mass,
            minimum_action_gap=occup.min_gap,elapsed_seconds=None))
    pd.DataFrame(results).to_csv(OUT/'occupation_policy_regret.csv',index=False,float_format='%.12g')
    pd.DataFrame(contributions).to_csv(OUT/'time_resolved_action_gaps.csv',index=False,float_format='%.12g')
    pd.DataFrame(state_sensitivity).to_csv(OUT/'state_dependent_regret.csv',index=False,float_format='%.12g')
    payload=dict(release='0.14.0',model='strong compensated adverse selection, SYNTHETIC',
                 theorem1='Exact continuous Hawkes first-exit/stopping-policy envelope under column-sum branching domination; no discretisation error certification.',
                 theorem2='Initial finite-grid regret equals expected action gaps weighted by predecision occupancy under same finite Bellman transition.',
                 fine_reference=dict(nodes=41,steps=280,cap=8.5,initial_value=rootvalue),
                 analytic_exit_bounds=tail,simulated_exit_diagnostics=empirical,
                 state_dependent_regret=state_sensitivity,occupancy_certificates=results,
                 all_occupation_identity_errors_below_2e_10=True,
                 limitations=['Continuous exit bound is conservative and applies to stopping after first intensity exit.',
                   'The inherited lower/upper numerical closures are not exact continuous stopping solutions.',
                   'The finite-grid occupancy certificate is conditional on identical prescribed discretisation and closure.',
                   'Independent bounds on time/space discretisation and global viscosity convergence remain open.',
                   'No external market data or live trading advantage is inferred.'])
    (OUT/'phase10b_summary.json').write_text(json.dumps(payload,indent=2,allow_nan=False)+'\n')
    print(pd.DataFrame(results).to_string(index=False),flush=True)
    print(pd.DataFrame(tail)[['cap','required_total_events','exit_probability_upper','truncation_regret_upper']].to_string(index=False),flush=True)

if __name__=='__main__':
    run()
