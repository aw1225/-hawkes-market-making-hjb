"""Phase 10: reproducible finite-grid policy-regret audit and HJB sensitivities.

No empirical price calibration and NO continuum-error certificate is claimed.
Run from project root:
  OPENBLAS_NUM_THREADS=1 python experiments/10_discrete_policy_certificates.py
"""
from __future__ import annotations
from dataclasses import replace
import json
from pathlib import Path
from time import perf_counter
import numpy as np
import pandas as pd
from hawkes_mm.adverse_selection import poisson_adverse_history
from hawkes_mm.process import HawkesParameters
from hawkes_mm.hawkes_hjb import HJBConfig,HawkesHJB
from hawkes_mm.discrete_policy_audit import (
    discrete_optimal_policy, project_policy, certify_discrete_policy)

OUT=Path('results/phase10')


def config():
    return HJBConfig(
      process=HawkesParameters(np.array([1.05,.90]),
                np.array([[.48,.13],[.10,.42]]),1.30),
      T=1.4,Q=2,k=(2.1,2.2),ell=.09,risk=.038,
      nx=41,ny=41,caps=(8.5,8.5),steps=280,boundary='lower',
      price_jumps=(-.34,.30))


def solve_value(c,*,record=False):
    h=HawkesHJB(c)
    t=perf_counter()
    sol=h.solve(record=record)
    v=sol[0] if record else sol
    return h,sol,float(h.value_at_initial(v)),perf_counter()-t


def run():
    OUT.mkdir(parents=True,exist_ok=True)
    c=config()
    ref,(vref,href),v0ref,rt=solve_value(c,record=True)
    rows=[]
    audits=[]
    def row(group,h,value,duration):
        cc=h.c
        rows.append(dict(group=group,nx=cc.nx,ny=cc.ny,steps=cc.steps,
             cap_sell=cc.caps[0],cap_buy=cc.caps[1],boundary=cc.boundary,
             value=value,delta_from_reference=value-v0ref,runtime_s=round(duration,6)))
    row('spatial_reference',ref,v0ref,rt)
    # One parameter family is varied at a time. These are descriptive diagnostics.
    for n in (11,17,25,33):
        cc=replace(c,nx=n,ny=n)
        h,(v,hist),v0,t=solve_value(cc,record=True)
        row('spatial_fixed_time_cap',h,v0,t)
        qs=project_policy(h,hist,ref)
        report=certify_discrete_policy(ref,href,qs)
        audits.append(dict(policy=f'grid_{n}x{n}_dt280',source_n=n,
            source_steps=cc.steps,source_cap=cc.caps[0],
            **{k:getattr(report,k) for k in (
                'initial_policy_value','initial_regret','cumulative_sup_gap',
                'upper_bound_violation','lower_bound_violation',
                'dynamic_identity_residual','regret_recursion_residual')}))
    for steps in (140,560):
        cc=replace(c,nx=25,ny=25,steps=steps)
        h,sol,v0,t=solve_value(cc)
        row('temporal_fixed_space_cap',h,v0,t)
    for cap,n in ((6.5,31),(10.5,51),(12.5,61)):
        cc=replace(c,nx=n,ny=n,caps=(cap,cap))
        h,sol,v0,t=solve_value(cc)
        row('domain_matched_spacing',h,v0,t)
    for cap,n in ((8.5,25),(10.5,37)):
        cc=replace(c,nx=n,ny=n,caps=(cap,cap),boundary='upper')
        h,sol,v0,t=solve_value(cc)
        row('upper_tail_sensitivity',h,v0,t)
    # Same-model greedy policy MUST have zero regret; fixed offsets are an
    # independent deliberately suboptimal policy with computable finite loss.
    greedy=discrete_optimal_policy(ref,href)
    for name,pi in [('fine_grid_greedy',greedy),('constant_1_over_k',greedy.copy())]:
        if name=='constant_1_over_k':
            pi[:,0,:-1]=1/c.k[0]
            pi[:,1,1:]=1/c.k[1]
        report=certify_discrete_policy(ref,href,pi)
        audits.append(dict(policy=name,source_n=c.nx,source_steps=c.steps,
            source_cap=c.caps[0],**{k:getattr(report,k) for k in (
                'initial_policy_value','initial_regret','cumulative_sup_gap',
                'upper_bound_violation','lower_bound_violation',
                'dynamic_identity_residual','regret_recursion_residual')}))
    # Independently integrated inventory ODE for the zero-excitation Poisson
    # limit checks first-order time convergence without Hawkes grid truncation.
    pc=replace(c, process=HawkesParameters(c.process.mu,np.zeros((2,2)),c.process.beta),
               nx=7,ny=7,caps=(5.0,5.0))
    ode=poisson_adverse_history(pc.T,pc.Q,pc.k,pc.ell,pc.risk,
                   pc.price_jumps,pc.process.mu,pc.steps)[-1][pc.Q]
    poisson=[]
    for steps in (40,80,160,320,640):
        cc=replace(pc,steps=steps)
        hh,vv,val,t=solve_value(cc)
        poisson.append(dict(steps=steps,dt=cc.T/steps,
                 discrete_value=val,ode_reference=float(ode),
                 absolute_error=abs(val-ode),runtime_s=round(t,6)))
    pd.DataFrame(poisson).to_csv(OUT/'poisson_limit_refinement.csv',index=False,float_format='%.12g')
    df=pd.DataFrame(rows).sort_values(['group','nx','steps','cap_sell','boundary'])
    audits_df=pd.DataFrame(audits)
    df.to_csv(OUT/'hjb_parameter_sensitivity.csv',index=False,float_format='%.12g')
    audits_df.to_csv(OUT/'finite_grid_policy_regret.csv',index=False,float_format='%.12g')
    payload={
      'description':'Finite-grid Bellman policy audits. NOT continuum/unbounded HJB regret bounds.',
      'model':{'mu':list(map(float,c.process.mu)),'A':c.process.A.tolist(),
               'beta':c.process.beta,'T':c.T,'Q':c.Q,'k':list(c.k),
               'ell':c.ell,'risk':c.risk,'price_jumps':list(c.price_jumps)},
      'fine_reference':{'nx':c.nx,'ny':c.ny,'steps':c.steps,
                        'caps':list(c.caps),'closure':c.boundary,'initial_value':v0ref},
      'poisson_limit_refinement':poisson,
      'policy_audit':audits,
      'sensitivity':[{k:(float(v) if isinstance(v,(np.floating,float)) else int(v) if isinstance(v,(np.integer,int)) else v)
                      for k,v in line.items()} for line in rows],
      'warning':'The bound concerns the same discrete finite-grid model and prescribed continuation only. The fine model has unknown distance from the full unbounded HJB.'}
    (OUT/'numerical_summary.json').write_text(json.dumps(payload,indent=2)+'\n')
    print('Fine-grid value',v0ref)
    print(df.to_string(index=False))
    print('\nINDEPENDENT POISSON ODE CHECK')
    print(pd.DataFrame(poisson).to_string(index=False))
    print('\nFINITE-GRID POLICY AUDIT')
    print(audits_df.to_string(index=False))
    if (audits_df.upper_bound_violation>1.e-10).any() or (audits_df.lower_bound_violation>1.e-10).any():
        raise AssertionError('finite-grid action-gap certificate failed')
    if abs(audits_df.loc[audits_df.policy=='fine_grid_greedy','initial_regret'].iloc[0])>1.e-10:
        raise AssertionError('greedy finite-grid policy does not recover optimum')

if __name__=='__main__':
    run()
