"""Phase 10E: finite-grid policy stress, continuous tail/residual stress audit.

Finite policy identities are exact for the prescribed discrete model; the
Bernstein/Hawkes arithmetic is not an end-to-end outward-rounded machine proof.
No financial calibration or trade profitability inference.
"""
from __future__ import annotations
from dataclasses import replace
from pathlib import Path
import csv,json,time
import numpy as np
from hawkes_mm.process import HawkesParameters
from hawkes_mm.hawkes_hjb import HJBConfig,HawkesHJB
from hawkes_mm.discrete_policy_audit import project_policy,certify_discrete_policy
from hawkes_mm.occupancy_regret import certify_occupation_regret
from hawkes_mm.phase10d_bernstein import certify_stopped_bernstein
from hawkes_mm.hawkes_tail_certificate import certify_continuous_exit

ROOT=Path(__file__).resolve().parents[1]
def cases():
    cases=[
      ('baseline',1.4,2,[[.48,.13],[.10,.42]],(-.34,.30),50),
      ('higher_excitation',1.4,2,[[.89,.18],[.18,.84]],(-.34,.30),50),
      ('longer_horizon',2.0,2,[[.48,.13],[.10,.42]],(-.34,.30),65),
      ('larger_inventory',1.4,3,[[.48,.13],[.10,.42]],(-.34,.30),50),
      ('stronger_adverse_jumps',1.4,2,[[.48,.13],[.10,.42]],(-.75,.70),50),
    ]
    for title,T,Q,A,jumps,steps in cases:
        p=HawkesParameters(np.array([1.05,.90]),np.asarray(A,float),1.30)
        cfg=HJBConfig(process=p,T=T,Q=Q,k=(2.1,2.2),ell=.09,risk=.038,
                      nx=5,ny=5,caps=(8.5,8.5),steps=steps,boundary='lower',
                      price_jumps=jumps)
        yield title,cfg

def run(outdir):
    outdir=Path(outdir);outdir.mkdir(parents=True,exist_ok=True)
    rows=[]
    for name,cfg in cases():
        start=time.monotonic()
        coarse=HawkesHJB(cfg);cv,ch=coarse.solve(record=True)
        fine=HawkesHJB(replace(cfg,nx=9,ny=9));fv,fh=fine.solve(record=True)
        policy=project_policy(coarse,ch,fine)
        cert=certify_discrete_policy(fine,fh,policy)
        occ=certify_occupation_regret(fine,fh,policy)
        cap=np.asarray(cfg.caps)
        near=np.maximum(cfg.process.mu,cap-0.5)
        occ_near=certify_occupation_regret(fine,fh,policy,initial=near,inventory=cfg.Q)
        exitbound=certify_continuous_exit(cfg)
        # Full continuous residual analysis is deliberately limited to two
        # representative cases: the heavier stress sweep checks finite-grid
        # identities and continuous exit assumptions only.
        if name in ('baseline','higher_excitation'):
            bern=certify_stopped_bernstein(coarse,ch,subdiv=1,weight_mode='total').result
            oldbound=bern.exogenous_lower_padding+bern.exogenous_upper_padding
        else:
            oldbound=None
        near_gap=occ_near.occupancy_weighted_regret
        checks={'regret_global':cert.initial_regret,'occupation_initial':occ.occupancy_weighted_regret,
                'max_gap':cert.cumulative_sup_gap,'tail_prob':exitbound.exit_probability_upper,
                'residual_width':oldbound if oldbound is not None else 0.}
        if not np.all(np.isfinite(list(checks.values()))):raise AssertionError(f'{name}: nonfinite checks')
        if any(v>5e-9 for v in (cert.upper_bound_violation,cert.lower_bound_violation,
                               cert.dynamic_identity_residual,cert.regret_recursion_residual)):
            raise AssertionError(f'{name}: Bellman certificate residual violated')
        if abs(cert.initial_regret-occ.occupancy_weighted_regret)>5.e-8:
            raise AssertionError(f'{name}: independent forward/backward regret identity failed')
        if near_gap < -1e-8 or near_gap>cert.cumulative_sup_gap+1e-8:
            raise AssertionError(f'{name}: near-boundary regret invalid')
        row={'case':name,'T':cfg.T,'Q':cfg.Q,'price_jump_magnitude':abs(cfg.price_jumps[0]),
             'max_column_branching_ratio':float(np.max(np.sum(cfg.process.A,axis=0))/cfg.process.beta),
             'coarse_nodes':cfg.nx,'fine_nodes':fine.c.nx,'steps':cfg.steps,
             'finite_baseline_regret':cert.initial_regret,
             'finite_baseline_occupation_regret':occ.occupancy_weighted_regret,
             'near_cap_initial_intensities':near.tolist(),'near_cap_inventory':cfg.Q,
             'finite_near_cap_regret':near_gap,
             'finite_global_regret_bound':cert.cumulative_sup_gap,
             'bellman_identity_error':cert.dynamic_identity_residual,
             'occupation_backward_gap':abs(cert.initial_regret-occ.occupancy_weighted_regret),
             'continuous_exit_probability_bound':exitbound.exit_probability_upper,
             'continuous_exit_value_allowance':exitbound.truncation_regret_upper,
             'continuous_residual_width_float':oldbound,
             'combined_continuous_allowance_float':(oldbound+exitbound.truncation_regret_upper if oldbound is not None else None),
             'runtime_seconds':round(time.monotonic()-start,3),
             'certification_scope':'finite-grid regret exact up to floats; continuum real-arithmetic bound evaluated without outward rounding'}
        rows.append(row)
        print(name,'finite regret',cert.initial_regret,'near cap',near_gap,
              'residual',oldbound,'exit',exitbound.truncation_regret_upper,
              'sec',row['runtime_seconds'],flush=True)
        (outdir/('phase10e_'+name+'.json')).write_text(json.dumps(row,indent=2,allow_nan=False)+'\n')
    with (outdir/'phase10e_stress.csv').open('w',newline='') as f:
        names=[x for x in rows[0] if x!='near_cap_initial_intensities']
        w=csv.DictWriter(f,fieldnames=names);w.writeheader()
        w.writerows([{k:v for k,v in r.items() if k in names} for r in rows])
    (outdir/'phase10e_stress.json').write_text(json.dumps(rows,indent=2,allow_nan=False)+'\n')
    return rows

if __name__=='__main__':
 import argparse
 p=argparse.ArgumentParser();p.add_argument('--outdir',default='results/phase10e')
 a=p.parse_args();run(a.outdir)
