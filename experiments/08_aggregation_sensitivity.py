"""Exploratory sensitivity triggered by initial beta-grid endpoint selection.

Compare fixed fast candidate beta rates and coarsened observations. Note that
coarsening changes the observation process and DOES NOT identify parent orders.
"""
from __future__ import annotations
import argparse, json, csv
from pathlib import Path
from hawkes_mm.empirical_phase8 import (
    load_collapsed_events,coarsen_by_time_mark,fit_poisson,fit_hawkes_beta_grid,
    likelihood, residual_diagnostics, START,SPLIT,END,
)


def run(zips,outdir):
    outdir=Path(outdir);outdir.mkdir(parents=True,exist_ok=True)
    rows=[]
    for f in zips:
        p=Path(f); symbol=p.name.split('_')[2]
        t,m,meta=load_collapsed_events(p)
        for scale in [0.0,.05,.5]:
            tt,rr=(t,m) if scale==0 else coarsen_by_time_mark(t,m,scale)
            constant=fit_poisson(tt,rr,0)
            # Freeze fast-grid sensitivity across symbols and aggregation scales.
            hs,grid=fit_hawkes_beta_grid(tt,rr,0,betas=(5.,20.,100.,500.),base_poisson=constant)
            ntest=int(((tt>=SPLIT)&(tt<END)).sum())
            llp=likelihood(constant,tt,rr,SPLIT,END)
            llh=likelihood(hs,tt,rr,SPLIT,END)
            dpois=residual_diagnostics(constant,tt,rr,SPLIT,END)
            dhawkes=residual_diagnostics(hs,tt,rr,SPLIT,END)
            rows.append({'symbol':symbol,'coarsening_seconds':scale,
                         'count':len(tt),'train_events':constant.train_events,'heldout_events':ntest,
                         'selected_beta_per_s':hs.beta,'branching_radius':hs.as_dict()['branching_spectral_radius'],
                         'test_loglik_Poisson':llp,'test_loglik_Hawkes':llh,
                         'Poisson_KS_D':dpois['time_rescaling_KS_D_descriptive'],
                         'Hawkes_KS_D':dhawkes['time_rescaling_KS_D_descriptive'],
                         'Hawkes_rescaled_mean':dhawkes['rescaled_gap_mean'],
                         'difference_per_heldout_event':(llh-llp)/ntest,
                         'beta_grid_train_loglik':grid})
            print(symbol,'coarsening',scale,'n',len(tt),'beta',hs.beta,
                  'test gain/event',round((llh-llp)/ntest,5),flush=True)
    (outdir/'phase8_event_aggregation_sensitivity.json').write_text(json.dumps(rows,indent=2)+'\n')
    with (outdir/'phase8_event_aggregation_sensitivity.csv').open('w',newline='') as ff:
        w=csv.writer(ff); keys=[k for k in rows[0] if k!='beta_grid_train_loglik'];w.writerow(keys)
        for r in rows:w.writerow([r[k] for k in keys])
    return rows

if __name__=='__main__':
    pa=argparse.ArgumentParser(description=__doc__)
    pa.add_argument('--zips',nargs='+',required=True)
    pa.add_argument('--outdir',default='results/phase8')
    args=pa.parse_args()
    run(args.zips,args.outdir)
