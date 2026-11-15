"""Phase9B: date-separated point-process validation. Raw vendor rows are NEVER exported.

Usage:
  python experiments/09b_multiday_holdout.py --check-data ZIP1 ZIP2 ...
  python experiments/09b_multiday_holdout.py --zips ZIP1 ... --split-config split.json
  python experiments/09b_multiday_holdout.py --synthetic-smoke

The synthetic smoke run is software-validation ONLY and does not give an empirical
or econometric result. The real runner stops if no distinct dated test sessions.
"""
from __future__ import annotations
import argparse,json,csv
from datetime import date,timedelta
from pathlib import Path
import numpy as np
from hawkes_mm.empirical_phase9b import (START,END,Session,discover_archives,load_session,
    PRIMARY_COARSENING_S,run_split,validate_split)


def synthetic_panel(seed=91147):
    """Independent synthetic days. NOT a synthetic LOBSTER or identified Hawkes model."""
    rng=np.random.default_rng(seed)
    days=[str(date(2012,1,2)+timedelta(days=i)) for i in range(7)]
    sessions=[]
    for idx,d in enumerate(days):
        shift=1.+.09*np.sin(idx*1.35)
        n=rng.poisson(1200*shift)
        t=START+np.sort(rng.uniform(0,END-START,n))
        m=np.empty(n,int)
        m[0]=int(rng.random()<.51)
        for j in range(1,n):
            m[j]=m[j-1] if rng.random()<.63 else 1-m[j-1]
        sessions.append(Session('SYNTH',d,t,m))
    return sessions,days[:3],days[3:5],days[5:]


def make_summary_csv(out_json,outcsv):
    rows=[]
    for sym,r in out_json['securities'].items():
        for comparator,c in r['comparisons'].items():
            rows.append({'ticker':sym,'comparison':comparator,'train_days':r['training_days'],
                'validation_days':r['validation_days'],'test_days':r['testing_days'],
                'test_events':sum(x['events'] for x in c['individual_days']),
                'hawkes_beta_per_s':r['selected_beta_per_second'],
                'equal_day_mean_gain_per_event':c['equal_day_mean_gain_per_event'],
                'event_weighted_gain_per_event':c['event_weighted_gain_per_event'],
                'n_positive_days':c['n_positive_days'],'inference_ready':r['testing_days']>=5})
    with Path(outcsv).open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)


def run_cli(args):
    out=Path(args.outdir);out.mkdir(parents=True,exist_ok=True)
    if args.synthetic_smoke:
        sessions,tr,va,te=synthetic_panel()
        r=run_split(sessions,tr,va,te,betas=(20.,100.),windows=(300.,1800.))
        r['evidence_status']='SYNTHETIC SOFTWARE SMOKE TEST; NOT EMPIRICAL INDEPENDENT-DAY VALIDATION'
        (out/'phase9b_SYNTHETIC_smoke.json').write_text(json.dumps(r,indent=2)+'\n')
        make_summary_csv(r,out/'phase9b_SYNTHETIC_smoke.csv')
        print('Synthetic protocol smoke test passed',len(te),'synthetic test dates')
        return
    if not args.zips: raise ValueError('Provide --zips or --synthetic-smoke')
    catalogue=discover_archives(args.zips)
    (out/'phase9b_input_readiness.json').write_text(json.dumps(catalogue,indent=2)+'\n')
    print('Observed distinct dates:',catalogue['distinct_dates'])
    if args.check_data:
        if not catalogue['independent_day_ready']:
            print('BLOCKED: additional authorised dates required for empirical Phase 9B. No test results created.')
        return
    if not args.split_config:
        raise ValueError('Missing --split-config with pre-frozen training/validation/test day lists; no auto-split permitted')
    cfg=json.loads(Path(args.split_config).read_text())
    tr,va,te=(cfg[k] for k in ('train_dates','validation_dates','test_dates'))
    keys={(r['symbol'],r['date']) for r in catalogue['files']}
    expected={(r['symbol'],d) for r in catalogue['files'] for d in tr+va+te}
    if not expected.issubset(keys): raise ValueError('Missing selected trading dates for one or more securities')
    if len(catalogue['distinct_dates'])<5:
        raise ValueError('BLOCKED: genuine date-separated evaluation requires more distinct dates')
    # All dates are verified BEFORE loading raw event arrays and before any fit.
    short=[Session(r['symbol'],r['date'],np.array([START+1]),np.array([0]),r['sha256'])
           for r in catalogue['files']]
    validate_split(short,tr,va,te)
    sessions=[load_session(path,aggregation_s=cfg.get('aggregation_s',PRIMARY_COARSENING_S)) for path in args.zips]
    if cfg.get('aggregation_s',PRIMARY_COARSENING_S)!=PRIMARY_COARSENING_S:
        raise ValueError('Primary release freezes 500ms aggregation; changes require a separately labelled sensitivity run')
    result=run_split(sessions,tr,va,te)
    result['evidence_status']='Independent-day empirical held-out experiment (provider provenance remains source-dependent)'
    result['input_catalogue']=catalogue
    (out/'phase9b_multiday_results.json').write_text(json.dumps(result,indent=2)+'\n')
    make_summary_csv(result,out/'phase9b_multiday_comparison.csv')
    print('Independent-day test complete for',sorted(result['securities']))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--zips',nargs='+',default=[])
    p.add_argument('--check-data',action='store_true')
    p.add_argument('--split-config')
    p.add_argument('--synthetic-smoke',action='store_true')
    p.add_argument('--outdir',default='results/phase9b')
    run_cli(p.parse_args())
