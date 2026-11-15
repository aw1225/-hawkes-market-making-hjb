"""Phase 8 single-session chronology: Poisson vs Hawkes; do not include LOBSTER raw rows in outputs.

python experiments/08_intraday_hawkes.py --zips /path/AAPL.zip /path/MSFT.zip /path/AMZN.zip
"""
from __future__ import annotations
import argparse, hashlib, json, csv
from pathlib import Path
from hawkes_mm.empirical_phase8 import load_collapsed_events, compare_session, START, SPLIT, END


def sha256(fp):
    h=hashlib.sha256()
    with open(fp,'rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''):
            h.update(chunk)
    return h.hexdigest()


def run(zips,outdir):
    outdir=Path(outdir);outdir.mkdir(parents=True,exist_ok=True)
    collection=[]
    for f in zips:
        f=Path(f)
        symbol=f.name.split('_')[2] if f.name.startswith('LOBSTER_SampleFile_') else f.name.split('_')[0]
        print('Phase 8 empirical fit:',symbol,flush=True)
        t,marks,stats=load_collapsed_events(f)
        results=compare_session(t,marks)
        rec={'symbol':symbol, 'date':'2012-06-21', 'source_zip_sha256':sha256(f),
             'source_zip_name':f.name,'event_aggregation':'one execution timestamp; mixed sides excluded',
             'aggregation_stats':stats, **results}
        collection.append(rec)
        for r in results['model_comparison']:
            print('  ',r['name'],'beta',r['beta_per_second'],
                  'train LL',round(r['train_log_likelihood'],1),
                  'heldout LL',round(r['test_log_likelihood'],1),flush=True)
    output={'phase':8,'version':'0.9.0','session':'2012-06-21',
            'training_seconds':[START,SPLIT], 'evaluation_seconds':[SPLIT,END],
            'model_units':'per physical second',
            'scope_warning':'One trading day, chronological within-day split only. No independent dates, profitability, or structural HJB calibration.',
            'raw_vendor_data_included':False,'tickers':collection}
    (outdir/'phase8_intraday_model_comparison.json').write_text(json.dumps(output,indent=2)+'\n')
    with (outdir/'phase8_models.csv').open('w',newline='') as f:
        wr=csv.writer(f)
        wr.writerow(['ticker','model','train_events','heldout_events','train_ll','heldout_ll','heldout_per_event',
                     'beta_s_inv','branching_radius','rescaled_mean','rescaled_KS_D','rescaled_lag1_corr','mark_brier'])
        for o in collection:
            for r in o['model_comparison']:
                x=r['heldout_compensator_residuals']
                wr.writerow([o['symbol'],r['name'],r['train_events'],r['heldout_n_events'],
                             r['train_log_likelihood'],r['test_log_likelihood'],r['heldout_mean_loglik_per_event'],
                             r['beta_per_second'],r['branching_spectral_radius'],x['rescaled_gap_mean'],
                             x['time_rescaling_KS_D_descriptive'],x['lag1_rescaled_gap_correlation'],
                             x['mark_buy_brier_score']])
    return output


if __name__=='__main__':
    pa=argparse.ArgumentParser(description=__doc__)
    pa.add_argument('--zips',nargs='+',required=True)
    pa.add_argument('--outdir',default='results/phase8')
    args=pa.parse_args()
    run(args.zips,args.outdir)
